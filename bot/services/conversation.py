"""Unified conversation pipeline with real-time streaming, neural TTS, and inline actions."""

import asyncio
import logging
import time

from aiogram import Bot
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    ReactionTypeEmoji,
)
from sqlalchemy.ext.asyncio import AsyncSession

from bot.ai_client import AIClient, AIReply
from bot.config import Config
from bot.db.repo import get_chat_context, get_or_create_user, save_message
from bot.formatting import (
    keep_typing,
    markdown_to_telegram_html,
    send_formatted_reply,
    split_telegram_text,
)
from bot.media import extract_message_content
from bot.memes import MemeClient
from bot.tts import should_auto_voice, text_to_speech

logger = logging.getLogger(__name__)

STREAM_EDIT_INTERVAL_SEC = 0.65
STREAM_MIN_DELTA_CHARS = 18
STREAM_PREVIEW_MAX_CHARS = 3850


def build_reply_keyboard(message_db_id: int, *, is_error: bool = False) -> InlineKeyboardMarkup:
    if is_error:
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="🔄 Повторить", callback_data=f"regen:{message_db_id}"),
                ]
            ]
        )
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="🔊 Озвучить", callback_data=f"tts:{message_db_id}"),
                InlineKeyboardButton(text="🔄 Повторить", callback_data=f"regen:{message_db_id}"),
                InlineKeyboardButton(text="🗑 Сброс", callback_data="clear_ctx"),
            ]
        ]
    )


async def send_voice_reply(
    message: Message,
    bot: Bot,
    text: str,
    *,
    speaker: str = "dmitry",
    business_connection_id: str | None = None,
) -> bool:
    """Synthesize and send a lifelike neural Opus voice message with proper duration."""
    async with keep_typing(
        bot,
        message.chat.id,
        action=ChatAction.RECORD_VOICE,
        business_connection_id=business_connection_id,
    ):
        tts_result = await text_to_speech(text, speaker=speaker)

    if not tts_result:
        return False

    try:
        voice_file = BufferedInputFile(tts_result.audio_bytes, filename="reply.ogg")
        await message.answer_voice(voice_file, duration=tts_result.duration)
        return True
    except Exception as e:
        logger.warning("Failed to send voice reply: %s", e)
        return False


async def _finalize_streamed_message(
    origin_message: Message,
    live_msg: Message | None,
    text: str,
    *,
    reply_markup: InlineKeyboardMarkup | None,
) -> None:
    """Finalize a streamed message into crisp Telegram HTML (+ multi-chunk overflow if > 3900 chars)."""
    chunks = split_telegram_text(text)
    if not chunks:
        return

    if live_msg is None:
        await send_formatted_reply(origin_message, text, reply_markup=reply_markup, use_html=True)
        return

    first_chunk = chunks[0]
    first_markup = reply_markup if len(chunks) == 1 else None
    rendered_first = markdown_to_telegram_html(first_chunk)
    try:
        await live_msg.edit_text(
            rendered_first,
            parse_mode=ParseMode.HTML,
            reply_markup=first_markup,
        )
    except TelegramBadRequest as e:
        if "message is not modified" not in str(e).lower():
            try:
                await live_msg.edit_text(first_chunk, reply_markup=first_markup)
            except Exception:
                await send_formatted_reply(origin_message, first_chunk, reply_markup=first_markup, use_html=True)

    for idx, extra_chunk in enumerate(chunks[1:], start=1):
        markup = reply_markup if idx == len(chunks) - 1 else None
        await send_formatted_reply(origin_message, extra_chunk, reply_markup=markup, use_html=True)


async def stream_to_telegram(
    origin_message: Message,
    bot: Bot,
    ai: AIClient,
    *,
    user_message: str,
    chat_history: list[dict[str, str]],
    persona: str,
    memes_enabled: bool,
    model_tier: str,
) -> tuple[AIReply, Message | None]:
    """
    Stream LLM tokens live into Telegram via throttled `edit_text` updates with a `▍` cursor.
    Returns `(final_ai_reply, live_message_or_none)`.
    """
    live_msg: Message | None = None
    last_edit_at = 0.0
    last_sent_len = 0
    final_reply: AIReply | None = None
    flood_paused_until = 0.0

    async with keep_typing(bot, origin_message.chat.id, action=ChatAction.TYPING):
        async for partial_text, done_reply in ai.stream_reply(
            user_message=user_message,
            chat_history=chat_history,
            persona=persona,
            is_business=False,
            memes_enabled=memes_enabled,
            model_tier=model_tier,
        ):
            if done_reply is not None:
                final_reply = done_reply
                break

            now = time.monotonic()
            if now < flood_paused_until:
                continue

            preview = partial_text[:STREAM_PREVIEW_MAX_CHARS]
            if live_msg is None:
                if len(preview) < STREAM_MIN_DELTA_CHARS:
                    continue
                try:
                    live_msg = await origin_message.answer(preview + " ▍")
                    last_edit_at = now
                    last_sent_len = len(preview)
                except TelegramRetryAfter as e:
                    flood_paused_until = now + e.retry_after + 0.5
                except Exception as e:
                    logger.debug("Initial stream message skipped: %s", e)
            else:
                if (now - last_edit_at) >= STREAM_EDIT_INTERVAL_SEC and (
                    len(preview) - last_sent_len >= STREAM_MIN_DELTA_CHARS
                ):
                    try:
                        await live_msg.edit_text(preview + " ▍")
                        last_edit_at = now
                        last_sent_len = len(preview)
                    except TelegramRetryAfter as e:
                        flood_paused_until = now + e.retry_after + 0.5
                    except TelegramBadRequest:
                        pass
                    except Exception as e:
                        logger.debug("Stream edit skipped: %s", e)

    if final_reply is None:
        final_reply = AIReply(
            text="Не удалось получить ответ от модели. Нажмите «🔄 Повторить».",
            model_used="fallback",
            is_error=True,
        )
    return final_reply, live_msg


async def process_incoming_message(
    message: Message,
    session: AsyncSession,
    ai: AIClient,
    bot: Bot,
    memes: MemeClient,
    config: Config,
    *,
    is_business: bool,
    peer_id: int,
    peer_username: str | None,
    peer_full_name: str,
) -> None:
    """
    End-to-end message pipeline for Direct chats (with real-time streaming + neural TTS).
    """
    started = time.monotonic()
    business_connection_id = message.business_connection_id if is_business else None

    async with keep_typing(
        bot,
        message.chat.id,
        action=ChatAction.TYPING,
        business_connection_id=business_connection_id,
    ):
        extracted = await extract_message_content(message, bot, ai)
        if not extracted.full_text and not extracted.images_base64:
            return

        media_ms = int((time.monotonic() - started) * 1000)

        user = await get_or_create_user(
            session=session,
            telegram_id=peer_id,
            username=peer_username,
            full_name=peer_full_name,
            default_voice_mode=config.default_voice_mode,
        )

        chat_history = await get_chat_context(
            session,
            peer_id,
            limit=config.max_context_messages,
            max_chars=config.max_context_chars,
            cleared_after=user.context_cleared_at,
        )

    llm_started = time.monotonic()
    live_msg: Message | None = None
    reaction_task = (
        asyncio.create_task(ai.pick_reaction(extracted.full_text or "медиа"))
        if not is_business
        else None
    )

    if not is_business and not extracted.images_base64:
        ai_reply, live_msg = await stream_to_telegram(
            message,
            bot,
            ai,
            user_message=extracted.full_text,
            chat_history=chat_history,
            persona=user.persona,
            memes_enabled=user.memes_enabled,
            model_tier=user.model_tier,
        )
    else:
        async with keep_typing(
            bot,
            message.chat.id,
            action=ChatAction.TYPING,
            business_connection_id=business_connection_id,
        ):
            ai_reply = await ai.generate_reply(
                user_message=extracted.full_text,
                chat_history=chat_history,
                images_base64=extracted.images_base64 or None,
                persona=user.persona,
                is_business=is_business,
                memes_enabled=user.memes_enabled,
                model_tier=user.model_tier,
            )

    reaction_emoji = await reaction_task if reaction_task else None
    llm_ms = int((time.monotonic() - llm_started) * 1000)

    saved = await save_message(
        session=session,
        telegram_id=peer_id,
        text=extracted.full_text or "(медиа)",
        bot_reply=ai_reply.text,
        role="conversation",
        media_type=extracted.media_type,
        file_id=extracted.file_id,
        file_name=extracted.file_name,
        is_business=is_business,
        is_error=ai_reply.is_error,
    )

    if reaction_emoji and not is_business:
        try:
            await message.react([ReactionTypeEmoji(emoji=reaction_emoji)])
        except Exception as e:
            logger.debug("Reaction skipped: %s", e)

    reply_markup = None if is_business else build_reply_keyboard(saved.id, is_error=ai_reply.is_error)
    if live_msg is not None:
        await _finalize_streamed_message(message, live_msg, ai_reply.text, reply_markup=reply_markup)
    else:
        await send_formatted_reply(
            message,
            ai_reply.text,
            reply_markup=reply_markup,
            use_html=not is_business,
        )

    logger.info(
        "Handled %s msg peer=%s model=%s tier=%s streamed=%s err=%s media=%dms llm=%dms",
        "business" if is_business else "direct",
        peer_id,
        ai_reply.model_used,
        user.model_tier,
        live_msg is not None,
        ai_reply.is_error,
        media_ms,
        llm_ms,
    )

    # Optional meme (never on error)
    if ai_reply.meme_query and not ai_reply.is_error and user.memes_enabled:
        try:
            meme_bytes = await memes.get_meme_bytes(ai_reply.meme_query)
            if meme_bytes:
                meme_file = BufferedInputFile(meme_bytes, filename="meme.jpg")
                await message.answer_photo(meme_file)
        except Exception as e:
            logger.warning("Failed to send meme: %s", e)

    # Optional automatic neural TTS (skips code blocks & errors)
    voice_mode = config.business_voice_mode if is_business else user.voice_mode
    if should_auto_voice(ai_reply.text, voice_mode, is_error=ai_reply.is_error):
        await send_voice_reply(
            message,
            bot,
            ai_reply.text,
            speaker=user.voice_speaker,
            business_connection_id=business_connection_id,
        )
