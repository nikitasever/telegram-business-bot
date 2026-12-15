"""Unified conversation pipeline shared by Direct and Telegram Business handlers."""

import asyncio
import logging
import time

from aiogram import Bot
from aiogram.enums import ChatAction
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    ReactionTypeEmoji,
)
from sqlalchemy.ext.asyncio import AsyncSession

from bot.ai_client import AIClient
from bot.config import Config
from bot.db.repo import get_chat_context, get_or_create_user, save_message
from bot.formatting import keep_typing, send_formatted_reply
from bot.media import extract_message_content
from bot.memes import MemeClient
from bot.tts import should_auto_voice, text_to_speech

logger = logging.getLogger(__name__)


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
    business_connection_id: str | None = None,
) -> bool:
    """Synthesize and send an Opus voice message with proper duration and recording status."""
    async with keep_typing(
        bot,
        message.chat.id,
        action=ChatAction.RECORD_VOICE,
        business_connection_id=business_connection_id,
    ):
        tts_result = await text_to_speech(text)

    if not tts_result:
        return False

    try:
        voice_file = BufferedInputFile(tts_result.audio_bytes, filename="reply.ogg")
        await message.answer_voice(voice_file, duration=tts_result.duration)
        return True
    except Exception as e:
        logger.warning("Failed to send voice reply: %s", e)
        return False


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
    End-to-end message pipeline:
    1. Keep typing indicator active
    2. Extract text/media/audio/video frames (single download)
    3. Load bounded chat context
    4. Run LLM (+ reaction picker concurrently in Direct mode)
    5. Save message in DB (marking error replies so they never poison context)
    6. Deliver HTML-formatted reply (+ inline buttons in Direct mode), optional meme, optional TTS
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
        reply_coro = ai.generate_reply(
            user_message=extracted.full_text,
            chat_history=chat_history,
            images_base64=extracted.images_base64 or None,
            persona=user.persona,
            is_business=is_business,
            memes_enabled=user.memes_enabled,
        )

        reaction_emoji: str | None = None
        if not is_business:
            ai_reply, reaction_emoji = await asyncio.gather(
                reply_coro,
                ai.pick_reaction(extracted.full_text or "медиа"),
            )
        else:
            ai_reply = await reply_coro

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
    await send_formatted_reply(
        message,
        ai_reply.text,
        reply_markup=reply_markup,
        use_html=not is_business,
    )

    logger.info(
        "Handled %s msg peer=%s model=%s err=%s media=%dms llm=%dms",
        "business" if is_business else "direct",
        peer_id,
        ai_reply.model_used,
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

    # Optional automatic TTS (respects user/business policy, skips code blocks & errors)
    voice_mode = config.business_voice_mode if is_business else user.voice_mode
    if should_auto_voice(ai_reply.text, voice_mode, is_error=ai_reply.is_error):
        await send_voice_reply(
            message,
            bot,
            ai_reply.text,
            business_connection_id=business_connection_id,
        )
