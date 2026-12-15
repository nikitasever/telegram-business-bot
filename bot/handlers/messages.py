import logging

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction
from aiogram.types import CallbackQuery, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.ai_client import AIClient
from bot.config import Config
from bot.db.repo import (
    get_chat_context,
    get_message_by_id,
    get_or_create_user,
    save_message,
)
from bot.formatting import keep_typing, send_formatted_reply
from bot.memes import MemeClient
from bot.services.conversation import (
    _finalize_streamed_message,
    build_reply_keyboard,
    process_incoming_message,
    send_voice_reply,
    stream_to_telegram,
)

router = Router()
logger = logging.getLogger(__name__)


@router.callback_query(F.data.startswith("tts:"))
async def cb_tts(callback: CallbackQuery, session: AsyncSession, bot: Bot) -> None:
    try:
        msg_id = int(callback.data.split(":", 1)[1])
    except ValueError:
        await callback.answer("Неверный ID сообщения", show_alert=True)
        return

    record = await get_message_by_id(session, msg_id, callback.from_user.id)
    if not record or not record.bot_reply:
        await callback.answer("Сообщение не найдено", show_alert=True)
        return

    user = await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
    )
    await callback.answer("🎙 Озвучиваю живым голосом...")
    ok = await send_voice_reply(
        callback.message,
        bot,
        record.bot_reply,
        speaker=user.voice_speaker or "dmitry",
    )
    if not ok:
        await callback.message.answer("⚠️ Не удалось синтезировать голосовое сообщение.")


@router.callback_query(F.data.startswith("regen:"))
async def cb_regenerate(
    callback: CallbackQuery,
    session: AsyncSession,
    ai: AIClient,
    bot: Bot,
    config: Config,
) -> None:
    try:
        msg_id = int(callback.data.split(":", 1)[1])
    except ValueError:
        await callback.answer("Неверный ID сообщения", show_alert=True)
        return

    record = await get_message_by_id(session, msg_id, callback.from_user.id)
    if not record or not record.text:
        await callback.answer("Исходный запрос не найден", show_alert=True)
        return

    await callback.answer("🔄 Перегенерирую ответ...")

    user = await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )

    chat_history = await get_chat_context(
        session,
        callback.from_user.id,
        limit=config.max_context_messages,
        max_chars=config.max_context_chars,
        cleared_after=user.context_cleared_at,
    )
    if len(chat_history) >= 2 and chat_history[-1]["content"] == record.bot_reply:
        chat_history = chat_history[:-2]

    ai_reply, live_msg = await stream_to_telegram(
        callback.message,
        bot,
        ai,
        user_message=record.text,
        chat_history=chat_history,
        persona=user.persona,
        memes_enabled=user.memes_enabled,
        model_tier=user.model_tier,
    )

    saved = await save_message(
        session=session,
        telegram_id=callback.from_user.id,
        text=record.text,
        bot_reply=ai_reply.text,
        role="conversation",
        is_business=False,
        is_error=ai_reply.is_error,
    )
    await _finalize_streamed_message(
        callback.message,
        live_msg,
        ai_reply.text,
        reply_markup=build_reply_keyboard(saved.id, is_error=ai_reply.is_error),
    )


@router.message()
async def handle_message(
    message: Message,
    session: AsyncSession,
    ai: AIClient,
    bot: Bot,
    memes: MemeClient,
    config: Config,
) -> None:
    if not message.from_user or message.from_user.is_bot:
        return

    await process_incoming_message(
        message=message,
        session=session,
        ai=ai,
        bot=bot,
        memes=memes,
        config=config,
        is_business=False,
        peer_id=message.from_user.id,
        peer_username=message.from_user.username,
        peer_full_name=message.from_user.full_name,
    )
