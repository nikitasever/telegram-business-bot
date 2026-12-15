import html

from aiogram import F, Router
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.config import Config
from bot.db.models import User
from bot.db.repo import (
    clear_user_context,
    get_or_create_user,
    get_user_history,
    update_user_settings,
)

router = Router()

PERSONA_LABELS = {
    "assistant": "🤖 Ассистент",
    "coder": "💻 Разработчик",
    "friendly": "😎 Собеседник",
    "business": "💼 Деловой",
}

VOICE_LABELS = {
    "off": "🔇 По кнопке",
    "short": "🔉 Короткие авто",
    "always": "🔊 Всегда (кроме кода)",
}

SPEAKER_LABELS = {
    "dmitry": "🎙 Дмитрий (живой муж.)",
    "svetlana": "🎙 Светлана (живой жен.)",
}

TIER_LABELS = {
    "fast": "⚡ Быстрая (~1–2 сек)",
    "smart": "🧠 Умная (глубокий анализ)",
}


def _start_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="⚙️ Настройки", callback_data="open_settings"),
                InlineKeyboardButton(text="❓ Помощь", callback_data="open_help"),
            ],
            [
                InlineKeyboardButton(text="📋 История", callback_data="open_history"),
                InlineKeyboardButton(text="🗑 Новый диалог", callback_data="clear_ctx"),
            ],
        ]
    )


def _settings_text(user: User) -> str:
    persona = PERSONA_LABELS.get(user.persona, user.persona)
    voice = VOICE_LABELS.get(user.voice_mode, user.voice_mode)
    speaker = SPEAKER_LABELS.get(user.voice_speaker or "dmitry", "🎙 Дмитрий")
    tier = TIER_LABELS.get(user.model_tier or "fast", "⚡ Быстрая")
    memes = "✅ Включены" if user.memes_enabled else "❌ Выключены"
    return (
        "<b>⚙️ Настройки бота</b>\n\n"
        f"• <b>Режим общения:</b> {persona}\n"
        f"• <b>Скорость / модель:</b> {tier}\n"
        f"• <b>Голосовые ответы:</b> {voice}\n"
        f"• <b>Нейроголос:</b> {speaker}\n"
        f"• <b>Мемы:</b> {memes}\n\n"
        "<i>Ответы стримятся в реальном времени. Озвучить любой ответ можно кнопкой «🔊 Озвучить».</i>"
    )


def _settings_keyboard(user: User) -> InlineKeyboardMarkup:
    def _mark(active: bool, label: str) -> str:
        return f"• {label} ✓" if active else label

    speaker = user.voice_speaker or "dmitry"
    tier = user.model_tier or "fast"

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=_mark(user.persona == "assistant", "🤖 Ассистент"),
                    callback_data="set_persona:assistant",
                ),
                InlineKeyboardButton(
                    text=_mark(user.persona == "coder", "💻 Кодер"),
                    callback_data="set_persona:coder",
                ),
            ],
            [
                InlineKeyboardButton(
                    text=_mark(user.persona == "friendly", "😎 Собеседник"),
                    callback_data="set_persona:friendly",
                ),
                InlineKeyboardButton(
                    text=_mark(user.persona == "business", "💼 Деловой"),
                    callback_data="set_persona:business",
                ),
            ],
            [
                InlineKeyboardButton(
                    text=_mark(tier == "fast", "⚡ Быстрая"),
                    callback_data="set_tier:fast",
                ),
                InlineKeyboardButton(
                    text=_mark(tier == "smart", "🧠 Умная"),
                    callback_data="set_tier:smart",
                ),
            ],
            [
                InlineKeyboardButton(
                    text=_mark(user.voice_mode == "off", "🔇 Кнопка"),
                    callback_data="set_voice:off",
                ),
                InlineKeyboardButton(
                    text=_mark(user.voice_mode == "short", "🔉 Короткие"),
                    callback_data="set_voice:short",
                ),
                InlineKeyboardButton(
                    text=_mark(user.voice_mode == "always", "🔊 Всегда"),
                    callback_data="set_voice:always",
                ),
            ],
            [
                InlineKeyboardButton(
                    text=_mark(speaker == "dmitry", "🎙 Дмитрий"),
                    callback_data="set_speaker:dmitry",
                ),
                InlineKeyboardButton(
                    text=_mark(speaker == "svetlana", "🎙 Светлана"),
                    callback_data="set_speaker:svetlana",
                ),
            ],
            [
                InlineKeyboardButton(
                    text=f"🎭 Мемы: {'ВКЛ ✅' if user.memes_enabled else 'ВЫКЛ ❌'}",
                    callback_data="toggle_memes",
                ),
                InlineKeyboardButton(text="🗑 Сброс", callback_data="clear_ctx"),
            ],
        ]
    )


def _help_text() -> str:
    return (
        "<b>❓ Что умеет бот</b>\n\n"
        "• <b>Текст и код:</b> ответы, правки, идеи, разбор и написание кода с подсветкой\n"
        "• <b>Фото и видео:</b> анализ изображений и ключевых кадров + расшифровка речи из видео/кружков\n"
        "• <b>Голосовые и аудио:</b> автоматическая расшифровка (Whisper)\n"
        "• <b>Документы:</b> чтение и анализ PDF, DOCX, TXT, JSON\n"
        "• <b>Озвучка ответов:</b> по кнопке «🔊 Озвучить» или авто-режим в настройках\n"
        "• <b>Telegram Business:</b> автоответы в личных чатах с автопаузой при вашем ручном ответе\n\n"
        "<b>Команды:</b>\n"
        "/start — главное меню\n"
        "/settings — режим общения, голос, мемы\n"
        "/mode — быстро сменить режим\n"
        "/voice — настроить голосовые ответы\n"
        "/clear или /restart — сбросить контекст диалога\n"
        "/history — последние сообщения\n"
        "/help — эта справка"
    )


@router.message(CommandStart())
async def cmd_start(message: Message, session: AsyncSession, config: Config) -> None:
    await get_or_create_user(
        session=session,
        telegram_id=message.from_user.id,
        username=message.from_user.username,
        full_name=message.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    safe_name = html.escape(message.from_user.full_name or "друг")
    await message.answer(
        f"Привет, <b>{safe_name}</b>! 👋\n\n"
        "Я AI-ассистент на базе Llama + Whisper. Понимаю текст, код, фото, видео, голосовые и документы (PDF/DOCX).\n\n"
        "Просто напиши вопрос, пришли файл или настрой стиль общения через кнопки ниже:",
        parse_mode=ParseMode.HTML,
        reply_markup=_start_keyboard(),
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(_help_text(), parse_mode=ParseMode.HTML)


@router.message(Command("clear", "restart"))
async def cmd_clear(message: Message, session: AsyncSession, config: Config) -> None:
    await get_or_create_user(
        session=session,
        telegram_id=message.from_user.id,
        username=message.from_user.username,
        full_name=message.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    await clear_user_context(session, message.from_user.id)
    await message.answer(
        "🧹 <b>Контекст диалога очищен.</b> Начинаем с чистого листа — чем помочь?",
        parse_mode=ParseMode.HTML,
    )


@router.message(Command("settings", "mode", "voice"))
async def cmd_settings(message: Message, session: AsyncSession, config: Config) -> None:
    user = await get_or_create_user(
        session=session,
        telegram_id=message.from_user.id,
        username=message.from_user.username,
        full_name=message.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    await message.answer(
        _settings_text(user),
        parse_mode=ParseMode.HTML,
        reply_markup=_settings_keyboard(user),
    )


@router.callback_query(F.data == "open_settings")
async def cb_open_settings(callback: CallbackQuery, session: AsyncSession, config: Config) -> None:
    user = await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    await callback.message.answer(
        _settings_text(user),
        parse_mode=ParseMode.HTML,
        reply_markup=_settings_keyboard(user),
    )
    await callback.answer()


@router.callback_query(F.data == "open_help")
async def cb_open_help(callback: CallbackQuery) -> None:
    await callback.message.answer(_help_text(), parse_mode=ParseMode.HTML)
    await callback.answer()


@router.callback_query(F.data == "open_history")
async def cb_open_history(callback: CallbackQuery, session: AsyncSession) -> None:
    messages = await get_user_history(session, callback.from_user.id, limit=10)
    if not messages:
        await callback.message.answer("📋 История обращений пока пуста.")
        await callback.answer()
        return

    lines = ["<b>📋 Ваши последние сообщения:</b>\n"]
    for i, msg in enumerate(reversed(messages), 1):
        date = msg.created_at.strftime("%d.%m %H:%M") if msg.created_at else ""
        preview = html.escape(msg.text[:90].replace("\n", " "))
        lines.append(f"{i}. <code>{date}</code> — {preview}")
    await callback.message.answer("\n".join(lines), parse_mode=ParseMode.HTML)
    await callback.answer()


@router.callback_query(F.data == "clear_ctx")
async def cb_clear_ctx(callback: CallbackQuery, session: AsyncSession, config: Config) -> None:
    await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    await clear_user_context(session, callback.from_user.id)
    await callback.answer("🧹 Контекст очищен!", show_alert=False)
    await callback.message.answer("🧹 Контекст сброшен. Пишите новый вопрос!")


@router.callback_query(F.data.startswith("set_persona:"))
async def cb_set_persona(callback: CallbackQuery, session: AsyncSession, config: Config) -> None:
    persona = callback.data.split(":", 1)[1]
    await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    user = await update_user_settings(session, callback.from_user.id, persona=persona)
    if user:
        await callback.message.edit_text(
            _settings_text(user),
            parse_mode=ParseMode.HTML,
            reply_markup=_settings_keyboard(user),
        )
    await callback.answer("Режим обновлён")


@router.callback_query(F.data.startswith("set_voice:"))
async def cb_set_voice(callback: CallbackQuery, session: AsyncSession, config: Config) -> None:
    voice_mode = callback.data.split(":", 1)[1]
    await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    user = await update_user_settings(session, callback.from_user.id, voice_mode=voice_mode)
    if user:
        await callback.message.edit_text(
            _settings_text(user),
            parse_mode=ParseMode.HTML,
            reply_markup=_settings_keyboard(user),
        )
    await callback.answer("Настройка голоса обновлена")


@router.callback_query(F.data.startswith("set_speaker:"))
async def cb_set_speaker(callback: CallbackQuery, session: AsyncSession, config: Config) -> None:
    speaker = callback.data.split(":", 1)[1]
    await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    user = await update_user_settings(session, callback.from_user.id, voice_speaker=speaker)
    if user:
        await callback.message.edit_text(
            _settings_text(user),
            parse_mode=ParseMode.HTML,
            reply_markup=_settings_keyboard(user),
        )
    await callback.answer("Нейроголос обновлён")


@router.callback_query(F.data.startswith("set_tier:"))
async def cb_set_tier(callback: CallbackQuery, session: AsyncSession, config: Config) -> None:
    tier = callback.data.split(":", 1)[1]
    await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    user = await update_user_settings(session, callback.from_user.id, model_tier=tier)
    if user:
        await callback.message.edit_text(
            _settings_text(user),
            parse_mode=ParseMode.HTML,
            reply_markup=_settings_keyboard(user),
        )
    await callback.answer("Режим модели обновлён")


@router.callback_query(F.data == "toggle_memes")
async def cb_toggle_memes(callback: CallbackQuery, session: AsyncSession, config: Config) -> None:
    user = await get_or_create_user(
        session=session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
        default_voice_mode=config.default_voice_mode,
    )
    updated = await update_user_settings(
        session, callback.from_user.id, memes_enabled=not user.memes_enabled
    )
    if updated:
        await callback.message.edit_text(
            _settings_text(updated),
            parse_mode=ParseMode.HTML,
            reply_markup=_settings_keyboard(updated),
        )
    await callback.answer("Настройка мемов обновлена")
