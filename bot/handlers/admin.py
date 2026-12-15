"""Flagship interactive Business Pro admin panel (/admin, /afk, /kb, /note, /digest) + draft/alert actions."""

import asyncio
import html
import logging

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot.ai_client import AIClient
from bot.config import Config
from bot.db.models import ContactProfile, OwnerSettings
from bot.db.repo import (
    VALID_CONTACT_ROLES,
    add_knowledge_item,
    clear_knowledge_items,
    count_active_pauses,
    count_business_contacts,
    delete_knowledge_item,
    get_active_afk_status,
    get_business_draft,
    get_contact_profile,
    get_or_create_contact_profile,
    get_owner_settings,
    get_recent_business_messages,
    get_stats,
    is_business_chat_paused,
    list_business_contacts,
    list_knowledge_items,
    list_pending_drafts,
    pause_business_chat,
    resume_business_chat,
    save_message,
    search_messages,
    update_business_draft,
    update_contact_profile,
    update_owner_settings,
)
from bot.formatting import keep_typing, send_formatted_reply, split_telegram_text
from bot.handlers.search import AdminOnlyFilter
from bot.services.business_intel import (
    CONTACT_ROLE_LABELS,
    build_draft_keyboard,
    generate_daily_digest,
    refresh_contact_memory_bg,
    rewrite_draft_text,
)
from bot.services.conversation import send_voice_reply
from bot.tts import VOICE_SPEAKER_LABELS

logger = logging.getLogger(__name__)

router = Router(name="business_admin_root")

admin_router = Router(name="business_admin")
admin_router.message.filter(AdminOnlyFilter())
admin_router.callback_query.filter(AdminOnlyFilter())

denied_router = Router(name="business_admin_denied")

ADMIN_PRO_COMMANDS = ("admin", "afk", "kb", "note", "digest")
CHATS_PER_PAGE = 8

# Guided single-message input states for admin buttons:
# owner_user_id -> (mode, target_id_or_none)
# modes: "reply" | "afk" | "kb_add" | "note" | "search"
ADMIN_INPUT_STATE: dict[int, tuple[str, int | None]] = {}
# Backwards-compatible alias for direct business reply arming
PENDING_OWNER_REPLIES: dict[int, int] = {}

ROLE_BADGE = {
    "default": "🟢",
    "client": "💼",
    "friend": "😎",
    "vip": "⭐",
    "draft": "📝",
    "ignore": "🚫",
}

BIZ_VOICE_MODE_LABELS = {
    "off": "🔇 Выкл",
    "short": "🔉 Короткие",
    "always": "🔊 Всегда (без кода)",
}

BIZ_TIER_LABELS = {
    "fast": "⚡ Быстрая (~1–2 сек)",
    "smart": "🧠 Умная (глубокая)",
}


@denied_router.message(Command(*ADMIN_PRO_COMMANDS))
async def cmd_admin_pro_denied(message: Message) -> None:
    await message.answer("⛔ Эта команда доступна только администратору бота.")


router.include_router(admin_router)
router.include_router(denied_router)


async def _safe_edit(
    callback: CallbackQuery,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    try:
        await callback.message.edit_text(
            text, parse_mode=ParseMode.HTML, reply_markup=reply_markup
        )
    except TelegramBadRequest as e:
        if "message is not modified" not in str(e).lower():
            await callback.message.answer(text, parse_mode=ParseMode.HTML, reply_markup=reply_markup)


def _admin_home_text(
    settings: OwnerSettings,
    kb_count: int,
    contacts_count: int,
    pending_drafts: int,
    active_pauses: int,
) -> str:
    afk = get_active_afk_status(settings)
    afk_str = f"🌙 <code>{html.escape(afk)}</code>" if afk else "☀️ Не задан"
    speaker = VOICE_SPEAKER_LABELS.get(settings.business_voice_speaker or "dmitry", "🎙 Дмитрий")
    vmode = BIZ_VOICE_MODE_LABELS.get(settings.business_voice_mode or "off", "🔇 Выкл")
    tier = BIZ_TIER_LABELS.get(settings.business_model_tier or "fast", "⚡ Быстрая")
    return (
        "<b>🛠 Панель управления Telegram Business</b>\n\n"
        f"• <b>AFK-статус:</b> {afk_str}\n"
        f"• <b>Модель (личка):</b> {tier}\n"
        f"• <b>Нейроголос (личка):</b> {speaker} · {vmode}\n"
        f"• <b>Черновики новым:</b> {'✅ ВКЛ' if settings.draft_new_contacts else '❌ ВЫКЛ'} "
        f"(ожидают: <b>{pending_drafts}</b>)\n"
        f"• <b>Антиспам / Алерты:</b> "
        f"{'🛡 ВКЛ' if settings.spam_filter_enabled else '🛡 ВЫКЛ'} · "
        f"{'🔔 ВКЛ' if settings.alerts_enabled else '🔔 ВЫКЛ'}\n"
        f"• <b>База знаний:</b> <b>{kb_count}</b> · <b>Чаты:</b> <b>{contacts_count}</b> "
        f"(на паузе: <b>{active_pauses}</b>)"
    )


def _admin_home_keyboard(settings: OwnerSettings, pending_drafts: int) -> InlineKeyboardMarkup:
    draft_badge = f" ({pending_drafts})" if pending_drafts else ""
    afk_active = bool(get_active_afk_status(settings))
    rows = [
        [
            InlineKeyboardButton(text="💬 Business-чаты", callback_data="adm_chats:0"),
            InlineKeyboardButton(text=f"📝 Черновики{draft_badge}", callback_data="adm_drafts"),
        ],
        [
            InlineKeyboardButton(text="🎙 Голос и модель", callback_data="adm_voice_model"),
            InlineKeyboardButton(text="📚 База знаний", callback_data="adm_kb"),
        ],
        [
            InlineKeyboardButton(
                text="☀️ Снять AFK" if afk_active else "🌙 Задать AFK",
                callback_data="adm_afk_off" if afk_active else "adm_afk_set",
            ),
            InlineKeyboardButton(text="📊 Дайджест 24ч", callback_data="adm_digest"),
        ],
        [
            InlineKeyboardButton(
                text=f"📝 Черн. новым: {'ВКЛ' if settings.draft_new_contacts else 'ВЫКЛ'}",
                callback_data="adm_toggle:draft_new_contacts",
            ),
            InlineKeyboardButton(
                text=f"🛡 Спам: {'ВКЛ' if settings.spam_filter_enabled else 'ВЫКЛ'}",
                callback_data="adm_toggle:spam_filter_enabled",
            ),
            InlineKeyboardButton(
                text=f"🔔 Алерты: {'ВКЛ' if settings.alerts_enabled else 'ВЫКЛ'}",
                callback_data="adm_toggle:alerts_enabled",
            ),
        ],
        [
            InlineKeyboardButton(text="🔍 Поиск", callback_data="adm_search"),
            InlineKeyboardButton(text="📈 Статистика", callback_data="adm_stats"),
        ],
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def _render_admin_home(
    session: AsyncSession,
) -> tuple[str, InlineKeyboardMarkup]:
    settings = await get_owner_settings(session)
    kb_items = await list_knowledge_items(session)
    contacts_count = await count_business_contacts(session)
    pending_drafts = len(await list_pending_drafts(session, limit=50))
    active_pauses = await count_active_pauses(session)
    return (
        _admin_home_text(settings, len(kb_items), contacts_count, pending_drafts, active_pauses),
        _admin_home_keyboard(settings, pending_drafts),
    )


def _voice_model_text(settings: OwnerSettings) -> str:
    speaker = VOICE_SPEAKER_LABELS.get(settings.business_voice_speaker or "dmitry", "🎙 Дмитрий")
    vmode = BIZ_VOICE_MODE_LABELS.get(settings.business_voice_mode or "off", "🔇 Выкл")
    tier = BIZ_TIER_LABELS.get(settings.business_model_tier or "fast", "⚡ Быстрая")
    return (
        "<b>🎙 Живой нейроголос и модель (Business)</b>\n\n"
        f"• <b>Нейроголос (Azure Neural):</b> {speaker}\n"
        f"• <b>Авто-озвучка в личке:</b> {vmode}\n"
        f"• <b>Скорость модели в личке:</b> {tier}\n\n"
        "<i>Нажмите «🔊 Тест голоса», чтобы сразу прослушать выбранный голос.</i>"
    )


def _voice_model_keyboard(settings: OwnerSettings) -> InlineKeyboardMarkup:
    def _m(active: bool, label: str) -> str:
        return f"• {label} ✓" if active else label

    sp = settings.business_voice_speaker or "dmitry"
    vm = settings.business_voice_mode or "off"
    tier = settings.business_model_tier or "fast"
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=_m(sp == "dmitry", "🎙 Дмитрий (муж.)"), callback_data="adm_biz_sp:dmitry"),
                InlineKeyboardButton(text=_m(sp == "svetlana", "🎙 Светлана (жен.)"), callback_data="adm_biz_sp:svetlana"),
            ],
            [
                InlineKeyboardButton(text="🔊 Тест голоса", callback_data="adm_voice_test"),
            ],
            [
                InlineKeyboardButton(text=_m(vm == "off", "🔇 Выкл"), callback_data="adm_biz_vm:off"),
                InlineKeyboardButton(text=_m(vm == "short", "🔉 Короткие"), callback_data="adm_biz_vm:short"),
                InlineKeyboardButton(text=_m(vm == "always", "🔊 Всегда"), callback_data="adm_biz_vm:always"),
            ],
            [
                InlineKeyboardButton(text=_m(tier == "fast", "⚡ Быстрая (~1с)"), callback_data="adm_biz_tier:fast"),
                InlineKeyboardButton(text=_m(tier == "smart", "🧠 Умная"), callback_data="adm_biz_tier:smart"),
            ],
            [InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home")],
        ]
    )


def _contact_card_text(profile: ContactProfile, paused: bool) -> str:
    role_label = CONTACT_ROLE_LABELS.get(profile.contact_role, profile.contact_role)
    uname = f" (@{html.escape(profile.username)})" if profile.username else ""
    note = html.escape(profile.owner_note) if profile.owner_note else "<i>не задана</i>"
    memory = html.escape(profile.memory_summary) if profile.memory_summary else "<i>ещё не сформировано</i>"
    pause_str = "⏸ На паузе" if paused else "▶️ Активен"
    return (
        f"<b>👤 Контакт: {html.escape(profile.full_name)}</b>{uname}\n"
        f"ID: <code>{profile.chat_id}</code>\n"
        f"• <b>Статус:</b> {pause_str}\n"
        f"• <b>Роль:</b> {role_label}\n"
        f"• <b>Заметка:</b> {note}\n\n"
        f"<b>🧠 Долгосрочное досье:</b>\n{memory}"
    )


def _contact_card_keyboard(profile: ContactProfile, paused: bool) -> InlineKeyboardMarkup:
    cid = profile.chat_id

    def _r(code: str, label: str) -> InlineKeyboardButton:
        txt = f"• {label} ✓" if profile.contact_role == code else label
        return InlineKeyboardButton(text=txt, callback_data=f"biz_role:{cid}:{code}")

    pause_row = (
        [
            InlineKeyboardButton(text="▶️ Снять паузу", callback_data=f"biz_resume:{cid}"),
            InlineKeyboardButton(text="📝 Заметка", callback_data=f"adm_note_set:{cid}"),
        ]
        if paused
        else [
            InlineKeyboardButton(text="⏸ Пауза 1ч", callback_data=f"biz_pause:{cid}:60"),
            InlineKeyboardButton(text="🛑 Навсегда", callback_data=f"biz_pause:{cid}:0"),
            InlineKeyboardButton(text="📝 Заметка", callback_data=f"adm_note_set:{cid}"),
        ]
    )

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="✍️ Ответить клиенту", callback_data=f"biz_reply:{cid}")],
            pause_row,
            [_r("default", "🟢 Обычный"), _r("client", "💼 Клиент"), _r("friend", "😎 Друг")],
            [_r("vip", "⭐ VIP"), _r("draft", "📝 Черновик"), _r("ignore", "🚫 Игнор")],
            [
                InlineKeyboardButton(text="🔄 Обновить досье", callback_data=f"adm_refresh_mem:{cid}"),
                InlineKeyboardButton(text="⬅️ К чатам", callback_data="adm_chats:0"),
            ],
        ]
    )


def _has_armed_admin_input(message: Message) -> bool:
    if not message.from_user:
        return False
    uid = message.from_user.id
    return uid in ADMIN_INPUT_STATE or uid in PENDING_OWNER_REPLIES


# ---- Guided single-message input interceptor ----

@admin_router.message(Command("cancel"))
async def cmd_cancel_action(message: Message) -> None:
    uid = message.from_user.id
    had = uid in ADMIN_INPUT_STATE or uid in PENDING_OWNER_REPLIES
    ADMIN_INPUT_STATE.pop(uid, None)
    PENDING_OWNER_REPLIES.pop(uid, None)
    await message.answer("✖️ Действие отменено." if had else "ℹ️ Нет активного действия для отмены.")


@admin_router.message(F.text, ~F.text.startswith("/"), _has_armed_admin_input)
async def handle_armed_admin_input(
    message: Message, session: AsyncSession, bot: Bot, config: Config
) -> None:
    owner_id = message.from_user.id
    text = (message.text or "").strip()
    if not text:
        return

    # Support legacy PENDING_OWNER_REPLIES dict as well as ADMIN_INPUT_STATE
    if owner_id in PENDING_OWNER_REPLIES:
        target_chat_id = PENDING_OWNER_REPLIES.pop(owner_id)
        mode, target_id = "reply", target_chat_id
    else:
        mode, target_id = ADMIN_INPUT_STATE.pop(owner_id)

    if mode == "reply" and target_id is not None:
        profile = await get_contact_profile(session, target_id)
        if not profile or not profile.business_connection_id:
            await message.answer("❌ Не найдено активное Business-подключение для этого контакта.")
            return
        try:
            await bot.send_message(
                chat_id=target_id,
                text=text,
                business_connection_id=profile.business_connection_id,
            )
            await save_message(
                session=session,
                telegram_id=target_id,
                text="",
                bot_reply=text,
                role="owner",
                is_business=True,
                is_error=False,
            )
            if config.business_auto_pause_minutes > 0:
                await pause_business_chat(session, target_id, minutes=config.business_auto_pause_minutes)
            await message.answer(
                f"✅ Сообщение отправлено контакту <b>{html.escape(profile.full_name)}</b> "
                f"(пауза бота {config.business_auto_pause_minutes} мин).",
                parse_mode=ParseMode.HTML,
            )
        except Exception as e:
            logger.error("Failed to send direct owner reply to %s: %s", target_id, e)
            await message.answer(f"❌ Ошибка отправки: {html.escape(str(e)[:200])}", parse_mode=ParseMode.HTML)
        return

    if mode == "afk":
        await update_owner_settings(session, afk_status=text[:500], afk_until=None)
        home_text, home_kb = await _render_admin_home(session)
        await message.answer(
            f"🌙 AFK-статус установлен: <code>{html.escape(text[:500])}</code>\n\n{home_text}",
            parse_mode=ParseMode.HTML,
            reply_markup=home_kb,
        )
        return

    if mode == "kb_add":
        item = await add_knowledge_item(session, text)
        await message.answer(
            f"✅ Добавлено в базу знаний (<code>#{item.id}</code>):\n{html.escape(item.content)}",
            parse_mode=ParseMode.HTML,
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(text="➕ Ещё факт", callback_data="adm_kb_add"),
                        InlineKeyboardButton(text="📚 База знаний", callback_data="adm_kb"),
                    ]
                ]
            ),
        )
        return

    if mode == "note" and target_id is not None:
        await get_or_create_contact_profile(session, target_id)
        profile = await update_contact_profile(
            session,
            target_id,
            owner_note=None if text.lower() in ("clear", "off", "-") else text[:1000],
        )
        if profile:
            paused = await is_business_chat_paused(session, target_id)
            await message.answer(
                _contact_card_text(profile, paused),
                parse_mode=ParseMode.HTML,
                reply_markup=_contact_card_keyboard(profile, paused),
            )
        return

    if mode == "search":
        results = await search_messages(session, text, limit=15)
        safe_q = html.escape(text)
        if not results:
            await message.answer(
                f"🔍 По запросу «{safe_q}» ничего не найдено.",
                parse_mode=ParseMode.HTML,
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[[InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home")]]
                ),
            )
            return
        lines = [f"<b>🔍 Результаты по «{safe_q}» ({len(results)}):</b>\n"]
        for msg, user in results:
            date = msg.created_at.strftime("%d.%m %H:%M") if msg.created_at else ""
            name = html.escape(user.full_name if user else f"ID {msg.telegram_id}")
            preview = html.escape((msg.text or msg.bot_reply or "")[:75].replace("\n", " "))
            lines.append(f"• <code>[{date}]</code> <b>{name}</b> (<code>{msg.telegram_id}</code>): {preview}")
        await message.answer(
            "\n".join(lines)[:3800],
            parse_mode=ParseMode.HTML,
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(text="🔍 Новый поиск", callback_data="adm_search"),
                        InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home"),
                    ]
                ]
            ),
        )


# ---- Slash commands ----

@admin_router.message(Command("admin"))
async def cmd_admin(message: Message, session: AsyncSession) -> None:
    text, kb = await _render_admin_home(session)
    await message.answer(text, parse_mode=ParseMode.HTML, reply_markup=kb)


@admin_router.message(Command("afk"))
async def cmd_afk(message: Message, session: AsyncSession) -> None:
    parts = (message.text or "").split(maxsplit=1)
    arg = parts[1].strip() if len(parts) > 1 else ""

    if not arg:
        settings = await get_owner_settings(session)
        current = get_active_afk_status(settings)
        status_line = f"Текущий статус: <code>{html.escape(current)}</code>" if current else "AFK-статус сейчас не задан."
        await message.answer(
            f"<b>🌙 AFK-статус для Business-ответов</b>\n\n{status_line}\n\n"
            "Задать: <code>/afk За рулём до 19:00</code>\n"
            "Снять: <code>/afk off</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    if arg.lower() in ("off", "clear", "выкл", "снять", "нет"):
        await update_owner_settings(session, afk_status=None, afk_until=None)
        await message.answer("☀️ AFK-статус снят.")
        return

    await update_owner_settings(session, afk_status=arg[:500], afk_until=None)
    await message.answer(
        f"🌙 AFK-статус установлен:\n<code>{html.escape(arg[:500])}</code>\n\n"
        "Бот будет естественно учитывать его в Business-переписке.",
        parse_mode=ParseMode.HTML,
    )


@admin_router.message(Command("kb"))
async def cmd_kb(message: Message, session: AsyncSession) -> None:
    parts = (message.text or "").split(maxsplit=2)
    action = parts[1].lower() if len(parts) > 1 else "list"

    if action == "add" and len(parts) >= 3:
        item = await add_knowledge_item(session, parts[2])
        await message.answer(
            f"✅ Добавлено в базу знаний (<code>#{item.id}</code>):\n{html.escape(item.content)}",
            parse_mode=ParseMode.HTML,
        )
        return

    if action in ("del", "delete", "rm") and len(parts) >= 3:
        try:
            item_id = int(parts[2].strip())
        except ValueError:
            await message.answer("❌ Укажите числовой ID: <code>/kb del 1</code>", parse_mode=ParseMode.HTML)
            return
        ok = await delete_knowledge_item(session, item_id)
        await message.answer("🗑 Запись удалена." if ok else "❌ Запись с таким ID не найдена.")
        return

    if action == "clear":
        removed = await clear_knowledge_items(session)
        await message.answer(f"🧹 База знаний очищена (удалено записей: {removed}).")
        return

    items = await list_knowledge_items(session)
    if not items:
        await message.answer(
            "<b>📚 База знаний пуста</b>\n\n"
            "Добавляйте факты о себе, прайс, график, ссылки:\n"
            "<code>/kb add Разрабатываю Telegram-ботов, старт от 30 000 ₽</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="➕ Добавить факт", callback_data="adm_kb_add")]]
            ),
        )
        return

    lines = [f"<b>📚 База знаний ({len(items)}):</b>\n"]
    for item in items:
        lines.append(f"• <code>#{item.id}</code> — {html.escape(item.content)}")
    for chunk in split_telegram_text("\n".join(lines), limit=3800):
        await message.answer(chunk, parse_mode=ParseMode.HTML)


@admin_router.message(Command("note"))
async def cmd_note(message: Message, session: AsyncSession) -> None:
    parts = (message.text or "").split(maxsplit=2)
    if len(parts) < 3:
        await message.answer(
            "📝 Использование:\n<code>/note &lt;chat_id&gt; &lt;заметка о контакте&gt;</code>",
            parse_mode=ParseMode.HTML,
        )
        return
    try:
        chat_id = int(parts[1])
    except ValueError:
        await message.answer("❌ <code>chat_id</code> должен быть числом.", parse_mode=ParseMode.HTML)
        return

    note_text = parts[2].strip()
    await get_or_create_contact_profile(session, chat_id)
    await update_contact_profile(
        session,
        chat_id,
        owner_note=None if note_text.lower() in ("clear", "off", "-") else note_text[:1000],
    )
    await message.answer(f"📝 Заметка для контакта <code>{chat_id}</code> сохранена.", parse_mode=ParseMode.HTML)


@admin_router.message(Command("digest"))
async def cmd_digest(
    message: Message, session: AsyncSession, ai: AIClient, bot: Bot
) -> None:
    parts = (message.text or "").split(maxsplit=1)
    hours = 24
    if len(parts) > 1:
        try:
            hours = max(1, min(168, int(parts[1].strip())))
        except ValueError:
            pass

    async with keep_typing(bot, message.chat.id, action=ChatAction.TYPING):
        rows = await get_recent_business_messages(session, hours=hours)
        digest_text = await generate_daily_digest(ai, rows)

    await send_formatted_reply(
        message,
        f"**📊 Дайджест Business-лички за {hours} ч.**\n\n{digest_text}",
        use_html=True,
    )


# ---- Admin Panel Callbacks ----

@admin_router.callback_query(F.data == "adm_home")
async def cb_adm_home(callback: CallbackQuery, session: AsyncSession) -> None:
    text, kb = await _render_admin_home(session)
    await _safe_edit(callback, text, kb)
    await callback.answer()


@admin_router.callback_query(F.data.startswith("adm_toggle:"))
async def cb_adm_toggle(callback: CallbackQuery, session: AsyncSession) -> None:
    field = callback.data.split(":", 1)[1]
    settings = await get_owner_settings(session)
    if field == "draft_new_contacts":
        await update_owner_settings(session, draft_new_contacts=not settings.draft_new_contacts)
    elif field == "spam_filter_enabled":
        await update_owner_settings(session, spam_filter_enabled=not settings.spam_filter_enabled)
    elif field == "alerts_enabled":
        await update_owner_settings(session, alerts_enabled=not settings.alerts_enabled)
    text, kb = await _render_admin_home(session)
    await _safe_edit(callback, text, kb)
    await callback.answer("Обновлено")


@admin_router.callback_query(F.data == "adm_afk_set")
async def cb_adm_afk_set(callback: CallbackQuery) -> None:
    ADMIN_INPUT_STATE[callback.from_user.id] = ("afk", None)
    await callback.answer()
    await callback.message.answer(
        "🌙 Напишите текст AFK-статуса следующим сообщением (например: <i>За рулём до 19:00</i>).\n"
        "<i>Для отмены нажмите /cancel</i>",
        parse_mode=ParseMode.HTML,
    )


@admin_router.callback_query(F.data == "adm_afk_off")
async def cb_adm_afk_off(callback: CallbackQuery, session: AsyncSession) -> None:
    await update_owner_settings(session, afk_status=None, afk_until=None)
    text, kb = await _render_admin_home(session)
    await _safe_edit(callback, text, kb)
    await callback.answer("AFK-статус снят")


@admin_router.callback_query(F.data == "adm_voice_model")
async def cb_adm_voice_model(callback: CallbackQuery, session: AsyncSession) -> None:
    settings = await get_owner_settings(session)
    await _safe_edit(callback, _voice_model_text(settings), _voice_model_keyboard(settings))
    await callback.answer()


@admin_router.callback_query(F.data.startswith("adm_biz_sp:"))
async def cb_adm_biz_speaker(callback: CallbackQuery, session: AsyncSession) -> None:
    speaker = callback.data.split(":", 1)[1]
    settings = await update_owner_settings(session, business_voice_speaker=speaker)
    await _safe_edit(callback, _voice_model_text(settings), _voice_model_keyboard(settings))
    await callback.answer("Голос обновлён")


@admin_router.callback_query(F.data.startswith("adm_biz_vm:"))
async def cb_adm_biz_vmode(callback: CallbackQuery, session: AsyncSession) -> None:
    vmode = callback.data.split(":", 1)[1]
    settings = await update_owner_settings(session, business_voice_mode=vmode)
    await _safe_edit(callback, _voice_model_text(settings), _voice_model_keyboard(settings))
    await callback.answer("Режим озвучки обновлён")


@admin_router.callback_query(F.data.startswith("adm_biz_tier:"))
async def cb_adm_biz_tier(callback: CallbackQuery, session: AsyncSession) -> None:
    tier = callback.data.split(":", 1)[1]
    settings = await update_owner_settings(session, business_model_tier=tier)
    await _safe_edit(callback, _voice_model_text(settings), _voice_model_keyboard(settings))
    await callback.answer("Режим модели обновлён")


@admin_router.callback_query(F.data == "adm_voice_test")
async def cb_adm_voice_test(callback: CallbackQuery, session: AsyncSession, bot: Bot) -> None:
    settings = await get_owner_settings(session)
    speaker = settings.business_voice_speaker or "dmitry"
    sample = (
        "Привет! Я Дмитрий, твой обновлённый живой нейроголос. Теперь звучу естественно и без робота."
        if speaker == "dmitry"
        else "Привет! Я Светлана, твой обновлённый живой нейроголос. Теперь звучу естественно и мягко."
    )
    await callback.answer("🎙 Синтезирую пример...")
    ok = await send_voice_reply(callback.message, bot, sample, speaker=speaker)
    if not ok:
        await callback.message.answer("⚠️ Не удалось синтезировать тестовый голос.")


@admin_router.callback_query(F.data == "adm_kb")
async def cb_adm_kb(callback: CallbackQuery, session: AsyncSession) -> None:
    items = await list_knowledge_items(session)
    buttons: list[list[InlineKeyboardButton]] = [
        [InlineKeyboardButton(text="➕ Добавить факт", callback_data="adm_kb_add")]
    ]
    if not items:
        text = "<b>📚 База знаний пуста</b>\n\nНажмите «➕ Добавить факт», чтобы добавить прайс, ссылки или график."
    else:
        lines = [f"<b>📚 База знаний ({len(items)}):</b>\n"]
        del_row: list[InlineKeyboardButton] = []
        for item in items[:20]:
            lines.append(f"• <code>#{item.id}</code> — {html.escape(item.content[:110])}")
            del_row.append(InlineKeyboardButton(text=f"🗑 #{item.id}", callback_data=f"adm_kb_del:{item.id}"))
            if len(del_row) == 4:
                buttons.append(del_row)
                del_row = []
        if del_row:
            buttons.append(del_row)
        text = "\n".join(lines)
    buttons.append([InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home")])
    await _safe_edit(callback, text, InlineKeyboardMarkup(inline_keyboard=buttons))
    await callback.answer()


@admin_router.callback_query(F.data == "adm_kb_add")
async def cb_adm_kb_add(callback: CallbackQuery) -> None:
    ADMIN_INPUT_STATE[callback.from_user.id] = ("kb_add", None)
    await callback.answer()
    await callback.message.answer(
        "📚 Напишите факт для базы знаний следующим сообщением.\n<i>Отмена: /cancel</i>",
        parse_mode=ParseMode.HTML,
    )


@admin_router.callback_query(F.data.startswith("adm_kb_del:"))
async def cb_adm_kb_del(callback: CallbackQuery, session: AsyncSession) -> None:
    item_id = int(callback.data.split(":", 1)[1])
    await delete_knowledge_item(session, item_id)
    await cb_adm_kb(callback, session)


@admin_router.callback_query(F.data == "adm_stats")
async def cb_adm_stats(callback: CallbackQuery, session: AsyncSession) -> None:
    stats = await get_stats(session)
    active_pauses = await count_active_pauses(session)
    pending_drafts = len(await list_pending_drafts(session, limit=50))
    lines = [
        "<b>📈 Статистика бота</b>\n",
        f"👥 Пользователей: <b>{stats['total_users']}</b>",
        f"💬 Всего сообщений: <b>{stats['total_messages']}</b>",
        f"💼 Business-сообщений: <b>{stats['business_messages']}</b>",
        f"⏸ Чатов на паузе: <b>{active_pauses}</b>",
        f"📝 Ожидающих черновиков: <b>{pending_drafts}</b>",
        f"⚠️ Ошибок LLM: <b>{stats['error_messages']}</b>",
    ]
    if stats["media_counts"]:
        lines.append("\n<b>📎 Медиа:</b>")
        for mtype, cnt in stats["media_counts"].items():
            lines.append(f"  • {html.escape(str(mtype))}: <b>{cnt}</b>")
    await _safe_edit(
        callback,
        "\n".join(lines),
        InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home")]]
        ),
    )
    await callback.answer()


@admin_router.callback_query(F.data == "adm_search")
async def cb_adm_search(callback: CallbackQuery) -> None:
    ADMIN_INPUT_STATE[callback.from_user.id] = ("search", None)
    await callback.answer()
    await callback.message.answer(
        "🔍 Напишите текст или имя для поиска по перепискам следующим сообщением.\n<i>Отмена: /cancel</i>",
        parse_mode=ParseMode.HTML,
    )


@admin_router.callback_query(F.data == "adm_drafts")
async def cb_adm_drafts(callback: CallbackQuery, session: AsyncSession) -> None:
    drafts = await list_pending_drafts(session, limit=10)
    if not drafts:
        await _safe_edit(
            callback,
            "<b>📝 Ожидающих черновиков нет.</b>\n\nВключите роль «📝 Черновик» у контакта или «Черн. новым» в админке.",
            InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home")]]
            ),
        )
        await callback.answer()
        return

    buttons = [
        [
            InlineKeyboardButton(
                text=f"📝 #{d.id} {d.peer_name[:20]}: {d.draft_text[:18]}...",
                callback_data=f"adm_draft_open:{d.id}",
            )
        ]
        for d in drafts
    ]
    buttons.append([InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home")])
    await _safe_edit(
        callback,
        f"<b>📝 Ожидающие черновики ({len(drafts)}):</b>",
        InlineKeyboardMarkup(inline_keyboard=buttons),
    )
    await callback.answer()


@admin_router.callback_query(F.data.startswith("adm_draft_open:"))
async def cb_adm_draft_open(callback: CallbackQuery, session: AsyncSession) -> None:
    draft_id = int(callback.data.split(":", 1)[1])
    draft = await get_business_draft(session, draft_id)
    if not draft or draft.status != "pending":
        await callback.answer("Черновик уже обработан", show_alert=True)
        return
    text = (
        f"<b>📝 Черновик ответа #{draft.id}</b>\n"
        f"👤 <b>{html.escape(draft.peer_name)}</b> · <code>{draft.chat_id}</code>\n\n"
        f"<b>Сообщение клиента:</b>\n<blockquote>{html.escape(draft.incoming_text[:400])}</blockquote>\n"
        f"<b>Предложенный ответ:</b>\n{html.escape(draft.draft_text[:1500])}"
    )
    await _safe_edit(callback, text, build_draft_keyboard(draft.id))
    await callback.answer()


@admin_router.callback_query(F.data == "adm_digest")
async def cb_adm_digest(
    callback: CallbackQuery, session: AsyncSession, ai: AIClient, bot: Bot
) -> None:
    await callback.answer("⏳ Формирую дайджест...")
    async with keep_typing(bot, callback.message.chat.id, action=ChatAction.TYPING):
        rows = await get_recent_business_messages(session, hours=24)
        digest_text = await generate_daily_digest(ai, rows)
    await send_formatted_reply(
        callback.message,
        f"**📊 Дайджест Business-лички за 24 ч.**\n\n{digest_text}",
        use_html=True,
    )


@admin_router.callback_query(F.data.startswith("adm_chats"))
async def cb_adm_chats(callback: CallbackQuery, session: AsyncSession) -> None:
    parts = callback.data.split(":", 1)
    page = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    total = await count_business_contacts(session)
    contacts = await list_business_contacts(session, limit=CHATS_PER_PAGE, offset=page * CHATS_PER_PAGE)

    if not contacts and page == 0:
        await _safe_edit(
            callback,
            "<b>💬 Business-чатов пока нет.</b>\n\nОни появятся автоматически, когда вам напишут в личку.",
            InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home")]]
            ),
        )
        await callback.answer()
        return

    buttons = []
    for c in contacts:
        paused = await is_business_chat_paused(session, c.chat_id)
        badge = "⏸" if paused else ROLE_BADGE.get(c.contact_role, "🟢")
        label = f"{badge} {c.full_name[:30]}"
        buttons.append([InlineKeyboardButton(text=label, callback_data=f"adm_chat:{c.chat_id}")])

    nav_row: list[InlineKeyboardButton] = []
    if page > 0:
        nav_row.append(InlineKeyboardButton(text="⬅️ Пред.", callback_data=f"adm_chats:{page - 1}"))
    if (page + 1) * CHATS_PER_PAGE < total:
        nav_row.append(InlineKeyboardButton(text="След. ➡️", callback_data=f"adm_chats:{page + 1}"))
    if nav_row:
        buttons.append(nav_row)
    buttons.append([InlineKeyboardButton(text="⬅️ В админку", callback_data="adm_home")])

    total_pages = max(1, (total + CHATS_PER_PAGE - 1) // CHATS_PER_PAGE)
    await _safe_edit(
        callback,
        f"<b>💬 Business-чаты ({total}) · стр. {page + 1}/{total_pages}:</b>\n"
        "<i>Нажмите на контакт для управления ролью, паузой, заметкой и досье.</i>",
        InlineKeyboardMarkup(inline_keyboard=buttons),
    )
    await callback.answer()


@admin_router.callback_query(F.data.startswith("adm_chat:"))
async def cb_adm_chat_card(callback: CallbackQuery, session: AsyncSession) -> None:
    chat_id = int(callback.data.split(":", 1)[1])
    profile = await get_contact_profile(session, chat_id)
    if not profile:
        await callback.answer("Контакт не найден", show_alert=True)
        return
    paused = await is_business_chat_paused(session, chat_id)
    await _safe_edit(callback, _contact_card_text(profile, paused), _contact_card_keyboard(profile, paused))
    await callback.answer()


@admin_router.callback_query(F.data.startswith("adm_note_set:"))
async def cb_adm_note_set(callback: CallbackQuery) -> None:
    chat_id = int(callback.data.split(":", 1)[1])
    ADMIN_INPUT_STATE[callback.from_user.id] = ("note", chat_id)
    await callback.answer()
    await callback.message.answer(
        f"📝 Напишите заметку для контакта <code>{chat_id}</code> следующим сообщением "
        "(или <code>-</code> чтобы очистить).\n<i>Отмена: /cancel</i>",
        parse_mode=ParseMode.HTML,
    )


@admin_router.callback_query(F.data.startswith("adm_refresh_mem:"))
async def cb_adm_refresh_mem(
    callback: CallbackQuery,
    session_factory: async_sessionmaker[AsyncSession],
    ai: AIClient,
) -> None:
    chat_id = int(callback.data.split(":", 1)[1])
    await callback.answer("🧠 Обновляю досье в фоне...")
    asyncio.create_task(refresh_contact_memory_bg(session_factory, ai, chat_id))


@admin_router.callback_query(F.data.startswith("biz_pause:"))
async def cb_biz_pause(callback: CallbackQuery, session: AsyncSession) -> None:
    _, cid_s, min_s = callback.data.split(":", 2)
    chat_id, minutes = int(cid_s), int(min_s)
    if minutes <= 0:
        await pause_business_chat(session, chat_id, permanent=True)
        toast = "🛑 Пауза навсегда включена"
    else:
        await pause_business_chat(session, chat_id, minutes=minutes)
        toast = f"⏸ Пауза на {minutes} мин включена"
    profile = await get_contact_profile(session, chat_id)
    await callback.answer(toast)
    if profile and callback.message and callback.message.text and "👤 Контакт:" in callback.message.text:
        await _safe_edit(callback, _contact_card_text(profile, True), _contact_card_keyboard(profile, True))


@admin_router.callback_query(F.data.startswith("biz_resume:"))
async def cb_biz_resume(callback: CallbackQuery, session: AsyncSession) -> None:
    chat_id = int(callback.data.split(":", 1)[1])
    await resume_business_chat(session, chat_id)
    profile = await get_contact_profile(session, chat_id)
    await callback.answer("▶️ Автоответы возобновлены")
    if profile and callback.message and callback.message.text and "👤 Контакт:" in callback.message.text:
        await _safe_edit(callback, _contact_card_text(profile, False), _contact_card_keyboard(profile, False))


@admin_router.callback_query(F.data.startswith("biz_role:"))
async def cb_biz_role(callback: CallbackQuery, session: AsyncSession) -> None:
    _, cid_s, role = callback.data.split(":", 2)
    chat_id = int(cid_s)
    if role not in VALID_CONTACT_ROLES:
        await callback.answer("Неизвестная роль", show_alert=True)
        return
    await get_or_create_contact_profile(session, chat_id)
    profile = await update_contact_profile(session, chat_id, contact_role=role)
    await callback.answer(f"Роль: {CONTACT_ROLE_LABELS.get(role, role)}")
    if profile and callback.message and callback.message.text and "👤 Контакт:" in callback.message.text:
        paused = await is_business_chat_paused(session, chat_id)
        await _safe_edit(callback, _contact_card_text(profile, paused), _contact_card_keyboard(profile, paused))


@admin_router.callback_query(F.data.startswith("biz_reply:"))
async def cb_biz_reply(callback: CallbackQuery, session: AsyncSession) -> None:
    chat_id = int(callback.data.split(":", 1)[1])
    profile = await get_contact_profile(session, chat_id)
    if not profile or not profile.business_connection_id:
        await callback.answer("Нет активного Business-подключения для чата", show_alert=True)
        return
    ADMIN_INPUT_STATE[callback.from_user.id] = ("reply", chat_id)
    await callback.answer("✍️ Напишите ответ следующим сообщением")
    await callback.message.answer(
        f"✍️ Напишите следующее сообщение — оно будет отправлено от вашего имени контакту "
        f"<b>{html.escape(profile.full_name)}</b> (<code>{chat_id}</code>).\n"
        "<i>Для отмены нажмите /cancel</i>",
        parse_mode=ParseMode.HTML,
    )


# ---- Draft / Approve Mode callbacks ----

@admin_router.callback_query(F.data.startswith("draft_send:"))
async def cb_draft_send(callback: CallbackQuery, session: AsyncSession, bot: Bot) -> None:
    draft_id = int(callback.data.split(":", 1)[1])
    draft = await get_business_draft(session, draft_id)
    if not draft or draft.status != "pending":
        await callback.answer("Черновик уже обработан или не найден", show_alert=True)
        return

    try:
        await bot.send_message(
            chat_id=draft.chat_id,
            text=draft.draft_text,
            business_connection_id=draft.business_connection_id,
        )
        await save_message(
            session=session,
            telegram_id=draft.chat_id,
            text=draft.incoming_text,
            bot_reply=draft.draft_text,
            role="conversation",
            is_business=True,
            is_error=False,
        )
        await update_business_draft(session, draft_id, status="sent")
        await _safe_edit(
            callback,
            f"✅ <b>Черновик #{draft.id} отправлен контакту {html.escape(draft.peer_name)}:</b>\n\n"
            f"{html.escape(draft.draft_text[:1500])}",
        )
        await callback.answer("✅ Отправлено!")
    except Exception as e:
        logger.error("Failed to send draft #%s: %s", draft_id, e)
        await callback.answer(f"Ошибка отправки: {str(e)[:120]}", show_alert=True)


@admin_router.callback_query(F.data.startswith("draft_cancel:"))
async def cb_draft_cancel(callback: CallbackQuery, session: AsyncSession) -> None:
    draft_id = int(callback.data.split(":", 1)[1])
    draft = await get_business_draft(session, draft_id)
    if not draft or draft.status != "pending":
        await callback.answer("Черновик уже обработан", show_alert=True)
        return
    await update_business_draft(session, draft_id, status="cancelled")
    await _safe_edit(
        callback,
        f"❌ <b>Черновик #{draft.id} ({html.escape(draft.peer_name)}) отменён.</b>",
    )
    await callback.answer("Отменено")


@admin_router.callback_query(F.data.startswith("draft_rw:"))
async def cb_draft_rewrite(
    callback: CallbackQuery, session: AsyncSession, ai: AIClient
) -> None:
    _, id_s, style = callback.data.split(":", 2)
    draft_id = int(id_s)
    draft = await get_business_draft(session, draft_id)
    if not draft or draft.status != "pending":
        await callback.answer("Черновик уже обработан", show_alert=True)
        return

    await callback.answer("🔄 Переписываю черновик...")
    rewritten = await rewrite_draft_text(
        ai,
        incoming_text=draft.incoming_text,
        current_draft=draft.draft_text,
        style=style,
    )
    if not rewritten:
        await callback.message.answer("⚠️ Не удалось переписать черновик, попробуйте ещё раз.")
        return

    updated = await update_business_draft(session, draft_id, draft_text=rewritten)
    if updated:
        await _safe_edit(
            callback,
            f"<b>📝 Черновик ответа #{updated.id}</b> (переписан)\n"
            f"👤 <b>{html.escape(updated.peer_name)}</b> · <code>{updated.chat_id}</code>\n\n"
            f"<b>Сообщение клиента:</b>\n<blockquote>{html.escape(updated.incoming_text[:400])}</blockquote>\n"
            f"<b>Предложенный ответ:</b>\n{html.escape(updated.draft_text[:1500])}",
            build_draft_keyboard(updated.id),
        )
