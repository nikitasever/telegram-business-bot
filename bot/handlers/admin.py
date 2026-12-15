"""Interactive Business Pro admin dashboard (/admin, /afk, /kb, /note, /digest) + draft/alert actions."""

import asyncio
import html
import logging

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction, ParseMode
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
    delete_knowledge_item,
    get_active_afk_status,
    get_business_draft,
    get_contact_profile,
    get_or_create_contact_profile,
    get_owner_settings,
    get_recent_business_messages,
    is_business_chat_paused,
    list_business_contacts,
    list_knowledge_items,
    pause_business_chat,
    resume_business_chat,
    save_message,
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

logger = logging.getLogger(__name__)

router = Router(name="business_admin_root")

admin_router = Router(name="business_admin")
admin_router.message.filter(AdminOnlyFilter())
admin_router.callback_query.filter(AdminOnlyFilter())

denied_router = Router(name="business_admin_denied")

ADMIN_PRO_COMMANDS = ("admin", "afk", "kb", "note", "digest")

# In-memory armed direct-reply targets: owner_user_id -> business peer chat_id
PENDING_OWNER_REPLIES: dict[int, int] = {}

ROLE_BADGE = {
    "default": "🟢",
    "client": "💼",
    "friend": "😎",
    "vip": "⭐",
    "draft": "📝",
    "ignore": "🚫",
}


@denied_router.message(Command(*ADMIN_PRO_COMMANDS))
async def cmd_admin_pro_denied(message: Message) -> None:
    await message.answer("⛔ Эта команда доступна только администратору бота.")


router.include_router(admin_router)
router.include_router(denied_router)


def _admin_home_text(settings: OwnerSettings, kb_count: int, contacts_count: int) -> str:
    afk = get_active_afk_status(settings)
    afk_str = f"🌙 <code>{html.escape(afk)}</code>" if afk else "☀️ Не задан"
    return (
        "<b>🛠 Панель управления Telegram Business</b>\n\n"
        f"• <b>AFK-статус:</b> {afk_str}\n"
        f"• <b>Черновики для новых контактов:</b> {'✅ ВКЛ' if settings.draft_new_contacts else '❌ ВЫКЛ'}\n"
        f"• <b>Антиспам-фильтр:</b> {'✅ ВКЛ' if settings.spam_filter_enabled else '❌ ВЫКЛ'}\n"
        f"• <b>Уведомления о важном:</b> {'✅ ВКЛ' if settings.alerts_enabled else '❌ ВЫКЛ'}\n"
        f"• <b>База знаний (/kb):</b> <b>{kb_count}</b> записей\n"
        f"• <b>Business-контактов:</b> <b>{contacts_count}</b>\n\n"
        "<i>Команды: /afk &lt;текст&gt;, /kb add &lt;факт&gt;, /note &lt;chat_id&gt; &lt;текст&gt;, /digest</i>"
    )


def _admin_home_keyboard(settings: OwnerSettings) -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton(text="💬 Business-чаты", callback_data="adm_chats"),
            InlineKeyboardButton(text="📊 Дайджест 24ч", callback_data="adm_digest"),
        ],
        [
            InlineKeyboardButton(
                text=f"📝 Черновики новым: {'ВКЛ' if settings.draft_new_contacts else 'ВЫКЛ'}",
                callback_data="adm_toggle:draft_new_contacts",
            ),
            InlineKeyboardButton(
                text=f"🛡 Антиспам: {'ВКЛ' if settings.spam_filter_enabled else 'ВЫКЛ'}",
                callback_data="adm_toggle:spam_filter_enabled",
            ),
        ],
        [
            InlineKeyboardButton(
                text=f"🔔 Алерты: {'ВКЛ' if settings.alerts_enabled else 'ВЫКЛ'}",
                callback_data="adm_toggle:alerts_enabled",
            ),
            InlineKeyboardButton(text="📚 База знаний", callback_data="adm_kb"),
        ],
    ]
    if get_active_afk_status(settings):
        rows.append([InlineKeyboardButton(text="☀️ Снять AFK-статус", callback_data="adm_afk_off")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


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
        f"• <b>Заметка (/note):</b> {note}\n\n"
        f"<b>🧠 Долгосрочное досье:</b>\n{memory}"
    )


def _contact_card_keyboard(profile: ContactProfile, paused: bool) -> InlineKeyboardMarkup:
    cid = profile.chat_id

    def _r(code: str, label: str) -> InlineKeyboardButton:
        txt = f"• {label} ✓" if profile.contact_role == code else label
        return InlineKeyboardButton(text=txt, callback_data=f"biz_role:{cid}:{code}")

    pause_btn = (
        InlineKeyboardButton(text="▶️ Снять паузу", callback_data=f"biz_resume:{cid}")
        if paused
        else InlineKeyboardButton(text="⏸ Пауза 1ч", callback_data=f"biz_pause:{cid}:60")
    )

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="✍️ Ответить клиенту", callback_data=f"biz_reply:{cid}"),
                pause_btn,
            ],
            [_r("default", "🟢 Обычный"), _r("client", "💼 Клиент"), _r("friend", "😎 Друг")],
            [_r("vip", "⭐ VIP"), _r("draft", "📝 Черновик"), _r("ignore", "🚫 Игнор")],
            [
                InlineKeyboardButton(text="🔄 Обновить досье", callback_data=f"adm_refresh_mem:{cid}"),
                InlineKeyboardButton(text="⬅️ К чатам", callback_data="adm_chats"),
            ],
        ]
    )


# ---- Direct reply interceptor when owner clicked "✍️ Ответить клиенту" ----

@admin_router.message(Command("cancel"))
async def cmd_cancel_reply(message: Message) -> None:
    if message.from_user and message.from_user.id in PENDING_OWNER_REPLIES:
        PENDING_OWNER_REPLIES.pop(message.from_user.id, None)
        await message.answer("✖️ Режим ответа клиенту отменён.")
    else:
        await message.answer("ℹ️ Нет активного действия для отмены.")


@admin_router.message(
    F.text,
    ~F.text.startswith("/"),
    lambda msg: bool(msg.from_user and msg.from_user.id in PENDING_OWNER_REPLIES),
)
async def handle_armed_owner_reply(
    message: Message, session: AsyncSession, bot: Bot, config: Config
) -> None:
    owner_id = message.from_user.id
    target_chat_id = PENDING_OWNER_REPLIES.pop(owner_id, None)
    if target_chat_id is None:
        return

    profile = await get_contact_profile(session, target_chat_id)
    if not profile or not profile.business_connection_id:
        await message.answer("❌ Не найдено активное Business-подключение для этого контакта.")
        return

    reply_text = (message.text or "").strip()
    if not reply_text:
        return

    try:
        await bot.send_message(
            chat_id=target_chat_id,
            text=reply_text,
            business_connection_id=profile.business_connection_id,
        )
        await save_message(
            session=session,
            telegram_id=target_chat_id,
            text="",
            bot_reply=reply_text,
            role="owner",
            is_business=True,
            is_error=False,
        )
        if config.business_auto_pause_minutes > 0:
            await pause_business_chat(
                session, target_chat_id, minutes=config.business_auto_pause_minutes
            )
        await message.answer(
            f"✅ Сообщение отправлено контакту <b>{html.escape(profile.full_name)}</b> "
            f"(автоответы в этом чате поставлены на паузу на {config.business_auto_pause_minutes} мин).",
            parse_mode=ParseMode.HTML,
        )
    except Exception as e:
        logger.error("Failed to send direct owner reply to %s: %s", target_chat_id, e)
        await message.answer(f"❌ Не удалось отправить сообщение клиенту: {html.escape(str(e)[:200])}", parse_mode=ParseMode.HTML)


# ---- Slash commands ----

@admin_router.message(Command("admin"))
async def cmd_admin(message: Message, session: AsyncSession) -> None:
    settings = await get_owner_settings(session)
    kb_items = await list_knowledge_items(session)
    contacts = await list_business_contacts(session, limit=50)
    await message.answer(
        _admin_home_text(settings, len(kb_items), len(contacts)),
        parse_mode=ParseMode.HTML,
        reply_markup=_admin_home_keyboard(settings),
    )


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
            "<code>/kb add Разрабатываю Telegram-ботов, старт от 30 000 ₽</code>\n"
            "<code>/kb del &lt;id&gt;</code> — удалить запись",
            parse_mode=ParseMode.HTML,
        )
        return

    lines = [f"<b>📚 База знаний ({len(items)}):</b>\n"]
    for item in items:
        lines.append(f"• <code>#{item.id}</code> — {html.escape(item.content)}")
    lines.append("\n<i>Добавить: /kb add &lt;факт&gt; · Удалить: /kb del &lt;id&gt;</i>")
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


# ---- Admin & Alert & Draft Callbacks ----

@admin_router.callback_query(F.data == "adm_home")
async def cb_adm_home(callback: CallbackQuery, session: AsyncSession) -> None:
    settings = await get_owner_settings(session)
    kb_items = await list_knowledge_items(session)
    contacts = await list_business_contacts(session, limit=50)
    await callback.message.edit_text(
        _admin_home_text(settings, len(kb_items), len(contacts)),
        parse_mode=ParseMode.HTML,
        reply_markup=_admin_home_keyboard(settings),
    )
    await callback.answer()


@admin_router.callback_query(F.data.startswith("adm_toggle:"))
async def cb_adm_toggle(callback: CallbackQuery, session: AsyncSession) -> None:
    field = callback.data.split(":", 1)[1]
    settings = await get_owner_settings(session)
    if field == "draft_new_contacts":
        settings = await update_owner_settings(session, draft_new_contacts=not settings.draft_new_contacts)
    elif field == "spam_filter_enabled":
        settings = await update_owner_settings(session, spam_filter_enabled=not settings.spam_filter_enabled)
    elif field == "alerts_enabled":
        settings = await update_owner_settings(session, alerts_enabled=not settings.alerts_enabled)
    kb_items = await list_knowledge_items(session)
    contacts = await list_business_contacts(session, limit=50)
    await callback.message.edit_text(
        _admin_home_text(settings, len(kb_items), len(contacts)),
        parse_mode=ParseMode.HTML,
        reply_markup=_admin_home_keyboard(settings),
    )
    await callback.answer("Обновлено")


@admin_router.callback_query(F.data == "adm_afk_off")
async def cb_adm_afk_off(callback: CallbackQuery, session: AsyncSession) -> None:
    settings = await update_owner_settings(session, afk_status=None, afk_until=None)
    kb_items = await list_knowledge_items(session)
    contacts = await list_business_contacts(session, limit=50)
    await callback.message.edit_text(
        _admin_home_text(settings, len(kb_items), len(contacts)),
        parse_mode=ParseMode.HTML,
        reply_markup=_admin_home_keyboard(settings),
    )
    await callback.answer("AFK-статус снят")


@admin_router.callback_query(F.data == "adm_kb")
async def cb_adm_kb(callback: CallbackQuery, session: AsyncSession) -> None:
    items = await list_knowledge_items(session)
    if not items:
        text = (
            "<b>📚 База знаний пуста</b>\n\n"
            "Добавьте факты командой:\n<code>/kb add Ваш факт или прайс</code>"
        )
    else:
        lines = [f"<b>📚 База знаний ({len(items)}):</b>\n"]
        for item in items[:25]:
            lines.append(f"• <code>#{item.id}</code> — {html.escape(item.content[:120])}")
        lines.append("\n<i>/kb add &lt;текст&gt; · /kb del &lt;id&gt;</i>")
        text = "\n".join(lines)
    await callback.message.edit_text(
        text,
        parse_mode=ParseMode.HTML,
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text="⬅️ Назад", callback_data="adm_home")]]
        ),
    )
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


@admin_router.callback_query(F.data == "adm_chats")
async def cb_adm_chats(callback: CallbackQuery, session: AsyncSession) -> None:
    contacts = await list_business_contacts(session, limit=15)
    if not contacts:
        await callback.message.edit_text(
            "<b>💬 Business-чатов пока нет.</b>\n\nОни появятся автоматически, когда вам напишут в личку.",
            parse_mode=ParseMode.HTML,
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="⬅️ Назад", callback_data="adm_home")]]
            ),
        )
        await callback.answer()
        return

    buttons = []
    for c in contacts:
        paused = await is_business_chat_paused(session, c.chat_id)
        badge = "⏸" if paused else ROLE_BADGE.get(c.contact_role, "🟢")
        label = f"{badge} {c.full_name[:28]}"
        buttons.append([InlineKeyboardButton(text=label, callback_data=f"adm_chat:{c.chat_id}")])
    buttons.append([InlineKeyboardButton(text="⬅️ Назад", callback_data="adm_home")])

    await callback.message.edit_text(
        "<b>💬 Последние Business-чаты:</b>\n<i>Нажмите на контакт для управления ролью, паузой и досье.</i>",
        parse_mode=ParseMode.HTML,
        reply_markup=InlineKeyboardMarkup(inline_keyboard=buttons),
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
    await callback.message.edit_text(
        _contact_card_text(profile, paused),
        parse_mode=ParseMode.HTML,
        reply_markup=_contact_card_keyboard(profile, paused),
    )
    await callback.answer()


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
    await pause_business_chat(session, chat_id, minutes=minutes)
    profile = await get_contact_profile(session, chat_id)
    await callback.answer(f"⏸ Пауза на {minutes} мин включена")
    if profile and callback.message and callback.message.text and "👤 Контакт:" in callback.message.text:
        await callback.message.edit_text(
            _contact_card_text(profile, True),
            parse_mode=ParseMode.HTML,
            reply_markup=_contact_card_keyboard(profile, True),
        )


@admin_router.callback_query(F.data.startswith("biz_resume:"))
async def cb_biz_resume(callback: CallbackQuery, session: AsyncSession) -> None:
    chat_id = int(callback.data.split(":", 1)[1])
    await resume_business_chat(session, chat_id)
    profile = await get_contact_profile(session, chat_id)
    await callback.answer("▶️ Автоответы возобновлены")
    if profile and callback.message and callback.message.text and "👤 Контакт:" in callback.message.text:
        await callback.message.edit_text(
            _contact_card_text(profile, False),
            parse_mode=ParseMode.HTML,
            reply_markup=_contact_card_keyboard(profile, False),
        )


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
        await callback.message.edit_text(
            _contact_card_text(profile, paused),
            parse_mode=ParseMode.HTML,
            reply_markup=_contact_card_keyboard(profile, paused),
        )


@admin_router.callback_query(F.data.startswith("biz_reply:"))
async def cb_biz_reply(callback: CallbackQuery, session: AsyncSession) -> None:
    chat_id = int(callback.data.split(":", 1)[1])
    profile = await get_contact_profile(session, chat_id)
    if not profile or not profile.business_connection_id:
        await callback.answer("Нет активного Business-подключения для чата", show_alert=True)
        return
    PENDING_OWNER_REPLIES[callback.from_user.id] = chat_id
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
        await callback.message.edit_text(
            f"✅ <b>Черновик #{draft.id} отправлен контакту {html.escape(draft.peer_name)}:</b>\n\n"
            f"{html.escape(draft.draft_text[:1500])}",
            parse_mode=ParseMode.HTML,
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
    await callback.message.edit_text(
        f"❌ <b>Черновик #{draft.id} ({html.escape(draft.peer_name)}) отменён.</b>",
        parse_mode=ParseMode.HTML,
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
        await callback.message.edit_text(
            f"<b>📝 Черновик ответа #{updated.id}</b> (переписан)\n"
            f"👤 <b>{html.escape(updated.peer_name)}</b> · <code>{updated.chat_id}</code>\n\n"
            f"<b>Сообщение клиента:</b>\n<blockquote>{html.escape(updated.incoming_text[:400])}</blockquote>\n"
            f"<b>Предложенный ответ:</b>\n{html.escape(updated.draft_text[:1500])}",
            parse_mode=ParseMode.HTML,
            reply_markup=build_draft_keyboard(updated.id),
        )
