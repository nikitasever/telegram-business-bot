import html
import logging

from aiogram import Router
from aiogram.enums import ParseMode
from aiogram.filters import BaseFilter, Command
from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.config import Config
from bot.db.repo import (
    get_all_users,
    get_stats,
    is_business_owner,
    pause_business_chat,
    resume_business_chat,
    search_by_user,
    search_media,
    search_messages,
)
from bot.formatting import split_telegram_text

router = Router()
logger = logging.getLogger(__name__)

MEDIA_EMOJI = {
    "photo": "🖼",
    "video": "🎥",
    "voice": "🎤",
    "audio": "🎵",
    "document": "📄",
}


class AdminOnlyFilter(BaseFilter):
    """Fail-closed authorization: allows only configured ADMIN_IDS or verified Business owners."""

    async def __call__(
        self,
        message: Message,
        config: Config,
        session: AsyncSession | None = None,
    ) -> bool:
        if not message.from_user:
            return False
        user_id = message.from_user.id
        if user_id in config.admin_ids:
            return True
        if session is not None and await is_business_owner(session, user_id):
            return True
        logger.warning(
            "Unauthorized admin command attempt by user_id=%s (%s): %s",
            user_id,
            message.from_user.username,
            (message.text or "")[:64],
        )
        return False


ADMIN_COMMAND_NAMES = ("search", "find", "user", "users", "stats", "pause", "resume")

admin_router = Router(name="admin_search")
admin_router.message.filter(AdminOnlyFilter())

denied_router = Router(name="admin_search_denied")


@denied_router.message(Command(*ADMIN_COMMAND_NAMES))
async def cmd_admin_denied(message: Message) -> None:
    await message.answer("⛔ Эта команда доступна только администратору бота.")


router.include_router(admin_router)
router.include_router(denied_router)


async def _send_html_chunks(message: Message, text: str) -> None:
    for chunk in split_telegram_text(text, limit=3800):
        await message.answer(chunk, parse_mode=ParseMode.HTML)


@admin_router.message(Command("search"))
async def cmd_search(message: Message, session: AsyncSession) -> None:
    """Admin: search messages by text: /search <query>"""
    query = (message.text or "").split(maxsplit=1)
    query_str = query[1].strip() if len(query) > 1 else ""
    if not query_str:
        await message.answer(
            "<b>🔍 Админ-команды поиска и управления:</b>\n\n"
            "/search &lt;текст&gt; — поиск по сообщениям\n"
            "/find photo|video|voice|audio|document — поиск медиа\n"
            "/user &lt;имя&gt; — сообщения пользователя\n"
            "/users — все пользователи\n"
            "/stats — статистика бота\n"
            "/pause &lt;chat_id&gt; [минуты|forever] — пауза автоответов в Business-чате\n"
            "/resume &lt;chat_id&gt; — возобновить автоответы",
            parse_mode=ParseMode.HTML,
        )
        return

    results = await search_messages(session, query_str)
    safe_q = html.escape(query_str)
    if not results:
        await message.answer(f"🔍 По запросу «{safe_q}» ничего не найдено.", parse_mode=ParseMode.HTML)
        return

    lines = [f"<b>🔍 Результаты по «{safe_q}» ({len(results)}):</b>\n"]
    for msg, user in results:
        date = msg.created_at.strftime("%d.%m.%Y %H:%M") if msg.created_at else ""
        name = html.escape(user.full_name if user else f"ID {msg.telegram_id}")
        media_icon = MEDIA_EMOJI.get(msg.media_type or "", "")
        preview = html.escape((msg.text or msg.bot_reply or "")[:70].replace("\n", " "))
        lines.append(f"{media_icon} <code>[{date}]</code> <b>{name}</b> (<code>{msg.telegram_id}</code>):\n   {preview}")

    await _send_html_chunks(message, "\n".join(lines))


@admin_router.message(Command("find"))
async def cmd_find(message: Message, session: AsyncSession) -> None:
    """Admin: find media by type: /find photo|video|voice|audio|document"""
    parts = (message.text or "").split(maxsplit=1)
    media_type = parts[1].strip().lower() if len(parts) > 1 else ""

    valid_types = {
        "photo": "фото",
        "video": "видео",
        "voice": "голосовые",
        "audio": "аудио",
        "document": "документы",
    }

    if media_type not in valid_types:
        await message.answer(
            "<b>📎 Укажите тип медиа:</b>\n\n"
            "/find photo — фото\n"
            "/find video — видео\n"
            "/find voice — голосовые\n"
            "/find audio — аудио\n"
            "/find document — документы",
            parse_mode=ParseMode.HTML,
        )
        return

    results = await search_media(session, media_type)
    if not results:
        await message.answer(f"📎 {valid_types[media_type].capitalize()} не найдены.")
        return

    lines = [f"<b>{MEDIA_EMOJI.get(media_type, '📎')} Найдено {valid_types[media_type]}: {len(results)}</b>\n"]
    for msg, user in results:
        date = msg.created_at.strftime("%d.%m.%Y %H:%M") if msg.created_at else ""
        name = html.escape(user.full_name if user else f"ID {msg.telegram_id}")
        preview = html.escape(msg.text[:60].replace("\n", " "))
        file_info = f" [<code>{html.escape(msg.file_name)}</code>]" if msg.file_name else ""
        lines.append(f"<code>[{date}]</code> <b>{name}</b>{file_info}:\n   {preview}")

    await _send_html_chunks(message, "\n".join(lines))

    for msg, _ in results[:5]:
        if not msg.file_id:
            continue
        try:
            if media_type == "photo":
                await message.answer_photo(msg.file_id)
            elif media_type == "video":
                await message.answer_video(msg.file_id)
            elif media_type == "voice":
                await message.answer_voice(msg.file_id)
            elif media_type == "audio":
                await message.answer_audio(msg.file_id)
            elif media_type == "document":
                await message.answer_document(msg.file_id)
        except Exception as e:
            logger.warning("Failed to send media %s: %s", msg.file_id, e)


@admin_router.message(Command("user"))
async def cmd_user(message: Message, session: AsyncSession) -> None:
    """Admin: search messages by user name/username."""
    parts = (message.text or "").split(maxsplit=1)
    username = parts[1].strip() if len(parts) > 1 else ""
    if not username:
        await message.answer("👤 Укажите имя или username:\n<code>/user Иван</code>", parse_mode=ParseMode.HTML)
        return

    results = await search_by_user(session, username)
    safe_u = html.escape(username)
    if not results:
        await message.answer(f"👤 Сообщения от «{safe_u}» не найдены.", parse_mode=ParseMode.HTML)
        return

    lines = [f"<b>👤 Сообщения от «{safe_u}» ({len(results)}):</b>\n"]
    for msg in results:
        date = msg.created_at.strftime("%d.%m.%Y %H:%M") if msg.created_at else ""
        media_icon = MEDIA_EMOJI.get(msg.media_type or "", "")
        preview = html.escape((msg.text or msg.bot_reply or "")[:70].replace("\n", " "))
        lines.append(f"{media_icon} <code>[{date}]</code> ({msg.role}): {preview}")

    await _send_html_chunks(message, "\n".join(lines))


@admin_router.message(Command("users"))
async def cmd_users(message: Message, session: AsyncSession) -> None:
    """Admin: list users (safely chunked for Telegram limits)."""
    users = await get_all_users(session, limit=200)
    if not users:
        await message.answer("👥 Пока нет пользователей.")
        return

    lines = [f"<b>👥 Пользователи ({len(users)}):</b>\n"]
    for u in users:
        date = u.created_at.strftime("%d.%m.%Y") if u.created_at else ""
        uname = f" @{html.escape(u.username)}" if u.username else ""
        lines.append(f"• <b>{html.escape(u.full_name)}</b>{uname} — <code>{u.telegram_id}</code> (с {date})")

    await _send_html_chunks(message, "\n".join(lines))


@admin_router.message(Command("stats"))
async def cmd_stats(message: Message, session: AsyncSession) -> None:
    """Admin: show bot statistics."""
    stats = await get_stats(session)

    lines = [
        "<b>📊 Статистика бота:</b>\n",
        f"👥 Пользователей: <b>{stats['total_users']}</b>",
        f"💬 Всего сообщений: <b>{stats['total_messages']}</b>",
        f"💼 Из них Business: <b>{stats['business_messages']}</b>",
        f"⚠️ Ошибок LLM: <b>{stats['error_messages']}</b>",
    ]

    if stats["media_counts"]:
        lines.append("\n<b>📎 Медиа:</b>")
        for mtype, count in stats["media_counts"].items():
            emoji = MEDIA_EMOJI.get(mtype, "📎")
            lines.append(f"   {emoji} {html.escape(str(mtype))}: <b>{count}</b>")

    await message.answer("\n".join(lines), parse_mode=ParseMode.HTML)


@admin_router.message(Command("pause"))
async def cmd_pause(message: Message, session: AsyncSession) -> None:
    """Admin: pause Business auto-replies for a specific client chat_id."""
    parts = (message.text or "").split()
    if len(parts) < 2:
        await message.answer(
            "⏸ Использование:\n<code>/pause &lt;chat_id&gt; [минуты|forever]</code>",
            parse_mode=ParseMode.HTML,
        )
        return
    try:
        chat_id = int(parts[1])
    except ValueError:
        await message.answer("❌ <code>chat_id</code> должен быть числом.", parse_mode=ParseMode.HTML)
        return

    arg = parts[2].lower() if len(parts) >= 3 else "60"
    if arg == "forever":
        await pause_business_chat(session, chat_id, permanent=True)
        await message.answer(f"⏸ Автоответы в чате <code>{chat_id}</code> отключены до /resume.", parse_mode=ParseMode.HTML)
        return

    try:
        minutes = max(1, int(arg))
    except ValueError:
        await message.answer("❌ Укажите число минут или <code>forever</code>.", parse_mode=ParseMode.HTML)
        return

    await pause_business_chat(session, chat_id, minutes=minutes)
    await message.answer(
        f"⏸ Автоответы в чате <code>{chat_id}</code> поставлены на паузу на <b>{minutes} мин</b>.",
        parse_mode=ParseMode.HTML,
    )


@admin_router.message(Command("resume"))
async def cmd_resume(message: Message, session: AsyncSession) -> None:
    """Admin: resume Business auto-replies for a specific client chat_id."""
    parts = (message.text or "").split()
    if len(parts) < 2:
        await message.answer("▶️ Использование:\n<code>/resume &lt;chat_id&gt;</code>", parse_mode=ParseMode.HTML)
        return
    try:
        chat_id = int(parts[1])
    except ValueError:
        await message.answer("❌ <code>chat_id</code> должен быть числом.", parse_mode=ParseMode.HTML)
        return

    resumed = await resume_business_chat(session, chat_id)
    if resumed:
        await message.answer(f"▶️ Автоответы в чате <code>{chat_id}</code> возобновлены.", parse_mode=ParseMode.HTML)
    else:
        await message.answer(f"ℹ️ Чат <code>{chat_id}</code> не был на паузе.", parse_mode=ParseMode.HTML)
