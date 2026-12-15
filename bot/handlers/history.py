import html

from aiogram import Router
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.db.repo import get_user_history

router = Router()

MEDIA_BADGE = {
    "photo": "🖼 ",
    "video": "🎥 ",
    "voice": "🎤 ",
    "audio": "🎵 ",
    "document": "📄 ",
}


@router.message(Command("history"))
async def cmd_history(message: Message, session: AsyncSession) -> None:
    messages = await get_user_history(session, message.from_user.id, limit=10)

    if not messages:
        await message.answer("📋 У вас пока нет истории обращений.")
        return

    lines = ["<b>📋 Ваши последние обращения:</b>\n"]
    for i, msg in enumerate(reversed(messages), 1):
        date = msg.created_at.strftime("%d.%m.%Y %H:%M") if msg.created_at else ""
        badge = MEDIA_BADGE.get(msg.media_type or "", "")
        preview = html.escape(msg.text[:90].replace("\n", " "))
        lines.append(f"{i}. <code>{date}</code> {badge}{preview}")

    await message.answer("\n".join(lines), parse_mode=ParseMode.HTML)
