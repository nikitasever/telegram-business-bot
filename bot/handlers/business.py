import logging

from aiogram import Bot, Router
from aiogram.types import BusinessConnection, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.ai_client import AIClient
from bot.config import Config
from bot.db.models import BusinessConnectionState
from bot.db.repo import (
    get_business_connection,
    is_business_chat_paused,
    pause_business_chat,
    save_message,
    upsert_business_connection,
)
from bot.memes import MemeClient
from bot.services.conversation import process_incoming_message

router = Router()
logger = logging.getLogger(__name__)


async def _resolve_connection(
    session: AsyncSession, bot: Bot, connection_id: str
) -> BusinessConnectionState | None:
    conn = await get_business_connection(session, connection_id)
    if conn is not None:
        return conn
    try:
        tg_conn = await bot.get_business_connection(connection_id)
        return await upsert_business_connection(
            session=session,
            connection_id=tg_conn.id,
            owner_user_id=tg_conn.user.id,
            user_chat_id=tg_conn.user_chat_id,
            is_enabled=tg_conn.is_enabled,
            can_reply=tg_conn.can_reply,
        )
    except Exception as e:
        logger.warning("Failed to fetch business connection %s: %s", connection_id, e)
        return None


@router.business_connection()
async def handle_business_connection(
    connection: BusinessConnection, session: AsyncSession
) -> None:
    await upsert_business_connection(
        session=session,
        connection_id=connection.id,
        owner_user_id=connection.user.id,
        user_chat_id=connection.user_chat_id,
        is_enabled=connection.is_enabled,
        can_reply=connection.can_reply,
    )
    logger.info(
        "Business connection %s updated: owner=%s enabled=%s can_reply=%s",
        connection.id,
        connection.user.id,
        connection.is_enabled,
        connection.can_reply,
    )


@router.business_message()
async def handle_business_message(
    message: Message,
    session: AsyncSession,
    ai: AIClient,
    bot: Bot,
    memes: MemeClient,
    config: Config,
) -> None:
    if not message.from_user or message.from_user.is_bot:
        return

    conn_id = message.business_connection_id
    if not conn_id:
        return

    conn = await _resolve_connection(session, bot, conn_id)
    if conn is None or not conn.is_enabled or not conn.can_reply:
        logger.debug("Business connection %s inactive or cannot reply; skipping", conn_id)
        return

    peer_chat_id = message.chat.id

    # Owner manually wrote to the client: record in chat history & auto-pause bot in this chat
    if message.from_user.id == conn.owner_user_id:
        owner_text = (message.text or message.caption or "").strip()
        if owner_text:
            await save_message(
                session=session,
                telegram_id=peer_chat_id,
                text="",
                bot_reply=owner_text,
                role="owner",
                is_business=True,
                is_error=False,
            )
        if config.business_auto_pause_minutes > 0:
            await pause_business_chat(
                session,
                peer_chat_id,
                minutes=config.business_auto_pause_minutes,
            )
            logger.info(
                "Owner replied manually in business chat %s; paused bot for %d min",
                peer_chat_id,
                config.business_auto_pause_minutes,
            )
        return

    if await is_business_chat_paused(session, peer_chat_id):
        logger.info("Business chat %s is paused; skipping auto-reply", peer_chat_id)
        return

    peer_full_name = (
        message.chat.full_name
        or message.from_user.full_name
        or "Клиент"
    )
    peer_username = message.chat.username or message.from_user.username

    await process_incoming_message(
        message=message,
        session=session,
        ai=ai,
        bot=bot,
        memes=memes,
        config=config,
        is_business=True,
        peer_id=peer_chat_id,
        peer_username=peer_username,
        peer_full_name=peer_full_name,
    )


@router.edited_business_message()
async def handle_edited_business_message(message: Message) -> None:
    logger.debug(
        "Edited business message in chat %s (msg_id=%s) ignored",
        message.chat.id,
        message.message_id,
    )
