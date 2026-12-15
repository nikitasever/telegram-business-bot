import asyncio
import logging
import time

from aiogram import Bot, Router
from aiogram.enums import ChatAction
from aiogram.types import BufferedInputFile, BusinessConnection, Message
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot.ai_client import AIClient
from bot.config import Config
from bot.db.models import BusinessConnectionState
from bot.db.repo import (
    create_business_draft,
    get_active_afk_status,
    get_business_connection,
    get_chat_context,
    get_or_create_contact_profile,
    get_or_create_user,
    get_owner_settings,
    increment_contact_message_count,
    is_business_chat_paused,
    list_knowledge_items,
    pause_business_chat,
    save_message,
    upsert_business_connection,
)
from bot.formatting import keep_typing, send_formatted_reply
from bot.media import extract_message_content, merge_extracted_contents
from bot.memes import MemeClient
from bot.services.business_intel import (
    SUMMARY_REFRESH_EVERY,
    build_business_system_prompt,
    detect_alert_reason,
    extract_business_control_tags,
    is_obvious_spam,
    refresh_contact_memory_bg,
    send_owner_alert,
    send_owner_draft_card,
)
from bot.services.conversation import send_voice_reply
from bot.services.debouncer import MessageDebouncer
from bot.tts import should_auto_voice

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


async def process_business_batch(
    messages: list[Message],
    *,
    session_factory: async_sessionmaker[AsyncSession],
    ai: AIClient,
    bot: Bot,
    memes: MemeClient,
    config: Config,
    owner_user_id: int,
    conn_id: str,
) -> None:
    """Process a debounced burst (or photo album) of Business messages as a single human-like turn."""
    if not messages:
        return

    started = time.monotonic()
    last_msg = messages[-1]
    peer_chat_id = last_msg.chat.id
    peer_full_name = last_msg.chat.full_name or last_msg.from_user.full_name or "Клиент"
    peer_username = last_msg.chat.username or last_msg.from_user.username

    async with session_factory() as session:
        # Re-check pause in case owner replied manually during the debounce window
        if await is_business_chat_paused(session, peer_chat_id):
            logger.info("Business chat %s paused during debounce; skipping", peer_chat_id)
            return

        contact_profile, is_new_contact = await get_or_create_contact_profile(
            session,
            peer_chat_id,
            business_connection_id=conn_id,
            full_name=peer_full_name,
            username=peer_username,
        )

        # Ignored contacts: completely silent
        if contact_profile.contact_role == "ignore":
            logger.info("Business chat %s is in ignore list; skipping", peer_chat_id)
            return

        owner_settings = await get_owner_settings(session)
        extracted_items = [await extract_message_content(m, bot, ai) for m in messages]
        merged = merge_extracted_contents(extracted_items)
        if not merged.full_text and not merged.images_base64:
            return

        # VIP / close contacts: never auto-reply, optionally notify owner
        if contact_profile.contact_role == "vip":
            await save_message(
                session=session,
                telegram_id=peer_chat_id,
                text=merged.full_text or "(медиа)",
                bot_reply="",
                role="conversation",
                media_type=merged.media_type,
                file_id=merged.file_id,
                file_name=merged.file_name,
                is_business=True,
                is_error=False,
            )
            if owner_settings.alerts_enabled:
                await send_owner_alert(
                    bot,
                    owner_user_id,
                    peer_chat_id=peer_chat_id,
                    peer_name=peer_full_name,
                    peer_username=peer_username,
                    reason="⭐ VIP-контакт написал в личку",
                    incoming_text=merged.full_text or "(медиа)",
                    bot_reply=None,
                )
            return

        # Fast heuristic spam filter on brand-new unknown contacts (saves LLM tokens)
        if owner_settings.spam_filter_enabled and is_obvious_spam(
            merged.full_text, is_new_contact=is_new_contact
        ):
            logger.info("Blocked probable spam from new business contact %s", peer_chat_id)
            return

        user = await get_or_create_user(
            session=session,
            telegram_id=peer_chat_id,
            username=peer_username,
            full_name=peer_full_name,
            default_voice_mode=config.default_voice_mode,
        )
        knowledge_items = await list_knowledge_items(session)
        afk_status = get_active_afk_status(owner_settings)
        system_prompt = build_business_system_prompt(
            contact_profile=contact_profile,
            knowledge_items=knowledge_items,
            afk_status=afk_status,
            owner_timezone=config.owner_timezone,
            memes_enabled=user.memes_enabled,
        )

        chat_history = await get_chat_context(
            session,
            peer_chat_id,
            limit=config.max_context_messages,
            max_chars=config.max_context_chars,
            cleared_after=user.context_cleared_at,
        )

        is_draft_mode = contact_profile.contact_role == "draft" or (
            owner_settings.draft_new_contacts and is_new_contact
        )

        biz_tier = owner_settings.business_model_tier or "fast"
        if is_draft_mode:
            ai_reply = await ai.generate_reply(
                user_message=merged.full_text,
                chat_history=chat_history,
                images_base64=merged.images_base64 or None,
                is_business=True,
                memes_enabled=False,
                model_tier=biz_tier,
                system_prompt_override=system_prompt,
            )
        else:
            async with keep_typing(
                bot,
                peer_chat_id,
                action=ChatAction.TYPING,
                business_connection_id=conn_id,
            ):
                ai_reply = await ai.generate_reply(
                    user_message=merged.full_text,
                    chat_history=chat_history,
                    images_base64=merged.images_base64 or None,
                    is_business=True,
                    memes_enabled=user.memes_enabled,
                    model_tier=biz_tier,
                    system_prompt_override=system_prompt,
                )

        tags = extract_business_control_tags(ai_reply.text)
        if tags.is_spam and owner_settings.spam_filter_enabled:
            logger.info("LLM classified business message from %s as spam; ignoring", peer_chat_id)
            return

        clean_reply = tags.clean_text or "Принял, скоро свяжусь!"

        # Draft / Approve Mode: send draft card to owner instead of replying to client
        if is_draft_mode and not ai_reply.is_error:
            draft = await create_business_draft(
                session,
                chat_id=peer_chat_id,
                business_connection_id=conn_id,
                peer_name=peer_full_name,
                incoming_text=merged.full_text or "(медиа)",
                draft_text=clean_reply,
            )
            await send_owner_draft_card(bot, owner_user_id, draft, peer_username=peer_username)
            logger.info(
                "Created business draft #%s for chat=%s (%d msgs merged)",
                draft.id,
                peer_chat_id,
                len(messages),
            )
            return

        await save_message(
            session=session,
            telegram_id=peer_chat_id,
            text=merged.full_text or "(медиа)",
            bot_reply=clean_reply,
            role="conversation",
            media_type=merged.media_type,
            file_id=merged.file_id,
            file_name=merged.file_name,
            is_business=True,
            is_error=ai_reply.is_error,
        )

        await send_formatted_reply(last_msg, clean_reply, use_html=False)

        total_ms = int((time.monotonic() - started) * 1000)
        logger.info(
            "Handled business batch peer=%s count=%d model=%s role=%s total=%dms",
            peer_chat_id,
            len(messages),
            ai_reply.model_used,
            contact_profile.contact_role,
            total_ms,
        )

        # Optional meme (only for default/friend roles, never on errors)
        if (
            ai_reply.meme_query
            and not ai_reply.is_error
            and user.memes_enabled
            and contact_profile.contact_role in ("default", "friend")
        ):
            try:
                meme_bytes = await memes.get_meme_bytes(ai_reply.meme_query)
                if meme_bytes:
                    meme_file = BufferedInputFile(meme_bytes, filename="meme.jpg")
                    await last_msg.answer_photo(meme_file)
            except Exception as e:
                logger.warning("Failed to send business meme: %s", e)

        # Optional Business neural TTS (configurable live from /admin)
        biz_voice_mode = owner_settings.business_voice_mode or config.business_voice_mode
        if should_auto_voice(clean_reply, biz_voice_mode, is_error=ai_reply.is_error):
            await send_voice_reply(
                last_msg,
                bot,
                clean_reply,
                speaker=owner_settings.business_voice_speaker or "dmitry",
                business_connection_id=conn_id,
            )

        # Smart owner alert for new contacts / leads / urgent topics
        if owner_settings.alerts_enabled:
            alert_reason = detect_alert_reason(
                merged.full_text, tags, is_new_contact=is_new_contact
            )
            if alert_reason:
                await send_owner_alert(
                    bot,
                    owner_user_id,
                    peer_chat_id=peer_chat_id,
                    peer_name=peer_full_name,
                    peer_username=peer_username,
                    reason=alert_reason,
                    incoming_text=merged.full_text or "(медиа)",
                    bot_reply=clean_reply,
                )

        # Periodic background long-term dossier refresh (0 ms latency impact)
        if not ai_reply.is_error:
            msg_count = await increment_contact_message_count(session, peer_chat_id)
            if msg_count >= SUMMARY_REFRESH_EVERY:
                asyncio.create_task(refresh_contact_memory_bg(session_factory, ai, peer_chat_id))


@router.business_message()
async def handle_business_message(
    message: Message,
    session: AsyncSession,
    session_factory: async_sessionmaker[AsyncSession],
    ai: AIClient,
    bot: Bot,
    memes: MemeClient,
    config: Config,
    debouncer: MessageDebouncer,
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
        peer_full_name = message.chat.full_name or f"Чат {peer_chat_id}"
        await get_or_create_contact_profile(
            session,
            peer_chat_id,
            business_connection_id=conn_id,
            full_name=peer_full_name,
            username=message.chat.username,
        )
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

    key = f"{conn_id}:{peer_chat_id}"

    async def _flush(batch: list[Message]) -> None:
        await process_business_batch(
            batch,
            session_factory=session_factory,
            ai=ai,
            bot=bot,
            memes=memes,
            config=config,
            owner_user_id=conn.owner_user_id,
            conn_id=conn_id,
        )

    await debouncer.enqueue(key, message, _flush)


@router.edited_business_message()
async def handle_edited_business_message(message: Message) -> None:
    logger.debug(
        "Edited business message in chat %s (msg_id=%s) ignored",
        message.chat.id,
        message.message_id,
    )
