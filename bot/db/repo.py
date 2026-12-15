from datetime import datetime, timedelta, timezone

from sqlalchemy import func as sqla_func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from bot.db.models import BusinessChatPause, BusinessConnectionState, Message, User

VALID_VOICE_MODES = {"off", "short", "always"}
VALID_PERSONAS = {"assistant", "business", "friendly", "coder"}


def _escape_like(value: str) -> str:
    """Escape SQL LIKE wildcard characters to prevent wildcard injection."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


async def get_or_create_user(
    session: AsyncSession,
    telegram_id: int,
    username: str | None,
    full_name: str,
    default_voice_mode: str = "off",
) -> User:
    result = await session.execute(select(User).where(User.telegram_id == telegram_id))
    user = result.scalar_one_or_none()

    if user is None:
        user = User(
            telegram_id=telegram_id,
            username=username,
            full_name=full_name or "Пользователь",
            voice_mode=default_voice_mode if default_voice_mode in VALID_VOICE_MODES else "off",
        )
        session.add(user)
        try:
            await session.commit()
            await session.refresh(user)
            return user
        except IntegrityError:
            await session.rollback()
            result = await session.execute(select(User).where(User.telegram_id == telegram_id))
            user = result.scalar_one()

    changed = False
    if user.username != username:
        user.username = username
        changed = True
    if full_name and user.full_name != full_name:
        user.full_name = full_name
        changed = True
    if changed:
        await session.commit()

    return user


async def update_user_settings(
    session: AsyncSession,
    telegram_id: int,
    *,
    voice_mode: str | None = None,
    memes_enabled: bool | None = None,
    persona: str | None = None,
) -> User | None:
    result = await session.execute(select(User).where(User.telegram_id == telegram_id))
    user = result.scalar_one_or_none()
    if user is None:
        return None

    if voice_mode is not None and voice_mode in VALID_VOICE_MODES:
        user.voice_mode = voice_mode
    if memes_enabled is not None:
        user.memes_enabled = memes_enabled
    if persona is not None and persona in VALID_PERSONAS:
        user.persona = persona

    await session.commit()
    return user


async def clear_user_context(session: AsyncSession, telegram_id: int) -> None:
    result = await session.execute(select(User).where(User.telegram_id == telegram_id))
    user = result.scalar_one_or_none()
    if user is not None:
        user.context_cleared_at = datetime.now(timezone.utc)
        await session.commit()


async def save_message(
    session: AsyncSession,
    telegram_id: int,
    text: str,
    bot_reply: str,
    *,
    role: str = "conversation",
    media_type: str | None = None,
    file_id: str | None = None,
    file_name: str | None = None,
    is_business: bool = False,
    is_error: bool = False,
) -> Message:
    msg = Message(
        telegram_id=telegram_id,
        role=role,
        text=text,
        bot_reply=bot_reply,
        media_type=media_type,
        file_id=file_id,
        file_name=file_name,
        is_business=is_business,
        is_error=is_error,
        created_at=datetime.now(timezone.utc),
    )
    session.add(msg)
    await session.commit()
    await session.refresh(msg)
    return msg


async def get_message_by_id(
    session: AsyncSession, message_id: int, telegram_id: int
) -> Message | None:
    result = await session.execute(
        select(Message).where(Message.id == message_id, Message.telegram_id == telegram_id)
    )
    return result.scalar_one_or_none()


async def get_user_history(session: AsyncSession, telegram_id: int, limit: int = 10) -> list[Message]:
    result = await session.execute(
        select(Message)
        .where(Message.telegram_id == telegram_id, Message.role == "conversation")
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
    )
    return list(result.scalars().all())


async def get_chat_context(
    session: AsyncSession,
    telegram_id: int,
    *,
    limit: int = 24,
    max_chars: int = 12000,
    cleared_after: datetime | None = None,
) -> list[dict[str, str]]:
    """
    Build LLM chat history within a strict character budget.
    Excludes failed fallback replies (`is_error=True`) and messages prior to `cleared_after`.
    Preserves manual owner replies in Business mode (`role='owner'`) as assistant turns.
    """
    stmt = select(Message).where(
        Message.telegram_id == telegram_id,
        Message.is_error.is_(False),
    )
    if cleared_after is not None:
        stmt = stmt.where(Message.created_at > cleared_after)

    result = await session.execute(
        stmt.order_by(Message.created_at.desc(), Message.id.desc()).limit(limit)
    )
    recent_desc = list(result.scalars().all())

    selected_pairs: list[list[dict[str, str]]] = []
    total_chars = 0

    for msg in recent_desc:
        turns: list[dict[str, str]] = []
        if msg.role == "owner":
            content = (msg.bot_reply or msg.text or "").strip()
            if content:
                turns.append({"role": "assistant", "content": content[:2000]})
        else:
            user_text = (msg.text or "").strip()
            bot_text = (msg.bot_reply or "").strip()
            if user_text:
                turns.append({"role": "user", "content": user_text[:2500]})
            if bot_text:
                turns.append({"role": "assistant", "content": bot_text[:2500]})

        turn_chars = sum(len(t["content"]) for t in turns)
        if turns and total_chars + turn_chars > max_chars and selected_pairs:
            break
        if turns:
            selected_pairs.append(turns)
            total_chars += turn_chars

    chat_history: list[dict[str, str]] = []
    for turns in reversed(selected_pairs):
        chat_history.extend(turns)
    return chat_history


# ---- Business connection & pause state ----

async def upsert_business_connection(
    session: AsyncSession,
    connection_id: str,
    owner_user_id: int,
    user_chat_id: int,
    is_enabled: bool,
    can_reply: bool,
) -> BusinessConnectionState:
    result = await session.execute(
        select(BusinessConnectionState).where(
            BusinessConnectionState.connection_id == connection_id
        )
    )
    conn = result.scalar_one_or_none()
    if conn is None:
        conn = BusinessConnectionState(
            connection_id=connection_id,
            owner_user_id=owner_user_id,
            user_chat_id=user_chat_id,
            is_enabled=is_enabled,
            can_reply=can_reply,
        )
        session.add(conn)
    else:
        conn.owner_user_id = owner_user_id
        conn.user_chat_id = user_chat_id
        conn.is_enabled = is_enabled
        conn.can_reply = can_reply
    await session.commit()
    return conn


async def get_business_connection(
    session: AsyncSession, connection_id: str
) -> BusinessConnectionState | None:
    result = await session.execute(
        select(BusinessConnectionState).where(
            BusinessConnectionState.connection_id == connection_id
        )
    )
    return result.scalar_one_or_none()


async def is_business_owner(session: AsyncSession, user_id: int) -> bool:
    result = await session.execute(
        select(BusinessConnectionState.id)
        .where(BusinessConnectionState.owner_user_id == user_id)
        .limit(1)
    )
    return result.scalar_one_or_none() is not None


async def pause_business_chat(
    session: AsyncSession,
    chat_id: int,
    *,
    minutes: int | None = None,
    permanent: bool = False,
) -> BusinessChatPause:
    result = await session.execute(
        select(BusinessChatPause).where(BusinessChatPause.chat_id == chat_id)
    )
    pause = result.scalar_one_or_none()
    paused_until = (
        None if permanent else datetime.now(timezone.utc) + timedelta(minutes=minutes or 30)
    )
    if pause is None:
        pause = BusinessChatPause(
            chat_id=chat_id,
            paused_until=paused_until,
            permanently_paused=permanent,
        )
        session.add(pause)
    else:
        pause.paused_until = paused_until
        pause.permanently_paused = permanent
    await session.commit()
    return pause


async def resume_business_chat(session: AsyncSession, chat_id: int) -> bool:
    result = await session.execute(
        select(BusinessChatPause).where(BusinessChatPause.chat_id == chat_id)
    )
    pause = result.scalar_one_or_none()
    if pause is None:
        return False
    await session.delete(pause)
    await session.commit()
    return True


async def is_business_chat_paused(session: AsyncSession, chat_id: int) -> bool:
    result = await session.execute(
        select(BusinessChatPause).where(BusinessChatPause.chat_id == chat_id)
    )
    pause = result.scalar_one_or_none()
    if pause is None:
        return False
    if pause.permanently_paused:
        return True
    if pause.paused_until is None:
        return False
    paused_until = pause.paused_until
    if paused_until.tzinfo is None:
        paused_until = paused_until.replace(tzinfo=timezone.utc)
    return paused_until > datetime.now(timezone.utc)


# ---- Admin search & analytics ----

async def search_messages(
    session: AsyncSession, query: str, limit: int = 20
) -> list[tuple[Message, User | None]]:
    pattern = f"%{_escape_like(query)}%"
    result = await session.execute(
        select(Message, User)
        .outerjoin(User, Message.telegram_id == User.telegram_id)
        .where(
            or_(
                Message.text.ilike(pattern, escape="\\"),
                Message.bot_reply.ilike(pattern, escape="\\"),
            )
        )
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
    )
    return list(result.all())


async def search_media(
    session: AsyncSession, media_type: str, limit: int = 20
) -> list[tuple[Message, User | None]]:
    result = await session.execute(
        select(Message, User)
        .outerjoin(User, Message.telegram_id == User.telegram_id)
        .where(Message.media_type == media_type)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
    )
    return list(result.all())


async def search_by_user(session: AsyncSession, username: str, limit: int = 20) -> list[Message]:
    pattern = f"%{_escape_like(username)}%"
    result = await session.execute(
        select(Message)
        .join(User, Message.telegram_id == User.telegram_id)
        .where(
            or_(
                User.username.ilike(pattern, escape="\\"),
                User.full_name.ilike(pattern, escape="\\"),
            )
        )
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
    )
    return list(result.scalars().all())


async def get_all_users(session: AsyncSession, limit: int = 200) -> list[User]:
    result = await session.execute(
        select(User).order_by(User.created_at.desc(), User.id.desc()).limit(limit)
    )
    return list(result.scalars().all())


async def get_stats(session: AsyncSession) -> dict:
    total_msgs = await session.execute(select(sqla_func.count(Message.id)))
    total_users = await session.execute(select(sqla_func.count(User.id)))
    business_msgs = await session.execute(
        select(sqla_func.count(Message.id)).where(Message.is_business.is_(True))
    )
    error_msgs = await session.execute(
        select(sqla_func.count(Message.id)).where(Message.is_error.is_(True))
    )
    media_counts = await session.execute(
        select(Message.media_type, sqla_func.count(Message.id))
        .where(Message.media_type.isnot(None))
        .group_by(Message.media_type)
    )

    return {
        "total_messages": total_msgs.scalar() or 0,
        "total_users": total_users.scalar() or 0,
        "business_messages": business_msgs.scalar() or 0,
        "error_messages": error_msgs.scalar() or 0,
        "media_counts": {row[0]: row[1] for row in media_counts.all()},
    }
