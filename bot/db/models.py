from datetime import datetime

from sqlalchemy import BigInteger, Boolean, DateTime, Index, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    telegram_id: Mapped[int] = mapped_column(BigInteger, unique=True, index=True)
    username: Mapped[str | None] = mapped_column(String(255), nullable=True)
    full_name: Mapped[str] = mapped_column(String(255))
    voice_mode: Mapped[str] = mapped_column(String(16), default="off", server_default="off")
    voice_speaker: Mapped[str] = mapped_column(String(16), default="dmitry", server_default="dmitry")
    model_tier: Mapped[str] = mapped_column(String(16), default="smart", server_default="smart")
    memes_enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    persona: Mapped[str] = mapped_column(String(32), default="assistant", server_default="assistant")
    context_cleared_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_messages_tg_created", "telegram_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    telegram_id: Mapped[int] = mapped_column(BigInteger, index=True)
    role: Mapped[str] = mapped_column(
        String(16), default="conversation", server_default="conversation"
    )  # conversation | owner
    text: Mapped[str] = mapped_column(Text)
    bot_reply: Mapped[str] = mapped_column(Text, default="", server_default="")
    media_type: Mapped[str | None] = mapped_column(String(20), nullable=True, index=True)
    file_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    file_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_business: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    is_error: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class BusinessConnectionState(Base):
    __tablename__ = "business_connections"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    connection_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    owner_user_id: Mapped[int] = mapped_column(BigInteger, index=True)
    user_chat_id: Mapped[int] = mapped_column(BigInteger)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    can_reply: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class BusinessChatPause(Base):
    __tablename__ = "business_chat_pauses"

    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    paused_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    permanently_paused: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class OwnerSettings(Base):
    """Singleton global owner settings for Telegram Business mode."""

    __tablename__ = "owner_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)  # always 1
    afk_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    afk_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    draft_new_contacts: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    spam_filter_enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    alerts_enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    business_voice_mode: Mapped[str] = mapped_column(String(16), default="off", server_default="off")
    business_voice_speaker: Mapped[str] = mapped_column(String(16), default="dmitry", server_default="dmitry")
    business_model_tier: Mapped[str] = mapped_column(String(16), default="smart", server_default="smart")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class KnowledgeItem(Base):
    """Owner facts / FAQ items injected into Business system prompt."""

    __tablename__ = "knowledge_items"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ContactProfile(Base):
    """Per-contact Business rule, manual owner note, and auto-maintained long-term dossier."""

    __tablename__ = "contact_profiles"

    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    business_connection_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    full_name: Mapped[str] = mapped_column(String(255), default="", server_default="")
    username: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # default | client | friend | vip | draft | ignore
    contact_role: Mapped[str] = mapped_column(String(16), default="default", server_default="default")
    owner_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    memory_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    messages_since_summary: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    last_message_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class BusinessDraft(Base):
    """Pending AI-generated reply awaiting owner approval in Draft / Approve Mode."""

    __tablename__ = "business_drafts"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, index=True)
    business_connection_id: Mapped[str] = mapped_column(String(128))
    peer_name: Mapped[str] = mapped_column(String(255), default="", server_default="")
    incoming_text: Mapped[str] = mapped_column(Text)
    draft_text: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        String(16), default="pending", server_default="pending"
    )  # pending | sent | cancelled
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
