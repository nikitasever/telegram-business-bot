import logging

import sqlalchemy
from sqlalchemy.ext.asyncio import AsyncEngine

from bot.db.models import Base

logger = logging.getLogger(__name__)

POSTGRES_MIGRATIONS = [
    # Existing messages columns
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS media_type VARCHAR(20)",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS file_id VARCHAR(200)",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS file_name VARCHAR(255)",
    # Messages extensions
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS role VARCHAR(16) NOT NULL DEFAULT 'conversation'",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS is_business BOOLEAN NOT NULL DEFAULT FALSE",
    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS is_error BOOLEAN NOT NULL DEFAULT FALSE",
    # Users extensions
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS voice_mode VARCHAR(16) NOT NULL DEFAULT 'off'",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS voice_speaker VARCHAR(16) NOT NULL DEFAULT 'dmitry'",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS model_tier VARCHAR(16) NOT NULL DEFAULT 'fast'",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS memes_enabled BOOLEAN NOT NULL DEFAULT TRUE",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS persona VARCHAR(32) NOT NULL DEFAULT 'assistant'",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS context_cleared_at TIMESTAMPTZ",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()",
    # OwnerSettings extensions
    "ALTER TABLE owner_settings ADD COLUMN IF NOT EXISTS business_voice_mode VARCHAR(16) NOT NULL DEFAULT 'off'",
    "ALTER TABLE owner_settings ADD COLUMN IF NOT EXISTS business_voice_speaker VARCHAR(16) NOT NULL DEFAULT 'dmitry'",
    "ALTER TABLE owner_settings ADD COLUMN IF NOT EXISTS business_model_tier VARCHAR(16) NOT NULL DEFAULT 'fast'",
    # Indexes
    "CREATE INDEX IF NOT EXISTS ix_messages_tg_created ON messages (telegram_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_messages_biz_created ON messages (is_business, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_contact_profiles_last_msg ON contact_profiles (last_message_at DESC)",
]


async def init_db(engine: AsyncEngine) -> None:
    """Create tables and apply idempotent schema migrations."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        if conn.dialect.name == "postgresql":
            for sql in POSTGRES_MIGRATIONS:
                try:
                    await conn.execute(sqlalchemy.text(sql))
                except Exception as e:
                    logger.error("Migration failed [%s]: %s", sql, e, exc_info=True)
                    raise
    logger.info("Database initialized and migrations applied")
