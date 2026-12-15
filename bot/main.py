import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.types import BotCommand, BotCommandScopeChat, BotCommandScopeDefault

from bot.ai_client import AIClient
from bot.config import Config
from bot.db.engine import create_db_engine
from bot.db.migrations import init_db
from bot.handlers import admin, business, history, messages, search, start
from bot.memes import MemeClient
from bot.middlewares.db import DbSessionMiddleware
from bot.services.debouncer import MessageDebouncer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

USER_COMMANDS = [
    BotCommand(command="start", description="Главное меню"),
    BotCommand(command="settings", description="Настройки (режим, голос, мемы)"),
    BotCommand(command="clear", description="Сбросить контекст диалога"),
    BotCommand(command="history", description="Последние сообщения"),
    BotCommand(command="help", description="Что умеет бот"),
]

ADMIN_COMMANDS = USER_COMMANDS + [
    BotCommand(command="admin", description="[Admin] Панель Business-бота"),
    BotCommand(command="afk", description="[Admin] AFK-статус для лички"),
    BotCommand(command="kb", description="[Admin] База знаний о себе"),
    BotCommand(command="digest", description="[Admin] Дайджест лички за 24ч"),
    BotCommand(command="note", description="[Admin] Заметка о контакте"),
    BotCommand(command="search", description="[Admin] Поиск по сообщениям"),
    BotCommand(command="find", description="[Admin] Поиск медиа"),
    BotCommand(command="users", description="[Admin] Список пользователей"),
    BotCommand(command="stats", description="[Admin] Статистика бота"),
    BotCommand(command="pause", description="[Admin] Пауза Business-чата"),
    BotCommand(command="resume", description="[Admin] Возобновить Business-чат"),
]


async def _register_commands(bot: Bot, admin_ids: frozenset[int]) -> None:
    try:
        await bot.set_my_commands(USER_COMMANDS, scope=BotCommandScopeDefault())
        for admin_id in admin_ids:
            try:
                await bot.set_my_commands(
                    ADMIN_COMMANDS, scope=BotCommandScopeChat(chat_id=admin_id)
                )
            except Exception as e:
                logger.debug("Could not set admin commands for %s: %s", admin_id, e)
    except Exception as e:
        logger.warning("Failed to register bot commands: %s", e)


async def main() -> None:
    config = Config.from_env()
    if not config.admin_ids:
        logger.warning(
            "ADMIN_IDS is not configured; admin commands (/admin, /search, /find, /users, /stats) "
            "are restricted to verified Telegram Business owners only."
        )

    engine, session_factory = create_db_engine(config.database_url)
    await init_db(engine)

    ai = AIClient(
        api_key=config.groq_api_key,
        llm_base_url=config.llm_base_url,
        llm_api_key=config.llm_api_key,
        llm_model=config.llm_model,
        llm_vision_model=config.llm_vision_model,
        gemini_api_key=config.gemini_api_key,
        gemini_model=config.gemini_model,
    )
    memes = MemeClient()
    debouncer = MessageDebouncer(
        debounce_seconds=config.business_debounce_seconds,
        max_wait_seconds=config.business_debounce_max_seconds,
    )

    bot = Bot(token=config.bot_token)
    dp = Dispatcher(
        ai=ai,
        memes=memes,
        config=config,
        debouncer=debouncer,
        session_factory=session_factory,
    )

    db_mw = DbSessionMiddleware(session_factory)
    dp.message.outer_middleware(db_mw)
    dp.business_message.outer_middleware(db_mw)
    dp.business_connection.outer_middleware(db_mw)
    dp.edited_business_message.outer_middleware(db_mw)
    dp.callback_query.outer_middleware(db_mw)

    dp.include_router(business.router)
    dp.include_router(admin.router)
    dp.include_router(start.router)
    dp.include_router(search.router)
    dp.include_router(history.router)
    dp.include_router(messages.router)

    await _register_commands(bot, config.admin_ids)

    logger.info(
        "Bot started (admin_ids=%d, debounce=%.1fs, tz=%s, gemini_fallback=%s)",
        len(config.admin_ids),
        config.business_debounce_seconds,
        config.owner_timezone,
        bool(config.gemini_api_key),
    )
    try:
        await dp.start_polling(
            bot,
            allowed_updates=[
                "message",
                "callback_query",
                "business_connection",
                "business_message",
                "edited_business_message",
            ],
        )
    finally:
        await debouncer.shutdown()
        await ai.close()
        await memes.close()
        await engine.dispose()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
