from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from bot.ai_client import AIClient, AIReply
from bot.config import Config, _normalize_database_url, _parse_int_set
from bot.db.engine import create_db_engine
from bot.db.migrations import init_db
from bot.db.repo import (
    clear_user_context,
    get_chat_context,
    get_or_create_user,
    is_business_chat_paused,
    pause_business_chat,
    resume_business_chat,
    save_message,
    search_messages,
    update_user_settings,
    upsert_business_connection,
)
from bot.formatting import markdown_to_telegram_html, split_telegram_text
from bot.handlers.business import handle_business_message
from bot.handlers.search import AdminOnlyFilter
from bot.tts import detect_tts_lang, prepare_text_for_tts, should_auto_voice


# ---- Config tests ----

def test_database_url_normalization():
    assert _normalize_database_url("postgres://u:p@host/db") == "postgresql+asyncpg://u:p@host/db"
    assert _normalize_database_url("postgresql://u:p@host/db") == "postgresql+asyncpg://u:p@host/db"
    assert (
        _normalize_database_url("postgresql+asyncpg://u:p@host/db")
        == "postgresql+asyncpg://u:p@host/db"
    )


def test_parse_int_set():
    assert _parse_int_set(None) == frozenset()
    assert _parse_int_set(" 111, 222 , ") == frozenset({111, 222})
    with pytest.raises(ValueError):
        _parse_int_set("111,abc")


# ---- Formatting tests ----

def test_markdown_to_telegram_html_renders_code_and_escapes_html():
    src = (
        "## Сложность\n"
        "**Время:** *O(n log n)* и `sorted()` <tag>\n"
        "```python\n"
        "def f(x):\n"
        "    return x < 10 and x > 0\n"
        "```\n"
        "> Важная цитата\n"
        "[Docs](https://example.com/a_b_c)"
    )
    rendered = markdown_to_telegram_html(src)
    assert "<b>Сложность</b>" in rendered
    assert "<b>Время:</b>" in rendered
    assert "<i>O(n log n)</i>" in rendered
    assert "<code>sorted()</code>" in rendered
    assert "&lt;tag&gt;" in rendered
    assert '<pre><code class="language-python">def f(x):\n    return x &lt; 10 and x &gt; 0</code></pre>' in rendered
    assert "<blockquote>Важная цитата</blockquote>" in rendered
    assert '<a href="https://example.com/a_b_c">Docs</a>' in rendered


def test_split_telegram_text_preserves_fenced_code_blocks():
    code_lines = "\n".join(f"x_{i} = {i} * 2" for i in range(150))
    text = f"Вступление\n\n```python\n{code_lines}\n```\n\nИтог"
    chunks = split_telegram_text(text, limit=500)
    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk) <= 520
        assert chunk.count("```") % 2 == 0, f"Unbalanced fence in chunk: {chunk!r}"


# ---- TTS tests ----

def test_tts_clean_and_policy():
    code_reply = "Вот решение:\n```python\ndef quicksort(a):\n    return a\n```\n**Готово!** https://example.com"
    cleaned = prepare_text_for_tts(code_reply)
    assert "def quicksort" not in cleaned
    assert "**" not in cleaned
    assert "https://" not in cleaned
    assert "Готово!" in cleaned

    assert detect_tts_lang("Привет, как дела?") == "ru"
    assert detect_tts_lang("Hello, how are you doing today?") == "en"

    assert should_auto_voice(code_reply, "always") is False
    assert should_auto_voice("Короткий ответ", "short") is True
    assert should_auto_voice("А" * 500, "short") is False
    assert should_auto_voice("Короткий ответ", "off") is False
    assert should_auto_voice("Ошибка", "always", is_error=True) is False


# ---- AI client tests ----

def test_ai_extract_meme_and_reaction_validation():
    text, meme = AIClient.extract_meme("Отличная работа!\n[MEME:success]\nУдачи!")
    assert meme == "success"
    assert "Отличная работа!" in text
    assert "Удачи!" in text
    assert "[MEME:" not in text

    assert AIClient.parse_reaction_emoji("🔥") == "🔥"
    assert AIClient.parse_reaction_emoji("Reaction: 🤷‍♂!") == "🤷‍♂"
    assert AIClient.parse_reaction_emoji("no emoji here") is None


@pytest.mark.asyncio
async def test_ai_vision_preserves_system_prompt_history_and_multiframe():
    ai = AIClient(api_key="test-key")
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content="Вижу 3 кадра видео."))]
    ai.client.chat.completions.create = AsyncMock(return_value=mock_resp)

    reply = await ai.generate_reply(
        "Что на видео?",
        chat_history=[{"role": "user", "content": "Привет"}, {"role": "assistant", "content": "Привет!"}],
        images_base64=["AAA", "BBB", "CCC"],
        persona="assistant",
        is_business=False,
    )
    assert not reply.is_error
    assert reply.text == "Вижу 3 кадра видео."
    call_kwargs = ai.client.chat.completions.create.call_args.kwargs
    sent_messages = call_kwargs["messages"]
    assert sent_messages[0]["role"] == "system"
    assert sent_messages[1]["content"] == "Привет"
    user_parts = sent_messages[-1]["content"]
    image_parts = [p for p in user_parts if p["type"] == "image_url"]
    assert len(image_parts) == 3
    await ai.close()


# ---- Database, Context, Security & Business Takeover tests ----

@pytest.fixture
async def db_session() -> AsyncSession:
    engine, factory = create_db_engine("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_repo_context_budget_errors_and_clear(db_session: AsyncSession):
    user = await get_or_create_user(db_session, 1001, "alice", "Alice")
    assert user.voice_mode == "off"

    # Updated profile fields persist
    user2 = await get_or_create_user(db_session, 1001, "alice_new", "Alice Smith")
    assert user2.username == "alice_new"
    assert user2.full_name == "Alice Smith"

    await save_message(db_session, 1001, "Первый вопрос", "Первый ответ")
    await save_message(db_session, 1001, "Сбойный запрос", "Временная ошибка", is_error=True)
    await save_message(db_session, 1001, "", "Отвечаю лично!", role="owner", is_business=True)

    ctx = await get_chat_context(db_session, 1001, limit=20, max_chars=5000)
    contents = [m["content"] for m in ctx]
    assert "Первый вопрос" in contents
    assert "Временная ошибка" not in contents
    assert "Отвечаю лично!" in contents
    assert ctx[-1] == {"role": "assistant", "content": "Отвечаю лично!"}

    # Clear context hides old turns without deleting DB rows
    await clear_user_context(db_session, 1001)
    user_after = await get_or_create_user(db_session, 1001, "alice_new", "Alice Smith")
    await save_message(db_session, 1001, "Новый диалог", "Новый ответ")
    ctx_after = await get_chat_context(
        db_session, 1001, cleared_after=user_after.context_cleared_at
    )
    assert [m["content"] for m in ctx_after] == ["Новый диалог", "Новый ответ"]

    # Settings update
    updated = await update_user_settings(db_session, 1001, voice_mode="short", persona="coder", memes_enabled=False)
    assert updated.voice_mode == "short"
    assert updated.persona == "coder"
    assert updated.memes_enabled is False


@pytest.mark.asyncio
async def test_search_like_wildcard_escape(db_session: AsyncSession):
    await get_or_create_user(db_session, 2001, "bob", "Bob")
    await save_message(db_session, 2001, "Обычное сообщение", "Ответ")
    await save_message(db_session, 2001, "Скидка 50% сегодня", "Супер")

    res_percent = await search_messages(db_session, "%")
    assert len(res_percent) == 1
    assert "50%" in res_percent[0][0].text


@pytest.mark.asyncio
async def test_admin_only_filter_blocks_strangers_and_allows_admin_or_owner(db_session: AsyncSession):
    config = Config(
        bot_token="tok",
        database_url="sqlite+aiosqlite:///:memory:",
        groq_api_key="key",
        admin_ids=frozenset({777}),
    )
    await upsert_business_connection(db_session, "conn-1", owner_user_id=888, user_chat_id=888, is_enabled=True, can_reply=True)

    flt = AdminOnlyFilter()

    stranger_msg = SimpleNamespace(from_user=SimpleNamespace(id=999, username="hacker"), text="/users")
    admin_msg = SimpleNamespace(from_user=SimpleNamespace(id=777, username="admin"), text="/users")
    owner_msg = SimpleNamespace(from_user=SimpleNamespace(id=888, username="owner"), text="/users")

    assert await flt(stranger_msg, config, db_session) is False
    assert await flt(admin_msg, config, db_session) is True
    assert await flt(owner_msg, config, db_session) is True


@pytest.mark.asyncio
async def test_business_owner_manual_reply_triggers_autopause_and_records_under_client_chat(db_session: AsyncSession):
    config = Config(
        bot_token="tok",
        database_url="sqlite+aiosqlite:///:memory:",
        groq_api_key="key",
        business_auto_pause_minutes=30,
    )
    await upsert_business_connection(
        db_session,
        connection_id="biz-1",
        owner_user_id=500,
        user_chat_id=500,
        is_enabled=True,
        can_reply=True,
    )

    ai = MagicMock(spec=AIClient)
    ai.generate_reply = AsyncMock(return_value=AIReply(text="Автоответ", model_used="llama"))
    bot = MagicMock()
    memes = MagicMock()

    # Owner manually sends a reply in client's chat (chat.id = 9001, from_user.id = 500)
    owner_msg = SimpleNamespace(
        business_connection_id="biz-1",
        from_user=SimpleNamespace(id=500, is_bot=False, username="owner", full_name="Owner"),
        chat=SimpleNamespace(id=9001, username="client", full_name="Client"),
        text="Привет, перезвоню через 10 минут",
        caption=None,
        answer=AsyncMock(),
    )
    await handle_business_message(owner_msg, db_session, ai, bot, memes, config)

    # Bot must NOT reply to owner, MUST pause chat 9001, and MUST store owner's reply under peer 9001
    owner_msg.answer.assert_not_called()
    ai.generate_reply.assert_not_called()
    assert await is_business_chat_paused(db_session, 9001) is True
    ctx = await get_chat_context(db_session, 9001)
    assert ctx == [{"role": "assistant", "content": "Привет, перезвоню через 10 минут"}]

    # Subsequent client message while paused must NOT trigger auto-reply
    client_msg = SimpleNamespace(
        business_connection_id="biz-1",
        from_user=SimpleNamespace(id=9001, is_bot=False, username="client", full_name="Client"),
        chat=SimpleNamespace(id=9001, username="client", full_name="Client"),
        text="Ок, жду!",
        caption=None,
        answer=AsyncMock(),
    )
    await handle_business_message(client_msg, db_session, ai, bot, memes, config)
    ai.generate_reply.assert_not_called()

    # Resuming chat clears the pause
    assert await resume_business_chat(db_session, 9001) is True
    assert await is_business_chat_paused(db_session, 9001) is False


@pytest.mark.asyncio
async def test_search_router_dispatch_order_admin_before_denied():
    from bot.handlers import search

    sub_names = [r.name for r in search.router.sub_routers]
    assert sub_names == ["admin_search", "admin_search_denied"]


@pytest.mark.asyncio
async def test_meme_client_resolves_real_imgflip_url():
    from bot.memes import MemeClient

    client = MemeClient()
    client._id_to_url = {"55311130": "https://i.imgflip.com/wxica.jpg"}
    client._name_to_url = [("this is fine", "https://i.imgflip.com/wxica.jpg")]
    client._catalog_loaded_at = 10**12  # fresh cache

    assert await client.fetch_meme_url("fine") == "https://i.imgflip.com/wxica.jpg"
    assert await client.fetch_meme_url("this is fine") == "https://i.imgflip.com/wxica.jpg"
    await client.close()


@pytest.mark.asyncio
async def test_main_module_imports_cleanly():
    import bot.main as main_mod

    assert callable(main_mod.main)
    assert len(main_mod.USER_COMMANDS) >= 5
    assert len(main_mod.ADMIN_COMMANDS) > len(main_mod.USER_COMMANDS)


@pytest.mark.asyncio
async def test_dispatcher_full_routing_stats_users_history():
    from aiogram import Bot, Dispatcher
    from aiogram.types import Chat, Message as TgMessage, Update, User as TgUser
    from bot.handlers import history as history_h, search as search_h, start as start_h
    from bot.middlewares.db import DbSessionMiddleware

    engine, factory = create_db_engine("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    async with factory() as s:
        await get_or_create_user(s, 777, "admin", "Admin User")
        await save_message(s, 777, "Тестовое обращение", "Ответ")

    cfg = Config(
        bot_token="123456:ABCDEF",
        database_url="sqlite+aiosqlite:///:memory:",
        groq_api_key="key",
        admin_ids=frozenset({777}),
    )
    dp = Dispatcher(config=cfg)
    dp.message.outer_middleware(DbSessionMiddleware(factory))
    dp.include_router(start_h.router)
    dp.include_router(search_h.router)
    dp.include_router(history_h.router)

    bot = MagicMock(spec=Bot)
    bot.id = 999999
    sent_texts: list[str] = []

    async def fake_call(method, request_timeout=None):
        sent_texts.append(getattr(method, "text", ""))
        return MagicMock()

    bot.side_effect = fake_call

    def make_update(uid: int, user_text: str, upd_id: int) -> Update:
        msg = TgMessage(
            message_id=upd_id,
            date=datetime.now(timezone.utc),
            chat=Chat(id=uid, type="private"),
            from_user=TgUser(id=uid, is_bot=False, first_name="Test"),
            text=user_text,
        )
        return Update(update_id=upd_id, message=msg)

    # Admin gets real /stats, /users, /history
    await dp.feed_update(bot, make_update(777, "/stats", 1))
    await dp.feed_update(bot, make_update(777, "/users", 2))
    await dp.feed_update(bot, make_update(777, "/history", 3))
    # Stranger is blocked on /stats and /users, but CAN use their own /history
    await dp.feed_update(bot, make_update(12345, "/stats", 4))
    await dp.feed_update(bot, make_update(12345, "/users", 5))
    await dp.feed_update(bot, make_update(12345, "/history", 6))

    assert "Статистика бота" in sent_texts[0]
    assert "Admin User" in sent_texts[1]
    assert "Тестовое обращение" in sent_texts[2]
    assert "только администратору" in sent_texts[3]
    assert "только администратору" in sent_texts[4]
    assert "нет истории" in sent_texts[5]

    await engine.dispose()


