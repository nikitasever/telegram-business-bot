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
from bot.handlers.business import handle_business_message, process_business_batch
from bot.handlers.search import AdminOnlyFilter
from bot.media import ExtractedContent, _extract_reply_and_forward_prefix, merge_extracted_contents
from bot.services.business_intel import (
    build_business_system_prompt,
    detect_alert_reason,
    extract_business_control_tags,
    format_owner_time_context,
    is_obvious_spam,
)
from bot.services.debouncer import MessageDebouncer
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
    engine, factory = create_db_engine("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    debouncer = MessageDebouncer(debounce_seconds=0.0)
    owner_msg = SimpleNamespace(
        business_connection_id="biz-1",
        from_user=SimpleNamespace(id=500, is_bot=False, username="owner", full_name="Owner"),
        chat=SimpleNamespace(id=9001, username="client", full_name="Client"),
        text="Привет, перезвоню через 10 минут",
        caption=None,
        answer=AsyncMock(),
    )
    await handle_business_message(owner_msg, db_session, factory, ai, bot, memes, config, debouncer)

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
    await handle_business_message(client_msg, db_session, factory, ai, bot, memes, config, debouncer)
    ai.generate_reply.assert_not_called()
    await debouncer.shutdown()
    await engine.dispose()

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


# ---- Business Pro feature tests ----

@pytest.mark.asyncio
async def test_debouncer_merges_message_burst():
    import asyncio

    debouncer = MessageDebouncer(debounce_seconds=0.08, max_wait_seconds=0.5)
    flushed: list[list] = []

    async def on_flush(batch):
        flushed.append(batch)

    m1 = SimpleNamespace(text="Привет", media_group_id=None)
    m2 = SimpleNamespace(text="Слушай", media_group_id=None)
    m3 = SimpleNamespace(text="Есть вопрос по проекту", media_group_id=None)

    await debouncer.enqueue("conn:10", m1, on_flush)
    await asyncio.sleep(0.02)
    await debouncer.enqueue("conn:10", m2, on_flush)
    await asyncio.sleep(0.02)
    await debouncer.enqueue("conn:10", m3, on_flush)

    await asyncio.sleep(0.15)
    assert len(flushed) == 1
    assert [m.text for m in flushed[0]] == ["Привет", "Слушай", "Есть вопрос по проекту"]
    await debouncer.shutdown()


def test_reply_forward_and_merge_extracted_contents():
    msg = SimpleNamespace(
        reply_to_message=SimpleNamespace(
            text="Когда созвонимся?",
            caption=None,
            from_user=SimpleNamespace(full_name="Никита", username="nik"),
        ),
        forward_origin=SimpleNamespace(sender_user=SimpleNamespace(full_name="Иван")),
    )
    prefix = _extract_reply_and_forward_prefix(msg)
    assert any("Когда созвонимся?" in p and "Никита" in p for p in prefix)
    assert any("Переслано от: Иван" in p for p in prefix)

    merged = merge_extracted_contents(
        [
            ExtractedContent(full_text="Фото 1", images_base64=["IMG1"], media_type="photo", file_id="f1"),
            ExtractedContent(full_text="Фото 2", images_base64=["IMG2", "IMG3", "IMG4"], media_type="photo", file_id="f2"),
        ]
    )
    assert merged.full_text == "Фото 1\nФото 2"
    assert merged.images_base64 == ["IMG1", "IMG2", "IMG3"]  # capped at 3


def test_spam_urgency_control_tags_and_business_prompt():
    assert is_obvious_spam("Пассивный доход в крипте от 500$ в день!", is_new_contact=True) is True
    assert is_obvious_spam("Пассивный доход в крипте", is_new_contact=False) is False
    assert is_obvious_spam("Привет, сколько стоит бот?", is_new_contact=True) is False

    parsed = extract_business_control_tags("Привет! Да, сделаю завтра.\n[URGENT:вопрос по оплате] [LEAD]")
    assert parsed.clean_text == "Привет! Да, сделаю завтра."
    assert parsed.urgent_reason == "вопрос по оплате"
    assert parsed.is_lead is True
    assert parsed.is_spam is False

    reason = detect_alert_reason("Оплата прошла?", parsed, is_new_contact=False)
    assert reason and "вопрос по оплате" in reason

    time_str = format_owner_time_context("Europe/Moscow")
    assert ":" in time_str

    from bot.db.models import ContactProfile, KnowledgeItem

    prompt = build_business_system_prompt(
        contact_profile=ContactProfile(
            chat_id=1,
            full_name="Алексей",
            contact_role="client",
            owner_note="VIP-заказчик по сайту",
            memory_summary="- Делает интернет-магазин",
        ),
        knowledge_items=[KnowledgeItem(id=1, content="Ставка 4000 руб/час")],
        afk_status="На встрече до 18:00",
    )
    assert "На встрече до 18:00" in prompt
    assert "Ставка 4000 руб/час" in prompt
    assert "VIP-заказчик по сайту" in prompt
    assert "Делает интернет-магазин" in prompt
    assert "КЛИЕНТ" in prompt


@pytest.mark.asyncio
async def test_business_batch_vip_draft_and_alert_flows():
    from bot.db.repo import (
        get_or_create_contact_profile,
        update_contact_profile,
        update_owner_settings,
    )

    engine, factory = create_db_engine("sqlite+aiosqlite:///:memory:")
    await init_db(engine)

    cfg = Config(
        bot_token="123456:ABCDEF",
        database_url="sqlite+aiosqlite:///:memory:",
        groq_api_key="key",
        admin_ids=frozenset({500}),
    )

    ai = MagicMock(spec=AIClient)
    ai.generate_reply = AsyncMock(
        return_value=AIReply(
            text="Привет! Передам владельцу.\n[URGENT:хочет обсудить заказ]",
            model_used="test",
        )
    )
    memes = MagicMock()
    bot = MagicMock()
    bot.send_chat_action = AsyncMock()
    bot.send_message = AsyncMock()

    def make_biz_msg(peer_id: int, name: str, text: str):
        return SimpleNamespace(
            business_connection_id="biz-1",
            from_user=SimpleNamespace(id=peer_id, is_bot=False, username="u", full_name=name),
            chat=SimpleNamespace(id=peer_id, username="u", full_name=name),
            text=text,
            caption=None,
            photo=None,
            video=None,
            voice=None,
            audio=None,
            video_note=None,
            document=None,
            reply_to_message=None,
            forward_origin=None,
            answer=AsyncMock(),
        )

    # 1. VIP contact: NO auto-reply sent to VIP, owner gets alert
    async with factory() as s:
        await get_or_create_contact_profile(s, 3001, business_connection_id="biz-1", full_name="Мама")
        await update_contact_profile(s, 3001, contact_role="vip")

    vip_msg = make_biz_msg(3001, "Мама", "Позвони как освободишься")
    await process_business_batch(
        [vip_msg], session_factory=factory, ai=ai, bot=bot, memes=memes, config=cfg, owner_user_id=500, conn_id="biz-1"
    )
    vip_msg.answer.assert_not_called()
    assert bot.send_message.await_count == 1
    assert "VIP-контакт" in bot.send_message.call_args.kwargs["text"]

    # 2. Draft mode: NO reply sent to client, draft card sent to owner
    bot.send_message.reset_mock()
    async with factory() as s:
        await update_owner_settings(s, draft_new_contacts=True)

    new_client_msg = make_biz_msg(3002, "Новый Клиент", "Сколько стоит разработка бота?")
    await process_business_batch(
        [new_client_msg], session_factory=factory, ai=ai, bot=bot, memes=memes, config=cfg, owner_user_id=500, conn_id="biz-1"
    )
    new_client_msg.answer.assert_not_called()
    assert bot.send_message.await_count == 1
    assert "Черновик ответа" in bot.send_message.call_args.kwargs["text"]

    # 3. Normal mode + urgent tag: clean reply sent to client (no [URGENT] tag!) + alert to owner
    bot.send_message.reset_mock()
    async with factory() as s:
        await update_owner_settings(s, draft_new_contacts=False)

    normal_msg = make_biz_msg(3003, "Заказчик", "Срочно нужен бот, бюджет есть")
    await process_business_batch(
        [normal_msg], session_factory=factory, ai=ai, bot=bot, memes=memes, config=cfg, owner_user_id=500, conn_id="biz-1"
    )
    normal_msg.answer.assert_awaited_once()
    sent_to_client = normal_msg.answer.call_args.args[0]
    assert "[URGENT" not in sent_to_client
    assert "Передам владельцу" in sent_to_client
    assert bot.send_message.await_count == 1
    assert "Business-уведомление" in bot.send_message.call_args.kwargs["text"]

    await engine.dispose()


@pytest.mark.asyncio
async def test_dispatcher_admin_pro_commands_and_armed_reply():
    from aiogram import Bot, Dispatcher
    from aiogram.types import Chat, Message as TgMessage, Update, User as TgUser
    from bot.db.repo import get_or_create_contact_profile
    from bot.handlers import admin as admin_h
    from bot.middlewares.db import DbSessionMiddleware

    engine, factory = create_db_engine("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    async with factory() as s:
        await get_or_create_contact_profile(
            s, 4444, business_connection_id="biz-xyz", full_name="Клиент Иван"
        )

    cfg = Config(
        bot_token="123456:ABCDEF",
        database_url="sqlite+aiosqlite:///:memory:",
        groq_api_key="key",
        admin_ids=frozenset({777}),
    )
    dp = Dispatcher(config=cfg, session_factory=factory)
    dp.message.outer_middleware(DbSessionMiddleware(factory))
    dp.include_router(admin_h.router)

    bot = MagicMock(spec=Bot)
    bot.id = 999999
    sent_calls: list[tuple[int | str | None, str, str | None]] = []

    async def fake_call(method, request_timeout=None):
        sent_calls.append(
            (
                getattr(method, "chat_id", None),
                getattr(method, "text", ""),
                getattr(method, "business_connection_id", None),
            )
        )
        return MagicMock()

    bot.side_effect = fake_call
    bot.send_message = AsyncMock(
        side_effect=lambda chat_id, text, business_connection_id=None, **kw: sent_calls.append(
            (chat_id, text, business_connection_id)
        )
    )

    def make_update(uid: int, text: str, upd_id: int) -> Update:
        msg = TgMessage(
            message_id=upd_id,
            date=datetime.now(timezone.utc),
            chat=Chat(id=uid, type="private"),
            from_user=TgUser(id=uid, is_bot=False, first_name="Test"),
            text=text,
        )
        return Update(update_id=upd_id, message=msg)

    await dp.feed_update(bot, make_update(777, "/admin", 10))
    await dp.feed_update(bot, make_update(777, "/afk За рулём до 19:00", 11))
    await dp.feed_update(bot, make_update(777, "/kb add Прайс от 30к", 12))
    await dp.feed_update(bot, make_update(99999, "/admin", 13))  # stranger denied

    # Arm direct reply and verify message goes to client chat 4444 via biz-xyz
    admin_h.PENDING_OWNER_REPLIES[777] = 4444
    await dp.feed_update(bot, make_update(777, "Привет, созвонимся в 19:00!", 14))

    assert "Панель управления Telegram Business" in sent_calls[0][1]
    assert "AFK-статус установлен" in sent_calls[1][1]
    assert "Добавлено в базу знаний" in sent_calls[2][1]
    assert "только администратору" in sent_calls[3][1]
    assert (4444, "Привет, созвонимся в 19:00!", "biz-xyz") in sent_calls
    assert 777 not in admin_h.PENDING_OWNER_REPLIES

    # Guided admin button inputs (afk, kb_add, note, search)
    admin_h.ADMIN_INPUT_STATE[777] = ("afk", None)
    await dp.feed_update(bot, make_update(777, "В самолёте до 22:00", 15))
    assert any("В самолёте до 22:00" in c[1] for c in sent_calls)

    admin_h.ADMIN_INPUT_STATE[777] = ("kb_add", None)
    await dp.feed_update(bot, make_update(777, "Консультация 5000 руб", 16))
    assert any("Консультация 5000 руб" in c[1] for c in sent_calls)

    admin_h.ADMIN_INPUT_STATE[777] = ("note", 4444)
    await dp.feed_update(bot, make_update(777, "Постоянный клиент", 17))
    assert any("Постоянный клиент" in c[1] for c in sent_calls)

    await engine.dispose()


def test_neural_tts_voice_resolution_and_emoji_strip():
    from bot.tts import resolve_edge_voice

    assert resolve_edge_voice("ru", "dmitry") == "ru-RU-DmitryNeural"
    assert resolve_edge_voice("ru", "svetlana") == "ru-RU-SvetlanaNeural"
    assert resolve_edge_voice("en", "dmitry") == "en-US-AndrewMultilingualNeural"
    cleaned = prepare_text_for_tts("Привет! 🚀🔥 Всё работает.")
    assert "🚀" not in cleaned
    assert "Привет!" in cleaned


@pytest.mark.asyncio
async def test_ai_stream_reply_yields_progressive_chunks_and_final():
    ai = AIClient(api_key="test-key")

    async def fake_stream():
        for tok in ["Привет, ", "это ", "стриминг!", "\n[MEME:success]"]:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))])

    ai.client.chat.completions.create = AsyncMock(return_value=fake_stream())

    partials = []
    final = None
    async for text, reply in ai.stream_reply("Тест", model_tier="fast", memes_enabled=True):
        if reply is None:
            partials.append(text)
        else:
            final = reply

    assert len(partials) >= 3
    assert final is not None
    assert final.text == "Привет, это стриминг!"
    assert final.meme_query == "success"
    assert not final.is_error
    await ai.close()



