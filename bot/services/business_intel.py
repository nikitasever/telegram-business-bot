"""Telegram Business intelligence: dynamic prompts, spam/urgency detection, memory dossiers, alerts & drafts."""

import html
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram import Bot
from aiogram.enums import ParseMode
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from bot.ai_client import AIClient, MEME_INSTRUCTION, PERSONA_PROMPTS
from bot.db.models import BusinessDraft, ContactProfile, KnowledgeItem, Message
from bot.db.repo import (
    get_chat_context,
    get_contact_profile,
    update_contact_profile,
)

logger = logging.getLogger(__name__)

SUMMARY_REFRESH_EVERY = 8

CONTACT_ROLE_LABELS: dict[str, str] = {
    "default": "🟢 Обычный",
    "client": "💼 Клиент / Лид",
    "friend": "😎 Друг / Свой",
    "vip": "⭐ Близкий (VIP — без автоответа)",
    "draft": "📝 Черновики (Approve Mode)",
    "ignore": "🚫 Игнор",
}

CONTACT_ROLE_INSTRUCTIONS: dict[str, str] = {
    "default": "",
    "client": (
        "Роль собеседника: КЛИЕНТ / ПОТЕНЦИАЛЬНЫЙ ЗАКАЗЧИК. "
        "Держись вежливо, уверенно и по-деловому. Уточняй задачу, сроки и бюджет, "
        "если человек интересуется услугой или проектом. Не хами и не используй сленг."
    ),
    "friend": (
        "Роль собеседника: ДРУГ / ЗНАКОМЫЙ. "
        "Общайся тепло, легко, с живым юмором, без официоза."
    ),
    "draft": (
        "Ответ готовится как черновик для владельца — пиши естественно, по делу и без лишней воды."
    ),
}

_URGENT_TAG_RE = re.compile(r"\[URGENT(?::([^\]]*))?\]", re.IGNORECASE)
_LEAD_TAG_RE = re.compile(r"\[LEAD\]", re.IGNORECASE)
_SPAM_TAG_RE = re.compile(r"\[SPAM\]", re.IGNORECASE)

_SPAM_PATTERNS = [
    re.compile(r"пассивн\w+\s+доход", re.IGNORECASE),
    re.compile(r"заработ\w+\s+(от\s+\d+|в\s+крипт|на\s+крипт|в\s+день\s+от)", re.IGNORECASE),
    re.compile(r"арбитраж\s+крипт|связк[аи]\s+p2p|сигнал\w+\s+крипт", re.IGNORECASE),
    re.compile(r"удво(им|ить)\s+(депозит|баланс|usdt)", re.IGNORECASE),
    re.compile(r"казино|бонус\s+на\s+первый\s+депозит|фриспин", re.IGNORECASE),
    re.compile(r"t\.me/\+[A-Za-z0-9_-]{10,}.*(заработ|крипт|инвест|канал)", re.IGNORECASE | re.DOTALL),
    re.compile(r"ищем\s+менеджер\w+.*удалён.*от\s+\d{3,}", re.IGNORECASE | re.DOTALL),
]

_URGENT_KEYWORDS = re.compile(
    r"\b(срочно|срочн\w+|экстренн\w+|перезвон\w+|позвон\w+|встреч\w+|созвон\w+|"
    r"оплат\w+|перевод\w+|счёт|счет|деньг\w+|бюджет\w+|договор\w+|заказ\w+|"
    r"купить|прайс|стоимост\w+|сколько\s+стоит|проект\w+|проблем\w+|сломал\w+|"
    r"asap|urgent|invoice|payment|budget)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedBusinessTags:
    clean_text: str
    urgent_reason: str | None = None
    is_lead: bool = False
    is_spam: bool = False


def format_owner_time_context(tz_name: str = "Europe/Moscow") -> str:
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        tz = timezone(timedelta(hours=3))
        tz_name = "UTC+3"
    now = datetime.now(tz)
    hour = now.hour
    if 0 <= hour < 6:
        part = "глубокая ночь"
    elif 6 <= hour < 12:
        part = "утро"
    elif 12 <= hour < 18:
        part = "день"
    else:
        part = "вечер"
    weekdays = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]
    wd = weekdays[now.weekday()]
    return f"{now.strftime('%d.%m.%Y %H:%M')} ({wd}, {part}, {tz_name})"


def is_obvious_spam(text: str, *, is_new_contact: bool) -> bool:
    """Fast heuristic spam filter for brand-new unknown Business contacts."""
    if not is_new_contact or not text:
        return False
    return any(pattern.search(text) for pattern in _SPAM_PATTERNS)


def extract_business_control_tags(text: str) -> ParsedBusinessTags:
    """Strip internal [URGENT:...], [LEAD], [SPAM] control tags so the client never sees them."""
    if not text:
        return ParsedBusinessTags(clean_text="")

    urgent_match = _URGENT_TAG_RE.search(text)
    urgent_reason = None
    if urgent_match:
        urgent_reason = (urgent_match.group(1) or "требует внимания владельца").strip()

    is_lead = bool(_LEAD_TAG_RE.search(text))
    is_spam = bool(_SPAM_TAG_RE.search(text))

    clean = _URGENT_TAG_RE.sub("", text)
    clean = _LEAD_TAG_RE.sub("", clean)
    clean = _SPAM_TAG_RE.sub("", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()

    return ParsedBusinessTags(
        clean_text=clean,
        urgent_reason=urgent_reason,
        is_lead=is_lead,
        is_spam=is_spam,
    )


def detect_alert_reason(
    incoming_text: str,
    tags: ParsedBusinessTags,
    *,
    is_new_contact: bool,
) -> str | None:
    if tags.urgent_reason:
        return f"🔥 Срочно/важно: {tags.urgent_reason}"
    if tags.is_lead:
        return "💼 Новая заявка / интерес к услугам"
    match = _URGENT_KEYWORDS.search(incoming_text or "")
    if match:
        return f"⚡ Ключевое слово: «{match.group(0)}»"
    if is_new_contact:
        return "🆕 Новый контакт в личке"
    return None


def build_business_system_prompt(
    *,
    contact_profile: ContactProfile | None,
    knowledge_items: list[KnowledgeItem],
    afk_status: str | None,
    owner_timezone: str = "Europe/Moscow",
    memes_enabled: bool = True,
) -> str:
    sections = [PERSONA_PROMPTS["business"]]

    role = contact_profile.contact_role if contact_profile else "default"
    role_hint = CONTACT_ROLE_INSTRUCTIONS.get(role, "")
    if role_hint:
        sections.append(role_hint)

    sections.append(
        f"Текущее время у владельца: {format_owner_time_context(owner_timezone)}. "
        "Учитывай время суток в ответах (не желай доброго утра ночью и не обещай созвон посреди ночи)."
    )

    if afk_status:
        sections.append(
            f"ТЕКУЩИЙ СТАТУС ВЛАДЕЛЬЦА (AFK): {afk_status}. "
            "Если спрашивают, где владелец или когда ответит/освободится — естественно опирайся на этот статус."
        )

    if knowledge_items:
        kb_lines = "\n".join(f"- {item.content}" for item in knowledge_items[:30])
        sections.append(
            f"ФАКТЫ О ВЛАДЕЛЬЦЕ И БАЗА ЗНАНИЙ (используй при ответах, не выдумывай лишнего):\n{kb_lines}"
        )

    if contact_profile:
        dossier_parts = []
        if contact_profile.full_name:
            dossier_parts.append(f"Имя контакта: {contact_profile.full_name}")
        if contact_profile.owner_note:
            dossier_parts.append(f"Заметка владельца: {contact_profile.owner_note}")
        if contact_profile.memory_summary:
            dossier_parts.append(f"Краткое досье из прошлых диалогов:\n{contact_profile.memory_summary}")
        if dossier_parts:
            sections.append("КОНТЕКСТ СОБЕСЕДНИКА:\n" + "\n".join(dossier_parts))

    if memes_enabled and role in ("default", "friend"):
        sections.append(MEME_INSTRUCTION.strip())

    sections.append(
        "СЛУЖЕБНЫЕ ТЕГИ (собеседник их НЕ увидит, они автоматически вырезаются):\n"
        "- Если сообщение срочное, касается денег/встречи/важной проблемы или требует личного участия владельца — "
        "добавь в самом конце тег [URGENT:краткая причина].\n"
        "- Если человек спрашивает про заказ/услуги/сотрудничество — добавь [LEAD].\n"
        "- Если это очевидный спам/реклама/крипто-скам — ответь только тегом [SPAM]."
    )

    return "\n\n".join(sections)


def build_owner_alert_keyboard(chat_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="✍️ Ответить клиенту", callback_data=f"biz_reply:{chat_id}"),
                InlineKeyboardButton(text="⏸ Пауза 1ч", callback_data=f"biz_pause:{chat_id}:60"),
            ],
            [
                InlineKeyboardButton(text="📝 В черновики", callback_data=f"biz_role:{chat_id}:draft"),
                InlineKeyboardButton(text="🚫 Игнор", callback_data=f"biz_role:{chat_id}:ignore"),
                InlineKeyboardButton(text="👤 Карточка", callback_data=f"adm_chat:{chat_id}"),
            ],
        ]
    )


def build_draft_keyboard(draft_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="✅ Отправить", callback_data=f"draft_send:{draft_id}"),
                InlineKeyboardButton(text="❌ Отменить", callback_data=f"draft_cancel:{draft_id}"),
            ],
            [
                InlineKeyboardButton(text="✂️ Короче", callback_data=f"draft_rw:{draft_id}:shorter"),
                InlineKeyboardButton(text="🤝 Мягче", callback_data=f"draft_rw:{draft_id}:softer"),
                InlineKeyboardButton(text="🔥 Жёстче", callback_data=f"draft_rw:{draft_id}:firmer"),
            ],
        ]
    )


async def send_owner_alert(
    bot: Bot,
    owner_chat_id: int,
    *,
    peer_chat_id: int,
    peer_name: str,
    peer_username: str | None,
    reason: str,
    incoming_text: str,
    bot_reply: str | None,
) -> None:
    uname = f" (@{html.escape(peer_username)})" if peer_username else ""
    safe_name = html.escape(peer_name or f"ID {peer_chat_id}")
    safe_in = html.escape((incoming_text or "(медиа)")[:400])
    lines = [
        f"<b>🔔 Business-уведомление</b> — {html.escape(reason)}",
        f"👤 <b>{safe_name}</b>{uname} · <code>{peer_chat_id}</code>",
        "",
        f"<b>Написал(а):</b>\n<blockquote>{safe_in}</blockquote>",
    ]
    if bot_reply:
        safe_reply = html.escape(bot_reply[:400])
        lines.append(f"<b>Ответ бота:</b>\n{safe_reply}")
    else:
        lines.append("<i>Бот не отправлял автоответ (режим VIP / пауза).</i>")

    try:
        await bot.send_message(
            chat_id=owner_chat_id,
            text="\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=build_owner_alert_keyboard(peer_chat_id),
        )
    except Exception as e:
        logger.warning("Failed to send owner alert to %s: %s", owner_chat_id, e)


async def send_owner_draft_card(
    bot: Bot,
    owner_chat_id: int,
    draft: BusinessDraft,
    peer_username: str | None = None,
) -> None:
    uname = f" (@{html.escape(peer_username)})" if peer_username else ""
    text = (
        f"<b>📝 Черновик ответа #{draft.id}</b>\n"
        f"👤 <b>{html.escape(draft.peer_name)}</b>{uname} · <code>{draft.chat_id}</code>\n\n"
        f"<b>Сообщение клиента:</b>\n<blockquote>{html.escape(draft.incoming_text[:400])}</blockquote>\n"
        f"<b>Предложенный ответ:</b>\n{html.escape(draft.draft_text[:1500])}"
    )
    try:
        await bot.send_message(
            chat_id=owner_chat_id,
            text=text,
            parse_mode=ParseMode.HTML,
            reply_markup=build_draft_keyboard(draft.id),
        )
    except Exception as e:
        logger.warning("Failed to send draft card #%s to owner %s: %s", draft.id, owner_chat_id, e)


async def refresh_contact_memory_bg(
    session_factory: async_sessionmaker[AsyncSession],
    ai: AIClient,
    chat_id: int,
) -> None:
    """Background task: compress recent chat history + old dossier into concise long-term memory."""
    try:
        async with session_factory() as session:
            profile = await get_contact_profile(session, chat_id)
            if not profile:
                return
            history = await get_chat_context(session, chat_id, limit=20, max_chars=8000)
            if not history:
                return

            dialogue_lines = [
                f"{'Собеседник' if m['role'] == 'user' else 'Владелец/Бот'}: {m['content'][:400]}"
                for m in history
            ]
            old_summary = profile.memory_summary or "Нет предыдущего досье."
            prompt = (
                f"Старое досье:\n{old_summary}\n\n"
                f"Свежая переписка:\n" + "\n".join(dialogue_lines)
            )
            summary = await ai.complete_utility(
                system_prompt=(
                    "Составь очень краткое фактическое досье о собеседнике для личного ассистента "
                    "(максимум 5 коротких буллитов на русском, без воды): кто этот человек, "
                    "текущие темы/договорённости, стиль общения, открытые вопросы."
                ),
                user_prompt=prompt,
                max_tokens=350,
                temperature=0.2,
            )
            if summary:
                await update_contact_profile(
                    session,
                    chat_id,
                    memory_summary=summary[:1200],
                    reset_summary_counter=True,
                )
                logger.info("Refreshed long-term memory dossier for contact %s", chat_id)
    except Exception as e:
        logger.warning("Background contact memory refresh failed for %s: %s", chat_id, e)


async def rewrite_draft_text(
    ai: AIClient,
    *,
    incoming_text: str,
    current_draft: str,
    style: str,
) -> str | None:
    style_instructions = {
        "shorter": "Сделай ответ в 2 раза короче и лаконичнее, сохранив суть.",
        "softer": "Сделай ответ теплее, мягче и дипломатичнее.",
        "firmer": "Сделай ответ увереннее, суше и жёстче, без лишней вежливости.",
    }
    instruction = style_instructions.get(style, "Улучши формулировку ответа.")
    rewritten = await ai.complete_utility(
        system_prompt=(
            "Ты редактируешь черновик сообщения в Telegram от имени владельца аккаунта. "
            "Верни ТОЛЬКО готовый текст сообщения, без пояснений и без markdown."
        ),
        user_prompt=(
            f"Сообщение собеседника:\n{incoming_text[:600]}\n\n"
            f"Текущий черновик:\n{current_draft[:1000]}\n\n"
            f"Задача: {instruction}"
        ),
        max_tokens=500,
        temperature=0.5,
    )
    return rewritten or None


async def generate_daily_digest(
    ai: AIClient,
    rows: list[tuple[Message, ContactProfile | None]],
) -> str:
    if not rows:
        return "За последние 24 часа в Business-личке не было сообщений."

    grouped: dict[int, list[str]] = {}
    names: dict[int, str] = {}
    for msg, profile in rows:
        cid = msg.telegram_id
        names[cid] = profile.full_name if profile and profile.full_name else f"ID {cid}"
        if msg.role == "owner":
            grouped.setdefault(cid, []).append(f"Владелец лично: {msg.bot_reply[:200]}")
        else:
            grouped.setdefault(cid, []).append(
                f"Клиент: {msg.text[:200]} | Бот: {msg.bot_reply[:200]}"
            )

    transcript_blocks = []
    for cid, entries in grouped.items():
        header = f"=== {names[cid]} (chat_id={cid}) ==="
        transcript_blocks.append(header + "\n" + "\n".join(entries[-8:]))

    digest = await ai.complete_utility(
        system_prompt=(
            "Ты — личный бизнес-ассистент. Сделай структурированный дайджест переписок за сутки на русском.\n"
            "Для каждого контакта укажи: имя, суть обращения (1 строка), статус (решено ботом / ждёт ответа владельца / владелец уже ответил).\n"
            "В конце выдели блок «Требует твоего внимания» (если есть незакрытые или важные вопросы). Будь краток и конкретен."
        ),
        user_prompt="\n\n".join(transcript_blocks)[:10000],
        max_tokens=900,
        temperature=0.25,
    )
    return digest or "Не удалось сформировать дайджест — попробуйте ещё раз."
