"""Telegram HTML formatting, safe message chunking, and typing indicators."""

import asyncio
import html
import logging
import re
from contextlib import asynccontextmanager
from typing import AsyncIterator

from aiogram import Bot
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import InlineKeyboardMarkup, Message

logger = logging.getLogger(__name__)

MAX_TELEGRAM_TEXT = 3900

_FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n?(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+(.+)$")
_BOLD_ASTERISK_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_BOLD_UNDERSCORE_RE = re.compile(r"__(.+?)__", re.DOTALL)
_STRIKE_RE = re.compile(r"~~(.+?)~~", re.DOTALL)
_ITALIC_ASTERISK_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_ITALIC_UNDERSCORE_RE = re.compile(r"(?<!\w)_([^_\n]+?)_(?!\w)")
_BLOCKQUOTE_RE = re.compile(r"(?m)(?:^&gt;\s?.*(?:\n|$))+")


def markdown_to_telegram_html(text: str) -> str:
    """
    Convert common LLM Markdown into Telegram-safe HTML.
    Protects fenced and inline code blocks from formatting mutations and escapes HTML entities.
    """
    if not text:
        return ""

    placeholders: list[str] = []

    def _stash(rendered_html: str) -> str:
        idx = len(placeholders)
        placeholders.append(rendered_html)
        return f"\x00PH{idx}\x00"

    # 1. Extract fenced code blocks first
    def _replace_fenced(match: re.Match) -> str:
        lang = re.sub(r"[^a-zA-Z0-9_+-]", "", match.group(1) or "")
        code = html.escape(match.group(2).strip("\n"))
        if lang:
            return _stash(f'<pre><code class="language-{lang}">{code}</code></pre>')
        return _stash(f"<pre><code>{code}</code></pre>")

    work = _FENCED_CODE_RE.sub(_replace_fenced, text)

    # 2. Extract inline code
    def _replace_inline_code(match: re.Match) -> str:
        return _stash(f"<code>{html.escape(match.group(1))}</code>")

    work = _INLINE_CODE_RE.sub(_replace_inline_code, work)

    # 3. Escape raw HTML everywhere outside stashed code blocks
    work = html.escape(work, quote=False)

    # 4. Extract Markdown links so URL underscores aren't italicized
    def _replace_link(match: re.Match) -> str:
        label = match.group(1)
        url = html.escape(match.group(2), quote=True)
        return _stash(f'<a href="{url}">{label}</a>')

    work = _LINK_RE.sub(_replace_link, work)

    # 5. Headings -> bold line
    work = _HEADING_RE.sub(r"<b>\1</b>", work)

    # 6. Blockquotes (lines starting with escaped '>')
    def _replace_blockquote(match: re.Match) -> str:
        block = match.group(0).rstrip("\n")
        inner = re.sub(r"(?m)^&gt;\s?", "", block)
        return f"<blockquote>{inner}</blockquote>\n"

    work = _BLOCKQUOTE_RE.sub(_replace_blockquote, work)

    # 7. Inline formatting
    work = _BOLD_ASTERISK_RE.sub(r"<b>\1</b>", work)
    work = _BOLD_UNDERSCORE_RE.sub(r"<b>\1</b>", work)
    work = _STRIKE_RE.sub(r"<s>\1</s>", work)
    work = _ITALIC_ASTERISK_RE.sub(r"<i>\1</i>", work)
    work = _ITALIC_UNDERSCORE_RE.sub(r"<i>\1</i>", work)

    # 8. Restore stashed HTML tokens
    for idx, rendered in enumerate(placeholders):
        work = work.replace(f"\x00PH{idx}\x00", rendered)

    return work.strip()


def split_telegram_text(text: str, limit: int = MAX_TELEGRAM_TEXT) -> list[str]:
    """
    Split long Markdown text into Telegram-sized chunks without breaking fenced code blocks.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    open_fence_lang: str | None = None

    while remaining:
        prefix = f"```{open_fence_lang}\n" if open_fence_lang is not None else ""
        available = max(200, limit - len(prefix) - 8)

        if len(remaining) <= available:
            chunk_body = remaining
            remaining = ""
        else:
            split_at = remaining.rfind("\n\n", 0, available)
            if split_at < available // 3:
                split_at = remaining.rfind("\n", 0, available)
            if split_at < available // 3:
                split_at = remaining.rfind(" ", 0, available)
            if split_at <= 0:
                split_at = available
            chunk_body = remaining[:split_at].rstrip()
            remaining = remaining[split_at:].lstrip("\n")

        chunk = prefix + chunk_body

        # Track whether a fenced code block remains open at the end of this chunk
        fences = list(re.finditer(r"(?m)^```([a-zA-Z0-9_+-]*)\s*$", chunk))
        if len(fences) % 2 == 1:
            open_fence_lang = fences[-1].group(1)
            chunk = chunk + "\n```"
        else:
            open_fence_lang = None

        chunks.append(chunk)

    return chunks


async def send_formatted_reply(
    message: Message,
    text: str,
    *,
    reply_markup: InlineKeyboardMarkup | None = None,
    use_html: bool = True,
) -> list[Message]:
    """
    Send text (split safely if > 3900 chars) rendered as Telegram HTML,
    with automatic fallback to plain text on TelegramBadRequest.
    """
    chunks = split_telegram_text(text)
    if not chunks:
        return []

    sent_messages: list[Message] = []
    for idx, chunk in enumerate(chunks):
        markup = reply_markup if idx == len(chunks) - 1 else None
        if use_html:
            rendered = markdown_to_telegram_html(chunk)
            try:
                sent = await message.answer(
                    rendered,
                    parse_mode=ParseMode.HTML,
                    reply_markup=markup,
                )
                sent_messages.append(sent)
                continue
            except TelegramBadRequest as e:
                logger.warning("HTML parse_mode failed, falling back to plain text: %s", e)

        sent = await message.answer(chunk, reply_markup=markup)
        sent_messages.append(sent)

    return sent_messages


@asynccontextmanager
async def keep_typing(
    bot: Bot,
    chat_id: int,
    *,
    action: ChatAction = ChatAction.TYPING,
    business_connection_id: str | None = None,
    interval: float = 4.0,
) -> AsyncIterator[None]:
    """Continuously send ChatAction while an async operation is running."""
    stop_event = asyncio.Event()

    async def _loop() -> None:
        while not stop_event.is_set():
            try:
                kwargs: dict = {"chat_id": chat_id, "action": action}
                if business_connection_id:
                    kwargs["business_connection_id"] = business_connection_id
                await bot.send_chat_action(**kwargs)
            except Exception as e:
                logger.debug("send_chat_action skipped: %s", e)
                return
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue

    task = asyncio.create_task(_loop())
    try:
        yield
    finally:
        stop_event.set()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
