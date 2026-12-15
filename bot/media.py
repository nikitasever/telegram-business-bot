"""Unified media extraction utilities with single-download video handling and non-blocking parsing."""

import asyncio
import base64
import io
import logging
import os
import tempfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from aiogram import Bot
from aiogram.types import Message

if TYPE_CHECKING:
    from bot.ai_client import AIClient

logger = logging.getLogger(__name__)

MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024  # Telegram Bot API limit (20 MB)
MAX_DOC_CHARS = 5000
FFMPEG_TIMEOUT_SEC = 25


@dataclass
class ExtractedContent:
    full_text: str
    images_base64: list[str] = field(default_factory=list)
    media_type: str | None = None
    file_id: str | None = None
    file_name: str | None = None


def detect_media(message: Message) -> tuple[str | None, str | None, str | None]:
    if message.photo:
        return "photo", message.photo[-1].file_id, None
    if message.video:
        return "video", message.video.file_id, message.video.file_name
    if message.voice:
        return "voice", message.voice.file_id, None
    if message.audio:
        return "audio", message.audio.file_id, message.audio.file_name
    if message.video_note:
        return "video", message.video_note.file_id, None
    if message.document:
        return "document", message.document.file_id, message.document.file_name
    return None, None, None


async def _download_file_bytes(bot: Bot, file_id: str, file_size: int | None = None) -> bytes | None:
    if file_size and file_size > MAX_DOWNLOAD_BYTES:
        logger.warning("Skipping file %s: size %d exceeds 20MB limit", file_id, file_size)
        return None
    try:
        file = await bot.get_file(file_id)
        buffer = io.BytesIO()
        await bot.download_file(file.file_path, buffer)
        return buffer.getvalue()
    except Exception as e:
        logger.error("Failed to download file %s: %s", file_id, e, exc_info=True)
        return None


async def _extract_frames_from_path(video_path: str, max_frames: int = 3) -> list[str]:
    """Extract evenly spaced JPEG keyframes from a local video file."""
    frames: list[str] = []
    try:
        probe = await asyncio.create_subprocess_exec(
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(probe.communicate(), timeout=10)
        try:
            duration = max(0.5, float(stdout.decode().strip()))
        except (ValueError, AttributeError):
            duration = 6.0

        intervals = [duration * i / (max_frames + 1) for i in range(1, max_frames + 1)]
        for ts in intervals:
            frame_path = ""
            try:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as frame_tmp:
                    frame_path = frame_tmp.name

                proc = await asyncio.create_subprocess_exec(
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    video_path,
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale='min(1024,iw)':-2",
                    "-q:v",
                    "5",
                    frame_path,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await asyncio.wait_for(proc.communicate(), timeout=FFMPEG_TIMEOUT_SEC)

                if os.path.exists(frame_path):
                    with open(frame_path, "rb") as f:
                        data = f.read()
                    if data:
                        frames.append(base64.b64encode(data).decode("utf-8"))
            finally:
                if frame_path:
                    try:
                        os.unlink(frame_path)
                    except OSError:
                        pass
    except Exception as e:
        logger.error("Failed to extract video frames: %s", e, exc_info=True)
    return frames


async def _extract_audio_ogg_from_video(video_path: str) -> bytes | None:
    """Extract compressed audio track from a video/video_note for Whisper."""
    audio_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
            audio_path = tmp.name

        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libopus",
            "-b:a",
            "24k",
            audio_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=FFMPEG_TIMEOUT_SEC)
        if proc.returncode == 0 and os.path.exists(audio_path):
            with open(audio_path, "rb") as f:
                data = f.read()
            return data if data else None
    except Exception as e:
        logger.debug("Video audio extraction skipped: %s", e)
    finally:
        if audio_path:
            try:
                os.unlink(audio_path)
            except OSError:
                pass
    return None


def _extract_pdf_text_sync(raw_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(raw_bytes))
    text_parts = [(page.extract_text() or "") for page in reader.pages[:20]]
    text = "\n".join(text_parts).strip()
    return text[:MAX_DOC_CHARS]


def _extract_docx_text_sync(raw_bytes: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(raw_bytes))
    text = "\n".join(p.text for p in doc.paragraphs).strip()
    return text[:MAX_DOC_CHARS]


async def extract_document_text(message: Message, bot: Bot) -> str | None:
    """Download and extract text from PDF, DOCX, or plain text document without blocking event loop."""
    doc = message.document
    if not doc or not doc.mime_type:
        return None

    raw_bytes = await _download_file_bytes(bot, doc.file_id, doc.file_size)
    if not raw_bytes:
        return None

    try:
        if doc.mime_type == "application/pdf":
            return await asyncio.to_thread(_extract_pdf_text_sync, raw_bytes)
        if doc.mime_type in (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/msword",
        ):
            return await asyncio.to_thread(_extract_docx_text_sync, raw_bytes)
        if doc.mime_type.startswith("text/") or doc.mime_type in (
            "application/json",
            "application/xml",
            "application/javascript",
        ):
            return raw_bytes.decode("utf-8", errors="replace")[:MAX_DOC_CHARS]
    except Exception as e:
        logger.error("Failed to parse document %s: %s", doc.file_name, e, exc_info=True)
    return None


def _extract_reply_and_forward_prefix(message: Message) -> list[str]:
    """Capture quoted reply text and forwarded origin so LLM sees full conversational context."""
    parts: list[str] = []

    reply = getattr(message, "reply_to_message", None)
    if reply is not None:
        reply_text = (getattr(reply, "text", None) or getattr(reply, "caption", None) or "").strip()
        reply_author = ""
        reply_user = getattr(reply, "from_user", None)
        if reply_user is not None:
            reply_author = getattr(reply_user, "full_name", "") or getattr(reply_user, "username", "") or ""
        if reply_text:
            snippet = reply_text[:300].replace("\n", " ")
            if reply_author:
                parts.append(f'[В ответ на сообщение от {reply_author}: "{snippet}"]')
            else:
                parts.append(f'[В ответ на сообщение: "{snippet}"]')

    fwd = getattr(message, "forward_origin", None)
    if fwd is not None:
        sender_name = ""
        if getattr(fwd, "sender_user", None):
            sender_name = getattr(fwd.sender_user, "full_name", "") or ""
        elif getattr(fwd, "sender_user_name", None):
            sender_name = fwd.sender_user_name
        elif getattr(fwd, "chat", None):
            sender_name = getattr(fwd.chat, "title", "") or ""
        if sender_name:
            parts.append(f"[Переслано от: {sender_name}]")
        else:
            parts.append("[Пересланное сообщение]")

    return parts


def merge_extracted_contents(items: list[ExtractedContent]) -> ExtractedContent:
    """Merge a burst of debounced messages or a photo album into a single multimodal turn."""
    if not items:
        return ExtractedContent(full_text="")
    if len(items) == 1:
        return items[0]

    texts: list[str] = []
    images: list[str] = []
    media_type: str | None = None
    file_id: str | None = None
    file_name: str | None = None

    for item in items:
        if item.full_text:
            texts.append(item.full_text)
        for img in item.images_base64:
            if len(images) < 3:
                images.append(img)
        if media_type is None and item.media_type:
            media_type = item.media_type
            file_id = item.file_id
            file_name = item.file_name

    return ExtractedContent(
        full_text="\n".join(texts).strip(),
        images_base64=images,
        media_type=media_type,
        file_id=file_id,
        file_name=file_name,
    )


async def extract_message_content(
    message: Message, bot: Bot, ai: "AIClient"
) -> ExtractedContent:
    """
    Extract text, reply/forward context, images, video frames + speech, voice transcripts,
    or document text from any Telegram message with single-download media handling.
    """
    text = (message.text or message.caption or "").strip()
    media_type, file_id, file_name = detect_media(message)
    images_base64: list[str] = []
    extra_parts: list[str] = _extract_reply_and_forward_prefix(message)

    # 1. Photo or image document
    if message.photo:
        raw = await _download_file_bytes(bot, message.photo[-1].file_id, message.photo[-1].file_size)
        if raw:
            images_base64.append(base64.b64encode(raw).decode("utf-8"))
    elif (
        message.document
        and message.document.mime_type
        and message.document.mime_type.startswith("image/")
    ):
        raw = await _download_file_bytes(bot, message.document.file_id, message.document.file_size)
        if raw:
            images_base64.append(base64.b64encode(raw).decode("utf-8"))

    # 2. Voice or audio
    elif message.voice or message.audio:
        obj = message.voice or message.audio
        filename = "voice.ogg" if message.voice else (message.audio.file_name or "audio.mp3")
        raw = await _download_file_bytes(bot, obj.file_id, obj.file_size)
        if raw:
            transcript = await ai.transcribe_audio(raw, filename)
            if transcript:
                extra_parts.append(f"[Голосовое сообщение]: {transcript}")

    # 3. Video / video_note / video document (downloaded ONCE)
    elif (
        message.video
        or message.video_note
        or (
            message.document
            and message.document.mime_type
            and message.document.mime_type.startswith("video/")
        )
    ):
        video_obj = message.video or message.video_note or message.document
        raw = await _download_file_bytes(bot, video_obj.file_id, video_obj.file_size)
        if raw:
            tmp_video_path = ""
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                    tmp.write(raw)
                    tmp_video_path = tmp.name

                frames_task = asyncio.create_task(_extract_frames_from_path(tmp_video_path, max_frames=3))
                audio_task = (
                    asyncio.create_task(_extract_audio_ogg_from_video(tmp_video_path))
                    if message.video_note or message.video
                    else None
                )

                frames = await frames_task
                if frames:
                    images_base64.extend(frames)
                    extra_parts.append(f"[Видео: извлечено {len(frames)} кадров для анализа]")

                if audio_task:
                    audio_ogg = await audio_task
                    if audio_ogg:
                        transcript = await ai.transcribe_audio(audio_ogg, "video_audio.ogg")
                        if transcript:
                            label = "Речь из видеосообщения" if message.video_note else "Речь из видео"
                            extra_parts.append(f"[{label}]: {transcript}")
            finally:
                if tmp_video_path:
                    try:
                        os.unlink(tmp_video_path)
                    except OSError:
                        pass

    # 4. Non-image, non-video document (PDF, DOCX, TXT, JSON, etc.)
    elif message.document:
        doc_text = await extract_document_text(message, bot)
        if doc_text:
            doc_title = f" ({message.document.file_name})" if message.document.file_name else ""
            extra_parts.append(f"[Содержимое документа{doc_title}]:\n{doc_text}")

    blocks = []
    if extra_parts:
        blocks.append("\n".join(extra_parts))
    if text:
        blocks.append(text)
    full_text = "\n\n".join(blocks).strip()

    return ExtractedContent(
        full_text=full_text,
        images_base64=images_base64,
        media_type=media_type,
        file_id=file_id,
        file_name=file_name,
    )
