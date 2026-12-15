"""Text-to-Speech using Google TTS + Opus encoding with duration metadata."""

import asyncio
import logging
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass

from gtts import gTTS

logger = logging.getLogger(__name__)

MAX_TTS_CHARS = 1000
SHORT_AUTO_VOICE_MAX_CHARS = 360
FFMPEG_TIMEOUT_SEC = 30

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_URL_RE = re.compile(r"https?://\S+")
_MARKDOWN_SYMBOLS_RE = re.compile(r"[*_~#>\[\]]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")
_LATIN_RE = re.compile(r"[a-zA-Z]")


@dataclass(frozen=True)
class TTSResult:
    audio_bytes: bytes
    duration: int


def has_code_block(text: str) -> bool:
    return "```" in text


def should_auto_voice(text: str, voice_mode: str, *, is_error: bool = False) -> bool:
    """Decide whether a reply should be automatically voiced."""
    if is_error or not text or voice_mode == "off":
        return False
    if has_code_block(text):
        return False
    if voice_mode == "short":
        return len(text) <= SHORT_AUTO_VOICE_MAX_CHARS
    if voice_mode == "always":
        return True
    return False


def detect_tts_lang(text: str) -> str:
    """Detect Russian vs English for gTTS."""
    cyrillic = len(_CYRILLIC_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if cyrillic == 0 and latin > 0:
        return "en"
    if latin > cyrillic * 3:
        return "en"
    return "ru"


def prepare_text_for_tts(text: str, max_chars: int = MAX_TTS_CHARS) -> str:
    """Strip Markdown, code blocks, and URLs so TTS sounds natural and never reads code aloud."""
    if not text:
        return ""
    cleaned = _FENCED_CODE_RE.sub(" (код в тексте сообщения) ", text)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _MARKDOWN_SYMBOLS_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_chars:
        cut = cleaned.rfind(" ", 0, max_chars)
        cleaned = cleaned[: cut if cut > max_chars // 2 else max_chars].rstrip(".,;:- ") + "."
    return cleaned


async def text_to_speech(text: str) -> TTSResult | None:
    """Convert text to Telegram-native OGG/Opus voice message with accurate duration."""
    speech_text = prepare_text_for_tts(text)
    if not speech_text:
        return None

    lang = detect_tts_lang(speech_text)
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, _generate_audio_sync, speech_text, lang)
        if result:
            logger.info(
                "TTS generated: %d bytes, %ds, lang=%s",
                len(result.audio_bytes),
                result.duration,
                lang,
            )
        return result
    except Exception as e:
        logger.error("TTS error: %s", e, exc_info=True)
        return None


def _probe_duration(path: str) -> int:
    try:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if probe.returncode == 0:
            raw = probe.stdout.decode("utf-8", errors="ignore").strip()
            if raw:
                return max(1, int(round(float(raw))))
    except Exception as e:
        logger.debug("ffprobe duration failed: %s", e)
    return 1


def _generate_audio_sync(text: str, lang: str) -> TTSResult | None:
    """Generate mono 24kbps OGG/Opus audio from text (runs in thread pool)."""
    tmp_mp3_path = ""
    tmp_ogg_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_mp3:
            tmp_mp3_path = tmp_mp3.name
        tmp_ogg_path = tmp_mp3_path[:-4] + ".ogg"

        tts = gTTS(text=text, lang=lang)
        tts.save(tmp_mp3_path)

        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                tmp_mp3_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "libopus",
                "-b:a",
                "24k",
                "-vbr",
                "on",
                "-application",
                "voip",
                tmp_ogg_path,
            ],
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SEC,
            check=False,
        )
        if result.returncode != 0:
            logger.warning("ffmpeg opus encode failed: %s", result.stderr.decode(errors="ignore")[:300])
            return None

        duration = _probe_duration(tmp_ogg_path)
        with open(tmp_ogg_path, "rb") as f:
            audio_bytes = f.read()

        if not audio_bytes:
            return None
        return TTSResult(audio_bytes=audio_bytes, duration=duration)
    finally:
        for path in (tmp_mp3_path, tmp_ogg_path):
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass
