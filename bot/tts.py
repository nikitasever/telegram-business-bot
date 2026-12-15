"""Lifelike Neural Text-to-Speech (Microsoft Azure Neural via edge-tts + gTTS fallback + Opus)."""

import asyncio
import logging
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass

import edge_tts
from gtts import gTTS

logger = logging.getLogger(__name__)

MAX_TTS_CHARS = 1200
SHORT_AUTO_VOICE_MAX_CHARS = 360
FFMPEG_TIMEOUT_SEC = 30
EDGE_TTS_TIMEOUT_SEC = 20

VOICE_SPEAKER_LABELS: dict[str, str] = {
    "dmitry": "🎙 Дмитрий (муж.)",
    "svetlana": "🎙 Светлана (жен.)",
}

EDGE_VOICES: dict[tuple[str, str], str] = {
    ("ru", "dmitry"): "ru-RU-DmitryNeural",
    ("ru", "svetlana"): "ru-RU-SvetlanaNeural",
    ("en", "dmitry"): "en-US-AndrewMultilingualNeural",
    ("en", "svetlana"): "en-US-AvaMultilingualNeural",
}

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_URL_RE = re.compile(r"https?://\S+")
_MARKDOWN_SYMBOLS_RE = re.compile(r"[*_~#>\[\]]+")
_EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F\U0000200D]+"
)
_WHITESPACE_RE = re.compile(r"\s+")
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")
_LATIN_RE = re.compile(r"[a-zA-Z]")


@dataclass(frozen=True)
class TTSResult:
    audio_bytes: bytes
    duration: int
    engine: str = "edge-neural"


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
    """Detect Russian vs English for TTS."""
    cyrillic = len(_CYRILLIC_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if cyrillic == 0 and latin > 0:
        return "en"
    if latin > cyrillic * 3:
        return "en"
    return "ru"


def resolve_edge_voice(lang: str, speaker: str = "dmitry") -> str:
    key = (lang if lang in ("ru", "en") else "ru", speaker if speaker in ("dmitry", "svetlana") else "dmitry")
    return EDGE_VOICES.get(key, "ru-RU-DmitryNeural")


def prepare_text_for_tts(text: str, max_chars: int = MAX_TTS_CHARS) -> str:
    """Strip Markdown, code blocks, emojis, and URLs so neural TTS sounds completely natural."""
    if not text:
        return ""
    cleaned = _FENCED_CODE_RE.sub(" (код в тексте сообщения) ", text)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = _MARKDOWN_SYMBOLS_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_chars:
        cut = cleaned.rfind(" ", 0, max_chars)
        cleaned = cleaned[: cut if cut > max_chars // 2 else max_chars].rstrip(".,;:- ") + "."
    return cleaned


async def _synthesize_edge_mp3(text: str, voice: str) -> bytes | None:
    try:
        comm = edge_tts.Communicate(text=text, voice=voice, rate="+3%")
        buf = bytearray()

        async def _collect() -> None:
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk["data"])

        await asyncio.wait_for(_collect(), timeout=EDGE_TTS_TIMEOUT_SEC)
        return bytes(buf) if buf else None
    except Exception as e:
        logger.warning("Edge Neural TTS (%s) failed, will try fallback: %s", voice, e)
        return None


def _synthesize_gtts_mp3_sync(text: str, lang: str) -> bytes | None:
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
        gTTS(text=text, lang=lang).save(tmp_path)
        with open(tmp_path, "rb") as f:
            data = f.read()
        return data if data else None
    except Exception as e:
        logger.error("gTTS fallback error: %s", e)
        return None
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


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


def _transcode_mp3_to_opus_sync(mp3_bytes: bytes, engine: str) -> TTSResult | None:
    tmp_mp3_path = ""
    tmp_ogg_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_mp3:
            tmp_mp3.write(mp3_bytes)
            tmp_mp3_path = tmp_mp3.name
        tmp_ogg_path = tmp_mp3_path[:-4] + ".ogg"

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
                "28k",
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
        return TTSResult(audio_bytes=audio_bytes, duration=duration, engine=engine)
    finally:
        for path in (tmp_mp3_path, tmp_ogg_path):
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass


async def text_to_speech(text: str, *, speaker: str = "dmitry") -> TTSResult | None:
    """Convert text to lifelike Telegram-native OGG/Opus voice message with accurate duration."""
    speech_text = prepare_text_for_tts(text)
    if not speech_text:
        return None

    lang = detect_tts_lang(speech_text)
    voice = resolve_edge_voice(lang, speaker)

    engine = "edge-neural"
    mp3_bytes = await _synthesize_edge_mp3(speech_text, voice)
    if not mp3_bytes:
        engine = "gtts-fallback"
        loop = asyncio.get_running_loop()
        mp3_bytes = await loop.run_in_executor(None, _synthesize_gtts_mp3_sync, speech_text, lang)
    if not mp3_bytes:
        return None

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, _transcode_mp3_to_opus_sync, mp3_bytes, engine)
        if result:
            logger.info(
                "TTS generated (%s/%s): %d bytes, %ds",
                result.engine,
                voice,
                len(result.audio_bytes),
                result.duration,
            )
        return result
    except Exception as e:
        logger.error("TTS transcode error: %s", e, exc_info=True)
        return None
