import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_LLM_MODEL = "meta/muse-ember-1.1:free,nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-3.5-super-vl:free"
DEFAULT_VISION_MODEL = "meta/muse-ember-1.1:free,nvidia/nemotron-3.5-super-vl:free"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen,gemini-3.8-flash,gemini-3.5-flash-lite"


def _parse_int_set(raw: str | None) -> frozenset[int]:
    if not raw:
        return frozenset()
    result: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        try:
            result.add(int(cleaned))
        except ValueError:
            raise ValueError(f"Invalid integer in ADMIN_IDS: {cleaned!r}")
    return frozenset(result)


def _normalize_database_url(url: str) -> str:
    """Normalize Railway/Heroku PostgreSQL URLs to SQLAlchemy asyncpg dialect."""
    if url.startswith("postgresql+asyncpg://"):
        return url
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


def _parse_positive_int(raw: str | None, default: int, name: str) -> int:
    if not raw:
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


@dataclass(frozen=True)
class Config:
    bot_token: str
    database_url: str
    groq_api_key: str
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_api_key: str = ""
    llm_model: str = DEFAULT_LLM_MODEL
    llm_vision_model: str = DEFAULT_VISION_MODEL
    admin_ids: frozenset[int] = field(default_factory=frozenset)
    gemini_api_key: str | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    business_auto_pause_minutes: int = 30
    business_debounce_seconds: float = 4.0
    business_debounce_max_seconds: float = 12.0
    owner_timezone: str = "Europe/Moscow"
    max_context_messages: int = 24
    max_context_chars: int = 12000
    default_voice_mode: str = "off"  # off | short | always
    business_voice_mode: str = "off"  # off | short | always

    @classmethod
    def from_env(cls) -> "Config":
        bot_token = os.getenv("BOT_TOKEN")
        if not bot_token:
            raise ValueError("BOT_TOKEN is not set")

        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise ValueError("DATABASE_URL is not set")

        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is not set")

        llm_base_url = (os.getenv("LLM_BASE_URL") or DEFAULT_LLM_BASE_URL).strip()
        llm_api_key = (os.getenv("LLM_API_KEY") or groq_api_key).strip()
        llm_model = (os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
        llm_vision_model = (os.getenv("LLM_VISION_MODEL") or DEFAULT_VISION_MODEL).strip()

        admin_ids = _parse_int_set(os.getenv("ADMIN_IDS"))
        gemini_api_key = os.getenv("GEMINI_API_KEY") or None
        gemini_model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()

        default_voice_mode = (os.getenv("DEFAULT_VOICE_MODE") or "off").strip().lower()
        if default_voice_mode not in {"off", "short", "always"}:
            default_voice_mode = "off"

        business_voice_mode = (os.getenv("BUSINESS_VOICE_MODE") or "off").strip().lower()
        if business_voice_mode not in {"off", "short", "always"}:
            business_voice_mode = "off"

        return cls(
            bot_token=bot_token,
            database_url=_normalize_database_url(database_url),
            groq_api_key=groq_api_key,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            llm_model=llm_model,
            llm_vision_model=llm_vision_model,
            admin_ids=admin_ids,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            business_auto_pause_minutes=_parse_positive_int(
                os.getenv("BUSINESS_AUTO_PAUSE_MINUTES"), 30, "BUSINESS_AUTO_PAUSE_MINUTES"
            ),
            business_debounce_seconds=max(
                0.0, float(os.getenv("BUSINESS_DEBOUNCE_SECONDS") or 4.0)
            ),
            business_debounce_max_seconds=max(
                1.0, float(os.getenv("BUSINESS_DEBOUNCE_MAX_SECONDS") or 12.0)
            ),
            owner_timezone=(os.getenv("OWNER_TIMEZONE") or "Europe/Moscow").strip(),
            max_context_messages=_parse_positive_int(
                os.getenv("MAX_CONTEXT_MESSAGES"), 24, "MAX_CONTEXT_MESSAGES"
            ),
            max_context_chars=_parse_positive_int(
                os.getenv("MAX_CONTEXT_CHARS"), 12000, "MAX_CONTEXT_CHARS"
            ),
            default_voice_mode=default_voice_mode,
            business_voice_mode=business_voice_mode,
        )
