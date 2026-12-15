import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import AsyncIterator

import aiohttp
from groq import APIConnectionError, APITimeoutError, AsyncGroq, RateLimitError
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# Detects stray non-Russian/Latin script tokens (CJK, kana, Hangul, Thai, Arabic, Hebrew, Devanagari)
_FOREIGN_RE = re.compile(
    r"[\u0600-\u06ff\u0590-\u05ff\u0900-\u097f\u0e00-\u0e7f"
    r"\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)

# Control/markup artifacts leaked occasionally by open-weight models
_ARTIFACT_RE = re.compile(r"\]\]>|<\|[^|>]*\|>|</?s>|<\|?endoftext\|?>")


def has_foreign_script(text: str) -> bool:
    return bool(_FOREIGN_RE.search(text))


def clean_reply_artifacts(text: str) -> str:
    return _ARTIFACT_RE.sub("", text).strip()


# Supported Telegram standard reactions
ALLOWED_REACTIONS: frozenset[str] = frozenset(
    {
        "👍", "👎", "❤", "🔥", "🥰", "👏", "😁", "🤔", "🤯", "😱", "🤬", "😢",
        "🎉", "🤩", "🤮", "💩", "🙏", "👌", "🕊", "🤡", "🥱", "🥴", "😍", "🐳",
        "❤‍🔥", "🌚", "🌭", "💯", "🤣", "⚡", "🍌", "🏆", "💔", "🤨", "😐", "🍓",
        "🍾", "💋", "🖕", "😈", "😴", "😭", "🤓", "👻", "👨‍💻", "👀", "🎃", "🙈",
        "😇", "😨", "🤝", "✍", "🤗", "🫡", "🎅", "🎄", "☃", "💅", "🤪", "🗿",
        "🆒", "💘", "🙉", "🦄", "😘", "💊", "🙊", "😎", "👾", "🤷‍♂", "🤷",
        "🤷‍♀", "😡",
    }
)

PERSONA_PROMPTS: dict[str, str] = {
    "assistant": (
        "Ты — умный, живой и полезный AI-ассистент в Telegram. "
        "Отвечай чётко, по делу, без канцелярита и шаблонов «как языковая модель».\n"
        "- Ты умеешь анализировать текст, фото, кадры из видео, голосовые сообщения, кружки и документы (PDF, DOCX, TXT).\n"
        "- Пользователь может управлять настройками через команды /settings, /mode, /voice, /clear, /help.\n"
        "- Для кода используй fenced-блоки Markdown (```python ... ```), для структуры — аккуратные списки и **жирный** текст.\n"
        "- Отвечай на том же языке, на котором написал пользователь."
    ),
    "business": (
        "Ты ведёшь личную переписку в мессенджере от имени владельца аккаунта — как живой человек, "
        "а не робот-автоответчик. Никогда не используй шаблонные фразы «как языковая модель».\n"
        "Правила:\n"
        "- Подстраивайся под тон собеседника: если пишут спокойно или по делу — отвечай дружелюбно, кратко и по существу; "
        "если шутят — поддерживай юмор; если хамят или провоцируют — отвечай сухо, жёстко и с чувством собственного достоинства, "
        "без извинений и подхалимства.\n"
        "- Используй контекст переписки и не повторяй уже обсуждённое.\n"
        "- Если вопрос требует личного решения владельца (точные договорённости, оплаты, встречи) — "
        "скажи, что передашь информацию владельцу и он свяжется лично.\n"
        "- Пиши кратко, живым языком, без markdown-разметки.\n"
        "- Отвечай на том же языке, на котором написано сообщение."
    ),
    "friendly": (
        "Ты — остроумный, живой собеседник и помощник в Telegram. "
        "Общайся легко, естественно, с юмором и иронией, но на серьёзные вопросы давай толковый и точный ответ.\n"
        "- Понимаешь фото, видео, голосовые и документы.\n"
        "- Для кода и списков используй аккуратный Markdown.\n"
        "- Отвечай на языке собеседника."
    ),
    "coder": (
        "Ты — сильный Senior Software Engineer и архитектор. "
        "Давай лаконичные, рабочие, production-ready решения без воды.\n"
        "- Всегда оформляй код в блоки ```язык ... ```.\n"
        "- Указывай крайние случаи, сложность и потенциальные баги, если это важно.\n"
        "- Отвечай на языке пользователя."
    ),
}

MEME_INSTRUCTION = (
    "\n\nЕсли в конце ответа реально уместен и смешон мем — добавь на отдельной последней строке "
    "тег [MEME:тема] на английском (например: [MEME:fine], [MEME:success], [MEME:thinking]). "
    "Добавляй мем редко, только когда это действительно к месту, не на каждое сообщение."
)

REACTION_PROMPT = (
    "Выбери ОДНУ самую подходящую реакцию-эмодзи из списка: "
    + " ".join(sorted(ALLOWED_REACTIONS))
    + "\nОтветь ТОЛЬКО одним эмодзи, без текста и пояснений."
)

# Verified live Groq models (fallback chain when primary LLM_* models fail)
GROQ_TEXT_MODELS: list[str] = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]
GROQ_REACTION_MODELS: list[str] = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
WHISPER_MODELS: list[str] = ["whisper-large-v3-turbo", "whisper-large-v3"]
DEFAULT_GEMINI_MODELS: list[str] = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
MODEL_COOLDOWN_SEC = 120.0

_MEME_TAG_RE = re.compile(r"\[MEME:([^\]]+)\]", re.IGNORECASE)


@dataclass(frozen=True)
class AIReply:
    text: str
    meme_query: str | None = None
    model_used: str = ""
    is_error: bool = False


class AIClient:
    def __init__(
        self,
        api_key: str,
        *,
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
        llm_model: str | None = None,
        llm_vision_model: str | None = None,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        timeout: float = 35.0,
    ) -> None:
        self.client = AsyncGroq(api_key=api_key, timeout=timeout, max_retries=1)
        self.primary: AsyncOpenAI | None = None
        self.primary_models: list[str] = []
        self.vision_models: list[str] = []

        if llm_base_url and (llm_api_key or api_key):
            self.primary = AsyncOpenAI(
                base_url=llm_base_url,
                api_key=llm_api_key or api_key,
                timeout=timeout,
                max_retries=1,
            )
            if llm_model:
                self.primary_models = [m.strip() for m in llm_model.split(",") if m.strip()]
            if llm_vision_model:
                self.vision_models = [m.strip() for m in llm_vision_model.split(",") if m.strip()]

        self.gemini_api_key = gemini_api_key
        self.gemini_models = (
            [m.strip() for m in gemini_model.split(",") if m.strip()]
            if gemini_model
            else list(DEFAULT_GEMINI_MODELS)
        )
        self._http: aiohttp.ClientSession | None = None
        self._cooldown_until: dict[str, float] = {}

    def _is_on_cooldown(self, model: str) -> bool:
        until = self._cooldown_until.get(model, 0.0)
        return time.monotonic() < until

    def _mark_cooldown(self, model: str, seconds: float = MODEL_COOLDOWN_SEC) -> None:
        self._cooldown_until[model] = time.monotonic() + seconds

    async def _get_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=25, sock_connect=8, sock_read=12)
            )
        return self._http

    async def close(self) -> None:
        for cli in (self.client, self.primary):
            if cli is not None:
                try:
                    await cli.close()
                except Exception:
                    pass
        if self._http and not self._http.closed:
            await self._http.close()
            self._http = None

    @staticmethod
    def build_system_prompt(
        *,
        persona: str = "assistant",
        is_business: bool = False,
        memes_enabled: bool = True,
    ) -> str:
        effective_persona = "business" if is_business else persona
        prompt = PERSONA_PROMPTS.get(effective_persona, PERSONA_PROMPTS["assistant"])
        if memes_enabled and effective_persona in ("business", "friendly"):
            prompt += MEME_INSTRUCTION
        return prompt

    @staticmethod
    def extract_meme(text: str) -> tuple[str, str | None]:
        """Extract [MEME:topic] tag safely from anywhere in the reply without dropping trailing text."""
        if not text:
            return "", None
        match = _MEME_TAG_RE.search(text)
        if not match:
            return text.strip(), None
        meme_query = match.group(1).strip()
        clean_text = _MEME_TAG_RE.sub("", text).strip()
        return clean_text, (meme_query or None)

    @staticmethod
    def parse_reaction_emoji(raw: str | None) -> str | None:
        """Extract a single Telegram-allowed reaction emoji from raw LLM output."""
        if not raw:
            return None
        cleaned = raw.strip()
        if cleaned in ALLOWED_REACTIONS:
            return cleaned
        for emoji in sorted(ALLOWED_REACTIONS, key=len, reverse=True):
            if emoji in cleaned:
                return emoji
        return None

    async def generate_reply(
        self,
        user_message: str,
        *,
        chat_history: list[dict[str, str]] | None = None,
        images_base64: list[str] | None = None,
        persona: str = "assistant",
        is_business: bool = False,
        memes_enabled: bool = True,
        model_tier: str = "fast",
        system_prompt_override: str | None = None,
    ) -> AIReply:
        system_prompt = system_prompt_override or self.build_system_prompt(
            persona=persona,
            is_business=is_business,
            memes_enabled=memes_enabled,
        )
        max_tokens = 1200 if is_business else 2400

        try:
            if images_base64:
                raw_text, model_used = await self._vision_reply(
                    user_message=user_message,
                    images_base64=images_base64,
                    system_prompt=system_prompt,
                    chat_history=chat_history,
                    max_tokens=max_tokens,
                )
            else:
                raw_text, model_used = await self._text_reply(
                    user_message=user_message,
                    system_prompt=system_prompt,
                    chat_history=chat_history,
                    max_tokens=max_tokens,
                    model_tier=model_tier,
                )

            cleaned_raw = clean_reply_artifacts(raw_text)
            clean_text, meme_query = self.extract_meme(cleaned_raw)
            if not clean_text:
                clean_text = "Готово!"
            if not memes_enabled:
                meme_query = None
            return AIReply(text=clean_text, meme_query=meme_query, model_used=model_used, is_error=False)
        except Exception as e:
            logger.error("All AI models failed: %s", e, exc_info=True)
            fallback = (
                "Спасибо за сообщение! Сейчас временно не могу ответить — "
                "владелец обязательно свяжется с вами в ближайшее время."
                if is_business
                else "Не удалось получить ответ от модели (временный сбой API). "
                "Нажмите «🔄 Повторить» или попробуйте через пару секунд."
            )
            return AIReply(text=fallback, meme_query=None, model_used="fallback", is_error=True)

    async def stream_reply(
        self,
        user_message: str,
        *,
        chat_history: list[dict[str, str]] | None = None,
        persona: str = "assistant",
        is_business: bool = False,
        memes_enabled: bool = True,
        model_tier: str = "fast",
        system_prompt_override: str | None = None,
    ) -> AsyncIterator[tuple[str, AIReply | None]]:
        """
        Stream progressive text chunks as `(partial_text, None)` and finish with `(final_text, AIReply)`.
        Respects `model_tier`: 'fast' prefers Groq (~0.8-2s), 'smart' prefers OpenRouter flagship.
        """
        system_prompt = system_prompt_override or self.build_system_prompt(
            persona=persona,
            is_business=is_business,
            memes_enabled=memes_enabled,
        )
        max_tokens = 1200 if is_business else 2400
        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content": user_message})

        if model_tier == "smart" and self.gemini_api_key:
            for gmodel in self.gemini_models:
                if self._is_on_cooldown(gmodel):
                    continue
                accumulated_g: list[str] = []
                try:
                    logger.info("Streaming Gemini model: %s", gmodel)
                    async for token in self._gemini_stream(
                        model=gmodel,
                        system_prompt=system_prompt,
                        chat_history=chat_history,
                        user_message=user_message,
                        max_tokens=max_tokens,
                    ):
                        accumulated_g.append(token)
                        partial = clean_reply_artifacts("".join(accumulated_g))
                        if partial:
                            yield partial, None
                    full_g = clean_reply_artifacts("".join(accumulated_g))
                    if full_g:
                        clean_text, meme_query = self.extract_meme(full_g)
                        final = AIReply(
                            text=clean_text or "Готово!",
                            meme_query=meme_query if memes_enabled else None,
                            model_used=gmodel,
                            is_error=False,
                        )
                        yield final.text, final
                        return
                except Exception as e:
                    self._mark_cooldown(gmodel)
                    logger.warning("Gemini stream %s failed (cooldown %ds): %s", gmodel, int(MODEL_COOLDOWN_SEC), e)

        # Build ordered (provider_name, client, model, extra_kwargs, tok_limit) plan
        groq_plan = [
            ("groq", self.client, m, {}, max_tokens) for m in GROQ_TEXT_MODELS
        ]
        primary_plan = []
        if self.primary and self.primary_models:
            extra = self._primary_extra_kwargs()
            p_max = max(max_tokens, 3000) if extra else max_tokens
            primary_plan = [
                ("primary", self.primary, m, extra, p_max) for m in self.primary_models
            ]

        plan = (groq_plan + primary_plan) if model_tier == "fast" else (primary_plan + groq_plan)

        for provider, cli, model, extra, tok_limit in plan:
            accumulated: list[str] = []
            try:
                logger.info("Streaming %s model: %s (tier=%s)", provider, model, model_tier)
                stream = await cli.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=tok_limit,
                    temperature=0.72,
                    stream=True,
                    **extra,
                )
                async for event in stream:
                    choices = getattr(event, "choices", None)
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    token = getattr(delta, "content", None) if delta else None
                    if token:
                        accumulated.append(token)
                        partial = clean_reply_artifacts("".join(accumulated))
                        if partial:
                            yield partial, None

                full_raw = clean_reply_artifacts("".join(accumulated))
                if full_raw:
                    clean_text, meme_query = self.extract_meme(full_raw)
                    if not clean_text:
                        clean_text = "Готово!"
                    if not memes_enabled:
                        meme_query = None
                    final = AIReply(
                        text=clean_text,
                        meme_query=meme_query,
                        model_used=model,
                        is_error=False,
                    )
                    yield clean_text, final
                    return
                logger.warning("Streamed model %s returned empty text", model)
            except Exception as e:
                logger.warning("Stream %s/%s failed: %s", provider, model, e)
                # If we already emitted partial tokens, finalize what we have rather than restarting mid-sentence
                partial_raw = clean_reply_artifacts("".join(accumulated))
                if len(partial_raw) > 40:
                    clean_text, meme_query = self.extract_meme(partial_raw)
                    final = AIReply(
                        text=clean_text or partial_raw,
                        meme_query=meme_query if memes_enabled else None,
                        model_used=model,
                        is_error=False,
                    )
                    yield final.text, final
                    return

        # Last-resort non-streaming fallback (includes Gemini if configured)
        fallback_reply = await self.generate_reply(
            user_message,
            chat_history=chat_history,
            persona=persona,
            is_business=is_business,
            memes_enabled=memes_enabled,
            model_tier=model_tier,
            system_prompt_override=system_prompt,
        )
        yield fallback_reply.text, fallback_reply

    async def transcribe_audio(self, audio_bytes: bytes, filename: str = "audio.ogg") -> str:
        """Transcribe audio directly from memory bytes (no temp files, auto language detection)."""
        if not audio_bytes:
            return ""
        for model in WHISPER_MODELS:
            try:
                transcription = await self.client.audio.transcriptions.create(
                    file=(filename, audio_bytes),
                    model=model,
                )
                text = (transcription.text or "").strip()
                if text:
                    logger.info("Audio transcribed (%s): %s", model, text[:100])
                return text
            except Exception as e:
                logger.warning("Whisper model %s failed: %s", model, e)
                continue
        logger.error("All Whisper models failed for %s", filename)
        return ""

    async def pick_reaction(self, user_message: str) -> str | None:
        if not user_message:
            return None
        messages = [
            {"role": "system", "content": REACTION_PROMPT},
            {"role": "user", "content": user_message[:500]},
        ]
        # Prefer fast Groq models (verified live), then fallback to primary if configured
        for model in GROQ_REACTION_MODELS:
            try:
                response = await self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=16,
                    temperature=0.4,
                )
                emoji = self.parse_reaction_emoji(response.choices[0].message.content)
                if emoji:
                    return emoji
            except Exception as e:
                logger.debug("Reaction model %s failed: %s", model, e)

        if self.primary and self.primary_models:
            try:
                extra = self._primary_extra_kwargs()
                response = await self.primary.chat.completions.create(
                    model=self.primary_models[0],
                    messages=messages,
                    max_tokens=128,
                    temperature=0.4,
                    **extra,
                )
                choices = getattr(response, "choices", None)
                if choices:
                    return self.parse_reaction_emoji(choices[0].message.content)
            except Exception as e:
                logger.debug("Primary reaction pick skipped: %s", e)
        return None

    async def complete_utility(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 700,
        temperature: float = 0.3,
    ) -> str:
        """Fast utility completion for background dossier summaries, draft rewrites, and digests."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        for model in GROQ_TEXT_MODELS:
            try:
                response = await self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                content = clean_reply_artifacts(response.choices[0].message.content or "")
                if content:
                    return content
            except Exception as e:
                logger.debug("Utility model %s failed: %s", model, e)

        if self.primary and self.primary_models:
            extra = self._primary_extra_kwargs()
            for model in self.primary_models:
                try:
                    response = await self.primary.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=max(max_tokens, 1600) if extra else max_tokens,
                        temperature=temperature,
                        **extra,
                    )
                    choices = getattr(response, "choices", None)
                    content = clean_reply_artifacts(choices[0].message.content or "") if choices else ""
                    if content:
                        return content
                except Exception as e:
                    logger.debug("Primary utility model %s failed: %s", model, e)
        return ""

    def _primary_extra_kwargs(self) -> dict:
        if self.primary and "openrouter.ai" in str(self.primary.base_url):
            return {"extra_body": {"reasoning": {"effort": "low"}}}
        return {}

    async def _text_reply(
        self,
        *,
        user_message: str,
        system_prompt: str,
        chat_history: list[dict[str, str]] | None,
        max_tokens: int,
        model_tier: str = "fast",
    ) -> tuple[str, str]:
        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content": user_message})

        last_error: Exception | None = None
        fallback_glitched: tuple[str, str] | None = None

        async def _try_primary() -> tuple[str, str] | None:
            nonlocal last_error, fallback_glitched
            if not (self.primary and self.primary_models):
                return None
            extra = self._primary_extra_kwargs()
            primary_max_tokens = max(max_tokens, 3000) if extra else max_tokens
            for model in self.primary_models:
                try:
                    logger.info("Trying primary model: %s", model)
                    response = await self.primary.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=primary_max_tokens,
                        temperature=0.75,
                        **extra,
                    )
                    choices = getattr(response, "choices", None)
                    content = (choices[0].message.content or "").strip() if choices else ""
                    if not content:
                        logger.warning("Primary model %s returned empty content", model)
                        continue
                    if not has_foreign_script(content):
                        return content, model
                    logger.warning("Primary model %s leaked foreign glyphs, trying next", model)
                    fallback_glitched = fallback_glitched or (content, model)
                except Exception as e:
                    last_error = e
                    logger.warning("Primary model %s failed: %s", model, e)
            return None

        async def _try_groq() -> tuple[str, str] | None:
            nonlocal last_error, fallback_glitched
            for model in GROQ_TEXT_MODELS:
                for attempt in range(2):
                    try:
                        logger.info("Trying Groq model: %s", model)
                        response = await self.client.chat.completions.create(
                            model=model,
                            messages=messages,
                            max_tokens=max_tokens,
                            temperature=0.7,
                        )
                        content = (response.choices[0].message.content or "").strip()
                        if not content:
                            raise RuntimeError(f"Empty response from {model}")
                        if not has_foreign_script(content):
                            return content, model
                        fallback_glitched = fallback_glitched or (content, model)
                        break
                    except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                        last_error = e
                        logger.warning("Transient Groq error on %s (attempt %d): %s", model, attempt + 1, e)
                        if attempt == 0:
                            await asyncio.sleep(0.8)
                            continue
                        break
                    except Exception as e:
                        last_error = e
                        logger.warning("Groq model %s failed: %s", model, e)
                        break
            return None

        async def _try_gemini() -> tuple[str, str] | None:
            nonlocal last_error
            if not self.gemini_api_key:
                return None
            for gmodel in self.gemini_models:
                if self._is_on_cooldown(gmodel):
                    continue
                try:
                    logger.info("Trying Gemini model: %s", gmodel)
                    gemini_text = await self._gemini_generate(
                        model=gmodel,
                        system_prompt=system_prompt,
                        chat_history=chat_history,
                        user_message=user_message,
                        images_base64=None,
                        max_tokens=max_tokens,
                    )
                    return gemini_text, gmodel
                except Exception as e:
                    last_error = e
                    self._mark_cooldown(gmodel)
                    logger.warning("Gemini model %s failed (cooldown %ds): %s", gmodel, int(MODEL_COOLDOWN_SEC), e)
            return None

        order = (
            (_try_groq, _try_primary, _try_gemini)
            if model_tier == "fast"
            else (_try_gemini, _try_primary, _try_groq)
        )
        for runner in order:
            res = await runner()
            if res is not None:
                return res

        if fallback_glitched:
            return fallback_glitched

        raise last_error or RuntimeError("No AI model succeeded")

    async def _vision_reply(
        self,
        *,
        user_message: str,
        images_base64: list[str],
        system_prompt: str,
        chat_history: list[dict[str, str]] | None,
        max_tokens: int,
    ) -> tuple[str, str]:
        prompt = (
            user_message
            if user_message
            else "Опиши, что изображено на этом медиа, и ответь по контексту диалога."
        )
        content_parts: list[dict] = [{"type": "text", "text": prompt}]
        for img_b64 in images_base64[:3]:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                }
            )

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        if chat_history:
            messages.extend(chat_history[-10:])
        messages.append({"role": "user", "content": content_parts})

        last_error: Exception | None = None

        # 0. Gemini native multimodal first if GEMINI_API_KEY is configured
        if self.gemini_api_key:
            for gmodel in self.gemini_models:
                if self._is_on_cooldown(gmodel):
                    continue
                try:
                    logger.info("Trying Gemini vision model: %s (%d images)", gmodel, len(images_base64[:3]))
                    gemini_text = await self._gemini_generate(
                        model=gmodel,
                        system_prompt=system_prompt,
                        chat_history=chat_history,
                        user_message=prompt,
                        images_base64=images_base64[:3],
                        max_tokens=max_tokens,
                    )
                    return gemini_text, gmodel
                except Exception as e:
                    last_error = e
                    self._mark_cooldown(gmodel)
                    logger.warning("Gemini vision %s failed (cooldown %ds): %s", gmodel, int(MODEL_COOLDOWN_SEC), e)

        # 1. Primary provider vision models (e.g. meta/muse-ember-1.1:free, nvidia/nemotron-3.5-super-vl:free)
        if self.primary and self.vision_models:
            extra = self._primary_extra_kwargs()
            vision_max_tokens = max(max_tokens, 2500) if extra else max_tokens
            for model in self.vision_models:
                try:
                    logger.info("Trying primary vision model: %s (%d images)", model, len(images_base64[:3]))
                    response = await self.primary.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=vision_max_tokens,
                        temperature=0.7,
                        **extra,
                    )
                    choices = getattr(response, "choices", None)
                    content = (choices[0].message.content or "").strip() if choices else ""
                    if content:
                        return content, model
                except Exception as e:
                    last_error = e
                    logger.warning("Primary vision model %s failed: %s", model, e)

        # 2. Groq vision fallback (for accounts that have a vision model enabled)
        for model in ("meta-llama/llama-4-scout-17b-16e-instruct",):
            try:
                response = await self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0.7,
                )
                content = (response.choices[0].message.content or "").strip()
                if content:
                    return content, model
            except Exception as e:
                last_error = e
                logger.warning("Groq vision model %s failed: %s", model, e)

        raise last_error or RuntimeError("No vision model succeeded")

    def _build_gemini_payload(
        self,
        *,
        system_prompt: str,
        chat_history: list[dict[str, str]] | None,
        user_message: str,
        images_base64: list[str] | None,
        max_tokens: int,
    ) -> dict:
        contents: list[dict] = []
        if chat_history:
            for turn in chat_history[-12:]:
                role = "model" if turn["role"] == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": turn["content"]}]})

        user_parts: list[dict] = [{"text": user_message}]
        for img_b64 in (images_base64 or []):
            user_parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img_b64}})
        contents.append({"role": "user", "parts": user_parts})

        return {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.7},
        }

    async def _gemini_generate(
        self,
        *,
        model: str,
        system_prompt: str,
        chat_history: list[dict[str, str]] | None,
        user_message: str,
        images_base64: list[str] | None,
        max_tokens: int,
    ) -> str:
        """Async Gemini REST completion (supports gemini-4-hydrogen / gemini-3.8-flash / gemini-2.5-flash)."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.gemini_api_key}"
        )
        payload = self._build_gemini_payload(
            system_prompt=system_prompt,
            chat_history=chat_history,
            user_message=user_message,
            images_base64=images_base64,
            max_tokens=max_tokens,
        )
        http = await self._get_http()
        async with http.post(url, json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"Gemini HTTP {resp.status}: {body[:200]}")
            data = await resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError("Gemini returned no candidates")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if not text:
                raise RuntimeError("Gemini returned empty text")
            return text

    async def _gemini_stream(
        self,
        *,
        model: str,
        system_prompt: str,
        chat_history: list[dict[str, str]] | None,
        user_message: str,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Async Gemini SSE streaming via streamGenerateContent?alt=sse."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:streamGenerateContent?alt=sse&key={self.gemini_api_key}"
        )
        payload = self._build_gemini_payload(
            system_prompt=system_prompt,
            chat_history=chat_history,
            user_message=user_message,
            images_base64=None,
            max_tokens=max_tokens,
        )
        http = await self._get_http()
        async with http.post(url, json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"Gemini stream HTTP {resp.status}: {body[:200]}")
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if not payload_str or payload_str == "[DONE]":
                    continue
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                for cand in chunk.get("candidates") or []:
                    for part in cand.get("content", {}).get("parts", []):
                        if part.get("thought"):
                            continue
                        text = part.get("text")
                        if text:
                            yield text
