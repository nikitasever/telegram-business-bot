"""Fetch verified meme images from Imgflip get_memes catalog and SFW meme-api."""

import logging
import time

import aiohttp

logger = logging.getLogger(__name__)

# Keyword -> Imgflip template ID (resolved to real URL via api.imgflip.com/get_memes)
MEME_KEYWORDS: dict[str, str] = {
    "waiting": "89370399",
    "success": "61544",
    "confused": "101288",
    "fine": "55311130",
    "thinking": "217743513",
    "surprised": "27813981",
    "sad": "61539",
    "angry": "97984",
    "happy": "61520",
    "awkward": "100777631",
    "smart": "247375501",
    "money": "135256802",
    "lazy": "196652226",
    "fear": "252600902",
    "work": "93895088",
    "love": "188390779",
    "pain": "259237855",
    "vibe": "322841258",
    "ok": "181913649",
    "what": "124822590",
    "bruh": "259680400",
    "relax": "224015000",
    "lol": "438680",
}

CATALOG_TTL_SEC = 6 * 3600
MAX_MEME_BYTES = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES = ("image/jpeg", "image/png", "image/webp")


class MemeClient:
    def __init__(self) -> None:
        self._session: aiohttp.ClientSession | None = None
        self._id_to_url: dict[str, str] = {}
        self._name_to_url: list[tuple[str, str]] = []
        self._catalog_loaded_at: float = 0.0

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=10),
                headers={"User-Agent": "TelegramBusinessBot/2.0"},
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def _ensure_catalog(self) -> None:
        now = time.monotonic()
        if self._id_to_url and (now - self._catalog_loaded_at) < CATALOG_TTL_SEC:
            return
        try:
            session = await self._get_session()
            async with session.get("https://api.imgflip.com/get_memes") as resp:
                if resp.status != 200:
                    return
                payload = await resp.json()
                memes = payload.get("data", {}).get("memes", [])
                id_map: dict[str, str] = {}
                name_list: list[tuple[str, str]] = []
                for item in memes:
                    mid = str(item.get("id", ""))
                    url = item.get("url")
                    name = (item.get("name") or "").lower()
                    if mid and url:
                        id_map[mid] = url
                        if name:
                            name_list.append((name, url))
                if id_map:
                    self._id_to_url = id_map
                    self._name_to_url = name_list
                    self._catalog_loaded_at = now
                    logger.info("Loaded %d Imgflip meme templates", len(id_map))
        except Exception as e:
            logger.warning("Failed to refresh Imgflip catalog: %s", e)

    async def fetch_meme_url(self, query: str) -> str | None:
        """Resolve a real, SFW meme image URL for the given topic."""
        query_lower = (query or "").lower().strip()
        try:
            await self._ensure_catalog()

            # 1. Exact keyword match -> real Imgflip template URL
            template_id = MEME_KEYWORDS.get(query_lower)
            if template_id and template_id in self._id_to_url:
                return self._id_to_url[template_id]

            # 2. Substring match against Imgflip template names
            if query_lower:
                tokens = [t for t in query_lower.split() if len(t) >= 3]
                for name, url in self._name_to_url:
                    if query_lower in name or any(tok in name for tok in tokens):
                        return url

            # 3. Fallback: SFW meme from meme-api
            session = await self._get_session()
            async with session.get("https://meme-api.com/gimme") as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data.get("nsfw") or data.get("spoiler"):
                        return None
                    meme_url = data.get("url")
                    if meme_url and not meme_url.lower().endswith(".gif"):
                        return meme_url
            return None
        except Exception as e:
            logger.warning("Failed to fetch meme URL: %s", e)
            return None

    async def download_meme(self, url: str) -> bytes | None:
        """Download meme image bytes with content-type and size checks."""
        try:
            session = await self._get_session()
            async with session.get(url) as resp:
                if resp.status != 200:
                    return None
                ctype = (resp.headers.get("Content-Type") or "").lower().split(";")[0].strip()
                if ctype and ctype not in ALLOWED_CONTENT_TYPES:
                    logger.warning("Skipping meme with unsupported Content-Type: %s", ctype)
                    return None
                data = await resp.read()
                if not data or len(data) > MAX_MEME_BYTES:
                    return None
                return data
        except Exception as e:
            logger.warning("Failed to download meme: %s", e)
            return None

    async def get_meme_bytes(self, query: str) -> bytes | None:
        url = await self.fetch_meme_url(query)
        if not url:
            return None
        return await self.download_meme(url)
