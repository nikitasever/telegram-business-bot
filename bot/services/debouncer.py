"""Per-chat async message debouncer & album (media_group_id) aggregator."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from aiogram.types import Message

logger = logging.getLogger(__name__)


@dataclass
class _PendingBucket:
    messages: list[Message] = field(default_factory=list)
    first_seen: float = field(default_factory=time.monotonic)
    task: asyncio.Task | None = None


class MessageDebouncer:
    """
    Collects rapid bursts of consecutive messages (or photo albums with media_group_id)
    from the same chat before dispatching them as a single batch to `flush_callback`.
    """

    def __init__(
        self,
        *,
        debounce_seconds: float = 4.0,
        album_debounce_seconds: float = 1.8,
        max_wait_seconds: float = 12.0,
    ) -> None:
        self.debounce_seconds = max(0.0, debounce_seconds)
        self.album_debounce_seconds = max(0.2, album_debounce_seconds)
        self.max_wait_seconds = max(self.debounce_seconds, max_wait_seconds)
        self._buckets: dict[str, _PendingBucket] = {}

    async def enqueue(
        self,
        key: str,
        message: Message,
        flush_callback: Callable[[list[Message]], Awaitable[None]],
    ) -> None:
        if self.debounce_seconds <= 0 and not getattr(message, "media_group_id", None):
            await flush_callback([message])
            return

        bucket = self._buckets.get(key)
        now = time.monotonic()
        if bucket is None:
            bucket = _PendingBucket(messages=[message], first_seen=now)
            self._buckets[key] = bucket
        else:
            bucket.messages.append(message)
            if bucket.task and not bucket.task.done():
                bucket.task.cancel()

        elapsed = now - bucket.first_seen
        base_delay = (
            min(self.debounce_seconds, self.album_debounce_seconds)
            if getattr(message, "media_group_id", None) and self.debounce_seconds <= self.album_debounce_seconds
            else self.debounce_seconds
        )
        remaining_cap = max(0.0, self.max_wait_seconds - elapsed)
        delay = min(base_delay, remaining_cap)

        bucket.task = asyncio.create_task(self._wait_and_flush(key, delay, flush_callback))

    async def _wait_and_flush(
        self,
        key: str,
        delay: float,
        flush_callback: Callable[[list[Message]], Awaitable[None]],
    ) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        bucket = self._buckets.pop(key, None)
        if not bucket or not bucket.messages:
            return

        try:
            await flush_callback(bucket.messages)
        except Exception as e:
            logger.error("Debouncer flush failed for key=%s: %s", key, e, exc_info=True)

    async def shutdown(self) -> None:
        tasks = []
        for bucket in list(self._buckets.values()):
            if bucket.task and not bucket.task.done():
                bucket.task.cancel()
                tasks.append(bucket.task)
        self._buckets.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
