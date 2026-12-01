"""Minimal in-memory sliding-window rate limiter (per client IP) for the public demo."""

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.config import get_settings

WINDOW_SECONDS = 3600


class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= limit:
                retry_in = int(WINDOW_SECONDS - (now - hits[0])) + 1
                raise HTTPException(
                    status_code=429,
                    detail=f"Demo limit reached ({limit} messages/hour). Try again in {retry_in // 60 + 1} min.",
                )
            hits.append(now)


limiter = RateLimiter()


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")  # set by hosting proxies (HF Spaces, Render)
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request) -> None:
    """FastAPI dependency."""
    limiter.check(client_ip(request), get_settings().rate_limit_per_hour)
