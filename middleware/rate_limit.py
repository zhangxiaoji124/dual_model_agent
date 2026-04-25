"""
Simple in-memory fixed-window rate limiter middleware.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from typing import Deque, DefaultDict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Basic per-client-IP limiter.
    """

    def __init__(self, app):
        super().__init__(app)
        self.requests_per_minute = int(os.getenv("RATE_LIMIT_REQ_PER_MIN", "120"))
        self._window_seconds = 60.0
        self._events: DefaultDict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._exempt_prefixes = ("/health", "/docs", "/openapi.json", "/")

    def _client_key(self, request: Request) -> str:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[0].strip()
        if request.client and request.client.host:
            return request.client.host
        return "unknown"

    def _is_allowed(self, key: str, now: float) -> bool:
        with self._lock:
            q = self._events[key]
            cutoff = now - self._window_seconds
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.requests_per_minute:
                return False
            q.append(now)
            return True

    async def dispatch(self, request: Request, call_next):
        path = request.url.path or ""
        if path in self._exempt_prefixes:
            return await call_next(request)

        key = self._client_key(request)
        now = time.time()
        if not self._is_allowed(key, now):
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "rate_limit_exceeded",
                    "limit_per_minute": self.requests_per_minute,
                },
            )
        return await call_next(request)
