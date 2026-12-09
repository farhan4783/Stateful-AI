"""API security middleware: optional Bearer/API-key auth and sliding-window rate limiting."""

from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from src.config import get_setting


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding window rate limiter."""

    def __init__(self, rpm: int = 120) -> None:
        self.rpm = max(1, rpm)
        self._lock = Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._buckets[client_key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.rpm:
                return False, 0
            q.append(now)
            return True, self.rpm - len(q)


class SecurityAndRateLimitMiddleware(BaseHTTPMiddleware):
    """Enforces optional AURA_API_KEY auth on /api & /v1 and per-IP rate limits."""

    def __init__(self, app, limiter: SlidingWindowRateLimiter | None = None) -> None:
        super().__init__(app)
        rpm_raw = get_setting("AURA_RATE_LIMIT_RPM", "180")
        rpm = int(rpm_raw) if rpm_raw.isdigit() else 180
        self.limiter = limiter or SlidingWindowRateLimiter(rpm=rpm)

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        protected = path.startswith("/api/") or path.startswith("/v1/")
        public_paths = {"/api/health", "/api/ready", "/v1/models"}

        if protected and path not in public_paths:
            required_key = get_setting("AURA_API_KEY", "")
            if required_key:
                auth_header = request.headers.get("Authorization", "")
                x_key = request.headers.get("X-API-Key", "")
                bearer = auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""
                valid_bearer = bool(bearer) and hmac.compare_digest(bearer, required_key)
                valid_x = bool(x_key) and hmac.compare_digest(x_key, required_key)
                if not (valid_bearer or valid_x):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Unauthorized: invalid or missing AURA_API_KEY"},
                    )

            client_ip = request.client.host if request.client else "unknown"
            allowed, remaining = self.limiter.check(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Try again shortly."},
                    headers={"Retry-After": "60", "X-RateLimit-Remaining": "0"},
                )
            response = await call_next(request)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
            return response

        return await call_next(request)
