"""Wave 3.1: Pluggable Storage & Cache Backends (SQLite/PostgreSQL+pgvector and Memory/Redis)."""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import Lock
from typing import Any, Protocol

from src.config import get_setting


class CacheBackend(Protocol):
    """Unified cache & distributed rate-limit interface (In-Memory or Redis)."""

    backend_name: str

    def check_rate_limit(self, key: str, rpm: int) -> tuple[bool, int]: ...
    def get_json(self, key: str) -> dict[str, Any] | None: ...
    def set_json(self, key: str, payload: dict[str, Any], ttl_seconds: int = 300) -> None: ...
    def delete(self, key: str) -> None: ...
    def ping(self) -> bool: ...


class InMemoryCacheBackend:
    """Thread-safe in-process sliding-window limiter & TTL KV cache (zero-config default)."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._lock = Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._kv: dict[str, tuple[float, str]] = {}

    def check_rate_limit(self, key: str, rpm: int) -> tuple[bool, int]:
        limit = max(1, rpm)
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._buckets[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                return False, 0
            q.append(now)
            return True, limit - len(q)

    def get_json(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            item = self._kv.get(key)
            if item is None:
                return None
            exp, raw = item
            if exp <= now:
                del self._kv[key]
                return None
            return json.loads(raw)

    def set_json(self, key: str, payload: dict[str, Any], ttl_seconds: int = 300) -> None:
        exp = time.monotonic() + max(1, ttl_seconds)
        raw = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            self._kv[key] = (exp, raw)

    def delete(self, key: str) -> None:
        with self._lock:
            self._kv.pop(key, None)

    def ping(self) -> bool:
        return True


class RedisCacheBackend:
    """Redis-backed distributed rate limiter, hot PAD state cache, and idempotency store."""

    backend_name = "redis"

    def __init__(self, redis_url: str, client: Any | None = None) -> None:
        self.redis_url = redis_url
        if client is not None:
            self._client = client
        else:
            import redis  # type: ignore[import-not-found]

            self._client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=2.0)

    def check_rate_limit(self, key: str, rpm: int) -> tuple[bool, int]:
        limit = max(1, rpm)
        rkey = f"aura:rl:{key}"
        now = time.time()
        cutoff = now - 60.0
        pipe = self._client.pipeline()
        pipe.zremrangebyscore(rkey, 0, cutoff)
        pipe.zcard(rkey)
        _, current_count = pipe.execute()
        if int(current_count) >= limit:
            return False, 0
        member = f"{now}:{time.monotonic_ns()}"
        pipe2 = self._client.pipeline()
        pipe2.zadd(rkey, {member: now})
        pipe2.expire(rkey, 65)
        pipe2.execute()
        return True, max(0, limit - int(current_count) - 1)

    def get_json(self, key: str) -> dict[str, Any] | None:
        raw = self._client.get(f"aura:kv:{key}")
        if not raw:
            return None
        return json.loads(raw)

    def set_json(self, key: str, payload: dict[str, Any], ttl_seconds: int = 300) -> None:
        self._client.setex(f"aura:kv:{key}", max(1, ttl_seconds), json.dumps(payload, ensure_ascii=False))

    def delete(self, key: str) -> None:
        self._client.delete(f"aura:kv:{key}")

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False


def build_cache_backend() -> CacheBackend:
    """Return RedisCacheBackend if AURA_REDIS_URL is configured & healthy, else InMemoryCacheBackend."""
    redis_url = get_setting("AURA_REDIS_URL", "")
    if redis_url:
        try:
            backend = RedisCacheBackend(redis_url)
            if backend.ping():
                return backend
        except Exception:
            pass
    return InMemoryCacheBackend()


@dataclass
class PostgresConfig:
    backend: str
    dsn: str
    redis_url: str

    @classmethod
    def from_env(cls) -> PostgresConfig:
        return cls(
            backend=get_setting("AURA_STORAGE_BACKEND", "sqlite").lower(),
            dsn=get_setting("AURA_POSTGRES_DSN", ""),
            redis_url=get_setting("AURA_REDIS_URL", ""),
        )


POSTGRES_PGVECTOR_DDL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    training_consent BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL,
    state_json JSONB NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sessions_user_updated ON sessions (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'default',
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    raw_content TEXT,
    stimulus_json JSONB,
    state_json JSONB,
    feedback TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, id ASC);

CREATE TABLE IF NOT EXISTS episodic_memories (
    id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT,
    fact_key TEXT,
    memory_type TEXT NOT NULL DEFAULT 'episodic',
    category TEXT NOT NULL,
    summary TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.85,
    emotional_weight DOUBLE PRECISION NOT NULL,
    embedding vector(128),
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, summary)
);
CREATE INDEX IF NOT EXISTS idx_memories_user ON episodic_memories (user_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_memories_embedding_hnsw ON episodic_memories USING hnsw (embedding vector_cosine_ops);
"""


class PostgresPgVectorStore:
    """Optional PostgreSQL + pgvector persistence adapter for multi-replica production scaling."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def _connect(self):
        try:
            import psycopg  # type: ignore[import-not-found]

            return psycopg.connect(self.dsn)
        except ImportError:
            import psycopg2  # type: ignore[import-not-found]

            return psycopg2.connect(self.dsn)

    def init_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_PGVECTOR_DDL)
            conn.commit()

    def ping(self) -> bool:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    return cur.fetchone() is not None
        except Exception:
            return False

    @staticmethod
    def build_vector_recall_query() -> str:
        """Parameterised pgvector cosine-distance query scoped strictly to user_id."""
        return (
            "SELECT id, session_id, fact_key, memory_type, category, summary, confidence, emotional_weight, "
            "1 - (embedding <=> %s::vector) AS cosine_similarity "
            "FROM episodic_memories "
            "WHERE user_id = %s AND (expires_at IS NULL OR expires_at > NOW()) "
            "ORDER BY (1 - (embedding <=> %s::vector)) DESC LIMIT %s"
        )
