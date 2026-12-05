"""Hybrid Working/Episodic/Semantic Memory Manager with user control & privacy filtering."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import get_db_path
from src.memory.privacy import contains_sensitive_secret, redact_pii

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "i", "me", "my", "you", "your",
    "to", "of", "and", "or", "in", "on", "at", "for", "with", "that", "this", "it",
    "just", "so", "really", "very", "like", "what", "how", "why", "hey", "bro",
}

# (regex, category, memory_type, confidence, emotional_weight, ttl_days)
EXTRACTION_RULES: list[tuple[str, str, str, float, float, int | None]] = [
    (r"\bmy name is ([A-Za-z][A-Za-z0-9_-]{1,24})\b", "identity", "semantic", 0.96, 0.95, None),
    (r"\bi(?:'m| am) ([a-z]+(?: [a-z]+){0,3}) (?:developer|engineer|student|designer|founder|artist|doctor|teacher)\b", "identity", "semantic", 0.88, 0.85, None),
    (r"\bi(?:'m| am) (?:building|working on|creating|developing) ([^.!?]{4,70})", "project", "semantic", 0.90, 0.85, None),
    (r"\bi(?:'m| am) using ([A-Za-z0-9+#._/\- ]{2,40}) for ([^.!?]{2,40})", "tech_preference", "semantic", 0.88, 0.78, None),
    (r"\bmy (?:dog|cat|pet|best friend|partner|mom|dad|brother|sister)(?:'s name is| is) ([^.!?]{2,40})", "relationship", "semantic", 0.90, 0.85, None),
    (r"\bi (?:just |finally )?(?:passed|got accepted|got promoted|got the internship|got the job|won|launched|graduated|completed my project|finished my project|got [a-z ]{2,25} working)([^.!?]{0,50})", "milestone", "episodic", 0.92, 0.92, 90),
    (r"\bi (?:love|hate|obsessed with|really into|prefer) ([^.!?]{3,50})", "preference", "semantic", 0.82, 0.72, None),
    (r"\bi(?:'ve| have) been struggling with ([^.!?]{4,60})", "ongoing_challenge", "episodic", 0.84, 0.80, 30),
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if len(w) > 2 and w not in STOPWORDS]


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    if len(cleaned) < n:
        return Counter([cleaned]) if cleaned else Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class EpisodicMemoryStore:
    """Hybrid semantic + episodic memory manager with provenance, TTL, editing, and privacy guards."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    memory_type TEXT NOT NULL DEFAULT 'episodic',
                    category TEXT NOT NULL,
                    summary TEXT NOT NULL UNIQUE,
                    confidence REAL NOT NULL DEFAULT 0.85,
                    emotional_weight REAL NOT NULL,
                    expires_at TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(episodic_memories)").fetchall()}
            if "memory_type" not in cols:
                conn.execute("ALTER TABLE episodic_memories ADD COLUMN memory_type TEXT NOT NULL DEFAULT 'episodic'")
            if "confidence" not in cols:
                conn.execute("ALTER TABLE episodic_memories ADD COLUMN confidence REAL NOT NULL DEFAULT 0.85")
            if "expires_at" not in cols:
                conn.execute("ALTER TABLE episodic_memories ADD COLUMN expires_at TEXT")

    def extract_and_store(
        self,
        user_message: str,
        session_id: str,
        intent: str = "casual",
        memory_enabled: bool = True,
    ) -> list[dict[str, Any]]:
        """Extract non-sensitive semantic & episodic memories, consolidating near-duplicates."""
        if not memory_enabled or intent == "crisis" or contains_sensitive_secret(user_message):
            return []

        cleaned = redact_pii(user_message.strip())
        found: list[tuple[str, str, str, float, float, int | None]] = []

        for pattern, category, mem_type, conf, weight, ttl_days in EXTRACTION_RULES:
            match = re.search(pattern, cleaned, re.IGNORECASE)
            if match:
                snippet = match.group(0).strip().rstrip(".,!?")
                found.append((category, mem_type, f"User mentioned: {snippet}", conf, weight, ttl_days))

        if not found and intent in {"hype", "venting"} and 18 <= len(cleaned) <= 180:
            found.append(
                (
                    "emotional_event",
                    "episodic",
                    f"User shared ({intent}): {cleaned[:120]}",
                    0.75,
                    0.78,
                    30,
                )
            )

        now = _utc_now()
        now_iso = now.isoformat()
        stored: list[dict[str, Any]] = []

        existing_rows = self.list_memories(limit=100)
        with self._connect() as conn:
            for category, mem_type, summary, conf, weight, ttl_days in found:
                # Consolidate near-identical memories (cosine >= 0.88 on 3-grams)
                s_vec = _char_ngrams(summary)
                duplicate = any(
                    _cosine_counter(s_vec, _char_ngrams(ex["summary"])) >= 0.88
                    for ex in existing_rows
                )
                if duplicate:
                    continue

                expires_iso = (now + timedelta(days=ttl_days)).isoformat() if ttl_days else None
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO episodic_memories
                    (session_id, memory_type, category, summary, confidence, emotional_weight, expires_at, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, mem_type, category, summary, conf, weight, expires_iso, now_iso),
                )
                if cur.rowcount > 0:
                    rec = {
                        "id": cur.lastrowid,
                        "session_id": session_id,
                        "memory_type": mem_type,
                        "category": category,
                        "summary": summary,
                        "confidence": conf,
                        "emotional_weight": weight,
                        "expires_at": expires_iso,
                        "created_at": now_iso,
                    }
                    stored.append(rec)
                    existing_rows.insert(0, rec)
        return stored

    def recall(self, query: str, limit: int = 4, memory_enabled: bool = True) -> list[str]:
        """Hybrid retrieval: character-ngram cosine + keyword overlap + confidence + recency."""
        if not memory_enabled:
            return []

        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, memory_type, category, summary, confidence, emotional_weight, expires_at, created_at
                FROM episodic_memories
                WHERE expires_at IS NULL OR expires_at > ?
                ORDER BY id DESC LIMIT 150
                """,
                (now_iso,),
            ).fetchall()

        if not rows:
            return []

        q_tokens = set(_tokenize(query))
        q_grams = _char_ngrams(query)
        is_project_query = any(w in query.lower() for w in ["project", "progress", "working on", "app", "backend", "build"])

        scored: list[tuple[float, str]] = []
        total = len(rows)

        for idx, row in enumerate(rows):
            summary = row["summary"]
            m_tokens = set(_tokenize(summary))
            keyword_overlap = len(q_tokens & m_tokens) / max(len(q_tokens), 1)
            char_sim = _cosine_counter(q_grams, _char_ngrams(summary))
            recency_bonus = (total - idx) / total * 0.22
            identity_bonus = 0.22 if row["category"] == "identity" else 0.0
            project_bonus = 0.35 if (is_project_query and row["category"] in {"project", "tech_preference", "ongoing_challenge", "milestone"}) else 0.0

            score = (
                keyword_overlap * 1.4
                + char_sim * 1.3
                + float(row["confidence"]) * 0.25
                + float(row["emotional_weight"]) * 0.25
                + recency_bonus
                + identity_bonus
                + project_bonus
            )
            scored.append((score, summary))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [summary for _, summary in scored[:limit]]

    def list_memories(self, limit: int = 50) -> list[dict[str, Any]]:
        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, memory_type, category, summary, confidence, emotional_weight, expires_at, created_at
                FROM episodic_memories
                WHERE expires_at IS NULL OR expires_at > ?
                ORDER BY id DESC LIMIT ?
                """,
                (now_iso, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_memory(self, memory_id: int, summary: str, category: str | None = None) -> bool:
        cleaned = redact_pii(summary.strip())
        if not cleaned:
            return False
        with self._connect() as conn:
            if category:
                cur = conn.execute(
                    "UPDATE episodic_memories SET summary = ?, category = ? WHERE id = ?",
                    (cleaned, category, memory_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE episodic_memories SET summary = ? WHERE id = ?",
                    (cleaned, memory_id),
                )
            return cur.rowcount > 0

    def delete_memory(self, memory_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM episodic_memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0
