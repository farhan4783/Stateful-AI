"""Cross-session episodic memory extraction and relevance retrieval."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import get_db_path

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "i", "me", "my", "you", "your",
    "to", "of", "and", "or", "in", "on", "at", "for", "with", "that", "this", "it",
    "just", "so", "really", "very", "like", "what", "how", "why", "hey", "bro",
}

EXTRACTION_RULES: list[tuple[str, str, float]] = [
    (r"\bmy name is ([A-Za-z][A-Za-z0-9_-]{1,24})\b", "identity", 0.95),
    (r"\bi(?:'m| am) ([a-z]+(?: [a-z]+){0,3}) (?:developer|engineer|student|designer|founder|artist|doctor|teacher)\b", "identity", 0.85),
    (r"\bi(?:'m| am) working on ([^.!?]{4,60})", "project", 0.80),
    (r"\bmy (?:dog|cat|pet|best friend|partner|mom|dad|brother|sister)(?:'s name is| is) ([^.!?]{2,40})", "relationship", 0.85),
    (r"\bi (?:just )?(?:passed|got accepted|got promoted|won|launched|graduated)([^.!?]{0,50})", "milestone", 0.92),
    (r"\bi (?:love|hate|obsessed with|really into) ([^.!?]{3,50})", "preference", 0.72),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


class EpisodicMemoryStore:
    """Extracts and retrieves persistent personal facts & emotional milestones across sessions."""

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
                    category TEXT NOT NULL,
                    summary TEXT NOT NULL UNIQUE,
                    emotional_weight REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def extract_and_store(
        self, user_message: str, session_id: str, intent: str = "casual"
    ) -> list[dict[str, Any]]:
        """Extract memorable facts or major emotional events from a user utterance."""
        if intent == "crisis":
            return []

        found: list[tuple[str, str, float]] = []
        cleaned = user_message.strip()

        for pattern, category, weight in EXTRACTION_RULES:
            match = re.search(pattern, cleaned, re.IGNORECASE)
            if match:
                snippet = match.group(0).strip().rstrip(".,!?")
                found.append((category, f"User mentioned: {snippet}", weight))

        # Also capture major emotional milestones/venting if not matched by specific regex
        if not found and intent in {"hype", "venting"} and 18 <= len(cleaned) <= 180:
            found.append(
                (
                    "emotional_event",
                    f"User shared ({intent}): {cleaned[:120]}",
                    0.78,
                )
            )

        stored: list[dict[str, Any]] = []
        now = _utc_now()
        with self._connect() as conn:
            for category, summary, weight in found:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO episodic_memories
                    (session_id, category, summary, emotional_weight, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (session_id, category, summary, weight, now),
                )
                if cur.rowcount > 0:
                    stored.append(
                        {
                            "id": cur.lastrowid,
                            "category": category,
                            "summary": summary,
                            "emotional_weight": weight,
                            "created_at": now,
                        }
                    )
        return stored

    def recall(self, query: str, limit: int = 4) -> list[str]:
        """Rank stored memories by lexical overlap + emotional weight + recency."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, category, summary, emotional_weight, created_at "
                "FROM episodic_memories ORDER BY id DESC LIMIT 100"
            ).fetchall()

        if not rows:
            return []

        q_tokens = _tokenize(query)
        scored: list[tuple[float, str]] = []
        total = len(rows)

        for idx, row in enumerate(rows):
            summary = row["summary"]
            m_tokens = _tokenize(summary)
            overlap = len(q_tokens & m_tokens) / max(len(q_tokens), 1)
            recency_bonus = (total - idx) / total * 0.25
            identity_bonus = 0.25 if row["category"] == "identity" else 0.0
            score = overlap * 1.5 + float(row["emotional_weight"]) * 0.4 + recency_bonus + identity_bonus
            scored.append((score, summary))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [summary for _, summary in scored[:limit]]

    def list_memories(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, session_id, category, summary, emotional_weight, created_at "
                "FROM episodic_memories ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, memory_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM episodic_memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0
