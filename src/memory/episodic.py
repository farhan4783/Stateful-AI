"""Hybrid Working/Episodic/Semantic Memory Manager with fact normalization, superseding, and privacy guards."""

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
from src.memory.embeddings import compute_dense_embedding, cosine_similarity, pack_embedding, unpack_embedding
from src.memory.privacy import contains_sensitive_secret, redact_pii

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "i", "me", "my", "you", "your",
    "to", "of", "and", "or", "in", "on", "at", "for", "with", "that", "this", "it",
    "just", "so", "really", "very", "like", "what", "how", "why", "hey", "bro",
}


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
    """Hybrid semantic + episodic memory manager with normalized facts, superseding, TTL, and privacy."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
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
                    user_id TEXT NOT NULL DEFAULT 'default',
                    session_id TEXT,
                    fact_key TEXT,
                    memory_type TEXT NOT NULL DEFAULT 'episodic',
                    category TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.85,
                    emotional_weight REAL NOT NULL,
                    embedding BLOB,
                    expires_at TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(user_id, summary)
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(episodic_memories)").fetchall()}
            if "user_id" not in cols:
                # Rebuild legacy table to scope uniqueness to (user_id, summary) instead of global summary
                conn.executescript(
                    """
                    CREATE TABLE episodic_memories_v3 (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL DEFAULT 'default',
                        session_id TEXT,
                        fact_key TEXT,
                        memory_type TEXT NOT NULL DEFAULT 'episodic',
                        category TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        confidence REAL NOT NULL DEFAULT 0.85,
                        emotional_weight REAL NOT NULL,
                        embedding BLOB,
                        expires_at TEXT,
                        created_at TEXT NOT NULL,
                        UNIQUE(user_id, summary)
                    );
                    INSERT INTO episodic_memories_v3
                    (id, user_id, session_id, fact_key, memory_type, category, summary, confidence, emotional_weight, embedding, expires_at, created_at)
                    SELECT id, 'default', session_id, fact_key, memory_type, category, summary, confidence, emotional_weight, embedding, expires_at, created_at
                    FROM episodic_memories;
                    DROP TABLE episodic_memories;
                    ALTER TABLE episodic_memories_v3 RENAME TO episodic_memories;
                    """
                )
            else:
                if "fact_key" not in cols:
                    conn.execute("ALTER TABLE episodic_memories ADD COLUMN fact_key TEXT")
                if "memory_type" not in cols:
                    conn.execute("ALTER TABLE episodic_memories ADD COLUMN memory_type TEXT NOT NULL DEFAULT 'episodic'")
                if "confidence" not in cols:
                    conn.execute("ALTER TABLE episodic_memories ADD COLUMN confidence REAL NOT NULL DEFAULT 0.85")
                if "embedding" not in cols:
                    conn.execute("ALTER TABLE episodic_memories ADD COLUMN embedding BLOB")
                if "expires_at" not in cols:
                    conn.execute("ALTER TABLE episodic_memories ADD COLUMN expires_at TEXT")

    @staticmethod
    def _extract_normalized_facts(
        cleaned: str, intent: str
    ) -> list[tuple[str | None, str, str, str, float, float, int | None]]:
        """Extract clean third-person normalized facts + optional fact_key for superseding."""
        results: list[tuple[str | None, str, str, str, float, float, int | None]] = []

        # 1. Name ("my name is X" or "call me X")
        m = re.search(r"\b(?:my name is|call me) ([A-Za-z][A-Za-z0-9_-]{1,24})\b", cleaned, re.IGNORECASE)
        if m:
            name = m.group(1).strip()
            results.append(("identity:name", "identity", "semantic", f"User's name is {name}", 0.96, 0.95, None))

        # 2. Role / Profession
        m = re.search(
            r"\bi(?:'m| am) (?:a |an )?([a-z]+(?: [a-z]+){0,2}) (developer|engineer|student|designer|founder|artist|doctor|teacher)\b",
            cleaned,
            re.IGNORECASE,
        )
        if m:
            role_desc = f"{m.group(1)} {m.group(2)}".strip()
            results.append(("identity:role", "identity", "semantic", f"User is a {role_desc}", 0.88, 0.85, None))

        # 3. Project being built
        m = re.search(r"\bi(?:'m| am) (?:building|working on|creating|developing) ([^.!?]{4,70})", cleaned, re.IGNORECASE)
        if m:
            proj = re.split(r"\b(?:using|with)\b", m.group(1), maxsplit=1, flags=re.IGNORECASE)[0].strip(" .,!?")
            if len(proj) >= 3:
                results.append(("project:primary", "project", "semantic", f"User is building {proj}", 0.90, 0.85, None))

        # 4. Tech stack preference or switch (supersedes previous tech_preference!)
        m_switch = re.search(
            r"\bswitched (?:from [A-Za-z0-9+#._-]+ )?to ([A-Za-z0-9+#._/\- ]{2,35}) for ([^.!?]{2,40})",
            cleaned,
            re.IGNORECASE,
        )
        m_using = re.search(
            r"\bi(?:'m| am) using ([A-Za-z0-9+#._/\- ]{2,35}) for ([^.!?]{2,40})",
            cleaned,
            re.IGNORECASE,
        )
        tech_match = m_switch or m_using
        if tech_match:
            tech = tech_match.group(1).strip(" .,!?")
            purpose = tech_match.group(2).strip(" .,!?")
            results.append(
                (
                    f"tech:{purpose.lower()}",
                    "tech_preference",
                    "semantic",
                    f"User uses {tech} for {purpose}",
                    0.92 if m_switch else 0.88,
                    0.80,
                    None,
                )
            )

        # 5. Relationships / pets
        m = re.search(
            r"\bmy (dog|cat|pet|best friend|partner|mom|dad|brother|sister)(?:'s name is| is) ([^.!?]{2,40})",
            cleaned,
            re.IGNORECASE,
        )
        if m:
            rel_type = m.group(1).lower()
            val = m.group(2).strip(" .,!?")
            results.append((f"rel:{rel_type}", "relationship", "semantic", f"User's {rel_type} is {val}", 0.90, 0.85, None))

        # 6. Milestones
        m = re.search(
            r"\bi (?:just |finally )?(passed|got accepted|got promoted|got the internship|got the job|won|launched|graduated|completed my project|finished my project|got [a-z ]{2,25} working)([^.!?]{0,50})",
            cleaned,
            re.IGNORECASE,
        )
        if m:
            milestone = f"{m.group(1)}{m.group(2)}".strip(" .,!?")
            results.append((None, "milestone", "episodic", f"User milestone: {milestone}", 0.92, 0.92, 90))

        # 7. Preferences
        m = re.search(r"\bi (love|hate|prefer|am really into) ([^.!?]{3,50})", cleaned, re.IGNORECASE)
        if m:
            verb = m.group(1).lower()
            obj = m.group(2).strip(" .,!?")
            results.append((None, "preference", "semantic", f"User {verb}s {obj}", 0.82, 0.72, None))

        # 8. Ongoing struggles
        m = re.search(r"\bi(?:'ve| have) been struggling with ([^.!?]{4,60})", cleaned, re.IGNORECASE)
        if m:
            issue = m.group(1).strip(" .,!?")
            results.append(("challenge:recent", "ongoing_challenge", "episodic", f"User has been struggling with {issue}", 0.84, 0.80, 30))

        # 9. General emotional event fallback
        if not results and intent in {"hype", "venting"} and 18 <= len(cleaned) <= 180:
            results.append((None, "emotional_event", "episodic", f"User shared ({intent}): {cleaned[:120]}", 0.75, 0.78, 30))

        return results

    def extract_and_store(
        self,
        user_message: str,
        session_id: str,
        intent: str = "casual",
        memory_enabled: bool = True,
        user_id: str = "default",
    ) -> list[dict[str, Any]]:
        """Extract normalized memories scoped strictly to user_id, supersede fact_keys, and deduplicate."""
        if not memory_enabled or intent == "crisis" or contains_sensitive_secret(user_message):
            return []

        cleaned = redact_pii(user_message.strip())
        found = self._extract_normalized_facts(cleaned, intent)
        if not found:
            return []

        now = _utc_now()
        now_iso = now.isoformat()
        stored: list[dict[str, Any]] = []
        existing_rows = self.list_memories(limit=120, user_id=user_id)

        with self._connect() as conn:
            for fact_key, category, mem_type, summary, conf, weight, ttl_days in found:
                expires_iso = (now + timedelta(days=ttl_days)).isoformat() if ttl_days else None

                # Supersede an existing fact with the same unique fact_key within this user's namespace
                if fact_key:
                    existing_key = conn.execute(
                        "SELECT id, summary FROM episodic_memories WHERE user_id = ? AND fact_key = ?",
                        (user_id, fact_key),
                    ).fetchone()
                    if existing_key:
                        if existing_key["summary"] == summary:
                            continue
                        emb_blob = pack_embedding(compute_dense_embedding(summary))
                        conn.execute(
                            """
                            UPDATE episodic_memories
                            SET summary = ?, confidence = ?, emotional_weight = ?, embedding = ?, session_id = ?, created_at = ?
                            WHERE id = ? AND user_id = ?
                            """,
                            (summary, conf, weight, emb_blob, session_id, now_iso, existing_key["id"], user_id),
                        )
                        stored.append(
                            {
                                "id": existing_key["id"],
                                "user_id": user_id,
                                "session_id": session_id,
                                "fact_key": fact_key,
                                "memory_type": mem_type,
                                "category": category,
                                "summary": summary,
                                "confidence": conf,
                                "emotional_weight": weight,
                                "expires_at": expires_iso,
                                "created_at": now_iso,
                                "superseded": True,
                            }
                        )
                        continue

                # Consolidate near-identical memories (cosine >= 0.88 on 3-grams)
                s_vec = _char_ngrams(summary)
                if any(_cosine_counter(s_vec, _char_ngrams(ex["summary"])) >= 0.88 for ex in existing_rows):
                    continue

                emb_blob = pack_embedding(compute_dense_embedding(summary))
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO episodic_memories
                    (user_id, session_id, fact_key, memory_type, category, summary, confidence, emotional_weight, embedding, expires_at, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, session_id, fact_key, mem_type, category, summary, conf, weight, emb_blob, expires_iso, now_iso),
                )
                if cur.rowcount > 0:
                    rec = {
                        "id": cur.lastrowid,
                        "user_id": user_id,
                        "session_id": session_id,
                        "fact_key": fact_key,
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

    def recall(
        self, query: str, limit: int = 4, memory_enabled: bool = True, user_id: str = "default"
    ) -> list[str]:
        """Hybrid retrieval scoped strictly to user_id: dense cosine + n-grams + keywords + recency."""
        if not memory_enabled:
            return []

        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, session_id, fact_key, memory_type, category, summary, confidence, emotional_weight, embedding, expires_at, created_at
                FROM episodic_memories
                WHERE user_id = ? AND (expires_at IS NULL OR expires_at > ?)
                ORDER BY id DESC LIMIT 150
                """,
                (user_id, now_iso),
            ).fetchall()

        if not rows:
            return []

        q_vec = compute_dense_embedding(query)
        q_tokens = set(_tokenize(query))
        q_grams = _char_ngrams(query)
        is_project_query = any(w in query.lower() for w in ["project", "progress", "working on", "app", "backend", "build"])

        scored: list[tuple[float, str]] = []
        total = len(rows)

        for idx, row in enumerate(rows):
            summary = row["summary"]
            m_vec = unpack_embedding(row["embedding"]) if row["embedding"] else compute_dense_embedding(summary)
            dense_sim = max(0.0, cosine_similarity(q_vec, m_vec))
            m_tokens = set(_tokenize(summary))
            keyword_overlap = len(q_tokens & m_tokens) / max(len(q_tokens), 1)
            char_sim = _cosine_counter(q_grams, _char_ngrams(summary))
            recency_bonus = (total - idx) / total * 0.20
            identity_bonus = 0.20 if row["category"] == "identity" else 0.0
            project_bonus = 0.35 if (is_project_query and row["category"] in {"project", "tech_preference", "ongoing_challenge", "milestone"}) else 0.0

            score = (
                dense_sim * 1.8
                + keyword_overlap * 1.2
                + char_sim * 0.9
                + float(row["confidence"]) * 0.25
                + float(row["emotional_weight"]) * 0.25
                + recency_bonus
                + identity_bonus
                + project_bonus
            )
            scored.append((score, summary))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [summary for _, summary in scored[:limit]]

    def list_memories(self, limit: int = 50, user_id: str | None = "default") -> list[dict[str, Any]]:
        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, user_id, session_id, fact_key, memory_type, category, summary, confidence, emotional_weight, expires_at, created_at
                    FROM episodic_memories
                    WHERE user_id = ? AND (expires_at IS NULL OR expires_at > ?)
                    ORDER BY id DESC LIMIT ?
                    """,
                    (user_id, now_iso, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, user_id, session_id, fact_key, memory_type, category, summary, confidence, emotional_weight, expires_at, created_at
                    FROM episodic_memories
                    WHERE expires_at IS NULL OR expires_at > ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (now_iso, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def update_memory(
        self, memory_id: int, summary: str, category: str | None = None, user_id: str | None = None
    ) -> bool:
        cleaned = redact_pii(summary.strip())
        if not cleaned:
            return False
        emb_blob = pack_embedding(compute_dense_embedding(cleaned))
        with self._connect() as conn:
            owner_clause = " AND user_id = ?" if user_id is not None else ""
            if category:
                params: tuple[Any, ...] = (cleaned, category, emb_blob, memory_id) + ((user_id,) if user_id is not None else ())
                cur = conn.execute(
                    f"UPDATE episodic_memories SET summary = ?, category = ?, embedding = ? WHERE id = ?{owner_clause}",
                    params,
                )
            else:
                params = (cleaned, emb_blob, memory_id) + ((user_id,) if user_id is not None else ())
                cur = conn.execute(
                    f"UPDATE episodic_memories SET summary = ?, embedding = ? WHERE id = ?{owner_clause}",
                    params,
                )
            return cur.rowcount > 0

    def delete_memory(self, memory_id: int, user_id: str | None = None) -> bool:
        with self._connect() as conn:
            if user_id is not None:
                cur = conn.execute(
                    "DELETE FROM episodic_memories WHERE id = ? AND user_id = ?", (memory_id, user_id)
                )
            else:
                cur = conn.execute("DELETE FROM episodic_memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0

    def delete_user_memories(self, user_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM episodic_memories WHERE user_id = ?", (user_id,))
            return int(cur.rowcount)

    def purge_expired(self) -> int:
        now_iso = _utc_now().isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM episodic_memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (now_iso,),
            )
            return int(cur.rowcount)
