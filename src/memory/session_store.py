"""SQLite session persistence and Phase-2 SFT/DPO dataset exporter."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import get_db_path
from src.engine.state_machine import AffectiveState, AffectiveStateMachine


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Stores chat sessions, message turns, PAD trajectories, and exports training data."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_machine = AffectiveStateMachine()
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
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    raw_content TEXT,
                    stimulus_json TEXT,
                    state_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                """
            )

    def create_session(self, title: str = "New Chat", session_id: str | None = None) -> dict[str, Any]:
        sid = session_id or uuid.uuid4().hex[:12]
        initial = self.state_machine.initial_state().to_dict()
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, title, state_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, title, json.dumps(initial), now, now),
            )
        return {
            "session_id": sid,
            "title": title,
            "state": initial,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                return None

            msgs = conn.execute(
                "SELECT id, role, content, raw_content, stimulus_json, state_json, created_at "
                "FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        messages = []
        for m in msgs:
            messages.append(
                {
                    "id": m["id"],
                    "role": m["role"],
                    "content": m["content"],
                    "raw_content": m["raw_content"],
                    "stimulus": json.loads(m["stimulus_json"]) if m["stimulus_json"] else None,
                    "state": json.loads(m["state_json"]) if m["state_json"] else None,
                    "created_at": m["created_at"],
                }
            )

        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "state": json.loads(row["state_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": messages,
        }

    def get_or_create_session(self, session_id: str | None = None) -> dict[str, Any]:
        if session_id:
            existing = self.get_session(session_id)
            if existing is not None:
                return existing
            return self.create_session(session_id=session_id)
        return self.create_session()

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id, title, state_json, created_at, updated_at "
                "FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "title": r["title"],
                "state": json.loads(r["state_json"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def update_state(self, session_id: str, state: AffectiveState, title: str | None = None) -> None:
        now = _utc_now()
        with self._connect() as conn:
            if title is not None:
                conn.execute(
                    "UPDATE sessions SET state_json = ?, title = ?, updated_at = ? WHERE session_id = ?",
                    (json.dumps(state.to_dict()), title, now, session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET state_json = ?, updated_at = ? WHERE session_id = ?",
                    (json.dumps(state.to_dict()), now, session_id),
                )

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        raw_content: str | None = None,
        stimulus: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, raw_content, stimulus_json, state_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    raw_content,
                    json.dumps(stimulus) if stimulus else None,
                    json.dumps(state) if state else None,
                    now,
                ),
            )

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            return cur.rowcount > 0

    def get_history_for_llm(self, session_id: str, limit: int = 16) -> list[dict[str, str]]:
        session = self.get_session(session_id)
        if not session:
            return []
        recent = session["messages"][-limit:]
        return [{"role": m["role"], "content": m["content"]} for m in recent]

    def export_training_jsonl(self, session_id: str) -> str:
        """Export session turns as Phase-2 SFT training pairs (JSONL format)."""
        session = self.get_session(session_id)
        if not session:
            return ""
        msgs = session["messages"]
        lines: list[str] = []
        for idx in range(len(msgs) - 1):
            curr = msgs[idx]
            nxt = msgs[idx + 1]
            if curr["role"] == "user" and nxt["role"] == "assistant":
                record = {
                    "messages": [
                        {"role": "user", "content": curr["content"]},
                        {"role": "assistant", "content": nxt["content"]},
                    ],
                    "affective_metadata": {
                        "state": nxt.get("state"),
                        "stimulus": nxt.get("stimulus"),
                    },
                }
                lines.append(json.dumps(record, ensure_ascii=False))
        return "\n".join(lines)
