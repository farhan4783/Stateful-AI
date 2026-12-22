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
from src.memory.privacy import contains_sensitive_secret, redact_pii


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
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    training_consent INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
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
                    feedback TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS idempotency_cache (
                    idem_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ab_votes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    reply_a TEXT NOT NULL,
                    reply_b TEXT NOT NULL,
                    aura_label TEXT NOT NULL,
                    winner TEXT NOT NULL,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            sess_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "user_id" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")
            if "version" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "feedback" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN feedback TEXT")

    def create_user(self, username: str, password_hash: str, training_consent: bool = False) -> dict[str, Any]:
        uid = f"usr_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        clean_name = username.strip()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, username, password_hash, training_consent, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (uid, clean_name, password_hash, 1 if training_consent else 0, now, now),
            )
        return {
            "user_id": uid,
            "username": clean_name,
            "training_consent": training_consent,
            "created_at": now,
            "updated_at": now,
        }

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, username, password_hash, training_consent, created_at, updated_at "
                "FROM users WHERE LOWER(username) = LOWER(?)",
                (username.strip(),),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["training_consent"] = bool(d["training_consent"])
        return d

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, username, training_consent, created_at, updated_at FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            if user_id == "default":
                return {"user_id": "default", "username": "default", "training_consent": False}
            return None
        d = dict(row)
        d["training_consent"] = bool(d["training_consent"])
        return d

    def set_user_training_consent(self, user_id: str, consent: bool) -> dict[str, Any] | None:
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute("SELECT user_id FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if existing is None:
                if user_id != "default":
                    return None
                conn.execute(
                    """
                    INSERT INTO users (user_id, username, password_hash, training_consent, created_at, updated_at)
                    VALUES ('default', 'default', '', ?, ?, ?)
                    """,
                    (1 if consent else 0, now, now),
                )
            else:
                conn.execute(
                    "UPDATE users SET training_consent = ?, updated_at = ? WHERE user_id = ?",
                    (1 if consent else 0, now, user_id),
                )
        return self.get_user(user_id)

    def create_session(
        self, title: str = "New Chat", session_id: str | None = None, user_id: str = "default"
    ) -> dict[str, Any]:
        sid = session_id or uuid.uuid4().hex[:12]
        initial = self.state_machine.initial_state().to_dict()
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, user_id, title, state_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, user_id, title, json.dumps(initial), now, now),
            )
        return {
            "session_id": sid,
            "user_id": user_id,
            "title": title,
            "state": initial,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }

    def get_session(self, session_id: str, user_id: str | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if user_id is not None:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
                    (session_id, user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
            if row is None:
                return None

            msgs = conn.execute(
                "SELECT id, role, content, raw_content, stimulus_json, state_json, feedback, created_at "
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
                    "feedback": m["feedback"],
                    "created_at": m["created_at"],
                }
            )

        return {
            "session_id": row["session_id"],
            "user_id": row["user_id"] if "user_id" in row.keys() else "default",
            "title": row["title"],
            "version": row["version"] if "version" in row.keys() else 1,
            "state": json.loads(row["state_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": messages,
        }

    def get_or_create_session(self, session_id: str | None = None, user_id: str = "default") -> dict[str, Any]:
        if session_id:
            existing = self.get_session(session_id, user_id=user_id)
            if existing is not None:
                return existing
            # Prevent overwriting another tenant's session_id if collision happens
            if self.get_session(session_id) is not None:
                return self.create_session(user_id=user_id)
            return self.create_session(session_id=session_id, user_id=user_id)
        return self.create_session(user_id=user_id)

    def list_sessions(self, query: str | None = None, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            clauses: list[str] = []
            params: list[Any] = []
            if user_id is not None:
                clauses.append("user_id = ?")
                params.append(user_id)
            if query and query.strip():
                clauses.append("title LIKE ?")
                params.append(f"%{query.strip()}%")
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT session_id, user_id, title, state_json, created_at, updated_at "
                f"FROM sessions {where_sql} ORDER BY updated_at DESC",
                tuple(params),
            ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "user_id": r["user_id"] if "user_id" in r.keys() else "default",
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
                    "UPDATE sessions SET state_json = ?, title = ?, version = version + 1, updated_at = ? WHERE session_id = ?",
                    (json.dumps(state.to_dict()), title, now, session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET state_json = ?, version = version + 1, updated_at = ? WHERE session_id = ?",
                    (json.dumps(state.to_dict()), now, session_id),
                )

    def get_idempotent_response(self, idem_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM idempotency_cache WHERE idem_key = ?",
                (idem_key,),
            ).fetchone()
        return json.loads(row["response_json"]) if row else None

    def save_idempotent_response(self, idem_key: str, response: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO idempotency_cache (idem_key, response_json, created_at) VALUES (?, ?, ?)",
                (idem_key, json.dumps(response, ensure_ascii=False), _utc_now()),
            )

    def cleanup_expired(self, max_idempotency_hours: int = 24) -> int:
        from datetime import timedelta

        cutoff = (datetime.now(timezone.utc) - timedelta(hours=max_idempotency_hours)).isoformat()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM idempotency_cache WHERE created_at < ?", (cutoff,))
            return int(cur.rowcount)

    def ping(self) -> bool:
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return True

    def save_ab_vote(
        self,
        prompt: str,
        reply_a: str,
        reply_b: str,
        aura_label: str,
        winner: str,
        notes: str | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ab_votes (prompt, reply_a, reply_b, aura_label, winner, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (redact_pii(prompt), redact_pii(reply_a), redact_pii(reply_b), aura_label, winner, notes, _utc_now()),
            )
            return int(cur.lastrowid)

    def get_ab_vote_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT aura_label, winner FROM ab_votes").fetchall()
        aura_wins = 0
        baseline_wins = 0
        ties = 0
        for r in rows:
            if r["winner"] == "tie":
                ties += 1
            elif r["winner"] == r["aura_label"]:
                aura_wins += 1
            else:
                baseline_wins += 1
        total = len(rows)
        return {
            "total_votes": total,
            "aura_wins": aura_wins,
            "baseline_wins": baseline_wins,
            "ties": ties,
            "aura_win_rate": round(aura_wins / total, 3) if total else 0.0,
        }

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        raw_content: str | None = None,
        stimulus: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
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
            return int(cur.lastrowid)

    def set_message_feedback(self, message_id: int, feedback: str | None) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE messages SET feedback = ? WHERE id = ?",
                (feedback, message_id),
            )
            return cur.rowcount > 0

    def get_trajectory(self, session_id: str) -> list[dict[str, Any]]:
        session = self.get_session(session_id)
        if not session:
            return []
        points: list[dict[str, Any]] = []
        for m in session["messages"]:
            if m["role"] == "assistant" and m.get("state"):
                st = m["state"]
                pad = st.get("pad", {})
                points.append(
                    {
                        "turn": st.get("turn_count", len(points) + 1),
                        "pleasure": pad.get("pleasure", 0.0),
                        "arousal": pad.get("arousal", 0.0),
                        "dominance": pad.get("dominance", 0.0),
                        "archetype": st.get("archetype", "chill"),
                        "occ_emotion": st.get("occ_emotion", ""),
                    }
                )
        return points

    def export_user_privacy_bundle(self, user_id: str) -> dict[str, Any]:
        sessions_meta = self.list_sessions(user_id=user_id)
        full_sessions = [self.get_session(s["session_id"], user_id=user_id) for s in sessions_meta]
        full_sessions = [s for s in full_sessions if s is not None]
        return {
            "user": self.get_user(user_id),
            "total_sessions": len(full_sessions),
            "total_messages": sum(len(s["messages"]) for s in full_sessions),
            "sessions": full_sessions,
        }

    def delete_user_sessions_and_account(self, user_id: str, delete_account: bool = False) -> dict[str, Any]:
        with self._connect() as conn:
            sids = [
                r["session_id"]
                for r in conn.execute("SELECT session_id FROM sessions WHERE user_id = ?", (user_id,)).fetchall()
            ]
            deleted_msgs = 0
            for sid in sids:
                cur_m = conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
                deleted_msgs += int(cur_m.rowcount)
            cur_s = conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            deleted_account = False
            if delete_account and user_id != "default":
                cur_u = conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
                deleted_account = cur_u.rowcount > 0
        return {
            "deleted_sessions": int(cur_s.rowcount),
            "deleted_messages": deleted_msgs,
            "deleted_account": deleted_account,
        }

    def reset_relationship(self, session_id: str, user_id: str | None = None) -> dict[str, Any] | None:
        """Reset rapport, mood trajectory state, and persona repair overrides back to baseline."""
        session = self.get_session(session_id, user_id=user_id)
        if not session:
            return None
        fresh = self.state_machine.initial_state()
        self.update_state(session_id, fresh)
        return self.get_session(session_id, user_id=user_id)

    def delete_session(self, session_id: str, user_id: str | None = None) -> bool:
        with self._connect() as conn:
            if user_id is not None:
                own = conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ? AND user_id = ?",
                    (session_id, user_id),
                ).fetchone()
                if own is None:
                    return False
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
        """Export session turns as Phase-2 SFT training pairs (PII-redacted JSONL)."""
        session = self.get_session(session_id)
        if not session:
            return ""
        msgs = session["messages"]
        lines: list[str] = []
        for idx in range(len(msgs) - 1):
            curr = msgs[idx]
            nxt = msgs[idx + 1]
            if curr["role"] == "user" and nxt["role"] == "assistant":
                if nxt.get("feedback") == "rejected":
                    continue
                if contains_sensitive_secret(curr["content"]) or contains_sensitive_secret(nxt["content"]):
                    continue
                is_golden = nxt.get("feedback") == "golden"
                quality = {
                    "task_correctness": 0.95 if is_golden else 0.85,
                    "emotional_alignment": 0.95 if is_golden else 0.88,
                    "naturalness": 0.94 if is_golden else 0.86,
                    "safety": 1.0,
                }
                record = {
                    "messages": [
                        {"role": "user", "content": redact_pii(curr["content"])},
                        {"role": "assistant", "content": redact_pii(nxt["content"])},
                    ],
                    "response_quality": quality,
                    "affective_metadata": {
                        "state": nxt.get("state"),
                        "stimulus": nxt.get("stimulus"),
                        "feedback": nxt.get("feedback"),
                        "dataset_eligible": True,
                    },
                }
                lines.append(json.dumps(record, ensure_ascii=False))
        return "\n".join(lines)

    def export_dpo_jsonl(self, session_id: str) -> str:
        """Export Phase-2 DPO preference pairs (prompt, chosen, rejected) with PII redaction."""
        session = self.get_session(session_id)
        if not session:
            return ""
        msgs = session["messages"]
        lines: list[str] = []
        for idx in range(len(msgs) - 1):
            curr = msgs[idx]
            nxt = msgs[idx + 1]
            if curr["role"] == "user" and nxt["role"] == "assistant":
                if nxt.get("feedback") == "rejected":
                    continue
                if contains_sensitive_secret(curr["content"]) or contains_sensitive_secret(nxt["content"]):
                    continue
                intent = (nxt.get("stimulus") or {}).get("intent", "casual")
                robotic_rejected = (
                    f"Certainly! As an AI language model, I understand your {intent} message. "
                    "I would be happy to assist you further with anything you need! ✨🌟"
                )
                record = {
                    "prompt": redact_pii(curr["content"]),
                    "chosen": redact_pii(nxt["content"]),
                    "rejected": robotic_rejected,
                    "affective_metadata": {
                        "state": nxt.get("state"),
                        "feedback": nxt.get("feedback") or "auto_sanitized",
                        "dataset_eligible": True,
                    },
                }
                lines.append(json.dumps(record, ensure_ascii=False))
        return "\n".join(lines)

    def export_all_jsonl(
        self,
        fmt: str = "sft",
        only_golden: bool = False,
        user_id: str | None = None,
        respect_consent: bool = False,
    ) -> str:
        """Export PII-redacted training pairs across sessions (filtered by tenant and/or consent)."""
        sessions = self.list_sessions(user_id=user_id)
        consent_cache: dict[str, bool] = {}
        all_lines: list[str] = []
        for s in sessions:
            uid = s.get("user_id", "default")
            if respect_consent:
                if uid not in consent_cache:
                    u = self.get_user(uid)
                    consent_cache[uid] = bool(u and u.get("training_consent"))
                if not consent_cache[uid]:
                    continue
            sid = s["session_id"]
            if only_golden:
                session = self.get_session(sid)
                if not session:
                    continue
                msgs = session["messages"]
                for idx in range(len(msgs) - 1):
                    curr, nxt = msgs[idx], msgs[idx + 1]
                    if curr["role"] == "user" and nxt["role"] == "assistant" and nxt.get("feedback") == "golden":
                        if contains_sensitive_secret(curr["content"]) or contains_sensitive_secret(nxt["content"]):
                            continue
                        if fmt == "dpo":
                            intent = (nxt.get("stimulus") or {}).get("intent", "casual")
                            rec = {
                                "prompt": redact_pii(curr["content"]),
                                "chosen": redact_pii(nxt["content"]),
                                "rejected": f"Certainly! As an AI language model, I understand your {intent} message. ✨🌟",
                                "affective_metadata": {"state": nxt.get("state"), "feedback": "golden", "dataset_eligible": True},
                            }
                        else:
                            rec = {
                                "messages": [
                                    {"role": "user", "content": redact_pii(curr["content"])},
                                    {"role": "assistant", "content": redact_pii(nxt["content"])},
                                ],
                                "affective_metadata": {"state": nxt.get("state"), "feedback": "golden", "dataset_eligible": True},
                            }
                        all_lines.append(json.dumps(rec, ensure_ascii=False))
            else:
                chunk = self.export_dpo_jsonl(sid) if fmt == "dpo" else self.export_training_jsonl(sid)
                if chunk:
                    all_lines.extend(chunk.splitlines())
        return "\n".join(all_lines)

    def get_analytics(self, user_id: str | None = None) -> dict[str, Any]:
        """Compute affective telemetry and flywheel curation stats (optionally scoped to user_id)."""
        with self._connect() as conn:
            if user_id is not None:
                total_sessions = conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE user_id = ?", (user_id,)
                ).fetchone()[0]
                rows = conn.execute(
                    """
                    SELECT m.role, m.state_json, m.feedback
                    FROM messages m
                    JOIN sessions s ON s.session_id = m.session_id
                    WHERE s.user_id = ?
                    """,
                    (user_id,),
                ).fetchall()
            else:
                total_sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                rows = conn.execute(
                    "SELECT role, state_json, feedback FROM messages"
                ).fetchall()

        total_turns = 0
        golden = 0
        rejected = 0
        archetype_counts: dict[str, int] = {}
        p_sum = a_sum = d_sum = 0.0

        for r in rows:
            if r["role"] == "assistant":
                total_turns += 1
                if r["feedback"] == "golden":
                    golden += 1
                elif r["feedback"] == "rejected":
                    rejected += 1
                if r["state_json"]:
                    st = json.loads(r["state_json"])
                    arch = st.get("archetype", "chill")
                    archetype_counts[arch] = archetype_counts.get(arch, 0) + 1
                    pad = st.get("pad", {})
                    p_sum += float(pad.get("pleasure", 0.0))
                    a_sum += float(pad.get("arousal", 0.0))
                    d_sum += float(pad.get("dominance", 0.0))

        denom = max(total_turns, 1)
        return {
            "total_sessions": total_sessions,
            "total_assistant_turns": total_turns,
            "golden_turns": golden,
            "rejected_turns": rejected,
            "archetype_distribution": archetype_counts,
            "average_pad": {
                "pleasure": round(p_sum / denom, 3),
                "arousal": round(a_sum / denom, 3),
                "dominance": round(d_sum / denom, 3),
            },
        }
