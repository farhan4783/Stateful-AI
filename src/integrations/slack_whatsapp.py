"""Wave 4.2: Slack Events API & Meta WhatsApp Cloud API Adapters backed by AffectivePipeline."""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from typing import Any

import httpx

from src.config import get_setting
from src.engine.pipeline import AffectivePipeline
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


class SlackAffectiveAdapter:
    """Handles Slack Events API verification & message turns with HMAC-SHA256 signature verification."""

    def __init__(self, pipeline: AffectivePipeline | None = None, preset: str = "balanced") -> None:
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            store = SessionStore()
            self.pipeline = AffectivePipeline(store=store, episodic=EpisodicMemoryStore(db_path=store.db_path))
        self.default_preset = preset

    @staticmethod
    def verify_signature(
        raw_body: bytes,
        timestamp: str | None,
        signature: str | None,
        signing_secret: str | None = None,
    ) -> bool:
        secret = signing_secret if signing_secret is not None else get_setting("SLACK_SIGNING_SECRET", "")
        if not secret:
            return True
        if not timestamp or not signature:
            return False
        try:
            if abs(time.time() - int(timestamp)) > 300:
                return False
        except ValueError:
            return False
        basestring = f"v0:{timestamp}:{raw_body.decode('utf-8', errors='replace')}".encode("utf-8")
        expected = "v0=" + hmac.new(secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, signature)

    async def handle_event_payload(
        self,
        payload: dict[str, Any],
        deliver_reply: bool = False,
    ) -> dict[str, Any]:
        if payload.get("type") == "url_verification":
            return {"challenge": payload.get("challenge", "")}

        event = payload.get("event") or {}
        if event.get("bot_id") or event.get("subtype") == "bot_message":
            return {"ok": True, "ignored": "bot_message"}

        ev_type = event.get("type")
        if ev_type not in {"app_mention", "message"}:
            return {"ok": True, "ignored": f"event_{ev_type}"}

        raw_text = str(event.get("text") or "").strip()
        clean_text = re.sub(r"<@[A-Z0-9]+>", "", raw_text).strip()
        if not clean_text:
            return {"ok": True, "ignored": "empty_text"}

        channel = str(event.get("channel") or "general")
        user_key = str(event.get("user") or "anon")
        session_id = f"slack_{channel}_{user_key}"

        res = await self.pipeline.process_turn(
            user_message=clean_text,
            session_id=session_id,
            preset=self.default_preset,
        )

        bot_token = get_setting("SLACK_BOT_TOKEN", "")
        delivered = False
        if deliver_reply and bot_token:
            async with httpx.AsyncClient(timeout=15.0) as client:
                await client.post(
                    "https://slack.com/api/chat.postMessage",
                    headers={"Authorization": f"Bearer {bot_token}"},
                    json={
                        "channel": channel,
                        "text": res.reply,
                        "thread_ts": event.get("thread_ts") or event.get("ts"),
                    },
                )
                delivered = True

        return {
            "ok": True,
            "session_id": res.session_id,
            "channel": channel,
            "reply": res.reply,
            "delivered": delivered,
            "state": {"archetype": res.state.get("archetype"), "occ": res.occ.get("emotion")},
        }


class WhatsAppAffectiveAdapter:
    """Handles Meta WhatsApp Cloud API verification & incoming webhook message turns."""

    def __init__(self, pipeline: AffectivePipeline | None = None, preset: str = "balanced") -> None:
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            store = SessionStore()
            self.pipeline = AffectivePipeline(store=store, episodic=EpisodicMemoryStore(db_path=store.db_path))
        self.default_preset = preset

    @staticmethod
    def verify_webhook(mode: str | None, token: str | None, challenge: str | None) -> tuple[bool, str]:
        expected = get_setting("WHATSAPP_VERIFY_TOKEN", "aura-verify-token")
        if mode == "subscribe" and token and hmac.compare_digest(token, expected):
            return True, challenge or ""
        return False, ""

    async def handle_webhook_payload(
        self,
        payload: dict[str, Any],
        deliver_reply: bool = False,
    ) -> dict[str, Any]:
        replies: list[dict[str, Any]] = []
        access_token = get_setting("WHATSAPP_ACCESS_TOKEN", "")

        for entry in payload.get("entry", []):
            for change in entry.get("changes", []):
                val = change.get("value") or {}
                phone_id = str((val.get("metadata") or {}).get("phone_number_id") or "")
                for msg in val.get("messages", []):
                    if msg.get("type") != "text":
                        continue
                    sender = str(msg.get("from") or "anon")
                    body = str((msg.get("text") or {}).get("body") or "").strip()
                    if not body:
                        continue
                    res = await self.pipeline.process_turn(
                        user_message=body,
                        session_id=f"wa_{sender}",
                        preset=self.default_preset,
                    )
                    delivered = False
                    if deliver_reply and access_token and phone_id:
                        async with httpx.AsyncClient(timeout=15.0) as client:
                            await client.post(
                                f"https://graph.facebook.com/v20.0/{phone_id}/messages",
                                headers={"Authorization": f"Bearer {access_token}"},
                                json={
                                    "messaging_product": "whatsapp",
                                    "to": sender,
                                    "type": "text",
                                    "text": {"body": res.reply},
                                },
                            )
                            delivered = True

                    replies.append(
                        {
                            "to": sender,
                            "session_id": res.session_id,
                            "reply": res.reply,
                            "delivered": delivered,
                            "archetype": res.state.get("archetype"),
                            "safety": res.safety.get("level"),
                        }
                    )

        return {"processed": len(replies), "replies": replies}
