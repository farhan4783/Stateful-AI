"""Async Telegram Bot Adapter for Project AffectiveAI (no extra dependencies beyond httpx)."""

from __future__ import annotations

import argparse
import asyncio
import os

import httpx

from src.config import get_setting
from src.engine.pipeline import AffectivePipeline
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


class TelegramAffectiveBot:
    """Long-polling Telegram bot backed by AffectivePipeline."""

    def __init__(self, token: str, provider: str | None = None, preset: str = "balanced") -> None:
        self.token = token
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.provider = provider
        self.default_preset = preset
        self.chat_presets: dict[str, str] = {}
        self.store = SessionStore()
        self.pipeline = AffectivePipeline(
            store=self.store,
            episodic=EpisodicMemoryStore(db_path=self.store.db_path),
        )

    async def send_message(self, client: httpx.AsyncClient, chat_id: int, text: str) -> None:
        await client.post(
            f"{self.base_url}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=20.0,
        )

    async def handle_update(self, client: httpx.AsyncClient, update: dict) -> None:
        msg = update.get("message") or {}
        text = (msg.get("text") or "").strip()
        chat = msg.get("chat") or {}
        chat_id = chat.get("id")
        if not text or chat_id is None:
            return

        session_id = f"tg_{chat_id}"

        if text.startswith("/start"):
            await self.send_message(
                client,
                chat_id,
                "heyyy I'm Aura 😌 just text me normally! Commands: /mood, /preset <balanced|hype_coach|night_listener|witty_techie>",
            )
            return

        if text.startswith("/preset"):
            parts = text.split(maxsplit=1)
            chosen = parts[1].strip() if len(parts) > 1 else "balanced"
            self.chat_presets[session_id] = chosen
            await self.send_message(client, chat_id, f"switched vibe preset to: {chosen} 👌")
            return

        if text.startswith("/mood"):
            sess = self.store.get_or_create_session(session_id)
            st = sess["state"]
            pad = st["pad"]
            await self.send_message(
                client,
                chat_id,
                f"Mood: {st['archetype_label']} | OCC: {st.get('occ_emotion', '—')}\n"
                f"PAD: P={pad['pleasure']:+.2f}, A={pad['arousal']:+.2f}, D={pad['dominance']:+.2f}\n"
                f"Rapport: {st['rapport']:.2f} ({st['rapport_label']})",
            )
            return

        preset = self.chat_presets.get(session_id, self.default_preset)
        result = await self.pipeline.process_turn(
            user_message=text,
            session_id=session_id,
            provider=self.provider,
            preset=preset,
            double_text=True,
        )
        for bubble in result.bubbles:
            await self.send_message(client, chat_id, bubble)
            await asyncio.sleep(0.35)

    async def run(self) -> None:
        offset = 0
        print("Aura Telegram Bot polling started...")
        async with httpx.AsyncClient() as client:
            while True:
                try:
                    resp = await client.get(
                        f"{self.base_url}/getUpdates",
                        params={"timeout": 30, "offset": offset},
                        timeout=35.0,
                    )
                    data = resp.json()
                    for upd in data.get("result", []):
                        offset = upd["update_id"] + 1
                        await self.handle_update(client, upd)
                except Exception as exc:
                    print(f"Telegram poll error: {exc}")
                    await asyncio.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Aura Telegram Bot")
    parser.add_argument("--token", default=get_setting("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN", ""))
    parser.add_argument("--provider", default=None)
    parser.add_argument("--preset", default="balanced")
    args = parser.parse_args()
    if not args.token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env or pass --token <BOT_TOKEN>")
    asyncio.run(TelegramAffectiveBot(args.token, provider=args.provider, preset=args.preset).run())
