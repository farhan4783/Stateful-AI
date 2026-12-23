"""Wave 4.2: Discord Bot & HTTP Interactions Adapter powered by AffectivePipeline."""

from __future__ import annotations

import os
from typing import Any

from src.engine.pipeline import AffectivePipeline
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


class DiscordAffectiveAdapter:
    """Handles Discord HTTP Interactions & message events via shared AffectivePipeline."""

    def __init__(
        self,
        pipeline: AffectivePipeline | None = None,
        provider: str | None = None,
        default_preset: str = "balanced",
    ) -> None:
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            store = SessionStore()
            self.pipeline = AffectivePipeline(store=store, episodic=EpisodicMemoryStore(db_path=store.db_path))
        self.provider = provider
        self.default_preset = default_preset
        self.channel_presets: dict[str, str] = {}

    async def handle_interaction(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Process Discord Interaction payloads (PING type 1 and slash commands / messages)."""
        itype = payload.get("type")
        if itype == 1:
            return {"type": 1}

        channel_id = str(payload.get("channel_id") or "dm")
        member = payload.get("member") or payload.get("user") or {}
        user_obj = member.get("user", member) if isinstance(member, dict) else {}
        dc_user = str(user_obj.get("id") or "anon")
        session_id = f"dc_{channel_id}_{dc_user}"

        data = payload.get("data") or {}
        cmd_name = str(data.get("name") or "").lower()
        options = {opt.get("name"): opt.get("value") for opt in data.get("options", []) if isinstance(opt, dict)}

        if cmd_name == "mood":
            sess = self.pipeline.store.get_or_create_session(session_id)
            st = sess["state"]
            pad = st["pad"]
            text = (
                f"Mood: {st['archetype_label']} | OCC: {st.get('occ_emotion', '—')} | "
                f"PAD=({pad['pleasure']:+.2f}, {pad['arousal']:+.2f}, {pad['dominance']:+.2f})"
            )
            return {"type": 4, "data": {"content": text}}

        if cmd_name == "preset":
            chosen = str(options.get("name") or "balanced")
            self.channel_presets[session_id] = chosen
            return {"type": 4, "data": {"content": f"Switched Aura vibe preset to **{chosen}** 👌"}}

        user_message = str(options.get("message") or payload.get("content") or "").strip()
        if not user_message:
            return {"type": 4, "data": {"content": "Type a message and I'll reply with full Aura mood continuity 😌"}}

        res = await self.pipeline.process_turn(
            user_message=user_message,
            session_id=session_id,
            provider=self.provider,
            preset=self.channel_presets.get(session_id, self.default_preset),
        )
        return {
            "type": 4,
            "data": {"content": res.reply},
            "aura_meta": {
                "session_id": res.session_id,
                "archetype": res.state.get("archetype"),
                "occ": res.occ.get("emotion"),
                "safety": res.safety.get("level"),
            },
        }


def run_discord_gateway() -> None:
    """Optional gateway bot runner when `discord.py` is installed and DISCORD_BOT_TOKEN is set."""
    token = os.getenv("DISCORD_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set DISCORD_BOT_TOKEN to launch the Discord Gateway client.")
    import discord  # type: ignore[import-not-found]

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)
    adapter = DiscordAffectiveAdapter()

    @client.event
    async def on_message(message):
        if message.author == client.user:
            return
        if not (isinstance(message.channel, discord.DMChannel) or client.user in message.mentions):
            return
        clean = message.content.replace(f"<@{client.user.id}>", "").strip()
        if not clean:
            return
        out = await adapter.handle_interaction(
            {
                "type": 2,
                "channel_id": str(message.channel.id),
                "user": {"id": str(message.author.id)},
                "data": {"name": "chat", "options": [{"name": "message", "value": clean}]},
            }
        )
        await message.channel.send(out["data"]["content"])

    client.run(token)
