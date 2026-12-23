"""Tests for Wave 4 upgrades: expressive voice/SSML/WS, Discord/Slack/WhatsApp adapters, Extension v2, and SDK packaging."""

import hashlib
import hmac
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.pipeline import AffectivePipeline
from src.engine.state_machine import AffectiveState, PADVector, Stimulus
from src.engine.voice import compile_voice_prosody
from src.integrations.slack_whatsapp import SlackAffectiveAdapter
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


def test_wave4_voice_prosody_ssml_api_and_websocket(tmp_path: Path, monkeypatch):
    # Unit test prosody contrast: hyped vs warm_gentle empathy vs crisis_calm
    hyped_state = AffectiveState(pad=PADVector(0.85, 0.80, 0.60), archetype_key="hyped")
    hyped_p = compile_voice_prosody(hyped_state, "LETS GOOOO! 🎉🥳 You earned it!")
    assert hyped_p.style == "upbeat_excited"
    assert hyped_p.rate > 1.1
    assert "<speak" in hyped_p.ssml and "<prosody" in hyped_p.ssml and "<break" in hyped_p.ssml
    assert "positivity:high" in hyped_p.cartesia_emotion_controls

    emp_state = AffectiveState(pad=PADVector(-0.1, -0.5, 0.0), archetype_key="empathetic", occ_emotion="Pity")
    emp_p = compile_voice_prosody(emp_state, "hey take a breath 🫂 I'm right here.")
    assert emp_p.style == "warm_gentle"
    assert emp_p.breath_pause_ms >= 300
    assert emp_p.rate < hyped_p.rate

    crisis_state = AffectiveState(crisis_active=True)
    crisis_p = compile_voice_prosody(crisis_state, "Please reach out to 988 right now.", stimulus=Stimulus(intent="crisis", is_crisis=True))
    assert crisis_p.style == "crisis_calm"

    # API & WebSocket tests
    db_file = tmp_path / "wave4_voice.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)
    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    vp = client.post("/api/voice/prosody", json={"text": "honestly wait — that is amazing!! 🔥"})
    assert vp.status_code == 200
    assert vp.json()["tts_provider"] == "browser_web_speech"
    assert "<speak" in vp.json()["prosody"]["ssml"]

    vt = client.post("/api/voice/turn", json={"message": "BRO I JUST GOT THE OFFER LETTER!!"})
    assert vt.status_code == 200
    assert vt.json()["prosody"]["style"] == "upbeat_excited"
    assert vt.json()["safety"]["crisis_triggered"] is False

    with client.websocket_connect("/api/ws/voice/voice_ws_1") as ws:
        ws.send_text(json.dumps({"message": "what is 12 * 12?"}))
        frame = ws.receive_json()
        assert frame["event"] == "voice_turn"
        assert "144" in frame["reply"]
        assert "<speak" in frame["prosody"]["ssml"]


def test_wave4_discord_slack_and_whatsapp_adapters(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "wave4_int.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)
    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    # Discord PING & Slash Chat
    dc_ping = client.post("/api/integrations/discord/interactions", json={"type": 1})
    assert dc_ping.status_code == 200 and dc_ping.json() == {"type": 1}

    dc_chat = client.post(
        "/api/integrations/discord/interactions",
        json={
            "type": 2,
            "channel_id": "chan1",
            "user": {"id": "u1"},
            "data": {"name": "chat", "options": [{"name": "message", "value": "why is the sky blue?"}]},
        },
    )
    assert dc_chat.status_code == 200
    assert "scatter" in dc_chat.json()["data"]["content"].lower()

    # Slack Events verification + signed app_mention
    monkeypatch.setenv("SLACK_SIGNING_SECRET", "test-secret-xyz")
    challenge_body = json.dumps({"type": "url_verification", "challenge": "abc123"}).encode("utf-8")
    ts = str(int(time.time()))
    sig = "v0=" + hmac.new(b"test-secret-xyz", f"v0:{ts}:".encode("utf-8") + challenge_body, hashlib.sha256).hexdigest()
    slk_ok = client.post(
        "/api/integrations/slack/events",
        content=challenge_body,
        headers={"X-Slack-Request-Timestamp": ts, "X-Slack-Signature": sig, "Content-Type": "application/json"},
    )
    assert slk_ok.status_code == 200 and slk_ok.json()["challenge"] == "abc123"

    # Bad signature rejected
    assert SlackAffectiveAdapter.verify_signature(challenge_body, ts, "v0=bad", signing_secret="test-secret-xyz") is False
    slk_bad = client.post(
        "/api/integrations/slack/events",
        content=challenge_body,
        headers={"X-Slack-Request-Timestamp": ts, "X-Slack-Signature": "v0=wrong"},
    )
    assert slk_bad.status_code == 401

    ev_body = json.dumps(
        {
            "type": "event_callback",
            "event": {"type": "app_mention", "channel": "C1", "user": "U1", "text": "<@BOT1> convert 100C to fahrenheit"},
        }
    ).encode("utf-8")
    ev_sig = "v0=" + hmac.new(b"test-secret-xyz", f"v0:{ts}:".encode("utf-8") + ev_body, hashlib.sha256).hexdigest()
    slk_msg = client.post(
        "/api/integrations/slack/events",
        content=ev_body,
        headers={"X-Slack-Request-Timestamp": ts, "X-Slack-Signature": ev_sig, "Content-Type": "application/json"},
    )
    assert slk_msg.status_code == 200 and "212" in slk_msg.json()["reply"]

    # WhatsApp webhook verification & message processing
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "wa-secret-99")
    wa_get = client.get("/api/integrations/whatsapp/webhook?hub.mode=subscribe&hub.verify_token=wa-secret-99&hub.challenge=9876")
    assert wa_get.status_code == 200 and wa_get.text == "9876"

    wa_post = client.post(
        "/api/integrations/whatsapp/webhook",
        json={
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "metadata": {"phone_number_id": "123"},
                                "messages": [{"type": "text", "from": "15550199", "text": {"body": "what's 20% of 150?"}}],
                            }
                        }
                    ]
                }
            ]
        },
    )
    assert wa_post.status_code == 200
    assert wa_post.json()["processed"] == 1
    assert "30" in wa_post.json()["replies"][0]["reply"]


def test_wave4_extension_v2_and_sdk_packaging():
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "extension" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "0.4.0"
    content_js = (root / "extension" / "content.js").read_text(encoding="utf-8")
    assert "MutationObserver" in content_js
    assert "WebSocket" in content_js
    assert "aura-inline-pad-badge" in content_js

    assert (root / "sdk" / "python" / "pyproject.toml").exists()
    assert (root / "sdk" / "python" / "aura_affective" / "__init__.py").exists()
    pkg = json.loads((root / "sdk" / "js" / "package.json").read_text(encoding="utf-8"))
    assert pkg["name"] == "@aura-ai/client"
    assert (root / "sdk" / "js" / "index.d.ts").exists()
    mjs_src = (root / "sdk" / "js" / "auraClient.mjs").read_text(encoding="utf-8")
    assert not mjs_src.lstrip().startswith('"""')

    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if node_bin:
        chk = subprocess.run([node_bin, "--check", str(root / "sdk" / "js" / "auraClient.mjs")], capture_output=True, text=True)
        assert chk.returncode == 0, chk.stderr

    from sdk.python.aura_client import AsyncAuraClient, AuraClient

    c = AuraClient("http://127.0.0.1:8000", api_key="k")
    c.set_token("jwt-123")
    assert c.headers["Authorization"] == "Bearer jwt-123"
    ac = AsyncAuraClient("http://127.0.0.1:8000")
    assert hasattr(ac, "voice_turn")
