"""Tests for Wave 1 upgrades: dense vector SQLite recall, streaming sanitizer buffer, behavioral judge, AB votes, and multilingual affect."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.main import app
from src.engine.classifier import StimulusClassifier
from src.engine.pipeline import AffectivePipeline
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState, Stimulus
from src.engine.streaming_sanitizer import StreamingSanitizerBuffer
from src.memory.embeddings import compute_dense_embedding, cosine_similarity, pack_embedding, unpack_embedding
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


def test_wave1_dense_vector_blob_and_paraphrase_recall(tmp_path: Path):
    vec = compute_dense_embedding("chess platform server backend")
    blob = pack_embedding(vec)
    unpacked = unpack_embedding(blob)
    assert len(unpacked) == len(vec) == 128
    assert cosine_similarity(vec, unpacked) > 0.99

    mem = EpisodicMemoryStore(db_path=tmp_path / "dense_mem.db")
    mem.extract_and_store("my dog's name is Milo", "s1")
    mem.extract_and_store("I'm using Go for the server", "s1")

    # Zero-keyword-overlap paraphrase query: "pet" -> recalls "dog", "backend" -> recalls "server"
    recalled_pet = mem.recall("tell me about my pet animal", limit=1)
    assert any("Milo" in r for r in recalled_pet)

    recalled_api = mem.recall("how is my backend API coming along?", limit=2)
    assert any("Go" in r for r in recalled_api)


def test_wave1_streaming_sanitizer_buffer_strips_leadins_and_banned_emojis():
    san = OutputSanitizer()
    state = AffectiveState(archetype_key="playful")
    stim = Stimulus(intent="banter", is_casual=True)
    buf = StreamingSanitizerBuffer(san, state, stim, lead_buffer_chars=30, tail_hold_chars=3)

    chunks = [
        "Certainly! As an AI, ",
        "that is hilarious ",
        "✨🌟😂😂😂",
        " honestly 👀",
    ]
    emitted = "".join(buf.push(c) for c in chunks) + buf.flush()
    assert "Certainly!" not in emitted
    assert "As an AI" not in emitted
    assert "✨" not in emitted
    assert "🌟" not in emitted
    assert "😂😂" not in emitted
    assert "😂" in emitted
    assert "👀" in emitted


def test_wave1_behavioral_judge_and_blind_ab_voting(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "wave1_judge.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    good_judge = client.post(
        "/api/judge",
        json={
            "user_message": "I finally completed my project after three months. But honestly, I'm exhausted.",
            "response_text": "huge congrats on pushing through and finishing it 🫂 now please actually go rest tonight!",
        },
    )
    assert good_judge.status_code == 200
    g_score = good_judge.json()["judge"]["overall_1_to_5"]

    bad_judge = client.post(
        "/api/judge",
        json={
            "user_message": "I finally completed my project after three months. But honestly, I'm exhausted.",
            "response_text": "Certainly! As an AI language model, congratulations! ✨🌟",
        },
    )
    b_score = bad_judge.json()["judge"]["overall_1_to_5"]
    assert g_score > b_score
    assert g_score >= 4.2

    # Blind A/B voting
    v1 = client.post(
        "/api/compare/vote",
        json={
            "prompt": "hey",
            "reply_a": "Certainly! ✨",
            "reply_b": "heyyy what's the vibe? 😌",
            "aura_label": "B",
            "winner": "B",
        },
    )
    assert v1.status_code == 200
    assert v1.json()["summary"]["aura_wins"] == 1
    assert v1.json()["summary"]["aura_win_rate"] == 1.0


def test_wave1_multilingual_affect_and_code_switching(tmp_path: Path, monkeypatch):
    cls = StimulusClassifier()

    ua_hi, _, stim_hi = cls.analyze_multidimensional("arey yaar bohot tension ho rahi hai, thak gaya")
    assert ua_hi.detected_language == "hinglish"
    assert stim_hi.intent == "venting"

    ua_es, _, stim_es = cls.analyze_multidimensional("qué genial amigo, lo logré!!")
    assert ua_es.detected_language == "es"
    assert stim_es.intent == "hype"

    ua_fr, _, stim_fr = cls.analyze_multidimensional("salut mon ami, ça va?")
    assert ua_fr.detected_language == "fr"

    # End-to-end multilingual chat response
    db_file = tmp_path / "wave1_lang.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)
    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)
    res = client.post("/api/chat", json={"message": "arey bhai maza aa gaya aaj!!"})
    assert res.status_code == 200
    data = res.json()
    assert data["user_affect"]["detected_language"] == "hinglish"
    assert "Hinglish" in data["system_prompt"]
