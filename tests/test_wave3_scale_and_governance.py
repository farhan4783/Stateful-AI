"""Tests for Wave 3 upgrades: multi-tenant JWT isolation, consent & GDPR erasure, cache/pgvector, and Prometheus/tracing."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import routes
from src.api.auth import create_access_token, decode_access_token, hash_password, verify_password
from src.api.main import app
from src.engine.pipeline import AffectivePipeline
from src.memory.backend import InMemoryCacheBackend, POSTGRES_PGVECTOR_DDL, PostgresPgVectorStore, RedisCacheBackend
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


def test_wave3_cache_backend_and_pgvector_contract():
    cache = InMemoryCacheBackend()
    allowed1, rem1 = cache.check_rate_limit("127.0.0.1", rpm=2)
    allowed2, rem2 = cache.check_rate_limit("127.0.0.1", rpm=2)
    allowed3, rem3 = cache.check_rate_limit("127.0.0.1", rpm=2)
    assert allowed1 is True and rem1 == 1
    assert allowed2 is True and rem2 == 0
    assert allowed3 is False and rem3 == 0

    cache.set_json("pad:u1:s1", {"archetype": "hyped"}, ttl_seconds=60)
    assert cache.get_json("pad:u1:s1") == {"archetype": "hyped"}

    # Verify Postgres + pgvector DDL and parameterized recall SQL
    assert "CREATE EXTENSION IF NOT EXISTS vector" in POSTGRES_PGVECTOR_DDL
    assert "vector(128)" in POSTGRES_PGVECTOR_DDL
    sql = PostgresPgVectorStore.build_vector_recall_query()
    assert "user_id = %s" in sql
    assert "<=>" in sql

    # Verify RedisCacheBackend adapter contract with fake pipeline client
    class _FakePipe:
        def __init__(self, store):
            self.store = store
            self.cmds = []

        def zremrangebyscore(self, k, a, b):
            self.cmds.append(("zrem", k))

        def zcard(self, k):
            self.cmds.append(("zcard", k))

        def zadd(self, k, mapping):
            self.store.setdefault(k, []).extend(mapping.keys())
            self.cmds.append(("zadd", k))

        def expire(self, k, ttl):
            self.cmds.append(("expire", k))

        def execute(self):
            res = []
            for op, k in self.cmds:
                if op == "zcard":
                    res.append(len(self.store.get(k, [])))
                else:
                    res.append(1)
            return res

    class _FakeRedis:
        def __init__(self):
            self.kv = {}
            self.zsets = {}

        def pipeline(self):
            return _FakePipe(self.zsets)

        def get(self, k):
            return self.kv.get(k)

        def setex(self, k, ttl, v):
            self.kv[k] = v

        def delete(self, k):
            self.kv.pop(k, None)

        def ping(self):
            return True

    rc = RedisCacheBackend("redis://localhost:6379/0", client=_FakeRedis())
    assert rc.ping() is True
    assert rc.check_rate_limit("u1", 5)[0] is True
    rc.set_json("k1", {"ok": True}, 30)
    assert rc.get_json("k1") == {"ok": True}


def test_wave3_jwt_and_strict_multi_tenant_isolation_and_gdpr_erasure(tmp_path: Path, monkeypatch):
    # Password hash & JWT verification
    pw_hash = hash_password("S3cur3P@ss!")
    assert verify_password("S3cur3P@ss!", pw_hash) is True
    assert verify_password("wrong", pw_hash) is False
    tok = create_access_token("usr_abc", "alice")
    claims = decode_access_token(tok)
    assert claims is not None and claims["sub"] == "usr_abc"

    db_file = tmp_path / "wave3_tenant.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)

    # Register two separate tenants
    reg_a = client.post("/api/auth/register", json={"username": "alice", "password": "alicepassword", "training_consent": True})
    reg_b = client.post("/api/auth/register", json={"username": "bob", "password": "bobpassword", "training_consent": False})
    assert reg_a.status_code == 200
    assert reg_b.status_code == 200
    hdr_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}
    hdr_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}

    # Same fact key/phrase stored independently per tenant without leaking
    chat_a = client.post("/api/chat", json={"message": "my name is Alice and I'm building a chess platform"}, headers=hdr_a)
    chat_b = client.post("/api/chat", json={"message": "my name is Bob and I'm building a recipe app"}, headers=hdr_b)
    assert chat_a.status_code == 200 and chat_b.status_code == 200
    sid_a = chat_a.json()["session_id"]
    sid_b = chat_b.json()["session_id"]

    # Trace spans emitted in turn response
    trace = chat_a.json()["trace"]
    assert trace is not None
    span_names = [s["span"] for s in trace["spans"]]
    for expected_span in ["safety_gate.input", "classifier.analyze", "memory.recall_and_extract", "pad.step_and_occ", "llm.generate", "evaluator.score"]:
        assert expected_span in span_names

    # Alice sees only Alice's sessions & memories; Bob sees only Bob's
    assert client.get(f"/api/sessions/{sid_b}", headers=hdr_a).status_code == 404
    assert client.get(f"/api/sessions/{sid_a}", headers=hdr_b).status_code == 404

    mem_a = [m["summary"] for m in client.get("/api/memories", headers=hdr_a).json()["memories"]]
    mem_b = [m["summary"] for m in client.get("/api/memories", headers=hdr_b).json()["memories"]]
    assert any("Alice" in m for m in mem_a) and not any("Bob" in m for m in mem_a)
    assert any("Bob" in m for m in mem_b) and not any("Alice" in m for m in mem_b)

    # Consent-governed export only includes consented users (Alice yes, Bob no)
    consented_sft = store.export_all_jsonl(fmt="sft", only_golden=False, respect_consent=True)
    assert "Alice" in consented_sft
    assert "Bob" not in consented_sft

    # Toggle consent off & check /api/auth/me
    c_upd = client.patch("/api/privacy/consent", json={"training_consent": False}, headers=hdr_a)
    assert c_upd.status_code == 200 and c_upd.json()["user"]["training_consent"] is False

    # GDPR portability export & one-click delete all data for Bob
    exp_b = client.get("/api/privacy/export", headers=hdr_b)
    assert exp_b.status_code == 200 and exp_b.json()["total_sessions"] == 1
    del_b = client.delete("/api/privacy/user-data?delete_account=true", headers=hdr_b)
    assert del_b.status_code == 200
    assert del_b.json()["deleted_sessions"] == 1
    assert del_b.json()["deleted_memories"] >= 1
    assert del_b.json()["deleted_account"] is True
    # Alice's data remains untouched after Bob's erasure
    assert client.get("/api/memories", headers=hdr_a).json()["memories"]


def test_wave3_prometheus_metrics_and_require_auth_enforcement(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "wave3_metrics.db"
    store = SessionStore(db_path=db_file)
    episodic = EpisodicMemoryStore(db_path=db_file)
    pipeline = AffectivePipeline(store=store, episodic=episodic)
    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_episodic_store", lambda: episodic)
    monkeypatch.setattr(routes, "get_pipeline", lambda: pipeline)

    client = TestClient(app)
    r_chat = client.post("/api/chat", json={"message": "hey there"})
    assert r_chat.status_code == 200

    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "text/plain" in prom.headers["content-type"]
    body = prom.text
    assert "aura_requests_total" in body
    assert "aura_request_latency_seconds_bucket" in body
    assert "aura_llm_retries_total" in body
    assert "aura_circuit_breaker_open" in body
    assert "aura_stage_duration_ms_avg" in body

    # Ready endpoint reports storage & cache backends
    ready = client.get("/api/ready")
    assert ready.status_code == 200
    assert ready.json()["storage_backend"] == "sqlite"
    assert ready.json()["cache_backend"] == "memory"

    # AURA_REQUIRE_AUTH rejects unauthenticated requests cleanly
    monkeypatch.setenv("AURA_REQUIRE_AUTH", "true")
    unauth = client.get("/api/sessions")
    assert unauth.status_code == 401
