# Future Upgrades & Scaling Roadmap (`upgrade.md`)

**Aura (`v1.3`)** has completed **Waves 1–4** on top of its core Affective Middleware engine (Time-Decay PAD + 22 OCC Emotions + Dual Affect + Independent Safety Gate + OpenAI `/v1` Proxy + 22-Case Benchmark + QLoRA/DPO Pipeline).

---

## Completed Foundation (Waves 1–4 ✅)

- **Wave 1 (`v1.0-wave1`) — Core Engine Intelligence & Calibration:**
  - 128-dim local dense vector embeddings stored as `float32 BLOB` in SQLite (`src/memory/embeddings.py`, `src/memory/episodic.py`) with optional local `sentence-transformers`.
  - Real-time word-boundary `StreamingSanitizerBuffer` (`src/engine/streaming_sanitizer.py`) filtering robotic phrases and corporate/duplicate emojis inside SSE streams.
  - Behavioral Judge (`1.0–5.0` rubric in `src/engine/judge.py`) + Blind A/B voting (`/api/judge`, `/api/compare/vote`, `/api/compare/stats`) + multilingual code-switching (`en`, `hinglish`, `es`, `fr`).
- **Wave 2 (`v1.1-wave2`) — Phase-2 Training Flywheel & Promotion Gating:**
  - Teacher distillation & provenance curation (`src/training/distill_teacher.py`, `POST /api/training/distill`) combining `AffectiveEvaluator` + `AffectiveJudge` gating, consented golden turns, and leak-free SFT/DPO splits.
  - Multi-turn PAD-conditioned training plan, chained `--stage all` (`SFT -> merge -> DPO`), CPU `--dry-run`, vLLM config (`vllm_serve.json`), Ollama `Modelfile`, and `llama.cpp` GGUF export (`src/training/train_qlora_dpo.py`).
  - Automated benchmark-gated release blocker (`src/training/release_gate.py`, `POST /api/training/release-gate`) enforcing 100% safety and naturalness/benchmark lift before promotion.
- **Wave 3 (`v1.2-wave3`) — Multi-Tenant Scale, Auth & Observability:**
  - `CacheBackend` (`InMemoryCacheBackend` + `RedisCacheBackend`) & `PostgresPgVectorStore` schema/HNSW recall adapter (`src/memory/backend.py`).
  - PBKDF2-SHA256 + HMAC-SHA256 JWT accounts (`src/api/auth.py`), strict `user_id` isolation across sessions/memories/`/v1`, opt-in training consent, and GDPR portability export / one-click erase (`/api/privacy/*`).
  - Prometheus `GET /metrics` (`src/observability/telemetry.py`) + 9-stage `TraceCollector` pipeline spans.
- **Wave 4 (`v1.3-wave4`) — Multimodal Voice, Messaging & Publishable SDKs:**
  - Expressive Voice Pipeline (`src/engine/voice.py`, `/api/voice/*`, `WS /api/ws/voice/{session_id}`) with PAD+emoji SSML, ElevenLabs/Cartesia/OpenAI TTS & Whisper STT adapters.
  - Discord, Slack (HMAC-verified), and WhatsApp Cloud API adapters (`src/integrations/`), Chrome Extension v2 (`extension/` v0.4.0 with WebSocket mood badge + `MutationObserver` auto-humanize), and PyPI/npm packaged SDKs (`aura-affective`, `@aura-ai/client`).

---

## Next Planned Upgrades (Waves 5–8)

### Wave 5: Live PostgreSQL Runtime Switchover & Semantic Contradiction Engine
*Eliminate remaining single-node persistence limits and elevate long-term memory accuracy.*

#### 5.1 Unified Active `StorageBackend` Execution (`SQLite` ↔ `PostgreSQL + pgvector`)
- **Current state:** `PostgresPgVectorStore` in `src/memory/backend.py` provides the PostgreSQL DDL, HNSW index, and `pgvector` recall SQL, while live `SessionStore` and `EpisodicMemoryStore` queries still execute against SQLite.
- **Upgrade:** Refactor `SessionStore` and `EpisodicMemoryStore` behind an async/sync `StorageBackend` repository layer so setting `AURA_STORAGE_BACKEND=postgres` executes all CRUD, optimistic session locking, user auth, and `<=>` `pgvector` similarity queries directly against PostgreSQL in multi-replica deployments.

#### 5.2 Background Memory Consolidation & Contradiction Resolution
- **Current state:** Conflicting facts with matching `fact_key` supersede automatically (e.g., `tech:backend`), while non-keyed facts rely on character 3-gram deduplication (`>= 0.88`).
- **Upgrade:** Add an asynchronous consolidation job that detects semantic contradictions across free-form memories (e.g., *"moved from Mumbai to Bengaluru"*, *"switched from night shift to mornings"*), archives superseded statements with timestamps instead of keeping stale contradictions, and summarizes clusters of aging episodic events before TTL expiry.

#### 5.3 Pre-Bundled Dense Bi-Encoder + Cross-Encoder Reranker
- **Current state:** Zero-dependency 128-dim semantic concept projection with optional offline `sentence-transformers`.
- **Upgrade:** Add a two-stage local retrieval mode (`BAAI/bge-small-en-v1.5` bi-encoder candidate retrieval + lightweight cross-encoder reranker) plus a `scripts/download_embeddings.py` warm-cache helper and retrieval precision@k evaluation cases in `src/engine/benchmark.py`.

---

### Wave 6: Native Model Training Execution & Full-Duplex Streaming Audio
*Execute Direction 2 model weights end-to-end and upgrade voice from turn-based to real-time duplex.*

#### 6.1 Large-Scale Teacher Distillation & Aura Native `v1.0` Weight Training
- **Current state:** Distillation, dry-run validation, vLLM/GGUF export, and `ModelReleaseGate` are implemented and verified; GPU QLoRA/DPO training has not yet been executed on a large curated dataset.
- **Upgrade:** Run `src/training/distill_teacher.py` with frontier teachers across **10,000–50,000 SFT + 10,000 DPO** multi-turn affective dialogues, execute `src/training/train_qlora_dpo.py --stage all --merge-adapter` on `Qwen/Qwen2.5-14B-Instruct`, quantize `Q4_K_M` GGUF / AWQ, serve over vLLM (`<200ms` TTFT), and validate against a **300-scenario human-preference benchmark** through `release_gate.py`.

#### 6.2 Full-Duplex WebRTC / Binary WebSocket Voice with Barge-In VAD
- **Current state:** `POST /api/voice/turn` and `WS /api/ws/voice/{session_id}` operate on whole-turn transcripts or single audio blobs.
- **Upgrade:** Add streaming PCM/Opus binary frames on `WS /api/ws/voice/{session_id}` with energy/Silero **Voice Activity Detection (VAD)**, mid-sentence **user barge-in cancellation** (halting TTS playback + updating `Stimulus` interruption affect), local streaming `faster-whisper`, and chunked ElevenLabs/Cartesia WebSocket audio output.

---

### Wave 7: Multimodal Vision, Proactive Companion Loops & Team Workspaces
*Make Aura visually aware and proactively helpful across group workspaces.*

#### 7.1 Affect-Calibrated Multimodal Vision & Screenshot Understanding
- **Current state:** Chat & `/v1/chat/completions` accept text messages (`OpenAIMessage.content: str`).
- **Upgrade:** Support multimodal image/screenshot inputs (`image_url` / uploaded PNG/JPEG) with visual affect cues—reacting with celebratory hype to achievement screenshots, empathetic calm to stressful error/rejection screenshots, and zero-emoji crisp debugging for terminal/stack-trace screenshots.

#### 7.2 Proactive Mood Check-Ins & Milestone Follow-Ups
- **Current state:** Aura reacts only when the user sends a message.
- **Upgrade:** Build an opt-in scheduled follow-up worker that surfaces time-sensitive episodic events stored in memory (*"big presentation tomorrow"*, *"interview on Friday"*) and triggers gentle, timezone-aware check-ins via Telegram, Discord, Slack, or WhatsApp—governed by per-user quiet hours and anti-dependency frequency limits.

#### 7.3 Workspace & Channel-Scoped Shared Memory (Discord / Slack)
- **Current state:** Bots map channel+user pairs (`dc_<channel>_<user>`, `slack_<channel>_<user>`) onto isolated sessions.
- **Upgrade:** Separate **private per-user semantic memory** (personal tone/preferences) from **shared guild/channel episodic context** (ongoing team sprint/project context) with explicit `/forget-channel` and admin retention controls.

---

### Wave 8: Enterprise Security Hardening, CI Load Verification & Package Publishing
*Turn the repository into a hardened, observable, one-command cloud & developer distribution.*

#### 8.1 Expanded CI Pipeline (Lint, Typecheck, JS Check, Browser E2E & Load Testing)
- **Current state:** `.github/workflows/ci.yml` runs `pytest -v` and `python -m src.engine.benchmark`.
- **Upgrade:** Add `ruff check`, `mypy` static type checks, `node --check` over `frontend/` + `extension/` + `sdk/js/`, Playwright frontend smoke tests, `pip-audit` dependency vulnerability scans, and a `locust` benchmark (`100+` concurrent SSE streams verifying p95 latency and zero SQLite lock contention).

#### 8.2 Envelope-Encrypted Provider Key Vault & JWT Refresh/Revocation
- **Current state:** Clients pass provider API keys per request or rely on `.env`, and JWTs are stateless (`AURA_JWT_TTL_SECONDS`).
- **Upgrade:** Add user-scoped **Fernet/AES-GCM encrypted provider key storage**, short-lived access tokens + `/api/auth/refresh` + `/api/auth/logout` token revocation lists backed by Redis `CacheBackend`, and brute-force login lockout protection.

#### 8.3 Public Distribution (PyPI, npm, Chrome Web Store & Helm/Grafana)
- **Current state:** Packaging metadata lives in `sdk/python/pyproject.toml`, `sdk/js/package.json`, `extension/manifest.json`, and `Dockerfile`.
- **Upgrade:** Automate tagged release workflows to publish `aura-affective` on PyPI and `@aura-ai/client` on npm, add automated extension zipping for Chrome Web Store submission, and include `deploy/helm/` Kubernetes manifests alongside a pre-built Grafana JSON dashboard consuming `GET /metrics`.
