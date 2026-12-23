# Future Upgrades & Scaling Roadmap (`upgrade.md`)

**Aura** already has a complete **v0.9** Affective Middleware architecture (Time-Decay PAD + OCC Appraisal + Dual Affect + Independent Safety Gate + Normalized Episodic Memory + OpenAI `/v1` Proxy + 22-Case Evaluation Benchmark + QLoRA/DPO Training Pipeline).

This document details **every high-value next upgrade** we can build to take Aura from an industry-ready middleware platform into a full-scale **native emotional AI product**.

---

## Wave 1: Deeper Intelligence, Streaming Calibration & Semantic Embeddings *(Implemented in v1.0-wave1)*
*Highest ROI next upgrades to the core middleware engine — now implemented!*

### 1.1 Local Dense Vector Embeddings for Memory Retrieval ✅
- Implemented in `src/memory/embeddings.py` & `src/memory/episodic.py` (128-dim semantic concept+subword dense vectors stored as `float32 BLOB` in SQLite, with optional `sentence-transformers` `local_files_only` backend).

### 1.2 Sliding-Window Streaming Sanitizer Buffer ✅
- Implemented in `src/engine/streaming_sanitizer.py` & `AffectivePipeline.stream_turn()` to strip robotic lead-ins, banned corporate emojis, and duplicate emoji clusters mid-stream.

### 1.3 LLM-as-a-Judge Behavioral Evaluation Rubric ✅
- Implemented in `src/engine/judge.py`, `POST /api/judge`, `POST /api/compare/vote`, `GET /api/compare/stats`, and blind A/B voting inside `frontend/`.

### 1.4 Multilingual Affect & Code-Switching Support ✅
- Implemented in `src/engine/classifier.py`, `src/engine/prompt_builder.py`, and `src/llm/smart_responder.py` supporting Hinglish, Spanish, and French code-switching.

---

## Wave 2: Phase-2 Native Affective Model Training *(Implemented in v1.1-wave2)*
*Turning the middleware data flywheel into Aura's own proprietary weights — infrastructure & gating complete.*

### 2.1 Large-Scale Synthetic + Teacher Distillation Pipeline ✅
- Implemented in `src/training/distill_teacher.py` (`build_prompt_pool`, `load_prompts_from_jsonl`, `run_distillation`) & `POST /api/training/distill`: simulates multi-turn PAD+OCC+Safety trajectories, filters via both `AffectiveEvaluator` and `AffectiveJudge`, merges live user-consented golden turns, enforces zero PII/leakage, and outputs curated `train/val` SFT+DPO JSONL splits with SHA256 `distillation_manifest.json`.

### 2.2 Multi-Turn PAD-Conditioned LoRA Fine-Tuning & Serving Bundle Export ✅
- Upgraded `src/training/train_qlora_dpo.py` with `format_multiturn_sft_messages`, chained `--stage all` (`SFT -> merge -> DPO`), CPU `--dry-run` pre-flight validation (`prepare_training_plan`), `training_manifest.json`, Ollama `Modelfile`, vLLM `<200ms` OpenAI-compatible serving config (`write_vllm_serving_config`), and `llama.cpp` `Q4_K_M` GGUF quantization script (`write_gguf_export_script`).

### 2.3 Automated Benchmark-Gated Model Promotion ✅
- Implemented in `src/training/release_gate.py` (`ModelReleaseGate`, `evaluate_live_release_gate`) & `POST /api/training/release-gate`: blocks promotion (`exit 1` / `status: BLOCKED`) unless candidate achieves `100%` crisis/boundary safety, beats the unsteered base model on naturalness + benchmark score, and preserves response integrity against Phase-1 middleware, writing `release_manifest.json` only on approval.

---

## Wave 3: Multi-Tenant Production Scale & Enterprise Governance *(Implemented in v1.2-wave3)*
*Scaling from single-node SQLite to multi-user cloud deployment.*

### 3.1 PostgreSQL + `pgvector` + Redis Session Store ✅
- Implemented `CacheBackend` (`InMemoryCacheBackend` default + `RedisCacheBackend` via `AURA_REDIS_URL`) and `PostgresPgVectorStore` DDL/HNSW cosine-distance query adapter in `src/memory/backend.py`, wired into `SecurityAndRateLimitMiddleware` (`src/api/security.py`), `AffectivePipeline.cache`, and `/api/ready`.

### 3.2 User Accounts, JWT Auth & Per-User Memory Isolation / Privacy Governance ✅
- Implemented PBKDF2-SHA256 salted password hashing + HMAC-SHA256 JWT tokens in `src/api/auth.py` (`AURA_JWT_SECRET`, `AURA_REQUIRE_AUTH`), `users` table + strict `user_id` scoping across sessions and `(user_id, summary)` episodic memory namespaces, plus `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `PATCH /api/privacy/consent`, `GET /api/privacy/export`, and `DELETE /api/privacy/user-data`.

### 3.3 Prometheus Metrics & OpenTelemetry-Compatible Span Tracing ✅
- Exposed `GET /metrics` in Prometheus `0.0.4` exposition format (`aura_requests_total`, `aura_request_latency_seconds` histogram, `aura_llm_retries_total`, `aura_circuit_breaker_open`, `aura_safety_triggers_total`, `aura_stage_duration_ms_avg`) and added `TraceCollector` stage spans (`safety_gate.input` -> `classifier.analyze` -> `memory.recall_and_extract` -> `pad.step_and_occ` -> `prompt.compile` -> `llm.generate` -> `safety_gate.output` -> `sanitizer.calibrate` -> `evaluator.score`) in `src/observability/telemetry.py`.

---

## Wave 4: Multimodal Voice, Ecosystem Plugins & SDK Distribution *(Implemented in v1.3-wave4)*
*Expanding Aura across every place users talk.*

### 4.1 Expressive Neural Voice Pipeline (Real-Time Audio) ✅
- Implemented `src/engine/voice.py` (`compile_voice_prosody`, `VoicePipelineService`, SSML generation, clause segmentation, ElevenLabs/Cartesia/OpenAI TTS & Whisper STT adapters), `POST /api/voice/prosody`, `POST /api/voice/turn`, `WS /api/ws/voice/{session_id}`, and clause-paused Web Speech modulation in `frontend/app.js`.

### 4.2 Messaging & Workspace Integrations + Extension v2 + Publishable SDKs ✅
- Implemented shared-pipeline **Discord** (`src/integrations/discord_bot.py` & `POST /api/integrations/discord/interactions`), **Slack Events** (`src/integrations/slack_whatsapp.py` & `POST /api/integrations/slack/events` with HMAC-SHA256 verification), and **WhatsApp Cloud API** (`GET/POST /api/integrations/whatsapp/webhook`) adapters.
- Upgraded **Chrome Extension v2** (`extension/manifest.json` v0.4.0, `extension/content.js`, `extension/popup.html`, `extension/popup.js`) with persistent WebSocket connection (`/api/ws/{session_id}`), live inline PAD mood badge, and opt-in `MutationObserver` auto-humanization.
- Packaged publishable SDKs: PyPI-ready `aura-affective` (`sdk/python/pyproject.toml`, `sdk/python/aura_affective/`, `sdk/python/aura_client.py`) and npm-ready `@aura-ai/client` (`sdk/js/package.json`, `sdk/js/index.d.ts`, `sdk/js/auraClient.mjs`).

---

## Suggested Execution Order
1. **Next Sprint:** Wave 1.1 (Dense Vector Memory) + Wave 1.2 (Streaming Sanitizer Buffer) + Wave 1.3 (LLM-Judge Rubric).
2. **Following Sprint:** Wave 2.1 + 2.2 (Distill 10k–50k dataset and train **Aura Native v1.0** on `Qwen 2.5 14B`).
3. **Production Launch Sprint:** Wave 3.1 + 3.2 (PostgreSQL/pgvector + multi-user auth + consent governance).
