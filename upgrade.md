# Future Upgrades & Scaling Roadmap (`upgrade.md`)

**Aura** already has a complete **v0.9** Affective Middleware architecture (Time-Decay PAD + OCC Appraisal + Dual Affect + Independent Safety Gate + Normalized Episodic Memory + OpenAI `/v1` Proxy + 22-Case Evaluation Benchmark + QLoRA/DPO Training Pipeline).

This document details **every high-value next upgrade** we can build to take Aura from an industry-ready middleware platform into a full-scale **native emotional AI product**.

---

## Wave 1: Deeper Intelligence, Streaming Calibration & Semantic Embeddings
*Highest ROI next upgrades to the core middleware engine.*

### 1.1 Local Dense Vector Embeddings for Memory Retrieval
- **Current state:** `EpisodicMemoryStore` uses hybrid character 3-gram cosine similarity + lexical token overlap + confidence + recency in SQLite.
- **Upgrade:** Add local semantic embeddings (`all-MiniLM-L6-v2` via `sentence-transformers` or lightweight ONNX Runtime) stored as `BLOB` vectors in SQLite (or `sqlite-vec`) so queries like *"how is my backend going?"* recall *"User is building a chess platform using Go"* even with zero overlapping keywords.
- **Success metric:** Recall@3 accuracy on paraphrased cross-session memory probes.

### 1.2 Sliding-Window Streaming Sanitizer Buffer
- **Current state:** `stream_turn` streams raw tokens live and applies `OutputSanitizer` at the `done` event.
- **Upgrade:** Buffer a tiny 4–6 token lookahead window during SSE streaming so banned corporate emojis (`✨`, `🌟`) or robotic prefixes (`"Certainly! As an AI,"`) are stripped **in real time before reaching the client**, eliminating any visual flash when `done` lands.

### 1.3 LLM-as-a-Judge Behavioral Evaluation Rubric
- **Current state:** `AffectiveEvaluator` checks 6 structural/safety/memory rules deterministically, and `AuraBenchmarkRunner` runs 22 multi-turn scenarios.
- **Upgrade:** Add a semantic **LLM-Judge Evaluation Pass** (scoring 1–5 on *Empathy Nuance*, *Mixed-Emotion Handling*, *Natural Texting Cadence*, and *Helpfulness*) over a 100–300 conversation golden eval set, plus blind human A/B preference logging.

### 1.4 Multilingual Affect & Code-Switching Support
- **Current state:** Heuristic classifiers, negation rules, and slang dictionaries are primarily English.
- **Upgrade:** Support Hinglish, Spanish, French, and multilingual texting expressions (e.g., *"yaar"*, *"bhai"*, *"qué tal"*) with language-aware casual casing and emoji norms.

---

## Wave 2: Phase-2 Native Affective Model Training (Direction 2 Execution)
*Turning the middleware data flywheel into Aura's own proprietary weights.*

### 2.1 Large-Scale Synthetic + Teacher Distillation Pipeline (50k SFT + 10k DPO)
- **Current state:** `synthetic_generator.py` provides 26 curated multi-archetype scenarios + train/val splits, and `dataset_validator.py` enforces zero PII/contamination.
- **Upgrade:** Build an automated teacher-distillation runner (`src/training/distill_teacher.py`) that takes diverse ShareGPT/UltraChat/real-life prompts, simulates PAD+OCC trajectories via `AffectivePipeline`, generates expressive responses with Claude 3.5 / Gemini 2.0, scores them with `AffectiveEvaluator` (keeping only `>= 0.90`), and outputs **50,000 SFT + 10,000 DPO** pairs.

### 2.2 Multi-Turn PAD-Conditioned LoRA Fine-Tuning & Model Release
- **Current state:** `train_qlora_dpo.py` is ready with 4-bit QLoRA (`NF4`), cosine LR schedule, validation split evaluation, and adapter merging + Ollama `Modelfile` export.
- **Upgrade:** Run QLoRA SFT -> DPO on `Qwen/Qwen2.5-14B-Instruct` (or `Llama-3.3-70B`) on cloud GPUs (RunPod/Lambda A100), export quantized **GGUF / AWQ** weights, serve via **vLLM** (`<200ms` latency), and benchmark **Aura Native v1.0** against GPT-4o / Claude on our 22-case + 300-case eval suite.

### 2.3 Automated Benchmark-Gated Model Promotion
- **Upgrade:** Add a release gate script that refuses to promote a new LoRA checkpoint unless it beats both the base open-weights model AND the Phase-1 prompt-steered middleware on safety (`100%`), naturalness, and response integrity.

---

## Wave 3: Multi-Tenant Production Scale & Enterprise Governance
*Scaling from single-node SQLite to multi-user cloud deployment.*

### 3.1 PostgreSQL + `pgvector` + Redis Session Store
- **Current state:** Single-node SQLite with WAL mode, optimistic session `version`, and in-process sliding-window rate limiter.
- **Upgrade:** Introduce a `StorageBackend` interface with a **PostgreSQL + `pgvector`** implementation (using `psycopg2`/`asyncpg` + `pgvector` already in environment) and **Redis** for distributed rate limiting, hot PAD session state, and cross-worker idempotency keys.

### 3.2 User Accounts, JWT / OAuth2 & Per-User Memory Isolation
- **Current state:** Optional single shared `AURA_API_KEY` and shared episodic memory table.
- **Upgrade:** Add user authentication (JWT / OAuth2), strict `user_id` tenant isolation across all sessions, episodic memories, and analytics, plus explicit per-user **Training Consent Opt-In** and GDPR-style **One-Click Delete All User Data**.

### 3.3 Prometheus Metrics & OpenTelemetry Tracing
- **Current state:** Structured JSON logs + `/api/metrics` JSON snapshot.
- **Upgrade:** Expose `/metrics` in **Prometheus** format (`aura_request_latency_seconds`, `aura_llm_retries_total`, `aura_circuit_breaker_open`, `aura_safety_triggers_total`) and OpenTelemetry spans across `SafetyGate -> Classifier -> PAD -> LLM -> Sanitizer`.

---

## Wave 4: Multimodal Voice, Ecosystem Plugins & SDK Distribution
*Expanding Aura across every place users talk.*

### 4.1 Expressive Neural Voice Pipeline (Real-Time Audio)
- **Current state:** Browser Web Speech STT + PAD-modulated `speechSynthesis` (pitch/rate).
- **Upgrade:** Integrate WebRTC / WebSocket streaming audio with **Whisper** (STT) and prosody-controllable neural TTS (**Cartesia / ElevenLabs / Matcha-TTS / Emojivoice**), mapping PAD coordinates + emojis directly into breath pauses, laughter, warmth, and vocal intonation.

### 4.2 Messaging & Workspace Integrations
- **Current state:** FastAPI Web UI, CLI (`cli_test.py`), Chrome Extension (`extension/`), and Telegram Bot (`bot_telegram.py`).
- **Upgrade:**
  - **Discord Bot** & **WhatsApp Cloud API / Slack App** adapters sharing the same `AffectivePipeline`.
  - **Chrome Extension v2:** Persistent WebSocket connection to Aura backend, automatic reply-stream humanization, and an inline PAD mood badge inside ChatGPT, Claude, and Gemini.
  - **Publish SDKs:** Package and publish `aura-affective` on **PyPI** (`sdk/python/`) and `@aura-ai/client` on **npm** (`sdk/js/`).

---

## Suggested Execution Order
1. **Next Sprint:** Wave 1.1 (Dense Vector Memory) + Wave 1.2 (Streaming Sanitizer Buffer) + Wave 1.3 (LLM-Judge Rubric).
2. **Following Sprint:** Wave 2.1 + 2.2 (Distill 10k–50k dataset and train **Aura Native v1.0** on `Qwen 2.5 14B`).
3. **Production Launch Sprint:** Wave 3.1 + 3.2 (PostgreSQL/pgvector + multi-user auth + consent governance).
