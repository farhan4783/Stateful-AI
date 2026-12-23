# Project AffectiveAI (Aura) — Detailed Build & Progress Log (`detail.md`)

This document records everything designed, implemented, upgraded, and verified across **Project AffectiveAI (`Aura`)** from initial architecture planning through **v1.0-wave1 (Wave 1: Dense Vector Memory, Streaming Sanitizer Buffer, Behavioral Judge & Multilingual Affect)**.

---

## 1. Core Idea & Two-Direction Strategy

Modern LLMs (ChatGPT, Claude, Gemini) suffer from an **"Assistant Monotone"** — they are emotionally stateless, overly formal, and spam corporate emojis (`✨`, `🌟`, `🎉`).  
We architected a two-direction roadmap documented in `implementation_plan.md`:

1. **Direction 1 — Affective Middleware / Plugin Engine (Built & Active):**
   Sits on top of any LLM (Google Gemini, OpenAI, Anthropic Claude, Ollama, or built-in offline engine), tracks persistent emotions across turns, steers tone/emojis dynamically, and sanitizes outputs.
2. **Direction 2 — Native Affective Model & Flywheel (Data & Training Ready):**
   Harvests golden SFT & DPO preference datasets from Direction 1 interactions and provides QLoRA SFT + DPO fine-tuning scripts for open-weights models (`Qwen 2.5` / `Llama 3.3`).

---

## 2. Complete Architecture & Implemented Modules

### 2.1 Configuration (`config/`)
- **`config/emotion_profiles.yaml`**:
  - Baseline PAD vector (`pleasure=0.30`, `arousal=-0.15`, `dominance=0.10`, `rapport=0.25`).
  - Physics constants (`reactivity_alpha=0.55`, `decay_lambda=0.18`, rapport gain/loss).
  - 5 Mood Archetypes with PAD targets, aura colors, pacing rules, and reaction emojis:
    - `chill` (*Chill / Grounded*)
    - `hyped` (*Hyped / Celebratory*)
    - `playful` (*Playful / Sassy Banter*)
    - `empathetic` (*Empathetic Comfort*)
    - `guarded` (*Guarded / Hurt*)
  - 3 Rapport Tiers (`acquaintance`, `casual_friend`, `confidant`).
  - 4 Persona Presets (`balanced`, `hype_coach`, `night_listener`, `witty_techie`).
- **`config/emoji_rules.yaml`**:
  - Banned corporate fluff emojis (`✨`, `🌟`, `🎉`, `🤖`, `💡`, `🎯`), hyped-mode overrides (`🚀`), density caps (casual vs serious vs guarded), robotic phrase stripping list, and crisis helpline template.

### 2.2 Core Affective Engine (`src/engine/`)
- **`src/engine/state_machine.py`**:
  - Continuous 3D PAD state vector (`PADVector`) with inertia and exponential decay toward baseline:
    $$\mathbf{S}_{t} = (1 - \lambda) \cdot (\mathbf{S}_{t-1} + \alpha \cdot \Delta\mathbf{E}_{\text{stimulus}}) + \lambda \cdot \mathbf{S}_{\text{base}}$$
  - Dynamic preset/slider overrides (`alpha_override`, `decay_override`), Euclidean archetype matching, rapport accumulator (`0.0–1.0`), and crisis safety override.
- **`src/engine/occ_appraisal.py`**:
  - OCC Cognitive Appraisal Layer (`OCCAppraiser`) mapping events, agent actions, and objects to discrete emotional labels (*Happy-for / Joy*, *Pity / Solidarity*, *Reproach / Irritation*, *Gratitude / Pride*, *Amusement / Playful Wit*, *Focused Interest*, *Relief*, *Compassion / Care*).
- **`src/engine/classifier.py`**:
  - `StimulusClassifier` detecting `crisis`, `hostile`, `venting`, `hype`, `serious`, `banter`, `praise`, and `casual` (including casual questions).
  - Supports both instant heuristic classification and optional LLM JSON micro-classification (`ENABLE_LLM_CLASSIFIER=true`).
- **`src/engine/prompt_builder.py`**:
  - `PromptBuilder` compiling PAD coordinates, OCC appraisal, rapport tier, recalled episodic memories, answer-first substance directives, few-shot style anchors, and emoji syntax rules into a dynamic system prompt.
- **`src/engine/sanitizer.py`**:
  - `OutputSanitizer` enforcing:
    - Chained robotic phrase stripping (`"Certainly!"`, `"As an AI,"`, etc.).
    - Emoji cluster deduplication (`😂😂😂` $\rightarrow$ `😂`), corporate emoji removal, and variation-selector (`\uFE0F`) cleanup.
    - Context-aware emoji budgets (0 for serious/technical/crisis, 0–1 for guarded, 1–3 for casual depending on intensity).
    - Natural low-arousal casing modulation (`_soften_casual_casing`) that preserves proper nouns and acronyms.
    - Human double-texting splitter (`split_double_text`) for multi-bubble texting rhythm.
- **`src/engine/evaluator.py`**:
  - `AffectiveEvaluator` scoring responses (`0.0–1.0`) across 5 checks: `no_robotic_filler`, `no_corporate_emojis`, `emoji_density`, `pacing_brevity`, and `crisis_safety`.
- **`src/engine/pipeline.py`**:
  - `AffectivePipeline` orchestrating `prepare_turn` $\rightarrow$ `LLM` $\rightarrow$ `_finalize_turn` (with atomic SQLite turn persistence), SSE `stream_turn`, and A/B `compare_turn`.

### 2.3 LLM Adapters & Smart Answer Engine (`src/llm/`)
- **`src/llm/client.py`**:
  - Unified async adapter (`UnifiedLLMClient`) supporting **Google Gemini**, **OpenAI**, **Anthropic Claude**, **Ollama**, and **Built-in Smart Mode** — including native SSE streaming (`stream_generate`) for all providers.
  - Normalizes message role alternation (`_normalize_alternation`) for Gemini and Anthropic so consecutive same-role messages never trigger HTTP 400 errors.
- **`src/llm/smart_responder.py`**:
  - Upgraded built-in responder (`generate_smart_demo_reply`) that actually answers questions when running offline without API keys:
    - Safe AST-based math & percentage solver (`try_math_answer`).
    - Knowledge answers for common coding/science/lifestyle/productivity questions (`asyncio`, `TCP/UDP`, `SQL indexing`, `Python decorators`, `Docker`, food/movie/focus/sleep advice, jokes).
    - Decision helper (`should I X or Y`), memory introduction & recall, non-repeating conversational responses, and mood/preset alignment.

### 2.4 Memory & Phase-2 Training Flywheel (`src/memory/`, `src/training/`)
- **`src/memory/session_store.py`**:
  - SQLite persistence for sessions, turn histories, PAD trajectories, turn feedback (`golden` / `rejected`), platform analytics (`get_analytics`), and per-session or global SFT/DPO `.jsonl` export (`export_training_jsonl`, `export_dpo_jsonl`, `export_all_jsonl`).
- **`src/memory/episodic.py`**:
  - Cross-session `EpisodicMemoryStore` extracting user identity, projects, relationships, milestones, preferences, and major emotional events, ranked by lexical overlap + emotional weight + recency.
- **`src/training/synthetic_generator.py`**:
  - Generates seed `bootstrap_sft.jsonl` and `bootstrap_dpo.jsonl` pairs across all archetypes.
- **`src/training/train_qlora_dpo.py`**:
  - Ready-to-run Phase-2 QLoRA SFT and DPO fine-tuning script (`transformers`, `peft`, `trl`) for `Qwen/Qwen2.5-14B-Instruct` or `Llama 3.3`.

### 2.5 APIs, Web UI, CLI, Telegram Bot & Chrome Extension
- **FastAPI Backend (`src/api/main.py`, `src/api/routes.py`, `src/api/openai_compat.py`)**:
  - Core chat & streaming: `POST /api/chat`, `POST /api/chat/stream` (SSE), `WS /api/ws/{session_id}`.
  - Sessions & memory: `/api/sessions`, `/api/sessions/{id}/trajectory`, `/api/memories`, `/api/messages/{id}/feedback`.
  - Evaluation & flywheel: `POST /api/compare`, `POST /api/evaluate`, `GET /api/analytics`, `GET /api/sessions/{id}/export`, `GET /api/export/all`.
  - Browser plugin helpers: `POST /api/plugin/steer`, `POST /api/plugin/sanitize`.
  - Drop-in OpenAI-compatible proxy: `GET /v1/models`, `POST /v1/chat/completions` (JSON + SSE).
- **Mood Aura Web UI (`frontend/index.html`, `styles.css`, `app.js`)**:
  - Animated Mood Aura orb, live PAD bars + SVG trajectory chart, OCC badge, Persona Preset selector, Reactivity/Decay/Emoji sliders, Human Double-Texting toggle, Web Speech STT + PAD-modulated TTS Voice Mode, A/B Comparison modal, Episodic Memory manager, Golden/Reject DPO curation buttons, and Platform Analytics modal.
- **Terminal CLI (`cli_test.py`)**:
  - Rich interactive CLI with `--preset`, `--provider`, `--model`, live PAD+OCC telemetry table, `/export`, and `/dpo`.
- **Telegram Bot (`bot_telegram.py`)**:
  - Long-polling async bot supporting `/start`, `/preset`, `/mood`, double-texting, and persistent memory.
- **Chrome Extension (`extension/`)**:
  - Manifest V3 extension injecting **Aura Steer** and **Humanize Reply** controls onto `chatgpt.com`, `claude.ai`, and `gemini.google.com`.

---

## 3. Errors Found & Resolved During Audit

1. **Word-Boundary Misclassification Bug (`src/engine/classifier.py`):**
   - *Bug:* Substring checks caused `"fr"` in `BANTER_WORDS` to match `"from"`, `"friend"`, `"free"`, `"friday"`, and `"sad"` to match `"salad"`. Also `SERIOUS_TECH_WORDS` ran before `VENTING_TERMS`, misclassifying `"python is stressing me out"` as serious technical instead of venting.
   - *Fix:* Replaced substring matching with regex word-boundary matching (`\b...\b`) via `_contains_any_term()` and prioritized `venting` and `hype` ahead of technical keywords.
2. **Orphaned User Messages & API Role Alternation (`src/engine/pipeline.py`, `src/llm/client.py`):**
   - *Bug:* `prepare_turn` saved the `user` message before the LLM replied, leaving consecutive `user` messages if an API call failed or if `/api/plugin/steer` was called — which breaks Anthropic/Gemini strict role alternation.
   - *Fix:* Kept the pending `user` message in memory during `prepare_turn`, persisted both `user` and `assistant` turns atomically in `_finalize_turn`, added `_normalize_alternation()` for Gemini/Anthropic, and increased `max_tokens` / `maxOutputTokens` from `600` to `1200`.
3. **Chained Robotic Lead-In Stripping (`src/engine/sanitizer.py`):**
   - *Bug:* `"Certainly! As an AI, ..."` only stripped `"Certainly!"` because `"As an AI,"` appeared earlier in the loop.
   - *Fix:* Updated `_strip_robotic_phrases` to iterate until no leading robotic phrase remains, and restricted `_soften_casual_casing` to common conversational starters so proper names stay capitalized.
4. **UI Preset Sync & API Error Handling (`frontend/app.js`, `src/api/routes.py`, `src/api/openai_compat.py`):**
   - *Fix:* Synced `presetSelect` when loading existing sessions, wrapped `/api/compare` and `/v1/chat/completions` in clean error handlers, and added `SmartResponder` so Demo mode gives real, non-repetitive answers.

---

## 4. How to Run & Test

```powershell
# Run full test suite
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m pytest -v

# Start Web UI + API + OpenAI /v1 proxy
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m uvicorn src.api.main:app --reload --port 8000

# Start Interactive CLI
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" cli_test.py --preset balanced

# Generate Phase-2 Bootstrap Datasets
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m src.training.synthetic_generator

# Run Aura Evaluation Benchmark (14 curated scenarios vs unsteered baseline)
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m src.engine.benchmark
```

---

## 5. v0.4 Architecture Upgrades Completed

1. **Multi-Dimensional Emotion Understanding & Dual-State Separation (`src/engine/classifier.py`):**
   - Separated `UserAffectAnalysis` (`primary_emotion`, `secondary_emotion`, `valence`, `arousal`, `intensity`, `intent`, `context`, `needs`, `confidence`) from `AssistantExpressionTarget` (`mode`, `warmth`, `directness`, `energy`).
   - Added mixed-emotion detection (e.g., *exhaustion + relief_accomplishment*, *disappointment + pride*) and low-confidence handling for brief ambiguous inputs (`"ok"`).
2. **Time-Based Exponential PAD Decay, Intensity Weighting & Transition Explanations (`src/engine/state_machine.py`):**
   - Upgraded PAD transitions to use elapsed time $\Delta t$ (`exp(-k * dt) * (1 - lambda)`) plus intensity/confidence-weighted stimulus reactivity, and generated explainable `transition_explanation` logs on every turn.
3. **Independent Safety Gate (`src/engine/safety.py`):**
   - Decoupled crisis and anti-delusion/human-identity checks from persona settings, running pre-prompt input checks, mid-stream buffering on boundary checks, and post-generation output validation.
4. **Persona Studio, Communication Repair & Syntax-Aware Calibration (`src/engine/persona_repair.py`, `src/engine/sanitizer.py`):**
   - Added `PersonaStudioConfig` (`warmth`, `humor`, `expressiveness`, `directness`, `emoji_frequency`, `formality`, `tone_lock`, `memory_enabled`), automatic Communication Repair overrides (e.g., `"stop using emojis"`), and protected-span preservation for Markdown code blocks, inline code, URLs, and quotes.
5. **Memory Control & PII Governance (`src/memory/episodic.py`, `src/memory/privacy.py`, `src/memory/session_store.py`):**
   - Upgraded memory to hybrid character-3gram cosine + keyword retrieval with semantic vs episodic TTL types, near-duplicate consolidation, `PATCH /api/memories/{id}` editing, `POST /api/sessions/{id}/reset_relationship`, and automatic PII redaction (`redact_pii`, `contains_sensitive_secret`) on training exports.
6. **Curated Aura Evaluation Benchmark (`src/engine/benchmark.py`):**
   - Built `AuraBenchmarkRunner` covering 14 multi-turn & edge-case scenarios across emotional recognition, intensity calibration, time decay, memory recall, communication repair, tone lock, answer integrity, emoji appropriateness, and safety — exposed via CLI and `POST /api/benchmark/run`.

---

## 6. v0.5 Industry-Level Platform & v0.4 Refinements Completed

1. **4-Way Ablation Benchmark (`AuraBenchmarkRunner.run_ablation`, `POST /api/benchmark/ablation`):**
   - Measures component-by-component lift across `1_base_unsteered`, `2_prompt_only`, `3_prompt_plus_pad`, and `4_full_aura_with_safety_memory_calibration`.
2. **Structured Multi-Message Segmentation (`src/engine/sanitizer.py`):**
   - Added `sanitize_logical_bubbles()` supporting LLM structured `{"messages": [...]}` JSON arrays with per-bubble syntax-aware calibration.
3. **Resilient LLM Adapters (`src/llm/client.py`):**
   - Added exponential-backoff retries (`_with_retry`) on transient `429`/`5xx`/network timeouts and normalized `LLMProviderError` exceptions.
4. **API Security, Rate Limiting & Observability (`src/api/security.py`, `src/observability/telemetry.py`, `src/api/main.py`):**
   - Added optional `AURA_API_KEY` Bearer/header authentication, sliding-window per-IP rate limiting (`AURA_RATE_LIMIT_RPM`), `X-Request-ID` + `X-Process-Time-Ms` headers, structured JSON logging, and `GET /api/metrics`.
5. **Concurrent Session Safety, Idempotency & Data Governance (`src/memory/session_store.py`):**
   - Enabled SQLite WAL mode + `busy_timeout`, added session `version` optimistic tracking, `idempotency_key` response deduplication on `POST /api/chat`, and separated `response_quality` (`task_correctness`, `emotional_alignment`, `naturalness`, `safety`) metadata on dataset exports.
6. **Developer SDKs & Docker Deployment (`sdk/`, `Dockerfile`, `docker-compose.yml`):**
   - Built official Python (`AuraClient`, `AsyncAuraClient`) and JavaScript/ESM (`AuraClient` with SSE `chatStream`) SDKs plus production `Dockerfile` and `docker-compose.yml`.

---

## 7. v0.6 Context Accuracy & Depth Upgrades Completed

1. **Negation, Sarcasm & Multi-Turn Continuity (`src/engine/classifier.py`):**
   - Replaced raw keyword checks with negation-aware matching (`_find_non_negated_terms`) so `"not stressed"` or `"not exhausted"` accurately resolves to `relief_calm` instead of false-positive distress.
   - Added irony/sarcasm detection (`_detect_sarcasm`) catching positive words paired with negative events or eye-roll cues (`"great, another flat tire 🙄"`).
   - Added conversational turn continuity using `previous_state` and `recent_history` so multi-turn venting follow-ups stay emotionally aligned.
2. **Expanded OCC Cognitive Appraisal (`src/engine/occ_appraisal.py`):**
   - Added `appealingness` and `expectancy_confirmed` dimensions and distinct appraisal labels including `Satisfaction / Pity`, `Disappointment / Pity`, `Resentment / Pity`, `Relief`, `Gratitude / Admiration`, `Liking / Amusement`, and `Reproach / Anger`.
3. **Normalized Fact Memory & Superseding (`src/memory/episodic.py`):**
   - Replaced raw `"User mentioned: I'm..."` strings with clean normalized third-person facts (`"User's name is Alex"`, `"User is building a chess platform"`) and `fact_key`-based superseding so updates like `"switched from Python to Go for the backend"` replace outdated facts cleanly.
4. **Deeper SmartResponder & 20-Case Benchmark (`src/llm/smart_responder.py`, `src/engine/evaluator.py`, `src/engine/benchmark.py`):**
   - Added unit conversions (`°C ↔ °F`, `km ↔ miles`, `kg ↔ lbs`), deeper multi-turn follow-ups (`"explain more"`), expanded dev/career/life Q&A, natural memory formatting, `memory_naturalness` evaluator check, and expanded `AuraBenchmarkRunner` to **20 curated scenarios**.

---

## 8. v0.7 Production Hardening, Glassmorphic UI & `start.md`

1. **Shared HTTP Connection Pooling & Circuit Breaker (`src/llm/client.py`):**
   - Replaced per-request `httpx.AsyncClient()` instantiations with a shared connection-pooled client (`max_connections=100`, `max_keepalive_connections=20`) closed cleanly on shutdown.
   - Added `ProviderCircuitBreaker` (opens for 30s after 5 consecutive transient provider failures).
2. **FastAPI Lifespan, Readiness Probe & Security Headers (`src/api/main.py`, `src/api/routes.py`):**
   - Added `lifespan` startup validation (YAML config & SQLite readiness), automatic pruning of expired memories and stale idempotency cache entries (`purge_expired`, `cleanup_expired`), global JSON unhandled-exception fallback, `/api/ready` readiness probe, `?q=` session search, and HTTP security headers (`nosniff`, `SAMEORIGIN`, `Referrer-Policy`).
3. **Packaging & CI Pipeline (`pyproject.toml`, `.github/workflows/ci.yml`):**
   - Added standard `pyproject.toml` and GitHub Actions CI running `pytest -v` and the 20-case `src.engine.benchmark`.
4. **Glassmorphic Mood Aura UI (`frontend/`):**
   - Upgraded with ambient dynamic mood backdrop blobs, glassmorphic panels, animated typing indicator, safe inline/block code Markdown rendering, one-click Copy button, toast notifications, sidebar conversation search, responsive mobile HUD drawer, and 4-Way Ablation UI trigger.
5. **Onboarding Documentation (`start.md`):**
   - Created `start.md` explaining local venv, `.env`, Docker Compose, Web UI, CLI, Chrome extension, Telegram bot, SDKs, and troubleshooting.

---

## 9. v0.8 Correctness Fixes & Detailed Upgrades Completed

1. **Communication Repair Precedence Bug Fix (`src/engine/persona_repair.py`):**
   - Fixed substring collision where `"don't use emojis"` or `"don't be formal"` matched positive rules (`"use emojis"` / `"be formal"`). Switched emoji repair rules to word-boundary regexes checking negative directives first.
2. **Contrastive Clause Resolution & Prospect Emotions (`src/engine/classifier.py`, `src/engine/occ_appraisal.py`, `src/llm/smart_responder.py`):**
   - Added contrastive splitting (`but` / `however` / `though` / `yet`) so `"I failed my first test, but I'm actually feeling hopeful about next week!"` accurately resolves to `hope_optimism` (`secondary_emotion=setback_resilience`, OCC=`Hope`) rather than pure distress.
   - Added prospect-based `Fear / Apprehension` (`apprehension_worry` / `reassuring_grounded`) for worries/nervousness.
   - Expanded `AuraBenchmarkRunner` to **22 curated scenarios**.
3. **Safety-Aware Plugin Steering & Full `/api/evaluate` Detail (`src/api/routes.py`):**
   - Fixed `/api/plugin/steer` so crisis inputs emit `[SAFETY OVERRIDE]` with 0 emojis and `tone_lock` / `emoji_frequency=0` inputs emit `0 emojis` instead of hardcoded casual emoji instructions.
   - Upgraded `/api/evaluate` to return full `safety`, `user_affect`, `assistant_expression`, `occ`, `state`, and `evaluation`.
4. **Constant-Time Auth & True Streaming OpenAI Proxy (`src/api/security.py`, `src/api/openai_compat.py`, `src/engine/pipeline.py`):**
   - Upgraded `AURA_API_KEY` verification to constant-time `hmac.compare_digest`.
   - Upgraded `/v1/chat/completions` to preserve caller `system` context (`extra_system_context`), honor `temperature`, and stream tokens natively via `pipeline.stream_turn`.

---

## 10. v0.9 Fine-Tuning Pipeline Refinement & `upgrade.md`

1. **CI Packaging Fix (`pyproject.toml`, `.github/workflows/ci.yml`):**
   - Added `pythonpath = ["."]` under `[tool.pytest.ini_options]` and updated CI to run `python -m pytest -v`, resolving clean-runner `ModuleNotFoundError: No module named 'src'`.
2. **Expanded 26-Scenario Train/Val Dataset Generator (`src/training/synthetic_generator.py`):**
   - Expanded from 6 to **26 curated scenarios** across all 5 PAD archetypes, mixed emotions, contrastive hope/fear, sarcasm, negation recovery, communication repair, serious technical Q&A, and safety boundaries, emitting deterministic `train_sft`, `val_sft`, `train_dpo`, and `val_dpo` JSONL splits with PAD+OCC conditioning tags.
3. **Dataset Quality & Safety Validator (`src/training/dataset_validator.py`):**
   - Added `validate_jsonl_file`, `validate_jsonl_text`, and `check_split_leakage` verifying JSON schema, duplicate prompts, PII/secret leakage, corporate phrase contamination, and zero train/val overlap.
4. **Refined QLoRA SFT/DPO Trainer (`src/training/train_qlora_dpo.py`):**
   - Upgraded with `SFTConfig`/`DPOConfig`, 4-bit NF4 `BitsAndBytesConfig`, cosine LR schedule, validation split evaluation, adapter merging (`--merge-adapter`), and `write_ollama_modelfile()` generation.
5. **Training Readiness API, UI Controls & Roadmap (`src/api/routes.py`, `frontend/`, `upgrade.md`):**
   - Added `GET /api/training/readiness`, `POST /api/training/bootstrap`, Analytics modal `Validate & Seed Dataset` action, `"call me <name>"` recognition, updated `README.md`, and created `upgrade.md` covering Waves 1–4.

---

## 11. v1.0-Wave1 Upgrades Completed (from `upgrade.md`)

1. **Local Dense Vector Embeddings in SQLite (`src/memory/embeddings.py`, `src/memory/episodic.py`):**
   - Added 128-dim semantic concept+subword dense vector embeddings stored as `float32 BLOB` in SQLite (with optional `sentence-transformers` local mode), enabling zero-keyword-overlap paraphrase recall (`pet` $\leftrightarrow$ `dog`, `backend` $\leftrightarrow$ `server`).
2. **Sliding-Window Streaming Sanitizer Buffer (`src/engine/streaming_sanitizer.py`, `src/engine/pipeline.py`):**
   - Added real-time lead-in and tail lookahead filtering in `stream_turn()` so robotic prefixes (`"Certainly! As an AI,"`), banned corporate emojis (`✨`, `🌟`), and duplicate emoji clusters are stripped before reaching SSE clients.
3. **Behavioral Judge & Blind A/B Preference Logging (`src/engine/judge.py`, `src/memory/session_store.py`, `src/api/routes.py`, `frontend/`):**
   - Added `AffectiveJudge` scoring `1.0–5.0` across *Empathy Nuance*, *Mixed-Emotion Handling*, *Natural Cadence*, and *Helpfulness*, plus `POST /api/judge`, blind randomized A/B voting (`POST /api/compare/vote`, `GET /api/compare/stats`), and UI blind vote buttons.
4. **Multilingual Affect & Code-Switching (`src/engine/classifier.py`, `src/engine/prompt_builder.py`, `src/llm/smart_responder.py`):**
   - Added `detected_language` (`en`, `hinglish`, `es`, `fr`) classification, code-switching prompt directives, and natural Hinglish/Spanish/French responses.

---

## 12. v1.1-Wave2 Upgrades Completed (from `upgrade.md`)

1. **Teacher Distillation & Provenance Curation (`src/training/distill_teacher.py`, `POST /api/training/distill`):**
   - Built `build_prompt_pool()`, `load_prompts_from_jsonl()` (ShareGPT/OpenAI prompt ingestion), and `run_distillation()` simulating full multi-turn PAD+OCC+Safety trajectories, dual-gating candidates via `AffectiveEvaluator` + `AffectiveJudge`, merging consented live `golden` turns, stripping PII/secrets, and writing leak-free `train/val` SFT+DPO splits alongside SHA256 `distillation_manifest.json`.
2. **Multi-Turn PAD-Conditioned Training & Serving Exports (`src/training/train_qlora_dpo.py`):**
   - Added `format_multiturn_sft_messages()`, chained `--stage all` (`SFT -> merge -> DPO`), CPU `--dry-run` pre-flight dataset/split verification (`prepare_training_plan()`), `training_manifest.json`, vLLM serving config (`vllm_serve.json`), and `llama.cpp` `Q4_K_M` GGUF conversion/quantization script (`export_gguf.sh`).
3. **Automated Benchmark-Gated Promotion & UI Controls (`src/training/release_gate.py`, `POST /api/training/release-gate`, `frontend/`):**
   - Implemented `ModelReleaseGate` and `evaluate_live_release_gate()` blocking checkpoint promotion (`BLOCKED`, CLI exit `1`) unless `100%` safety, positive naturalness/benchmark lift over unsteered base weights, and Phase-1 parity hold, writing `release_manifest.json` on `PROMOTED` and surfacing **Distill SFT+DPO** and **Release Gate** controls in the Analytics modal.

---

## 13. v1.2-Wave3 Upgrades Completed (from `upgrade.md`)

1. **Pluggable Cache & PostgreSQL+pgvector Backend (`src/memory/backend.py`, `src/api/security.py`):**
   - Added `InMemoryCacheBackend` (default) and `RedisCacheBackend` (`AURA_REDIS_URL`) for distributed rate limiting, hot PAD state caching, and idempotency keys, plus `PostgresPgVectorStore` DDL (`users`, `sessions`, `messages`, `episodic_memories` with `vector(128)` + HNSW cosine index) and parameterized recall queries.
2. **JWT Authentication, Tenant Isolation & Privacy Governance (`src/api/auth.py`, `src/memory/session_store.py`, `src/memory/episodic.py`, `src/api/routes.py`):**
   - Added salted PBKDF2-SHA256 passwords and HMAC-SHA256 JWT tokens (`/api/auth/register`, `/api/auth/login`, `/api/auth/me`), strict `user_id` isolation across sessions, episodic memories (`UNIQUE(user_id, summary)`), and analytics, plus opt-in training consent (`PATCH /api/privacy/consent`, `/api/export/all?respect_consent=true`), portability export (`GET /api/privacy/export`), and GDPR one-click erasure (`DELETE /api/privacy/user-data`).
3. **Prometheus `/metrics` & Stage Span Tracing (`src/observability/telemetry.py`, `src/engine/pipeline.py`, `src/api/main.py`):**
   - Added `GET /metrics` in Prometheus `0.0.4` format (`aura_requests_total`, `aura_request_latency_seconds` histogram, `aura_llm_retries_total`, `aura_circuit_breaker_open`, `aura_safety_triggers_total`, `aura_stage_duration_ms_avg`) and `TraceCollector` spans across every stage of `AffectivePipeline`.

---

## 14. v1.3-Wave4 Upgrades Completed (from `upgrade.md`)

1. **Expressive Neural Voice Pipeline (`src/engine/voice.py`, `src/api/routes.py`, `frontend/app.js`):**
   - Added `compile_voice_prosody()` generating PAD + emoji-driven `rate`, `pitch`, `warmth`, `energy`, valid `<speak><prosody>...<break/></speak>` SSML, segmented breath pauses, ElevenLabs `voice_settings`, and Cartesia emotion controls; exposed `POST /api/voice/prosody`, `POST /api/voice/turn`, and real-time `WS /api/ws/voice/{session_id}` alongside clause-paused Web Speech playback.
2. **Discord, Slack & WhatsApp Integrations (`src/integrations/discord_bot.py`, `src/integrations/slack_whatsapp.py`):**
   - Added `DiscordAffectiveAdapter`, `SlackAffectiveAdapter` (with HMAC-SHA256 `X-Slack-Signature` validation), and `WhatsAppAffectiveAdapter` wired to `AffectivePipeline` via `/api/integrations/discord/interactions`, `/api/integrations/slack/events`, and `/api/integrations/whatsapp/webhook`.
3. **Chrome Extension v2 & Publishable PyPI/npm SDKs (`extension/`, `sdk/python/`, `sdk/js/`):**
   - Upgraded `extension/` to v0.4.0 with persistent WebSocket `/api/ws/{session_id}` sync, an inline PAD mood badge, and toggleable `MutationObserver` auto-humanization.
   - Packaged `aura-affective` (`sdk/python/pyproject.toml`, `sdk/python/aura_affective/`) and `@aura-ai/client` (`sdk/js/package.json`, `sdk/js/index.d.ts`, `sdk/js/auraClient.mjs`) with full auth, voice, privacy, evaluation, and streaming methods.
