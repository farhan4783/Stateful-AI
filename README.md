# Aura — AffectiveAI Platform (v0.9)

> **New here?** See [start.md](start.md) for a step-by-step setup & launch guide, [detail.md](detail.md) for the complete technical log, or [upgrade.md](upgrade.md) for upcoming roadmap waves.

Stateful emotional & expressive conversational AI platform built around **Time-Decay 3D PAD Mood Physics**, **OCC Cognitive Appraisal**, **Dual Affect Separation**, an **Independent Safety Gate**, **Normalized Episodic Memory**, **OpenAI-Compatible `/v1` Proxy**, a **22-Case Evaluation Benchmark**, and a **Validated QLoRA/DPO Training Flywheel**.

## What's Inside
- **Affective Intelligence Engine (`src/engine/`):** Multi-dimensional affect analysis (`user_affect` vs `assistant_expression`), negation & sarcasm handling, contrastive clause resolution, time-based PAD decay, OCC appraisal, Persona Studio + Communication Repair, and syntax-aware output calibration.
- **Independent Safety Gate (`src/engine/safety.py`):** Crisis helpline override and anti-delusion/AI-honesty boundaries independent of persona presets.
- **22-Case Benchmark & 4-Way Ablation (`src/engine/benchmark.py`, `src/engine/evaluator.py`):** Compares unsteered baseline vs prompt-only vs prompt+PAD vs Full Aura (`+0.429` lift).
- **Hybrid Memory & Privacy (`src/memory/`):** Normalized semantic/episodic facts with `fact_key` superseding, TTL expiration, character 3-gram + keyword retrieval, PII redaction, and user edit/reset controls.
- **Resilient Middleware & SDKs (`src/api/`, `src/llm/`, `sdk/`):** Connection-pooled LLM adapters (Gemini, OpenAI, Anthropic, Ollama, offline Smart Responder) with circuit breaker & retries, `/api/ready` & `/api/metrics`, `AURA_API_KEY` + rate limiting, OpenAI `/v1/chat/completions`, plus Python & JS SDKs.
- **Multi-Channel Interfaces:** Glassmorphic Mood Aura Web UI (`frontend/`), Terminal CLI (`cli_test.py`), Chrome Extension (`extension/`), and Telegram Bot (`bot_telegram.py`).
- **Validated Phase-2 Training Flywheel (`src/training/`):** 26-scenario train/val dataset generator (`synthetic_generator.py`), schema/PII/leakage validator (`dataset_validator.py`), and QLoRA SFT/DPO trainer + Ollama `Modelfile` exporter (`train_qlora_dpo.py`).

## Quick Start

```powershell
# 1. Start the Server & Web UI
python -m uvicorn src.api.main:app --reload --port 8000

# 2. Run the Interactive CLI
python cli_test.py --preset balanced

# 3. Bootstrap & Validate Phase-2 Seed Datasets
python -m src.training.synthetic_generator
python -m src.training.dataset_validator --path data/training/train_dpo.jsonl --kind dpo

# 4. Run Full Test Suite & 22-Case Benchmark
python -m pytest -v
python -m src.engine.benchmark
```
