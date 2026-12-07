# Aura — AffectiveAI Platform (v0.7)

> **New here?** See [start.md](start.md) for a step-by-step setup & launch guide, or [detail.md](detail.md) for the full technical progress log.

Stateful emotional & expressive conversational AI platform built around **3D PAD Mood Physics**, **OCC Cognitive Appraisal**, **Cross-Session Episodic Memory**, **Emotion-Modulated Voice**, an **OpenAI-Compatible `/v1` Proxy**, a **Telegram Bot**, a **Chrome Extension Plugin**, and a **DPO/SFT Training Flywheel**.

## What's Inside
- **PAD + OCC Emotion Engine (`src/engine/`):** Tracks Pleasure, Arousal, Dominance, inertia/decay, rapport closeness (`0.0–1.0`), and OCC appraisal labels.
- **Natural Emoji & Double-Texting Sanitizer (`src/engine/sanitizer.py`):** Removes corporate filler and corporate sparkle emojis, enforces reaction emoji density, drops emojis on technical/crisis messages, and supports realistic multi-bubble double-texting.
- **Automated Evaluator (`src/engine/evaluator.py`) & A/B Compare (`/api/compare`):** Benchmarks Aura's human-like replies against standard corporate AI replies.
- **Cross-Session Episodic Memory (`src/memory/episodic.py`):** Extracts & recalls user identity, projects, preferences, and emotional milestones across sessions.
- **Drop-In OpenAI `/v1/chat/completions` Proxy (`src/api/openai_compat.py`):** Point any OpenAI SDK, Cursor, or OpenWebUI client to `http://127.0.0.1:8000/v1` (models: `aura-affective`, `aura-hype-coach`, `aura-night-listener`, `aura-witty-techie`).
- **Mood Aura Web UI (`frontend/`):** Live SSE token streaming, SVG PAD trajectory chart, Web Speech voice input + PAD-modulated TTS, A/B Comparison modal, and Platform Analytics + Global SFT/DPO Export.
- **Chrome Extension (`extension/`):** Adds floating **Aura Steer** and **Humanize Reply** buttons on `chatgpt.com`, `claude.ai`, and `gemini.google.com`.
- **Telegram Bot (`bot_telegram.py`):** Async Telegram adapter with `/mood`, `/preset`, double-texting, and persistent memory.
- **Phase-2 Training Flywheel (`src/training/`):** Synthetic dataset bootstrap (`synthetic_generator.py`) + QLoRA SFT/DPO trainer (`train_qlora_dpo.py`).

## Quick Start

### 1. Start the Server & Web UI
```powershell
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m uvicorn src.api.main:app --reload --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### 2. Run the Telegram Bot (Optional)
```powershell
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" bot_telegram.py --token YOUR_TELEGRAM_BOT_TOKEN
```

### 3. Run the CLI or Generate Phase-2 Seed Datasets
```powershell
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" cli_test.py --preset balanced
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m src.training.synthetic_generator
```

### 4. Run Full Test Suite
```powershell
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m pytest -v
```
