# Aura — AffectiveAI (Phase 1 Middleware MVP)

Stateful emotional & expressive conversational AI built around a continuous **3D PAD (Pleasure, Arousal, Dominance)** state machine, rapport accumulation, natural texting/emoji grammar, and crisis safety bypass.

## Quick Start

### 1. Run the Interactive Web UI (Mood Aura)
```powershell
python -m uvicorn src.api.main:app --reload --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.
- Works immediately in **Built-in Demo Mode** (no API key required) to inspect PAD transitions, emotional inertia, and emoji behavior.
- Click **Provider & API Settings** in the sidebar to connect **Google Gemini**, **OpenAI**, **Anthropic Claude**, or **Ollama**.

### 2. Run the Terminal CLI
```powershell
python cli_test.py
```

### 3. Run the Test Suite
```powershell
python -m pytest -v
```
