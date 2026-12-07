# How to Start & Run Aura (Project AffectiveAI) — `start.md`

Welcome! This guide walks you step-by-step through setting up and running **Aura** from scratch after downloading or cloning this repository.

---

## 1. Prerequisites

- **Python 3.11 or newer** (recommended: Python 3.12+)
- *(Optional)* **Docker & Docker Compose** if you prefer containerized setup
- *(Optional)* An API key for **Google Gemini**, **OpenAI**, **Anthropic Claude**, or a local **Ollama** installation.
  > **Note:** Aura works **100% offline out of the box** in **Built-in Expressive Demo Mode** without any API key, so you can test PAD mood physics, OCC appraisal, safety gates, memory, and Q&A immediately.

---

## 2. Quick Local Setup (Recommended)

Open a terminal inside the project root folder (`emotion/`).

### On Windows (PowerShell)
```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your environment file
Copy-Item .env.example .env
```

> **Windows tip:** If `python` triggers a Microsoft Store prompt, use `py -3 -m venv .venv` or the explicit path to your installed `python.exe`.

### On macOS / Linux (Bash / Zsh)
```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your environment file
cp .env.example .env
```

---

## 3. Configure Providers & Security (Optional `.env`)

Open `.env` in any text editor. By default:
- `AFFECTIVE_PROVIDER=demo` runs offline with the built-in Smart Responder.

To connect a live LLM provider, either **set it in `.env`** or **enter your key directly in the Web UI** (*Provider, Voice & Studio* button):
```env
# Choose: demo | gemini | openai | anthropic | ollama
AFFECTIVE_PROVIDER=gemini
GEMINI_API_KEY=your_key_here

# Or OpenAI / Anthropic / Ollama
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...
# OLLAMA_BASE_URL=http://localhost:11434

# Optional: protect /api and /v1 endpoints in production
# AURA_API_KEY=my-secret-token
# AURA_RATE_LIMIT_RPM=180
```

---

## 4. Ways to Start the Project

### Option A: Start the Web UI & API Server (Primary Experience)
```bash
uvicorn src.api.main:app --reload --port 8000
```
Then open your browser to:
- **Mood Aura Web Studio:** `http://127.0.0.1:8000`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health & Readiness Probes:**
  - `http://127.0.0.1:8000/api/health`
  - `http://127.0.0.1:8000/api/ready`

### Option B: Start with Docker Compose
```bash
docker compose up --build
```
The app starts on `http://localhost:8000` with persistent SQLite storage mounted to the `aura_data` Docker volume.

### Option C: Run the Interactive Terminal CLI
```bash
python cli_test.py --preset balanced
```
Try switching presets (`--preset hype_coach`, `night_listener`, `witty_techie`) or typing `/export` (SFT JSONL) and `/dpo` (DPO JSONL) inside the CLI.

### Option D: Load the Chrome Browser Extension ("Plugin Mode")
Use Aura directly on top of **ChatGPT**, **Claude**, or **Gemini** web apps:
1. Start the backend server (`uvicorn src.api.main:app --port 8000`).
2. Open `chrome://extensions` (or `edge://extensions`) and enable **Developer mode**.
3. Click **Load unpacked** and select the `extension/` folder inside this project.
4. Open `https://chatgpt.com`, `https://claude.ai`, or `https://gemini.google.com`.
5. Type a message and click **Aura Steer** (wraps your prompt with live PAD+OCC emotional guidance) or **Humanize Reply** (cleans robotic phrasing and corporate emojis on the latest reply).

### Option E: Run the Telegram Bot
1. Create a bot via `@BotFather` on Telegram and copy its token.
2. Add `TELEGRAM_BOT_TOKEN=your_token` to `.env` (or pass `--token`).
3. Start polling:
   ```bash
   python bot_telegram.py
   ```
   Supported commands in Telegram: `/start`, `/mood`, `/preset balanced|hype_coach|night_listener|witty_techie`.

### Option F: Use Aura as a Drop-In OpenAI Backend (`/v1`)
Point any OpenAI-compatible SDK, Cursor, or OpenWebUI client to:
- **Base URL:** `http://127.0.0.1:8000/v1`
- **Model:** `aura-affective` (or `aura-hype-coach`, `aura-night-listener`, `aura-witty-techie`)

Example in Python (`sdk/python/aura_client.py`):
```python
from sdk.python.aura_client import AuraClient

client = AuraClient("http://127.0.0.1:8000")
res = client.chat("BRO I JUST GOT THE OFFER LETTER!!")
print(res["reply"], res["state"]["archetype_label"])
```

---

## 5. Verify Everything Works (Tests & Benchmark)

Run the automated test suite and the 20-case Evaluation Benchmark:
```bash
# Run all unit & integration tests
pytest -v

# Run the 20-case Aura Evaluation Benchmark
python -m src.engine.benchmark
```

To generate Phase-2 seed datasets for fine-tuning:
```bash
python -m src.training.synthetic_generator
```

---

## 6. Troubleshooting

- **Port `8000` is already in use:** Run with `--port 8080` (`uvicorn src.api.main:app --port 8080`) and update the Server URL inside the Chrome Extension popup if using the extension.
- **Permission error activating `.venv` on Windows PowerShell:** Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once in PowerShell, then activate again.
- **Database reset:** Stop the server and delete `data/affective_memory.db` to start completely fresh.
- **Tests fail with `ModuleNotFoundError`:** Ensure you run commands from the project root directory (`emotion/`) with your virtual environment activated.
