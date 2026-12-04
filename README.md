# Aura — AffectiveAI (v0.2)

Stateful emotional & expressive conversational AI built around **3D PAD Mood Physics**, **OCC Cognitive Appraisal**, **Cross-Session Episodic Memory**, **Live SSE Streaming**, a **DPO/SFT Training Flywheel**, and a **Chrome Extension Plugin**.

## Key Features
- **3D PAD State Machine + OCC Appraisal:** Tracks Pleasure, Arousal, Dominance, inertia/decay toward baseline, rapport closeness (`0.0–1.0`), and OCC emotion labels.
- **Natural Emoji & Texting Grammar:** Eliminates corporate AI filler (`"Certainly!"`, `"As an AI"`, `✨`, `🌟`), enforces reaction emoji caps, and drops emojis automatically for serious/technical or crisis queries.
- **Cross-Session Episodic Memory:** Remembers personal facts, projects, preferences, and milestones across chats.
- **Mood Aura Web UI:** Live SVG PAD trajectory chart, animated Mood Aura orb, Persona Presets, Reactivity/Decay sliders, and Golden/Reject buttons for DPO dataset curation.
- **Chrome Browser Extension (`extension/`):** Sits on top of `chatgpt.com`, `claude.ai`, and `gemini.google.com` via `/api/plugin/steer`.
- **Phase-2 QLoRA + DPO Trainer (`src/training/train_qlora_dpo.py`):** Ready to fine-tune open weights (`Qwen 2.5` / `Llama 3.3`) on exported `.jsonl` datasets.

## Quick Start

### 1. Start the Affective Server & Web UI
```powershell
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m uvicorn src.api.main:app --reload --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### 2. Load the Chrome Extension ("Plugin Mode")
1. Open `chrome://extensions` in Chrome/Edge and enable **Developer mode**.
2. Click **Load unpacked** and select the `extension/` folder.
3. Keep the FastAPI server running on port `8000` and open ChatGPT, Claude, or Gemini — click the floating **Aura Steer** pill before sending a message!

### 3. Run the Terminal CLI
```powershell
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" cli_test.py --preset balanced
```

### 4. Run Tests
```powershell
& "C:\Users\Acer\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m pytest -v
```
