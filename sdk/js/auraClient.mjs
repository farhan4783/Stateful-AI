/** Official JavaScript / ESM SDK for Project AffectiveAI (Aura Middleware) — @aura-ai/client. */

export class AuraClient {
  constructor({ baseUrl = "http://127.0.0.1:8000", apiKey = null } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.headers = { "Content-Type": "application/json" };
    if (apiKey) {
      this.headers.Authorization = `Bearer ${apiKey}`;
    }
  }

  setToken(token) {
    this.headers.Authorization = `Bearer ${token}`;
  }

  async register(username, password, trainingConsent = false) {
    const res = await fetch(`${this.baseUrl}/api/auth/register`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify({ username, password, training_consent: trainingConsent }),
    });
    if (!res.ok) throw new Error(`Aura register failed: ${res.status}`);
    const data = await res.json();
    if (data.access_token) this.setToken(data.access_token);
    return data;
  }

  async login(username, password) {
    const res = await fetch(`${this.baseUrl}/api/auth/login`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify({ username, password }),
    });
    if (!res.ok) throw new Error(`Aura login failed: ${res.status}`);
    const data = await res.json();
    if (data.access_token) this.setToken(data.access_token);
    return data;
  }

  async chat({ message, sessionId = null, preset = "balanced", doubleText = false, idempotencyKey = null, studioOverride = null }) {
    const res = await fetch(`${this.baseUrl}/api/chat`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify({
        message,
        session_id: sessionId,
        preset,
        double_text: doubleText,
        idempotency_key: idempotencyKey,
        studio_override: studioOverride,
      }),
    });
    if (!res.ok) throw new Error(`Aura chat failed: ${res.status}`);
    return res.json();
  }

  async *chatStream({ message, sessionId = null, preset = "balanced", doubleText = false }) {
    const res = await fetch(`${this.baseUrl}/api/chat/stream`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify({ message, session_id: sessionId, preset, double_text: doubleText }),
    });
    if (!res.ok || !res.body) throw new Error(`Aura stream failed: ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const blocks = buf.split("\n\n");
      buf = blocks.pop() || "";
      for (const block of blocks) {
        let event = "message";
        let data = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          if (line.startsWith("data:")) data += line.slice(5).trim();
        }
        if (data) yield { event, data: JSON.parse(data) };
      }
    }
  }

  async compare(message, preset = "balanced") {
    const res = await fetch(`${this.baseUrl}/api/compare`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify({ message, preset }),
    });
    if (!res.ok) throw new Error(`Aura compare failed: ${res.status}`);
    return res.json();
  }

  async judge(userMessage, responseText) {
    const res = await fetch(`${this.baseUrl}/api/judge`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify({ user_message: userMessage, response_text: responseText }),
    });
    if (!res.ok) throw new Error(`Aura judge failed: ${res.status}`);
    return res.json();
  }

  async voiceTurn({ message = null, audioB64 = null, sessionId = null, ttsProvider = null } = {}) {
    const res = await fetch(`${this.baseUrl}/api/voice/turn`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify({ message, audio_b64: audioB64, session_id: sessionId, tts_provider: ttsProvider }),
    });
    if (!res.ok) throw new Error(`Aura voiceTurn failed: ${res.status}`);
    return res.json();
  }

  async voiceProsody(text, sessionId = null) {
    const res = await fetch(`${this.baseUrl}/api/voice/prosody`, {
      method: "POST",
      headers: this.headers,
      body: JSON.stringify({ text, session_id: sessionId }),
    });
    if (!res.ok) throw new Error(`Aura voiceProsody failed: ${res.status}`);
    return res.json();
  }

  async listMemories() {
    const res = await fetch(`${this.baseUrl}/api/memories`, { headers: this.headers });
    if (!res.ok) throw new Error(`Aura memories failed: ${res.status}`);
    const data = await res.json();
    return data.memories || [];
  }

  async privacyExport() {
    const res = await fetch(`${this.baseUrl}/api/privacy/export`, { headers: this.headers });
    if (!res.ok) throw new Error(`Aura privacyExport failed: ${res.status}`);
    return res.json();
  }

  async privacyDeleteAll(deleteAccount = false) {
    const res = await fetch(`${this.baseUrl}/api/privacy/user-data?delete_account=${deleteAccount}`, {
      method: "DELETE",
      headers: this.headers,
    });
    if (!res.ok) throw new Error(`Aura privacyDeleteAll failed: ${res.status}`);
    return res.json();
  }

  async metrics() {
    const res = await fetch(`${this.baseUrl}/api/metrics`, { headers: this.headers });
    if (!res.ok) throw new Error(`Aura metrics failed: ${res.status}`);
    return res.json();
  }
}
