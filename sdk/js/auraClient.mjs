"""Official JavaScript / ESM SDK for Project AffectiveAI (Aura Middleware)."""

export class AuraClient {
  constructor({ baseUrl = "http://127.0.0.1:8000", apiKey = null } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.headers = { "Content-Type": "application/json" };
    if (apiKey) {
      this.headers.Authorization = `Bearer ${apiKey}`;
    }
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

  async metrics() {
    const res = await fetch(`${this.baseUrl}/api/metrics`, { headers: this.headers });
    if (!res.ok) throw new Error(`Aura metrics failed: ${res.status}`);
    return res.json();
  }
}
