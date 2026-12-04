const state = {
  currentSessionId: null,
  sessions: [],
  settings: loadSettings(),
  sending: false,
};

function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem("aura_settings") || "{}") || {};
  } catch {
    return {};
  }
}

function saveSettings(cfg) {
  state.settings = cfg;
  localStorage.setItem("aura_settings", JSON.stringify(cfg));
  updateProviderBadge();
}

const el = {
  sessionList: document.getElementById("sessionList"),
  messagesContainer: document.getElementById("messagesContainer"),
  emptyState: document.getElementById("emptyState"),
  chatForm: document.getElementById("chatForm"),
  messageInput: document.getElementById("messageInput"),
  sendBtn: document.getElementById("sendBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  exportBtn: document.getElementById("exportBtn"),
  settingsBtn: document.getElementById("settingsBtn"),
  settingsModal: document.getElementById("settingsModal"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  saveSettingsBtn: document.getElementById("saveSettingsBtn"),
  clearSettingsBtn: document.getElementById("clearSettingsBtn"),
  cfgProvider: document.getElementById("cfgProvider"),
  cfgModel: document.getElementById("cfgModel"),
  cfgApiKey: document.getElementById("cfgApiKey"),
  cfgBaseUrl: document.getElementById("cfgBaseUrl"),
  chatTitle: document.getElementById("chatTitle"),
  chatSubtitle: document.getElementById("chatSubtitle"),
  providerBadge: document.getElementById("providerBadge"),
  rapportBadge: document.getElementById("rapportBadge"),
  archetypeLabel: document.getElementById("archetypeLabel"),
  preferredEmojis: document.getElementById("preferredEmojis"),
  valP: document.getElementById("valP"),
  valA: document.getElementById("valA"),
  valD: document.getElementById("valD"),
  barP: document.getElementById("barP"),
  barA: document.getElementById("barA"),
  barD: document.getElementById("barD"),
  rapportTierLabel: document.getElementById("rapportTierLabel"),
  rapportScore: document.getElementById("rapportScore"),
  barRapport: document.getElementById("barRapport"),
  stimIntent: document.getElementById("stimIntent"),
  stimMode: document.getElementById("stimMode"),
  stimReason: document.getElementById("stimReason"),
  togglePromptBtn: document.getElementById("togglePromptBtn"),
  promptInspector: document.getElementById("promptInspector"),
  auraOrb: document.getElementById("auraOrb"),
};

function updateProviderBadge() {
  const p = state.settings.provider || "demo";
  el.providerBadge.textContent = `provider: ${p}`;
}

function padToPercent(val) {
  return Math.max(2, Math.min(100, ((val + 1) / 2) * 100));
}

function formatSigned(val) {
  const num = Number(val || 0);
  return (num >= 0 ? "+" : "") + num.toFixed(2);
}

function applyAuraTelemetry(affectiveState, stimulus = null, systemPrompt = null) {
  if (!affectiveState) return;
  const root = document.documentElement;
  root.style.setProperty("--aura-primary", affectiveState.aura_color || "#10b981");
  root.style.setProperty("--aura-secondary", affectiveState.aura_secondary || "#06b6d4");

  const arousal = affectiveState.pad?.arousal ?? 0;
  const pulseSec = Math.max(1.4, 3.6 - arousal * 1.4).toFixed(2);
  el.auraOrb.style.animationDuration = `${pulseSec}s`;

  el.archetypeLabel.textContent = affectiveState.archetype_label || affectiveState.archetype;
  el.preferredEmojis.textContent = (affectiveState.preferred_emojis || []).join(" ") || "—";

  const p = affectiveState.pad?.pleasure ?? 0;
  const a = affectiveState.pad?.arousal ?? 0;
  const d = affectiveState.pad?.dominance ?? 0;

  el.valP.textContent = formatSigned(p);
  el.valA.textContent = formatSigned(a);
  el.valD.textContent = formatSigned(d);
  el.barP.style.width = `${padToPercent(p)}%`;
  el.barA.style.width = `${padToPercent(a)}%`;
  el.barD.style.width = `${padToPercent(d)}%`;

  const rapport = affectiveState.rapport ?? 0.25;
  el.rapportTierLabel.textContent = affectiveState.rapport_label || "Acquaintance";
  el.rapportScore.textContent = `${rapport.toFixed(2)} / 1.00`;
  el.barRapport.style.width = `${Math.max(4, rapport * 100)}%`;
  el.rapportBadge.textContent = `Rapport: ${rapport.toFixed(2)}`;

  const pLabel = state.settings.provider || "demo";
  el.chatSubtitle.textContent = `${affectiveState.archetype_label || "Chill"} • ${pLabel}`;

  if (stimulus) {
    el.stimIntent.textContent = stimulus.intent;
    el.stimMode.textContent = stimulus.is_crisis ? "CRISIS SAFETY" : stimulus.is_casual ? "Casual Texting" : "Serious / Tech";
    el.stimReason.textContent = stimulus.reason || "—";
  }
  if (systemPrompt) {
    el.promptInspector.textContent = systemPrompt;
  }
}

async function fetchSessions() {
  const res = await fetch("/api/sessions");
  const data = await res.json();
  state.sessions = data.sessions || [];
  renderSessionList();
}

function renderSessionList() {
  el.sessionList.innerHTML = "";
  for (const s of state.sessions) {
    const row = document.createElement("div");
    row.className = "session-item" + (s.session_id === state.currentSessionId ? " active" : "");

    const titleSpan = document.createElement("span");
    titleSpan.textContent = s.title || "New Chat";
    titleSpan.style.overflow = "hidden";
    titleSpan.style.textOverflow = "ellipsis";
    titleSpan.style.whiteSpace = "nowrap";

    const delBtn = document.createElement("button");
    delBtn.className = "del-btn";
    delBtn.textContent = "×";
    delBtn.title = "Delete chat";
    delBtn.onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/sessions/${s.session_id}`, { method: "DELETE" });
      if (state.currentSessionId === s.session_id) {
        state.currentSessionId = null;
        clearMessages();
      }
      await fetchSessions();
    };

    row.onclick = () => loadSession(s.session_id);
    row.appendChild(titleSpan);
    row.appendChild(delBtn);
    el.sessionList.appendChild(row);
  }
}

function clearMessages() {
  el.messagesContainer.innerHTML = "";
  el.messagesContainer.appendChild(el.emptyState);
  el.emptyState.classList.remove("hidden");
}

function appendMessageBubble(role, text, metaText = "") {
  el.emptyState.classList.add("hidden");
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  row.appendChild(bubble);

  if (metaText) {
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = metaText;
    row.appendChild(meta);
  }

  el.messagesContainer.appendChild(row);
  el.messagesContainer.scrollTop = el.messagesContainer.scrollHeight;
  return bubble;
}

async function loadSession(sessionId) {
  const res = await fetch(`/api/sessions/${sessionId}`);
  if (!res.ok) return;
  const session = await res.json();
  state.currentSessionId = session.session_id;
  el.chatTitle.textContent = session.title || "Aura";
  applyAuraTelemetry(session.state);

  el.messagesContainer.innerHTML = "";
  if (!session.messages || session.messages.length === 0) {
    el.messagesContainer.appendChild(el.emptyState);
    el.emptyState.classList.remove("hidden");
  } else {
    el.emptyState.classList.add("hidden");
    for (const m of session.messages) {
      const meta =
        m.role === "assistant" && m.state
          ? `${m.state.archetype_label} • P:${formatSigned(m.state.pad?.pleasure)} A:${formatSigned(m.state.pad?.arousal)}`
          : "";
      appendMessageBubble(m.role, m.content, meta);
    }
  }
  renderSessionList();
}

async function createNewChat() {
  const res = await fetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: "New Chat" }),
  });
  const session = await res.json();
  await fetchSessions();
  await loadSession(session.session_id);
}

async function sendMessage(text) {
  const message = text.trim();
  if (!message || state.sending) return;

  state.sending = true;
  el.sendBtn.disabled = true;
  el.messageInput.value = "";
  el.messageInput.style.height = "auto";

  appendMessageBubble("user", message);

  try {
    const payload = {
      message,
      session_id: state.currentSessionId,
      provider: state.settings.provider || undefined,
      model: state.settings.model || undefined,
      api_key: state.settings.api_key || undefined,
      base_url: state.settings.base_url || undefined,
    };

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      appendMessageBubble("assistant", `oops, something tripped up on the backend: ${err.detail}`, "error");
      return;
    }

    const data = await res.json();
    state.currentSessionId = data.session_id;
    el.providerBadge.textContent = `provider: ${data.provider}`;

    const meta = `${data.state.archetype_label} • P:${formatSigned(data.state.pad.pleasure)} A:${formatSigned(data.state.pad.arousal)} D:${formatSigned(data.state.pad.dominance)}`;
    appendMessageBubble("assistant", data.reply, meta);
    applyAuraTelemetry(data.state, data.stimulus, data.system_prompt);
    await fetchSessions();
  } finally {
    state.sending = false;
    el.sendBtn.disabled = false;
    el.messageInput.focus();
  }
}

el.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(el.messageInput.value);
});

el.messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(el.messageInput.value);
  }
});

el.messageInput.addEventListener("input", () => {
  el.messageInput.style.height = "auto";
  el.messageInput.style.height = `${Math.min(el.messageInput.scrollHeight, 120)}px`;
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    sendMessage(chip.dataset.msg || chip.textContent);
  });
});

el.newChatBtn.addEventListener("click", createNewChat);

el.exportBtn.addEventListener("click", () => {
  if (!state.currentSessionId) return;
  window.location.href = `/api/sessions/${state.currentSessionId}/export`;
});

el.togglePromptBtn.addEventListener("click", () => {
  el.promptInspector.classList.toggle("hidden");
});

el.settingsBtn.addEventListener("click", () => {
  el.cfgProvider.value = state.settings.provider || "demo";
  el.cfgModel.value = state.settings.model || "";
  el.cfgApiKey.value = state.settings.api_key || "";
  el.cfgBaseUrl.value = state.settings.base_url || "";
  el.settingsModal.classList.remove("hidden");
});

el.closeSettingsBtn.addEventListener("click", () => {
  el.settingsModal.classList.add("hidden");
});

el.saveSettingsBtn.addEventListener("click", () => {
  saveSettings({
    provider: el.cfgProvider.value,
    model: el.cfgModel.value.trim(),
    api_key: el.cfgApiKey.value.trim(),
    base_url: el.cfgBaseUrl.value.trim(),
  });
  el.settingsModal.classList.add("hidden");
});

el.clearSettingsBtn.addEventListener("click", () => {
  saveSettings({ provider: "demo", model: "", api_key: "", base_url: "" });
  el.settingsModal.classList.add("hidden");
});

async function init() {
  updateProviderBadge();
  await fetchSessions();
  if (state.sessions.length > 0) {
    await loadSession(state.sessions[0].session_id);
  }
}

init();
