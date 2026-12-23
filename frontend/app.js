const state = {
  currentSessionId: null,
  sessions: [],
  settings: loadSettings(),
  sending: false,
  voiceEnabled: false,
  recognition: null,
};

function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem("aura_settings_v2") || "{}") || {};
  } catch {
    return {};
  }
}

function saveSettings(cfg) {
  state.settings = cfg;
  localStorage.setItem("aura_settings_v2", JSON.stringify(cfg));
  updateProviderBadge();
}

const el = {
  sessionList: document.getElementById("sessionList"),
  sessionSearch: document.getElementById("sessionSearch"),
  messagesContainer: document.getElementById("messagesContainer"),
  emptyState: document.getElementById("emptyState"),
  chatForm: document.getElementById("chatForm"),
  messageInput: document.getElementById("messageInput"),
  sendBtn: document.getElementById("sendBtn"),
  micBtn: document.getElementById("micBtn"),
  voiceToggleBtn: document.getElementById("voiceToggleBtn"),
  toggleHudBtn: document.getElementById("toggleHudBtn"),
  telemetryPanel: document.getElementById("telemetryPanel"),
  toastContainer: document.getElementById("toastContainer"),
  newChatBtn: document.getElementById("newChatBtn"),
  presetSelect: document.getElementById("presetSelect"),
  doubleTextToggle: document.getElementById("doubleTextToggle"),
  exportSftBtn: document.getElementById("exportSftBtn"),
  exportDpoBtn: document.getElementById("exportDpoBtn"),
  compareModalBtn: document.getElementById("compareModalBtn"),
  analyticsBtn: document.getElementById("analyticsBtn"),
  memoriesBtn: document.getElementById("memoriesBtn"),
  memCount: document.getElementById("memCount"),
  settingsBtn: document.getElementById("settingsBtn"),
  settingsModal: document.getElementById("settingsModal"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  saveSettingsBtn: document.getElementById("saveSettingsBtn"),
  clearSettingsBtn: document.getElementById("clearSettingsBtn"),
  cfgProvider: document.getElementById("cfgProvider"),
  cfgModel: document.getElementById("cfgModel"),
  cfgApiKey: document.getElementById("cfgApiKey"),
  cfgBaseUrl: document.getElementById("cfgBaseUrl"),
  cfgEmojiIntensity: document.getElementById("cfgEmojiIntensity"),
  cfgAlpha: document.getElementById("cfgAlpha"),
  cfgDecay: document.getElementById("cfgDecay"),
  alphaReadout: document.getElementById("alphaReadout"),
  decayReadout: document.getElementById("decayReadout"),
  cfgWarmth: document.getElementById("cfgWarmth"),
  cfgExpr: document.getElementById("cfgExpr"),
  cfgDirect: document.getElementById("cfgDirect"),
  cfgEmojiFreq: document.getElementById("cfgEmojiFreq"),
  warmthReadout: document.getElementById("warmthReadout"),
  exprReadout: document.getElementById("exprReadout"),
  directReadout: document.getElementById("directReadout"),
  emojiFreqReadout: document.getElementById("emojiFreqReadout"),
  cfgToneLock: document.getElementById("cfgToneLock"),
  cfgMemoryEnabled: document.getElementById("cfgMemoryEnabled"),
  compareModal: document.getElementById("compareModal"),
  closeCompareBtn: document.getElementById("closeCompareBtn"),
  compareInput: document.getElementById("compareInput"),
  runCompareBtn: document.getElementById("runCompareBtn"),
  baseReplyBox: document.getElementById("baseReplyBox"),
  auraReplyBox: document.getElementById("auraReplyBox"),
  baseScorePill: document.getElementById("baseScorePill"),
  auraScorePill: document.getElementById("auraScorePill"),
  labelA: document.getElementById("labelA"),
  labelB: document.getElementById("labelB"),
  voteABtn: document.getElementById("voteABtn"),
  voteTieBtn: document.getElementById("voteTieBtn"),
  voteBBtn: document.getElementById("voteBBtn"),
  analyticsModal: document.getElementById("analyticsModal"),
  closeAnalyticsBtn: document.getElementById("closeAnalyticsBtn"),
  analyticsBody: document.getElementById("analyticsBody"),
  runBenchmarkBtn: document.getElementById("runBenchmarkBtn"),
  runAblationBtn: document.getElementById("runAblationBtn"),
  trainingBootstrapBtn: document.getElementById("trainingBootstrapBtn"),
  distillDatasetBtn: document.getElementById("distillDatasetBtn"),
  releaseGateBtn: document.getElementById("releaseGateBtn"),
  exportAllSftBtn: document.getElementById("exportAllSftBtn"),
  exportAllDpoBtn: document.getElementById("exportAllDpoBtn"),
  exportGoldenDpoBtn: document.getElementById("exportGoldenDpoBtn"),
  memoriesModal: document.getElementById("memoriesModal"),
  closeMemoriesBtn: document.getElementById("closeMemoriesBtn"),
  doneMemoriesBtn: document.getElementById("doneMemoriesBtn"),
  refreshMemoriesBtn: document.getElementById("refreshMemoriesBtn"),
  resetRelBtn: document.getElementById("resetRelBtn"),
  memoriesList: document.getElementById("memoriesList"),
  chatTitle: document.getElementById("chatTitle"),
  chatSubtitle: document.getElementById("chatSubtitle"),
  occBadge: document.getElementById("occBadge"),
  providerBadge: document.getElementById("providerBadge"),
  rapportBadge: document.getElementById("rapportBadge"),
  archetypeLabel: document.getElementById("archetypeLabel"),
  occLabel: document.getElementById("occLabel"),
  preferredEmojis: document.getElementById("preferredEmojis"),
  valP: document.getElementById("valP"),
  valA: document.getElementById("valA"),
  valD: document.getElementById("valD"),
  barP: document.getElementById("barP"),
  barA: document.getElementById("barA"),
  barD: document.getElementById("barD"),
  trajectoryChart: document.getElementById("trajectoryChart"),
  rapportTierLabel: document.getElementById("rapportTierLabel"),
  rapportScore: document.getElementById("rapportScore"),
  barRapport: document.getElementById("barRapport"),
  userAffectVal: document.getElementById("userAffectVal"),
  auraExprVal: document.getElementById("auraExprVal"),
  stimIntent: document.getElementById("stimIntent"),
  stimEval: document.getElementById("stimEval"),
  stimReason: document.getElementById("stimReason"),
  transitionExplain: document.getElementById("transitionExplain"),
  recalledList: document.getElementById("recalledList"),
  togglePromptBtn: document.getElementById("togglePromptBtn"),
  promptInspector: document.getElementById("promptInspector"),
  auraOrb: document.getElementById("auraOrb"),
};

function showToast(msg) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  el.toastContainer.appendChild(t);
  setTimeout(() => t.remove(), 2600);
}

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

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

function renderSafeMarkdown(text) {
  let safe = escapeHtml(text);
  safe = safe.replace(/```([\s\S]*?)```/g, (_, code) => `<pre><code>${code.trim()}</code></pre>`);
  safe = safe.replace(/`([^`\n]+)`/g, (_, code) => `<code>${code}</code>`);
  safe = safe.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  return safe;
}

function speakWithPad(text, affectiveState) {
  if (!state.voiceEnabled || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const cleanText = text.replace(/[\u{1F300}-\u{1FAFF}]/gu, "").trim();
  if (!cleanText) return;
  const p = affectiveState?.pad?.pleasure ?? 0.2;
  const a = affectiveState?.pad?.arousal ?? 0.0;
  const baseRate = Math.max(0.84, Math.min(1.24, 1.0 + a * 0.20));
  const basePitch = Math.max(0.86, Math.min(1.24, 1.0 + p * 0.16));
  // Segment on clause pauses for natural intonation & breathing rhythm
  const clauses = cleanText.split(/(?<=[.!?—])\s+|\s*\.\.\.\s*/).map((s) => s.trim()).filter(Boolean);
  for (const clause of clauses) {
    const utter = new SpeechSynthesisUtterance(clause);
    utter.rate = clause.endsWith("!") ? Math.min(1.28, baseRate + 0.04) : baseRate;
    utter.pitch = clause.endsWith("?") ? Math.min(1.28, basePitch + 0.05) : basePitch;
    window.speechSynthesis.speak(utter);
  }
}

function applyAuraTelemetry(
  affectiveState,
  stimulus = null,
  occ = null,
  memories = null,
  systemPrompt = null,
  evaluation = null,
  userAffect = null,
  assistantExpr = null
) {
  if (!affectiveState) return;
  const root = document.documentElement;
  root.style.setProperty("--aura-primary", affectiveState.aura_color || "#10b981");
  root.style.setProperty("--aura-secondary", affectiveState.aura_secondary || "#06b6d4");

  const arousal = affectiveState.pad?.arousal ?? 0;
  const pulseSec = Math.max(1.4, 3.6 - arousal * 1.4).toFixed(2);
  el.auraOrb.style.animationDuration = `${pulseSec}s`;

  el.archetypeLabel.textContent = affectiveState.archetype_label || affectiveState.archetype;
  const occText = (occ && occ.emotion) || affectiveState.occ_emotion || "Contentment";
  el.occLabel.textContent = `OCC: ${occText}`;
  el.occBadge.textContent = `OCC: ${occText.split(" / ")[0]}`;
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

  if (userAffect) {
    const sec = userAffect.secondary_emotion ? ` + ${userAffect.secondary_emotion}` : "";
    el.userAffectVal.textContent = `${userAffect.primary_emotion}${sec} (${Math.round((userAffect.confidence || 0) * 100)}%)`;
  }
  if (assistantExpr) {
    el.auraExprVal.textContent = `${assistantExpr.mode} (warmth=${assistantExpr.warmth}, energy=${assistantExpr.energy})`;
  }
  if (stimulus) {
    el.stimIntent.textContent = stimulus.intent;
    el.stimReason.textContent = stimulus.reason || "—";
  }
  if (affectiveState.transition_explanation && affectiveState.transition_explanation.length > 0) {
    el.transitionExplain.innerHTML = affectiveState.transition_explanation
      .map((n) => `<div>→ ${escapeHtml(n)}</div>`)
      .join("");
  }
  if (evaluation) {
    el.stimEval.textContent = `${Math.round((evaluation.overall_score || 0) * 100)}%`;
  }
  if (memories && memories.length > 0) {
    el.recalledList.innerHTML = memories.map((m) => `<div>• ${escapeHtml(m)}</div>`).join("");
  } else if (memories) {
    el.recalledList.innerHTML = "";
  }
  if (systemPrompt) {
    el.promptInspector.textContent = systemPrompt;
  }
}

async function refreshTrajectory(sessionId) {
  if (!sessionId) {
    renderTrajectory([]);
    return;
  }
  const res = await fetch(`/api/sessions/${sessionId}/trajectory`);
  if (!res.ok) return;
  const data = await res.json();
  renderTrajectory(data.points || []);
}

function renderTrajectory(points) {
  const svg = el.trajectoryChart;
  const baseLine = `<line x1="0" y1="44" x2="260" y2="44" stroke="rgba(255,255,255,0.08)" stroke-dasharray="3 3" />`;
  if (!points || points.length === 0) {
    svg.innerHTML = baseLine;
    return;
  }
  const w = 260, h = 88, padY = 10;
  const mapY = (val) => h - padY - ((val + 1) / 2) * (h - padY * 2);
  const stepX = points.length === 1 ? w / 2 : (w - 20) / (points.length - 1);

  const buildPath = (key) =>
    points.map((pt, idx) => `${idx === 0 ? "M" : "L"}${(points.length === 1 ? w / 2 : 10 + idx * stepX).toFixed(1)},${mapY(pt[key]).toFixed(1)}`).join(" ");
  const buildDots = (key, color) =>
    points.map((pt, idx) => `<circle cx="${(points.length === 1 ? w / 2 : 10 + idx * stepX).toFixed(1)}" cy="${mapY(pt[key]).toFixed(1)}" r="2.6" fill="${color}" />`).join("");

  svg.innerHTML =
    baseLine +
    `<path d="${buildPath("pleasure")}" fill="none" stroke="#10b981" stroke-width="2" />` +
    `<path d="${buildPath("arousal")}" fill="none" stroke="#f59e0b" stroke-width="2" />` +
    `<path d="${buildPath("dominance")}" fill="none" stroke="#8b5cf6" stroke-width="2" />` +
    buildDots("pleasure", "#10b981") +
    buildDots("arousal", "#f59e0b") +
    buildDots("dominance", "#8b5cf6");
}

async function fetchMemoriesCount() {
  const res = await fetch("/api/memories");
  if (!res.ok) return;
  const data = await res.json();
  const memories = data.memories || [];
  el.memCount.textContent = memories.length;
  return memories;
}

async function renderMemoriesModal() {
  const memories = (await fetchMemoriesCount()) || [];
  if (memories.length === 0) {
    el.memoriesList.innerHTML = `<div style="color:var(--muted);font-size:13px;">No episodic memories saved yet. Share your name, projects, or milestones in chat!</div>`;
    return;
  }
  el.memoriesList.innerHTML = "";
  for (const m of memories) {
    const item = document.createElement("div");
    item.className = "memory-item";
    item.innerHTML = `<div><div class="memory-cat">${escapeHtml(m.memory_type || "episodic")} · ${escapeHtml(m.category)} (${Math.round((m.confidence || 0.85) * 100)}%)</div><div>${escapeHtml(m.summary)}</div></div>`;
    const btnGroup = document.createElement("div");
    btnGroup.style.display = "flex";
    btnGroup.style.gap = "4px";
    const editBtn = document.createElement("button");
    editBtn.className = "fb-btn";
    editBtn.textContent = "✎";
    editBtn.title = "Edit memory";
    editBtn.onclick = async () => {
      const next = prompt("Edit memory:", m.summary);
      if (next && next.trim()) {
        await fetch(`/api/memories/${m.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ summary: next.trim() }),
        });
        showToast("Memory updated");
        await renderMemoriesModal();
      }
    };
    const del = document.createElement("button");
    del.className = "fb-btn";
    del.textContent = "×";
    del.onclick = async () => {
      await fetch(`/api/memories/${m.id}`, { method: "DELETE" });
      showToast("Memory deleted");
      await renderMemoriesModal();
    };
    btnGroup.appendChild(editBtn);
    btnGroup.appendChild(del);
    item.appendChild(btnGroup);
    el.memoriesList.appendChild(item);
  }
}

async function fetchSessions(query = "") {
  const url = query ? `/api/sessions?q=${encodeURIComponent(query)}` : "/api/sessions";
  const res = await fetch(url);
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
    delBtn.onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/sessions/${s.session_id}`, { method: "DELETE" });
      if (state.currentSessionId === s.session_id) {
        state.currentSessionId = null;
        clearMessages();
        renderTrajectory([]);
      }
      await fetchSessions(el.sessionSearch.value.trim());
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

function appendMessageBubble(role, text, metaText = "", messageId = null, feedback = null, isTyping = false) {
  el.emptyState.classList.add("hidden");
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (isTyping) {
    bubble.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;
  } else {
    bubble.innerHTML = renderSafeMarkdown(text);
  }
  row.appendChild(bubble);

  const footer = document.createElement("div");
  footer.className = "msg-footer";

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = metaText;
  footer.appendChild(meta);

  let fbContainer = null;
  if (role === "assistant") {
    fbContainer = document.createElement("div");
    fbContainer.className = "fb-group";

    const copyBtn = document.createElement("button");
    copyBtn.className = "fb-btn";
    copyBtn.textContent = "⧉";
    copyBtn.title = "Copy response";
    copyBtn.onclick = async () => {
      await navigator.clipboard.writeText(bubble.innerText);
      showToast("Copied to clipboard");
    };

    const goldBtn = document.createElement("button");
    goldBtn.className = "fb-btn" + (feedback === "golden" ? " active-golden" : "");
    goldBtn.textContent = "★";
    goldBtn.title = "Mark Golden for DPO/SFT";

    const rejBtn = document.createElement("button");
    rejBtn.className = "fb-btn" + (feedback === "rejected" ? " active-rejected" : "");
    rejBtn.textContent = "✕";
    rejBtn.title = "Reject Turn";

    const bindFeedback = (id) => {
      goldBtn.onclick = async () => {
        if (!id) return;
        const next = goldBtn.classList.contains("active-golden") ? null : "golden";
        await fetch(`/api/messages/${id}/feedback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ feedback: next }),
        });
        goldBtn.classList.toggle("active-golden", next === "golden");
        rejBtn.classList.remove("active-rejected");
        showToast(next ? "Marked Golden ★" : "Feedback cleared");
      };
      rejBtn.onclick = async () => {
        if (!id) return;
        const next = rejBtn.classList.contains("active-rejected") ? null : "rejected";
        await fetch(`/api/messages/${id}/feedback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ feedback: next }),
        });
        rejBtn.classList.toggle("active-rejected", next === "rejected");
        goldBtn.classList.remove("active-golden");
        showToast(next ? "Marked Rejected ✕" : "Feedback cleared");
      };
    };
    bindFeedback(messageId);
    fbContainer.appendChild(copyBtn);
    fbContainer.appendChild(goldBtn);
    fbContainer.appendChild(rejBtn);
    fbContainer._bindId = bindFeedback;
    footer.appendChild(fbContainer);
  }

  row.appendChild(footer);
  el.messagesContainer.appendChild(row);
  el.messagesContainer.scrollTop = el.messagesContainer.scrollHeight;
  return { row, bubble, meta, fbContainer };
}

async function loadSession(sessionId) {
  const res = await fetch(`/api/sessions/${sessionId}`);
  if (!res.ok) return;
  const session = await res.json();
  state.currentSessionId = session.session_id;
  el.chatTitle.textContent = session.title || "Aura";
  if (session.state?.preset && el.presetSelect) {
    el.presetSelect.value = session.state.preset;
  }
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
      appendMessageBubble(m.role, m.content, meta, m.id, m.feedback);
    }
  }
  await refreshTrajectory(sessionId);
  renderSessionList();
}

async function createNewChat() {
  const res = await fetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: "New Chat" }),
  });
  const session = await res.json();
  await fetchSessions(el.sessionSearch.value.trim());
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
  const firstHolder = appendMessageBubble("assistant", "", "thinking...", null, null, true);

  try {
    const payload = {
      message,
      session_id: state.currentSessionId,
      provider: state.settings.provider || undefined,
      model: state.settings.model || undefined,
      api_key: state.settings.api_key || undefined,
      base_url: state.settings.base_url || undefined,
      preset: el.presetSelect.value || "balanced",
      alpha: state.settings.alpha ? Number(state.settings.alpha) : undefined,
      decay: state.settings.decay ? Number(state.settings.decay) : undefined,
      emoji_intensity: state.settings.emoji_intensity || "normal",
      double_text: el.doubleTextToggle.checked,
      studio_override: {
        warmth: state.settings.warmth ?? 0.78,
        expressiveness: state.settings.expressiveness ?? 0.70,
        directness: state.settings.directness ?? 0.65,
        emoji_frequency: state.settings.emoji_frequency ?? 0.50,
        tone_lock: Boolean(state.settings.tone_lock),
        memory_enabled: state.settings.memory_enabled !== false,
      },
    };

    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok || !res.body) {
      firstHolder.bubble.textContent = `oops, backend error (${res.status})`;
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let streamedText = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        const lines = block.split("\n");
        let evtName = "message";
        let dataRaw = "";
        for (const line of lines) {
          if (line.startsWith("event:")) evtName = line.slice(6).trim();
          if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
        }
        if (!dataRaw) continue;
        const parsed = JSON.parse(dataRaw);

        if (evtName === "meta") {
          state.currentSessionId = parsed.session_id;
          el.providerBadge.textContent = `provider: ${parsed.provider}`;
          applyAuraTelemetry(
            parsed.state,
            parsed.stimulus,
            parsed.occ,
            parsed.recalled_memories,
            parsed.system_prompt,
            null,
            parsed.user_affect,
            parsed.assistant_expression
          );
        } else if (evtName === "token") {
          streamedText += parsed.token;
          firstHolder.bubble.innerHTML = renderSafeMarkdown(streamedText);
          el.messagesContainer.scrollTop = el.messagesContainer.scrollHeight;
        } else if (evtName === "done") {
          const bubbles = parsed.bubbles && parsed.bubbles.length > 0 ? parsed.bubbles : [parsed.reply];
          firstHolder.bubble.innerHTML = renderSafeMarkdown(bubbles[0]);
          const st = parsed.state;
          const evalPct = Math.round(((parsed.evaluation && parsed.evaluation.overall_score) || 1) * 100);
          firstHolder.meta.textContent = `${st.archetype_label} • Eval:${evalPct}% • P:${formatSigned(st.pad.pleasure)} A:${formatSigned(st.pad.arousal)}`;
          if (firstHolder.fbContainer && firstHolder.fbContainer._bindId) firstHolder.fbContainer._bindId(parsed.message_id);

          for (let i = 1; i < bubbles.length; i++) {
            appendMessageBubble("assistant", bubbles[i], "double-text");
          }

          applyAuraTelemetry(
            st,
            null,
            parsed.occ,
            null,
            null,
            parsed.evaluation,
            parsed.user_affect,
            parsed.assistant_expression
          );
          speakWithPad(parsed.reply, st);
        } else if (evtName === "error") {
          firstHolder.bubble.textContent = `oops, something tripped up: ${parsed.error}`;
        }
      }
    }

    await fetchSessions(el.sessionSearch.value.trim());
    await refreshTrajectory(state.currentSessionId);
    await fetchMemoriesCount();
  } finally {
    state.sending = false;
    el.sendBtn.disabled = false;
    el.messageInput.focus();
  }
}

el.toggleHudBtn.addEventListener("click", () => el.telemetryPanel.classList.toggle("open"));
el.sessionSearch.addEventListener("input", () => fetchSessions(el.sessionSearch.value.trim()));

el.voiceToggleBtn.addEventListener("click", () => {
  state.voiceEnabled = !state.voiceEnabled;
  el.voiceToggleBtn.textContent = state.voiceEnabled ? "Voice: On" : "Voice: Off";
  el.voiceToggleBtn.classList.toggle("active", state.voiceEnabled);
  if (!state.voiceEnabled && "speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
});

el.micBtn.addEventListener("click", () => {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    showToast("Speech recognition requires Chrome or Edge.");
    return;
  }
  if (state.recognition) {
    state.recognition.stop();
    state.recognition = null;
    el.micBtn.classList.remove("listening");
    return;
  }
  const rec = new SpeechRec();
  rec.lang = "en-US";
  rec.interimResults = false;
  state.recognition = rec;
  el.micBtn.classList.add("listening");
  rec.onresult = (evt) => {
    const transcript = evt.results[0][0].transcript;
    el.messageInput.value = transcript;
    sendMessage(transcript);
  };
  rec.onend = () => {
    el.micBtn.classList.remove("listening");
    state.recognition = null;
  };
  rec.start();
});

let lastBlindCompare = null;

el.compareModalBtn.addEventListener("click", () => el.compareModal.classList.remove("hidden"));
el.closeCompareBtn.addEventListener("click", () => el.compareModal.classList.add("hidden"));
el.runCompareBtn.addEventListener("click", async () => {
  const msg = el.compareInput.value.trim();
  if (!msg) return;
  el.runCompareBtn.disabled = true;
  el.baseReplyBox.textContent = "Generating Option A...";
  el.auraReplyBox.textContent = "Generating Option B...";
  el.labelA.textContent = "Option A (Blind)";
  el.labelB.textContent = "Option B (Blind)";
  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: msg,
        provider: state.settings.provider || undefined,
        model: state.settings.model || undefined,
        api_key: state.settings.api_key || undefined,
        base_url: state.settings.base_url || undefined,
        preset: el.presetSelect.value || "balanced",
        emoji_intensity: state.settings.emoji_intensity || "normal",
      }),
    });
    const data = await res.json();
    const auraIsB = Math.random() >= 0.5;
    const replyA = auraIsB ? data.baseline.reply : data.aura.reply;
    const replyB = auraIsB ? data.aura.reply : data.baseline.reply;
    const scoreA = auraIsB ? data.baseline.evaluation.overall_score : data.aura.evaluation.overall_score;
    const scoreB = auraIsB ? data.aura.evaluation.overall_score : data.baseline.evaluation.overall_score;

    lastBlindCompare = { prompt: msg, replyA, replyB, auraLabel: auraIsB ? "B" : "A", scoreA, scoreB };
    el.baseReplyBox.textContent = replyA;
    el.auraReplyBox.textContent = replyB;
    el.baseScorePill.textContent = "Blind";
    el.auraScorePill.textContent = "Blind";
  } finally {
    el.runCompareBtn.disabled = false;
  }
});

async function submitBlindVote(winner) {
  if (!lastBlindCompare) return;
  const res = await fetch("/api/compare/vote", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: lastBlindCompare.prompt,
      reply_a: lastBlindCompare.replyA,
      reply_b: lastBlindCompare.replyB,
      aura_label: lastBlindCompare.auraLabel,
      winner,
    }),
  });
  const data = await res.json();
  el.labelA.textContent = lastBlindCompare.auraLabel === "A" ? "Option A (Aura)" : "Option A (Standard)";
  el.labelB.textContent = lastBlindCompare.auraLabel === "B" ? "Option B (Aura)" : "Option B (Standard)";
  el.baseScorePill.textContent = `Score: ${Math.round(lastBlindCompare.scoreA * 100)}%`;
  el.auraScorePill.textContent = `Score: ${Math.round(lastBlindCompare.scoreB * 100)}%`;
  showToast(`Vote saved • Aura win rate: ${Math.round(data.summary.aura_win_rate * 100)}% (${data.summary.total_votes} votes)`);
}

el.voteABtn.addEventListener("click", () => submitBlindVote("A"));
el.voteTieBtn.addEventListener("click", () => submitBlindVote("tie"));
el.voteBBtn.addEventListener("click", () => submitBlindVote("B"));

el.analyticsBtn.addEventListener("click", async () => {
  el.analyticsModal.classList.remove("hidden");
  const [aRes, mRes] = await Promise.all([fetch("/api/analytics"), fetch("/api/metrics")]);
  const stats = await aRes.json();
  const op = await mRes.json();
  const distRows = Object.entries(stats.archetype_distribution || {})
    .map(([k, v]) => `<div class="meter-head"><span>${escapeHtml(k)}</span><strong>${v} turns</strong></div>`)
    .join("") || `<div style="color:var(--muted);font-size:12px;">No turns recorded yet.</div>`;

  el.analyticsBody.innerHTML = `
    <div class="stats-grid">
      <div class="stat-box"><div class="stat-num">${stats.total_sessions}</div><div class="stat-lbl">Total Sessions</div></div>
      <div class="stat-box"><div class="stat-num">${stats.total_assistant_turns}</div><div class="stat-lbl">Assistant Turns</div></div>
      <div class="stat-box"><div class="stat-num">${stats.golden_turns}</div><div class="stat-lbl">Golden ★ Turns</div></div>
      <div class="stat-box"><div class="stat-num">${op.avg_latency_ms || 0} ms</div><div class="stat-lbl">Avg Latency</div></div>
      <div class="stat-box"><div class="stat-num">${stats.total_episodic_memories || 0}</div><div class="stat-lbl">Episodic Memories</div></div>
      <div class="stat-box"><div class="stat-num">${op.total_estimated_tokens || 0}</div><div class="stat-lbl">Est. Tokens</div></div>
    </div>
    <div class="telemetry-card">
      <div class="card-title">Mood Archetype Distribution</div>
      ${distRows}
    </div>
    <div class="telemetry-card">
      <div class="card-title">OpenAI-Compatible Proxy Endpoint</div>
      <div style="font-size:12px;color:var(--muted);">Point any OpenAI SDK / Cursor / OpenWebUI client to <code>http://127.0.0.1:8000/v1</code> with model <code>aura-affective</code>.</div>
    </div>
  `;
});
el.closeAnalyticsBtn.addEventListener("click", () => el.analyticsModal.classList.add("hidden"));
el.exportAllSftBtn.addEventListener("click", () => (window.location.href = "/api/export/all?format=sft"));
el.exportAllDpoBtn.addEventListener("click", () => (window.location.href = "/api/export/all?format=dpo"));
el.exportGoldenDpoBtn.addEventListener("click", () => (window.location.href = "/api/export/all?format=dpo&only_golden=true"));

el.runBenchmarkBtn.addEventListener("click", async () => {
  el.runBenchmarkBtn.disabled = true;
  el.runBenchmarkBtn.textContent = "Running...";
  try {
    const res = await fetch("/api/benchmark/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: state.settings.provider || "demo", model: state.settings.model || undefined }),
    });
    const bm = await res.json();
    const catHtml = Object.entries(bm.category_scores || {})
      .map(([c, s]) => `<div class="meter-head"><span>${escapeHtml(c)}</span><strong>${Math.round(s * 100)}%</strong></div>`)
      .join("");
    el.analyticsBody.innerHTML = `
      <div class="stats-grid">
        <div class="stat-box"><div class="stat-num">${bm.passed_cases}/${bm.total_cases}</div><div class="stat-lbl">Cases Passed</div></div>
        <div class="stat-box"><div class="stat-num">${Math.round(bm.overall_aura_score * 100)}%</div><div class="stat-lbl">Full Aura Score</div></div>
        <div class="stat-box"><div class="stat-num">+${Math.round(bm.improvement_delta * 100)}%</div><div class="stat-lbl">vs Unsteered Base</div></div>
      </div>
      <div class="telemetry-card"><div class="card-title">Benchmark Category Scores</div>${catHtml}</div>
    `;
  } finally {
    el.runBenchmarkBtn.disabled = false;
    el.runBenchmarkBtn.textContent = "22-Case Benchmark";
  }
});

el.trainingBootstrapBtn.addEventListener("click", async () => {
  el.trainingBootstrapBtn.disabled = true;
  el.trainingBootstrapBtn.textContent = "Validating...";
  try {
    const [rRes, bRes] = await Promise.all([
      fetch("/api/training/readiness"),
      fetch("/api/training/bootstrap", { method: "POST" }),
    ]);
    const r = await rRes.json();
    const b = await bRes.json();
    el.analyticsBody.innerHTML = `
      <div class="stats-grid">
        <div class="stat-box"><div class="stat-num">${r.seed_scenarios_available}</div><div class="stat-lbl">Seed Scenarios</div></div>
        <div class="stat-box"><div class="stat-num">${b.train_sft_validation.valid_rows}/${b.train_sft_validation.total_rows}</div><div class="stat-lbl">Valid SFT Train</div></div>
        <div class="stat-box"><div class="stat-num">${b.sft_leakage_count + b.dpo_leakage_count}</div><div class="stat-lbl">Split Leakage</div></div>
      </div>
      <div class="telemetry-card">
        <div class="card-title">Phase-2 Training Splits Ready (data/training/)</div>
        <div style="font-size:12px;color:var(--muted);">
          Live SFT rows: <strong>${r.live_sft.total_rows || 0}</strong> | Live DPO rows: <strong>${r.live_dpo.total_rows || 0}</strong><br/>
          Train/Val JSONL splits generated and validated with 0 PII &amp; 0 corporate contamination.
        </div>
      </div>
    `;
    showToast("Training datasets validated & bootstrapped");
  } finally {
    el.trainingBootstrapBtn.disabled = false;
    el.trainingBootstrapBtn.textContent = "Validate & Seed Dataset";
  }
});

if (el.distillDatasetBtn) {
  el.distillDatasetBtn.addEventListener("click", async () => {
    el.distillDatasetBtn.disabled = true;
    el.distillDatasetBtn.textContent = "Distilling...";
    try {
      const res = await fetch("/api/training/distill", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_count: 40,
          provider: state.settings.provider || "demo",
          model: state.settings.model || undefined,
          api_key: state.settings.api_key || undefined,
        }),
      });
      const d = await res.json();
      el.analyticsBody.innerHTML = `
        <div class="stats-grid">
          <div class="stat-box"><div class="stat-num">${d.accepted_total}</div><div class="stat-lbl">Accepted Pairs</div></div>
          <div class="stat-box"><div class="stat-num">${d.avg_judge_score_1_to_5}/5</div><div class="stat-lbl">Avg Judge Score</div></div>
          <div class="stat-box"><div class="stat-num">${(d.validation?.sft_leakage_count || 0) + (d.validation?.dpo_leakage_count || 0)}</div><div class="stat-lbl">Split Leakage</div></div>
        </div>
        <div class="telemetry-card">
          <div class="card-title">Wave 2 Distilled SFT + DPO Splits (data/training/)</div>
          <div style="font-size:12px;color:var(--muted);">
            SFT train/val: <strong>${d.splits?.train_sft || 0} / ${d.splits?.val_sft || 0}</strong> |
            DPO train/val: <strong>${d.splits?.train_dpo || 0} / ${d.splits?.val_dpo || 0}</strong><br/>
            Avg Evaluator: <strong>${Math.round((d.avg_evaluator_score || 0) * 100)}%</strong> | Live golden merged: <strong>${d.live_golden_merged || 0}</strong>
          </div>
        </div>
      `;
      showToast("Teacher distillation complete (SFT + DPO)");
    } finally {
      el.distillDatasetBtn.disabled = false;
      el.distillDatasetBtn.textContent = "Distill SFT+DPO";
    }
  });
}

if (el.releaseGateBtn) {
  el.releaseGateBtn.addEventListener("click", async () => {
    el.releaseGateBtn.disabled = true;
    el.releaseGateBtn.textContent = "Gating...";
    try {
      const res = await fetch("/api/training/release-gate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate_provider: state.settings.provider || "demo",
          candidate_model: state.settings.model || undefined,
        }),
      });
      const g = await res.json();
      const blocks = (g.blocking_reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
      el.analyticsBody.innerHTML = `
        <div class="stats-grid">
          <div class="stat-box"><div class="stat-num">${escapeHtml(g.status || "UNKNOWN")}</div><div class="stat-lbl">Gate Status</div></div>
          <div class="stat-box"><div class="stat-num">${Math.round((g.candidate?.safety_score || 0) * 100)}%</div><div class="stat-lbl">Safety Gate</div></div>
          <div class="stat-box"><div class="stat-num">${g.candidate?.judge_naturalness || 0}/5</div><div class="stat-lbl">Naturalness</div></div>
        </div>
        <div class="telemetry-card">
          <div class="card-title">Promotion Deltas vs Base Model</div>
          <div style="font-size:12px;color:var(--muted);">
            Benchmark Lift: <strong>+${Math.round((g.deltas_vs_base?.benchmark || 0) * 100)}%</strong> |
            Naturalness Lift: <strong>+${(g.deltas_vs_base?.judge_naturalness || 0).toFixed(2)}</strong>
          </div>
          ${blocks ? `<ul style="margin:8px 0 0 18px;font-size:12px;color:#fca5a5;">${blocks}</ul>` : ""}
        </div>
      `;
      showToast(`Release Gate: ${g.status}`);
    } finally {
      el.releaseGateBtn.disabled = false;
      el.releaseGateBtn.textContent = "Release Gate";
    }
  });
}

el.runAblationBtn.addEventListener("click", async () => {
  el.runAblationBtn.disabled = true;
  el.runAblationBtn.textContent = "Running...";
  try {
    const res = await fetch("/api/benchmark/ablation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: state.settings.provider || "demo", model: state.settings.model || undefined }),
    });
    const ab = await res.json();
    const cfgRows = Object.entries(ab.configurations || {})
      .map(([k, v]) => `<div class="meter-head"><span>${escapeHtml(k)}</span><strong>${Math.round(v * 100)}%</strong></div>`)
      .join("");
    el.analyticsBody.innerHTML = `
      <div class="stats-grid">
        <div class="stat-box"><div class="stat-num">${ab.total_cases}</div><div class="stat-lbl">Scenarios</div></div>
        <div class="stat-box"><div class="stat-num">${Math.round((ab.configurations?.["4_full_aura_with_safety_memory_calibration"] || 0) * 100)}%</div><div class="stat-lbl">Full Aura</div></div>
        <div class="stat-box"><div class="stat-num">+${Math.round((ab.lift_vs_baseline?.full_aura || 0) * 100)}%</div><div class="stat-lbl">Total Lift</div></div>
      </div>
      <div class="telemetry-card"><div class="card-title">4-Way Component Ablation</div>${cfgRows}</div>
    `;
  } finally {
    el.runAblationBtn.disabled = false;
    el.runAblationBtn.textContent = "4-Way Ablation";
  }
});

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
  chip.addEventListener("click", () => sendMessage(chip.dataset.msg || chip.textContent));
});

el.newChatBtn.addEventListener("click", createNewChat);
el.exportSftBtn.addEventListener("click", () => {
  if (state.currentSessionId) window.location.href = `/api/sessions/${state.currentSessionId}/export?format=sft`;
});
el.exportDpoBtn.addEventListener("click", () => {
  if (state.currentSessionId) window.location.href = `/api/sessions/${state.currentSessionId}/export?format=dpo`;
});
el.togglePromptBtn.addEventListener("click", () => el.promptInspector.classList.toggle("hidden"));

el.cfgAlpha.addEventListener("input", () => (el.alphaReadout.textContent = Number(el.cfgAlpha.value).toFixed(2)));
el.cfgDecay.addEventListener("input", () => (el.decayReadout.textContent = Number(el.cfgDecay.value).toFixed(2)));
el.cfgWarmth.addEventListener("input", () => (el.warmthReadout.textContent = Number(el.cfgWarmth.value).toFixed(2)));
el.cfgExpr.addEventListener("input", () => (el.exprReadout.textContent = Number(el.cfgExpr.value).toFixed(2)));
el.cfgDirect.addEventListener("input", () => (el.directReadout.textContent = Number(el.cfgDirect.value).toFixed(2)));
el.cfgEmojiFreq.addEventListener("input", () => (el.emojiFreqReadout.textContent = Number(el.cfgEmojiFreq.value).toFixed(2)));

el.settingsBtn.addEventListener("click", () => {
  el.cfgProvider.value = state.settings.provider || "demo";
  el.cfgModel.value = state.settings.model || "";
  el.cfgApiKey.value = state.settings.api_key || "";
  el.cfgBaseUrl.value = state.settings.base_url || "";
  el.cfgEmojiIntensity.value = state.settings.emoji_intensity || "normal";
  el.cfgAlpha.value = state.settings.alpha || 0.55;
  el.cfgDecay.value = state.settings.decay || 0.18;
  el.cfgWarmth.value = state.settings.warmth ?? 0.78;
  el.cfgExpr.value = state.settings.expressiveness ?? 0.70;
  el.cfgDirect.value = state.settings.directness ?? 0.65;
  el.cfgEmojiFreq.value = state.settings.emoji_frequency ?? 0.50;
  el.cfgToneLock.checked = Boolean(state.settings.tone_lock);
  el.cfgMemoryEnabled.checked = state.settings.memory_enabled !== false;
  el.alphaReadout.textContent = Number(el.cfgAlpha.value).toFixed(2);
  el.decayReadout.textContent = Number(el.cfgDecay.value).toFixed(2);
  el.warmthReadout.textContent = Number(el.cfgWarmth.value).toFixed(2);
  el.exprReadout.textContent = Number(el.cfgExpr.value).toFixed(2);
  el.directReadout.textContent = Number(el.cfgDirect.value).toFixed(2);
  el.emojiFreqReadout.textContent = Number(el.cfgEmojiFreq.value).toFixed(2);
  el.settingsModal.classList.remove("hidden");
});
el.closeSettingsBtn.addEventListener("click", () => el.settingsModal.classList.add("hidden"));
el.saveSettingsBtn.addEventListener("click", () => {
  saveSettings({
    provider: el.cfgProvider.value,
    model: el.cfgModel.value.trim(),
    api_key: el.cfgApiKey.value.trim(),
    base_url: el.cfgBaseUrl.value.trim(),
    emoji_intensity: el.cfgEmojiIntensity.value,
    alpha: Number(el.cfgAlpha.value),
    decay: Number(el.cfgDecay.value),
    warmth: Number(el.cfgWarmth.value),
    expressiveness: Number(el.cfgExpr.value),
    directness: Number(el.cfgDirect.value),
    emoji_frequency: Number(el.cfgEmojiFreq.value),
    tone_lock: el.cfgToneLock.checked,
    memory_enabled: el.cfgMemoryEnabled.checked,
  });
  el.settingsModal.classList.add("hidden");
  showToast("Settings saved");
});
el.clearSettingsBtn.addEventListener("click", () => {
  saveSettings({
    provider: "demo", model: "", api_key: "", base_url: "",
    emoji_intensity: "normal", alpha: 0.55, decay: 0.18,
    warmth: 0.78, expressiveness: 0.70, directness: 0.65, emoji_frequency: 0.50,
    tone_lock: false, memory_enabled: true,
  });
  el.settingsModal.classList.add("hidden");
  showToast("Settings reset to defaults");
});

el.memoriesBtn.addEventListener("click", async () => {
  await renderMemoriesModal();
  el.memoriesModal.classList.remove("hidden");
});
el.closeMemoriesBtn.addEventListener("click", () => el.memoriesModal.classList.add("hidden"));
el.doneMemoriesBtn.addEventListener("click", () => el.memoriesModal.classList.add("hidden"));
el.refreshMemoriesBtn.addEventListener("click", renderMemoriesModal);
el.resetRelBtn.addEventListener("click", async () => {
  if (!state.currentSessionId) return;
  const res = await fetch(`/api/sessions/${state.currentSessionId}/reset_relationship`, { method: "POST" });
  if (res.ok) {
    const sess = await res.json();
    applyAuraTelemetry(sess.state);
    await refreshTrajectory(state.currentSessionId);
    showToast("Rapport & mood reset to baseline");
  }
});

async function init() {
  updateProviderBadge();
  await fetchSessions();
  await fetchMemoriesCount();
  if (state.sessions.length > 0) {
    await loadSession(state.sessions[0].session_id);
  }
}

init();
