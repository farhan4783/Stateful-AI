(() => {
  const BAR_ID = "aura-plugin-floating-bar";
  const BADGE_ID = "aura-inline-pad-badge";
  let sessionId = `ext_${Math.random().toString(36).slice(2, 10)}`;
  let lastUserPrompt = "";
  let ws = null;
  let lastHumanizedText = "";
  let autoDebounceTimer = null;

  function findPromptBox() {
    return (
      document.querySelector("#prompt-textarea") ||
      document.querySelector('div[contenteditable="true"]') ||
      document.querySelector("textarea")
    );
  }

  function findLastAssistantNode() {
    const selectors = [
      '[data-message-author-role="assistant"]',
      ".font-claude-message",
      "message-content",
    ];
    for (const sel of selectors) {
      const nodes = document.querySelectorAll(sel);
      if (nodes.length > 0) return nodes[nodes.length - 1];
    }
    return null;
  }

  function readBoxText(el) {
    if (!el) return "";
    return el.tagName === "TEXTAREA" ? el.value : el.innerText;
  }

  function writeBoxText(el, text) {
    if (!el) return;
    if (el.tagName === "TEXTAREA") {
      el.value = text;
      el.dispatchEvent(new Event("input", { bubbles: true }));
    } else {
      el.focus();
      el.innerText = text;
      el.dispatchEvent(new InputEvent("input", { bubbles: true, data: text }));
    }
  }

  async function getConfig() {
    return new Promise((resolve) =>
      chrome.storage.local.get(["auraPluginCfg"], (r) => resolve(r.auraPluginCfg || {}))
    );
  }

  function updatePadBadge(st, occ) {
    const badge = document.getElementById(BADGE_ID);
    if (!badge || !st) return;
    const pad = st.pad || { pleasure: 0, arousal: 0, dominance: 0 };
    const emoji = st.preferred_emojis?.[0] || "😌";
    badge.style.borderColor = st.aura_color || "#10b981";
    badge.textContent = `${st.archetype_label || st.archetype} ${emoji} | ${occ?.emotion || "Balanced"} (${Number(pad.pleasure).toFixed(2)}/${Number(pad.arousal).toFixed(2)})`;
  }

  async function ensureSocket(baseUrl) {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return ws;
    }
    const wsUrl = baseUrl.replace(/^http/, "ws") + `/api/ws/${sessionId}`;
    try {
      ws = new WebSocket(wsUrl);
      ws.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data.state) updatePadBadge(data.state, data.occ);
        } catch {}
      };
      ws.onclose = () => {
        ws = null;
      };
    } catch {
      ws = null;
    }
    return ws;
  }

  async function humanizeLastNode(humanizeBtn) {
    const node = findLastAssistantNode();
    if (!node) return;
    const txt = (node.innerText || "").trim();
    if (!txt || txt === lastHumanizedText) return;
    const cfg = await getConfig();
    const baseUrl = (cfg.serverUrl || "http://127.0.0.1:8000").replace(/\/$/, "");
    try {
      if (humanizeBtn) humanizeBtn.textContent = "Cleaning...";
      const res = await fetch(`${baseUrl}/api/plugin/sanitize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          raw_response: txt,
          user_message: lastUserPrompt || "hey",
          session_id: sessionId,
          emoji_intensity: cfg.emojiIntensity || "normal",
        }),
      });
      const data = await res.json();
      if (data.sanitized_response) {
        lastHumanizedText = data.sanitized_response;
        node.innerText = data.sanitized_response;
        if (data.state) updatePadBadge(data.state, null);
      }
      if (humanizeBtn) {
        humanizeBtn.textContent = "Humanized ✓";
        setTimeout(() => (humanizeBtn.textContent = "Humanize Reply"), 1500);
      }
    } catch {
      if (humanizeBtn) {
        humanizeBtn.textContent = "Offline";
        setTimeout(() => (humanizeBtn.textContent = "Humanize Reply"), 1500);
      }
    }
  }

  function mountBar() {
    if (document.getElementById(BAR_ID)) return;
    const bar = document.createElement("div");
    bar.id = BAR_ID;
    Object.assign(bar.style, {
      position: "fixed",
      bottom: "92px",
      right: "22px",
      zIndex: "99999",
      display: "flex",
      flexWrap: "wrap",
      gap: "6px",
      alignItems: "center",
      padding: "6px 10px",
      borderRadius: "999px",
      background: "rgba(18, 23, 34, 0.94)",
      border: "1px solid rgba(255,255,255,0.16)",
      boxShadow: "0 10px 28px rgba(0,0,0,0.45)",
      backdropFilter: "blur(8px)",
    });

    const badge = document.createElement("span");
    badge.id = BADGE_ID;
    badge.textContent = "Chill & Grounded 😌 | PAD 0.20/0.00";
    Object.assign(badge.style, {
      padding: "4px 9px",
      borderRadius: "999px",
      border: "1px solid #10b981",
      color: "#cbd5e1",
      fontSize: "11px",
      fontWeight: "600",
    });

    const steerBtn = document.createElement("button");
    steerBtn.type = "button";
    steerBtn.textContent = "Aura Steer 😌";
    Object.assign(steerBtn.style, {
      padding: "7px 12px",
      borderRadius: "999px",
      border: "none",
      background: "linear-gradient(135deg, #10b981, #06b6d4)",
      color: "#071018",
      fontWeight: "700",
      fontSize: "12px",
      cursor: "pointer",
    });

    const humanizeBtn = document.createElement("button");
    humanizeBtn.type = "button";
    humanizeBtn.textContent = "Humanize Reply";
    Object.assign(humanizeBtn.style, {
      padding: "7px 11px",
      borderRadius: "999px",
      border: "1px solid rgba(255,255,255,0.18)",
      background: "#181f2e",
      color: "#e8edf5",
      fontWeight: "600",
      fontSize: "11.5px",
      cursor: "pointer",
    });

    steerBtn.onclick = async () => {
      const box = findPromptBox();
      const raw = readBoxText(box).trim();
      if (!raw) {
        steerBtn.textContent = "Type first!";
        setTimeout(() => (steerBtn.textContent = "Aura Steer 😌"), 1300);
        return;
      }
      lastUserPrompt = raw;
      const cfg = await getConfig();
      const baseUrl = (cfg.serverUrl || "http://127.0.0.1:8000").replace(/\/$/, "");
      await ensureSocket(baseUrl);

      try {
        steerBtn.textContent = "Steering...";
        const res = await fetch(`${baseUrl}/api/plugin/steer`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            user_message: raw,
            session_id: sessionId,
            preset: cfg.preset || "balanced",
            emoji_intensity: cfg.emojiIntensity || "normal",
          }),
        });
        const data = await res.json();
        sessionId = data.session_id;
        writeBoxText(box, data.steered_prompt);
        const emoji = data.state?.preferred_emojis?.[0] || "😌";
        steerBtn.style.background = data.state?.aura_color || "#10b981";
        steerBtn.textContent = `${data.state?.archetype || "chill"} ${emoji}`;
        updatePadBadge(data.state, data.occ);
      } catch {
        steerBtn.textContent = "Aura Offline";
        setTimeout(() => (steerBtn.textContent = "Aura Steer 😌"), 2000);
      }
    };

    humanizeBtn.onclick = () => humanizeLastNode(humanizeBtn);

    bar.appendChild(badge);
    bar.appendChild(steerBtn);
    bar.appendChild(humanizeBtn);
    document.body.appendChild(bar);

    // Chrome Extension v2: auto-humanize settled assistant replies when enabled in popup settings
    const observer = new MutationObserver(async () => {
      const cfg = await getConfig();
      if (!cfg.autoHumanize) return;
      clearTimeout(autoDebounceTimer);
      autoDebounceTimer = setTimeout(() => humanizeLastNode(humanizeBtn), 1100);
    });
    observer.observe(document.body, { childList: true, subtree: true });
  }

  mountBar();
  setInterval(mountBar, 2500);
})();
