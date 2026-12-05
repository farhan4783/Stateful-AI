(() => {
  const BAR_ID = "aura-plugin-floating-bar";
  let sessionId = null;
  let lastUserPrompt = "";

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
      '.font-claude-message',
      'message-content',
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
      gap: "6px",
      alignItems: "center",
      padding: "6px 8px",
      borderRadius: "999px",
      background: "rgba(18, 23, 34, 0.92)",
      border: "1px solid rgba(255,255,255,0.16)",
      boxShadow: "0 10px 28px rgba(0,0,0,0.4)",
      backdropFilter: "blur(8px)",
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
      } catch {
        steerBtn.textContent = "Aura Offline";
        setTimeout(() => (steerBtn.textContent = "Aura Steer 😌"), 2000);
      }
    };

    humanizeBtn.onclick = async () => {
      const node = findLastAssistantNode();
      if (!node || !node.innerText.trim()) {
        humanizeBtn.textContent = "No reply found";
        setTimeout(() => (humanizeBtn.textContent = "Humanize Reply"), 1400);
        return;
      }
      const cfg = await getConfig();
      const baseUrl = (cfg.serverUrl || "http://127.0.0.1:8000").replace(/\/$/, "");
      try {
        humanizeBtn.textContent = "Cleaning...";
        const res = await fetch(`${baseUrl}/api/plugin/sanitize`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            raw_response: node.innerText,
            user_message: lastUserPrompt || "hey",
            session_id: sessionId,
            emoji_intensity: cfg.emojiIntensity || "normal",
          }),
        });
        const data = await res.json();
        node.innerText = data.sanitized_response;
        humanizeBtn.textContent = "Humanized ✓";
        setTimeout(() => (humanizeBtn.textContent = "Humanize Reply"), 1600);
      } catch {
        humanizeBtn.textContent = "Offline";
        setTimeout(() => (humanizeBtn.textContent = "Humanize Reply"), 1600);
      }
    };

    bar.appendChild(steerBtn);
    bar.appendChild(humanizeBtn);
    document.body.appendChild(bar);
  }

  mountBar();
  setInterval(mountBar, 2500);
})();
