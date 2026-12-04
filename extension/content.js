(() => {
  const BUTTON_ID = "aura-steer-floating-btn";
  let sessionId = null;

  function findPromptBox() {
    return (
      document.querySelector("#prompt-textarea") ||
      document.querySelector('div[contenteditable="true"]') ||
      document.querySelector("textarea")
    );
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

  function mountButton() {
    if (document.getElementById(BUTTON_ID)) return;
    const btn = document.createElement("button");
    btn.id = BUTTON_ID;
    btn.type = "button";
    btn.textContent = "Aura Steer 😌";
    Object.assign(btn.style, {
      position: "fixed",
      bottom: "92px",
      right: "24px",
      zIndex: "99999",
      padding: "9px 14px",
      borderRadius: "999px",
      border: "1px solid rgba(255,255,255,0.18)",
      background: "linear-gradient(135deg, #10b981, #06b6d4)",
      color: "#071018",
      fontWeight: "700",
      fontSize: "12px",
      cursor: "pointer",
      boxShadow: "0 8px 24px rgba(0,0,0,0.35)",
    });

    btn.onclick = async () => {
      const box = findPromptBox();
      const raw = readBoxText(box).trim();
      if (!raw) {
        btn.textContent = "Type a message first!";
        setTimeout(() => (btn.textContent = "Aura Steer 😌"), 1400);
        return;
      }

      const cfg = await new Promise((resolve) =>
        chrome.storage.local.get(["auraPluginCfg"], (r) => resolve(r.auraPluginCfg || {}))
      );
      const baseUrl = (cfg.serverUrl || "http://127.0.0.1:8000").replace(/\/$/, "");

      try {
        btn.textContent = "Steering...";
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
        const emojis = data.state?.preferred_emojis?.[0] || "😌";
        btn.style.background = data.state?.aura_color || "#10b981";
        btn.textContent = `${data.state?.archetype || "chill"} ${emojis}`;
      } catch {
        btn.textContent = "Aura Offline";
        setTimeout(() => (btn.textContent = "Aura Steer 😌"), 2000);
      }
    };

    document.body.appendChild(btn);
  }

  mountButton();
  setInterval(mountButton, 2500);
})();
