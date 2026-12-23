const serverEl = document.getElementById("serverUrl");
const presetEl = document.getElementById("preset");
const emojiEl = document.getElementById("emojiIntensity");
const autoEl = document.getElementById("autoHumanize");
const statusEl = document.getElementById("statusBox");
const dotEl = document.getElementById("dot");

async function checkHealth(url) {
  try {
    const res = await fetch(`${url.replace(/\/$/, "")}/api/health`);
    if (!res.ok) throw new Error("Offline");
    const data = await res.json();
    statusEl.textContent = `Connected (WS Ready) • ${data.service} v${data.version || "0.4.0"}`;
    dotEl.style.background = "#10b981";
  } catch {
    statusEl.textContent = "Backend offline — start uvicorn on port 8000";
    dotEl.style.background = "#ef4444";
  }
}

function save() {
  const cfg = {
    serverUrl: serverEl.value.trim() || "http://127.0.0.1:8000",
    preset: presetEl.value,
    emojiIntensity: emojiEl.value,
    autoHumanize: Boolean(autoEl && autoEl.checked),
  };
  chrome.storage.local.set({ auraPluginCfg: cfg });
  checkHealth(cfg.serverUrl);
}

chrome.storage.local.get(["auraPluginCfg"], (res) => {
  const cfg = res.auraPluginCfg || {};
  if (cfg.serverUrl) serverEl.value = cfg.serverUrl;
  if (cfg.preset) presetEl.value = cfg.preset;
  if (cfg.emojiIntensity) emojiEl.value = cfg.emojiIntensity;
  if (autoEl && typeof cfg.autoHumanize === "boolean") autoEl.checked = cfg.autoHumanize;
  checkHealth(serverEl.value);
});

serverEl.addEventListener("change", save);
presetEl.addEventListener("change", save);
emojiEl.addEventListener("change", save);
if (autoEl) autoEl.addEventListener("change", save);
