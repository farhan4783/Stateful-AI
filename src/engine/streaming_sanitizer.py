"""Real-time sliding-window sanitizer buffer for SSE token streaming."""

from __future__ import annotations

from src.engine.sanitizer import EMOJI_REGEX, OutputSanitizer
from src.engine.state_machine import AffectiveState, PersonaStudioConfig, Stimulus


class StreamingSanitizerBuffer:
    """Buffers lead-in prefixes and a sliding character tail so robotic phrases & banned emojis never flash mid-stream."""

    def __init__(
        self,
        sanitizer: OutputSanitizer,
        state: AffectiveState,
        stimulus: Stimulus,
        emoji_intensity: str = "normal",
        studio: PersonaStudioConfig | None = None,
        lead_buffer_chars: int = 44,
        tail_hold_chars: int = 4,
    ) -> None:
        self.sanitizer = sanitizer
        self.state = state
        self.stimulus = stimulus
        self.emoji_intensity = emoji_intensity
        self.studio = studio or state.persona_studio
        self.lead_buffer_chars = lead_buffer_chars
        self.tail_hold_chars = tail_hold_chars

        self._lead_done = False
        self._buf = ""
        self._kept_emojis = 0
        self._last_emitted_emoji = ""

        # Compute effective emoji cap & banned set matching OutputSanitizer
        is_serious = stimulus.intent == "serious" or not stimulus.is_casual
        zero_req = self.studio.emoji_frequency <= 0.05 or self.studio.tone_lock
        if state.crisis_active or stimulus.is_crisis or is_serious or zero_req:
            self._max_emojis = 0
            self._banned = set(sanitizer.banned_corporate)
            self._allow_only: set[str] | None = None
        elif state.archetype_key == "guarded":
            self._max_emojis = int(sanitizer.density.get("max_emojis_guarded", 1))
            self._banned = set(sanitizer.banned_corporate)
            self._allow_only = set(
                sanitizer.rules.get("archetype_emoji_overrides", {})
                .get("guarded", {})
                .get("allow_only", ["😐", "😶"])
            )
        else:
            base_max = int(sanitizer.density.get("max_emojis_casual", 2))
            if emoji_intensity == "low" or self.studio.emoji_frequency < 0.30:
                self._max_emojis = 1
            elif emoji_intensity == "expressive" or self.studio.emoji_frequency > 0.78:
                self._max_emojis = max(3, base_max + 1)
            else:
                self._max_emojis = base_max
            overrides = (
                sanitizer.rules.get("archetype_emoji_overrides", {})
                .get(state.archetype_key, {})
                .get("allow", [])
            )
            self._banned = set(sanitizer.banned_corporate) - set(overrides)
            self._allow_only = None

    def push(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk

        if not self._lead_done:
            if len(self._buf) < self.lead_buffer_chars:
                return ""
            trailing_ws = self._buf[len(self._buf.rstrip()) :]
            stripped = self.sanitizer._strip_robotic_phrases(self._buf.lstrip())
            self._buf = f"{stripped}{trailing_ws}" if stripped else ""
            self._lead_done = True

        if len(self._buf) <= self.tail_hold_chars:
            return ""

        max_emit_end = len(self._buf) - self.tail_hold_chars
        # Split on a whitespace boundary whenever possible so words (e.g. "scatter") are never split across SSE chunks
        ws_pos = -1
        for i in range(max_emit_end - 1, -1, -1):
            if self._buf[i].isspace():
                ws_pos = i + 1
                break

        if ws_pos > 0:
            emit_raw = self._buf[:ws_pos]
            self._buf = self._buf[ws_pos:]
        elif len(self._buf) >= max(self.tail_hold_chars + 24, 32):
            emit_raw = self._buf[:max_emit_end]
            self._buf = self._buf[max_emit_end:]
        else:
            return ""
        return self._filter_stream_segment(emit_raw)

    def flush(self) -> str:
        if not self._lead_done:
            self._buf = self.sanitizer._strip_robotic_phrases(self._buf.lstrip())
            self._lead_done = True
        out = self._filter_stream_segment(self._buf)
        self._buf = ""
        return out

    def _filter_stream_segment(self, segment: str) -> str:
        out: list[str] = []
        skip_vs = False
        for ch in segment:
            if skip_vs and ch in {"\uFE0F", "\uFE0E"}:
                skip_vs = False
                continue
            skip_vs = False

            if EMOJI_REGEX.match(ch):
                if ch in self._banned:
                    skip_vs = True
                    continue
                if self._allow_only is not None and ch not in self._allow_only:
                    skip_vs = True
                    continue
                if ch == self._last_emitted_emoji:
                    skip_vs = True
                    continue
                if self._kept_emojis >= self._max_emojis:
                    skip_vs = True
                    continue
                self._kept_emojis += 1
                self._last_emitted_emoji = ch
                out.append(ch)
            else:
                if not ch.isspace():
                    self._last_emitted_emoji = ""
                out.append(ch)
        return "".join(out)
