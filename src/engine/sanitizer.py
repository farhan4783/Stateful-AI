"""Syntax-aware output sanitizer and natural texting / emoji cadence calibrator."""

from __future__ import annotations

import json
import re
from typing import Iterable

from src.config import get_emoji_rules
from src.engine.state_machine import AffectiveState, PersonaStudioConfig, Stimulus

EMOJI_REGEX = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)

# Protected spans: fenced code blocks, inline code, URLs, double-quoted spans
PROTECTED_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`|https?://\S+|\"[^\"\n]+\")")


class OutputSanitizer:
    """Syntax-aware output calibrator enforcing emoji rules, tone lock, and texting rhythm."""

    def __init__(self) -> None:
        self.rules = get_emoji_rules()
        self.banned_corporate: set[str] = set(self.rules.get("banned_corporate_emojis", []))
        self.robotic_phrases: list[str] = self.rules.get("robotic_phrases_to_strip", [])
        self.density = self.rules.get("density", {})

    def sanitize(
        self,
        text: str,
        state: AffectiveState,
        stimulus: Stimulus,
        emoji_intensity: str = "normal",
        studio: PersonaStudioConfig | None = None,
    ) -> str:
        if state.crisis_active or stimulus.is_crisis:
            return self.rules.get("crisis_helpline_message", "").strip()

        cleaned = text.strip()
        if not cleaned:
            return cleaned

        active_studio = studio or state.persona_studio

        # Protect code blocks, inline code, URLs, and quoted spans from any casing/punctuation mutation
        placeholders: list[str] = []

        def _stash(match: re.Match[str]) -> str:
            idx = len(placeholders)
            placeholders.append(match.group(0))
            return f"__AURA_SPAN_{idx}__"

        masked = PROTECTED_SPAN_RE.sub(_stash, cleaned)

        # 1. Strip chained robotic assistant lead-ins
        masked = self._strip_robotic_phrases(masked)

        # 2. Deduplicate consecutive identical emojis
        masked = re.sub(r"(" + EMOJI_REGEX.pattern + r")\1+", r"\1", masked)

        # 3. Determine allowed emojis and cap (respecting Tone Lock & Persona Studio emoji_frequency)
        is_serious = stimulus.intent == "serious" or not stimulus.is_casual
        zero_emojis_requested = active_studio.emoji_frequency <= 0.05 or active_studio.tone_lock

        if is_serious or zero_emojis_requested:
            max_emojis = 0
            masked = self._enforce_emoji_rules(masked, max_emojis=max_emojis, banned=self.banned_corporate)
            masked = re.sub(r"[ \t]{2,}", " ", masked).strip()
            return self._restore_spans(masked, placeholders)

        if state.archetype_key == "guarded":
            max_emojis = int(self.density.get("max_emojis_guarded", 1))
            allowed_only = set(
                self.rules.get("archetype_emoji_overrides", {})
                .get("guarded", {})
                .get("allow_only", ["😐", "😶"])
            )
            masked = self._enforce_emoji_rules(
                masked, max_emojis=max_emojis, banned=self.banned_corporate, allow_only=allowed_only
            )
        else:
            base_max = int(self.density.get("max_emojis_casual", 2))
            if emoji_intensity == "low" or active_studio.emoji_frequency < 0.30:
                max_emojis = 1
            elif emoji_intensity == "expressive" or active_studio.emoji_frequency > 0.78:
                max_emojis = max(3, base_max + 1)
            else:
                max_emojis = base_max

            overrides = (
                self.rules.get("archetype_emoji_overrides", {})
                .get(state.archetype_key, {})
                .get("allow", [])
            )
            effective_banned = self.banned_corporate - set(overrides)
            masked = self._enforce_emoji_rules(masked, max_emojis=max_emojis, banned=effective_banned)

            if (
                not EMOJI_REGEX.search(masked)
                and active_studio.emoji_frequency >= 0.25
                and state.archetype_key in {"chill", "hyped", "playful", "empathetic"}
            ):
                fallback = self._pick_fallback_emoji(state.archetype_key)
                if fallback:
                    masked = self._append_reaction_emoji(masked, fallback)

        # 4. Syntax-aware casual casing (skip if formal/tone_lock)
        if (
            not active_studio.tone_lock
            and active_studio.formality < 0.45
            and state.archetype_key in {"chill", "empathetic"}
            and state.pad.arousal < 0.15
        ):
            masked = self._soften_casual_casing(masked)

        masked = re.sub(r"\.\s+(" + EMOJI_REGEX.pattern + r")", r" \1", masked)
        masked = re.sub(r"\s{2,}", " ", masked).strip()
        return self._restore_spans(masked, placeholders)

    @staticmethod
    def _restore_spans(text: str, placeholders: list[str]) -> str:
        for idx, original in enumerate(placeholders):
            text = text.replace(f"__AURA_SPAN_{idx}__", original)
        return text

    def sanitize_logical_bubbles(
        self,
        raw_text: str,
        state: AffectiveState,
        stimulus: Stimulus,
        emoji_intensity: str = "normal",
        studio: PersonaStudioConfig | None = None,
        double_text: bool = False,
    ) -> tuple[str, list[str]]:
        """Support structured JSON {"messages": [...]} output or punctuation-aware double-texting."""
        stripped = raw_text.strip()
        if stripped.startswith("{") and '"messages"' in stripped:
            try:
                payload = json.loads(stripped)
                msgs = payload.get("messages")
                if isinstance(msgs, list) and all(isinstance(x, str) for x in msgs) and msgs:
                    calibrated = [
                        self.sanitize(
                            m,
                            state,
                            stimulus,
                            emoji_intensity=emoji_intensity,
                            studio=studio,
                        )
                        for m in msgs
                        if m.strip()
                    ]
                    if calibrated:
                        combined = " ".join(calibrated)
                        return combined, calibrated if double_text else [combined]
            except Exception:
                pass

        sanitized = self.sanitize(
            raw_text,
            state,
            stimulus,
            emoji_intensity=emoji_intensity,
            studio=studio,
        )
        bubbles = (
            self.split_double_text(sanitized, state, stimulus)
            if double_text
            else [sanitized]
        )
        return sanitized, bubbles

    @staticmethod
    def split_double_text(
        text: str,
        state: AffectiveState,
        stimulus: Stimulus,
    ) -> list[str]:
        """Split casual high-arousal or multi-clause replies into human-like text bubbles."""
        if (
            state.crisis_active
            or stimulus.is_crisis
            or stimulus.intent == "serious"
            or not stimulus.is_casual
            or state.archetype_key == "guarded"
            or "```" in text
        ):
            return [text]

        if len(text) < 38:
            return [text]

        parts = re.split(r"(?<=[!?])\s+(?=[A-Za-z0-9])", text.strip())
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) <= 1:
            return [text]
        if len(parts) > 3:
            return [parts[0], " ".join(parts[1:])]
        return parts

    def _strip_robotic_phrases(self, text: str) -> str:
        result = text
        changed = True
        while changed:
            changed = False
            for phrase in self.robotic_phrases:
                pattern = re.compile(r"^\s*" + re.escape(phrase) + r"\s*", re.IGNORECASE)
                updated = pattern.sub("", result)
                if updated != result:
                    result = updated
                    changed = True
        return result.strip()

    @staticmethod
    def _enforce_emoji_rules(
        text: str,
        max_emojis: int,
        banned: Iterable[str],
        allow_only: set[str] | None = None,
    ) -> str:
        banned_set = set(banned)
        kept_count = 0
        out_chars: list[str] = []
        skip_next_vs = False

        for ch in text:
            if skip_next_vs and ch in {"\uFE0F", "\uFE0E"}:
                skip_next_vs = False
                continue
            skip_next_vs = False

            if EMOJI_REGEX.match(ch):
                if ch in banned_set:
                    skip_next_vs = True
                    continue
                if allow_only is not None and ch not in allow_only:
                    skip_next_vs = True
                    continue
                if kept_count >= max_emojis:
                    skip_next_vs = True
                    continue
                kept_count += 1
                out_chars.append(ch)
            else:
                out_chars.append(ch)

        return "".join(out_chars)

    @staticmethod
    def _pick_fallback_emoji(archetype_key: str) -> str:
        defaults = {
            "chill": "😌",
            "hyped": "🔥",
            "playful": "👀",
            "empathetic": "🫂",
        }
        return defaults.get(archetype_key, "")

    @staticmethod
    def _append_reaction_emoji(text: str, emoji: str) -> str:
        if text.endswith("."):
            return f"{text[:-1]} {emoji}"
        return f"{text} {emoji}"

    @staticmethod
    def _soften_casual_casing(text: str) -> str:
        if not text:
            return text
        casual_starters = {
            "that", "yeah", "yes", "honestly", "wait", "oh", "hey", "heyyy", "yo",
            "man", "sounds", "looks", "sure", "no", "totally", "same", "fair",
            "got", "okay", "ok", "alright", "actually", "good", "easy", "short",
            "depends", "if", "aw", "aww", "ugh", "hmm", "oof", "nice", "real",
        }
        first_word = re.split(r"[\s,!?]+", text, maxsplit=1)[0]
        if first_word.lower() in casual_starters and not (len(first_word) > 1 and first_word.isupper()):
            return text[0].lower() + text[1:]
        return text
