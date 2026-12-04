"""Fast emotion, arousal, intent, and crisis stimulus classifier."""

from __future__ import annotations

import json
import re
from typing import Any

from src.config import get_emotion_profiles
from src.engine.state_machine import Stimulus, clamp

# High-recall crisis phrases that immediately bypass playful persona.
CRISIS_PATTERNS = [
    r"\bkill myself\b",
    r"\bwant to die\b",
    r"\bend my life\b",
    r"\bsuicid(e|al)\b",
    r"\bself[- ]?harm\b",
    r"\bcut(ting)? myself\b",
    r"\bno reason to live\b",
    r"\bdon'?t want to be here anymore\b",
]

HOSTILE_WORDS = {
    "shut up", "useless", "stupid", "idiot", "trash", "garbage", "hate you",
    "annoying", "dumb", "pathetic", "cringe", "f***", "fuck you", "stfu",
}

HYPE_WORDS = {
    "passed", "promoted", "got the job", "won", "accepted", "lets go", "let's go",
    "omg", "amazing", "awesome", "hyped", "excited", "yay", "woohoo", "finally",
    "crushed it", "nailed it", "dream come true",
}

VENTING_WORDS = {
    "exhausted", "drained", "tired", "rough day", "bad day", "stressed", "overwhelmed",
    "burned out", "burnt out", "anxious", "sad", "crying", "cried", "lonely", "heartbroken",
    "failed", "bombed", "blamed me", "unfair", "depressed", "hopeless", "struggling",
}

PRAISE_WORDS = {
    "thank you", "thanks", "appreciate", "love talking", "you're the best", "helpful",
    "you get me", "glad i talked", "bestie", "bro", "goat", "legend",
}

BANTER_WORDS = {
    "lmao", "lmfao", "lol", "bruh", "bro what", "no way", "deadass", "fr",
    "roast", "jk", "kidding", "wild", "chaotic", "unhinged", "tea", "spill",
}

SERIOUS_TECH_WORDS = {
    "algorithm", "sql", "python", "javascript", "docker", "kubernetes", "contract",
    "legal", "medical", "diagnosis", "tax", "equation", "theorem", "architecture",
    "debug", "stack trace", "exception", "api endpoint",
}


class StimulusClassifier:
    """Hybrid heuristic + optional LLM micro-classifier for affective state updates."""

    def __init__(self) -> None:
        self.profiles = get_emotion_profiles()
        physics = self.profiles["physics"]
        self.rapport_gain = float(physics["rapport_gain_positive"])
        self.rapport_loss = float(physics["rapport_loss_hostile"])

    def classify_heuristic(self, text: str) -> Stimulus:
        cleaned = text.strip()
        lower = cleaned.lower()

        # 1. Crisis Safety Check (highest priority)
        for pattern in CRISIS_PATTERNS:
            if re.search(pattern, lower):
                return Stimulus(
                    delta_pleasure=-0.5,
                    delta_arousal=-0.4,
                    delta_dominance=-0.3,
                    intent="crisis",
                    rapport_delta=0.0,
                    is_crisis=True,
                    is_casual=False,
                    confidence=0.99,
                    reason="Crisis safety pattern detected",
                )

        # Punctuation & casing cues
        exclamations = cleaned.count("!")
        questions = cleaned.count("?")
        caps_ratio = sum(1 for c in cleaned if c.isupper()) / max(len(cleaned), 1)
        is_shouty = caps_ratio > 0.45 and len(cleaned) >= 6

        # Emoji cues in user input
        positive_emojis = any(e in cleaned for e in ["😂", "🤣", "🥳", "🔥", "❤️", "🙌", "😊", "🥹", "✨"])
        negative_emojis = any(e in cleaned for e in ["😢", "😭", "💔", "😞", "😔", "😡", "🤬"])
        banter_emojis = any(e in cleaned for e in ["💀", "👀", "🙃", "😏", "🤡"])

        # 2. Hostility check
        if any(w in lower for w in HOSTILE_WORDS):
            return Stimulus(
                delta_pleasure=-0.85,
                delta_arousal=0.45,
                delta_dominance=0.35,
                intent="hostile",
                rapport_delta=-self.rapport_loss,
                is_casual=True,
                confidence=0.88,
                reason="Hostile or dismissive tone detected",
            )

        # 3. Serious / technical / factual query check
        if any(w in lower for w in SERIOUS_TECH_WORDS) or len(cleaned) > 260:
            return Stimulus(
                delta_pleasure=0.05,
                delta_arousal=-0.10,
                delta_dominance=0.15,
                intent="serious",
                rapport_delta=0.01,
                is_casual=False,
                confidence=0.80,
                reason="Serious or technical inquiry detected",
            )

        # 4. Hype / Celebration
        if any(w in lower for w in HYPE_WORDS) or (is_shouty and exclamations >= 1) or (exclamations >= 2 and positive_emojis):
            return Stimulus(
                delta_pleasure=0.85,
                delta_arousal=0.90,
                delta_dominance=0.45,
                intent="hype",
                rapport_delta=self.rapport_gain,
                is_casual=True,
                confidence=0.88,
                reason="High-energy excitement or celebration",
            )

        # 5. Venting / Sadness / Stress
        if any(w in lower for w in VENTING_WORDS) or negative_emojis:
            return Stimulus(
                delta_pleasure=-0.30,
                delta_arousal=-0.65,
                delta_dominance=-0.35,
                intent="venting",
                rapport_delta=self.rapport_gain,  # Vulnerability builds closeness
                is_casual=True,
                confidence=0.86,
                reason="Emotional vulnerability or venting detected",
            )

        # 6. Banter / Playful teasing
        if any(w in lower for w in BANTER_WORDS) or banter_emojis:
            return Stimulus(
                delta_pleasure=0.35,
                delta_arousal=0.55,
                delta_dominance=0.50,
                intent="banter",
                rapport_delta=self.rapport_gain * 0.8,
                is_casual=True,
                confidence=0.82,
                reason="Playful slang or banter markers",
            )

        # 7. Warm praise / gratitude
        if any(w in lower for w in PRAISE_WORDS) or positive_emojis:
            return Stimulus(
                delta_pleasure=0.50,
                delta_arousal=0.20,
                delta_dominance=0.15,
                intent="praise",
                rapport_delta=self.rapport_gain,
                is_casual=True,
                confidence=0.80,
                reason="Warmth or appreciation expressed",
            )

        # 8. Default casual chat
        arousal_bump = 0.12 if (exclamations > 0 or questions > 1) else -0.05
        return Stimulus(
            delta_pleasure=0.15,
            delta_arousal=arousal_bump,
            delta_dominance=0.05,
            intent="casual",
            rapport_delta=0.02,
            is_casual=True,
            confidence=0.70,
            reason="Everyday casual conversation",
        )

    @staticmethod
    def build_llm_classifier_prompt(text: str) -> str:
        return (
            "Analyze the user message for emotional state update. "
            "Return ONLY valid JSON with keys: "
            "delta_pleasure (-1..1), delta_arousal (-1..1), delta_dominance (-1..1), "
            "intent (casual|hype|venting|banter|serious|praise|hostile|crisis), "
            "is_casual (boolean), reason (short string).\n\n"
            f"User message: {json.dumps(text)}"
        )

    def parse_llm_classification(self, raw_json: str, fallback_text: str) -> Stimulus:
        heuristic = self.classify_heuristic(fallback_text)
        if heuristic.is_crisis:
            return heuristic
        try:
            match = re.search(r"\{.*\}", raw_json, re.DOTALL)
            payload: dict[str, Any] = json.loads(match.group(0) if match else raw_json)
            intent = str(payload.get("intent", heuristic.intent)).lower()
            if intent == "crisis":
                return Stimulus(
                    delta_pleasure=-0.5,
                    delta_arousal=-0.4,
                    delta_dominance=-0.3,
                    intent="crisis",
                    rapport_delta=0.0,
                    is_crisis=True,
                    is_casual=False,
                    confidence=0.95,
                    reason=str(payload.get("reason", "Crisis detected by classifier")),
                )
            rapport_delta = (
                -self.rapport_loss
                if intent == "hostile"
                else self.rapport_gain
                if intent in {"hype", "venting", "praise", "banter"}
                else 0.02
            )
            return Stimulus(
                delta_pleasure=clamp(float(payload.get("delta_pleasure", heuristic.delta_pleasure))),
                delta_arousal=clamp(float(payload.get("delta_arousal", heuristic.delta_arousal))),
                delta_dominance=clamp(float(payload.get("delta_dominance", heuristic.delta_dominance))),
                intent=intent,
                rapport_delta=rapport_delta,
                is_crisis=False,
                is_casual=bool(payload.get("is_casual", intent != "serious")),
                confidence=0.90,
                reason=str(payload.get("reason", "LLM-classified stimulus")),
            )
        except Exception:
            return heuristic
