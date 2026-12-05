"""Fast emotion, arousal, intent, question-type, and crisis stimulus classifier."""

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

HOSTILE_TERMS = [
    "shut up", "useless", "stupid", "idiot", "trash", "garbage", "hate you",
    "annoying", "dumb", "pathetic", "cringe", "fuck you", "stfu",
]

HYPE_TERMS = [
    "passed", "promoted", "got the job", "got the offer", "offer letter", "won",
    "accepted", "lets go", "let's go", "omg", "amazing", "awesome", "hyped",
    "excited", "yay", "woohoo", "finally", "crushed it", "nailed it", "dream come true",
]

VENTING_TERMS = [
    "exhausted", "drained", "tired", "rough day", "bad day", "stressed", "stressing",
    "overwhelmed", "burned out", "burnt out", "anxious", "sad", "crying", "cried",
    "lonely", "heartbroken", "failed", "bombed", "blamed me", "unfair", "depressed",
    "hopeless", "struggling", "miserable", "burnt",
]

PRAISE_TERMS = [
    "thank you", "thanks", "appreciate", "love talking", "you're the best", "helpful",
    "you get me", "glad i talked", "bestie", "goat", "legend",
]

BANTER_TERMS = [
    "lmao", "lmfao", "lol", "bruh", "bro what", "no way", "deadass", "fr",
    "roast", "jk", "kidding", "wild", "chaotic", "unhinged", "spill the tea",
]

SERIOUS_TECH_TERMS = [
    "algorithm", "sql", "python", "javascript", "typescript", "docker", "kubernetes",
    "contract", "legal", "medical", "diagnosis", "tax", "equation", "theorem",
    "architecture", "debug", "stack trace", "exception", "api endpoint", "asyncio",
    "database", "tcp", "udp", "memory leak", "compiler", "neural network",
]


def _contains_any_term(lower_text: str, terms: list[str]) -> bool:
    """Match whole words/phrases using word boundaries so 'fr' never matches 'from'."""
    for term in terms:
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, lower_text):
            return True
    return False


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

        exclamations = cleaned.count("!")
        questions = cleaned.count("?")
        caps_ratio = sum(1 for c in cleaned if c.isupper()) / max(len(cleaned), 1)
        is_shouty = caps_ratio > 0.45 and len(cleaned) >= 6

        positive_emojis = any(e in cleaned for e in ["😂", "🤣", "🥳", "🔥", "❤️", "🙌", "😊", "🥹", "✨"])
        negative_emojis = any(e in cleaned for e in ["😢", "😭", "💔", "😞", "😔", "😡", "🤬"])
        banter_emojis = any(e in cleaned for e in ["💀", "👀", "🙃", "😏", "🤡"])

        # 2. Hostility check
        if _contains_any_term(lower, HOSTILE_TERMS):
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

        # 3. Venting / Sadness / Stress (checked BEFORE tech words so "python is stressing me out" is venting)
        if _contains_any_term(lower, VENTING_TERMS) or negative_emojis:
            return Stimulus(
                delta_pleasure=-0.30,
                delta_arousal=-0.65,
                delta_dominance=-0.35,
                intent="venting",
                rapport_delta=self.rapport_gain,
                is_casual=True,
                confidence=0.86,
                reason="Emotional vulnerability or venting detected",
            )

        # 4. Hype / Celebration
        if (
            _contains_any_term(lower, HYPE_TERMS)
            or (is_shouty and exclamations >= 1)
            or (exclamations >= 2 and positive_emojis)
        ):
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

        # 5. Serious / technical / long factual query check
        if _contains_any_term(lower, SERIOUS_TECH_TERMS) or len(cleaned) > 260:
            return Stimulus(
                delta_pleasure=0.05,
                delta_arousal=-0.10,
                delta_dominance=0.15,
                intent="serious",
                rapport_delta=0.01,
                is_casual=False,
                confidence=0.82,
                reason="Serious or technical inquiry detected",
            )

        # 6. Banter / Playful teasing
        if _contains_any_term(lower, BANTER_TERMS) or banter_emojis:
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
        if _contains_any_term(lower, PRAISE_TERMS) or positive_emojis:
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

        # 8. Default casual chat (including casual questions!)
        arousal_bump = 0.12 if (exclamations > 0 or questions > 0) else -0.05
        is_q = questions > 0 or bool(
            re.match(r"^(what|why|how|who|where|when|should|can|could|suggest|recommend|tell me)\b", lower)
        )
        return Stimulus(
            delta_pleasure=0.15,
            delta_arousal=arousal_bump,
            delta_dominance=0.05,
            intent="casual",
            rapport_delta=0.02,
            is_casual=True,
            confidence=0.75,
            reason="Casual question" if is_q else "Everyday casual conversation",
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
