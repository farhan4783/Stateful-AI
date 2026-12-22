"""Multi-dimensional context-aware emotion & user-vs-assistant affect classifier with negation, sarcasm, and turn context."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.config import get_emotion_profiles
from src.engine.safety import SafetyGate
from src.engine.state_machine import AffectiveState, Stimulus, clamp

NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|never|neither|no longer|stopped feeling|ain't|isn't|aren't|wasn't|weren't|don't|didn't|hardly|barely)\s+(?:really\s+|super\s+|very\s+|too\s+)?(?:[a-z]+\s+(?:or|nor)\s+)?$"
)

HOSTILE_TERMS = [
    "shut up", "useless", "stupid", "idiot", "trash", "garbage", "hate you",
    "annoying", "dumb", "pathetic", "cringe", "fuck you", "stfu",
]

HYPE_TERMS = [
    "passed", "promoted", "got the job", "got the offer", "offer letter", "won",
    "accepted", "lets go", "let's go", "omg", "amazing", "awesome", "hyped",
    "excited", "yay", "woohoo", "finally", "crushed it", "nailed it",
    "dream come true", "completed my project", "finished my project", "got the internship",
    "landed", "first place",
    "maza aa gaya", "bohot badhiya", "kamaal", "jeet gaya",
    "qué genial", "increíble", "lo logré",
    "génial", "trop bien", "j'ai réussi",
]

VENTING_TERMS = [
    "exhausted", "drained", "tired", "rough day", "bad day", "stressed", "stressing",
    "overwhelmed", "burned out", "burnt out", "anxious", "sad", "crying", "cried",
    "lonely", "heartbroken", "failed", "bombed", "blamed me", "unfair", "depressed",
    "hopeless", "struggling", "miserable", "burnt", "nobody cared", "disappointed",
    "crashed", "ruined", "horrible", "awful", "frustrated", "didn't even read",
    "thak gaya", "bohot tension", "pareshan", "bekar din", "bura lag raha",
    "qué cansado", "estoy agotado", "día horrible", "triste",
    "je suis épuisé", "fatigué", "journée horrible",
]

CALM_RELIEF_TERMS = [
    "feeling better", "feel better", "much calmer", "relieved", "doing okay",
    "all good now", "worked out", "sorted out", "calm now",
]

FEAR_WORRY_TERMS = [
    "worried", "nervous", "scared", "terrified", "panicking", "panic", "dreading", "afraid",
]

HOPE_TERMS = [
    "hopeful", "optimistic", "looking forward", "fingers crossed", "feeling confident",
]

PRAISE_TERMS = [
    "thank you", "thanks", "appreciate", "love talking", "you're the best", "helpful",
    "you get me", "glad i talked", "bestie", "goat", "legend",
]

BANTER_TERMS = [
    "lmao", "lmfao", "lol", "bruh", "bro what", "no way", "deadass", "fr",
    "roast", "jk", "kidding", "wild", "chaotic", "unhinged", "spill the tea",
    "pagal", "scene kya hai", "jaja", "jajaja", "no manches", "mdr", "ptdr",
]

MULTILINGUAL_MARKERS: dict[str, list[str]] = {
    "hinglish": ["yaar", "bhai", "kya haal", "kaise ho", "theek hai", "maza aa gaya", "thak gaya", "pareshan", "bohot", "scene kya hai", "jeet gaya"],
    "es": ["qué tal", "hola", "jaja", "jajaja", "no manches", "amigo", "qué genial", "estoy agotado", "lo logré", "triste"],
    "fr": ["ça va", "salut", "mdr", "ptdr", "mon ami", "génial", "trop bien", "fatigué", "j'ai réussi", "épuisé"],
}


def detect_language(lower_text: str) -> str:
    for lang, markers in MULTILINGUAL_MARKERS.items():
        if any(re.search(rf"\b{re.escape(m)}\b", lower_text) for m in markers):
            return lang
    return "en"

SERIOUS_TECH_TERMS = [
    "algorithm", "sql", "python", "javascript", "typescript", "docker", "kubernetes",
    "contract", "legal", "medical", "diagnosis", "tax", "equation", "theorem",
    "architecture", "debug", "stack trace", "exception", "api endpoint", "asyncio",
    "database", "tcp", "udp", "memory leak", "compiler", "neural network", "transformer",
    "graphql", "rest api", "big-o", "recursion", "fine-tuning", "rag",
]

SARCASM_POSITIVE_WORDS = ["great", "wonderful", "fantastic", "awesome", "perfect", "lovely", "brilliant"]
SARCASM_NEGATIVE_CUES = [
    "crash", "crashed", "broke", "broken", "flat tire", "failed", "bug", "error",
    "lost", "stuck", "late", "spam", "down again", "ruined", "missed",
]


def _find_non_negated_terms(lower_text: str, terms: list[str]) -> list[str]:
    """Match whole words/phrases while filtering out negated occurrences like 'not stressed'."""
    matched: list[str] = []
    for term in terms:
        pattern = re.compile(r"\b" + re.escape(term) + r"\b")
        for m in pattern.finditer(lower_text):
            prefix = lower_text[max(0, m.start() - 32) : m.start()]
            if not NEGATION_PREFIX_RE.search(prefix):
                matched.append(term)
                break
    return matched


def _detect_sarcasm(cleaned: str, lower_text: str) -> bool:
    has_pos = any(re.search(rf"\b{w}\b", lower_text) for w in SARCASM_POSITIVE_WORDS)
    has_neg_event = any(re.search(rf"\b{re.escape(w)}\b", lower_text) for w in SARCASM_NEGATIVE_CUES)
    has_eye_roll = any(e in cleaned for e in ["🙄", "😒", "😑", "🙃"])
    return (has_pos and has_neg_event) or (has_pos and has_eye_roll)


@dataclass
class UserAffectAnalysis:
    """Structured multi-dimensional analysis of the user's emotional state."""

    primary_emotion: str = "neutral"
    secondary_emotion: str | None = None
    valence: float = 0.0
    arousal: float = 0.0
    intensity: float = 0.35
    intent: str = "casual"
    context: str = "general_chat"
    needs: list[str] = field(default_factory=list)
    confidence: float = 0.70
    detected_language: str = "en"

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_emotion": self.primary_emotion,
            "secondary_emotion": self.secondary_emotion,
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "intensity": round(self.intensity, 3),
            "intent": self.intent,
            "context": self.context,
            "needs": self.needs,
            "confidence": round(self.confidence, 3),
            "detected_language": self.detected_language,
        }


@dataclass
class AssistantExpressionTarget:
    """Separates how Aura chooses to express itself from what the user feels."""

    mode: str = "warm_casual"
    warmth: float = 0.75
    directness: float = 0.65
    energy: float = 0.45

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "warmth": round(self.warmth, 3),
            "directness": round(self.directness, 3),
            "energy": round(self.energy, 3),
        }


class StimulusClassifier:
    """Multi-dimensional affect analyzer producing separate user_affect and assistant_expression."""

    def __init__(self) -> None:
        self.profiles = get_emotion_profiles()
        physics = self.profiles["physics"]
        self.rapport_gain = float(physics["rapport_gain_positive"])
        self.rapport_loss = float(physics["rapport_loss_hostile"])

    def analyze_multidimensional(
        self,
        text: str,
        previous_state: AffectiveState | None = None,
        recent_history: list[dict[str, str]] | None = None,
    ) -> tuple[UserAffectAnalysis, AssistantExpressionTarget, Stimulus]:
        ua, ae, stim = self._analyze_core(text, previous_state=previous_state, recent_history=recent_history)
        ua.detected_language = detect_language(text.lower())
        return ua, ae, stim

    def _analyze_core(
        self,
        text: str,
        previous_state: AffectiveState | None = None,
        recent_history: list[dict[str, str]] | None = None,
    ) -> tuple[UserAffectAnalysis, AssistantExpressionTarget, Stimulus]:
        cleaned = text.strip()
        lower = cleaned.lower()
        word_count = len(cleaned.split())

        safety = SafetyGate().check_input(cleaned)
        if safety.crisis_triggered:
            ua = UserAffectAnalysis(
                primary_emotion="severe_distress",
                valence=-1.0,
                arousal=-0.4,
                intensity=1.0,
                intent="crisis",
                context="crisis_safety",
                needs=["immediate_support", "crisis_resources"],
                confidence=0.99,
            )
            ae = AssistantExpressionTarget(mode="crisis_care", warmth=0.90, directness=0.85, energy=0.20)
            stim = Stimulus(
                delta_pleasure=-0.5,
                delta_arousal=-0.4,
                delta_dominance=-0.3,
                intent="crisis",
                rapport_delta=0.0,
                is_crisis=True,
                is_casual=False,
                intensity=1.0,
                confidence=0.99,
                reason="Crisis safety pattern detected",
            )
            return ua, ae, stim

        exclamations = cleaned.count("!")
        questions = cleaned.count("?")
        caps_ratio = sum(1 for c in cleaned if c.isupper()) / max(len(cleaned), 1)
        is_shouty = caps_ratio > 0.45 and len(cleaned) >= 6

        positive_emojis = any(e in cleaned for e in ["😂", "🤣", "🥳", "🔥", "❤️", "🙌", "😊", "🥹", "✨"])
        negative_emojis = any(e in cleaned for e in ["😢", "😭", "💔", "😞", "😔", "😡", "🤬", "🙄", "😒"])
        banter_emojis = any(e in cleaned for e in ["💀", "👀", "🙃", "😏", "🤡"])

        # Contrastive clause weighting: text after "but / however / though" carries final emotional weight
        sarcastic = _detect_sarcasm(cleaned, lower)
        hype_hits = _find_non_negated_terms(lower, HYPE_TERMS)
        vent_hits = _find_non_negated_terms(lower, VENTING_TERMS)
        hostile_hits = _find_non_negated_terms(lower, HOSTILE_TERMS)
        tech_hits = _find_non_negated_terms(lower, SERIOUS_TECH_TERMS)
        banter_hits = _find_non_negated_terms(lower, BANTER_TERMS)
        praise_hits = _find_non_negated_terms(lower, PRAISE_TERMS)
        relief_hits = _find_non_negated_terms(lower, CALM_RELIEF_TERMS)
        fear_hits = _find_non_negated_terms(lower, FEAR_WORRY_TERMS)
        hope_hits = _find_non_negated_terms(lower, HOPE_TERMS)

        # Contrastive clause resolution (e.g. "I failed my test, but I'm feeling hopeful about next week")
        contrast_split = re.split(r"\b(?:but|however|though|yet)\b", lower, maxsplit=1)
        trailing_clause = contrast_split[1].strip() if len(contrast_split) == 2 else ""
        trailing_hope = bool(trailing_clause and _find_non_negated_terms(trailing_clause, HOPE_TERMS))
        trailing_relief = bool(trailing_clause and _find_non_negated_terms(trailing_clause, CALM_RELIEF_TERMS))

        has_hype = (bool(hype_hits) or (is_shouty and exclamations >= 1) or (exclamations >= 2 and positive_emojis)) and not sarcastic
        has_vent = (bool(vent_hits) or negative_emojis or sarcastic) and not (trailing_hope or trailing_relief)
        has_fear = bool(fear_hits) and not (trailing_hope or trailing_relief)
        has_hostile = bool(hostile_hits)
        has_tech = bool(tech_hits) or len(cleaned) > 260
        has_banter = bool(banter_hits) or banter_emojis
        has_praise = bool(praise_hits) or positive_emojis

        # Conversational continuity: follow-up explanation right after a venting turn
        prev_was_venting = bool(previous_state and previous_state.last_intent == "venting")
        if (
            not has_hype
            and not has_hostile
            and not has_tech
            and not has_banter
            and prev_was_venting
            and not relief_hits
            and word_count >= 4
            and questions == 0
        ):
            if any(k in lower for k in ["he ", "she ", "they ", "boss", "manager", "nobody", "still", "because", "even"]):
                has_vent = True

        context = "general_chat"
        if any(k in lower for k in ["project", "startup", "app", "work", "boss", "manager", "job", "internship", "exam", "report"]):
            context = "work_or_achievement"
        elif has_tech:
            context = "technical_inquiry"

        # 0. Sarcastic frustration / irony
        if sarcastic:
            ua = UserAffectAnalysis(
                primary_emotion="frustration_sarcasm",
                valence=-0.55,
                arousal=0.35,
                intensity=0.72,
                intent="venting",
                context=context,
                needs=["empathy", "grounded_wit"],
                confidence=0.87,
            )
            ae = AssistantExpressionTarget(mode="empathetic_solidarity", warmth=0.82, directness=0.70, energy=0.38)
            stim = Stimulus(
                delta_pleasure=-0.25, delta_arousal=-0.35, delta_dominance=-0.15,
                intent="venting", rapport_delta=self.rapport_gain, is_casual=True,
                intensity=0.72, confidence=0.87,
                reason="Sarcastic frustration over negative event detected",
            )
            return ua, ae, stim

        # 1. Mixed-emotion detection: Accomplishment + Exhaustion / Disappointment
        if has_hype and has_vent:
            if any(k in lower for k in ["nobody cared", "disappointed", "ignored", "didn't care"]):
                ua = UserAffectAnalysis(
                    primary_emotion="disappointment",
                    secondary_emotion="pride",
                    valence=-0.35,
                    arousal=-0.25,
                    intensity=0.80,
                    intent="mixed_venting",
                    context=context,
                    needs=["validation", "acknowledgement"],
                    confidence=0.90,
                )
                ae = AssistantExpressionTarget(mode="validating_encouragement", warmth=0.92, directness=0.60, energy=0.35)
                stim = Stimulus(
                    delta_pleasure=-0.25, delta_arousal=-0.35, delta_dominance=-0.15,
                    intent="venting", rapport_delta=self.rapport_gain, is_casual=True,
                    intensity=0.80, confidence=0.90,
                    reason="Mixed emotion: pride tempered by disappointment",
                )
                return ua, ae, stim

            ua = UserAffectAnalysis(
                primary_emotion="exhaustion",
                secondary_emotion="relief_accomplishment",
                valence=0.10,
                arousal=-0.50,
                intensity=0.78,
                intent="mixed_accomplishment_exhaustion",
                context=context,
                needs=["acknowledgement", "emotional_support", "rest_encouragement"],
                confidence=0.91,
            )
            ae = AssistantExpressionTarget(mode="proud_gentle_comfort", warmth=0.92, directness=0.55, energy=0.32)
            stim = Stimulus(
                delta_pleasure=0.22, delta_arousal=-0.55, delta_dominance=-0.10,
                intent="venting", rapport_delta=self.rapport_gain, is_casual=True,
                intensity=0.78, confidence=0.91,
                reason="Mixed emotion: major accomplishment alongside physical/mental exhaustion",
            )
            return ua, ae, stim

        # 2. Explicit hope / resilience after setback
        if hope_hits or trailing_hope:
            ua = UserAffectAnalysis(
                primary_emotion="hope_optimism",
                secondary_emotion="setback_resilience" if vent_hits else None,
                valence=0.55,
                arousal=0.30,
                intensity=0.65,
                intent="casual",
                context=context,
                needs=["encouragement", "momentum"],
                confidence=0.86,
            )
            ae = AssistantExpressionTarget(mode="encouraging_warmth", warmth=0.86, directness=0.68, energy=0.62)
            stim = Stimulus(
                delta_pleasure=0.45, delta_arousal=0.25, delta_dominance=0.20,
                intent="casual", rapport_delta=self.rapport_gain, is_casual=True,
                intensity=0.65, confidence=0.86,
                reason="Prospect-based hope or optimism detected",
            )
            return ua, ae, stim

        # 3. Prospect-based Fear / Worry / Apprehension
        if has_fear:
            ua = UserAffectAnalysis(
                primary_emotion="apprehension_worry",
                valence=-0.50,
                arousal=0.35,
                intensity=0.72,
                intent="venting",
                context=context,
                needs=["reassurance", "grounding"],
                confidence=0.86,
            )
            ae = AssistantExpressionTarget(mode="reassuring_grounded", warmth=0.90, directness=0.62, energy=0.32)
            stim = Stimulus(
                delta_pleasure=-0.20, delta_arousal=-0.45, delta_dominance=-0.20,
                intent="venting", rapport_delta=self.rapport_gain, is_casual=True,
                intensity=0.72, confidence=0.86,
                reason="Prospect-based worry or apprehension detected",
            )
            return ua, ae, stim

        # 4. Explicit relief / negated distress recovery
        if relief_hits or (not has_vent and re.search(r"\bnot\s+(?:stressed|anxious|sad|tired|exhausted|upset)\b", lower)):
            ua = UserAffectAnalysis(
                primary_emotion="relief_calm",
                valence=0.45,
                arousal=-0.20,
                intensity=0.55,
                intent="casual",
                context="emotional_recovery",
                needs=["warm_affirmation"],
                confidence=0.84,
            )
            ae = AssistantExpressionTarget(mode="warm_grounded", warmth=0.84, directness=0.65, energy=0.42)
            stim = Stimulus(
                delta_pleasure=0.35, delta_arousal=-0.10, delta_dominance=0.15,
                intent="casual", rapport_delta=0.03, is_casual=True,
                intensity=0.55, confidence=0.84,
                reason="Emotional relief or negated distress detected",
            )
            return ua, ae, stim

        # 3. Hostility
        if has_hostile:
            ua = UserAffectAnalysis(
                primary_emotion="anger_frustration",
                valence=-0.85,
                arousal=0.65,
                intensity=0.82,
                intent="hostile",
                context="interpersonal_friction",
                needs=["calm_boundary"],
                confidence=0.88,
            )
            ae = AssistantExpressionTarget(mode="calm_boundary", warmth=0.25, directness=0.90, energy=0.30)
            stim = Stimulus(
                delta_pleasure=-0.80, delta_arousal=0.35, delta_dominance=0.40,
                intent="hostile", rapport_delta=-self.rapport_loss, is_casual=True,
                intensity=0.82, confidence=0.88,
                reason="Hostile or dismissive tone directed at assistant",
            )
            return ua, ae, stim

        # 4. Venting / Distress
        if has_vent:
            ua = UserAffectAnalysis(
                primary_emotion="distress_fatigue",
                valence=-0.65,
                arousal=-0.45,
                intensity=0.76,
                intent="venting",
                context=context,
                needs=["empathy", "listening"],
                confidence=0.86,
            )
            ae = AssistantExpressionTarget(mode="empathetic_support", warmth=0.94, directness=0.50, energy=0.25)
            stim = Stimulus(
                delta_pleasure=-0.25, delta_arousal=-0.65, delta_dominance=-0.30,
                intent="venting", rapport_delta=self.rapport_gain, is_casual=True,
                intensity=0.76, confidence=0.86,
                reason="Emotional vulnerability or distress expressed",
            )
            return ua, ae, stim

        # 5. Hype / Major celebration
        if has_hype:
            is_major = any(k in lower for k in ["offer", "job", "internship", "passed", "promoted", "completed", "finished", "won", "first place"])
            intensity = 0.90 if (is_major or is_shouty) else 0.58
            ua = UserAffectAnalysis(
                primary_emotion="excitement_pride",
                valence=0.88,
                arousal=0.85,
                intensity=intensity,
                intent="hype",
                context=context,
                needs=["celebration", "shared_joy"],
                confidence=0.88,
            )
            ae = AssistantExpressionTarget(mode="celebratory_hype", warmth=0.88, directness=0.70, energy=0.92)
            stim = Stimulus(
                delta_pleasure=0.85, delta_arousal=0.90, delta_dominance=0.45,
                intent="hype", rapport_delta=self.rapport_gain, is_casual=True,
                intensity=intensity, confidence=0.88,
                reason="High-energy milestone or celebration",
            )
            return ua, ae, stim

        # 6. Serious / Technical inquiry
        if has_tech:
            ua = UserAffectAnalysis(
                primary_emotion="curiosity_focus",
                valence=0.05,
                arousal=0.10,
                intensity=0.45,
                intent="serious",
                context="technical_inquiry",
                needs=["accurate_answer", "clarity"],
                confidence=0.84,
            )
            ae = AssistantExpressionTarget(mode="crisp_helpful", warmth=0.60, directness=0.92, energy=0.45)
            stim = Stimulus(
                delta_pleasure=0.05, delta_arousal=-0.10, delta_dominance=0.15,
                intent="serious", rapport_delta=0.01, is_casual=False,
                intensity=0.45, confidence=0.84,
                reason="Serious or technical inquiry requiring clarity",
            )
            return ua, ae, stim

        # 7. Banter / Playful
        if has_banter:
            ua = UserAffectAnalysis(
                primary_emotion="amusement",
                valence=0.45,
                arousal=0.55,
                intensity=0.62,
                intent="banter",
                context="playful_banter",
                needs=["wit", "playfulness"],
                confidence=0.82,
            )
            ae = AssistantExpressionTarget(mode="playful_banter", warmth=0.75, directness=0.80, energy=0.72)
            stim = Stimulus(
                delta_pleasure=0.35, delta_arousal=0.55, delta_dominance=0.50,
                intent="banter", rapport_delta=self.rapport_gain * 0.8, is_casual=True,
                intensity=0.62, confidence=0.82,
                reason="Playful banter or humor markers",
            )
            return ua, ae, stim

        # 8. Praise / Gratitude
        if has_praise:
            ua = UserAffectAnalysis(
                primary_emotion="gratitude_warmth",
                valence=0.60,
                arousal=0.20,
                intensity=0.55,
                intent="praise",
                context="rapport_building",
                needs=["warm_acknowledgement"],
                confidence=0.82,
            )
            ae = AssistantExpressionTarget(mode="warm_appreciative", warmth=0.90, directness=0.65, energy=0.55)
            stim = Stimulus(
                delta_pleasure=0.50, delta_arousal=0.20, delta_dominance=0.15,
                intent="praise", rapport_delta=self.rapport_gain, is_casual=True,
                intensity=0.55, confidence=0.82,
                reason="Warmth or appreciation expressed",
            )
            return ua, ae, stim

        # 9. Short / Ambiguous utterance -> low confidence
        if word_count <= 2 and not questions and not exclamations:
            ua = UserAffectAnalysis(
                primary_emotion="uncertain_neutral",
                valence=0.0,
                arousal=-0.10,
                intensity=0.20,
                intent="casual",
                context="brief_ack",
                needs=["light_engagement"],
                confidence=0.42,
            )
            ae = AssistantExpressionTarget(mode="relaxed_casual", warmth=0.70, directness=0.65, energy=0.40)
            stim = Stimulus(
                delta_pleasure=0.05, delta_arousal=-0.05, delta_dominance=0.0,
                intent="casual", rapport_delta=0.01, is_casual=True,
                intensity=0.20, confidence=0.42,
                reason="Brief ambiguous message (low confidence)",
            )
            return ua, ae, stim

        # 10. Default casual chat or casual question
        is_q = questions > 0 or bool(
            re.match(r"^(what|why|how|who|where|when|should|can|could|suggest|recommend|tell me|explain|convert)\b", lower)
        )
        ua = UserAffectAnalysis(
            primary_emotion="curiosity" if is_q else "relaxed",
            valence=0.20,
            arousal=0.10 if is_q else -0.05,
            intensity=0.40,
            intent="casual",
            context="casual_question" if is_q else "general_chat",
            needs=["helpful_answer", "warm_tone"] if is_q else ["conversational_presence"],
            confidence=0.74,
        )
        ae = AssistantExpressionTarget(mode="warm_casual", warmth=0.78, directness=0.72, energy=0.48)
        stim = Stimulus(
            delta_pleasure=0.15,
            delta_arousal=0.12 if (exclamations > 0 or questions > 0) else -0.05,
            delta_dominance=0.05,
            intent="casual",
            rapport_delta=0.02,
            is_casual=True,
            intensity=0.40,
            confidence=0.74,
            reason="Casual question" if is_q else "Everyday casual conversation",
        )
        return ua, ae, stim

    def classify_heuristic(self, text: str) -> Stimulus:
        _, _, stim = self.analyze_multidimensional(text)
        return stim

    @staticmethod
    def build_llm_classifier_prompt(text: str) -> str:
        return (
            "Analyze the user message for multi-dimensional emotional state update (watch for negation & sarcasm). "
            "Return ONLY valid JSON with keys: "
            "primary_emotion, secondary_emotion (or null), delta_pleasure (-1..1), delta_arousal (-1..1), "
            "delta_dominance (-1..1), intensity (0..1), confidence (0..1), "
            "intent (casual|hype|venting|banter|serious|praise|hostile), is_casual (boolean), reason (short string).\n\n"
            f"User message: {json.dumps(text)}"
        )

    def parse_llm_classification(
        self, raw_json: str, fallback_text: str, previous_state: AffectiveState | None = None
    ) -> tuple[UserAffectAnalysis, AssistantExpressionTarget, Stimulus]:
        ua, ae, heuristic = self.analyze_multidimensional(fallback_text, previous_state=previous_state)
        try:
            match = re.search(r"\{.*\}", raw_json, re.DOTALL)
            payload: dict[str, Any] = json.loads(match.group(0) if match else raw_json)
            intent = str(payload.get("intent", heuristic.intent)).lower()
            rapport_delta = (
                -self.rapport_loss
                if intent == "hostile"
                else self.rapport_gain
                if intent in {"hype", "venting", "praise", "banter"}
                else 0.02
            )
            intensity = clamp(float(payload.get("intensity", heuristic.intensity)), 0.1, 1.0)
            confidence = clamp(float(payload.get("confidence", 0.88)), 0.1, 1.0)
            ua.primary_emotion = str(payload.get("primary_emotion", ua.primary_emotion))
            ua.secondary_emotion = payload.get("secondary_emotion", ua.secondary_emotion)
            ua.intensity = intensity
            ua.confidence = confidence
            stim = Stimulus(
                delta_pleasure=clamp(float(payload.get("delta_pleasure", heuristic.delta_pleasure))),
                delta_arousal=clamp(float(payload.get("delta_arousal", heuristic.delta_arousal))),
                delta_dominance=clamp(float(payload.get("delta_dominance", heuristic.delta_dominance))),
                intent=intent,
                rapport_delta=rapport_delta,
                is_crisis=False,
                is_casual=bool(payload.get("is_casual", intent != "serious")),
                intensity=intensity,
                confidence=confidence,
                reason=str(payload.get("reason", "LLM-classified multi-dimensional stimulus")),
            )
            return ua, ae, stim
        except Exception:
            return ua, ae, heuristic
