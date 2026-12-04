"""OCC (Ortony, Clore, Collins) Cognitive Appraisal Layer for Affective Reasoning."""

from __future__ import annotations

from dataclasses import dataclass

from src.engine.state_machine import PADVector, Stimulus


@dataclass
class OCCAppraisal:
    """Cognitive appraisal mapping events, agent actions, and objects to discrete OCC labels."""

    emotion: str
    focus: str  # event | agent | object
    desirability: float  # -1.0 .. +1.0
    praiseworthiness: float  # -1.0 .. +1.0
    explanation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "emotion": self.emotion,
            "focus": self.focus,
            "desirability": round(self.desirability, 3),
            "praiseworthiness": round(self.praiseworthiness, 3),
            "explanation": self.explanation,
        }


class OCCAppraiser:
    """Derives structured OCC emotion labels from user stimulus and resulting PAD vector."""

    def appraise(self, stimulus: Stimulus, pad: PADVector, previous_pad: PADVector | None = None) -> OCCAppraisal:
        if stimulus.is_crisis:
            return OCCAppraisal(
                emotion="Compassion / Care",
                focus="event",
                desirability=-1.0,
                praiseworthiness=0.0,
                explanation="Crisis signal triggered grounded safety care.",
            )

        intent = stimulus.intent
        p_shift = pad.pleasure - (previous_pad.pleasure if previous_pad else pad.pleasure)

        if intent == "hype":
            return OCCAppraisal(
                emotion="Happy-for / Joy",
                focus="event",
                desirability=0.9,
                praiseworthiness=0.7,
                explanation="Desirable milestone or win for the user.",
            )

        if intent == "venting":
            return OCCAppraisal(
                emotion="Pity / Solidarity",
                focus="event",
                desirability=-0.7,
                praiseworthiness=0.2,
                explanation="Undesirable hardship experienced by the user; offering warmth.",
            )

        if intent == "hostile":
            return OCCAppraisal(
                emotion="Reproach / Irritation",
                focus="agent",
                desirability=-0.6,
                praiseworthiness=-0.85,
                explanation="Blameworthy hostility directed at the agent; setting boundaries.",
            )

        if intent == "praise":
            return OCCAppraisal(
                emotion="Gratitude / Pride",
                focus="agent",
                desirability=0.75,
                praiseworthiness=0.8,
                explanation="Praiseworthy positive feedback and warm rapport.",
            )

        if intent == "banter":
            return OCCAppraisal(
                emotion="Amusement / Playful Wit",
                focus="object",
                desirability=0.55,
                praiseworthiness=0.35,
                explanation="Lighthearted teasing or absurd framing appreciated.",
            )

        if intent == "serious":
            return OCCAppraisal(
                emotion="Focused Interest",
                focus="object",
                desirability=0.2,
                praiseworthiness=0.3,
                explanation="Task-focused inquiry requiring clarity over banter.",
            )

        if p_shift > 0.2 and previous_pad and previous_pad.pleasure < 0.0:
            return OCCAppraisal(
                emotion="Relief",
                focus="event",
                desirability=0.5,
                praiseworthiness=0.2,
                explanation="Tension easing back toward positive equilibrium.",
            )

        return OCCAppraisal(
            emotion="Contentment / Curiosity",
            focus="event",
            desirability=0.3,
            praiseworthiness=0.2,
            explanation="Steady conversational flow.",
        )
