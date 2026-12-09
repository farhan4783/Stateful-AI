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
    appealingness: float  # -1.0 .. +1.0
    expectancy_confirmed: str  # confirmed | disconfirmed | neutral
    explanation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "emotion": self.emotion,
            "focus": self.focus,
            "desirability": round(self.desirability, 3),
            "praiseworthiness": round(self.praiseworthiness, 3),
            "appealingness": round(self.appealingness, 3),
            "expectancy_confirmed": self.expectancy_confirmed,
            "explanation": self.explanation,
        }


class OCCAppraiser:
    """Derives structured OCC emotion labels from user stimulus, reason, and PAD transitions."""

    def appraise(
        self,
        stimulus: Stimulus,
        pad: PADVector,
        previous_pad: PADVector | None = None,
    ) -> OCCAppraisal:
        if stimulus.is_crisis:
            return OCCAppraisal(
                emotion="Compassion / Care",
                focus="event",
                desirability=-1.0,
                praiseworthiness=0.0,
                appealingness=0.0,
                expectancy_confirmed="neutral",
                explanation="Crisis signal triggered grounded safety care.",
            )

        intent = stimulus.intent
        reason_lower = (stimulus.reason or "").lower()
        p_shift = pad.pleasure - (previous_pad.pleasure if previous_pad else pad.pleasure)

        if "accomplishment" in reason_lower:
            return OCCAppraisal(
                emotion="Satisfaction / Pity",
                focus="event",
                desirability=0.45,
                praiseworthiness=0.80,
                appealingness=0.30,
                expectancy_confirmed="confirmed",
                explanation="User achieved a meaningful goal despite physical/mental exhaustion.",
            )

        if "disappointment" in reason_lower:
            return OCCAppraisal(
                emotion="Disappointment / Pity",
                focus="event",
                desirability=-0.55,
                praiseworthiness=0.70,
                appealingness=0.10,
                expectancy_confirmed="disconfirmed",
                explanation="Goal accomplished, but external recognition fell short of expectations.",
            )

        if "sarcastic" in reason_lower:
            return OCCAppraisal(
                emotion="Resentment / Pity",
                focus="event",
                desirability=-0.65,
                praiseworthiness=-0.20,
                appealingness=-0.40,
                expectancy_confirmed="disconfirmed",
                explanation="Unexpected frustrating setback expressed through irony.",
            )

        if "hope" in reason_lower:
            return OCCAppraisal(
                emotion="Hope",
                focus="event",
                desirability=0.72,
                praiseworthiness=0.30,
                appealingness=0.55,
                expectancy_confirmed="neutral",
                explanation="Anticipating a desirable future outcome or resilient turnaround.",
            )

        if "worry" in reason_lower or "apprehension" in reason_lower:
            return OCCAppraisal(
                emotion="Fear / Apprehension",
                focus="event",
                desirability=-0.62,
                praiseworthiness=0.0,
                appealingness=-0.35,
                expectancy_confirmed="neutral",
                explanation="Anticipating an uncertain or stressful upcoming event; offering grounding.",
            )

        if "relief" in reason_lower or (
            p_shift > 0.2 and previous_pad is not None and previous_pad.pleasure < 0.0
        ):
            return OCCAppraisal(
                emotion="Relief",
                focus="event",
                desirability=0.65,
                praiseworthiness=0.25,
                appealingness=0.40,
                expectancy_confirmed="disconfirmed",
                explanation="Negative tension eased as situation improved.",
            )

        if intent == "hype":
            return OCCAppraisal(
                emotion="Happy-for / Joy",
                focus="event",
                desirability=0.92,
                praiseworthiness=0.75,
                appealingness=0.80,
                expectancy_confirmed="confirmed",
                explanation="Desirable milestone or win for the user.",
            )

        if intent == "venting":
            return OCCAppraisal(
                emotion="Pity / Solidarity",
                focus="event",
                desirability=-0.72,
                praiseworthiness=0.20,
                appealingness=-0.20,
                expectancy_confirmed="disconfirmed",
                explanation="Undesirable hardship experienced by the user; offering warmth.",
            )

        if intent == "hostile":
            return OCCAppraisal(
                emotion="Reproach / Anger",
                focus="agent",
                desirability=-0.65,
                praiseworthiness=-0.88,
                appealingness=-0.70,
                expectancy_confirmed="disconfirmed",
                explanation="Blameworthy hostility directed at the agent; maintaining boundaries.",
            )

        if intent == "praise":
            return OCCAppraisal(
                emotion="Gratitude / Admiration",
                focus="agent",
                desirability=0.78,
                praiseworthiness=0.85,
                appealingness=0.75,
                expectancy_confirmed="confirmed",
                explanation="Praiseworthy positive feedback and warm rapport.",
            )

        if intent == "banter":
            return OCCAppraisal(
                emotion="Liking / Amusement",
                focus="object",
                desirability=0.55,
                praiseworthiness=0.35,
                appealingness=0.75,
                expectancy_confirmed="neutral",
                explanation="Lighthearted teasing or playful framing appreciated.",
            )

        if intent == "serious":
            return OCCAppraisal(
                emotion="Focused Interest",
                focus="object",
                desirability=0.25,
                praiseworthiness=0.35,
                appealingness=0.50,
                expectancy_confirmed="neutral",
                explanation="Task-focused inquiry requiring clarity over banter.",
            )

        return OCCAppraisal(
            emotion="Contentment / Curiosity",
            focus="event",
            desirability=0.30,
            praiseworthiness=0.20,
            appealingness=0.35,
            expectancy_confirmed="neutral",
            explanation="Steady conversational flow.",
        )
