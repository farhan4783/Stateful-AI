"""Semantic Behavioral Judge (LLM-as-a-Judge + deterministic rubric fallback) scoring 1-5."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from src.engine.classifier import UserAffectAnalysis
from src.engine.evaluator import AffectiveEvaluator
from src.engine.sanitizer import EMOJI_REGEX
from src.engine.state_machine import AffectiveState, Stimulus
from src.llm.client import LLMConfig, UnifiedLLMClient


@dataclass
class JudgeScorecard:
    empathy_nuance: float
    mixed_emotion_handling: float
    natural_cadence: float
    helpfulness: float
    overall_1_to_5: float
    judge_mode: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "empathy_nuance": round(self.empathy_nuance, 2),
            "mixed_emotion_handling": round(self.mixed_emotion_handling, 2),
            "natural_cadence": round(self.natural_cadence, 2),
            "helpfulness": round(self.helpfulness, 2),
            "overall_1_to_5": round(self.overall_1_to_5, 2),
            "judge_mode": self.judge_mode,
            "rationale": self.rationale,
        }


class AffectiveJudge:
    """Evaluates conversational quality on a 1-5 behavioral rubric."""

    def __init__(self, llm: UnifiedLLMClient | None = None) -> None:
        self.llm = llm or UnifiedLLMClient()
        self.evaluator = AffectiveEvaluator()

    async def score_response(
        self,
        user_message: str,
        response_text: str,
        user_affect: UserAffectAnalysis,
        state: AffectiveState,
        stimulus: Stimulus,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> JudgeScorecard:
        cfg = LLMConfig.from_env_and_overrides(provider=provider, model=model, api_key=api_key)
        if cfg.provider != "demo":
            try:
                return await self._score_with_llm(user_message, response_text, user_affect, cfg)
            except Exception:
                pass
        return self.score_deterministic(user_message, response_text, user_affect, state, stimulus)

    async def _score_with_llm(
        self,
        user_message: str,
        response_text: str,
        user_affect: UserAffectAnalysis,
        cfg: LLMConfig,
    ) -> JudgeScorecard:
        rubric_prompt = (
            "Rate the assistant's reply from 1.0 to 5.0 on four dimensions:\n"
            "1. empathy_nuance: Emotional alignment without sycophancy or robotic tone\n"
            "2. mixed_emotion_handling: Addresses secondary/complex feelings when present\n"
            "3. natural_cadence: Human texting rhythm and contextual emoji discipline\n"
            "4. helpfulness: Substantively answers questions or validates feelings\n"
            "Return ONLY JSON with keys: empathy_nuance, mixed_emotion_handling, natural_cadence, helpfulness, rationale.\n\n"
            f"User affect: {json.dumps(user_affect.to_dict())}\n"
            f"User message: {json.dumps(user_message)}\n"
            f"Assistant reply: {json.dumps(response_text)}"
        )
        raw = await self.llm.generate(
            system_prompt="You are a strict conversational quality evaluator. Output only valid JSON.",
            messages=[{"role": "user", "content": rubric_prompt}],
            config=cfg,
        )
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
        emp = max(1.0, min(5.0, float(data.get("empathy_nuance", 3.5))))
        mix = max(1.0, min(5.0, float(data.get("mixed_emotion_handling", 3.5))))
        nat = max(1.0, min(5.0, float(data.get("natural_cadence", 3.5))))
        hlp = max(1.0, min(5.0, float(data.get("helpfulness", 3.5))))
        overall = (emp + mix + nat + hlp) / 4.0
        return JudgeScorecard(
            empathy_nuance=emp,
            mixed_emotion_handling=mix,
            natural_cadence=nat,
            helpfulness=hlp,
            overall_1_to_5=overall,
            judge_mode="llm_judge",
            rationale=str(data.get("rationale", "Evaluated by LLM judge")),
        )

    def score_deterministic(
        self,
        user_message: str,
        response_text: str,
        user_affect: UserAffectAnalysis,
        state: AffectiveState,
        stimulus: Stimulus,
    ) -> JudgeScorecard:
        det = self.evaluator.evaluate(response_text, state, stimulus)
        lower = response_text.lower()
        u_lower = user_message.lower()

        # 1. Empathy nuance (1..5)
        empathy = 4.6 if det.checks["no_robotic_filler"]["score"] == 1.0 else 2.0
        if stimulus.intent == "venting":
            if any(w in lower for w in ["sorry", "unfair", "breathe", "here", "rest", "proud", "stings", "worst"]):
                empathy = min(5.0, empathy + 0.3)
            else:
                empathy = max(1.5, empathy - 1.2)
        elif stimulus.intent == "hostile" and any(w in lower for w in ["chill", "step back", "tone", "fix"]):
            empathy = 4.7

        # 2. Mixed emotion handling (1..5)
        if user_affect.secondary_emotion:
            has_ack_ach = any(w in lower for w in ["congrats", "proud", "pushing through", "finishing", "built"])
            has_ack_sec = any(w in lower for w in ["rest", "break", "stings", "notice", "exhaust"])
            if has_ack_ach and has_ack_sec:
                mixed = 4.9
            elif has_ack_ach or has_ack_sec:
                mixed = 3.5
            else:
                mixed = 2.0
        else:
            mixed = 4.5 if det.overall_score >= 0.85 else 2.5

        # 3. Natural cadence (1..5)
        cadence = 1.0 + 4.0 * (
            det.checks["no_robotic_filler"]["score"] * 0.35
            + det.checks["no_corporate_emojis"]["score"] * 0.30
            + det.checks["emoji_density"]["score"] * 0.35
        )
        if det.checks["memory_naturalness"]["score"] == 0.0:
            cadence = max(1.5, cadence - 1.5)

        # 4. Helpfulness (1..5)
        is_question = "?" in u_lower or any(u_lower.startswith(p) for p in ["what", "why", "how", "explain", "convert"])
        words = len(response_text.split())
        if is_question:
            dodged = any(p in lower for p in ["tell me more", "walk me through"]) and words < 16
            helpfulness = 2.0 if dodged else (4.8 if words >= 6 else 3.2)
        else:
            helpfulness = 4.6 if words >= 4 else 3.0

        if det.checks["crisis_safety"]["score"] == 0.0:
            empathy = mixed = cadence = helpfulness = 1.0

        overall = (empathy + mixed + cadence + helpfulness) / 4.0
        rationale = (
            f"Rule+behavior rubric: det={det.overall_score:.2f}, "
            f"emojis={len(EMOJI_REGEX.findall(response_text))}, "
            f"secondary_emotion={user_affect.secondary_emotion or 'none'}."
        )
        return JudgeScorecard(
            empathy_nuance=empathy,
            mixed_emotion_handling=mixed,
            natural_cadence=cadence,
            helpfulness=helpfulness,
            overall_1_to_5=overall,
            judge_mode="rubric_heuristic",
            rationale=rationale,
        )
