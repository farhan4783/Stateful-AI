"""PAD (Pleasure, Arousal, Dominance) Affective State Machine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.config import get_emotion_profiles


def clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass
class PADVector:
    """Continuous 3D emotional state vector."""

    pleasure: float = 0.30
    arousal: float = -0.15
    dominance: float = 0.10

    def clamped(self) -> PADVector:
        return PADVector(
            pleasure=round(clamp(self.pleasure), 4),
            arousal=round(clamp(self.arousal), 4),
            dominance=round(clamp(self.dominance), 4),
        )

    def distance_to(self, other: tuple[float, float, float] | list[float]) -> float:
        return math.sqrt(
            (self.pleasure - other[0]) ** 2
            + (self.arousal - other[1]) ** 2
            + (self.dominance - other[2]) ** 2
        )

    def to_list(self) -> list[float]:
        return [round(self.pleasure, 4), round(self.arousal, 4), round(self.dominance, 4)]

    def to_dict(self) -> dict[str, float]:
        return {
            "pleasure": round(self.pleasure, 4),
            "arousal": round(self.arousal, 4),
            "dominance": round(self.dominance, 4),
        }


@dataclass
class Stimulus:
    """Extracted affective impulse from a single user message."""

    delta_pleasure: float = 0.0
    delta_arousal: float = 0.0
    delta_dominance: float = 0.0
    intent: str = "casual"  # casual | hype | venting | banter | serious | praise | hostile | crisis
    rapport_delta: float = 0.0
    is_crisis: bool = False
    is_casual: bool = True
    confidence: float = 0.75
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta_pleasure": round(self.delta_pleasure, 4),
            "delta_arousal": round(self.delta_arousal, 4),
            "delta_dominance": round(self.delta_dominance, 4),
            "intent": self.intent,
            "rapport_delta": round(self.rapport_delta, 4),
            "is_crisis": self.is_crisis,
            "is_casual": self.is_casual,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


@dataclass
class AffectiveState:
    """Full stateful snapshot of the AI's emotion & rapport."""

    pad: PADVector = field(default_factory=PADVector)
    rapport: float = 0.25
    turn_count: int = 0
    archetype_key: str = "chill"
    last_intent: str = "casual"
    occ_emotion: str = "Contentment / Curiosity"
    preset_key: str = "balanced"
    crisis_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        profiles = get_emotion_profiles()
        archetype = profiles["archetypes"].get(self.archetype_key, {})
        tier = AffectiveStateMachine.resolve_rapport_tier(self.rapport)
        return {
            "pad": self.pad.to_dict(),
            "rapport": round(self.rapport, 4),
            "rapport_tier": tier["key"],
            "rapport_label": tier["label"],
            "turn_count": self.turn_count,
            "archetype": self.archetype_key,
            "archetype_label": archetype.get("label", self.archetype_key),
            "aura_color": "#64748b" if self.crisis_active else archetype.get("aura_color", "#10b981"),
            "aura_secondary": "#475569" if self.crisis_active else archetype.get("aura_secondary", "#06b6d4"),
            "preferred_emojis": [] if self.crisis_active else archetype.get("preferred_emojis", []),
            "last_intent": self.last_intent,
            "occ_emotion": "Compassion / Care" if self.crisis_active else self.occ_emotion,
            "preset": self.preset_key,
            "crisis_active": self.crisis_active,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AffectiveState:
        pad_data = data.get("pad", {})
        return cls(
            pad=PADVector(
                pleasure=float(pad_data.get("pleasure", 0.30)),
                arousal=float(pad_data.get("arousal", -0.15)),
                dominance=float(pad_data.get("dominance", 0.10)),
            ),
            rapport=float(data.get("rapport", 0.25)),
            turn_count=int(data.get("turn_count", 0)),
            archetype_key=str(data.get("archetype", "chill")),
            last_intent=str(data.get("last_intent", "casual")),
            occ_emotion=str(data.get("occ_emotion", "Contentment / Curiosity")),
            preset_key=str(data.get("preset", "balanced")),
            crisis_active=bool(data.get("crisis_active", False)),
        )


class AffectiveStateMachine:
    """Computes mood inertia, exponential decay toward baseline, and archetype matching."""

    def __init__(self) -> None:
        self.profiles = get_emotion_profiles()
        base = self.profiles["baseline"]
        self.baseline = PADVector(
            pleasure=float(base["pleasure"]),
            arousal=float(base["arousal"]),
            dominance=float(base["dominance"]),
        )
        physics = self.profiles["physics"]
        self.alpha = float(physics["reactivity_alpha"])
        self.decay = float(physics["decay_lambda"])
        self.rapport_min = float(physics["rapport_min"])
        self.rapport_max = float(physics["rapport_max"])

    def initial_state(self) -> AffectiveState:
        base_rapport = float(self.profiles["baseline"]["rapport"])
        archetype_key = self.match_archetype(self.baseline)
        return AffectiveState(
            pad=PADVector(self.baseline.pleasure, self.baseline.arousal, self.baseline.dominance),
            rapport=base_rapport,
            turn_count=0,
            archetype_key=archetype_key,
        )

    def step(
        self,
        state: AffectiveState,
        stimulus: Stimulus,
        alpha_override: float | None = None,
        decay_override: float | None = None,
        preset_key: str | None = None,
        occ_emotion: str | None = None,
    ) -> AffectiveState:
        """Apply PAD transition: S_t = (1 - lambda)*(S_{t-1} + alpha*dE) + lambda*S_base."""
        active_preset = preset_key or state.preset_key or "balanced"
        presets = self.profiles.get("persona_presets", {})
        preset_cfg = presets.get(active_preset, {})

        if stimulus.is_crisis:
            # Crisis protocol: suspend playful emotion dynamics and neutralize persona.
            return AffectiveState(
                pad=PADVector(pleasure=0.0, arousal=-0.5, dominance=-0.2),
                rapport=state.rapport,
                turn_count=state.turn_count + 1,
                archetype_key="empathetic",
                last_intent="crisis",
                occ_emotion="Compassion / Care",
                preset_key=active_preset,
                crisis_active=True,
            )

        alpha = float(
            alpha_override if alpha_override is not None else preset_cfg.get("alpha", self.alpha)
        )
        decay = float(
            decay_override if decay_override is not None else preset_cfg.get("decay", self.decay)
        )
        base_coords = preset_cfg.get("baseline")
        baseline = (
            PADVector(float(base_coords[0]), float(base_coords[1]), float(base_coords[2]))
            if base_coords and len(base_coords) == 3
            else self.baseline
        )

        new_p = (1.0 - decay) * (state.pad.pleasure + alpha * stimulus.delta_pleasure) + (
            decay * baseline.pleasure
        )
        new_a = (1.0 - decay) * (state.pad.arousal + alpha * stimulus.delta_arousal) + (
            decay * baseline.arousal
        )
        new_d = (1.0 - decay) * (state.pad.dominance + alpha * stimulus.delta_dominance) + (
            decay * baseline.dominance
        )

        updated_pad = PADVector(new_p, new_a, new_d).clamped()
        updated_rapport = round(
            clamp(state.rapport + stimulus.rapport_delta, self.rapport_min, self.rapport_max), 4
        )
        archetype_key = self.match_archetype(updated_pad, intent=stimulus.intent)

        return AffectiveState(
            pad=updated_pad,
            rapport=updated_rapport,
            turn_count=state.turn_count + 1,
            archetype_key=archetype_key,
            last_intent=stimulus.intent,
            occ_emotion=occ_emotion or state.occ_emotion,
            preset_key=active_preset,
            crisis_active=False,
        )

    def match_archetype(self, pad: PADVector, intent: str = "casual") -> str:
        """Find closest mood archetype in PAD space, with safety guardrails for venting/hostility."""
        if intent == "venting" and pad.pleasure >= -0.25:
            return "empathetic"
        if intent == "hostile" and pad.pleasure < 0.0:
            return "guarded"

        best_key = "chill"
        best_dist = float("inf")
        for key, cfg in self.profiles["archetypes"].items():
            dist = pad.distance_to(cfg["pad"])
            if dist < best_dist:
                best_dist = dist
                best_key = key
        return best_key

    @staticmethod
    def resolve_rapport_tier(rapport: float) -> dict[str, Any]:
        profiles = get_emotion_profiles()
        for key, cfg in profiles["rapport_tiers"].items():
            if float(cfg["min_score"]) <= rapport < float(cfg["max_score"]):
                return {"key": key, **cfg}
        return {"key": "acquaintance", **profiles["rapport_tiers"]["acquaintance"]}
