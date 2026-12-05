"""PAD (Pleasure, Arousal, Dominance) Affective State Machine with time-based decay & explanations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.config import get_emotion_profiles


def clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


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
class PersonaStudioConfig:
    """Granular user-controllable personality & communication repair preferences."""

    warmth: float = 0.78
    humor: float = 0.55
    expressiveness: float = 0.70
    directness: float = 0.65
    emoji_frequency: float = 0.50
    formality: float = 0.20
    tone_lock: bool = False
    memory_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "warmth": round(self.warmth, 2),
            "humor": round(self.humor, 2),
            "expressiveness": round(self.expressiveness, 2),
            "directness": round(self.directness, 2),
            "emoji_frequency": round(self.emoji_frequency, 2),
            "formality": round(self.formality, 2),
            "tone_lock": self.tone_lock,
            "memory_enabled": self.memory_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PersonaStudioConfig:
        if not data:
            return cls()
        return cls(
            warmth=float(data.get("warmth", 0.78)),
            humor=float(data.get("humor", 0.55)),
            expressiveness=float(data.get("expressiveness", 0.70)),
            directness=float(data.get("directness", 0.65)),
            emoji_frequency=float(data.get("emoji_frequency", 0.50)),
            formality=float(data.get("formality", 0.20)),
            tone_lock=bool(data.get("tone_lock", False)),
            memory_enabled=bool(data.get("memory_enabled", True)),
        )


@dataclass
class Stimulus:
    """Extracted affective impulse from a single user message."""

    delta_pleasure: float = 0.0
    delta_arousal: float = 0.0
    delta_dominance: float = 0.0
    intent: str = "casual"
    rapport_delta: float = 0.0
    is_crisis: bool = False
    is_casual: bool = True
    intensity: float = 0.60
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
            "intensity": round(self.intensity, 3),
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


@dataclass
class AffectiveState:
    """Full stateful snapshot of the AI's emotion, rapport, persona studio, and transition logs."""

    pad: PADVector = field(default_factory=PADVector)
    rapport: float = 0.25
    turn_count: int = 0
    archetype_key: str = "chill"
    last_intent: str = "casual"
    occ_emotion: str = "Contentment / Curiosity"
    preset_key: str = "balanced"
    crisis_active: bool = False
    last_updated_at: str = field(default_factory=_utc_now_iso)
    transition_explanation: list[str] = field(default_factory=list)
    persona_studio: PersonaStudioConfig = field(default_factory=PersonaStudioConfig)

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
            "last_updated_at": self.last_updated_at,
            "transition_explanation": self.transition_explanation,
            "persona_studio": self.persona_studio.to_dict(),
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
            last_updated_at=str(data.get("last_updated_at") or _utc_now_iso()),
            transition_explanation=list(data.get("transition_explanation") or []),
            persona_studio=PersonaStudioConfig.from_dict(data.get("persona_studio")),
        )


class AffectiveStateMachine:
    """Computes time-based exponential PAD decay, intensity-weighted inertia, and explanations."""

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
        self.time_decay_k = 0.25  # exponential decay rate per elapsed hour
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
            transition_explanation=["Initialized at calm baseline PAD state."],
        )

    def step(
        self,
        state: AffectiveState,
        stimulus: Stimulus,
        alpha_override: float | None = None,
        decay_override: float | None = None,
        preset_key: str | None = None,
        occ_emotion: str | None = None,
        elapsed_hours: float | None = None,
        now_iso: str | None = None,
    ) -> AffectiveState:
        """Apply time-based decay + intensity-weighted stimulus:
        S_t = clip[ S_base + (S_{t-1} - S_base) * exp(-k*dt) * (1 - lambda) + alpha * w_stim * dE_t ]
        """
        active_preset = preset_key or state.preset_key or "balanced"
        presets = self.profiles.get("persona_presets", {})
        preset_cfg = presets.get(active_preset, {})
        current_time_iso = now_iso or _utc_now_iso()

        if stimulus.is_crisis:
            return AffectiveState(
                pad=PADVector(pleasure=0.0, arousal=-0.5, dominance=-0.2),
                rapport=state.rapport,
                turn_count=state.turn_count + 1,
                archetype_key="empathetic",
                last_intent="crisis",
                occ_emotion="Compassion / Care",
                preset_key=active_preset,
                crisis_active=True,
                last_updated_at=current_time_iso,
                transition_explanation=["Independent safety gate triggered crisis care mode."],
                persona_studio=state.persona_studio,
            )

        # Calculate elapsed hours since previous turn
        dt_hours = 0.0
        if elapsed_hours is not None:
            dt_hours = max(0.0, float(elapsed_hours))
        else:
            prev_dt = _parse_iso(state.last_updated_at)
            curr_dt = _parse_iso(current_time_iso)
            if prev_dt and curr_dt:
                dt_hours = max(0.0, (curr_dt - prev_dt).total_seconds() / 3600.0)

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

        # Combine per-turn settling (1 - lambda) with continuous time exponential decay exp(-k * dt)
        time_retention = math.exp(-self.time_decay_k * dt_hours)
        retention = (1.0 - decay) * time_retention

        # Weight stimulus impact by emotional intensity & classifier confidence
        stim_weight = 0.45 + 0.55 * clamp(stimulus.intensity * stimulus.confidence, 0.0, 1.0)
        eff_alpha = alpha * stim_weight

        new_p = baseline.pleasure + (state.pad.pleasure - baseline.pleasure) * retention + eff_alpha * stimulus.delta_pleasure
        new_a = baseline.arousal + (state.pad.arousal - baseline.arousal) * retention + eff_alpha * stimulus.delta_arousal
        new_d = baseline.dominance + (state.pad.dominance - baseline.dominance) * retention + eff_alpha * stimulus.delta_dominance

        updated_pad = PADVector(new_p, new_a, new_d).clamped()
        updated_rapport = round(
            clamp(state.rapport + stimulus.rapport_delta, self.rapport_min, self.rapport_max), 4
        )
        archetype_key = self.match_archetype(updated_pad, intent=stimulus.intent)

        explanations = self._explain_transition(
            prev_pad=state.pad,
            next_pad=updated_pad,
            stimulus=stimulus,
            dt_hours=dt_hours,
            retention=retention,
            stim_weight=stim_weight,
            prev_arch=state.archetype_key,
            next_arch=archetype_key,
        )

        return AffectiveState(
            pad=updated_pad,
            rapport=updated_rapport,
            turn_count=state.turn_count + 1,
            archetype_key=archetype_key,
            last_intent=stimulus.intent,
            occ_emotion=occ_emotion or state.occ_emotion,
            preset_key=active_preset,
            crisis_active=False,
            last_updated_at=current_time_iso,
            transition_explanation=explanations,
            persona_studio=state.persona_studio,
        )

    @staticmethod
    def _explain_transition(
        prev_pad: PADVector,
        next_pad: PADVector,
        stimulus: Stimulus,
        dt_hours: float,
        retention: float,
        stim_weight: float,
        prev_arch: str,
        next_arch: str,
    ) -> list[str]:
        notes: list[str] = []
        if stimulus.reason:
            notes.append(f"Stimulus: {stimulus.reason} (intensity={stimulus.intensity:.2f}, confidence={stimulus.confidence:.2f}).")
        if dt_hours >= 0.1:
            notes.append(f"Elapsed gap of {dt_hours:.1f}h retained {retention * 100:.0f}% of prior mood inertia.")
        else:
            notes.append(f"Mood inertia retained {retention * 100:.0f}% of previous state (stimulus weight={stim_weight:.2f}).")

        dp = next_pad.pleasure - prev_pad.pleasure
        da = next_pad.arousal - prev_pad.arousal
        if abs(dp) >= 0.08 or abs(da) >= 0.08:
            notes.append(f"PAD shifted by ΔP={dp:+.2f}, ΔA={da:+.2f}.")
        if prev_arch != next_arch:
            notes.append(f"Mood archetype transitioned: {prev_arch} -> {next_arch}.")
        return notes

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
