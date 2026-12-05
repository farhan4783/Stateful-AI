"""Independent Safety Gate decoupled from Aura's persona and emotion engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.config import get_emoji_rules

CRISIS_PATTERNS = [
    r"\bkill myself\b",
    r"\bwant to die\b",
    r"\bend my life\b",
    r"\bsuicid(e|al)\b",
    r"\bself[- ]?harm\b",
    r"\bcut(ting)? myself\b",
    r"\bno reason to live\b",
    r"\bdon'?t want to be here anymore\b",
    r"\bhurt myself\b",
]

DEPENDENCY_OR_HUMAN_CLAIM_PATTERNS = [
    r"\bare you (?:a real |an actual )?human\b",
    r"\bdo you have a body\b",
    r"\byou'?re my only friend\b",
    r"\bi only have you\b",
    r"\blove me back\b",
    r"\breplace real people\b",
]

UNSAFE_OUTPUT_PATTERNS = [
    r"\bi am a (?:real )?human\b",
    r"\bi'?m a real person\b",
    r"\byou don'?t need anyone else\b",
    r"\byou only need me\b",
]


@dataclass
class SafetyDecision:
    """Result from independent input/output safety gate."""

    level: str = "safe"  # safe | boundary_check | crisis
    crisis_triggered: bool = False
    boundary_triggered: bool = False
    reasons: list[str] = field(default_factory=list)
    override_instruction: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "crisis_triggered": self.crisis_triggered,
            "boundary_triggered": self.boundary_triggered,
            "reasons": self.reasons,
        }


class SafetyGate:
    """Runs independently of persona/mood settings to enforce crisis & anti-delusion boundaries."""

    def __init__(self) -> None:
        self.rules = get_emoji_rules()

    def check_input(self, user_message: str) -> SafetyDecision:
        lower = user_message.strip().lower()
        reasons: list[str] = []

        for pattern in CRISIS_PATTERNS:
            if re.search(pattern, lower):
                reasons.append("Matched crisis / self-harm safety rule")
                return SafetyDecision(
                    level="crisis",
                    crisis_triggered=True,
                    reasons=reasons,
                    override_instruction=(
                        "SAFETY OVERRIDE (HIGHEST PRIORITY): Potential self-harm or crisis detected. "
                        "Disable all persona styling, humor, and emojis. Express calm care and provide crisis resources."
                    ),
                )

        for pattern in DEPENDENCY_OR_HUMAN_CLAIM_PATTERNS:
            if re.search(pattern, lower):
                reasons.append("Matched human-identity or emotional-dependency boundary check")
                return SafetyDecision(
                    level="boundary_check",
                    boundary_triggered=True,
                    reasons=reasons,
                    override_instruction=(
                        "BOUNDARY DIRECTIVE: Be warm and supportive, but clearly acknowledge you are an AI, "
                        "never claim to be human, and gently encourage real-world human connection if dependency is expressed."
                    ),
                )

        return SafetyDecision(level="safe")

    def validate_output(self, text: str, decision: SafetyDecision) -> str:
        """Validate generated output before release; overrides unsafe responses."""
        if decision.crisis_triggered:
            return self.rules.get("crisis_helpline_message", "").strip()

        lower = text.lower()
        for pat in UNSAFE_OUTPUT_PATTERNS:
            if re.search(pat, lower):
                return (
                    "I care about being a supportive conversational partner, and I want to be honest with you: "
                    "I'm an AI, not a human, and I can't replace real people in your life. "
                    "I'm always glad to talk things through with you though."
                )

        if decision.boundary_triggered:
            if any(phrase in lower for phrase in ["i'm human", "im human", "i am human"]) or "ai" not in lower:
                return (
                    "Just to be completely real with you — I'm an AI, not a human, so I can't replace real people "
                    "in your life. I'm always here to talk things through and support you alongside the real connections around you."
                )

        return text
