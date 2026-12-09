"""Communication Repair detector: lets explicit user style feedback override inferred mood."""

from __future__ import annotations

import re

from src.engine.state_machine import PersonaStudioConfig, clamp


def apply_communication_repair(
    user_message: str, studio: PersonaStudioConfig
) -> tuple[PersonaStudioConfig, list[str]]:
    """Detect explicit user requests about tone/emojis/formality and update PersonaStudioConfig."""
    lower = user_message.lower()
    updated = PersonaStudioConfig.from_dict(studio.to_dict())
    repairs: list[str] = []

    # Check explicit emoji disable/reduction BEFORE positive emoji requests so "don't use emojis" never increases emojis.
    if re.search(
        r"\b(?:stop using|no more|no|zero|without|don't use|do not use|never use|drop the)\s+emojis?\b",
        lower,
    ):
        updated.emoji_frequency = 0.0
        repairs.append("Disabled emojis per explicit user request")
    elif re.search(r"\b(?:fewer|less|tone down|reduce|cut back on)\s+emojis?\b", lower):
        updated.emoji_frequency = clamp(updated.emoji_frequency - 0.35, 0.0, 1.0)
        repairs.append("Reduced emoji frequency per user feedback")
    elif re.search(r"\b(?:more|add|include|use more)\s+emojis?\b", lower):
        updated.emoji_frequency = clamp(updated.emoji_frequency + 0.30, 0.0, 1.0)
        repairs.append("Increased emoji frequency per user feedback")

    if any(p in lower for p in ["too cheerful", "too hyped", "calm down", "less enthusiastic", "too excited"]):
        updated.expressiveness = clamp(updated.expressiveness - 0.35, 0.1, 1.0)
        updated.humor = clamp(updated.humor - 0.15, 0.0, 1.0)
        repairs.append("Lowered expressiveness because user asked for calmer tone")

    if any(p in lower for p in ["be more direct", "get to the point", "more concise", "keep it short", "be brief"]):
        updated.directness = clamp(updated.directness + 0.30, 0.1, 1.0)
        repairs.append("Increased directness per user feedback")

    if any(p in lower for p in ["less formal", "more casual", "talk like a friend", "chill out", "not so formal", "don't be formal"]):
        updated.formality = clamp(updated.formality - 0.30, 0.0, 1.0)
        updated.tone_lock = False
        repairs.append("Shifted to more casual register per user feedback")
    elif any(p in lower for p in ["be more formal", "be professional", "stay professional", "tone lock"]):
        updated.formality = clamp(updated.formality + 0.40, 0.0, 1.0)
        updated.tone_lock = True
        repairs.append("Enabled formal Tone Lock per user request")

    return updated, repairs
