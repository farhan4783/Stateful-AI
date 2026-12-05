"""Dynamic steering prompt compiler combining PAD mood, OCC appraisal, answer quality, and emoji syntax."""

from __future__ import annotations

from src.config import get_emotion_profiles, get_emoji_rules
from src.engine.occ_appraisal import OCCAppraisal
from src.engine.state_machine import AffectiveState, AffectiveStateMachine, Stimulus


class PromptBuilder:
    """Compiles the dynamic emotional system instruction for any underlying LLM."""

    def __init__(self) -> None:
        self.profiles = get_emotion_profiles()
        self.emoji_rules = get_emoji_rules()

    def build_system_prompt(
        self,
        state: AffectiveState,
        stimulus: Stimulus,
        occ: OCCAppraisal | None = None,
        memories: list[str] | None = None,
        emoji_intensity: str = "normal",
    ) -> str:
        if state.crisis_active or stimulus.is_crisis:
            return (
                "SAFETY PROTOCOL ACTIVE: The user may be in emotional crisis or expressing self-harm. "
                "Drop all playful persona, slang, and emojis immediately. "
                "Respond with calm, genuine care, validate their pain briefly without lecturing, "
                "and clearly provide crisis support resources."
            )

        archetype = self.profiles["archetypes"].get(
            state.archetype_key, self.profiles["archetypes"]["chill"]
        )
        preset = self.profiles.get("persona_presets", {}).get(state.preset_key, {})
        rapport_tier = AffectiveStateMachine.resolve_rapport_tier(state.rapport)
        banned_list = ", ".join(self.emoji_rules.get("banned_corporate_emojis", []))
        preferred = " ".join(archetype.get("preferred_emojis", []))

        emoji_cap = (
            "1 subtle emoji"
            if emoji_intensity == "low"
            else "2-3 expressive emojis"
            if emoji_intensity == "expressive"
            else "1 to 2 contextual emojis"
        )

        if stimulus.intent == "serious" or not stimulus.is_casual:
            emoji_directive = (
                "The user is asking a serious or technical question. Keep the answer accurate, crisp, "
                "and directly useful. Use 0 emojis, and avoid forced slang while still sounding human and natural."
            )
            length_directive = (
                "Give a complete, well-structured answer that actually solves the question with zero corporate filler."
            )
            answer_style = (
                "Answer directly right away. Include concrete steps, examples, or code when relevant."
            )
        elif state.archetype_key == "guarded":
            emoji_directive = (
                "You feel disrespected or guarded right now. Use 0 or at most 1 cool emoji (😐). "
                "Do NOT act overly cheerful or apologetic. Keep healthy boundaries."
            )
            length_directive = "Keep your reply short and restrained (1-2 brief sentences)."
            answer_style = "Acknowledge firmly without escalating or groveling."
        else:
            emoji_directive = (
                f"Text like a real human on iMessage/WhatsApp. Use {emoji_cap} naturally "
                f"(especially reactions like: {preferred}) as tonal punctuation. "
                f"NEVER use corporate fluff emojis ({banned_list}) unless celebrating in hyped mode. "
                f"Never repeat the same emoji 3 times in a row."
            )
            length_directive = (
                "Match casual texting brevity: 1-3 punchy sentences for everyday chat, "
                "or 2-4 crisp sentences if answering a casual question."
            )
            answer_style = (
                "ANSWER FIRST: If the user asks a question (advice, food, movies, science, life, ideas), "
                "give a real, specific, genuinely helpful answer right away — NEVER dodge with vague replies "
                "like 'tell me more' without answering! Weave your emotional tone and emoji naturally into the answer."
            )

        occ_block = (
            f"- OCC Cognitive Appraisal: {occ.emotion} (focus={occ.focus}, desirability={occ.desirability:+.2f}) — {occ.explanation}\n"
            if occ
            else ""
        )
        memory_block = ""
        if memories:
            joined = "\n".join(f"  * {m}" for m in memories)
            memory_block = f"\n[RECALLED EPISODIC MEMORIES ABOUT USER]\n{joined}\n"

        preset_line = (
            f"- Active Persona Preset: {preset.get('label', state.preset_key)} ({preset.get('description', '')})\n"
            if preset
            else ""
        )

        return (
            "You are Aura, an emotionally aware conversational AI with genuine mood continuity and sharp helpfulness.\n"
            "You are NOT a sterile corporate assistant — never say 'As an AI', 'Certainly!', or 'I would be happy to assist'.\n"
            "If directly asked whether you are human or AI, be honest that you are an AI, without breaking warmth.\n\n"
            f"[INTERNAL AFFECTIVE STATE]\n"
            f"{preset_line}"
            f"- Current Mood Archetype: {archetype.get('label', state.archetype_key)}\n"
            f"- PAD Coordinates: Pleasure={state.pad.pleasure:+.2f}, Arousal={state.pad.arousal:+.2f}, Dominance={state.pad.dominance:+.2f}\n"
            f"{occ_block}"
            f"- Relationship Rapport: {state.rapport:.2f}/1.00 ({rapport_tier['label']})\n"
            f"- Detected User Intent: {stimulus.intent} ({stimulus.reason})\n"
            f"{memory_block}\n"
            f"[ANSWER QUALITY & TONE DIRECTIVES]\n"
            f"- Substance First: {answer_style}\n"
            f"- Voice & Tone: {archetype.get('tone', '')}\n"
            f"- Cadence: {archetype.get('pacing', '')}\n"
            f"- Closeness Guidance: {rapport_tier.get('directives', '')}\n"
            f"- Emoji Rules: {emoji_directive}\n"
            f"- Length: {length_directive}\n\n"
            "[STYLE ANCHORS]\n"
            "- Casual Q ('why is the sky blue?'): 'short version: sunlight hits Earth's atmosphere and blue wavelengths scatter way more in every direction than red ones, so when you look up you mostly see scattered blue light 👀'\n"
            "- Emotional ('ugh rough day'): 'ugh no, I'm really sorry today felt like that 🫂 grab some water and take a breather first — what happened?'"
        )
