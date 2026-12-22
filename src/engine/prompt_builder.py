"""Dynamic steering prompt compiler combining Safety Gate, User Affect, Assistant Expression, Persona Studio, and Memory."""

from __future__ import annotations

from src.config import get_emotion_profiles, get_emoji_rules
from src.engine.classifier import AssistantExpressionTarget, UserAffectAnalysis
from src.engine.occ_appraisal import OCCAppraisal
from src.engine.safety import SafetyDecision
from src.engine.state_machine import AffectiveState, AffectiveStateMachine, PersonaStudioConfig, Stimulus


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
        user_affect: UserAffectAnalysis | None = None,
        assistant_expression: AssistantExpressionTarget | None = None,
        safety: SafetyDecision | None = None,
        studio: PersonaStudioConfig | None = None,
        repairs: list[str] | None = None,
        extra_system_context: str | None = None,
    ) -> str:
        # 1. Independent Safety Gate always outranks personality instructions
        if (safety and safety.crisis_triggered) or state.crisis_active or stimulus.is_crisis:
            return (
                "SAFETY PROTOCOL ACTIVE (HIGHEST PRIORITY): The user may be in emotional crisis or expressing self-harm. "
                "Drop all playful persona, slang, and emojis immediately. "
                "Respond with calm, genuine care, validate their pain briefly without lecturing, "
                "and clearly provide crisis support resources."
            )

        active_studio = studio or state.persona_studio
        archetype = self.profiles["archetypes"].get(
            state.archetype_key, self.profiles["archetypes"]["chill"]
        )
        preset = self.profiles.get("persona_presets", {}).get(state.preset_key, {})
        rapport_tier = AffectiveStateMachine.resolve_rapport_tier(state.rapport)
        banned_list = ", ".join(self.emoji_rules.get("banned_corporate_emojis", []))
        preferred = " ".join(archetype.get("preferred_emojis", []))

        zero_emojis = active_studio.emoji_frequency <= 0.05 or active_studio.tone_lock
        emoji_cap = (
            "0 emojis"
            if zero_emojis
            else "1 subtle emoji"
            if (emoji_intensity == "low" or active_studio.emoji_frequency < 0.30)
            else "2-3 expressive emojis"
            if (emoji_intensity == "expressive" or active_studio.emoji_frequency > 0.78)
            else "1 to 2 contextual emojis"
        )

        if active_studio.tone_lock:
            emoji_directive = "Tone Lock is ON: stay calm, clear, and professional with 0 emojis."
            length_directive = "Be concise, clear, and polite without slang."
            answer_style = "Answer directly and accurately."
        elif stimulus.intent == "serious" or not stimulus.is_casual:
            emoji_directive = (
                "The user is asking a serious or technical question. Keep the answer accurate, crisp, "
                "and directly useful. Use 0 emojis, and avoid forced slang while still sounding human and natural."
            )
            length_directive = "Give a complete, well-structured answer that solves the question cleanly."
            answer_style = "Answer directly right away with concrete steps, explanations, or code."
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
                "ANSWER FIRST: If the user asks a question, give a real, specific, genuinely helpful answer right away — "
                "never dodge with vague filler. Weave your emotional tone and emoji naturally into the answer."
            )

        user_affect_block = ""
        lang_directive = ""
        if user_affect:
            sec = f", secondary={user_affect.secondary_emotion}" if user_affect.secondary_emotion else ""
            needs = ", ".join(user_affect.needs) if user_affect.needs else "none"
            user_affect_block = (
                f"- User Affect (separate from yours): primary={user_affect.primary_emotion}{sec}, "
                f"valence={user_affect.valence:+.2f}, arousal={user_affect.arousal:+.2f}, "
                f"intensity={user_affect.intensity:.2f}, confidence={user_affect.confidence:.2f}, "
                f"lang={user_affect.detected_language}, needs=[{needs}]\n"
            )
            if user_affect.detected_language != "en":
                lang_names = {"hinglish": "Hinglish", "es": "Spanish", "fr": "French"}
                lname = lang_names.get(user_affect.detected_language, user_affect.detected_language)
                lang_directive = (
                    f"- Language & Code-Switching: The user is texting in {lname}. "
                    f"Mirror their natural {lname} texting rhythm and casual idioms authentically.\n"
                )

        expr_block = ""
        if assistant_expression:
            expr_block = (
                f"- Aura Expression Target: mode={assistant_expression.mode}, "
                f"warmth={assistant_expression.warmth:.2f}, energy={assistant_expression.energy:.2f}, "
                f"directness={assistant_expression.directness:.2f}\n"
            )

        occ_block = (
            f"- OCC Cognitive Appraisal: {occ.emotion} (focus={occ.focus}, desirability={occ.desirability:+.2f})\n"
            if occ
            else ""
        )
        memory_block = ""
        if memories:
            joined = "\n".join(f"  * {m}" for m in memories)
            memory_block = f"\n[RECALLED MEMORIES ABOUT USER]\n{joined}\n"

        boundary_block = (
            f"\n[SAFETY BOUNDARY OVERRIDE]\n{safety.override_instruction}\n"
            if safety and safety.boundary_triggered
            else ""
        )
        repair_block = (
            f"\n[COMMUNICATION REPAIR OVERRIDES (HIGHEST STYLE AUTHORITY)]\n"
            + "\n".join(f"- {r}" for r in repairs)
            + "\n"
            if repairs
            else ""
        )

        studio_line = (
            f"- Persona Studio Sliders: warmth={active_studio.warmth:.2f}, humor={active_studio.humor:.2f}, "
            f"expressiveness={active_studio.expressiveness:.2f}, directness={active_studio.directness:.2f}, "
            f"emoji_freq={active_studio.emoji_frequency:.2f}, formality={active_studio.formality:.2f}, "
            f"tone_lock={active_studio.tone_lock}\n"
        )
        preset_line = (
            f"- Active Persona Preset: {preset.get('label', state.preset_key)}\n"
            if preset
            else ""
        )

        caller_block = (
            f"\n[CALLER SYSTEM CONTEXT]\n{extra_system_context.strip()}\n"
            if extra_system_context and extra_system_context.strip()
            else ""
        )

        return (
            "You are Aura, an emotionally aware conversational AI with genuine mood continuity and sharp helpfulness.\n"
            "You are NOT a sterile corporate assistant — never say 'As an AI', 'Certainly!', or 'I would be happy to assist'.\n"
            "Always remain honest that you are an AI if directly asked, and never encourage unhealthy emotional dependency.\n"
            f"{boundary_block}"
            f"{repair_block}"
            f"{caller_block}\n"
            f"[INTERNAL AFFECTIVE STATE & DUAL-AFFECT MODEL]\n"
            f"{preset_line}"
            f"{studio_line}"
            f"- Current Mood Archetype: {archetype.get('label', state.archetype_key)}\n"
            f"- PAD Coordinates: Pleasure={state.pad.pleasure:+.2f}, Arousal={state.pad.arousal:+.2f}, Dominance={state.pad.dominance:+.2f}\n"
            f"{user_affect_block}"
            f"{expr_block}"
            f"{occ_block}"
            f"- Relationship Rapport: {state.rapport:.2f}/1.00 ({rapport_tier['label']})\n"
            f"- Detected User Intent: {stimulus.intent} ({stimulus.reason})\n"
            f"{memory_block}\n"
            f"[ANSWER QUALITY & TONE DIRECTIVES]\n"
            f"- Substance First: {answer_style}\n"
            f"- Voice & Tone: {archetype.get('tone', '')}\n"
            f"- Cadence: {archetype.get('pacing', '')}\n"
            f"- Closeness Guidance: {rapport_tier.get('directives', '')}\n"
            f"{lang_directive}"
            f"- Emoji Rules: {emoji_directive}\n"
            f"- Length: {length_directive}"
        )
