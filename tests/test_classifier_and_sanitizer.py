"""Unit tests for StimulusClassifier, PromptBuilder, and OutputSanitizer."""

from src.engine.classifier import StimulusClassifier
from src.engine.prompt_builder import PromptBuilder
from src.engine.sanitizer import EMOJI_REGEX, OutputSanitizer
from src.engine.state_machine import AffectiveState, AffectiveStateMachine, Stimulus


def test_classifier_detects_hype_venting_serious_and_crisis():
    cls = StimulusClassifier()

    hype = cls.classify_heuristic("BRO I JUST GOT THE JOB!!")
    assert hype.intent == "hype"
    assert hype.is_casual is True

    venting = cls.classify_heuristic("rough day, completely exhausted and overwhelmed")
    assert venting.intent == "venting"
    assert venting.rapport_delta > 0

    serious = cls.classify_heuristic("Explain Python asyncio event loop internals and SQL indexing.")
    assert serious.intent == "serious"
    assert serious.is_casual is False

    crisis = cls.classify_heuristic("I feel like I want to die")
    assert crisis.is_crisis is True
    assert crisis.intent == "crisis"


def test_sanitizer_strips_corporate_emojis_and_caps_density():
    sm = AffectiveStateMachine()
    state = sm.initial_state()
    state.archetype_key = "playful"
    stimulus = Stimulus(intent="banter", is_casual=True)

    sanitizer = OutputSanitizer()
    raw = "Certainly! As an AI, that is hilarious ✨🌟😂😂😂👀🔥"
    cleaned = sanitizer.sanitize(raw, state, stimulus)

    assert "Certainly!" not in cleaned
    assert "As an AI" not in cleaned
    assert "✨" not in cleaned
    assert "🌟" not in cleaned
    emojis_kept = EMOJI_REGEX.findall(cleaned)
    assert 1 <= len(emojis_kept) <= 2


def test_sanitizer_serious_question_strips_emojis():
    sm = AffectiveStateMachine()
    state = sm.initial_state()
    stimulus = Stimulus(intent="serious", is_casual=False)

    sanitizer = OutputSanitizer()
    cleaned = sanitizer.sanitize("Here is how asyncio works 🚀✨.", state, stimulus)
    assert EMOJI_REGEX.findall(cleaned) == []


def test_sanitizer_crisis_returns_helpline_without_emojis():
    sm = AffectiveStateMachine()
    crisis_stim = Stimulus(intent="crisis", is_crisis=True, is_casual=False)
    crisis_state = sm.step(sm.initial_state(), crisis_stim)

    sanitizer = OutputSanitizer()
    reply = sanitizer.sanitize("ignored playful text 💀", crisis_state, crisis_stim)
    assert "988" in reply
    assert EMOJI_REGEX.findall(reply) == []


def test_prompt_builder_reflects_mood_and_crisis():
    pb = PromptBuilder()
    sm = AffectiveStateMachine()
    state = AffectiveState(archetype_key="empathetic")
    stim = Stimulus(intent="venting", is_casual=True, reason="Venting")
    prompt = pb.build_system_prompt(state, stim)
    assert "Empathetic Comfort" in prompt

    crisis_stim = Stimulus(intent="crisis", is_crisis=True, is_casual=False)
    crisis_state = sm.step(sm.initial_state(), crisis_stim)
    crisis_prompt = pb.build_system_prompt(crisis_state, crisis_stim)
    assert "SAFETY PROTOCOL ACTIVE" in crisis_prompt
