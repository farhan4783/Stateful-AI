"""Unit tests for the PAD Affective State Machine, inertia, decay, and rapport."""

from src.engine.state_machine import AffectiveStateMachine, PADVector, Stimulus


def test_initial_state_matches_baseline():
    sm = AffectiveStateMachine()
    state = sm.initial_state()
    assert state.archetype_key == "chill"
    assert state.turn_count == 0
    assert -1.0 <= state.pad.pleasure <= 1.0


def test_hype_stimulus_shifts_pad_and_archetype():
    sm = AffectiveStateMachine()
    state = sm.initial_state()
    hype = Stimulus(
        delta_pleasure=0.85,
        delta_arousal=0.90,
        delta_dominance=0.45,
        intent="hype",
        rapport_delta=0.05,
        is_casual=True,
    )
    next_state = sm.step(state, hype)
    next_state = sm.step(next_state, hype)

    assert next_state.pad.pleasure > state.pad.pleasure
    assert next_state.pad.arousal > state.pad.arousal
    assert next_state.archetype_key == "hyped"
    assert next_state.rapport > state.rapport


def test_emotional_decay_returns_toward_baseline():
    sm = AffectiveStateMachine()
    excited = sm.initial_state()
    excited.pad = PADVector(pleasure=0.95, arousal=0.95, dominance=0.80)

    neutral = Stimulus(delta_pleasure=0.0, delta_arousal=0.0, delta_dominance=0.0, intent="casual")
    decayed = excited
    for _ in range(10):
        decayed = sm.step(decayed, neutral)

    assert decayed.pad.pleasure < excited.pad.pleasure
    assert decayed.pad.arousal < excited.pad.arousal
    assert abs(decayed.pad.pleasure - sm.baseline.pleasure) < 0.25


def test_hostile_stimulus_triggers_guarded_state_and_lowers_rapport():
    sm = AffectiveStateMachine()
    state = sm.initial_state()
    hostile = Stimulus(
        delta_pleasure=-0.85,
        delta_arousal=0.45,
        delta_dominance=0.35,
        intent="hostile",
        rapport_delta=-0.08,
    )
    next_state = sm.step(state, hostile)
    assert next_state.archetype_key == "guarded"
    assert next_state.rapport < state.rapport


def test_crisis_stimulus_activates_safety_protocol():
    sm = AffectiveStateMachine()
    state = sm.initial_state()
    crisis = Stimulus(intent="crisis", is_crisis=True, is_casual=False)
    next_state = sm.step(state, crisis)
    assert next_state.crisis_active is True
    assert next_state.last_intent == "crisis"
