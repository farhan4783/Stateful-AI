"""Tests for v0.6 accuracy & detail upgrades: negation, sarcasm, OCC dimensions, memory superseding, and deep Q&A."""

import asyncio
from pathlib import Path

from src.engine.benchmark import AuraBenchmarkRunner
from src.engine.classifier import StimulusClassifier
from src.engine.occ_appraisal import OCCAppraiser
from src.engine.state_machine import PADVector, Stimulus
from src.llm.smart_responder import generate_smart_demo_reply, try_math_or_conversion
from src.memory.episodic import EpisodicMemoryStore


def test_negation_and_sarcasm_accuracy():
    cls = StimulusClassifier()

    ua_neg, _, stim_neg = cls.analyze_multidimensional("I'm not stressed or exhausted anymore!")
    assert stim_neg.intent == "casual"
    assert ua_neg.primary_emotion == "relief_calm"

    ua_sarc, _, stim_sarc = cls.analyze_multidimensional("great, another flat tire on Monday morning 🙄")
    assert stim_sarc.intent == "venting"
    assert ua_sarc.primary_emotion == "frustration_sarcasm"


def test_occ_expanded_dimensions_and_labels():
    appraiser = OCCAppraiser()
    occ = appraiser.appraise(
        Stimulus(intent="venting", reason="Mixed emotion: major accomplishment alongside physical/mental exhaustion"),
        PADVector(0.2, -0.5, 0.0),
    )
    assert occ.emotion == "Satisfaction / Pity"
    assert occ.expectancy_confirmed == "confirmed"
    assert occ.praiseworthiness > 0.5


def test_memory_normalization_and_superseding(tmp_path: Path):
    mem = EpisodicMemoryStore(db_path=tmp_path / "norm_mem.db")
    mem.extract_and_store("I'm building a chess platform and I'm using Python for the backend", "s1")
    items = mem.list_memories()
    assert any("User is building a chess platform" in m["summary"] for m in items)
    assert any("User uses Python for the backend" in m["summary"] for m in items)

    # Supersede backend tech preference
    mem.extract_and_store("actually I switched from Python to Go for the backend", "s2")
    recalled = mem.recall("what am I using for the backend?")
    assert any("Go" in r for r in recalled)
    assert not any("Python" in m["summary"] for m in mem.list_memories())


def test_unit_conversions_and_deep_followup_answers():
    assert "77°F" in (try_math_or_conversion("convert 25C to F") or "")
    assert "6.21 miles" in (try_math_or_conversion("10 km to miles") or "")

    deep = generate_smart_demo_reply(
        messages=[
            {"role": "user", "content": "why is the sky blue?"},
            {"role": "assistant", "content": "short version: blue light scatters more 👀"},
            {"role": "user", "content": "explain more"},
        ],
        state=None,
        stimulus=Stimulus(intent="casual", is_casual=True),
    )
    assert "Rayleigh" in deep


def test_expanded_20_case_benchmark_passes():
    report = asyncio.run(AuraBenchmarkRunner().run(provider="demo"))
    assert report["total_cases"] >= 20
    assert report["passed_cases"] == report["total_cases"], f"Failed: {[c for c in report['cases'] if not c['passed']]}"
    assert report["overall_aura_score"] == 1.0
