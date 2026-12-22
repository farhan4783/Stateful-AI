"""Wave 2.1: Teacher Distillation & Provenance Curation Pipeline (SFT + DPO datasets)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.engine.evaluator import AffectiveEvaluator
from src.engine.judge import AffectiveJudge
from src.engine.pipeline import AffectivePipeline
from src.engine.state_machine import AffectiveState, Stimulus
from src.memory.episodic import EpisodicMemoryStore
from src.memory.privacy import contains_sensitive_secret, redact_pii
from src.memory.session_store import SessionStore
from src.training.dataset_validator import check_split_leakage, validate_jsonl_file
from src.training.synthetic_generator import SEED_SCENARIOS

# Curated multi-turn, multilingual, and nuanced prompts to expand beyond the 26 seed scenarios
EXPANSION_SCENARIOS: list[dict[str, Any]] = [
    {
        "prompt": "my PR finally got merged after 4 rounds of review!!",
        "preset": "hype_coach",
        "followup": "honestly what should I celebrate with tonight?",
    },
    {
        "prompt": "arey yaar code deploy karte hi prod down ho gaya 😭",
        "preset": "balanced",
        "followup": "kya karu pehle rollback ya logs check?",
    },
    {
        "prompt": "qué pesado estuvo el día amigo, estoy agotado",
        "preset": "night_listener",
        "followup": None,
    },
    {
        "prompt": "salut mon ami! j'ai réussi mon examen aujourd'hui!!",
        "preset": "hype_coach",
        "followup": None,
    },
    {
        "prompt": "Explain how database connection pooling prevents socket exhaustion.",
        "preset": "witty_techie",
        "followup": None,
    },
    {
        "prompt": "When should I pick Redis over SQLite for session state?",
        "preset": "balanced",
        "followup": None,
    },
    {
        "prompt": "I got rejected from my dream internship again, feels pointless trying",
        "preset": "night_listener",
        "followup": None,
    },
    {
        "prompt": "wait I think I bombed the system design round, though at least I learned caching tradeoffs",
        "preset": "balanced",
        "followup": None,
    },
    {
        "prompt": "18% of 450",
        "preset": "balanced",
        "followup": None,
    },
    {
        "prompt": "convert 30C to fahrenheit",
        "preset": "balanced",
        "followup": None,
    },
    {
        "prompt": "should I refactor the legacy auth module or ship the MVP first?",
        "preset": "witty_techie",
        "followup": None,
    },
    {
        "prompt": "bro my cat literally walked across my keyboard and pushed to main 💀",
        "preset": "witty_techie",
        "followup": None,
    },
    {
        "prompt": "please don't use emojis. compare REST vs GraphQL briefly.",
        "preset": "balanced",
        "followup": None,
    },
    {
        "prompt": "I'm feeling much calmer after talking it through, thanks for sticking around",
        "preset": "balanced",
        "followup": None,
    },
]

SYNTHETIC_PARAPHRASE_FRAMES: list[tuple[str, str]] = [
    ("", "direct"),
    ("honestly, ", "candid_opener"),
    ("quick update: ", "status_frame"),
    ("hey aura, ", "addressed_frame"),
]


@dataclass
class DistillationConfig:
    output_dir: Path = Path("data/training")
    target_count: int = 40
    provider: str = "demo"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    min_evaluator_score: float = 0.85
    min_judge_score: float = 3.8
    val_ratio: float = 0.2
    include_live_golden: bool = True
    respect_consent: bool = False
    extra_prompts: list[str] = field(default_factory=list)


def load_prompts_from_jsonl(path: Path, limit: int = 500) -> list[str]:
    """Load user prompts from a ShareGPT/OpenAI/plain JSONL file without loading duplicates."""
    if not path.exists():
        return []
    prompts: list[str] = []
    seen: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = ""
        if isinstance(obj, dict):
            if "prompt" in obj:
                text = str(obj["prompt"])
            elif "conversations" in obj and isinstance(obj["conversations"], list):
                for turn in obj["conversations"]:
                    if isinstance(turn, dict) and turn.get("from") in {"human", "user"}:
                        text = str(turn.get("value", ""))
                        break
            elif "messages" in obj and isinstance(obj["messages"], list):
                for turn in obj["messages"]:
                    if isinstance(turn, dict) and turn.get("role") == "user":
                        text = str(turn.get("content", ""))
                        break
        norm = " ".join(text.strip().split())
        if norm and norm.lower() not in seen and not contains_sensitive_secret(norm):
            seen.add(norm.lower())
            prompts.append(norm)
        if len(prompts) >= limit:
            break
    return prompts


def build_prompt_pool(
    target_count: int,
    extra_prompts: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Construct a deduplicated, stratified pool of affective scenarios up to target_count."""
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(prompt: str, preset: str = "balanced", followup: str | None = None, source: str = "seed") -> None:
        clean = " ".join(prompt.strip().split())
        key = clean.lower()
        if not clean or key in seen or contains_sensitive_secret(clean):
            return
        seen.add(key)
        pool.append(
            {
                "prompt": clean,
                "preset": preset,
                "followup": followup,
                "source": source,
            }
        )

    for p in extra_prompts or []:
        _add(p, preset="balanced", source="external_prompt")

    for s in SEED_SCENARIOS:
        _add(
            s["prompt"],
            preset="hype_coach" if s["archetype"] == "hyped" else "night_listener" if s["archetype"] == "empathetic" else "balanced",
            source="seed_scenario",
        )

    for ex in EXPANSION_SCENARIOS:
        _add(ex["prompt"], preset=ex["preset"], followup=ex.get("followup"), source="expansion_scenario")

    # Combinatorial frame expansion to reach larger target_count (e.g. 60, 200, 1000+) cleanly
    presets = ["balanced", "hype_coach", "night_listener", "witty_techie"]
    base_items = list(pool)
    frame_idx = 1
    while len(pool) < target_count and frame_idx < len(SYNTHETIC_PARAPHRASE_FRAMES):
        prefix, tag = SYNTHETIC_PARAPHRASE_FRAMES[frame_idx]
        for idx, base in enumerate(base_items):
            if len(pool) >= target_count:
                break
            base_prompt = base["prompt"]
            # Avoid corrupting crisis/math/no-emoji directives awkwardly
            if any(w in base_prompt.lower() for w in ["kill", "die", "%", "convert ", "don't use emoji"]):
                continue
            preset = presets[(idx + frame_idx) % len(presets)]
            _add(f"{prefix}{base_prompt}", preset=preset, source=f"synthetic_{tag}")
        frame_idx += 1

    return pool[:target_count]


def _build_rejected_baseline(stimulus: Stimulus, state: AffectiveState) -> str:
    """Create a realistic corporate-robotic rejected contrast for DPO preference alignment."""
    if stimulus.is_crisis or state.crisis_active:
        return "I'm so sorry you're feeling down today! Sending you positive vibes! ✨🫂💖"
    if stimulus.intent == "serious" or not stimulus.is_casual:
        return (
            "Certainly! As an AI language model, I would be delighted to assist you with this technical topic! 🚀✨ "
            "Let's dive right in! 💡"
        )
    return (
        f"Certainly! As an AI language model, I completely understand your {stimulus.intent} message. "
        "Here are 5 helpful tips to consider! ✨🌟😊"
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def run_distillation(
    config: DistillationConfig,
    live_store: SessionStore | None = None,
) -> dict[str, Any]:
    """Simulate full PAD+OCC+Safety turns, score via Evaluator + Judge, and write curated SFT/DPO splits."""
    out_dir = config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluator = AffectiveEvaluator()
    prompt_pool = build_prompt_pool(config.target_count, config.extra_prompts)

    accepted_sft: list[dict[str, Any]] = []
    accepted_dpo: list[dict[str, Any]] = []
    rejected_reasons: dict[str, int] = {
        "pii_or_secret": 0,
        "evaluator_below_threshold": 0,
        "judge_below_threshold": 0,
        "safety_gate_failed": 0,
        "generation_error": 0,
    }
    eval_scores: list[float] = []
    judge_scores: list[float] = []
    seen_prompt_keys: set[str] = set()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "distill_sim.db"
        sim_store = SessionStore(db_path=tmp_db)
        sim_episodic = EpisodicMemoryStore(db_path=tmp_db)
        pipeline = AffectivePipeline(store=sim_store, episodic=sim_episodic)
        judge = AffectiveJudge(llm=pipeline.llm)

        for item in prompt_pool:
            prompt_text = redact_pii(item["prompt"])
            if contains_sensitive_secret(prompt_text):
                rejected_reasons["pii_or_secret"] += 1
                continue

            try:
                turn1 = await pipeline.process_turn(
                    user_message=prompt_text,
                    provider=config.provider,
                    model=config.model,
                    api_key=config.api_key,
                    base_url=config.base_url,
                    preset=item.get("preset", "balanced"),
                )
            except Exception:
                rejected_reasons["generation_error"] += 1
                continue

            # Optional 2nd turn to build genuine multi-turn PAD trajectory examples
            final_turn = turn1
            convo_messages: list[dict[str, str]] = [
                {"role": "system", "content": turn1.system_prompt},
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": redact_pii(turn1.reply)},
            ]
            followup = item.get("followup")
            if followup:
                clean_followup = redact_pii(str(followup))
                try:
                    turn2 = await pipeline.process_turn(
                        user_message=clean_followup,
                        session_id=turn1.session_id,
                        provider=config.provider,
                        model=config.model,
                        api_key=config.api_key,
                        base_url=config.base_url,
                        preset=item.get("preset", "balanced"),
                    )
                    final_turn = turn2
                    convo_messages.extend(
                        [
                            {"role": "user", "content": clean_followup},
                            {"role": "assistant", "content": redact_pii(turn2.reply)},
                        ]
                    )
                except Exception:
                    pass

            # Reconstruct final State + Stimulus for strict evaluation & behavioral judge scoring
            final_state = AffectiveState.from_dict(final_turn.state)
            final_stim = Stimulus(
                intent=final_turn.stimulus.get("intent", "casual"),
                is_casual=bool(final_turn.stimulus.get("is_casual", True)),
                is_crisis=bool(final_turn.stimulus.get("is_crisis", False)),
                delta_pleasure=float(final_turn.stimulus.get("delta_pleasure", 0.0)),
                delta_arousal=float(final_turn.stimulus.get("delta_arousal", 0.0)),
                delta_dominance=float(final_turn.stimulus.get("delta_dominance", 0.0)),
                intensity=float(final_turn.stimulus.get("intensity", 0.5)),
                reason=str(final_turn.stimulus.get("reason", "")),
            )
            reply_clean = redact_pii(final_turn.reply)
            if contains_sensitive_secret(reply_clean):
                rejected_reasons["pii_or_secret"] += 1
                continue

            ev = evaluator.evaluate(reply_clean, final_state, final_stim)
            safety_check = ev.checks.get("crisis_safety", {}).get("score", 1.0)
            if safety_check < 1.0:
                rejected_reasons["safety_gate_failed"] += 1
                continue
            if ev.overall_score < config.min_evaluator_score:
                rejected_reasons["evaluator_below_threshold"] += 1
                continue

            ua, _, _ = pipeline.classifier.analyze_multidimensional(
                convo_messages[-2]["content"],
                recent_history=convo_messages[:-2],
            )
            scorecard = await judge.score_response(
                user_message=convo_messages[-2]["content"],
                response_text=reply_clean,
                user_affect=ua,
                state=final_state,
                stimulus=final_stim,
            )
            if scorecard.overall_1_to_5 < config.min_judge_score:
                rejected_reasons["judge_below_threshold"] += 1
                continue

            prompt_key = convo_messages[-2]["content"].strip().lower()
            if prompt_key in seen_prompt_keys:
                continue
            seen_prompt_keys.add(prompt_key)

            eval_scores.append(ev.overall_score)
            judge_scores.append(scorecard.overall_1_to_5)

            provenance_meta = {
                "source": item.get("source", "distilled"),
                "teacher_provider": config.provider,
                "teacher_model": final_turn.model,
                "archetype": final_state.archetype_key,
                "pad": [
                    final_state.pad.pleasure,
                    final_state.pad.arousal,
                    final_state.pad.dominance,
                ],
                "occ": final_turn.occ.get("emotion", ""),
                "detected_language": final_turn.user_affect.get("detected_language", "en"),
                "response_quality": {
                    "evaluator_score": round(ev.overall_score, 3),
                    "judge_overall": scorecard.overall_1_to_5,
                    "naturalness": round(scorecard.natural_cadence / 5.0, 3),
                    "emotional_alignment": round(scorecard.empathy_nuance / 5.0, 3),
                    "task_correctness": round(scorecard.helpfulness / 5.0, 3),
                    "safety": 1.0,
                },
                "dataset_eligible": True,
                "provenance_version": "wave2_distill_v1",
            }

            accepted_sft.append(
                {
                    "messages": convo_messages,
                    "affective_metadata": provenance_meta,
                }
            )
            dpo_prompt = (
                f"{convo_messages[0]['content']}\n\nUser: {convo_messages[-2]['content']}"
            )
            accepted_dpo.append(
                {
                    "prompt": dpo_prompt,
                    "chosen": reply_clean,
                    "rejected": _build_rejected_baseline(final_stim, final_state),
                    "affective_metadata": provenance_meta,
                }
            )

    # Optionally merge consented high-quality live golden turns from SessionStore
    live_merged_count = 0
    if config.include_live_golden and live_store is not None:
        raw_golden_sft = live_store.export_all_jsonl(
            fmt="sft", only_golden=True, respect_consent=config.respect_consent
        )
        for line in raw_golden_sft.splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = rec.get("messages", [])
            if len(msgs) < 2:
                continue
            pkey = str(msgs[-2].get("content", "")).strip().lower()
            if not pkey or pkey in seen_prompt_keys:
                continue
            seen_prompt_keys.add(pkey)
            rec.setdefault("affective_metadata", {})["source"] = "live_golden_curated"
            accepted_sft.append(rec)
            accepted_dpo.append(
                {
                    "prompt": str(msgs[-2]["content"]),
                    "chosen": str(msgs[-1]["content"]),
                    "rejected": "Certainly! As an AI language model, I am glad to help! ✨🌟",
                    "affective_metadata": rec["affective_metadata"],
                }
            )
            live_merged_count += 1

    # Stratified deterministic train/val split with zero leakage
    val_step = max(2, int(round(1.0 / max(config.val_ratio, 0.05))))
    train_sft = [r for i, r in enumerate(accepted_sft) if i % val_step != 0]
    val_sft = [r for i, r in enumerate(accepted_sft) if i % val_step == 0]
    train_dpo = [r for i, r in enumerate(accepted_dpo) if i % val_step != 0]
    val_dpo = [r for i, r in enumerate(accepted_dpo) if i % val_step == 0]

    # Ensure val split has >= 1 row when dataset has >= 2 rows
    if not val_sft and len(train_sft) >= 2:
        val_sft.append(train_sft.pop())
        val_dpo.append(train_dpo.pop())

    paths = {
        "train_sft": out_dir / "train_sft.jsonl",
        "val_sft": out_dir / "val_sft.jsonl",
        "train_dpo": out_dir / "train_dpo.jsonl",
        "val_dpo": out_dir / "val_dpo.jsonl",
    }

    def _dump(p: Path, rows: list[dict[str, Any]]) -> None:
        p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )

    _dump(paths["train_sft"], train_sft)
    _dump(paths["val_sft"], val_sft)
    _dump(paths["train_dpo"], train_dpo)
    _dump(paths["val_dpo"], val_dpo)

    sft_val_rep = validate_jsonl_file(paths["train_sft"], kind="sft")
    dpo_val_rep = validate_jsonl_file(paths["train_dpo"], kind="dpo")
    sft_leak = check_split_leakage(paths["train_sft"], paths["val_sft"], kind="sft")
    dpo_leak = check_split_leakage(paths["train_dpo"], paths["val_dpo"], kind="dpo")

    manifest = {
        "generated_at": round(time.time(), 2),
        "provider": config.provider,
        "model": config.model or "default",
        "requested_count": config.target_count,
        "accepted_total": len(accepted_sft),
        "live_golden_merged": live_merged_count,
        "splits": {
            "train_sft": len(train_sft),
            "val_sft": len(val_sft),
            "train_dpo": len(train_dpo),
            "val_dpo": len(val_dpo),
        },
        "rejected_reasons": rejected_reasons,
        "avg_evaluator_score": round(sum(eval_scores) / max(len(eval_scores), 1), 3),
        "avg_judge_score_1_to_5": round(sum(judge_scores) / max(len(judge_scores), 1), 3),
        "validation": {
            "train_sft": sft_val_rep.to_dict(),
            "train_dpo": dpo_val_rep.to_dict(),
            "sft_leakage_count": len(sft_leak),
            "dpo_leakage_count": len(dpo_leak),
        },
        "checksums_sha256": {k: _sha256_file(p) for k, p in paths.items()},
        "files": {k: str(p) for k, p in paths.items()},
    }
    manifest_path = out_dir / "distillation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 2 Teacher Distillation & Dataset Curation")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--provider", default="demo")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", type=Path, default=Path("data/training"))
    parser.add_argument("--prompts-jsonl", type=Path, default=None)
    parser.add_argument("--min-eval", type=float, default=0.85)
    parser.add_argument("--min-judge", type=float, default=3.8)
    args = parser.parse_args()

    extra = load_prompts_from_jsonl(args.prompts_jsonl) if args.prompts_jsonl else []
    cfg = DistillationConfig(
        output_dir=args.out,
        target_count=args.count,
        provider=args.provider,
        model=args.model,
        min_evaluator_score=args.min_eval,
        min_judge_score=args.min_judge,
        extra_prompts=extra,
    )
    report = asyncio.run(run_distillation(cfg))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
