"""Phase 2 Training Pipeline: Multi-Turn PAD-Conditioned QLoRA SFT + DPO Alignment + Serving Exports.

Run on a GPU machine (e.g. RunPod/Lambda A100 80GB) after generating/distilling validated JSONL datasets:
    python -m src.training.train_qlora_dpo --stage sft --dataset data/training/train_sft.jsonl --val-dataset data/training/val_sft.jsonl
    python -m src.training.train_qlora_dpo --stage dpo --dataset data/training/train_dpo.jsonl --val-dataset data/training/val_dpo.jsonl --merge-adapter
    python -m src.training.train_qlora_dpo --stage all --dataset data/training/train_sft.jsonl --val-dataset data/training/val_sft.jsonl --dpo-dataset data/training/train_dpo.jsonl --dpo-val-dataset data/training/val_dpo.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from src.training.dataset_validator import check_split_leakage, validate_jsonl_file


def format_multiturn_sft_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Normalize SFT records into system + multi-turn user/assistant chat messages with PAD tags."""
    raw_msgs = record.get("messages", [])
    cleaned: list[dict[str, str]] = []
    has_system = False
    for m in raw_msgs:
        role = str(m.get("role", "user")).strip().lower()
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            has_system = True
        cleaned.append({"role": role, "content": content})

    if not has_system:
        meta = record.get("affective_metadata", {}) or {}
        pad = meta.get("pad") or [0.25, -0.05, 0.15]
        arch = meta.get("archetype", "chill")
        occ = meta.get("occ", "Contentment")
        if isinstance(pad, dict):
            pad_vec = [pad.get("pleasure", 0.25), pad.get("arousal", -0.05), pad.get("dominance", 0.15)]
        else:
            pad_vec = pad
        sys_tag = (
            "You are Aura, an emotionally aware conversational AI with genuine mood continuity. "
            f"[Archetype={arch} | PAD=({pad_vec[0]:+.2f},{pad_vec[1]:+.2f},{pad_vec[2]:+.2f}) | OCC={occ}]"
        )
        cleaned.insert(0, {"role": "system", "content": sys_tag})
    return cleaned


def write_ollama_modelfile(model_dir: Path, base_gguf_or_tag: str = "qwen2.5:14b") -> Path:
    """Emit an Ollama Modelfile configured with Aura's default affective temperature & stop tokens."""
    model_dir.mkdir(parents=True, exist_ok=True)
    modelfile = model_dir / "Modelfile"
    modelfile.write_text(
        f"FROM {base_gguf_or_tag}\n"
        "PARAMETER temperature 0.82\n"
        "PARAMETER top_p 0.92\n"
        "PARAMETER repeat_penalty 1.12\n"
        'SYSTEM "You are Aura, a stateful emotionally expressive AI with natural human texting rhythm."\n',
        encoding="utf-8",
    )
    return modelfile


def write_vllm_serving_config(
    model_dir: Path,
    model_path: str | Path = "checkpoints/aura-v1/dpo_merged",
    served_model_name: str = "aura-native-v1",
    port: int = 8088,
) -> Path:
    """Emit a production vLLM OpenAI-compatible serving config (<200ms target latency)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = model_dir / "vllm_serve.json"
    cfg = {
        "served_model_name": served_model_name,
        "model": str(model_path),
        "dtype": "bfloat16",
        "quantization": None,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
        "enable_prefix_caching": True,
        "host": "0.0.0.0",
        "port": port,
        "recommended_sampling": {
            "temperature": 0.82,
            "top_p": 0.92,
            "repetition_penalty": 1.12,
        },
        "cli_command": (
            f"python -m vllm.entrypoints.openai.api_server "
            f"--model {model_path} --served-model-name {served_model_name} "
            f"--dtype bfloat16 --max-model-len 8192 --enable-prefix-caching --port {port}"
        ),
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path


def write_gguf_export_script(
    model_dir: Path,
    merged_dir: str | Path = "checkpoints/aura-v1/dpo_merged",
    quant_type: str = "Q4_K_M",
    ollama_tag: str = "aura-native-v1",
) -> Path:
    """Emit GGUF quantization & Ollama registration commands for local/edge deployment."""
    model_dir.mkdir(parents=True, exist_ok=True)
    script_path = model_dir / "export_gguf.sh"
    f16_gguf = model_dir / f"{ollama_tag}-f16.gguf"
    quant_gguf = model_dir / f"{ollama_tag}-{quant_type.lower()}.gguf"
    script_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        f"# 1. Convert merged HuggingFace weights -> F16 GGUF\n"
        f"python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outfile {f16_gguf} --outtype f16\n\n"
        f"# 2. Quantize F16 -> {quant_type} for fast desktop/VRAM inference\n"
        f"./llama.cpp/build/bin/llama-quantize {f16_gguf} {quant_gguf} {quant_type}\n\n"
        f"# 3. Register with Ollama\n"
        f"ollama create {ollama_tag} -f {model_dir / 'Modelfile'}\n",
        encoding="utf-8",
    )
    return script_path


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_training_plan(
    stage: str,
    base_model: str,
    dataset_path: Path,
    output_dir: Path,
    val_dataset_path: Path | None = None,
    dpo_dataset_path: Path | None = None,
    dpo_val_dataset_path: Path | None = None,
    use_4bit: bool = True,
) -> dict[str, Any]:
    """Validate datasets/splits, check multi-turn formatting, and emit training & serving artifacts."""
    stages_to_check: list[tuple[str, Path, Path | None]] = []
    if stage in {"sft", "dpo"}:
        stages_to_check.append((stage, dataset_path, val_dataset_path))
    elif stage == "all":
        stages_to_check.append(("sft", dataset_path, val_dataset_path))
        if dpo_dataset_path is None:
            raise ValueError("Chained stage='all' requires --dpo-dataset path.")
        stages_to_check.append(("dpo", dpo_dataset_path, dpo_val_dataset_path))
    else:
        raise ValueError(f"Unknown training stage: {stage}")

    validation_summary: dict[str, Any] = {}
    multiturn_count = 0
    dataset_hashes: dict[str, str] = {}

    for st_kind, tr_path, va_path in stages_to_check:
        report = validate_jsonl_file(tr_path, kind=st_kind)
        if not report.passed:
            raise ValueError(f"Dataset validation failed before {st_kind} training: {report.to_dict()}")
        dataset_hashes[f"{st_kind}_train"] = _file_sha256(tr_path)

        if st_kind == "sft":
            for raw in tr_path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                msgs = format_multiturn_sft_messages(json.loads(raw))
                if sum(1 for m in msgs if m["role"] == "user") > 1:
                    multiturn_count += 1

        val_rep_dict = None
        leakage: list[str] = []
        if va_path is not None:
            val_report = validate_jsonl_file(va_path, kind=st_kind)
            if not val_report.passed:
                raise ValueError(f"Validation split failed {st_kind} checks: {val_report.to_dict()}")
            leakage = check_split_leakage(tr_path, va_path, kind=st_kind)
            if leakage:
                raise ValueError(f"Train/val prompt leakage detected for {len(leakage)} prompts in {st_kind}.")
            dataset_hashes[f"{st_kind}_val"] = _file_sha256(va_path)
            val_rep_dict = val_report.to_dict()

        validation_summary[st_kind] = {
            "train": report.to_dict(),
            "val": val_rep_dict,
            "leakage_count": len(leakage),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_path = output_dir / ("dpo_merged" if stage in {"dpo", "all"} else "sft_merged")
    modelfile_path = write_ollama_modelfile(output_dir, base_gguf_or_tag="aura-native-v1-q4_k_m.gguf")
    vllm_path = write_vllm_serving_config(output_dir, model_path=merged_path)
    gguf_script = write_gguf_export_script(output_dir, merged_dir=merged_path)

    manifest = {
        "prepared_at": round(time.time(), 2),
        "stage": stage,
        "base_model": base_model,
        "quantization_4bit_nf4": use_4bit,
        "lora_config": {
            "r": 64,
            "lora_alpha": 128,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
        "sft_hyperparams": {"epochs": 3, "learning_rate": 2e-4, "lr_scheduler": "cosine", "warmup_ratio": 0.05},
        "dpo_hyperparams": {"epochs": 2, "learning_rate": 5e-5, "beta": 0.1, "lr_scheduler": "cosine"},
        "multiturn_sft_examples": multiturn_count,
        "validation": validation_summary,
        "dataset_checksums_sha256": dataset_hashes,
        "artifacts": {
            "modelfile": str(modelfile_path),
            "vllm_config": str(vllm_path),
            "gguf_script": str(gguf_script),
        },
    }
    manifest_path = output_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def run_training(
    stage: str,
    base_model: str,
    dataset_path: Path,
    output_dir: Path,
    val_dataset_path: Path | None = None,
    dpo_dataset_path: Path | None = None,
    dpo_val_dataset_path: Path | None = None,
    use_4bit: bool = True,
    merge_adapter: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    plan = prepare_training_plan(
        stage=stage,
        base_model=base_model,
        dataset_path=dataset_path,
        output_dir=output_dir,
        val_dataset_path=val_dataset_path,
        dpo_dataset_path=dpo_dataset_path,
        dpo_val_dataset_path=dpo_val_dataset_path,
        use_4bit=use_4bit,
    )
    if dry_run:
        return plan

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Phase-2 GPU training requires GPU libraries: pip install datasets peft trl bitsandbytes accelerate. "
            "Pass --dry-run on CPU to validate datasets & export serving manifests."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        if use_4bit
        else None
    )

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    def _run_sft_stage(tr_p: Path, va_p: Path | None) -> Path:
        raw_train = load_dataset("json", data_files=str(tr_p), split="train")
        raw_eval = load_dataset("json", data_files=str(va_p), split="train") if va_p and va_p.exists() else None
        raw_train = raw_train.map(lambda r: {"messages": format_multiturn_sft_messages(r)})
        if raw_eval is not None:
            raw_eval = raw_eval.map(lambda r: {"messages": format_multiturn_sft_messages(r)})

        model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto", quantization_config=bnb_config)
        sft_args = SFTConfig(
            output_dir=str(output_dir / "sft_runs"),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            num_train_epochs=3,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            bf16=True,
            gradient_checkpointing=True,
            logging_steps=10,
            eval_strategy="epoch" if raw_eval is not None else "no",
            save_strategy="epoch",
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=raw_train,
            eval_dataset=raw_eval,
            peft_config=lora_config,
            processing_class=tokenizer,
        )
        trainer.train()
        sft_final = output_dir / "sft_final"
        trainer.save_model(str(sft_final))
        if merge_adapter and hasattr(trainer.model, "merge_and_unload"):
            sft_merged = output_dir / "sft_merged"
            merged = trainer.model.merge_and_unload()
            merged.save_pretrained(str(sft_merged))
            tokenizer.save_pretrained(str(sft_merged))
            write_ollama_modelfile(sft_merged, base_gguf_or_tag=str(sft_merged))
            return sft_merged
        return sft_final

    def _run_dpo_stage(tr_p: Path, va_p: Path | None, init_model_path: str | Path) -> Path:
        train_ds = load_dataset("json", data_files=str(tr_p), split="train")
        eval_ds = load_dataset("json", data_files=str(va_p), split="train") if va_p and va_p.exists() else None
        model = AutoModelForCausalLM.from_pretrained(
            str(init_model_path), device_map="auto", quantization_config=bnb_config
        )
        dpo_args = DPOConfig(
            output_dir=str(output_dir / "dpo_runs"),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            num_train_epochs=2,
            learning_rate=5e-5,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            beta=0.1,
            bf16=True,
            gradient_checkpointing=True,
            logging_steps=10,
            eval_strategy="epoch" if eval_ds is not None else "no",
            save_strategy="epoch",
        )
        trainer = DPOTrainer(
            model=model,
            args=dpo_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            peft_config=lora_config,
            processing_class=tokenizer,
        )
        trainer.train()
        dpo_final = output_dir / "dpo_final"
        trainer.save_model(str(dpo_final))
        if merge_adapter and hasattr(trainer.model, "merge_and_unload"):
            dpo_merged = output_dir / "dpo_merged"
            merged = trainer.model.merge_and_unload()
            merged.save_pretrained(str(dpo_merged))
            tokenizer.save_pretrained(str(dpo_merged))
            write_ollama_modelfile(dpo_merged, base_gguf_or_tag=str(dpo_merged))
            write_vllm_serving_config(dpo_merged, model_path=dpo_merged)
            write_gguf_export_script(dpo_merged, merged_dir=dpo_merged)
            return dpo_merged
        return dpo_final

    if stage == "sft":
        plan["final_model_dir"] = str(_run_sft_stage(dataset_path, val_dataset_path))
    elif stage == "dpo":
        plan["final_model_dir"] = str(_run_dpo_stage(dataset_path, val_dataset_path, base_model))
    elif stage == "all":
        sft_out = _run_sft_stage(dataset_path, val_dataset_path)
        assert dpo_dataset_path is not None
        next_base = sft_out if (output_dir / "sft_merged").exists() else base_model
        if not (output_dir / "sft_merged").exists():
            # Merge LoRA SFT adapter into base before starting DPO
            base_m = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto")
            merged_sft = PeftModel.from_pretrained(base_m, str(sft_out)).merge_and_unload()
            sft_merged = output_dir / "sft_merged"
            merged_sft.save_pretrained(str(sft_merged))
            tokenizer.save_pretrained(str(sft_merged))
            next_base = sft_merged
        plan["final_model_dir"] = str(_run_dpo_stage(dpo_dataset_path, dpo_val_dataset_path, next_base))

    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 AffectiveAI QLoRA + DPO Trainer")
    parser.add_argument("--stage", choices=["sft", "dpo", "all"], required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--val-dataset", type=Path, default=None)
    parser.add_argument("--dpo-dataset", type=Path, default=None)
    parser.add_argument("--dpo-val-dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/aura-v1"))
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--merge-adapter", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    cli_args = parser.parse_args()
    out = run_training(
        cli_args.stage,
        cli_args.base_model,
        cli_args.dataset,
        cli_args.output_dir,
        val_dataset_path=cli_args.val_dataset,
        dpo_dataset_path=cli_args.dpo_dataset,
        dpo_val_dataset_path=cli_args.dpo_val_dataset,
        use_4bit=not cli_args.no_4bit,
        merge_adapter=cli_args.merge_adapter,
        dry_run=cli_args.dry_run,
    )
    print(json.dumps(out, indent=2))
