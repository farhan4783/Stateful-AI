"""Phase 2 Training Pipeline: QLoRA SFT + DPO Alignment + Validation + Ollama Modelfile Export.

Run on a GPU machine (e.g. RunPod/Lambda A100 80GB) after generating/exporting validated JSONL datasets:
    python -m src.training.train_qlora_dpo --stage sft --dataset data/training/train_sft.jsonl --val-dataset data/training/val_sft.jsonl
    python -m src.training.train_qlora_dpo --stage dpo --dataset data/training/train_dpo.jsonl --val-dataset data/training/val_dpo.jsonl --merge-adapter
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.dataset_validator import check_split_leakage, validate_jsonl_file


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


def run_training(
    stage: str,
    base_model: str,
    dataset_path: Path,
    output_dir: Path,
    val_dataset_path: Path | None = None,
    use_4bit: bool = True,
    merge_adapter: bool = False,
) -> None:
    report = validate_jsonl_file(dataset_path, kind=stage)
    if not report.passed:
        raise ValueError(f"Dataset validation failed before training: {report.to_dict()}")

    if val_dataset_path is not None:
        val_report = validate_jsonl_file(val_dataset_path, kind=stage)
        if not val_report.passed:
            raise ValueError(f"Validation split failed checks: {val_report.to_dict()}")
        overlap = check_split_leakage(dataset_path, val_dataset_path, kind=stage)
        if overlap:
            raise ValueError(f"Train/val prompt leakage detected for {len(overlap)} prompts.")

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Phase-2 training requires GPU libraries: pip install datasets peft trl bitsandbytes accelerate"
        ) from exc

    train_ds = load_dataset("json", data_files=str(dataset_path), split="train")
    eval_ds = (
        load_dataset("json", data_files=str(val_dataset_path), split="train")
        if val_dataset_path and val_dataset_path.exists()
        else None
    )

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

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map="auto",
        quantization_config=bnb_config,
    )

    if stage == "sft":
        sft_args = SFTConfig(
            output_dir=str(output_dir),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            num_train_epochs=3,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            bf16=True,
            gradient_checkpointing=True,
            logging_steps=10,
            eval_strategy="epoch" if eval_ds is not None else "no",
            save_strategy="epoch",
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            peft_config=lora_config,
            processing_class=tokenizer,
        )
        trainer.train()
        final_dir = output_dir / "sft_final"
        trainer.save_model(str(final_dir))
    elif stage == "dpo":
        dpo_args = DPOConfig(
            output_dir=str(output_dir),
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
        final_dir = output_dir / "dpo_final"
        trainer.save_model(str(final_dir))
    else:
        raise ValueError(f"Unknown training stage: {stage}")

    if merge_adapter and hasattr(trainer.model, "merge_and_unload"):
        merged_dir = output_dir / f"{stage}_merged"
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        write_ollama_modelfile(merged_dir, base_gguf_or_tag=str(merged_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 AffectiveAI QLoRA + DPO Trainer")
    parser.add_argument("--stage", choices=["sft", "dpo"], required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--val-dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/aura-v1"))
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--merge-adapter", action="store_true")
    cli_args = parser.parse_args()
    run_training(
        cli_args.stage,
        cli_args.base_model,
        cli_args.dataset,
        cli_args.output_dir,
        val_dataset_path=cli_args.val_dataset,
        use_4bit=not cli_args.no_4bit,
        merge_adapter=cli_args.merge_adapter,
    )
