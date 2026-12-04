"""Phase 2 Training Scaffolding: QLoRA SFT + DPO Alignment for Native Affective Model.

Run on a GPU machine (e.g. RunPod/Lambda A100 80GB) after exporting JSONL datasets from Phase 1:
    python -m src.training.train_qlora_dpo --stage sft --dataset data/sft_export.jsonl
    python -m src.training.train_qlora_dpo --stage dpo --dataset data/dpo_export.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path


def run_training(stage: str, base_model: str, dataset_path: Path, output_dir: Path) -> None:
    try:
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from trl import DPOConfig, DPOTrainer, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Phase-2 training requires GPU libraries: pip install datasets peft trl bitsandbytes accelerate"
        ) from exc

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto")

    if stage == "sft":
        args = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            num_train_epochs=3,
            learning_rate=2e-4,
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
        )
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            peft_config=lora_config,
            tokenizer=tokenizer,
        )
        trainer.train()
        trainer.save_model(str(output_dir / "sft_final"))
    elif stage == "dpo":
        dpo_args = DPOConfig(
            output_dir=str(output_dir),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            num_train_epochs=2,
            learning_rate=5e-5,
            beta=0.1,
            bf16=True,
            logging_steps=10,
        )
        trainer = DPOTrainer(
            model=model,
            args=dpo_args,
            train_dataset=dataset,
            peft_config=lora_config,
            processing_class=tokenizer,
        )
        trainer.train()
        trainer.save_model(str(output_dir / "dpo_final"))
    else:
        raise ValueError(f"Unknown training stage: {stage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 AffectiveAI QLoRA + DPO Trainer")
    parser.add_argument("--stage", choices=["sft", "dpo"], required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/aura-v1"))
    cli_args = parser.parse_args()
    run_training(cli_args.stage, cli_args.base_model, cli_args.dataset, cli_args.output_dir)
