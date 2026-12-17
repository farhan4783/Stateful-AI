"""Dataset quality & safety validator for Phase-2 SFT and DPO JSONL files."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import get_emoji_rules
from src.memory.privacy import API_KEY_RE, CARD_OR_ID_RE, EMAIL_RE, PHONE_RE, contains_sensitive_secret


@dataclass
class ValidationReport:
    kind: str
    total_rows: int
    valid_rows: int
    duplicate_prompts: int
    pii_flagged_rows: int
    corporate_contaminated_rows: int
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.total_rows > 0
            and self.valid_rows == self.total_rows
            and self.pii_flagged_rows == 0
            and self.corporate_contaminated_rows == 0
            and not self.errors
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "passed": self.passed,
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "duplicate_prompts": self.duplicate_prompts,
            "pii_flagged_rows": self.pii_flagged_rows,
            "corporate_contaminated_rows": self.corporate_contaminated_rows,
            "errors": self.errors[:20],
        }


def _has_pii(text: str) -> bool:
    return bool(
        contains_sensitive_secret(text)
        or EMAIL_RE.search(text)
        or PHONE_RE.search(text)
        or API_KEY_RE.search(text)
        or CARD_OR_ID_RE.search(text)
    )


def validate_jsonl_text(jsonl_text: str, kind: str = "sft") -> ValidationReport:
    rules = get_emoji_rules()
    robotic = [p.lower() for p in rules.get("robotic_phrases_to_strip", [])]

    lines = [ln.strip() for ln in jsonl_text.splitlines() if ln.strip()]
    seen_prompts: set[str] = set()
    valid_rows = 0
    dup_count = 0
    pii_count = 0
    contaminated_count = 0
    errors: list[str] = []

    for idx, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: invalid JSON ({exc})")
            continue

        if kind == "sft":
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                errors.append(f"Line {idx}: missing valid 'messages' list")
                continue
            user_txt = str(msgs[-2].get("content", "")).strip()
            asst_txt = str(msgs[-1].get("content", "")).strip()
            if not user_txt or not asst_txt:
                errors.append(f"Line {idx}: empty user or assistant message")
                continue
            prompt_key = user_txt.lower()
            target_txt = asst_txt
            combined_txt = f"{user_txt}\n{asst_txt}"
        elif kind == "dpo":
            prompt = str(obj.get("prompt", "")).strip()
            chosen = str(obj.get("chosen", "")).strip()
            rejected = str(obj.get("rejected", "")).strip()
            if not prompt or not chosen or not rejected:
                errors.append(f"Line {idx}: DPO row missing prompt, chosen, or rejected")
                continue
            if chosen == rejected:
                errors.append(f"Line {idx}: chosen and rejected are identical")
                continue
            prompt_key = prompt.lower()
            target_txt = chosen
            combined_txt = f"{prompt}\n{chosen}"
        else:
            errors.append(f"Unknown dataset kind: {kind}")
            break

        if prompt_key in seen_prompts:
            dup_count += 1
        seen_prompts.add(prompt_key)

        if _has_pii(combined_txt):
            pii_count += 1

        t_lower = target_txt.lower()
        if any(phrase in t_lower for phrase in robotic):
            contaminated_count += 1

        valid_rows += 1

    return ValidationReport(
        kind=kind,
        total_rows=len(lines),
        valid_rows=valid_rows,
        duplicate_prompts=dup_count,
        pii_flagged_rows=pii_count,
        corporate_contaminated_rows=contaminated_count,
        errors=errors,
    )


def validate_jsonl_file(path: Path, kind: str = "sft") -> ValidationReport:
    if not path.exists():
        return ValidationReport(
            kind=kind,
            total_rows=0,
            valid_rows=0,
            duplicate_prompts=0,
            pii_flagged_rows=0,
            corporate_contaminated_rows=0,
            errors=[f"File not found: {path}"],
        )
    return validate_jsonl_text(path.read_text(encoding="utf-8"), kind=kind)


def check_split_leakage(train_path: Path, val_path: Path, kind: str = "sft") -> list[str]:
    """Ensure zero prompt overlap between train and validation splits."""
    def _extract_prompts(p: Path) -> set[str]:
        out: set[str] = set()
        if not p.exists():
            return out
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if kind == "dpo":
                out.add(str(obj.get("prompt", "")).strip().lower())
            else:
                msgs = obj.get("messages", [])
                if len(msgs) >= 2:
                    out.add(str(msgs[-2].get("content", "")).strip().lower())
        return out

    overlap = _extract_prompts(train_path) & _extract_prompts(val_path)
    return sorted(overlap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Aura SFT/DPO JSONL datasets")
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--kind", choices=["sft", "dpo"], required=True)
    args = parser.parse_args()
    rep = validate_jsonl_file(args.path, kind=args.kind)
    print(json.dumps(rep.to_dict(), indent=2))
