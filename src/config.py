"""Configuration loader for PAD profiles, emoji rules, and environment settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"

load_dotenv(ROOT_DIR / ".env")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def get_emotion_profiles() -> dict[str, Any]:
    return _load_yaml(CONFIG_DIR / "emotion_profiles.yaml")


@lru_cache(maxsize=1)
def get_emoji_rules() -> dict[str, Any]:
    return _load_yaml(CONFIG_DIR / "emoji_rules.yaml")


def get_setting(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def get_db_path() -> Path:
    raw = get_setting("AFFECTIVE_DB_PATH", "data/affective_memory.db")
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
