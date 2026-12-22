"""Local dense semantic vector embeddings stored as float32 BLOBs in SQLite."""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
from typing import Sequence

EMBEDDING_DIM = 128

# Semantic concept clusters allow zero-keyword-overlap paraphrase matching offline.
CONCEPT_CLUSTERS: list[tuple[str, set[str]]] = [
    ("backend_engineering", {"backend", "server", "api", "endpoint", "database", "sql", "postgres", "redis", "python", "go", "golang", "rust", "node", "fastapi", "django"}),
    ("frontend_ui", {"frontend", "ui", "ux", "react", "nextjs", "css", "html", "browser", "extension", "chrome", "interface", "design"}),
    ("project_building", {"project", "app", "platform", "startup", "product", "build", "building", "creating", "developing", "progress", "launched", "shipped", "work"}),
    ("ai_ml", {"ai", "llm", "model", "chatbot", "emotion", "affective", "training", "lora", "qlora", "dpo", "sft", "embedding", "rag"}),
    ("games_chess", {"chess", "game", "gaming", "multiplayer", "board", "match", "player"}),
    ("career_school", {"job", "internship", "offer", "interview", "exam", "test", "grade", "university", "college", "boss", "manager", "promotion"}),
    ("pets_family", {"dog", "cat", "pet", "puppy", "kitten", "animal", "mom", "dad", "brother", "sister", "friend", "partner"}),
    ("food_drink", {"eat", "food", "dinner", "lunch", "breakfast", "coffee", "tea", "pizza", "ramen", "hungry", "restaurant", "cook"}),
    ("fatigue_sleep", {"tired", "exhausted", "drained", "sleep", "insomnia", "rest", "nap", "fatigue", "burnt", "burnout"}),
    ("joy_celebration", {"happy", "excited", "hyped", "thrilled", "proud", "passed", "won", "awesome", "amazing", "celebrate"}),
    ("stress_worry", {"stressed", "anxious", "worried", "nervous", "scared", "overwhelmed", "sad", "disappointed", "frustrated", "crashed"}),
]

_WORD_TO_CLUSTERS: dict[str, list[int]] = {}
for c_idx, (_, words) in enumerate(CONCEPT_CLUSTERS):
    for w in words:
        _WORD_TO_CLUSTERS.setdefault(w, []).append(c_idx)


def _hash_bucket(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest[:4], "little")
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return val % dim, sign


def compute_dense_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Compute a normalized dense semantic vector (uses optional SentenceTransformer or local concept+subword projection)."""
    use_st = os.getenv("AURA_USE_SENTENCE_TRANSFORMER", "false").lower() == "true"
    if use_st:
        try:
            vec = _try_sentence_transformer(text)
            if vec is not None:
                return vec
        except Exception:
            pass

    vec = [0.0] * dim
    lower = text.lower()
    tokens = re.findall(r"[a-z0-9_+#]+", lower)

    # 1. Semantic concept-cluster activation (first 32 dims dedicated to concept anchors)
    cluster_dims = min(32, dim // 2)
    for tok in tokens:
        for c_idx in _WORD_TO_CLUSTERS.get(tok, []):
            vec[c_idx % cluster_dims] += 2.2
            vec[(c_idx * 7 + 3) % cluster_dims] += 1.1

    # 2. Word + character 3-gram random projection across remaining dims
    proj_start = cluster_dims
    proj_span = dim - proj_start
    for tok in tokens:
        idx, sign = _hash_bucket(f"w:{tok}", proj_span)
        vec[proj_start + idx] += sign * 1.0
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                g = tok[i : i + 3]
                g_idx, g_sign = _hash_bucket(f"g:{g}", proj_span)
                vec[proj_start + g_idx] += g_sign * 0.35

    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0.0:
        vec = [x / norm for x in vec]
    return vec


_ST_MODEL = None


def _try_sentence_transformer(text: str) -> list[float] | None:
    global _ST_MODEL
    if _ST_MODEL is None:
        from sentence_transformers import SentenceTransformer

        model_name = os.getenv("AURA_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        _ST_MODEL = SentenceTransformer(model_name, local_files_only=True)
    emb = _ST_MODEL.encode(text, normalize_embeddings=True)
    return [float(x) for x in emb]


def pack_embedding(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_embedding(blob: bytes) -> list[float]:
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob[: count * 4]))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    return float(dot)
