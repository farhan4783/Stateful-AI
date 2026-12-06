"""Structured logging, latency metrics, and provider usage telemetry."""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

logger = logging.getLogger("aura.middleware")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class MetricsRegistry:
    """Thread-safe in-process operational metrics for Aura middleware."""

    _lock: Lock = field(default_factory=Lock)
    total_requests: int = 0
    total_errors: int = 0
    total_llm_calls: int = 0
    total_llm_retries: int = 0
    total_estimated_tokens: int = 0
    latency_sum_ms: float = 0.0
    provider_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    intent_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    safety_triggers: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def record_request(self, latency_ms: float, is_error: bool = False) -> None:
        with self._lock:
            self.total_requests += 1
            self.latency_sum_ms += latency_ms
            if is_error:
                self.total_errors += 1

    def record_turn(
        self,
        provider: str,
        intent: str,
        estimated_tokens: int,
        safety_level: str = "safe",
    ) -> None:
        with self._lock:
            self.total_llm_calls += 1
            self.total_estimated_tokens += max(0, estimated_tokens)
            self.provider_counts[provider] += 1
            self.intent_counts[intent] += 1
            if safety_level != "safe":
                self.safety_triggers[safety_level] += 1

    def record_retry(self) -> None:
        with self._lock:
            self.total_llm_retries += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_lat = self.latency_sum_ms / max(self.total_requests, 1)
            return {
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "avg_latency_ms": round(avg_lat, 2),
                "total_llm_calls": self.total_llm_calls,
                "total_llm_retries": self.total_llm_retries,
                "total_estimated_tokens": self.total_estimated_tokens,
                "provider_counts": dict(self.provider_counts),
                "intent_counts": dict(self.intent_counts),
                "safety_triggers": dict(self.safety_triggers),
            }


metrics = MetricsRegistry()


def log_structured(event: str, **fields: Any) -> None:
    payload = {"ts": round(time.time(), 3), "event": event, **fields}
    logger.info(json.dumps(payload, default=str))
