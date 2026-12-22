"""Structured logging, Prometheus exposition metrics, latency histograms, and OpenTelemetry-ready span tracing."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Iterator

logger = logging.getLogger("aura.middleware")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

LATENCY_BUCKETS_SEC = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)

try:
    from opentelemetry import trace as _otel_trace  # type: ignore[import-not-found]

    _OTEL_TRACER = _otel_trace.get_tracer("aura.affective.middleware")
except Exception:
    _OTEL_TRACER = None


@dataclass
class MetricsRegistry:
    """Thread-safe in-process operational metrics & trace store for Aura middleware."""

    _lock: Lock = field(default_factory=Lock)
    total_requests: int = 0
    total_errors: int = 0
    total_llm_calls: int = 0
    total_llm_retries: int = 0
    total_estimated_tokens: int = 0
    latency_sum_ms: float = 0.0
    latency_sum_sec: float = 0.0
    latency_bucket_counts: dict[float, int] = field(default_factory=lambda: {b: 0 for b in LATENCY_BUCKETS_SEC})
    latency_bucket_inf: int = 0
    provider_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    intent_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    safety_triggers: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    stage_sum_ms: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    stage_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    recent_traces: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=50))

    def record_request(self, latency_ms: float, is_error: bool = False) -> None:
        sec = max(0.0, latency_ms / 1000.0)
        with self._lock:
            self.total_requests += 1
            self.latency_sum_ms += latency_ms
            self.latency_sum_sec += sec
            for b in LATENCY_BUCKETS_SEC:
                if sec <= b:
                    self.latency_bucket_counts[b] += 1
            self.latency_bucket_inf += 1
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

    def record_stage_duration(self, stage: str, duration_ms: float) -> None:
        with self._lock:
            self.stage_sum_ms[stage] += max(0.0, duration_ms)
            self.stage_counts[stage] += 1

    def record_trace(self, trace_record: dict[str, Any]) -> None:
        with self._lock:
            self.recent_traces.append(trace_record)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_lat = self.latency_sum_ms / max(self.total_requests, 1)
            stage_avg = {
                st: round(self.stage_sum_ms[st] / max(self.stage_counts[st], 1), 3)
                for st in self.stage_counts
            }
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
                "stage_avg_ms": stage_avg,
                "recent_traces": list(self.recent_traces)[-10:],
            }

    def to_prometheus(self, circuit_breakers: dict[str, bool] | None = None) -> str:
        """Render operational telemetry in Prometheus 0.0.4 text exposition format."""
        lines: list[str] = []
        with self._lock:
            lines.extend(
                [
                    "# HELP aura_requests_total Total HTTP requests handled by Aura.",
                    "# TYPE aura_requests_total counter",
                    f"aura_requests_total {self.total_requests}",
                    "# HELP aura_request_errors_total Total failed HTTP requests (5xx or unhandled).",
                    "# TYPE aura_request_errors_total counter",
                    f"aura_request_errors_total {self.total_errors}",
                    "# HELP aura_request_latency_seconds Request latency histogram in seconds.",
                    "# TYPE aura_request_latency_seconds histogram",
                ]
            )
            for b in LATENCY_BUCKETS_SEC:
                lines.append(f'aura_request_latency_seconds_bucket{{le="{b}"}} {self.latency_bucket_counts[b]}')
            lines.append(f'aura_request_latency_seconds_bucket{{le="+Inf"}} {self.latency_bucket_inf}')
            lines.append(f"aura_request_latency_seconds_sum {self.latency_sum_sec:.6f}")
            lines.append(f"aura_request_latency_seconds_count {self.total_requests}")

            lines.extend(
                [
                    "# HELP aura_llm_retries_total Total retry attempts across upstream LLM providers.",
                    "# TYPE aura_llm_retries_total counter",
                    f"aura_llm_retries_total {self.total_llm_retries}",
                    "# HELP aura_estimated_tokens_total Estimated tokens processed across turns.",
                    "# TYPE aura_estimated_tokens_total counter",
                    f"aura_estimated_tokens_total {self.total_estimated_tokens}",
                    "# HELP aura_llm_calls_total Total affective pipeline turns by provider.",
                    "# TYPE aura_llm_calls_total counter",
                ]
            )
            for prov, cnt in sorted(self.provider_counts.items()):
                lines.append(f'aura_llm_calls_total{{provider="{prov}"}} {cnt}')

            lines.extend(
                [
                    "# HELP aura_safety_triggers_total Total SafetyGate activations by trigger level.",
                    "# TYPE aura_safety_triggers_total counter",
                ]
            )
            for lvl, cnt in sorted(self.safety_triggers.items()):
                lines.append(f'aura_safety_triggers_total{{level="{lvl}"}} {cnt}')

            lines.extend(
                [
                    "# HELP aura_stage_duration_ms_avg Average latency per middleware stage in milliseconds.",
                    "# TYPE aura_stage_duration_ms_avg gauge",
                ]
            )
            for st, total_ms in sorted(self.stage_sum_ms.items()):
                avg = total_ms / max(self.stage_counts[st], 1)
                lines.append(f'aura_stage_duration_ms_avg{{stage="{st}"}} {avg:.3f}')

        lines.extend(
            [
                "# HELP aura_circuit_breaker_open Whether an upstream LLM circuit breaker is currently open (1) or closed (0).",
                "# TYPE aura_circuit_breaker_open gauge",
            ]
        )
        cb_map = circuit_breakers or {"demo": False, "openai": False, "gemini": False, "anthropic": False, "ollama": False}
        for prov, is_open in sorted(cb_map.items()):
            lines.append(f'aura_circuit_breaker_open{{provider="{prov}"}} {1 if is_open else 0}')

        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()


class TraceCollector:
    """Collects per-stage pipeline spans for observability & optional OpenTelemetry export."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self.spans: list[dict[str, Any]] = []

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[None]:
        t0 = time.perf_counter()
        if _OTEL_TRACER is not None:
            with _OTEL_TRACER.start_as_current_span(name):
                try:
                    yield
                finally:
                    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    metrics.record_stage_duration(name, dt_ms)
                    self.spans.append({"span": name, "duration_ms": dt_ms, "attrs": attributes})
        else:
            try:
                yield
            finally:
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                metrics.record_stage_duration(name, dt_ms)
                self.spans.append({"span": name, "duration_ms": dt_ms, "attrs": attributes})

    def flush(self, session_id: str) -> dict[str, Any]:
        payload = {
            "trace_id": self.trace_id,
            "session_id": session_id,
            "total_ms": round(sum(s["duration_ms"] for s in self.spans), 3),
            "spans": self.spans,
        }
        metrics.record_trace(payload)
        return payload


def log_structured(event: str, **fields: Any) -> None:
    payload = {"ts": round(time.time(), 3), "event": event, **fields}
    logger.info(json.dumps(payload, default=str))
