"""End-to-end Affective Middleware pipeline (SafetyGate + Dual Affect + Time-Decay PAD + Memory + Streaming)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, AsyncIterator

from src.config import get_setting
from src.engine.classifier import AssistantExpressionTarget, StimulusClassifier, UserAffectAnalysis
from src.engine.evaluator import AffectiveEvaluator
from src.engine.occ_appraisal import OCCAppraisal, OCCAppraiser
from src.engine.persona_repair import apply_communication_repair
from src.engine.prompt_builder import PromptBuilder
from src.engine.safety import SafetyDecision, SafetyGate
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState, AffectiveStateMachine, PersonaStudioConfig, Stimulus
from src.engine.streaming_sanitizer import StreamingSanitizerBuffer
from src.llm.client import LLMConfig, UnifiedLLMClient
from src.memory.backend import CacheBackend, build_cache_backend
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore
from src.observability.telemetry import TraceCollector, log_structured, metrics


@dataclass
class TurnResult:
    session_id: str
    message_id: int
    reply: str
    bubbles: list[str]
    raw_reply: str
    state: dict[str, Any]
    stimulus: dict[str, Any]
    user_affect: dict[str, Any]
    assistant_expression: dict[str, Any]
    safety: dict[str, Any]
    occ: dict[str, Any]
    evaluation: dict[str, Any]
    recalled_memories: list[str]
    new_memories: list[dict[str, Any]]
    repairs: list[str]
    system_prompt: str
    provider: str
    model: str
    trace: dict[str, Any] | None = None


class AffectivePipeline:
    """Orchestrates SafetyGate -> Dual Affect -> Time-Decay PAD -> Memory -> LLM -> Calibration."""

    def __init__(
        self,
        store: SessionStore | None = None,
        episodic: EpisodicMemoryStore | None = None,
        cache: CacheBackend | None = None,
    ) -> None:
        self.store = store or SessionStore()
        self.episodic = episodic or EpisodicMemoryStore(db_path=self.store.db_path)
        self.cache = cache or build_cache_backend()
        self.safety_gate = SafetyGate()
        self.state_machine = AffectiveStateMachine()
        self.classifier = StimulusClassifier()
        self.appraiser = OCCAppraiser()
        self.prompt_builder = PromptBuilder()
        self.sanitizer = OutputSanitizer()
        self.evaluator = AffectiveEvaluator()
        self.llm = UnifiedLLMClient()

    async def prepare_turn(
        self,
        user_message: str,
        session_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        preset: str | None = None,
        alpha: float | None = None,
        decay: float | None = None,
        emoji_intensity: str = "normal",
        double_text: bool = False,
        studio_override: dict[str, Any] | None = None,
        elapsed_hours: float | None = None,
        temperature: float | None = None,
        extra_system_context: str | None = None,
        user_id: str = "default",
    ) -> dict[str, Any]:
        tracer = TraceCollector()
        session = self.store.get_or_create_session(session_id, user_id=user_id)
        sid = session["session_id"]
        current_state = AffectiveState.from_dict(session["state"])

        if studio_override:
            merged_studio = {**current_state.persona_studio.to_dict(), **studio_override}
            current_state.persona_studio = PersonaStudioConfig.from_dict(merged_studio)

        # Apply explicit Communication Repair instructions (highest style authority)
        repaired_studio, repairs = apply_communication_repair(user_message, current_state.persona_studio)
        current_state.persona_studio = repaired_studio

        llm_cfg = LLMConfig.from_env_and_overrides(
            provider=provider, model=model, api_key=api_key, base_url=base_url
        )
        if temperature is not None:
            llm_cfg.temperature = max(0.0, min(2.0, float(temperature)))

        # 1. Independent Safety Gate (runs BEFORE emotion/persona compilation)
        with tracer.span("safety_gate.input"):
            safety: SafetyDecision = self.safety_gate.check_input(user_message)

        # 2. Fetch recent conversation context & multi-dimensional affect classification
        prior_history = self.store.get_history_for_llm(sid, limit=15)
        with tracer.span("classifier.analyze", provider=llm_cfg.provider):
            user_affect, assistant_expr, stimulus = await self._classify(
                user_message,
                llm_cfg,
                safety,
                previous_state=current_state,
                recent_history=prior_history,
            )

        # 3. Tenant-isolated memory recall & extraction (respecting memory_enabled privacy control)
        mem_enabled = repaired_studio.memory_enabled
        with tracer.span("memory.recall_and_extract", user_id=user_id):
            recalled_memories = self.episodic.recall(
                user_message, limit=4, memory_enabled=mem_enabled, user_id=user_id
            )
            new_memories = self.episodic.extract_and_store(
                user_message,
                session_id=sid,
                intent=stimulus.intent,
                memory_enabled=mem_enabled,
                user_id=user_id,
            )

        # 4. Time-based PAD transition + OCC cognitive appraisal
        with tracer.span("pad.step_and_occ"):
            provisional_state = self.state_machine.step(
                current_state,
                stimulus,
                alpha_override=alpha,
                decay_override=decay,
                preset_key=preset,
                elapsed_hours=elapsed_hours,
            )
            provisional_state.persona_studio = repaired_studio
            if repairs:
                provisional_state.transition_explanation.extend(repairs)

            occ: OCCAppraisal = self.appraiser.appraise(
                stimulus=stimulus,
                pad=provisional_state.pad,
                previous_pad=current_state.pad,
            )
            provisional_state.occ_emotion = occ.emotion

        # 5. Compile dynamic affective system prompt
        with tracer.span("prompt.compile"):
            system_prompt = self.prompt_builder.build_system_prompt(
                provisional_state,
                stimulus,
                occ=occ,
                memories=recalled_memories,
                emoji_intensity=emoji_intensity,
                user_affect=user_affect,
                assistant_expression=assistant_expr,
                safety=safety,
                studio=repaired_studio,
                repairs=repairs,
                extra_system_context=extra_system_context,
            )

        # 6. Prepare in-memory window (persisted atomically on completion)
        history = prior_history + [{"role": "user", "content": user_message}]

        return {
            "session": session,
            "sid": sid,
            "user_id": user_id,
            "tracer": tracer,
            "current_state": current_state,
            "next_state": provisional_state,
            "stimulus": stimulus,
            "user_affect": user_affect,
            "assistant_expr": assistant_expr,
            "safety": safety,
            "occ": occ,
            "recalled_memories": recalled_memories,
            "new_memories": new_memories,
            "repairs": repairs,
            "system_prompt": system_prompt,
            "history": history,
            "llm_cfg": llm_cfg,
            "user_message": user_message,
            "emoji_intensity": emoji_intensity,
            "double_text": double_text,
        }

    def _finalize_turn(self, ctx: dict[str, Any], raw_reply: str) -> TurnResult:
        next_state: AffectiveState = ctx["next_state"]
        stimulus: Stimulus = ctx["stimulus"]
        safety: SafetyDecision = ctx["safety"]
        tracer: TraceCollector | None = ctx.get("tracer")

        # Safety Gate output check -> Syntax-aware expression calibration + logical bubble segmentation
        if tracer:
            with tracer.span("safety_gate.output"):
                safe_reply = self.safety_gate.validate_output(raw_reply, safety)
            with tracer.span("sanitizer.calibrate"):
                sanitized_reply, bubbles = self.sanitizer.sanitize_logical_bubbles(
                    safe_reply,
                    next_state,
                    stimulus,
                    emoji_intensity=ctx["emoji_intensity"],
                    studio=next_state.persona_studio,
                    double_text=ctx.get("double_text", False),
                )
            with tracer.span("evaluator.score"):
                evaluation = self.evaluator.evaluate(
                    sanitized_reply,
                    next_state,
                    stimulus,
                    emoji_intensity=ctx["emoji_intensity"],
                ).to_dict()
        else:
            safe_reply = self.safety_gate.validate_output(raw_reply, safety)
            sanitized_reply, bubbles = self.sanitizer.sanitize_logical_bubbles(
                safe_reply,
                next_state,
                stimulus,
                emoji_intensity=ctx["emoji_intensity"],
                studio=next_state.persona_studio,
                double_text=ctx.get("double_text", False),
            )
            evaluation = self.evaluator.evaluate(
                sanitized_reply,
                next_state,
                stimulus,
                emoji_intensity=ctx["emoji_intensity"],
            ).to_dict()

        trace_payload = tracer.flush(ctx["sid"]) if tracer else None

        est_tokens = len(ctx["user_message"].split()) + len(sanitized_reply.split())
        metrics.record_turn(
            provider=ctx["llm_cfg"].provider,
            intent=stimulus.intent,
            estimated_tokens=est_tokens,
            safety_level=safety.level,
        )
        log_structured(
            "aura.turn.completed",
            session_id=ctx["sid"],
            user_id=ctx.get("user_id", "default"),
            trace_id=trace_payload["trace_id"] if trace_payload else None,
            provider=ctx["llm_cfg"].provider,
            intent=stimulus.intent,
            archetype=next_state.archetype_key,
            eval_score=evaluation["overall_score"],
            safety_level=safety.level,
        )

        new_title = None
        if ctx["current_state"].turn_count == 0 and ctx["session"]["title"] == "New Chat":
            snippet = ctx["user_message"].strip().replace("\n", " ")
            new_title = snippet[:36] + ("..." if len(snippet) > 36 else "")

        self.store.append_message(
            session_id=ctx["sid"],
            role="user",
            content=ctx["user_message"],
            stimulus=stimulus.to_dict(),
        )
        msg_id = self.store.append_message(
            session_id=ctx["sid"],
            role="assistant",
            content=sanitized_reply,
            raw_content=raw_reply,
            stimulus=stimulus.to_dict(),
            state=next_state.to_dict(),
        )
        self.store.update_state(ctx["sid"], next_state, title=new_title)
        self.cache.set_json(f"pad:{ctx.get('user_id', 'default')}:{ctx['sid']}", next_state.to_dict(), ttl_seconds=600)

        return TurnResult(
            session_id=ctx["sid"],
            message_id=msg_id,
            reply=sanitized_reply,
            bubbles=bubbles,
            raw_reply=raw_reply,
            state=next_state.to_dict(),
            stimulus=stimulus.to_dict(),
            user_affect=ctx["user_affect"].to_dict(),
            assistant_expression=ctx["assistant_expr"].to_dict(),
            safety=safety.to_dict(),
            occ=ctx["occ"].to_dict(),
            evaluation=evaluation,
            recalled_memories=ctx["recalled_memories"],
            new_memories=ctx["new_memories"],
            repairs=ctx["repairs"],
            system_prompt=ctx["system_prompt"],
            provider=ctx["llm_cfg"].provider,
            model=ctx["llm_cfg"].model,
            trace=trace_payload,
        )

    async def process_turn(
        self,
        user_message: str,
        session_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        preset: str | None = None,
        alpha: float | None = None,
        decay: float | None = None,
        emoji_intensity: str = "normal",
        double_text: bool = False,
        studio_override: dict[str, Any] | None = None,
        elapsed_hours: float | None = None,
        temperature: float | None = None,
        extra_system_context: str | None = None,
        user_id: str = "default",
    ) -> TurnResult:
        ctx = await self.prepare_turn(
            user_message=user_message,
            session_id=session_id,
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            preset=preset,
            alpha=alpha,
            decay=decay,
            emoji_intensity=emoji_intensity,
            double_text=double_text,
            studio_override=studio_override,
            elapsed_hours=elapsed_hours,
            temperature=temperature,
            extra_system_context=extra_system_context,
            user_id=user_id,
        )

        tracer: TraceCollector = ctx["tracer"]
        with tracer.span("llm.generate", provider=ctx["llm_cfg"].provider):
            if ctx["safety"].crisis_triggered or ctx["next_state"].crisis_active:
                raw_reply = ""
            else:
                raw_reply = await self.llm.generate(
                    system_prompt=ctx["system_prompt"],
                    messages=ctx["history"],
                    config=ctx["llm_cfg"],
                    state=ctx["next_state"],
                    stimulus=ctx["stimulus"],
                    memories=ctx["recalled_memories"],
                )

        return self._finalize_turn(ctx, raw_reply)

    async def stream_turn(
        self,
        user_message: str,
        session_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        preset: str | None = None,
        alpha: float | None = None,
        decay: float | None = None,
        emoji_intensity: str = "normal",
        double_text: bool = False,
        studio_override: dict[str, Any] | None = None,
        temperature: float | None = None,
        extra_system_context: str | None = None,
        user_id: str = "default",
    ) -> AsyncIterator[str]:
        """Yields SSE-formatted events: meta -> token* -> done (with pre-stream safety gating)."""
        ctx = await self.prepare_turn(
            user_message=user_message,
            session_id=session_id,
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            preset=preset,
            alpha=alpha,
            decay=decay,
            emoji_intensity=emoji_intensity,
            double_text=double_text,
            studio_override=studio_override,
            temperature=temperature,
            extra_system_context=extra_system_context,
            user_id=user_id,
        )

        meta_payload = {
            "session_id": ctx["sid"],
            "state": ctx["next_state"].to_dict(),
            "stimulus": ctx["stimulus"].to_dict(),
            "user_affect": ctx["user_affect"].to_dict(),
            "assistant_expression": ctx["assistant_expr"].to_dict(),
            "safety": ctx["safety"].to_dict(),
            "occ": ctx["occ"].to_dict(),
            "recalled_memories": ctx["recalled_memories"],
            "new_memories": ctx["new_memories"],
            "repairs": ctx["repairs"],
            "system_prompt": ctx["system_prompt"],
            "provider": ctx["llm_cfg"].provider,
            "model": ctx["llm_cfg"].model,
        }
        yield f"event: meta\ndata: {json.dumps(meta_payload)}\n\n"

        chunks: list[str] = []
        if not (ctx["safety"].crisis_triggered or ctx["next_state"].crisis_active):
            stream_filter = StreamingSanitizerBuffer(
                sanitizer=self.sanitizer,
                state=ctx["next_state"],
                stimulus=ctx["stimulus"],
                emoji_intensity=ctx["emoji_intensity"],
                studio=ctx["next_state"].persona_studio,
            )
            async for token in self.llm.stream_generate(
                system_prompt=ctx["system_prompt"],
                messages=ctx["history"],
                config=ctx["llm_cfg"],
                state=ctx["next_state"],
                stimulus=ctx["stimulus"],
                memories=ctx["recalled_memories"],
            ):
                chunks.append(token)
                # Hold tokens if boundary check is active so unsafe identity claims never leak mid-stream
                if not ctx["safety"].boundary_triggered:
                    filtered = stream_filter.push(token)
                    if filtered:
                        yield f"event: token\ndata: {json.dumps({'token': filtered})}\n\n"
            if not ctx["safety"].boundary_triggered:
                tail = stream_filter.flush()
                if tail:
                    yield f"event: token\ndata: {json.dumps({'token': tail})}\n\n"

        raw_reply = "".join(chunks)
        result = self._finalize_turn(ctx, raw_reply)
        done_payload = {
            "reply": result.reply,
            "bubbles": result.bubbles,
            "raw_reply": result.raw_reply,
            "message_id": result.message_id,
            "session_id": result.session_id,
            "state": result.state,
            "user_affect": result.user_affect,
            "assistant_expression": result.assistant_expression,
            "safety": result.safety,
            "occ": result.occ,
            "evaluation": result.evaluation,
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    async def compare_turn(
        self,
        user_message: str,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        preset: str = "balanced",
        emoji_intensity: str = "normal",
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """A/B comparison: Standard unsteered robotic assistant vs Aura PAD-steered response."""
        llm_cfg = LLMConfig.from_env_and_overrides(
            provider=provider, model=model, api_key=api_key, base_url=base_url
        )
        if temperature is not None:
            llm_cfg.temperature = max(0.0, min(2.0, float(temperature)))
        safety = self.safety_gate.check_input(user_message)
        user_affect, assistant_expr, stimulus = await self._classify(user_message, llm_cfg, safety)
        base_state = self.state_machine.initial_state()
        next_state = self.state_machine.step(base_state, stimulus, preset_key=preset)
        occ = self.appraiser.appraise(stimulus, next_state.pad, base_state.pad)
        next_state.occ_emotion = occ.emotion

        if llm_cfg.provider == "demo":
            baseline_reply = (
                f"Certainly! As an AI language model, I understand your message regarding "
                f"'{user_message[:48]}'. I would be happy to assist you with this! ✨🌟"
            )
        else:
            baseline_reply = await self.llm.generate(
                system_prompt="You are a polite, helpful corporate AI assistant. Use helpful emojis.",
                messages=[{"role": "user", "content": user_message}],
                config=llm_cfg,
            )

        aura_prompt = self.prompt_builder.build_system_prompt(
            next_state,
            stimulus,
            occ=occ,
            emoji_intensity=emoji_intensity,
            user_affect=user_affect,
            assistant_expression=assistant_expr,
            safety=safety,
        )
        if safety.crisis_triggered or next_state.crisis_active:
            aura_raw = ""
        else:
            aura_raw = await self.llm.generate(
                system_prompt=aura_prompt,
                messages=[{"role": "user", "content": user_message}],
                config=llm_cfg,
                state=next_state,
                stimulus=stimulus,
            )
        aura_safe = self.safety_gate.validate_output(aura_raw, safety)
        aura_reply = self.sanitizer.sanitize(
            aura_safe, next_state, stimulus, emoji_intensity=emoji_intensity
        )

        baseline_eval = self.evaluator.evaluate(
            baseline_reply, next_state, stimulus, emoji_intensity=emoji_intensity
        ).to_dict()
        aura_eval = self.evaluator.evaluate(
            aura_reply, next_state, stimulus, emoji_intensity=emoji_intensity
        ).to_dict()

        return {
            "prompt": user_message,
            "stimulus": stimulus.to_dict(),
            "user_affect": user_affect.to_dict(),
            "assistant_expression": assistant_expr.to_dict(),
            "state": next_state.to_dict(),
            "occ": occ.to_dict(),
            "baseline": {"reply": baseline_reply, "evaluation": baseline_eval},
            "aura": {"reply": aura_reply, "evaluation": aura_eval},
        }

    async def _classify(
        self,
        text: str,
        llm_cfg: LLMConfig,
        safety: SafetyDecision,
        previous_state: AffectiveState | None = None,
        recent_history: list[dict[str, str]] | None = None,
    ) -> tuple[UserAffectAnalysis, AssistantExpressionTarget, Stimulus]:
        ua, ae, heuristic = self.classifier.analyze_multidimensional(
            text, previous_state=previous_state, recent_history=recent_history
        )
        if safety.crisis_triggered or heuristic.is_crisis:
            return ua, ae, heuristic

        use_llm_cls = get_setting("ENABLE_LLM_CLASSIFIER", "false").lower() == "true"
        if use_llm_cls and llm_cfg.provider != "demo":
            try:
                cls_prompt = self.classifier.build_llm_classifier_prompt(text)
                raw = await self.llm.generate(
                    system_prompt="You are a precise affective signal extractor. Output only JSON.",
                    messages=[{"role": "user", "content": cls_prompt}],
                    config=llm_cfg,
                )
                return self.classifier.parse_llm_classification(raw, text, previous_state=previous_state)
            except Exception:
                return ua, ae, heuristic
        return ua, ae, heuristic
