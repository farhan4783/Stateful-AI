"""End-to-end Affective Middleware orchestration pipeline (PAD + OCC + Episodic Memory + Streaming)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, AsyncIterator

from src.config import get_setting
from src.engine.classifier import StimulusClassifier
from src.engine.occ_appraisal import OCCAppraisal, OCCAppraiser
from src.engine.prompt_builder import PromptBuilder
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState, AffectiveStateMachine, Stimulus
from src.llm.client import LLMConfig, UnifiedLLMClient
from src.memory.episodic import EpisodicMemoryStore
from src.memory.session_store import SessionStore


@dataclass
class TurnResult:
    session_id: str
    message_id: int
    reply: str
    raw_reply: str
    state: dict[str, Any]
    stimulus: dict[str, Any]
    occ: dict[str, Any]
    recalled_memories: list[str]
    new_memories: list[dict[str, Any]]
    system_prompt: str
    provider: str
    model: str


class AffectivePipeline:
    """Orchestrates classification -> PAD+OCC transition -> memory recall -> LLM -> sanitization."""

    def __init__(
        self,
        store: SessionStore | None = None,
        episodic: EpisodicMemoryStore | None = None,
    ) -> None:
        self.store = store or SessionStore()
        self.episodic = episodic or EpisodicMemoryStore(db_path=self.store.db_path)
        self.state_machine = AffectiveStateMachine()
        self.classifier = StimulusClassifier()
        self.appraiser = OCCAppraiser()
        self.prompt_builder = PromptBuilder()
        self.sanitizer = OutputSanitizer()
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
    ) -> dict[str, Any]:
        session = self.store.get_or_create_session(session_id)
        sid = session["session_id"]
        current_state = AffectiveState.from_dict(session["state"])

        llm_cfg = LLMConfig.from_env_and_overrides(
            provider=provider, model=model, api_key=api_key, base_url=base_url
        )

        # 1. Classify user stimulus
        stimulus = await self._classify(user_message, llm_cfg)

        # 2. Extract new episodic facts/events & recall relevant memories
        recalled_memories = self.episodic.recall(user_message, limit=4)
        new_memories = self.episodic.extract_and_store(
            user_message, session_id=sid, intent=stimulus.intent
        )

        # 3. PAD update + OCC cognitive appraisal
        provisional_state = self.state_machine.step(
            current_state,
            stimulus,
            alpha_override=alpha,
            decay_override=decay,
            preset_key=preset,
        )
        occ: OCCAppraisal = self.appraiser.appraise(
            stimulus=stimulus,
            pad=provisional_state.pad,
            previous_pad=current_state.pad,
        )
        provisional_state.occ_emotion = occ.emotion

        # 4. Compile dynamic affective system prompt
        system_prompt = self.prompt_builder.build_system_prompt(
            provisional_state,
            stimulus,
            occ=occ,
            memories=recalled_memories,
            emoji_intensity=emoji_intensity,
        )

        # 5. Persist user message & fetch short conversational window
        self.store.append_message(
            session_id=sid,
            role="user",
            content=user_message,
            stimulus=stimulus.to_dict(),
        )
        history = self.store.get_history_for_llm(sid, limit=16)

        return {
            "session": session,
            "sid": sid,
            "current_state": current_state,
            "next_state": provisional_state,
            "stimulus": stimulus,
            "occ": occ,
            "recalled_memories": recalled_memories,
            "new_memories": new_memories,
            "system_prompt": system_prompt,
            "history": history,
            "llm_cfg": llm_cfg,
            "user_message": user_message,
            "emoji_intensity": emoji_intensity,
        }

    def _finalize_turn(self, ctx: dict[str, Any], raw_reply: str) -> TurnResult:
        next_state: AffectiveState = ctx["next_state"]
        stimulus: Stimulus = ctx["stimulus"]
        sanitized_reply = self.sanitizer.sanitize(
            raw_reply,
            next_state,
            stimulus,
            emoji_intensity=ctx["emoji_intensity"],
        )

        new_title = None
        if ctx["current_state"].turn_count == 0 and ctx["session"]["title"] == "New Chat":
            snippet = ctx["user_message"].strip().replace("\n", " ")
            new_title = snippet[:36] + ("..." if len(snippet) > 36 else "")

        msg_id = self.store.append_message(
            session_id=ctx["sid"],
            role="assistant",
            content=sanitized_reply,
            raw_content=raw_reply,
            stimulus=stimulus.to_dict(),
            state=next_state.to_dict(),
        )
        self.store.update_state(ctx["sid"], next_state, title=new_title)

        return TurnResult(
            session_id=ctx["sid"],
            message_id=msg_id,
            reply=sanitized_reply,
            raw_reply=raw_reply,
            state=next_state.to_dict(),
            stimulus=stimulus.to_dict(),
            occ=ctx["occ"].to_dict(),
            recalled_memories=ctx["recalled_memories"],
            new_memories=ctx["new_memories"],
            system_prompt=ctx["system_prompt"],
            provider=ctx["llm_cfg"].provider,
            model=ctx["llm_cfg"].model,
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
        )

        if ctx["next_state"].crisis_active:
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
    ) -> AsyncIterator[str]:
        """Yields SSE-formatted events: meta -> token* -> done."""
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
        )

        meta_payload = {
            "session_id": ctx["sid"],
            "state": ctx["next_state"].to_dict(),
            "stimulus": ctx["stimulus"].to_dict(),
            "occ": ctx["occ"].to_dict(),
            "recalled_memories": ctx["recalled_memories"],
            "new_memories": ctx["new_memories"],
            "system_prompt": ctx["system_prompt"],
            "provider": ctx["llm_cfg"].provider,
            "model": ctx["llm_cfg"].model,
        }
        yield f"event: meta\ndata: {json.dumps(meta_payload)}\n\n"

        chunks: list[str] = []
        if not ctx["next_state"].crisis_active:
            async for token in self.llm.stream_generate(
                system_prompt=ctx["system_prompt"],
                messages=ctx["history"],
                config=ctx["llm_cfg"],
                state=ctx["next_state"],
                stimulus=ctx["stimulus"],
                memories=ctx["recalled_memories"],
            ):
                chunks.append(token)
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"

        raw_reply = "".join(chunks)
        result = self._finalize_turn(ctx, raw_reply)
        done_payload = {
            "reply": result.reply,
            "raw_reply": result.raw_reply,
            "message_id": result.message_id,
            "session_id": result.session_id,
            "state": result.state,
            "occ": result.occ,
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    async def _classify(self, text: str, llm_cfg: LLMConfig) -> Stimulus:
        heuristic = self.classifier.classify_heuristic(text)
        if heuristic.is_crisis:
            return heuristic

        use_llm_cls = get_setting("ENABLE_LLM_CLASSIFIER", "false").lower() == "true"
        if use_llm_cls and llm_cfg.provider != "demo":
            try:
                cls_prompt = self.classifier.build_llm_classifier_prompt(text)
                raw = await self.llm.generate(
                    system_prompt="You are a precise affective signal extractor. Output only JSON.",
                    messages=[{"role": "user", "content": cls_prompt}],
                    config=llm_cfg,
                )
                return self.classifier.parse_llm_classification(raw, text)
            except Exception:
                return heuristic
        return heuristic
