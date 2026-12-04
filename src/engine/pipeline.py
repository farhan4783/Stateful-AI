"""End-to-end Affective Middleware orchestration pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config import get_setting
from src.engine.classifier import StimulusClassifier
from src.engine.prompt_builder import PromptBuilder
from src.engine.sanitizer import OutputSanitizer
from src.engine.state_machine import AffectiveState, AffectiveStateMachine, Stimulus
from src.llm.client import LLMConfig, UnifiedLLMClient
from src.memory.session_store import SessionStore


@dataclass
class TurnResult:
    session_id: str
    reply: str
    raw_reply: str
    state: dict[str, Any]
    stimulus: dict[str, Any]
    system_prompt: str
    provider: str
    model: str


class AffectivePipeline:
    """Orchestrates classification -> PAD transition -> prompt steering -> LLM -> sanitization."""

    def __init__(self, store: SessionStore | None = None) -> None:
        self.store = store or SessionStore()
        self.state_machine = AffectiveStateMachine()
        self.classifier = StimulusClassifier()
        self.prompt_builder = PromptBuilder()
        self.sanitizer = OutputSanitizer()
        self.llm = UnifiedLLMClient()

    async def process_turn(
        self,
        user_message: str,
        session_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> TurnResult:
        session = self.store.get_or_create_session(session_id)
        sid = session["session_id"]
        current_state = AffectiveState.from_dict(session["state"])

        llm_cfg = LLMConfig.from_env_and_overrides(
            provider=provider, model=model, api_key=api_key, base_url=base_url
        )

        # 1. Classify user stimulus (heuristic + optional LLM micro-classifier)
        stimulus = await self._classify(user_message, llm_cfg)

        # 2. Update PAD state & rapport
        next_state = self.state_machine.step(current_state, stimulus)

        # 3. Compile dynamic affective system prompt
        system_prompt = self.prompt_builder.build_system_prompt(next_state, stimulus)

        # 4. Persist user message & fetch short conversational window
        self.store.append_message(
            session_id=sid,
            role="user",
            content=user_message,
            stimulus=stimulus.to_dict(),
        )
        history = self.store.get_history_for_llm(sid, limit=16)

        # 5. Generate response (or immediate crisis helpline override)
        if next_state.crisis_active:
            raw_reply = self.sanitizer.sanitize("", next_state, stimulus)
            sanitized_reply = raw_reply
        else:
            raw_reply = await self.llm.generate(
                system_prompt=system_prompt,
                messages=history,
                config=llm_cfg,
                state=next_state,
                stimulus=stimulus,
            )
            # 6. Sanitize & calibrate emoji / texting grammar
            sanitized_reply = self.sanitizer.sanitize(raw_reply, next_state, stimulus)

        # 7. Auto-name session on first turn & save assistant turn
        new_title = None
        if current_state.turn_count == 0 and session["title"] == "New Chat":
            snippet = user_message.strip().replace("\n", " ")
            new_title = snippet[:36] + ("..." if len(snippet) > 36 else "")

        self.store.append_message(
            session_id=sid,
            role="assistant",
            content=sanitized_reply,
            raw_content=raw_reply,
            stimulus=stimulus.to_dict(),
            state=next_state.to_dict(),
        )
        self.store.update_state(sid, next_state, title=new_title)

        return TurnResult(
            session_id=sid,
            reply=sanitized_reply,
            raw_reply=raw_reply,
            state=next_state.to_dict(),
            stimulus=stimulus.to_dict(),
            system_prompt=system_prompt,
            provider=llm_cfg.provider,
            model=llm_cfg.model,
        )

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
