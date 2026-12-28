"""Wire the four layers together and record a per-layer trace.

The state layer is passive: it is called before the decision layer, again
after a tool result arrives, and on clarify/failure bookkeeping. It is not a
pipeline stage that "does" anything on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Iterable, Optional

from . import state_layer
from .asr import ASRResult, ASRStream
from .contracts import (
    MAX_TOOL_RETRIES,
    Action,
    AuthInfo,
    DialogueState,
    GenerationResult,
    SemanticFrame,
)
from .decision import DecisionLayer
from .generation import (
    GenerationAssertionError,
    GenerationError,
    GenerationLayer,
)
from .nlu import UnderstandingLayer
from .state_layer import ToolResult, state_summary
from .tools import ToolError


def _ms(start: float) -> float:
    return round((perf_counter() - start) * 1000.0, 3)


@dataclass
class TurnResult:
    turn_id: str
    frame: SemanticFrame
    action: Action
    output: GenerationResult
    state: DialogueState
    effects: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    latency_ms: float = 0.0


class Orchestrator:
    def __init__(
        self,
        tools: Any,
        nlu: UnderstandingLayer,
        decision: DecisionLayer,
        generation: GenerationLayer,
        state: Optional[DialogueState] = None,
        session_id: str = "s_demo",
        auth_level: str = "L1",
    ):
        self.tools = tools
        self.nlu = nlu
        self.decision = decision
        self.generation = generation
        self.state = state or DialogueState(
            session_id=session_id,
            auth=AuthInfo(level=auth_level, verified_at="2026-01-01T00:00:00"),
        )
        self._turn_counter = 0

    def handle_turn(
        self,
        text: str,
        turn_id: Optional[str] = None,
        asr: Optional[ASRResult] = None,
    ) -> TurnResult:
        self._turn_counter += 1
        turn_id = turn_id or (asr.turn_id if asr is not None else None) or f"t_{self._turn_counter}"
        trace: list[dict[str, Any]] = []
        turn_start = perf_counter()

        # ------------------------------------------------------------ ① understand
        step = perf_counter()
        summary = state_summary(self.state)
        asr_confidence = asr.confidence if asr is not None else None
        frame = self.nlu.understand(
            text, summary, turn_id, asr_confidence=asr_confidence
        )
        trace.append(
            {
                "step": "①理解层",
                "ms": _ms(step),
                "detail": {
                    "intent": frame.intent.to_dict(),
                    "subject": frame.subject.to_dict() if frame.subject else None,
                    "slots": [s.to_dict() for s in frame.slots],
                    "ambiguity": frame.ambiguity,
                    "asr": frame.asr,
                },
            }
        )

        # ------------------------------------------------------------ ② state
        step = perf_counter()
        self.state, effects = state_layer.apply(self.state, frame)
        trace.append(
            {
                "step": "②状态层",
                "ms": _ms(step),
                "detail": {"version": self.state.version, "effects": effects},
            }
        )

        # ------------------------------------------------------------ ③ decision
        step = perf_counter()
        action = self.decision.decide(self.state, frame, text)
        trace.append({"step": "③决策层", "ms": _ms(step), "detail": action.to_dict()})

        # ------------------------------------------------------------ execute
        output: Optional[GenerationResult] = None

        if action.action == "clarify":
            active = self.state.active_task()
            if active is not None:
                step = perf_counter()
                self.state, clarify_effects = state_layer.record_clarify(
                    self.state, active.task_id, action.slot
                )
                trace.append(
                    {"step": "②状态层(澄清挂起)", "ms": _ms(step), "detail": clarify_effects}
                )
            output = self.generation.render_clarify(action)

        elif action.action == "call_tool":
            active = self.state.active_task()
            if active is None:
                action = Action(action="escalate", reason="no_active_task", handoff="human")
                output = self.generation.render_escalate(action)
            else:
                task_id = active.task_id
                dispatched_version = self.state.version
                tool_name = action.tool or ""
                step = perf_counter()
                try:
                    data = self.tools.call(tool_name, action.args)
                    result = ToolResult(task_id, dispatched_version, tool_name, data)
                    self.state, tool_effects = state_layer.apply_tool_result(self.state, result)
                    trace.append(
                        {"step": "②状态层(工具结果写回)", "ms": _ms(step), "detail": tool_effects}
                    )
                    if tool_effects and tool_effects[0].get("type") == "stale_tool_result_dropped":
                        action = Action(
                            action="escalate", reason="stale_tool_result", handoff="human"
                        )
                        output = self.generation.render_escalate(action)
                    else:
                        step = perf_counter()
                        action = self.decision.decide_after_tool(self.state)
                        trace.append(
                            {"step": "③决策层(工具后)", "ms": _ms(step), "detail": action.to_dict()}
                        )
                        output = self._generate_answer_safe(action, trace)
                except ToolError as exc:
                    self.state, fail_effects = state_layer.record_tool_failure(
                        self.state, task_id, str(exc)
                    )
                    task = self.state.task(task_id)
                    retry_count = task.retry_count if task is not None else 0
                    trace.append(
                        {
                            "step": "②状态层(工具失败)",
                            "ms": _ms(step),
                            "detail": {"error": str(exc), "retry_count": retry_count},
                        }
                    )
                    if retry_count >= MAX_TOOL_RETRIES:
                        action = Action(
                            action="escalate", reason="repeated_tool_failure", handoff="human"
                        )
                        output = self.generation.render_escalate(action)
                    else:
                        action = Action(action="retry_notice", reason="tool_error", tool=tool_name)
                        output = self.generation.render_tool_error()

        elif action.action == "answer":
            output = self._generate_answer_safe(action, trace)

        elif action.action == "escalate":
            output = self.generation.render_escalate(action)

        else:
            action = Action(action="escalate", reason="unknown_action", handoff="human")
            output = self.generation.render_escalate(action)

        assert output is not None
        return TurnResult(
            turn_id=turn_id,
            frame=frame,
            action=action,
            output=output,
            state=self.state,
            effects=effects,
            trace=trace,
            latency_ms=_ms(turn_start),
        )

    # ------------------------------------------------------------------ ASR

    def handle_asr_result(self, result: ASRResult) -> Optional[TurnResult]:
        """Consume one ASR result. Partial results are ignored by the dialog brain."""
        if not result.is_final:
            return None
        return self.handle_turn(result.text, turn_id=result.turn_id, asr=result)

    def consume_asr_stream(
        self, stream: ASRStream, audio_chunks: Iterable[bytes]
    ) -> list[TurnResult]:
        """Drive an ASRStream from audio chunks and process every final result."""
        turns: list[TurnResult] = []
        stream.start(self.state.session_id)
        try:
            for chunk in audio_chunks:
                for asr_result in stream.push_audio(chunk):
                    turn = self.handle_asr_result(asr_result)
                    if turn is not None:
                        turns.append(turn)
            for asr_result in stream.finish_stream():
                turn = self.handle_asr_result(asr_result)
                if turn is not None:
                    turns.append(turn)
        finally:
            stream.close()
        return turns

    def _generate_answer_safe(
        self, action: Action, trace: list[dict[str, Any]]
    ) -> GenerationResult:
        step = perf_counter()
        try:
            output = self.generation.generate(self.state, action)
            trace.append({"step": "④生成层", "ms": _ms(step), "detail": output.to_dict()})
            return output
        except (GenerationAssertionError, GenerationError, ValueError) as exc:
            # Fail closed: never speak an unverified fact.
            action.action = "escalate"
            action.reason = "generation_blocked"
            action.handoff = "human"
            trace.append(
                {
                    "step": "④生成层(断言拦截)",
                    "ms": _ms(step),
                    "detail": {"error": str(exc)},
                }
            )
            return self.generation.render_escalate(action)
