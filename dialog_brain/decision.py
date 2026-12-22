"""Layer ③: decision — choose WHAT to do next; never generates language.

Pipeline (DAG + policy table, LLM only as a constrained fallback):
  ① risk / compliance precheck   (rules, veto, before everything)
  ② auth + precondition check    (slot completeness, retry budget)
  ③ candidate action enumeration (closed action space -> rules enumerate)
  ④ routing: fast path / slow path / clarify / escalate
  ⑤ LLM only in slow path, and it may only pick one of the enumerated
    candidates (validated against the enumerated list).
"""

from __future__ import annotations

import re
from typing import Any, Optional, Protocol

from .contracts import (
    AUTH_RANK,
    FAST_PATH_INTENTS,
    FAST_PATH_MIN_CONF,
    INFERABLE_DEFAULTS,
    INTENT_REQUIRED_SLOTS,
    INTENT_TOOL,
    MAX_TOOL_RETRIES,
    REQUIRED_AUTH,
    SLOT_CANDIDATES,
    SLOT_INFO_GAIN,
    Action,
    DialogueState,
    SemanticFrame,
    Task,
    card_tail,
)
from .state_layer import resolve_fact, state_summary

# ---------------------------------------------------------------------------
# ① Risk / compliance rules: highest priority, one-vote veto before models
# ---------------------------------------------------------------------------

RISK_RULES: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"(别人|他人|我朋友|我老婆|我老公|我妈|我爸|我家人).{0,8}(卡|账户|账单|额度)"),
        "third_party_access",
        "high",
    ),
    (re.compile(r"(套现|洗钱|刷单|养卡)"), "illegal_use", "high"),
    (re.compile(r"(完整卡号|全部卡号|安全码|CVV|密码)"), "sensitive_credential_request", "high"),
]

# Which template + fact fields answer a given tool result
ANSWER_TEMPLATES: dict[str, tuple[str, list[str]]] = {
    "query_bill": ("bill_summary", ["bill_amount", "due_date"]),
    "query_limit": ("limit_summary", ["available_limit", "total_limit"]),
    "apply_refund": ("refund_submitted", ["refund_amount"]),
    "query_refund_progress": ("refund_progress", ["status"]),
    # Subject-derived template: card tail comes from the task subject, no tool facts.
    "report_loss": ("loss_reported", []),
}


class LLMPlanner(Protocol):
    """Slow-path planner. Receives the enumerated candidates and may only choose one."""

    def choose(self, summary: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]: ...


def choose_most_informative(missing: list[str]) -> str:
    """Ask the slot that reduces uncertainty the most (information gain first)."""
    return sorted(missing, key=lambda s: (-SLOT_INFO_GAIN.get(s, 0), s))[0]


class DecisionLayer:
    def __init__(
        self,
        llm_planner: Optional[LLMPlanner] = None,
        fast_path_min_conf: float = FAST_PATH_MIN_CONF,
    ):
        self.llm_planner = llm_planner
        self.fast_path_min_conf = fast_path_min_conf

    # -- public API ---------------------------------------------------------

    def decide(self, state: DialogueState, frame: SemanticFrame, text: str) -> Action:
        # ① compliance veto — always before any model / tool path
        risk_action = self._risk_precheck(text)
        if risk_action is not None:
            return risk_action

        active = state.active_task()
        frame_intent = frame.intent.name

        # Context continuation (slot-only reply / resume) inherits active task type
        if active is not None and frame_intent in ("unknown", "", "resume_task"):
            effective_intent = active.type
        else:
            effective_intent = frame_intent

        # ② authorization precondition (before collecting sensitive slots)
        required_auth = REQUIRED_AUTH.get(effective_intent)
        if required_auth and AUTH_RANK.get(state.auth.level, 0) < AUTH_RANK[required_auth]:
            return Action(action="escalate", reason="auth_failed", handoff="human")

        if active is None:
            if effective_intent == "unknown":
                return Action(
                    action="clarify",
                    slot="intent",
                    candidates=[],
                    reason="unknown_intent",
                )
            missing, _ = self._missing_slots(state, frame, None, effective_intent)
            if missing:
                return self._clarify_action(missing)
            return Action(action="escalate", reason="no_active_task", handoff="human")

        if active.retry_count >= MAX_TOOL_RETRIES:
            return Action(action="escalate", reason="repeated_tool_failure", handoff="human")

        # Existing tool result already answers the current (unchanged) task
        answer = self._try_answer(state, active)
        if answer is not None:
            return answer

        # ② precondition: missing slots -> clarify (with info-gain ordering)
        missing, inferred = self._missing_slots(state, frame, active, active.type)
        if missing:
            return self._clarify_action(missing)

        # ③ enumerate legal candidates (closed action space -> rules, not model)
        candidates = self._enumerate_candidates(active, inferred)

        # ④ routing: fast path bypasses the LLM entirely
        if self._is_fast_path(active, effective_intent, frame):
            chosen = candidates[0]
            chosen.reason = "slots_complete"
            return chosen

        # slow path: LLM may only select among enumerated candidates
        if self.llm_planner is not None:
            try:
                raw_choice = self.llm_planner.choose(
                    state_summary(state), [c.to_dict() for c in candidates]
                )
            except Exception:
                raw_choice = None
            validated = self._validate_planner_choice(raw_choice, candidates)
            if validated is not None:
                validated.reason = "slow_path_llm"
                return validated

        chosen = candidates[0]
        chosen.reason = "slots_complete_slow_path"
        return chosen

    def decide_after_tool(self, state: DialogueState) -> Action:
        """Called after a tool result was committed into state."""
        active = state.active_task()
        if active is None:
            return Action(action="escalate", reason="no_active_task", handoff="human")
        answer = self._try_answer(state, active)
        if answer is not None:
            return answer
        return Action(action="escalate", reason="no_answer_template", handoff="human")

    # -- ① risk -------------------------------------------------------------

    def _risk_precheck(self, text: str) -> Optional[Action]:
        for pattern, reason, risk in RISK_RULES:
            if pattern.search(text):
                return Action(action="escalate", reason=reason, handoff="human", risk=risk)
        return None

    # -- ② slots ------------------------------------------------------------

    def _missing_slots(
        self,
        state: DialogueState,
        frame: SemanticFrame,
        task: Optional[Task],
        intent: str,
    ) -> tuple[list[str], dict[str, dict[str, Any]]]:
        required = INTENT_REQUIRED_SLOTS.get(intent, [])
        missing: list[str] = []
        inferred: dict[str, dict[str, Any]] = {}

        frame_slots = {s.name: s for s in frame.slots}

        for name in required:
            if name == "subject":
                subject = task.subject if task is not None else (
                    frame.subject.id if frame.subject is not None else None
                )
                if subject is None:
                    missing.append("subject")
                continue

            present = None
            if task is not None and name in task.slots:
                present = task.slots[name].normalized
            elif name in frame_slots:
                present = frame_slots[name].normalized
            if present is not None:
                continue

            default = INFERABLE_DEFAULTS.get(intent, {}).get(name)
            if default is not None:
                inferred[name] = {"value": default, "evidence": "default"}
                continue
            missing.append(name)
        return missing, inferred

    def _clarify_action(self, missing: list[str]) -> Action:
        slot = choose_most_informative(missing)
        return Action(
            action="clarify",
            slot=slot,
            candidates=list(SLOT_CANDIDATES.get(slot, [])),
            reason="missing_slot",
        )

    # -- ③ candidates / args -----------------------------------------------

    def _enumerate_candidates(
        self, task: Task, inferred: dict[str, dict[str, Any]]
    ) -> list[Action]:
        candidates: list[Action] = []
        tool = INTENT_TOOL.get(task.type)
        if tool is not None:
            candidates.append(
                Action(
                    action="call_tool",
                    tool=tool,
                    args=self._build_tool_args(task, inferred),
                    reason="candidate",
                    risk="none",
                    fallback="escalate:tool_error",
                    deadline_ms=300,
                    inferred={k: v["value"] for k, v in inferred.items()},
                )
            )
        candidates.append(
            Action(action="escalate", reason="user_requested_human", handoff="human")
        )
        return candidates

    def _build_tool_args(
        self, task: Task, inferred: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        values = {name: slot.normalized for name, slot in task.slots.items()}
        for name, meta in inferred.items():
            values.setdefault(name, meta["value"])

        tail = card_tail(task.subject)
        tool = INTENT_TOOL.get(task.type)

        if tool in ("query_bill", "query_limit", "report_loss"):
            args: dict[str, Any] = {"card_no": tail}
            if tool == "query_bill":
                args["bill_type"] = values.get("bill_type", "current")
            return args
        if tool == "query_refund_progress":
            return {"card_no": tail, "order_no": values["order_no"]}
        if tool == "apply_refund":
            return {
                "card_no": tail,
                "order_no": values["order_no"],
                "amount": int(values["amount"]),
            }
        return {"card_no": tail}

    # -- ④ fast path --------------------------------------------------------

    def _is_fast_path(
        self, task: Task, effective_intent: str, frame: SemanticFrame
    ) -> bool:
        if effective_intent not in FAST_PATH_INTENTS:
            return False
        # A slot-only continuation or resume inherits the active task's context
        if frame.intent.name in ("unknown", "resume_task"):
            return True
        return frame.intent.confidence >= self.fast_path_min_conf

    # -- slow path validation ----------------------------------------------

    def _validate_planner_choice(
        self, raw_choice: Any, candidates: list[Action]
    ) -> Optional[Action]:
        if not isinstance(raw_choice, dict):
            return None
        action_name = raw_choice.get("action")
        for candidate in candidates:
            if candidate.action != action_name:
                continue
            if candidate.action == "call_tool" and raw_choice.get("tool") not in (None, candidate.tool):
                continue
            if candidate.action == "clarify" and raw_choice.get("slot") not in (None, candidate.slot):
                continue
            return Action(**{**candidate.__dict__})
        return None

    # -- answer from existing tool result ----------------------------------

    def _try_answer(self, state: DialogueState, task: Task) -> Optional[Action]:
        if not task.tool_results:
            return None
        last = task.tool_results[-1]
        spec = ANSWER_TEMPLATES.get(last.get("tool"))
        if spec is None:
            return None
        template, fields = spec
        refs: list[str] = []
        for field in fields:
            ref = f"{task.task_id}.result.{field}"
            try:
                resolve_fact(state, ref)
            except KeyError:
                continue
            refs.append(ref)
        if fields and not refs:
            return None
        return Action(
            action="answer",
            fact_refs=refs,
            template=template,
            reason="tool_result_ready",
            risk="none",
        )
