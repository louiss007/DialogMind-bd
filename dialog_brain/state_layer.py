"""Layer ②: dialogue state — the single source of truth.

Properties enforced here:
  * Pure transition function: apply(state, frame) -> (new_state, effects).
    No model ever writes state.
  * Task stack: push / suspend / resume / close. suspend != close.
  * Slots live under tasks, never under the session.
  * Subject is a first-class field on every task.
  * Invariants are checked after every commit.
  * Event sourcing: every mutation is an event; replay(events) rebuilds state.
  * Optimistic locking: a tool result carries (task_id, dispatched_version);
    if the version no longer matches, the result is dropped as stale.

ALL state mutation goes through _apply_event so apply() and replay() share one
deterministic code path.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional

from .contracts import (
    AUTH_RANK,
    REQUIRED_AUTH,
    AuthInfo,
    DialogueState,
    SemanticFrame,
    Slot,
    SubjectContext,
    Task,
)


class InvariantViolation(AssertionError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class ToolResult:
    """Async tool result envelope. Carries task_id + version for optimistic locking."""

    task_id: str
    dispatched_version: int
    tool: str
    data: dict[str, Any]


# ---------------------------------------------------------------------------
# Invariants — the foundation of the whole system
# ---------------------------------------------------------------------------


def check_invariants(state: DialogueState) -> list[str]:
    errors: list[str] = []
    live_tasks = [t for t in state.tasks if t.status != "closed"]
    active_tasks = [t for t in state.tasks if t.status == "active"]

    if len(active_tasks) > 1:
        errors.append("multiple_active_tasks")
    if any(not t.subject for t in live_tasks):
        errors.append("task_without_subject")
    live_subjects = {t.subject for t in live_tasks}
    if state.subject_context.active is not None and state.subject_context.active not in live_subjects:
        errors.append("active_subject_not_in_live_tasks")
    for task in active_tasks:
        required = REQUIRED_AUTH.get(task.type, "L2")
        if AUTH_RANK.get(state.auth.level, 0) < AUTH_RANK[required]:
            errors.append(f"insufficient_auth_for:{task.type}")
    return errors


def _validate(state: DialogueState) -> None:
    errors = check_invariants(state)
    if errors:
        raise InvariantViolation(errors)


# ---------------------------------------------------------------------------
# Event application (single deterministic path for live apply + replay)
# ---------------------------------------------------------------------------


def _apply_event(state: DialogueState, event: dict[str, Any]) -> None:
    etype = event["type"]

    if etype == "task_pushed":
        task = Task.from_dict(event["task"])
        state.tasks.append(task)
        state.subject_context.active = task.subject
        if task.subject not in state.subject_context.seen:
            state.subject_context.seen.append(task.subject)

    elif etype == "task_suspended":
        task = state.task(event["task_id"])
        if task is None:
            raise InvariantViolation([f"suspend_missing_task:{event['task_id']}"])
        task.status = "suspended"
        if event.get("resume_point"):
            task.resume_point = event["resume_point"]

    elif etype == "task_resumed":
        task = state.task(event["task_id"])
        if task is None:
            raise InvariantViolation([f"resume_missing_task:{event['task_id']}"])
        task.status = "active"
        task.resume_point = None
        state.subject_context.active = task.subject
        if task.subject not in state.subject_context.seen:
            state.subject_context.seen.append(task.subject)

    elif etype == "task_closed":
        task = state.task(event["task_id"])
        if task is None:
            raise InvariantViolation([f"close_missing_task:{event['task_id']}"])
        task.status = "closed"
        if state.subject_context.active == task.subject:
            remaining = [t for t in state.tasks if t.status == "active"]
            state.subject_context.active = remaining[0].subject if remaining else None

    elif etype == "slots_updated":
        task = state.task(event["task_id"])
        if task is None:
            raise InvariantViolation([f"slot_update_missing_task:{event['task_id']}"])
        slot = Slot.from_dict(event["slot"])
        prev = task.slots.get(slot.name)
        changed = prev is None or prev.normalized != slot.normalized
        task.slots[slot.name] = slot
        if changed:
            # Cached tool output belongs to the old arguments -> invalidate it.
            task.tool_results = []
        if task.resume_point == f"clarify:{slot.name}":
            task.resume_point = None

    elif etype == "clarify_requested":
        task = state.task(event["task_id"])
        if task is None:
            raise InvariantViolation([f"clarify_missing_task:{event['task_id']}"])
        task.resume_point = f"clarify:{event['slot']}"

    elif etype == "tool_result_recorded":
        task = state.task(event["task_id"])
        if task is None:
            raise InvariantViolation([f"tool_result_missing_task:{event['task_id']}"])
        result_id = f"r{len(task.tool_results) + 1}"
        task.tool_results.append(
            {
                "result_id": result_id,
                "tool": event["tool"],
                "data": dict(event["data"]),
            }
        )

    elif etype == "task_failed":
        task = state.task(event["task_id"])
        if task is None:
            raise InvariantViolation([f"failure_missing_task:{event['task_id']}"])
        task.retry_count += 1

    elif etype == "auth_updated":
        state.auth.level = event["level"]
        if "verified_at" in event:
            state.auth.verified_at = event["verified_at"]
        if "expires_at" in event:
            state.auth.expires_at = event["expires_at"]

    else:
        raise ValueError(f"unknown event type: {etype}")


def _commit(state: DialogueState, events: list[dict[str, Any]]) -> None:
    """Stamp version/seq, append to the event log. Caller already applied events."""
    if not events:
        return
    state.version += 1
    base_seq = len(state.event_log)
    for offset, event in enumerate(events):
        event["seq"] = base_seq + offset
        event["version"] = state.version
        state.event_log.append(copy.deepcopy(event))


def replay(
    session_id: str,
    events: list[dict[str, Any]],
    auth_level: str = "L0",
    auth: Optional[AuthInfo] = None,
) -> DialogueState:
    """Rebuild a state snapshot purely from its event sequence.

    `auth` is the initial auth snapshot (used when no auth_updated event exists);
    `auth_level` is a shorthand for AuthInfo(level=auth_level).
    """
    state = DialogueState(
        session_id=session_id,
        auth=copy.deepcopy(auth) if auth is not None else AuthInfo(level=auth_level),
    )
    for event in events:
        ev = copy.deepcopy(event)
        _apply_event(state, ev)
        state.version = int(ev.get("version", state.version))
        state.event_log.append(ev)
    _validate(state)
    return state


# ---------------------------------------------------------------------------
# Read helpers
# ---------------------------------------------------------------------------


def state_summary(state: DialogueState) -> dict[str, Any]:
    """Compact state view given to layer ① (never the full state)."""
    active = state.active_task()
    suspended = [t for t in state.tasks if t.status == "suspended"]
    return {
        "active_subject": state.subject_context.active,
        "seen_subjects": list(state.subject_context.seen),
        "active_task": (
            None
            if active is None
            else {
                "task_id": active.task_id,
                "type": active.type,
                "subject": active.subject,
                "slots": {k: v.normalized for k, v in active.slots.items()},
                "resume_point": active.resume_point,
            }
        ),
        "suspended_tasks": [
            {
                "task_id": t.task_id,
                "type": t.type,
                "subject": t.subject,
                "slots": {k: v.normalized for k, v in t.slots.items()},
                "resume_point": t.resume_point,
            }
            for t in suspended
        ],
        "pending_confirm": list(state.pending_confirm),
    }


def resolve_fact(state: DialogueState, ref: str) -> Any:
    """Resolve 't2.result.bill_amount' against the latest tool result of task t2."""
    parts = ref.split(".")
    if len(parts) != 3 or parts[1] != "result":
        raise KeyError(f"malformed fact ref: {ref}")
    task_id, _, field = parts
    task = state.task(task_id)
    if task is None:
        raise KeyError(f"unknown task in fact ref: {ref}")
    for result in reversed(task.tool_results):
        data = result.get("data", {})
        if field in data:
            return data[field]
    raise KeyError(f"fact not found: {ref}")


# ---------------------------------------------------------------------------
# Planning helpers (build events without mutating)
# ---------------------------------------------------------------------------


def _next_task_id(state: DialogueState) -> str:
    max_n = 0
    for task in state.tasks:
        if task.task_id.startswith("t"):
            try:
                max_n = max(max_n, int(task.task_id[1:]))
            except ValueError:
                pass
    return f"t{max_n + 1}"


def _plan_slots(
    task: Task,
    slots: list[Slot],
    events: list[dict[str, Any]],
    effects: list[dict[str, Any]],
) -> None:
    for slot in slots:
        prev = task.slots.get(slot.name)
        if prev is not None and prev.normalized == slot.normalized and prev.source == slot.source:
            continue
        events.append({"type": "slots_updated", "task_id": task.task_id, "slot": slot.to_dict()})
        effects.append(
            {
                "type": "slot_updated",
                "task_id": task.task_id,
                "slot": slot.name,
                "normalized": slot.normalized,
                "replaced": prev.normalized if prev is not None else None,
            }
        )


# ---------------------------------------------------------------------------
# Pure transition function
# ---------------------------------------------------------------------------


def apply(state: DialogueState, frame: SemanticFrame) -> tuple[DialogueState, list[dict[str, Any]]]:
    """apply(state, semantic_frame) -> (new_state, effects). Pure, deterministic."""
    intent = frame.intent.name
    effects: list[dict[str, Any]] = []

    # --- Slot-only continuation (e.g. reply to a clarification: "本期", "300元") ---
    if intent in ("unknown", "", None):
        active = state.active_task()
        if active is not None and frame.slots:
            events: list[dict[str, Any]] = []
            _plan_slots(active, frame.slots, events, effects)
            if not events:
                return state, effects
            new = copy.deepcopy(state)
            for ev in events:
                _apply_event(new, ev)
            _commit(new, events)
            _validate(new)
            return new, effects
        effects.append({"type": "no_op", "reason": "unknown_intent"})
        return state, effects

    # --- Resume a suspended task (suspend != close) ---
    if intent == "resume_task":
        active = state.active_task()
        suspended = [t for t in state.tasks if t.status == "suspended"]
        if not suspended:
            effects.append({"type": "no_op", "reason": "nothing_to_resume"})
            return state, effects
        target = suspended[-1]
        events = []
        if active is not None and active.task_id != target.task_id:
            events.append(
                {
                    "type": "task_suspended",
                    "task_id": active.task_id,
                    "resume_point": active.resume_point or "await_reply",
                }
            )
        events.append({"type": "task_resumed", "task_id": target.task_id})
        new = copy.deepcopy(state)
        for ev in events:
            _apply_event(new, ev)
        _commit(new, events)
        _validate(new)
        effects.append(
            {"type": "task_resumed", "task_id": target.task_id, "subject": target.subject}
        )
        return new, effects

    # --- Authorization gate BEFORE creating a task (keeps invariants true) ---
    required_auth = REQUIRED_AUTH.get(intent, "L2")
    if AUTH_RANK.get(state.auth.level, 0) < AUTH_RANK[required_auth]:
        effects.append({"type": "auth_required", "intent": intent, "required": required_auth})
        return state, effects

    subject = frame.subject.id if frame.subject is not None else None
    active = state.active_task()
    events = []
    target_task: Optional[Task] = None

    if active is None:
        if subject is None:
            effects.append({"type": "need_subject"})
            return state, effects
        new_task = Task(task_id=_next_task_id(state), type=intent, subject=subject, status="active")
        events.append({"type": "task_pushed", "task": new_task.to_dict()})
        target_task = new_task
    elif active.type == intent and (subject is None or active.subject == subject):
        target_task = active
    else:
        # Subject switch or intent switch: SUSPEND the old task, never overwrite it.
        if subject is None:
            subject = active.subject
        events.append(
            {
                "type": "task_suspended",
                "task_id": active.task_id,
                "resume_point": active.resume_point or "await_reply",
            }
        )
        new_task = Task(task_id=_next_task_id(state), type=intent, subject=subject, status="active")
        events.append({"type": "task_pushed", "task": new_task.to_dict()})
        effects.append(
            {
                "type": "subject_switched" if subject != active.subject else "task_switched",
                "from": active.subject,
                "to": subject,
                "suspended_task": active.task_id,
                "new_task": new_task.task_id,
                "resume_point": active.resume_point or "await_reply",
            }
        )
        target_task = new_task

    assert target_task is not None
    _plan_slots(target_task, frame.slots, events, effects)

    if not events:
        return state, effects

    new = copy.deepcopy(state)
    for ev in events:
        _apply_event(new, ev)
    _commit(new, events)
    _validate(new)
    return new, effects


# ---------------------------------------------------------------------------
# Other state mutations (tool result, clarify, failure, auth)
# ---------------------------------------------------------------------------


def apply_tool_result(
    state: DialogueState, result: ToolResult
) -> tuple[DialogueState, list[dict[str, Any]]]:
    """Write a tool result under optimistic locking.

    A result dispatched at state version V is accepted only if the current
    version is still V, the task exists and is still active. Otherwise it is
    dropped (late ASR barge-in / stale async response).
    """
    task = state.task(result.task_id)
    if task is None:
        return state, [
            {"type": "stale_tool_result_dropped", "task_id": result.task_id, "reason": "unknown_task"}
        ]
    if task.status != "active":
        return state, [
            {
                "type": "stale_tool_result_dropped",
                "task_id": result.task_id,
                "reason": f"task_not_active:{task.status}",
            }
        ]
    if result.dispatched_version != state.version:
        return state, [
            {
                "type": "stale_tool_result_dropped",
                "task_id": result.task_id,
                "reason": f"version_mismatch:{result.dispatched_version}!={state.version}",
            }
        ]
    events = [
        {
            "type": "tool_result_recorded",
            "task_id": result.task_id,
            "tool": result.tool,
            "data": result.data,
        }
    ]
    new = copy.deepcopy(state)
    for ev in events:
        _apply_event(new, ev)
    _commit(new, events)
    _validate(new)
    return new, [
        {
            "type": "tool_result_recorded",
            "task_id": result.task_id,
            "tool": result.tool,
            "result_id": new.task(result.task_id).tool_results[-1]["result_id"],
        }
    ]


def record_clarify(
    state: DialogueState, task_id: str, slot: str
) -> tuple[DialogueState, list[dict[str, Any]]]:
    task = state.task(task_id)
    if task is None or task.status != "active":
        return state, [{"type": "clarify_not_recorded", "task_id": task_id}]
    events = [{"type": "clarify_requested", "task_id": task_id, "slot": slot}]
    new = copy.deepcopy(state)
    for ev in events:
        _apply_event(new, ev)
    _commit(new, events)
    _validate(new)
    return new, [{"type": "clarify_requested", "task_id": task_id, "slot": slot}]


def record_tool_failure(
    state: DialogueState, task_id: str, reason: str
) -> tuple[DialogueState, list[dict[str, Any]]]:
    task = state.task(task_id)
    if task is None:
        return state, [{"type": "failure_not_recorded", "task_id": task_id}]
    events = [{"type": "task_failed", "task_id": task_id, "reason": reason}]
    new = copy.deepcopy(state)
    for ev in events:
        _apply_event(new, ev)
    _commit(new, events)
    _validate(new)
    return new, [
        {"type": "task_failed", "task_id": task_id, "retry_count": new.task(task_id).retry_count}
    ]


def set_auth(
    state: DialogueState,
    level: str,
    verified_at: Optional[str] = None,
    expires_at: Optional[str] = None,
) -> tuple[DialogueState, list[dict[str, Any]]]:
    if level not in AUTH_RANK:
        raise ValueError(f"unknown auth level: {level}")
    events: list[dict[str, Any]] = [
        {"type": "auth_updated", "level": level, "verified_at": verified_at, "expires_at": expires_at}
    ]
    new = copy.deepcopy(state)
    for ev in events:
        _apply_event(new, ev)
    _commit(new, events)
    _validate(new)  # lowering auth below an active task's requirement fails here
    return new, [{"type": "auth_updated", "level": level}]
