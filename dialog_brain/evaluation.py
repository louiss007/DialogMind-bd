"""Per-layer evaluation harness (doc section 七).

Core principle: layers close to facts are verified by deterministic code
assertions, not by an LLM judge.

  Understanding : intent accuracy / macro-F1, slot F1, span validity,
                  subject accuracy, reference accuracy, ambiguity recall/precision
  State         : invariant violations, state assertion pass rate,
                  task resume success, stale-result drop, event replay equality
  Decision      : action accuracy, tool-argument accuracy, clarification
                  accuracy, escalation reason accuracy
  Generation    : output content, fact bindings, atomic flags, banned words,
                  subject consistency, length, binding traceability

Usage:
    from dialog_brain.evaluation import Scenario, TurnSpec, run_evaluation
    report = run_evaluation(scenarios)
    print(report.format_table())
    assert report.passed
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .contracts import (
    INTENT_ACCEPT_THRESHOLD,
    AuthInfo,
    DialogueState,
    Intent,
    SemanticFrame,
    Slot,
    Subject,
    Task,
    card_tail,
)
from .decision import DecisionLayer
from .generation import BANNED_WORDS, MAX_SPOKEN_LEN, GenerationLayer, extract_subject_tails
from .nlu import UnderstandingLayer
from .orchestrator import Orchestrator
from .state_layer import (
    ToolResult,
    apply,
    apply_tool_result,
    check_invariants,
    replay,
)
from .tools import MockTools


@dataclass
class TurnSpec:
    text: str
    gold: dict[str, Any] = field(default_factory=dict)
    turn_id: Optional[str] = None


@dataclass
class Scenario:
    id: str
    turns: list[TurnSpec]
    auth: str = "L1"
    tools_config: dict[str, Any] = field(default_factory=dict)
    nlu_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class Metric:
    layer: str
    name: str
    value: float
    numerator: float
    denominator: float
    threshold: float
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "name": self.name,
            "value": self.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "threshold": self.threshold,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass
class EvaluationReport:
    metrics: list[Metric]
    scenarios: int
    turns: int
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures and all(m.passed for m in self.metrics)

    def by_layer(self, layer: str) -> list[Metric]:
        return [m for m in self.metrics if m.layer == layer]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "scenarios": self.scenarios,
            "turns": self.turns,
            "metrics": [m.to_dict() for m in self.metrics],
            "failures": list(self.failures),
        }

    def format_table(self) -> str:
        lines: list[str] = []
        header = f"{'层':<12} {'指标':<32} {'值':>8} {'分子/分母':>14} {'阈值':>7} {'结果':>5}"
        lines.append(header)
        lines.append("-" * len(header))
        for m in self.metrics:
            status = "PASS" if m.passed else "FAIL"
            ratio = f"{m.numerator:g}/{m.denominator:g}"
            lines.append(
                f"{m.layer:<12} {m.name:<32} {m.value:>8.4f} {ratio:>14} {m.threshold:>7.2f} {status:>5}"
            )
        lines.append("-" * len(header))
        lines.append(
            f"scenarios={self.scenarios} turns={self.turns} "
            f"overall={'PASS' if self.passed else 'FAIL'}"
        )
        for failure in self.failures:
            lines.append(f"  ! {failure}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal counters
# ---------------------------------------------------------------------------


class _Ratio:
    def __init__(self) -> None:
        self.num = 0
        self.den = 0

    def add(self, ok: bool, weight: int = 1) -> None:
        self.num += weight if ok else 0
        self.den += weight

    @property
    def value(self) -> float:
        return self.num / self.den if self.den else 1.0


class _Counters:
    def __init__(self) -> None:
        # understanding
        self.intent_pairs: list[tuple[str, str]] = []
        self.slot_f1 = [0, 0, 0]  # tp, fp, fn
        self.span_valid = _Ratio()
        self.subject = _Ratio()
        self.reference = _Ratio()
        self.ambiguity_recall = _Ratio()
        self.ambiguity_precision = _Ratio()
        self.asr_repair = _Ratio()
        # state
        self.invariant_violations = 0
        self.state_assertion = _Ratio()
        self.resume_success = _Ratio()
        self.replay_equal = _Ratio()
        self.stale_drop_ok: Optional[bool] = None
        # decision
        self.action_pairs: list[tuple[str, str]] = []
        self.tool_args = _Ratio()
        self.inference = _Ratio()
        self.clarify = _Ratio()
        self.escalate = _Ratio()
        # generation
        self.output_contains = _Ratio()
        self.bindings = _Ratio()
        self.atomic = _Ratio()
        self.banned_hits = 0
        self.subject_mismatches = 0
        self.length_ok = _Ratio()
        self.binding_traceability = _Ratio()


def _accepted_intent(frame: SemanticFrame) -> str:
    name = frame.intent.name
    if name in ("unknown", "", None):
        return "unknown"
    threshold = INTENT_ACCEPT_THRESHOLD.get(name, 0.6)
    return name if frame.intent.confidence >= threshold else "unknown"


def _decisions_in_trace(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    for item in trace:
        if item.get("step", "").startswith("③"):
            detail = item.get("detail")
            if isinstance(detail, dict) and "action" in detail:
                decisions.append(detail)
    return decisions


def _matches_state(state: DialogueState, expected: dict[str, Any]) -> bool:
    if "active_subject" in expected and state.subject_context.active != expected["active_subject"]:
        return False
    for task_id, exp in (expected.get("tasks") or {}).items():
        task = state.task(task_id)
        if task is None:
            return False
        for key in ("status", "subject", "resume_point"):
            if key in exp and getattr(task, key) != exp[key]:
                return False
        if "slots" in exp:
            actual = {k: v.normalized for k, v in task.slots.items()}
            if actual != exp["slots"]:
                return False
    return True


def _stale_result_probe() -> bool:
    """Tool result dispatched at an old version must be dropped."""
    state = DialogueState(
        session_id="probe", auth=AuthInfo(level="L1", verified_at="2026-01-01T00:00:00")
    )
    frame = SemanticFrame(
        turn_id="p1",
        intent=Intent("query_bill", 0.94),
        slots=[
            Slot("card_no", "五六七八", "5678", (0, 4)),
            Slot("bill_type", "本期", "current", (5, 7)),
        ],
        subject=Subject("card", "CARD_5678", "explicit"),
        references=[],
        sentiment={"label": "neutral", "intensity": 0.0},
        ambiguity=[],
        asr={"confidence": 1.0, "repaired": []},
        raw_text="尾号五六七八本期",
    )
    state, _ = apply(state, frame)
    dispatched_version = state.version

    # a new turn bumps the version before the async result comes back
    next_frame = SemanticFrame(
        turn_id="p2",
        intent=Intent("query_bill", 0.94),
        slots=[Slot("bill_type", "上期", "previous", (0, 2))],
        subject=Subject("card", "CARD_5678", "state"),
        references=[],
        sentiment={"label": "neutral", "intensity": 0.0},
        ambiguity=[],
        asr={"confidence": 1.0, "repaired": []},
        raw_text="上期",
    )
    state, _ = apply(state, next_frame)
    state, effects = apply_tool_result(
        state, ToolResult("t1", dispatched_version, "query_bill", {"bill_amount": 1})
    )
    if state.task("t1") is not None and state.task("t1").tool_results:
        return False
    return bool(effects and effects[0].get("type") == "stale_tool_result_dropped")


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------


def run_evaluation(scenarios: list[Scenario]) -> EvaluationReport:
    c = _Counters()
    turn_count = 0

    for scenario in scenarios:
        tools = MockTools(**scenario.tools_config)
        nlu = UnderstandingLayer(**scenario.nlu_config)
        orch = Orchestrator(
            tools=tools,
            nlu=nlu,
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level=scenario.auth,
        )

        for spec in scenario.turns:
            turn_count += 1
            result = orch.handle_turn(spec.text, turn_id=spec.turn_id)
            gold = spec.gold
            frame = result.frame

            # ---------------- ① understanding ----------------
            if "intent" in gold:
                c.intent_pairs.append((gold["intent"], _accepted_intent(frame)))

            if "slots" in gold:
                gold_slots = set(gold["slots"].items())
                pred_slots = {(s.name, s.normalized) for s in frame.slots}
                tp = len(gold_slots & pred_slots)
                c.slot_f1[0] += tp
                c.slot_f1[1] += len(pred_slots) - tp
                c.slot_f1[2] += len(gold_slots) - tp

            for slot in frame.slots:
                start, end = slot.span
                valid = (
                    0 <= start < end <= len(frame.raw_text)
                    and frame.raw_text[start:end] == slot.raw
                )
                c.span_valid.add(valid)

            if "subject" in gold:
                pred_subject = frame.subject.id if frame.subject is not None else None
                ok = pred_subject == gold["subject"]
                if "subject_evidence" in gold:
                    pred_ev = frame.subject.evidence if frame.subject is not None else None
                    ok = ok and pred_ev == gold["subject_evidence"]
                c.subject.add(ok)

            if "references" in gold:
                for token, meta in gold["references"].items():
                    pred = next((r for r in frame.references if r.token == token), None)
                    ok = pred is not None and pred.resolved_to == meta["resolved_to"]
                    if ok and "source" in meta:
                        ok = pred.source == meta["source"]
                    c.reference.add(ok)

            if "ambiguity_slots" in gold:
                gold_amb = set(gold["ambiguity_slots"])
                pred_amb = {
                    a["slot"] for a in frame.ambiguity if a.get("type") == "missing_slot"
                }
                for slot_name in gold_amb:
                    c.ambiguity_recall.add(slot_name in pred_amb)
                for slot_name in pred_amb:
                    c.ambiguity_precision.add(slot_name in gold_amb)

            if "asr_repaired" in gold:
                c.asr_repair.add(bool(frame.asr.get("repaired")) == bool(gold["asr_repaired"]))

            # ---------------- ② state ----------------
            c.invariant_violations += len(check_invariants(result.state))

            if "state" in gold:
                c.state_assertion.add(_matches_state(result.state, gold["state"]))

            if "expect_resumed_task" in gold:
                active = result.state.active_task()
                c.resume_success.add(
                    active is not None and active.task_id == gold["expect_resumed_task"]
                )

            # ---------------- ③ decision ----------------
            if "action" in gold:
                c.action_pairs.append((gold["action"], result.action.action))

            decisions = _decisions_in_trace(result.trace)
            tool_calls = [d for d in decisions if d.get("action") == "call_tool"]

            if "tool_args" in gold:
                expected_tool = gold.get("tool")
                expected_args = gold["tool_args"]
                ok = any(
                    call.get("tool") == expected_tool and call.get("args") == expected_args
                    for call in tool_calls
                )
                c.tool_args.add(ok)

            if "inferred" in gold:
                ok = any(
                    call.get("inferred", {}) == gold["inferred"] for call in tool_calls
                )
                c.inference.add(ok)

            if "clarify_slot" in gold:
                ok = (
                    result.action.action == "clarify"
                    and result.action.slot == gold["clarify_slot"]
                )
                c.clarify.add(ok)

            if "escalate_reason" in gold:
                ok = (
                    result.action.action == "escalate"
                    and result.action.reason == gold["escalate_reason"]
                )
                c.escalate.add(ok)

            # ---------------- ④ generation ----------------
            output_text = result.output.text

            if "output_contains" in gold:
                ok = all(part in output_text for part in gold["output_contains"])
                c.output_contains.add(ok)

            if "fact_bindings" in gold:
                c.bindings.add(result.output.fact_bindings == gold["fact_bindings"])

            if "atomic" in gold:
                actual_atomic = [seg.atomic for seg in result.output.segments]
                c.atomic.add(actual_atomic == gold["atomic"])

            if any(word in output_text for word in BANNED_WORDS):
                c.banned_hits += 1

            active_subject = result.state.subject_context.active
            if active_subject:
                expected_tail = card_tail(active_subject)
                if any(t != expected_tail for t in extract_subject_tails(output_text)):
                    c.subject_mismatches += 1

            c.length_ok.add(len(output_text) <= MAX_SPOKEN_LEN)

            if result.action.action == "answer":
                bindings_ok = all(k in output_text for k in result.output.fact_bindings)
                c.binding_traceability.add(bindings_ok)

        # event replay must reconstruct the exact final snapshot
        replayed = replay(orch.state.session_id, orch.state.event_log, auth=orch.state.auth)
        c.replay_equal.add(replayed.to_dict() == orch.state.to_dict())

    c.stale_drop_ok = _stale_result_probe()

    metrics = _build_metrics(c)
    failures = [f"{m.layer}.{m.name} {m.value:.4f} < {m.threshold:.2f}" for m in metrics if not m.passed]
    return EvaluationReport(metrics=metrics, scenarios=len(scenarios), turns=turn_count, failures=failures)


def _build_metrics(c: _Counters) -> list[Metric]:
    metrics: list[Metric] = []

    def ratio(layer: str, name: str, r: _Ratio, threshold: float) -> None:
        value = round(r.value, 4)
        metrics.append(
            Metric(layer, name, value, r.num, r.den, threshold, value >= threshold)
        )

    # ---- understanding ----
    total_intents = len(c.intent_pairs)
    intent_correct = sum(1 for g, p in c.intent_pairs if g == p)
    intent_acc = intent_correct / total_intents if total_intents else 1.0
    metrics.append(
        Metric(
            "理解", "intent_accuracy", round(intent_acc, 4),
            intent_correct, total_intents, 0.95, intent_acc >= 0.95,
        )
    )

    classes = sorted({g for g, _ in c.intent_pairs})
    per_class_f1: list[float] = []
    for cls in classes:
        tp = sum(1 for g, p in c.intent_pairs if g == cls and p == cls)
        fp = sum(1 for g, p in c.intent_pairs if g != cls and p == cls)
        fn = sum(1 for g, p in c.intent_pairs if g == cls and p != cls)
        denom = 2 * tp + fp + fn
        per_class_f1.append((2 * tp / denom) if denom else 0.0)
    macro_f1 = sum(per_class_f1) / len(per_class_f1) if per_class_f1 else 1.0
    metrics.append(
        Metric(
            "理解", "intent_macro_f1", round(macro_f1, 4),
            round(macro_f1 * len(classes), 4), len(classes), 0.90, macro_f1 >= 0.90,
            detail=f"classes={classes}",
        )
    )

    tp, fp, fn = c.slot_f1
    slot_denom = 2 * tp + fp + fn
    slot_f1 = (2 * tp / slot_denom) if slot_denom else 1.0
    metrics.append(
        Metric(
            "理解", "slot_f1", round(slot_f1, 4), 2 * tp, slot_denom,
            0.95, slot_f1 >= 0.95,
        )
    )
    ratio("理解", "slot_span_validity", c.span_valid, 1.0)
    ratio("理解", "subject_accuracy", c.subject, 0.95)
    ratio("理解", "reference_accuracy", c.reference, 0.95)
    ratio("理解", "ambiguity_recall", c.ambiguity_recall, 0.95)
    ratio("理解", "ambiguity_precision", c.ambiguity_precision, 0.90)
    ratio("理解", "asr_repair_accuracy", c.asr_repair, 1.0)

    # ---- state ----
    metrics.append(
        Metric(
            "状态", "invariant_violations", 1.0 if c.invariant_violations == 0 else 0.0,
            c.invariant_violations, 1, 1.0, c.invariant_violations == 0,
        )
    )
    ratio("状态", "state_assertion_pass_rate", c.state_assertion, 1.0)
    ratio("状态", "task_resume_success", c.resume_success, 1.0)
    ratio("状态", "event_replay_exact", c.replay_equal, 1.0)
    stale_ok = bool(c.stale_drop_ok)
    metrics.append(
        Metric(
            "状态", "stale_result_dropped", 1.0 if stale_ok else 0.0,
            1 if stale_ok else 0, 1, 1.0, stale_ok,
        )
    )

    # ---- decision ----
    total_actions = len(c.action_pairs)
    action_correct = sum(1 for g, p in c.action_pairs if g == p)
    action_acc = action_correct / total_actions if total_actions else 1.0
    metrics.append(
        Metric(
            "决策", "action_accuracy", round(action_acc, 4),
            action_correct, total_actions, 0.95, action_acc >= 0.95,
        )
    )
    ratio("决策", "tool_args_accuracy", c.tool_args, 0.95)
    ratio("决策", "inference_accuracy", c.inference, 1.0)
    ratio("决策", "clarify_accuracy", c.clarify, 1.0)
    ratio("决策", "escalation_reason_accuracy", c.escalate, 1.0)

    # ---- generation ----
    ratio("生成", "output_contains_accuracy", c.output_contains, 0.95)
    ratio("生成", "fact_binding_accuracy", c.bindings, 1.0)
    ratio("生成", "atomic_flag_accuracy", c.atomic, 1.0)
    metrics.append(
        Metric(
            "生成", "banned_word_violations", 1.0 if c.banned_hits == 0 else 0.0,
            c.banned_hits, 1, 1.0, c.banned_hits == 0,
        )
    )
    metrics.append(
        Metric(
            "生成", "subject_mismatch_violations",
            1.0 if c.subject_mismatches == 0 else 0.0,
            c.subject_mismatches, 1, 1.0, c.subject_mismatches == 0,
        )
    )
    ratio("生成", "length_compliance", c.length_ok, 1.0)
    ratio("生成", "binding_traceability", c.binding_traceability, 1.0)

    return metrics
