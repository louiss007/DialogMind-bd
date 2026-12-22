"""Layer contracts and policy tables.

Design rule: layers exchange structured data only. Every output carries the
fields downstream needs to decide, verify and audit (confidence, span,
evidence, ambiguity, fact_refs, atomic flags, bindings).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Policy tables (single source of truth, shared by understanding/decision/state)
# ---------------------------------------------------------------------------

AUTH_RANK: dict[str, int] = {"L0": 0, "L1": 1, "L2": 2}

INTENT_REQUIRED_SLOTS: dict[str, list[str]] = {
    "query_bill": ["subject", "bill_type"],
    "query_limit": ["subject"],
    "report_loss": ["subject"],
    "query_refund_progress": ["subject", "order_no"],
    "apply_refund": ["subject", "order_no", "amount"],
    "resume_task": [],
}

INTENT_TOOL: dict[str, str] = {
    "query_bill": "query_bill",
    "query_limit": "query_limit",
    "report_loss": "report_loss",
    "query_refund_progress": "query_refund_progress",
    "apply_refund": "apply_refund",
}

REQUIRED_AUTH: dict[str, str] = {
    "query_bill": "L1",
    "query_limit": "L1",
    "report_loss": "L2",
    "query_refund_progress": "L1",
    "apply_refund": "L2",
    "resume_task": "L0",
}

# Slots that may be resolved without asking, from a declared business default.
# Anything not listed here MUST be clarified when missing.
INFERABLE_DEFAULTS: dict[str, dict[str, str]] = {
    "query_bill": {"bill_type": "current"},
}

SLOT_CANDIDATES: dict[str, list[str]] = {
    "bill_type": ["本期", "上期"],
}

# Information-gain ordering used by "choose_most_informative":
# ask the slot that reduces uncertainty the most.
SLOT_INFO_GAIN: dict[str, int] = {
    "subject": 10,
    "card_no": 10,
    "order_no": 8,
    "amount": 6,
    "bill_type": 3,
}

KNOWN_SLOTS = {"card_no", "bill_type", "order_no", "amount"}

VALID_INTENTS = {
    "query_bill",
    "query_limit",
    "report_loss",
    "query_refund_progress",
    "apply_refund",
    "resume_task",
    "unknown",
}

# Calibrated per-intent accept thresholds: set at the operating point where
# measured intent accuracy >= 95%. Do not use raw softmax blindly.
INTENT_ACCEPT_THRESHOLD: dict[str, float] = {
    "query_bill": 0.90,
    "query_limit": 0.88,
    "report_loss": 0.90,
    "query_refund_progress": 0.90,
    "apply_refund": 0.90,
    "resume_task": 0.80,
    "unknown": 1.01,
}

FAST_PATH_INTENTS = {"query_bill", "query_limit", "report_loss"}
FAST_PATH_MIN_CONF = 0.85
MAX_TOOL_RETRIES = 2


def card_tail(subject_id: Optional[str]) -> str:
    """'CARD_5678' -> '5678'."""
    if not subject_id:
        return ""
    if subject_id.startswith("CARD_"):
        return subject_id[len("CARD_"):]
    digits = "".join(ch for ch in subject_id if ch.isdigit())
    return digits[-4:] if len(digits) >= 4 else digits


# ---------------------------------------------------------------------------
# Layer ① output: SemanticFrame
# ---------------------------------------------------------------------------


@dataclass
class Intent:
    name: str
    confidence: float
    source: str = "rule"  # rule | small_model | llm

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "confidence": self.confidence, "source": self.source}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Intent":
        return cls(name=d["name"], confidence=float(d.get("confidence", 0.0)), source=d.get("source", "rule"))


@dataclass
class Slot:
    name: str
    raw: str
    normalized: str
    span: tuple[int, int]
    source: str = "rule"  # rule | small_model | llm
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "raw": self.raw,
            "normalized": self.normalized,
            "span": [self.span[0], self.span[1]],
            "source": self.source,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Slot":
        span = d.get("span", [0, 0])
        return cls(
            name=d["name"],
            raw=d["raw"],
            normalized=d["normalized"],
            span=(int(span[0]), int(span[1])),
            source=d.get("source", "rule"),
            confidence=float(d.get("confidence", 1.0)),
        )


@dataclass
class Subject:
    type: str  # card
    id: str  # CARD_5678
    evidence: str  # explicit | state | inferred

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "id": self.id, "evidence": self.evidence}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Subject":
        return cls(type=d["type"], id=d["id"], evidence=d.get("evidence", "explicit"))


@dataclass
class Reference:
    token: str
    resolved_to: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {"token": self.token, "resolved_to": self.resolved_to, "source": self.source}


@dataclass
class SemanticFrame:
    turn_id: str
    intent: Intent
    slots: list[Slot]
    subject: Optional[Subject]
    references: list[Reference]
    sentiment: dict[str, Any]
    ambiguity: list[dict[str, Any]]
    asr: dict[str, Any]
    raw_text: str = ""  # ASR-repaired text that all spans index into

    def slot(self, name: str) -> Optional[Slot]:
        for s in self.slots:
            if s.name == name:
                return s
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "intent": self.intent.to_dict(),
            "slots": [s.to_dict() for s in self.slots],
            "subject": self.subject.to_dict() if self.subject else None,
            "references": [r.to_dict() for r in self.references],
            "sentiment": dict(self.sentiment),
            "ambiguity": list(self.ambiguity),
            "asr": dict(self.asr),
            "raw_text": self.raw_text,
        }


# ---------------------------------------------------------------------------
# Layer ②: DialogueState
# ---------------------------------------------------------------------------


@dataclass
class AuthInfo:
    level: str = "L0"
    verified_at: Optional[str] = None
    expires_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "verified_at": self.verified_at, "expires_at": self.expires_at}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AuthInfo":
        return cls(
            level=d.get("level", "L0"),
            verified_at=d.get("verified_at"),
            expires_at=d.get("expires_at"),
        )


@dataclass
class SubjectContext:
    active: Optional[str] = None
    seen: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"active": self.active, "seen": list(self.seen)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SubjectContext":
        return cls(active=d.get("active"), seen=list(d.get("seen", [])))


@dataclass
class Task:
    task_id: str
    type: str  # intent name
    subject: Optional[str]
    status: str = "active"  # active | suspended | closed
    slots: dict[str, Slot] = field(default_factory=dict)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    resume_point: Optional[str] = None
    retry_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "type": self.type,
            "subject": self.subject,
            "status": self.status,
            "slots": {k: v.to_dict() for k, v in self.slots.items()},
            "tool_results": [dict(r) for r in self.tool_results],
            "resume_point": self.resume_point,
            "retry_count": self.retry_count,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Task":
        return cls(
            task_id=d["task_id"],
            type=d["type"],
            subject=d.get("subject"),
            status=d.get("status", "active"),
            slots={k: Slot.from_dict(v) for k, v in (d.get("slots") or {}).items()},
            tool_results=[dict(r) for r in (d.get("tool_results") or [])],
            resume_point=d.get("resume_point"),
            retry_count=int(d.get("retry_count", 0)),
        )


@dataclass
class DialogueState:
    session_id: str
    auth: AuthInfo = field(default_factory=AuthInfo)
    subject_context: SubjectContext = field(default_factory=SubjectContext)
    tasks: list[Task] = field(default_factory=list)
    pending_confirm: list[str] = field(default_factory=list)
    version: int = 0
    # Event-sourcing log (audit / replay). Not part of the snapshot payload.
    event_log: list[dict[str, Any]] = field(default_factory=list, repr=False, compare=False)

    def active_task(self) -> Optional[Task]:
        for task in self.tasks:
            if task.status == "active":
                return task
        return None

    def task(self, task_id: str) -> Optional[Task]:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "auth": self.auth.to_dict(),
            "subject_context": self.subject_context.to_dict(),
            "tasks": [t.to_dict() for t in self.tasks],
            "pending_confirm": list(self.pending_confirm),
            "version": self.version,
        }

    def copy(self) -> "DialogueState":
        import copy as _copy

        return _copy.deepcopy(self)


# ---------------------------------------------------------------------------
# Layer ③ output: Action
# ---------------------------------------------------------------------------


@dataclass
class Action:
    action: str  # call_tool | clarify | answer | escalate
    tool: Optional[str] = None
    args: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    risk: str = "none"
    fallback: Optional[str] = None
    deadline_ms: int = 300
    slot: Optional[str] = None
    candidates: list[str] = field(default_factory=list)
    fact_refs: list[str] = field(default_factory=list)
    template: Optional[str] = None
    handoff: Optional[str] = None
    inferred: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"action": self.action}
        if self.tool is not None:
            out["tool"] = self.tool
            out["args"] = dict(self.args)
            out["reason"] = self.reason
            out["risk"] = self.risk
            if self.fallback:
                out["fallback"] = self.fallback
            out["deadline_ms"] = self.deadline_ms
            if self.inferred:
                out["inferred"] = dict(self.inferred)
        if self.action == "clarify":
            out["slot"] = self.slot
            out["candidates"] = list(self.candidates)
            out["reason"] = self.reason
        if self.action == "answer":
            out["fact_refs"] = list(self.fact_refs)
            out["template"] = self.template
            out["reason"] = self.reason
        if self.action == "escalate":
            out["reason"] = self.reason
            out["handoff"] = self.handoff
            out["risk"] = self.risk
        return out


# ---------------------------------------------------------------------------
# Layer ④ output: GenerationResult
# ---------------------------------------------------------------------------


@dataclass
class OutputSegment:
    text: str
    atomic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "atomic": self.atomic}


@dataclass
class GenerationResult:
    segments: list[OutputSegment]
    fact_bindings: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(seg.text for seg in self.segments)

    @property
    def trace_text(self) -> str:
        """Human-readable segment view, '/' marks segment boundaries."""
        return "/".join(seg.text for seg in self.segments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segments": [s.to_dict() for s in self.segments],
            "fact_bindings": dict(self.fact_bindings),
        }
