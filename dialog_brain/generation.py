"""Layer ④: generation — render facts into spoken language.

Rules:
  * Facts are chosen by layer ③ via fact_refs; generation may only cite them.
  * Template first (zero latency, zero hallucination), LLM fallback for open
    domain; the LLM only ever sees already-normalized spoken fields, never raw
    numbers (it cannot "compute" or round).
  * Voice-sensitive entities go through our own read-rules (speech.py).
  * Every segment is split and marked `atomic` (must not be barge-in cut).
  * Final gate = code assertions, not an LLM judge:
      - fact consistency  (every number token must come from the fact pool)
      - subject consistency (every 4-digit tail must equal the task subject)
      - compliance banned words
      - max spoken length
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional, Protocol

from .contracts import (
    Action,
    DialogueState,
    GenerationResult,
    OutputSegment,
    card_tail,
)
from .speech import amount_fen_to_speech, date_to_speech, tail_spoken
from .state_layer import resolve_fact


class GenerationError(Exception):
    pass


class GenerationAssertionError(AssertionError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


# ---------------------------------------------------------------------------
# Normalized (spoken) fact field renderers
# ---------------------------------------------------------------------------

FACT_FIELD_RENDERERS: dict[str, tuple[str, Callable[[Any], str]]] = {
    "bill_amount": ("bill_amount_spoken", lambda v: amount_fen_to_speech(int(v))),
    "refund_amount": ("refund_amount_spoken", lambda v: amount_fen_to_speech(int(v))),
    "available_limit": ("available_limit_spoken", lambda v: amount_fen_to_speech(int(v))),
    "total_limit": ("total_limit_spoken", lambda v: amount_fen_to_speech(int(v))),
    "due_date": ("due_date_spoken", lambda v: date_to_speech(str(v))),
    "status": (
        "refund_status_spoken",
        lambda v: {
            "processing": "处理中",
            "completed": "已到账",
            "failed": "退款失败",
        }.get(str(v), "处理中"),
    ),
}

# ---------------------------------------------------------------------------
# Templates (high-frequency scenarios, ~80% traffic)
# ---------------------------------------------------------------------------

TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "bill_summary": [
        {"text": "尾号{card_tail_spoken}这张卡，", "atomic": False},
        {"text": "{bill_period_spoken}应还{bill_amount_spoken}，", "atomic": True},
        {"text": "最后还款日是{due_date_spoken}。", "atomic": False},
    ],
    "limit_summary": [
        {"text": "尾号{card_tail_spoken}这张卡，", "atomic": False},
        {"text": "可用额度{available_limit_spoken}，", "atomic": True},
        {"text": "总额度{total_limit_spoken}。", "atomic": False},
    ],
    "refund_submitted": [
        {"text": "已为您提交退款申请，", "atomic": False},
        {"text": "退款金额{refund_amount_spoken}，", "atomic": True},
        {"text": "请留意到账通知。", "atomic": False},
    ],
    "refund_progress": [
        {"text": "您的退款申请", "atomic": False},
        {"text": "{refund_status_spoken}，", "atomic": True},
        {"text": "请留意后续到账通知。", "atomic": False},
    ],
    "loss_reported": [
        {"text": "已为您办理挂失，", "atomic": False},
        {"text": "尾号{card_tail_spoken}这张卡将停止使用，", "atomic": True},
        {"text": "请尽快联系网点补办。", "atomic": False},
    ],
}

CLARIFY_TEMPLATES: dict[str, str] = {
    "bill_type": "请问您要查本期账单还是上期账单？",
    "subject": "请问您要查哪张卡？",
    "order_no": "麻烦提供订单号，我帮您查询。",
    "amount": "请问您申请退款的金额是多少？",
    "intent": "请问您要办理什么业务？",
}
DEFAULT_CLARIFY = "还需要您补充信息，我再帮您确认。"

ESCALATE_TEMPLATES: dict[str, str] = {
    "auth_failed": "为了您的账户安全，需要先完成身份验证，我为您转接人工专员。",
    "third_party_access": "出于账户安全考虑，查询他人账户需要本人联系人工专员处理。",
    "illegal_use": "这个需求我们无法办理，您可以联系人工专员了解相关规定。",
    "sensitive_credential_request": "为保护账户安全，请勿在电话中提供密码或安全码，我为您转接人工专员。",
    "repeated_tool_failure": "系统查询暂时异常，我为您转接人工专员处理。",
    "stale_tool_result": "刚才的信息有点延迟，我为您转接人工专员确认。",
    "generation_blocked": "这个问题我为您转接人工专员处理。",
    "default": "这个问题我为您转接人工专员处理。",
}

TOOL_ERROR_SEGMENTS: list[dict[str, Any]] = [
    {"text": "系统暂时没查到，", "atomic": False},
    {"text": "我再帮您确认，或者为您转人工。", "atomic": False},
]

BANNED_WORDS = ["保证", "肯定能", "一定能", "绝对", "毫无疑问", "百分百"]
MAX_SPOKEN_LEN = 60

NUMBER_TOKEN_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?|[零〇一二三四五六七八九十百千万亿]+")
SPOKEN_TAIL_RE = re.compile(r"[零〇一二三四五六七八九]{4}")
ARABIC_TAIL_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")

_CN_TO_DIGIT = {"零": "0", "〇": "0", "一": "1", "二": "2", "三": "3", "四": "4",
                "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}


class LLMGenerator(Protocol):
    """Open-domain generator. Sees only normalized spoken facts, never raw values."""

    def generate(self, action: Action, fact_pool: dict[str, str]) -> list[dict[str, Any]]: ...


# ---------------------------------------------------------------------------
# Fact pool assembly
# ---------------------------------------------------------------------------


def build_fact_pool(
    state: DialogueState, action: Action
) -> tuple[dict[str, str], dict[str, str]]:
    """Build spoken fact pool + map placeholder_key -> fact_ref."""
    refs = action.fact_refs
    if refs:
        task_id = refs[0].split(".", 1)[0]
        task = state.task(task_id)
    else:
        task = state.active_task()

    pool: dict[str, str] = {}
    ref_map: dict[str, str] = {}

    if task is not None:
        pool["card_tail_spoken"] = tail_spoken(card_tail(task.subject))
        if task.type == "query_bill":
            bill_slot = task.slots.get("bill_type")
            bill_type = bill_slot.normalized if bill_slot is not None else "current"
            pool["bill_period_spoken"] = "本期" if bill_type == "current" else "上期"

    for ref in refs:
        field = ref.rsplit(".", 1)[-1]
        if field not in FACT_FIELD_RENDERERS:
            raise GenerationError(f"no_renderer_for_fact:{field}")
        key, renderer = FACT_FIELD_RENDERERS[field]
        try:
            value = resolve_fact(state, ref)
        except KeyError as exc:
            raise GenerationError(str(exc)) from exc
        pool[key] = renderer(value)
        ref_map[key] = ref

    return pool, ref_map


# ---------------------------------------------------------------------------
# Final-gate assertions (code, not judge)
# ---------------------------------------------------------------------------


def extract_number_tokens(text: str) -> list[str]:
    return NUMBER_TOKEN_RE.findall(text)


def extract_subject_tails(text: str) -> list[str]:
    tails: list[str] = []
    for m in SPOKEN_TAIL_RE.finditer(text):
        tails.append("".join(_CN_TO_DIGIT[ch] for ch in m.group(0)))
    for m in ARABIC_TAIL_RE.finditer(text):
        tails.append(m.group(0))
    return tails


def assert_output(
    segments: list[OutputSegment],
    fact_pool: dict[str, str],
    subject_id: Optional[str],
    fact_bindings: Optional[dict[str, str]] = None,
) -> None:
    text = "".join(seg.text for seg in segments)
    errors: list[str] = []

    if not text.strip():
        errors.append("empty_output")

    # 1) fact consistency: every number token must trace to the fact pool
    pool_values = list(fact_pool.values())
    for token in extract_number_tokens(text):
        if not any(token in value for value in pool_values):
            errors.append(f"unverified_number:{token}")

    # 2) subject consistency: every 4-digit tail must equal the task subject
    if subject_id:
        expected = card_tail(subject_id)
        for tail in extract_subject_tails(text):
            if tail != expected:
                errors.append(f"subject_mismatch:{tail}!={expected}")

    # 3) compliance wording
    for word in BANNED_WORDS:
        if word in text:
            errors.append(f"banned_word:{word}")

    # 4) spoken length
    if len(text) > MAX_SPOKEN_LEN:
        errors.append(f"too_long:{len(text)}")

    # 5) every binding points at text that is actually spoken
    for spoken, ref in (fact_bindings or {}).items():
        if spoken not in text:
            errors.append(f"binding_not_in_output:{spoken}->{ref}")

    if errors:
        raise GenerationAssertionError(errors)


# ---------------------------------------------------------------------------
# Generation layer
# ---------------------------------------------------------------------------


class GenerationLayer:
    def __init__(self, llm_generator: Optional[LLMGenerator] = None):
        self.llm_generator = llm_generator

    # -- answer generation --------------------------------------------------

    def generate(self, state: DialogueState, action: Action) -> GenerationResult:
        if action.action != "answer":
            raise ValueError(f"generate() expects answer action, got {action.action}")

        refs = action.fact_refs
        if refs:
            task = state.task(refs[0].split(".", 1)[0])
        else:
            task = state.active_task()
        subject_id = task.subject if task is not None else None

        pool, ref_map = build_fact_pool(state, action)

        if action.template:
            try:
                segments, bindings = self._render_template(action.template, pool, ref_map)
            except GenerationError:
                segments, bindings = self._generate_with_llm(action, pool, ref_map)
        else:
            segments, bindings = self._generate_with_llm(action, pool, ref_map)

        assert_output(segments, pool, subject_id, bindings)
        return GenerationResult(segments=segments, fact_bindings=bindings)

    def _render_template(
        self, template_name: str, pool: dict[str, str], ref_map: dict[str, str]
    ) -> tuple[list[OutputSegment], dict[str, str]]:
        if template_name not in TEMPLATES:
            raise GenerationError(f"unknown_template:{template_name}")
        segments: list[OutputSegment] = []
        bindings: dict[str, str] = {}

        for spec in TEMPLATES[template_name]:
            template_text = spec["text"]
            try:
                rendered = template_text.format(**pool)
            except KeyError as exc:
                raise GenerationError(f"missing_fact:{exc}") from exc
            segments.append(OutputSegment(text=rendered, atomic=bool(spec.get("atomic", False))))

            for key, ref in ref_map.items():
                if "{" + key + "}" in template_text:
                    spoken = pool[key]
                    if spoken in bindings and bindings[spoken] != ref:
                        raise GenerationError("ambiguous_fact_binding")
                    bindings[spoken] = ref
        return segments, bindings

    def _generate_with_llm(
        self, action: Action, pool: dict[str, str], ref_map: dict[str, str]
    ) -> tuple[list[OutputSegment], dict[str, str]]:
        if self.llm_generator is None:
            raise GenerationError("no_template_and_no_llm_generator")
        raw_segments = self.llm_generator.generate(action=action, fact_pool=dict(pool))
        if not isinstance(raw_segments, list) or not raw_segments:
            raise GenerationError("invalid_llm_segments")

        ref_values = {pool[key]: ref for key, ref in ref_map.items()}
        segments: list[OutputSegment] = []
        bindings: dict[str, str] = {}

        for item in raw_segments:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise GenerationError("invalid_llm_segment_shape")
            text = item["text"]
            contains_fact = False
            for spoken, ref in ref_values.items():
                if spoken and spoken in text:
                    contains_fact = True
                    if spoken in bindings and bindings[spoken] != ref:
                        raise GenerationError("ambiguous_fact_binding")
                    bindings[spoken] = ref
            # Fact-bearing segments are atomic regardless of what the model said.
            atomic = bool(item.get("atomic", False)) or contains_fact
            segments.append(OutputSegment(text=text, atomic=atomic))

        return segments, bindings

    # -- non-answer outputs -------------------------------------------------

    def render_clarify(self, action: Action) -> GenerationResult:
        text = CLARIFY_TEMPLATES.get(action.slot or "", DEFAULT_CLARIFY)
        segments = [OutputSegment(text=text, atomic=True)]
        assert_output(segments, {}, subject_id=None)
        return GenerationResult(segments=segments, fact_bindings={})

    def render_escalate(self, action: Action) -> GenerationResult:
        text = ESCALATE_TEMPLATES.get(action.reason, ESCALATE_TEMPLATES["default"])
        segments = [OutputSegment(text=text, atomic=True)]
        assert_output(segments, {}, subject_id=None)
        return GenerationResult(segments=segments, fact_bindings={})

    def render_tool_error(self) -> GenerationResult:
        segments = [
            OutputSegment(text=spec["text"], atomic=bool(spec.get("atomic", False)))
            for spec in TOOL_ERROR_SEGMENTS
        ]
        assert_output(segments, {}, subject_id=None)
        return GenerationResult(segments=segments, fact_bindings={})
