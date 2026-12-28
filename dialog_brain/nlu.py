"""Layer ①: understanding — spill natural language into a SemanticFrame.

Three tiers by cost/generalization:
  L1 rules/dictionaries : card numbers, amounts, dates, order ids   (< 5ms)
  L2 small model        : high-frequency intent classification
  L3 LLM                : multi-intent, coreference, fuzzy slots
                          (MUST use constrained decoding in production:
                           JSON schema / grammar; output is validated anyway)

Hard rule against slot hallucination: every slot's `span` must slice the
ASR-repaired utterance back to `raw`; otherwise the slot is dropped (code
check, not a prompt reminder).
"""

from __future__ import annotations

import re
from typing import Any, Optional, Protocol

from .contracts import (
    INTENT_ACCEPT_THRESHOLD,
    INTENT_REQUIRED_SLOTS,
    KNOWN_SLOTS,
    VALID_INTENTS,
    Intent,
    Reference,
    SemanticFrame,
    Slot,
    Subject,
)

# ---------------------------------------------------------------------------
# ASR repair (all repairs are length-preserving so spans stay valid)
# ---------------------------------------------------------------------------

ASR_WORD_REPAIRS: list[tuple[str, str]] = [
    ("帳單", "账单"),
    ("賬單", "账单"),
    ("帐单", "账单"),
    ("還款", "还款"),
    ("額度", "额度"),
    ("訂單", "订单"),
    ("掛失", "挂失"),
]

_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def repair_asr(text: str) -> tuple[str, list[str]]:
    repaired = text
    changes: list[str] = []
    for src, dst in ASR_WORD_REPAIRS:
        count = repaired.count(src)
        if count:
            repaired = repaired.replace(src, dst)
            changes.extend([f"{src}→{dst}"] * count)
    normalized_digits = repaired.translate(_FULLWIDTH_DIGITS)
    if normalized_digits != repaired:
        changes.append("全角数字→半角数字")
        repaired = normalized_digits
    return repaired, changes


# ---------------------------------------------------------------------------
# L1 rules
# ---------------------------------------------------------------------------

CN_DIGIT_MAP = {
    "零": "0",
    "〇": "0",
    "一": "1",
    "二": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
}

CARD_RE = re.compile(r"(?:尾号|后四位|卡号(?:是|为)?)\s*([零〇一二三四五六七八九0-9]{4})(?![0-9零〇一二三四五六七八九])")
BILL_TYPE_RE = re.compile(r"(本期|这期|这个月|本月|上期|上个月|上月)")
ORDER_NO_RE = re.compile(r"(?:订单号?|单号)\s*(?:是|为)?\s*([A-Za-z0-9]{6,})")
AMOUNT_RE = re.compile(r"([0-9]+(?:\.[0-9]{1,2})?)\s*(?:元|块)")

# Ordered: more specific intents first.
INTENT_RULES: list[tuple[str, list[str], float]] = [
    ("resume_task", [r"回到刚才", r"先不说这个", r"还是刚才"], 0.85),
    ("query_refund_progress", [r"退款(?:进度|到哪|什么时候到|到账了吗)"], 0.92),
    ("apply_refund", [r"申请退款", r"我要退款", r"帮我退款"], 0.92),
    ("query_bill", [r"账单", r"要还多少", r"还多少", r"应还", r"欠多少", r"欠了多少钱"], 0.94),
    ("report_loss", [r"挂失", r"丢了", r"找不到了"], 0.93),
    ("query_limit", [r"额度", r"能刷多少", r"可用额度"], 0.92),
]

REF_TOKENS = ["那张卡", "那张", "还是那笔", "那笔", "这卡", "它"]
REF_RE = re.compile("|".join(re.escape(t) for t in REF_TOKENS))

NEG_WORDS = ["怎么又", "烦", "投诉", "气死", "骗", "垃圾", "什么破"]


def cn_digits_to_arabic(text: str) -> str:
    return "".join(CN_DIGIT_MAP.get(ch, ch) for ch in text)


def _yuan_to_fen(raw: str) -> Optional[int]:
    try:
        if "." in raw:
            whole, frac = raw.split(".", 1)
            frac = (frac + "00")[:2]
        else:
            whole, frac = raw, "00"
        return int(whole) * 100 + int(frac)
    except ValueError:
        return None


def _normalize_slot_value(name: str, raw: str) -> Optional[str]:
    raw = raw.strip()
    if not raw:
        return None
    if name == "card_no":
        digits = cn_digits_to_arabic(raw)
        if len(digits) == 4 and digits.isdigit():
            return digits
        return None
    if name == "bill_type":
        if raw in {"current", "previous"}:
            return raw
        if any(w in raw for w in ("本期", "这期", "这个月", "本月")):
            return "current"
        if any(w in raw for w in ("上期", "上个月", "上月")):
            return "previous"
        return None
    if name == "order_no":
        if re.fullmatch(r"[A-Za-z0-9]{4,}", raw):
            return raw.upper()
        return None
    if name == "amount":
        m = re.fullmatch(r"([0-9]+(?:\.[0-9]{1,2})?)\s*(?:元|块)?", raw)
        if not m:
            return None
        fen = _yuan_to_fen(m.group(1))
        return str(fen) if fen is not None else None
    return None


# ---------------------------------------------------------------------------
# Pluggable L2 / L3 interfaces
# ---------------------------------------------------------------------------


class SmallModelClassifier(Protocol):
    """L2: fined-tuned small classifier / embedding + head. Returns (intent, confidence)."""

    def classify(self, text: str) -> tuple[str, float]: ...


class LLMUnderstander(Protocol):
    """L3: structured extractor.

    In production this call MUST use constrained decoding (JSON schema /
    grammar). Return shape follows the SemanticFrame JSON contract:
        {"intent": {"name": ..., "confidence": ...},
         "slots": [{"name","raw","normalized","span","confidence"}, ...]}
    Output is still validated in code below.
    """

    def extract(self, text: str, state_summary: dict[str, Any]) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Understanding layer
# ---------------------------------------------------------------------------


class UnderstandingLayer:
    def __init__(
        self,
        small_model: Optional[SmallModelClassifier] = None,
        llm: Optional[LLMUnderstander] = None,
        asr_confidence: float = 1.0,
    ):
        self.small_model = small_model
        self.llm = llm
        self.asr_confidence = asr_confidence

    # -- public API ---------------------------------------------------------

    def understand(
        self,
        text: str,
        summary: dict[str, Any],
        turn_id: str,
        asr_confidence: Optional[float] = None,
    ) -> SemanticFrame:
        repaired, repairs = repair_asr(text)
        ambiguity: list[dict[str, Any]] = []

        # L1 slots + intent
        slots = self._extract_rule_slots(repaired)
        intent_name, intent_conf, source = self._rule_intent(repaired)

        # L2 small model when rules miss
        if intent_name is None and self.small_model is not None:
            try:
                l2_name, l2_conf = self.small_model.classify(repaired)
                if l2_name in VALID_INTENTS:
                    intent_name, intent_conf, source = l2_name, float(l2_conf), "small_model"
            except Exception:
                pass

        # L3 LLM when still missing (constrained decoding assumed)
        if intent_name is None and self.llm is not None:
            try:
                raw = self.llm.extract(repaired, summary)
            except Exception:
                # Fail closed: an unavailable LLM does not break the turn.
                ambiguity.append({"type": "llm_unavailable"})
                raw = None
            if raw is not None:
                l3_name, l3_conf = self._ingest_llm(raw, repaired, slots, ambiguity)
                if l3_name is not None:
                    intent_name, intent_conf, source = l3_name, l3_conf, "llm"

        if intent_name is None:
            intent_name, intent_conf, source = "unknown", 0.0, "none"

        intent = Intent(name=intent_name, confidence=intent_conf, source=source)

        # Reference resolution reads state summary (not full state).
        # An explicit subject ("尾号五六七八那张卡") overrides "那张" — do not
        # mis-resolve the trailing demonstrative to the previously active card.
        has_explicit_subject = any(s.name == "card_no" for s in slots)
        if has_explicit_subject:
            references: list[Reference] = []
        else:
            references = self._resolve_references(repaired, summary, ambiguity)

        # Subject is derived deterministically from validated slots / state
        subject = self._derive_subject(slots, references, summary, intent_name)

        # Explicitly declare what we did not understand
        if intent.name != "unknown":
            threshold = INTENT_ACCEPT_THRESHOLD.get(intent.name, 0.6)
            if intent.confidence < threshold:
                ambiguity.append(
                    {
                        "type": "low_confidence",
                        "intent": intent.name,
                        "confidence": intent.confidence,
                        "threshold": threshold,
                    }
                )
            for required in INTENT_REQUIRED_SLOTS.get(intent.name, []):
                if required == "subject":
                    if subject is None:
                        ambiguity.append({"type": "missing_slot", "slot": "subject"})
                elif required not in {s.name for s in slots}:
                    ambiguity.append({"type": "missing_slot", "slot": required})
        elif not slots:
            ambiguity.append({"type": "low_confidence", "intent": "unknown", "confidence": 0.0})

        sentiment = self._sentiment(repaired)
        confidence = self.asr_confidence if asr_confidence is None else float(asr_confidence)
        confidence = max(0.0, min(1.0, confidence))
        return SemanticFrame(
            turn_id=turn_id,
            intent=intent,
            slots=slots,
            subject=subject,
            references=references,
            sentiment=sentiment,
            ambiguity=ambiguity,
            asr={"confidence": confidence, "repaired": repairs},
            raw_text=repaired,
        )

    # -- L1 extraction ------------------------------------------------------

    def _rule_intent(self, text: str) -> tuple[Optional[str], float, str]:
        for name, patterns, confidence in INTENT_RULES:
            for pattern in patterns:
                if re.search(pattern, text):
                    return name, confidence, "rule"
        return None, 0.0, "none"

    def _extract_rule_slots(self, text: str) -> list[Slot]:
        slots: list[Slot] = []

        m = CARD_RE.search(text)
        if m:
            raw = m.group(1)
            normalized = cn_digits_to_arabic(raw)
            if len(normalized) == 4 and normalized.isdigit():
                slots.append(
                    Slot("card_no", raw, normalized, m.span(1), source="rule", confidence=0.99)
                )

        m = BILL_TYPE_RE.search(text)
        if m:
            raw = m.group(1)
            normalized = _normalize_slot_value("bill_type", raw)
            if normalized:
                slots.append(
                    Slot("bill_type", raw, normalized, m.span(1), source="rule", confidence=0.98)
                )

        m = ORDER_NO_RE.search(text)
        if m:
            raw = m.group(1)
            normalized = _normalize_slot_value("order_no", raw)
            if normalized:
                slots.append(
                    Slot("order_no", raw, normalized, m.span(1), source="rule", confidence=0.97)
                )

        m = AMOUNT_RE.search(text)
        if m:
            raw = m.group(1)
            normalized = _normalize_slot_value("amount", raw)
            if normalized is not None:
                slots.append(
                    Slot("amount", raw, normalized, m.span(1), source="rule", confidence=0.98)
                )

        return slots

    # -- L3 ingestion with anti-hallucination validation --------------------

    def _ingest_llm(
        self,
        raw: Any,
        text: str,
        slots: list[Slot],
        ambiguity: list[dict[str, Any]],
    ) -> tuple[Optional[str], float]:
        if not isinstance(raw, dict):
            ambiguity.append({"type": "llm_output_invalid"})
            return None, 0.0

        intent_obj = raw.get("intent") or {}
        name = intent_obj.get("name")
        try:
            confidence = float(intent_obj.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        if name not in VALID_INTENTS:
            name = "unknown"
            confidence = 0.0

        existing = {s.name for s in slots}
        for item in raw.get("slots") or []:
            slot = self._validate_llm_slot(item, text)
            if slot is None:
                ambiguity.append(
                    {
                        "type": "dropped_hallucinated_slot",
                        "slot": item.get("name") if isinstance(item, dict) else None,
                    }
                )
                continue
            if slot.name in existing:
                continue  # L1 rule result wins
            slots.append(slot)
            existing.add(slot.name)
        return name, confidence

    def _validate_llm_slot(self, item: Any, text: str) -> Optional[Slot]:
        """Drop any slot whose span does not point at its own raw text."""
        if not isinstance(item, dict):
            return None
        name = item.get("name")
        if name not in KNOWN_SLOTS:
            return None
        raw = item.get("raw")
        span = item.get("span")
        if not isinstance(raw, str) or not raw:
            return None
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            return None
        try:
            start, end = int(span[0]), int(span[1])
        except (TypeError, ValueError):
            return None
        if not (0 <= start < end <= len(text)):
            return None
        if text[start:end] != raw:
            return None
        normalized = _normalize_slot_value(name, raw)
        if normalized is None:
            return None
        try:
            confidence = float(item.get("confidence", 0.8))
        except (TypeError, ValueError):
            confidence = 0.8
        return Slot(name, raw, normalized, (start, end), source="llm", confidence=max(0.0, min(1.0, confidence)))

    # -- reference / subject / sentiment ------------------------------------

    def _resolve_references(
        self,
        text: str,
        summary: dict[str, Any],
        ambiguity: list[dict[str, Any]],
    ) -> list[Reference]:
        references: list[Reference] = []
        active_subject = summary.get("active_subject")
        suspended = summary.get("suspended_tasks") or []
        for m in REF_RE.finditer(text):
            token = m.group(0)
            if active_subject:
                references.append(Reference(token=token, resolved_to=active_subject, source="state.active_task"))
            elif suspended:
                last = suspended[-1]
                references.append(
                    Reference(
                        token=token,
                        resolved_to=last["subject"],
                        source=f"state.task_{last['task_id']}",
                    )
                )
            else:
                ambiguity.append({"type": "unresolved_reference", "token": token})
        return references

    def _derive_subject(
        self,
        slots: list[Slot],
        references: list[Reference],
        summary: dict[str, Any],
        intent_name: str,
    ) -> Optional[Subject]:
        if intent_name == "resume_task":
            return None
        card = next((s for s in slots if s.name == "card_no"), None)
        if card is not None:
            return Subject(type="card", id=f"CARD_{card.normalized}", evidence="explicit")
        if references:
            return Subject(type="card", id=references[0].resolved_to, evidence="state")
        active_subject = summary.get("active_subject")
        if active_subject:
            return Subject(type="card", id=active_subject, evidence="state")
        return None

    def _sentiment(self, text: str) -> dict[str, Any]:
        negative = any(word in text for word in NEG_WORDS)
        return {"label": "negative" if negative else "neutral", "intensity": 0.7 if negative else 0.0}
