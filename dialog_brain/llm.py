"""Real LLM adapters backed by the DeepSeek OpenAI-compatible API.

Model default: ``deepseek-flash`` (per DeepSeek API docs).
Environment:
    DEEPSEEK_API_KEY   (required)
    DEEPSEEK_BASE_URL  (optional, default https://api.deepseek.com)
    DEEPSEEK_MODEL     (optional, default deepseek-flash)

Design constraints kept from the four-layer contract:
  * Constrained output: ``response_format={"type": "json_object"}`` +
    an explicit JSON schema in the prompt. DeepSeek's JSON mode requires the
    word "json" in the prompt. Output is STILL validated in code (nlu spans,
    planner candidate matching, generation assertions).
  * Understanding adapter: the model is asked not to invent slots; slot spans
    are deterministically anchored to the utterance text (a raw that does not
    occur in the utterance gets an invalid span and is dropped by layer ①).
  * Decision adapter: may only pick one of the enumerated candidates.
  * Generation adapter: sees only normalized spoken fact fields, never raw
    numbers, and its output passes through layer ④'s code assertions.
  * No text generation is trusted blindly; failures are fail-closed upstream.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .contracts import Action, KNOWN_SLOTS, VALID_INTENTS
from .decision import DecisionLayer
from .generation import GenerationLayer
from .nlu import UnderstandingLayer


class DeepSeekAPIError(RuntimeError):
    pass


@dataclass
class DeepSeekConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    timeout_s: float = 20.0
    max_retries: int = 1
    temperature: float = 0.0
    max_tokens: int = 512

    @classmethod
    def from_env(cls, env: Optional[dict[str, str]] = None) -> "DeepSeekConfig":
        env = os.environ if env is None else env
        api_key = env.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise DeepSeekAPIError(
                "DEEPSEEK_API_KEY is not set in the environment"
            )
        base_url = (
            env.get("DEEPSEEK_BASE_URL")
            or env.get("DEEPSEEK_API_BASE")
            or "https://api.deepseek.com"
        ).strip()
        model = env.get("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
        timeout_s = float(env.get("DEEPSEEK_TIMEOUT_S", "20") or 20)
        return cls(api_key=api_key, base_url=base_url, model=model, timeout_s=timeout_s)


class _RetryableError(Exception):
    pass


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        # tolerate ```json ... ``` fences even though json_object mode should not emit them
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise DeepSeekAPIError("model_output_not_json")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise DeepSeekAPIError(f"model_output_invalid_json:{exc}") from exc
    if not isinstance(parsed, dict):
        raise DeepSeekAPIError("model_output_not_json_object")
    return parsed


class DeepSeekClient:
    """Minimal stdlib client for DeepSeek /chat/completions (JSON mode)."""

    def __init__(
        self,
        config: DeepSeekConfig,
        transport: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
    ):
        self.config = config
        # transport is injectable for tests: payload -> response JSON dict
        self._transport = transport

    # -- public API ---------------------------------------------------------

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "stream": False,
        }

        last_error: Optional[str] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                data = self._call(payload)
                return self._extract_json(data)
            except _RetryableError as exc:
                last_error = str(exc)
                if attempt < self.config.max_retries:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                break
        raise DeepSeekAPIError(f"deepseek request failed: {last_error or 'unknown_error'}")

    # -- internals ----------------------------------------------------------

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            try:
                return self._transport(payload)
            except _RetryableError:
                raise
            except Exception as exc:
                raise DeepSeekAPIError(f"transport_error:{exc}") from exc

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                detail = ""
            if exc.code in (408, 409, 429, 500, 502, 503, 504):
                raise _RetryableError(f"HTTP {exc.code}: {detail}") from exc
            raise DeepSeekAPIError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise _RetryableError(f"network_error:{exc}") from exc
        except json.JSONDecodeError as exc:
            raise DeepSeekAPIError("api_response_not_json") from exc

    def _extract_json(self, data: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise DeepSeekAPIError("api_response_not_object")
        if "error" in data and data.get("error"):
            raise DeepSeekAPIError(f"api_error:{str(data['error'])[:200]}")
        choices = data.get("choices") or []
        if not choices:
            raise DeepSeekAPIError("api_response_no_choices")
        choice = choices[0] or {}
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            raise DeepSeekAPIError("model_output_truncated:finish_reason=length")
        content = ((choice.get("message") or {}).get("content")) or ""
        if not content.strip():
            # DeepSeek JSON mode replaces non-JSON output with spaces
            raise DeepSeekAPIError("model_output_empty")
        return _parse_json_object(content)


# ---------------------------------------------------------------------------
# Layer ① adapter: LLM understander
# ---------------------------------------------------------------------------

UNDERSTAND_SYSTEM_PROMPT = f"""你是金融客服对话理解模块。你只做“听懂”，不做任何决定。
把用户本轮口语转换成 json 语义帧，只输出一个 json 对象，不要输出解释文字。

json 结构：
{{
  "intent": {{"name": "query_bill|query_limit|report_loss|query_refund_progress|apply_refund|resume_task|unknown 之一", "confidence": 0.0到1.0}},
  "slots": [
    {{"name": "card_no|bill_type|order_no|amount 之一",
      "raw": "用户原话中的精确连续子串",
      "normalized": "归一化值",
      "span": [start, end],
      "confidence": 0.0到1.0}}
  ]
}}

规则：
1. slots 中的 raw 必须是 utterance 中逐字出现的连续子串，不得改写、不得同音替换。
2. span 是 raw 在 utterance 中的字符下标，从 0 开始，左闭右开 [start, end)。
3. 用户没有说到的槽位绝不编造；没有槽位时 slots 返回空数组。
4. normalized 规范：card_no 是 4 位数字字符串；bill_type 是 current 或 previous；order_no 是用户说的大写字母数字；amount 是金额“分”（整数，1元=100分）的字符串。
5. “那张卡”等指代词不要放进 slots；如果无法判断意图，intent.name 用 "unknown" 且 confidence 设低。
6. 只输出 json，不要输出 markdown 代码块。

示例输入：{{"utterance": "哦对了，尾号五六七八那张卡要还多少？", "state_summary": {{}}}}
示例输出 json：
{{"intent": {{"name": "query_bill", "confidence": 0.92}}, "slots": [{{"name": "card_no", "raw": "五六七八", "normalized": "5678", "span": [6, 10], "confidence": 0.98}}]}}
"""


class DeepSeekUnderstander:
    """Layer ① L3 adapter. Output is validated by UnderstandingLayer (spans, schema)."""

    def __init__(self, client: DeepSeekClient):
        self.client = client

    def extract(self, text: str, state_summary: dict[str, Any]) -> dict[str, Any]:
        user_prompt = json.dumps(
            {"utterance": text, "state_summary": state_summary},
            ensure_ascii=False,
        )
        raw = self.client.chat_json(UNDERSTAND_SYSTEM_PROMPT, user_prompt, max_tokens=512)
        return self._anchor_spans(raw, text)

    @staticmethod
    def _anchor_spans(raw: dict[str, Any], text: str) -> dict[str, Any]:
        """Deterministically anchor each slot's span to the utterance text.

        LLMs are unreliable at character offsets. If the model's span doesn't
        slice back to raw, we look up raw in the utterance; if raw does not
        occur (or is ambiguous), we leave an invalid span so layer ① drops it.
        This keeps the anti-hallucination guarantee while avoiding false drops
        caused purely by offset arithmetic.
        """
        slots = raw.get("slots")
        if not isinstance(slots, list):
            return raw
        normalized_slots: list[Any] = []
        for item in slots:
            if not isinstance(item, dict):
                normalized_slots.append(item)
                continue
            slot = dict(item)
            slot_name = slot.get("name")
            raw_value = slot.get("raw")
            if slot_name not in KNOWN_SLOTS or not isinstance(raw_value, str) or not raw_value:
                normalized_slots.append(slot)
                continue
            span = slot.get("span")
            valid = False
            if isinstance(span, (list, tuple)) and len(span) == 2:
                try:
                    start, end = int(span[0]), int(span[1])
                    valid = 0 <= start < end <= len(text) and text[start:end] == raw_value
                except (TypeError, ValueError):
                    valid = False
            if not valid:
                idx = text.find(raw_value)
                if idx >= 0 and text.find(raw_value, idx + 1) == -1:
                    slot["span"] = [idx, idx + len(raw_value)]
                else:
                    slot["span"] = [0, 0]  # invalid -> dropped by layer ①
            normalized_slots.append(slot)
        out = dict(raw)
        out["slots"] = normalized_slots
        intent = out.get("intent")
        if isinstance(intent, dict):
            intent = dict(intent)
            if intent.get("name") not in VALID_INTENTS:
                intent["name"] = "unknown"
                intent["confidence"] = 0.0
            out["intent"] = intent
        return out


# ---------------------------------------------------------------------------
# Layer ③ adapter: slow-path planner
# ---------------------------------------------------------------------------

PLANNER_SYSTEM_PROMPT = """你是金融客服对话决策模块。根据对话状态摘要与候选动作列表，选择且仅选择其中一个候选动作。
只输出一个 json 对象，不要输出解释文字。
json 格式：
{"action": "候选列表中的 action"}
若选中的是 call_tool，可附带 {"tool": "候选中的 tool"}；若选中的是 clarify，可附带 {"slot": "候选中的 slot"}。
禁止创造候选列表之外的动作、工具或参数；禁止输出自然语言话术。
"""


class DeepSeekPlanner:
    """Layer ③ slow-path planner. DecisionLayer validates against enumerated candidates."""

    def __init__(self, client: DeepSeekClient):
        self.client = client

    def choose(
        self, summary: dict[str, Any], candidates: list[dict[str, Any]]
    ) -> dict[str, Any]:
        user_prompt = json.dumps(
            {"state_summary": summary, "candidates": candidates},
            ensure_ascii=False,
        )
        return self.client.chat_json(PLANNER_SYSTEM_PROMPT, user_prompt, max_tokens=128)


# ---------------------------------------------------------------------------
# Layer ④ adapter: open-domain generator
# ---------------------------------------------------------------------------

GENERATOR_SYSTEM_PROMPT = """你是金融客服语音播报生成模块。你只负责“怎么说”，不负责“说什么”。
只能使用 fact_pool 中给出的口语化事实字段，绝对不能编造、改写或计算任何数字、金额、日期、卡号尾号。
只输出一个 json 对象，不要输出解释文字。
json 格式：
{"segments": [{"text": "分句口语文本", "atomic": true}]}
要求：
1. 口语中必须出现 fact_pool 里提供的事实值（如金额、日期、尾号），且与原文逐字一致。
2. 包含金额、日期、额度、卡号尾号的分句必须 atomic=true（不可被用户打断截断）；其他分句可为 false。
3. 使用简体中文口语，不出现阿拉伯数字；不使用“保证、肯定能、一定能、绝对、毫无疑问、百分百”等承诺性词语。
4. 所有 text 拼接后的总长度不超过 60 个汉字。
5. 信息不足以回答时，输出 {"segments": [{"text": "这个问题我为您转接人工专员处理。", "atomic": true}]}。
"""


class DeepSeekGenerator:
    """Layer ④ LLM fallback. Sees only normalized spoken facts; assertions still gate output."""

    def __init__(self, client: DeepSeekClient):
        self.client = client

    def generate(self, action: Action, fact_pool: dict[str, str]) -> list[dict[str, Any]]:
        user_prompt = json.dumps(
            {
                "fact_pool": fact_pool,
                "action": {
                    "template": action.template,
                    "fact_refs": list(action.fact_refs),
                },
            },
            ensure_ascii=False,
        )
        raw = self.client.chat_json(GENERATOR_SYSTEM_PROMPT, user_prompt, max_tokens=256)
        segments = raw.get("segments")
        if not isinstance(segments, list):
            raise DeepSeekAPIError("generator_output_missing_segments")
        return segments


# ---------------------------------------------------------------------------
# Wiring helper
# ---------------------------------------------------------------------------


def build_deepseek_components(
    config: Optional[DeepSeekConfig] = None,
    transport: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
) -> tuple[DeepSeekClient, UnderstandingLayer, DecisionLayer, GenerationLayer]:
    """Build layers ①/③/④ wired to DeepSeek adapters (layer ② is unchanged)."""
    cfg = config or DeepSeekConfig.from_env()
    client = DeepSeekClient(cfg, transport=transport)
    nlu = UnderstandingLayer(llm=DeepSeekUnderstander(client))
    decision = DecisionLayer(llm_planner=DeepSeekPlanner(client))
    generation = GenerationLayer(llm_generator=DeepSeekGenerator(client))
    return client, nlu, decision, generation
