import json
import unittest
from unittest import mock

from dialog_brain import (
    Action,
    AuthInfo,
    DecisionLayer,
    DeepSeekAPIError,
    DeepSeekClient,
    DeepSeekConfig,
    DeepSeekGenerator,
    DeepSeekPlanner,
    DeepSeekUnderstander,
    DialogueState,
    GenerationAssertionError,
    GenerationLayer,
    Intent,
    SemanticFrame,
    Slot,
    Subject,
    ToolResult,
    UnderstandingLayer,
    apply,
    apply_tool_result,
)
from dialog_brain.llm import _RetryableError, _parse_json_object


def chat_response(content: str, finish_reason: str = "stop") -> dict:
    return {
        "id": "chatcmpl-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
    }


def make_config():
    return DeepSeekConfig(api_key="test-key", model="deepseek-flash", max_retries=1)


class DeepSeekClientTests(unittest.TestCase):
    def test_config_from_env(self):
        cfg = DeepSeekConfig.from_env({"DEEPSEEK_API_KEY": "sk-x"})
        self.assertEqual(cfg.api_key, "sk-x")
        self.assertEqual(cfg.base_url, "https://api.deepseek.com")
        self.assertEqual(cfg.model, "deepseek-flash")

        cfg2 = DeepSeekConfig.from_env(
            {
                "DEEPSEEK_API_KEY": "sk-x",
                "DEEPSEEK_BASE_URL": "https://example.test",
                "DEEPSEEK_MODEL": "deepseek-chat",
            }
        )
        self.assertEqual(cfg2.base_url, "https://example.test")
        self.assertEqual(cfg2.model, "deepseek-chat")

        with self.assertRaises(DeepSeekAPIError):
            DeepSeekConfig.from_env({})

    def test_request_payload_uses_json_mode_and_flash_model(self):
        captured = {}

        def transport(payload):
            captured.update(payload)
            return chat_response(json.dumps({"ok": True}))

        client = DeepSeekClient(make_config(), transport=transport)
        result = client.chat_json("system says json", "user")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(captured["model"], "deepseek-flash")
        self.assertEqual(captured["response_format"], {"type": "json_object"})
        self.assertEqual(captured["thinking"], {"type": "disabled"})
        self.assertFalse(captured["stream"])

    def test_retryable_error_is_retried(self):
        calls = {"n": 0}

        def transport(payload):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _RetryableError("HTTP 503")
            return chat_response('{"ok": true}')

        client = DeepSeekClient(make_config(), transport=transport)
        with mock.patch("dialog_brain.llm.time.sleep"):
            self.assertEqual(client.chat_json("json", "u"), {"ok": True})
        self.assertEqual(calls["n"], 2)

    def test_retry_exhausted_raises(self):
        def transport(payload):
            raise _RetryableError("HTTP 503")

        client = DeepSeekClient(make_config(), transport=transport)
        with mock.patch("dialog_brain.llm.time.sleep"):
            with self.assertRaises(DeepSeekAPIError):
                client.chat_json("json", "u")

    def test_truncated_output_rejected(self):
        client = DeepSeekClient(
            make_config(),
            transport=lambda payload: chat_response('{"a": 1', finish_reason="length"),
        )
        with self.assertRaises(DeepSeekAPIError) as ctx:
            client.chat_json("json", "u")
        self.assertIn("truncated", str(ctx.exception))

    def test_empty_content_rejected(self):
        client = DeepSeekClient(
            make_config(), transport=lambda payload: chat_response("   ")
        )
        with self.assertRaises(DeepSeekAPIError):
            client.chat_json("json", "u")

    def test_parse_json_strips_code_fences(self):
        parsed = _parse_json_object('```json\n{"a": 1}\n```')
        self.assertEqual(parsed, {"a": 1})


class DeepSeekAdapterTests(unittest.TestCase):
    def test_understander_anchors_span_and_pipeline_accepts(self):
        text = "帮我看看尾号五六七八那张卡还欠着多少钱吧"
        # Model gives a wrong span [0,2]; adapter should anchor raw "五六七八" in text.
        model_output = {
            "intent": {"name": "query_bill", "confidence": 0.91},
            "slots": [
                {
                    "name": "card_no",
                    "raw": "五六七八",
                    "normalized": "5678",
                    "span": [0, 2],
                    "confidence": 0.98,
                }
            ],
        }
        client = DeepSeekClient(
            make_config(),
            transport=lambda payload: chat_response(json.dumps(model_output, ensure_ascii=False)),
        )
        nlu = UnderstandingLayer(llm=DeepSeekUnderstander(client))
        frame = nlu.understand(text, {"active_subject": None}, "t1")
        self.assertEqual(frame.intent.name, "query_bill")
        self.assertEqual(frame.intent.source, "llm")
        slot = frame.slot("card_no")
        self.assertIsNotNone(slot)
        self.assertEqual(frame.raw_text[slot.span[0]:slot.span[1]], "五六七八")
        self.assertEqual(frame.subject.id, "CARD_5678")

    def test_understander_drops_hallucinated_raw_not_in_text(self):
        text = "帮我看看那个卡还欠着多少钱吧"
        model_output = {
            "intent": {"name": "query_bill", "confidence": 0.9},
            "slots": [
                {
                    "name": "card_no",
                    "raw": "5678",
                    "normalized": "5678",
                    "span": [0, 4],
                    "confidence": 0.99,
                }
            ],
        }
        client = DeepSeekClient(
            make_config(),
            transport=lambda payload: chat_response(json.dumps(model_output)),
        )
        nlu = UnderstandingLayer(llm=DeepSeekUnderstander(client))
        frame = nlu.understand(text, {"active_subject": None}, "t1")
        self.assertIsNone(frame.slot("card_no"))
        self.assertIsNone(frame.subject)
        self.assertIn(
            {"type": "dropped_hallucinated_slot", "slot": "card_no"}, frame.ambiguity
        )

    def test_understander_coerces_unknown_intent(self):
        client = DeepSeekClient(
            make_config(),
            transport=lambda payload: chat_response(
                '{"intent": {"name": "hack_system", "confidence": 0.99}, "slots": []}'
            ),
        )
        raw = DeepSeekUnderstander(client).extract("你好", {})
        self.assertEqual(raw["intent"]["name"], "unknown")
        self.assertEqual(raw["intent"]["confidence"], 0.0)

    def test_nlu_fails_closed_when_llm_unavailable(self):
        class BrokenLLM:
            def extract(self, text, summary):
                raise DeepSeekAPIError("network down")

        nlu = UnderstandingLayer(llm=BrokenLLM())
        frame = nlu.understand("帮我看看那个卡还欠着多少钱吧", {}, "t1")
        self.assertEqual(frame.intent.name, "unknown")
        self.assertIn({"type": "llm_unavailable"}, frame.ambiguity)

    def test_planner_adapter_slow_path_choice(self):
        client = DeepSeekClient(
            make_config(),
            transport=lambda payload: chat_response(
                '{"action": "call_tool", "tool": "apply_refund"}'
            ),
        )
        state = DialogueState(
            session_id="s", auth=AuthInfo(level="L2", verified_at="2026-01-01")
        )
        frame = SemanticFrame(
            turn_id="t1",
            intent=Intent("apply_refund", 0.92),
            slots=[
                Slot("card_no", "五六七八", "5678", (0, 4)),
                Slot("order_no", "A123456", "A123456", (5, 12)),
                Slot("amount", "300", "30000", (13, 16)),
            ],
            subject=Subject("card", "CARD_5678", "explicit"),
            references=[],
            sentiment={"label": "neutral", "intensity": 0.0},
            ambiguity=[],
            asr={"confidence": 1.0, "repaired": []},
            raw_text="尾号五六七八订单号A123456三百元",
        )
        state, _ = apply(state, frame)
        decision = DecisionLayer(llm_planner=DeepSeekPlanner(client))
        action = decision.decide(state, frame, "申请退款")
        self.assertEqual(action.action, "call_tool")
        self.assertEqual(action.tool, "apply_refund")
        self.assertEqual(action.reason, "slow_path_llm")

    def test_generator_adapter_output_is_asserted(self):
        good = {
            "segments": [
                {"text": "尾号五六七八这张卡，", "atomic": False},
                {"text": "本期应还一千一百五十元整，", "atomic": True},
            ]
        }
        client = DeepSeekClient(
            make_config(),
            transport=lambda payload: chat_response(json.dumps(good, ensure_ascii=False)),
        )
        state = DialogueState(
            session_id="s", auth=AuthInfo(level="L1", verified_at="2026-01-01")
        )
        frame = SemanticFrame(
            turn_id="t1",
            intent=Intent("query_bill", 0.94),
            slots=[Slot("card_no", "五六七八", "5678", (0, 4))],
            subject=Subject("card", "CARD_5678", "explicit"),
            references=[],
            sentiment={"label": "neutral", "intensity": 0.0},
            ambiguity=[],
            asr={"confidence": 1.0, "repaired": []},
            raw_text="尾号五六七八",
        )
        state, _ = apply(state, frame)
        state, _ = apply_tool_result(
            state,
            ToolResult(
                "t1",
                state.version,
                "query_bill",
                {"bill_amount": 115000, "due_date": "2025-12-25"},
            ),
        )
        action = Action(
            action="answer",
            fact_refs=["t1.result.bill_amount", "t1.result.due_date"],
            template=None,
        )
        result = GenerationLayer(llm_generator=DeepSeekGenerator(client)).generate(
            state, action
        )
        self.assertEqual(
            result.fact_bindings, {"一千一百五十元整": "t1.result.bill_amount"}
        )
        self.assertTrue(result.segments[1].atomic)

    def test_generator_fabricated_number_is_rejected(self):
        bad = {"segments": [{"text": "本期应还一千二百元整。", "atomic": True}]}
        client = DeepSeekClient(
            make_config(),
            transport=lambda payload: chat_response(json.dumps(bad, ensure_ascii=False)),
        )
        state = DialogueState(
            session_id="s", auth=AuthInfo(level="L1", verified_at="2026-01-01")
        )
        frame = SemanticFrame(
            turn_id="t1",
            intent=Intent("query_bill", 0.94),
            slots=[Slot("card_no", "五六七八", "5678", (0, 4))],
            subject=Subject("card", "CARD_5678", "explicit"),
            references=[],
            sentiment={"label": "neutral", "intensity": 0.0},
            ambiguity=[],
            asr={"confidence": 1.0, "repaired": []},
            raw_text="尾号五六七八",
        )
        state, _ = apply(state, frame)
        state, _ = apply_tool_result(
            state,
            ToolResult("t1", state.version, "query_bill", {"bill_amount": 115000}),
        )
        action = Action(action="answer", fact_refs=["t1.result.bill_amount"], template=None)
        with self.assertRaises(GenerationAssertionError):
            GenerationLayer(llm_generator=DeepSeekGenerator(client)).generate(state, action)


if __name__ == "__main__":
    unittest.main()
