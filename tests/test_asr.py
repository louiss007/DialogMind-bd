import unittest

from dialog_brain import (
    ASRResult,
    DecisionLayer,
    GenerationLayer,
    MockASR,
    MockTools,
    Orchestrator,
    UnderstandingLayer,
)


def build_orchestrator(auth="L1", asr_confidence=0.91, tools=None):
    return Orchestrator(
        tools=tools or MockTools(),
        nlu=UnderstandingLayer(asr_confidence=asr_confidence),
        decision=DecisionLayer(),
        generation=GenerationLayer(),
        auth_level=auth,
    )


class ASRContractTests(unittest.TestCase):
    def test_confidence_is_clamped(self):
        self.assertEqual(ASRResult("x", confidence=1.5).confidence, 1.0)
        self.assertEqual(ASRResult("x", confidence=-0.2).confidence, 0.0)

    def test_round_trip_dict(self):
        result = ASRResult(
            text="尾号五六七八",
            confidence=0.87,
            is_final=True,
            turn_id="u1",
            session_id="s1",
            timestamps=[{"word": "尾号", "start": 0.0, "end": 0.2}],
        )
        self.assertEqual(ASRResult.from_dict(result.to_dict()), result)

    def test_new_parameters_have_defaults(self):
        result = ASRResult("hello")
        self.assertTrue(result.is_final)
        self.assertEqual(result.confidence, 1.0)
        self.assertEqual(result.provider, "mock")


class MockASRTests(unittest.TestCase):
    def test_from_utterances_emits_partial_then_final(self):
        mock = MockASR.from_utterances(["尾号五六七八", "本期账单"], emit_partial=True)
        mock.start("s1")
        first = mock.push_audio(b"a")
        self.assertEqual(len(first), 1)
        self.assertFalse(first[0].is_final)
        self.assertEqual(first[0].session_id, "s1")
        remaining = mock.finish_stream()
        self.assertEqual([r.is_final for r in remaining], [True, False, True])
        self.assertEqual(remaining[-1].text, "本期账单")
        mock.close()
        self.assertTrue(mock.closed)

    def test_coerces_dict_and_object_events(self):
        mock = MockASR(
            [
                {"text": "第一句", "confidence": 0.5, "is_final": False},
                ASRResult("第二句", confidence=0.9, is_final=True),
            ]
        )
        mock.start("s2")
        self.assertFalse(mock.push_audio(b"x")[0].is_final)
        self.assertEqual(mock.push_audio(b"x")[0].text, "第二句")
        self.assertEqual(mock.push_audio(b"x"), [])


class ASROrchestratorTests(unittest.TestCase):
    def test_partial_result_is_ignored(self):
        orch = build_orchestrator()
        partial = ASRResult(
            "尾号五六七八", confidence=0.4, is_final=False, turn_id="p1"
        )
        result = orch.handle_asr_result(partial)
        self.assertIsNone(result)
        self.assertEqual(orch.state.version, 0)
        self.assertEqual(orch.state.tasks, [])
        self.assertEqual(orch.tools.calls, [])

    def test_final_result_passes_confidence_and_turn_id(self):
        orch = build_orchestrator()
        final = ASRResult(
            "查一下尾号一二三四那张卡本期账单",
            confidence=0.37,
            is_final=True,
            turn_id="asr-1",
        )
        result = orch.handle_asr_result(final)
        self.assertIsNotNone(result)
        self.assertEqual(result.turn_id, "asr-1")
        self.assertEqual(result.frame.asr["confidence"], 0.37)
        self.assertEqual(result.action.action, "answer")
        self.assertIn("尾号一二三四", result.output.text)
        # trace exposes asr metadata
        understanding_trace = next(t for t in result.trace if t["step"] == "①理解层")
        self.assertEqual(understanding_trace["detail"]["asr"]["confidence"], 0.37)

    def test_string_handle_turn_stays_backwards_compatible(self):
        orch = build_orchestrator()
        result = orch.handle_turn("查一下尾号一二三四那张卡本期账单")
        self.assertEqual(result.action.action, "answer")
        self.assertEqual(result.frame.asr["confidence"], 0.91)

    def test_per_turn_asr_confidence_does_not_mutate_nlu_default(self):
        nlu = UnderstandingLayer(asr_confidence=0.91)
        summary = {"active_subject": None, "suspended_tasks": []}
        f1 = nlu.understand("查一下帐單", summary, "t1")
        f2 = nlu.understand("查一下帳單", summary, "t2", asr_confidence=0.4)
        f3 = nlu.understand("查一下帳單", summary, "t3")
        self.assertEqual(f1.asr["confidence"], 0.91)
        self.assertEqual(f2.asr["confidence"], 0.4)
        self.assertEqual(f3.asr["confidence"], 0.91)
        self.assertTrue(f2.asr["repaired"])

    def test_consume_stream_skips_partials_and_runs_finals(self):
        orch = build_orchestrator()
        stream = MockASR.from_utterances(
            ["查一下尾号一二三四那张卡本期账单"], emit_partial=True
        )
        turns = orch.consume_asr_stream(stream, [b"chunk1"])
        self.assertEqual(len(turns), 1)
        self.assertTrue(stream.started)
        self.assertTrue(stream.closed)
        self.assertEqual(len(orch.tools.calls), 1)
        self.assertEqual(turns[0].state.active_task().task_id, "t1")

    def test_consume_stream_two_turns_matches_trace(self):
        orch = build_orchestrator()
        stream = MockASR.from_utterances(
            [
                {"text": "查一下尾号一二三四那张卡本期账单", "confidence": 0.93},
                {"text": "哦对了，尾号五六七八那张卡要还多少？", "confidence": 0.88},
            ],
            emit_partial=False,
        )
        turns = orch.consume_asr_stream(stream, [b"c1", b"c2"])
        self.assertEqual(len(turns), 2)
        r1, r2 = turns
        self.assertEqual(r2.state.task("t1").status, "suspended")
        self.assertEqual(r2.state.task("t2").status, "active")
        self.assertEqual(
            [s.text for s in r2.output.segments],
            [
                "尾号五六七八这张卡，",
                "本期应还一千一百五十元整，",
                "最后还款日是十二月二十五号。",
            ],
        )
        self.assertEqual(r2.frame.asr["confidence"], 0.88)
        self.assertEqual(
            r2.output.fact_bindings,
            {
                "一千一百五十元整": "t2.result.bill_amount",
                "十二月二十五号": "t2.result.due_date",
            },
        )

    def test_asr_repair_works_through_asr_path(self):
        orch = build_orchestrator()
        result = orch.handle_asr_result(
            ASRResult("查一下帳單", confidence=0.55, turn_id="asr-repair")
        )
        self.assertEqual(result.frame.raw_text, "查一下账单")
        self.assertTrue(result.frame.asr["repaired"])
        self.assertEqual(result.action.action, "clarify")
        self.assertEqual(result.action.slot, "subject")


if __name__ == "__main__":
    unittest.main()
