import json
import unittest

from dialog_brain import (
    DecisionLayer,
    GenerationLayer,
    MockTools,
    Orchestrator,
    UnderstandingLayer,
)
from dialog_brain.evaluation import Scenario, TurnSpec, run_evaluation
from eval_demo import SCENARIOS


class EvaluationHarnessTests(unittest.TestCase):
    def test_default_scenarios_pass_all_thresholds(self):
        report = run_evaluation(SCENARIOS)
        self.assertTrue(report.passed, report.format_table())
        self.assertEqual(report.scenarios, 11)
        self.assertEqual(report.turns, 18)
        self.assertEqual(report.by_layer("状态")[0].value, 1.0)
        # report is JSON-serialisable for CI ingestion
        payload = json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
        self.assertTrue(payload["passed"])

    def test_harness_detects_wrong_gold(self):
        bad = Scenario(
            id="wrong_gold",
            auth="L1",
            turns=[
                TurnSpec(
                    "查一下尾号一二三四那张卡本期账单",
                    gold={
                        "intent": "query_limit",  # deliberately wrong
                        "slots": {"card_no": "9999"},
                        "action": "clarify",
                    },
                )
            ],
        )
        report = run_evaluation([bad])
        self.assertFalse(report.passed)
        failed = {(m.layer, m.name) for m in report.metrics if not m.passed}
        self.assertIn(("理解", "intent_accuracy"), failed)
        self.assertIn(("理解", "slot_f1"), failed)
        self.assertIn(("决策", "action_accuracy"), failed)


class ExtraTemplateTests(unittest.TestCase):
    def _build(self, auth="L1"):
        return Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level=auth,
        )

    def test_refund_progress_flow(self):
        orch = self._build()
        r = orch.handle_turn("查一下尾号五六七八那张卡订单号 A123456 的退款进度")
        self.assertEqual(r.action.action, "answer")
        self.assertEqual(r.frame.intent.name, "query_refund_progress")
        self.assertEqual(
            r.output.fact_bindings, {"处理中": "t1.result.status"}
        )
        self.assertIn("您的退款申请处理中", r.output.text)

    def test_report_loss_requires_l2_and_succeeds_at_l2(self):
        low = self._build("L1")
        r_low = low.handle_turn("我要挂失，尾号五六七八那张卡")
        self.assertEqual(r_low.action.action, "escalate")
        self.assertEqual(r_low.action.reason, "auth_failed")

        high = self._build("L2")
        r_high = high.handle_turn("我要挂失，尾号五六七八那张卡")
        self.assertEqual(r_high.action.action, "answer")
        self.assertEqual(r_high.output.fact_bindings, {})
        self.assertIn("尾号五六七八这张卡将停止使用", r_high.output.text)


if __name__ == "__main__":
    unittest.main()
