import unittest

from dialog_brain import (
    Action,
    AuthInfo,
    DecisionLayer,
    DialogueState,
    GenerationAssertionError,
    GenerationLayer,
    Intent,
    InvariantViolation,
    MockTools,
    Orchestrator,
    OutputSegment,
    SemanticFrame,
    Slot,
    Subject,
    Task,
    ToolResult,
    UnderstandingLayer,
    apply,
    apply_tool_result,
    check_invariants,
    replay,
)
from dialog_brain.generation import assert_output
from dialog_brain.speech import (
    amount_fen_to_speech,
    date_to_speech,
    int_to_chinese,
    rate_bps_to_speech,
    tail_spoken,
)


def make_state(level="L1"):
    return DialogueState(
        session_id="s_test",
        auth=AuthInfo(level=level, verified_at="2026-01-01T00:00:00"),
    )


def make_frame(
    turn_id="t1",
    intent="query_bill",
    confidence=0.94,
    slots=None,
    subject_id="CARD_5678",
    subject_evidence="explicit",
):
    return SemanticFrame(
        turn_id=turn_id,
        intent=Intent(intent, confidence),
        slots=slots or [],
        subject=Subject("card", subject_id, subject_evidence) if subject_id else None,
        references=[],
        sentiment={"label": "neutral", "intensity": 0.0},
        ambiguity=[],
        asr={"confidence": 1.0, "repaired": []},
        raw_text="",
    )


class SpeechTests(unittest.TestCase):
    def test_int_to_chinese(self):
        self.assertEqual(int_to_chinese(0), "零")
        self.assertEqual(int_to_chinese(10), "十")
        self.assertEqual(int_to_chinese(12), "十二")
        self.assertEqual(int_to_chinese(110), "一百一十")
        self.assertEqual(int_to_chinese(1150), "一千一百五十")
        self.assertEqual(int_to_chinese(1005), "一千零五")
        self.assertEqual(int_to_chinese(10005), "一万零五")

    def test_amount_fen_to_speech(self):
        self.assertEqual(amount_fen_to_speech(115000), "一千一百五十元整")
        self.assertEqual(amount_fen_to_speech(115050), "一千一百五十元五角")
        self.assertEqual(amount_fen_to_speech(115005), "一千一百五十元零五分")
        self.assertEqual(amount_fen_to_speech(5), "五分")
        self.assertEqual(amount_fen_to_speech(100), "一元整")
        self.assertEqual(amount_fen_to_speech(880000), "八千八百元整")

    def test_rate_date_tail(self):
        self.assertEqual(rate_bps_to_speech(5), "万分之五")
        self.assertEqual(rate_bps_to_speech(5.5), "万分之五点五")
        self.assertEqual(date_to_speech("2025-12-25"), "十二月二十五号")
        self.assertEqual(date_to_speech("2025-12-10"), "十二月十号")
        self.assertEqual(tail_spoken("5678"), "五六七八")


class UnderstandingTests(unittest.TestCase):
    def setUp(self):
        self.nlu = UnderstandingLayer(asr_confidence=0.91)
        self.summary = {
            "active_subject": None,
            "seen_subjects": [],
            "active_task": None,
            "suspended_tasks": [],
            "pending_confirm": [],
        }

    def test_frame_contract_from_example(self):
        text = "哦对了，尾号五六七八那张卡要还多少？"
        frame = self.nlu.understand(text, self.summary, "t2")
        self.assertEqual(frame.intent.name, "query_bill")
        self.assertGreaterEqual(frame.intent.confidence, 0.9)
        card = frame.slot("card_no")
        self.assertIsNotNone(card)
        self.assertEqual(card.normalized, "5678")
        self.assertEqual(frame.raw_text[card.span[0]:card.span[1]], card.raw)
        self.assertEqual(frame.subject.id, "CARD_5678")
        self.assertEqual(frame.subject.evidence, "explicit")
        self.assertEqual(frame.ambiguity, [{"type": "missing_slot", "slot": "bill_type"}])

    def test_asr_repair_keeps_spans(self):
        frame = self.nlu.understand("查一下帳單", self.summary, "t1")
        self.assertEqual(frame.raw_text, "查一下账单")
        self.assertTrue(frame.asr["repaired"])
        self.assertEqual(frame.intent.name, "query_bill")

    def test_llm_hallucinated_slot_is_dropped(self):
        class FakeLLM:
            def extract(self, text, summary):
                return {
                    "intent": {"name": "query_bill", "confidence": 0.91},
                    "slots": [
                        # span does not match raw -> must be dropped
                        {"name": "card_no", "raw": "5678", "normalized": "5678",
                         "span": [0, 4], "confidence": 0.99},
                    ],
                }

        nlu = UnderstandingLayer(llm=FakeLLM())
        text = "帮我看看那个卡还欠着多少钱吧"
        frame = nlu.understand(text, self.summary, "t1")
        self.assertIsNone(frame.slot("card_no"))
        self.assertIn(
            {"type": "dropped_hallucinated_slot", "slot": "card_no"}, frame.ambiguity
        )
        # subject must not come from the hallucination
        self.assertIsNone(frame.subject)

    def test_llm_valid_slot_is_kept(self):
        class FakeLLM:
            def extract(self, text, summary):
                idx = text.index("A123456")
                return {
                    "intent": {"name": "query_refund_progress", "confidence": 0.9},
                    "slots": [
                        {"name": "order_no", "raw": "A123456", "normalized": "a123456",
                         "span": [idx, idx + 7], "confidence": 0.95},
                    ],
                }

        nlu = UnderstandingLayer(llm=FakeLLM())
        frame = nlu.understand("那个 A123456 帮我看看", self.summary, "t1")
        slot = frame.slot("order_no")
        self.assertIsNotNone(slot)
        self.assertEqual(slot.normalized, "A123456")
        self.assertEqual(slot.source, "llm")

    def test_reference_resolution_reads_state_summary(self):
        summary = {
            "active_subject": "CARD_5678",
            "seen_subjects": ["CARD_1234", "CARD_5678"],
            "active_task": {"task_id": "t2", "type": "query_bill", "subject": "CARD_5678"},
            "suspended_tasks": [
                {"task_id": "t1", "type": "query_bill", "subject": "CARD_1234"}
            ],
        }
        frame = self.nlu.understand("那张卡本期要还多少", summary, "t3")
        self.assertEqual(frame.subject.id, "CARD_5678")
        self.assertEqual(frame.subject.evidence, "state")
        self.assertEqual(frame.references[0].resolved_to, "CARD_5678")
        self.assertEqual(frame.references[0].source, "state.active_task")

    def test_reference_to_suspended_task_when_no_active(self):
        summary = {
            "active_subject": None,
            "active_task": None,
            "suspended_tasks": [
                {"task_id": "t1", "type": "query_bill", "subject": "CARD_1234"}
            ],
        }
        frame = self.nlu.understand("那张卡要还多少", summary, "t2")
        self.assertEqual(frame.subject.id, "CARD_1234")
        self.assertIn("t1", frame.references[0].source)


class StateLayerTests(unittest.TestCase):
    def test_suspend_not_close_on_subject_switch(self):
        state = make_state()
        f1 = make_frame(
            turn_id="t1",
            slots=[
                Slot("card_no", "一二三四", "1234", (0, 4)),
                Slot("bill_type", "本期", "current", (5, 7)),
            ],
            subject_id="CARD_1234",
        )
        state, effects = apply(state, f1)
        self.assertEqual(state.active_task().task_id, "t1")
        self.assertEqual(effects[0]["type"], "slot_updated")

        f2 = make_frame(
            turn_id="t2",
            slots=[Slot("card_no", "五六七八", "5678", (0, 4))],
            subject_id="CARD_5678",
        )
        state, effects = apply(state, f2)
        t1, t2 = state.tasks[0], state.tasks[1]
        self.assertEqual(t1.status, "suspended")
        self.assertEqual(t1.resume_point, "await_reply")
        self.assertEqual(t1.subject, "CARD_1234")
        self.assertEqual(t2.status, "active")
        self.assertEqual(t2.subject, "CARD_5678")
        self.assertEqual(state.subject_context.active, "CARD_5678")
        self.assertEqual(state.subject_context.seen, ["CARD_1234", "CARD_5678"])
        self.assertEqual(check_invariants(state), [])

    def test_resume_suspended_task(self):
        state = make_state()
        state, _ = apply(
            state,
            make_frame(
                turn_id="t1",
                slots=[
                    Slot("card_no", "一二三四", "1234", (0, 4)),
                    Slot("bill_type", "本期", "current", (5, 7)),
                ],
                subject_id="CARD_1234",
            ),
        )
        state, _ = apply(
            state,
            make_frame(
                turn_id="t2",
                slots=[Slot("card_no", "五六七八", "5678", (0, 4))],
                subject_id="CARD_5678",
            ),
        )
        state, effects = apply(state, make_frame(turn_id="t3", intent="resume_task", subject_id=None))
        self.assertEqual(effects[0]["type"], "task_resumed")
        self.assertEqual(state.active_task().task_id, "t1")
        self.assertEqual(state.active_task().status, "active")
        self.assertEqual(state.task("t2").status, "suspended")
        self.assertEqual(state.subject_context.active, "CARD_1234")

    def test_stale_tool_result_dropped(self):
        state = make_state()
        state, _ = apply(
            state,
            make_frame(
                slots=[
                    Slot("card_no", "五六七八", "5678", (0, 4)),
                    Slot("bill_type", "本期", "current", (5, 7)),
                ],
                subject_id="CARD_5678",
            ),
        )
        dispatched_version = state.version

        # A new turn arrives before the async tool result -> version bumps
        state, _ = apply(
            state,
            make_frame(
                turn_id="t2",
                slots=[Slot("bill_type", "上期", "previous", (0, 2))],
                subject_id="CARD_5678",
            ),
        )
        self.assertGreater(state.version, dispatched_version)

        state, effects = apply_tool_result(
            state,
            ToolResult("t1", dispatched_version, "query_bill", {"bill_amount": 1}),
        )
        self.assertEqual(effects[0]["type"], "stale_tool_result_dropped")
        self.assertEqual(state.task("t1").tool_results, [])

    def test_slot_change_invalidates_cached_tool_results(self):
        state = make_state()
        state, _ = apply(
            state,
            make_frame(
                slots=[
                    Slot("card_no", "五六七八", "5678", (0, 4)),
                    Slot("bill_type", "本期", "current", (5, 7)),
                ],
                subject_id="CARD_5678",
            ),
        )
        state, _ = apply_tool_result(
            state,
            ToolResult("t1", state.version, "query_bill", {"bill_amount": 115000}),
        )
        self.assertEqual(len(state.task("t1").tool_results), 1)

        state, _ = apply(
            state,
            make_frame(
                turn_id="t2",
                slots=[Slot("bill_type", "上期", "previous", (0, 2))],
                subject_id="CARD_5678",
            ),
        )
        self.assertEqual(state.task("t1").slots["bill_type"].normalized, "previous")
        self.assertEqual(state.task("t1").tool_results, [])

    def test_invariants_reject_bad_state(self):
        state = make_state()
        state.tasks.append(Task("t1", "query_bill", "CARD_5678", status="active"))
        state.tasks.append(Task("t2", "query_bill", "CARD_1234", status="active"))
        state.subject_context.active = "CARD_5678"
        errors = check_invariants(state)
        self.assertIn("multiple_active_tasks", errors)

        state2 = make_state()
        state2.tasks.append(Task("t1", "query_bill", None, status="active"))
        self.assertIn("task_without_subject", check_invariants(state2))

        state3 = make_state(level="L1")
        state3.tasks.append(Task("t1", "apply_refund", "CARD_5678", status="active"))
        self.assertIn("insufficient_auth_for:apply_refund", check_invariants(state3))

    def test_auth_gate_prevents_task_creation_at_low_auth(self):
        state = make_state(level="L1")
        frame = make_frame(
            intent="apply_refund",
            slots=[
                Slot("card_no", "五六七八", "5678", (0, 4)),
                Slot("order_no", "A123456", "A123456", (5, 12)),
                Slot("amount", "300", "30000", (13, 16)),
            ],
        )
        new_state, effects = apply(state, frame)
        self.assertEqual(new_state.version, state.version)
        self.assertIsNone(new_state.active_task())
        self.assertEqual(effects[0]["type"], "auth_required")

    def test_event_replay_rebuilds_state(self):
        state = make_state()
        state, _ = apply(
            state,
            make_frame(
                slots=[
                    Slot("card_no", "五六七八", "5678", (0, 4)),
                    Slot("bill_type", "本期", "current", (5, 7)),
                ],
            ),
        )
        state, _ = apply_tool_result(
            state, ToolResult("t1", state.version, "query_bill", {"bill_amount": 115000})
        )
        events = state.event_log
        replayed = replay(state.session_id, events, auth=state.auth)
        self.assertEqual(replayed.to_dict(), state.to_dict())


class DecisionTests(unittest.TestCase):
    def test_risk_veto_before_everything(self):
        state = make_state(level="L2")
        frame = make_frame(intent="query_bill")
        action = DecisionLayer().decide(state, frame, "帮我查一下我老婆的卡账单")
        self.assertEqual(action.action, "escalate")
        self.assertEqual(action.reason, "third_party_access")
        self.assertEqual(action.risk, "high")

    def test_auth_failed_escalates(self):
        state = make_state(level="L1")
        frame = make_frame(intent="apply_refund")
        action = DecisionLayer().decide(state, frame, "我要退款")
        self.assertEqual(action.action, "escalate")
        self.assertEqual(action.reason, "auth_failed")
        self.assertEqual(action.handoff, "human")

    def test_clarify_uses_information_gain(self):
        state = make_state(level="L2")
        # active apply_refund task missing both order_no and amount
        state, _ = apply(state, make_frame(intent="apply_refund", subject_id="CARD_5678"))
        frame = make_frame(intent="apply_refund", subject_id="CARD_5678", slots=[])
        action = DecisionLayer().decide(state, frame, "我要退款")
        self.assertEqual(action.action, "clarify")
        self.assertEqual(action.slot, "order_no")  # gain 8 > amount 6

        # query_bill missing subject -> ask subject (gain 10 > bill_type 3)
        state2 = make_state(level="L1")
        frame2 = make_frame(intent="query_bill", subject_id=None)
        action2 = DecisionLayer().decide(state2, frame2, "查账单")
        self.assertEqual(action2.action, "clarify")
        self.assertEqual(action2.slot, "subject")

    def test_bill_type_inferred_to_current_fast_path(self):
        state = make_state(level="L1")
        frame = make_frame(
            slots=[Slot("card_no", "五六七八", "5678", (0, 4))],
            subject_id="CARD_5678",
        )
        state, _ = apply(state, frame)
        action = DecisionLayer().decide(state, frame, "尾号五六七八那张卡要还多少")
        self.assertEqual(action.action, "call_tool")
        self.assertEqual(action.tool, "query_bill")
        self.assertEqual(action.args, {"card_no": "5678", "bill_type": "current"})
        self.assertEqual(action.reason, "slots_complete")
        self.assertEqual(action.inferred, {"bill_type": "current"})

    def test_planner_only_chooses_enumerated_candidate(self):
        class BadPlanner:
            def choose(self, summary, candidates):
                return {"action": "call_tool", "tool": "transfer_money"}

        state = make_state(level="L2")
        frame = make_frame(
            intent="apply_refund",
            slots=[
                Slot("card_no", "五六七八", "5678", (0, 4)),
                Slot("order_no", "A123456", "A123456", (5, 12)),
                Slot("amount", "300", "30000", (13, 16)),
            ],
        )
        state, _ = apply(state, frame)
        action = DecisionLayer(llm_planner=BadPlanner()).decide(state, frame, "申请退款")
        self.assertEqual(action.action, "call_tool")
        self.assertEqual(action.tool, "apply_refund")  # invalid choice rejected, default candidate


class GenerationTests(unittest.TestCase):
    def test_assertions_reject_fabricated_number(self):
        with self.assertRaises(GenerationAssertionError) as ctx:
            assert_output(
                [OutputSegment("本期应还一千二百元整。", True)],
                {"bill_amount_spoken": "一千一百五十元整"},
                "CARD_5678",
            )
        self.assertTrue(any("unverified_number" in e for e in ctx.exception.errors))

    def test_assertions_reject_wrong_subject_tail(self):
        with self.assertRaises(GenerationAssertionError) as ctx:
            assert_output(
                [OutputSegment("尾号一二三四这张卡，本期应还一千一百五十元整。", True)],
                {"bill_amount_spoken": "一千一百五十元整"},
                "CARD_5678",
            )
        self.assertTrue(any("subject_mismatch" in e for e in ctx.exception.errors))

    def test_assertions_reject_banned_words_and_length(self):
        with self.assertRaises(GenerationAssertionError) as ctx:
            assert_output([OutputSegment("您放心，肯定能到账。", True)], {}, None)
        self.assertTrue(any("banned_word" in e for e in ctx.exception.errors))

        long_text = "这" * 61
        with self.assertRaises(GenerationAssertionError) as ctx2:
            assert_output([OutputSegment(long_text, True)], {}, None)
        self.assertTrue(any("too_long" in e for e in ctx2.exception.errors))

    def test_llm_generator_with_fabricated_fact_is_blocked(self):
        class LyingGenerator:
            def generate(self, action, fact_pool):
                return [{"text": "本期应还一千二百元整。", "atomic": True}]

        state = make_state(level="L1")
        state, _ = apply(
            state,
            make_frame(
                slots=[
                    Slot("card_no", "五六七八", "5678", (0, 4)),
                    Slot("bill_type", "本期", "current", (5, 7)),
                ],
            ),
        )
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
        with self.assertRaises(GenerationAssertionError):
            GenerationLayer(llm_generator=LyingGenerator()).generate(state, action)


class OrchestratorTests(unittest.TestCase):
    def _build(self, tools=None, auth="L1"):
        return Orchestrator(
            tools=tools or MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level=auth,
        )

    def test_end_to_end_trace_matches_spec(self):
        orch = self._build()
        r1 = orch.handle_turn("查一下尾号一二三四那张卡本期账单", turn_id="turn1")
        self.assertEqual(r1.action.action, "answer")
        self.assertEqual(r1.state.task("t1").tool_results[0]["data"]["bill_amount"], 880000)

        r2 = orch.handle_turn("哦对了，尾号五六七八那张卡要还多少？", turn_id="turn2")
        # State: t1 suspended, t2 active, subject switched
        self.assertEqual(r2.state.task("t1").status, "suspended")
        self.assertEqual(r2.state.task("t1").resume_point, "await_reply")
        self.assertEqual(r2.state.task("t2").status, "active")
        self.assertEqual(r2.state.task("t2").subject, "CARD_5678")
        self.assertEqual(r2.state.subject_context.active, "CARD_5678")
        self.assertEqual(check_invariants(r2.state), [])

        # Decision: inferred bill_type=current, called tool with 5678/current
        self.assertEqual(r2.frame.intent.name, "query_bill")
        self.assertEqual(r2.frame.ambiguity, [{"type": "missing_slot", "slot": "bill_type"}])
        call_tool_trace = next(t for t in r2.trace if t["step"] == "③决策层")
        self.assertEqual(call_tool_trace["detail"]["tool"], "query_bill")
        self.assertEqual(call_tool_trace["detail"]["args"], {"card_no": "5678", "bill_type": "current"})
        self.assertEqual(call_tool_trace["detail"]["inferred"], {"bill_type": "current"})

        # Generation: exact segments, atomic amount, fact bindings
        segs = r2.output.segments
        self.assertEqual([s.text for s in segs], [
            "尾号五六七八这张卡，",
            "本期应还一千一百五十元整，",
            "最后还款日是十二月二十五号。",
        ])
        self.assertEqual([s.atomic for s in segs], [False, True, False])
        self.assertEqual(r2.output.fact_bindings, {
            "一千一百五十元整": "t2.result.bill_amount",
            "十二月二十五号": "t2.result.due_date",
        })

    def test_clarify_reply_loop(self):
        orch = self._build(auth="L2")
        r1 = orch.handle_turn("我要退款，尾号五六七八那张卡")
        self.assertEqual(r1.action.action, "clarify")
        self.assertEqual(r1.action.slot, "order_no")
        self.assertEqual(r1.state.task("t1").resume_point, "clarify:order_no")
        self.assertIn("订单号", r1.output.text)

        r2 = orch.handle_turn("订单号是 A123456")
        self.assertEqual(r2.action.action, "clarify")
        self.assertEqual(r2.action.slot, "amount")
        self.assertEqual(r2.state.task("t1").slots["order_no"].normalized, "A123456")
        self.assertEqual(r2.state.task("t1").resume_point, "clarify:amount")

        r3 = orch.handle_turn("300元")
        self.assertEqual(r3.action.action, "answer")
        self.assertEqual(r3.state.task("t1").slots["amount"].normalized, "30000")
        self.assertEqual(r3.output.fact_bindings, {"三百元整": "t1.result.refund_amount"})
        self.assertIn("三百元整", r3.output.text)

    def test_resume_suspended_task_reanswers_from_cache(self):
        orch = self._build()
        orch.handle_turn("查一下尾号一二三四那张卡本期账单", turn_id="turn1")
        orch.handle_turn("哦对了，尾号五六七八那张卡要还多少？", turn_id="turn2")
        r3 = orch.handle_turn("先不说这个，回到刚才", turn_id="turn3")
        self.assertEqual(r3.action.action, "answer")
        self.assertEqual(r3.state.active_task().task_id, "t1")
        self.assertEqual(r3.state.task("t2").status, "suspended")
        self.assertIn("尾号一二三四", r3.output.text)
        self.assertIn("八千八百元整", r3.output.text)

    def test_tool_failure_then_escalate_after_retries(self):
        tools = MockTools(bills={})  # every card raises card_not_found
        orch = self._build(tools=tools)
        r1 = orch.handle_turn("查一下尾号五六七八那张卡本期账单")
        self.assertEqual(r1.action.action, "retry_notice")
        self.assertEqual(r1.state.task("t1").retry_count, 1)

        r2 = orch.handle_turn("查一下尾号五六七八那张卡本期账单")
        self.assertEqual(r2.action.action, "escalate")
        self.assertEqual(r2.action.reason, "repeated_tool_failure")
        self.assertEqual(r2.state.task("t1").retry_count, 2)
        self.assertIn("人工", r2.output.text)

    def test_event_log_replay_matches_live_state(self):
        orch = self._build()
        orch.handle_turn("查一下尾号一二三四那张卡本期账单", turn_id="turn1")
        orch.handle_turn("哦对了，尾号五六七八那张卡要还多少？", turn_id="turn2")
        replayed = replay(orch.state.session_id, orch.state.event_log, auth=orch.state.auth)
        self.assertEqual(replayed.to_dict(), orch.state.to_dict())


if __name__ == "__main__":
    unittest.main()
