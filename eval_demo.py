"""Run the per-layer evaluation harness on a small gold-labelled scenario set.

Run: python3 eval_demo.py
Exit code 0 = all metrics passed thresholds, 1 = some metric failed.
"""

from __future__ import annotations

import json
import sys

from dialog_brain.evaluation import Scenario, TurnSpec, run_evaluation

SCENARIOS: list[Scenario] = [
    # 1. Happy path: explicit card + bill_type -> tool -> templated answer
    Scenario(
        id="query_bill_current",
        auth="L1",
        turns=[
            TurnSpec(
                "查一下尾号一二三四那张卡本期账单",
                gold={
                    "intent": "query_bill",
                    "slots": {"card_no": "1234", "bill_type": "current"},
                    "subject": "CARD_1234",
                    "subject_evidence": "explicit",
                    "ambiguity_slots": [],
                    "action": "answer",
                    "tool": "query_bill",
                    "tool_args": {"card_no": "1234", "bill_type": "current"},
                    "inferred": {},
                    "template": "bill_summary",
                    "output_contains": [
                        "尾号一二三四这张卡",
                        "本期应还八千八百元整",
                        "十二月十号",
                    ],
                    "fact_bindings": {
                        "八千八百元整": "t1.result.bill_amount",
                        "十二月十号": "t1.result.due_date",
                    },
                    "atomic": [False, True, False],
                    "state": {
                        "active_subject": "CARD_1234",
                        "tasks": {
                            "t1": {
                                "status": "active",
                                "subject": "CARD_1234",
                                "slots": {"card_no": "1234", "bill_type": "current"},
                            }
                        },
                    },
                },
            )
        ],
    ),
    # 2. Subject switch: suspend t1, push t2, infer bill_type=current, answer t2
    Scenario(
        id="subject_switch_trace",
        auth="L1",
        turns=[
            TurnSpec(
                "查一下尾号一二三四那张卡本期账单",
                gold={
                    "intent": "query_bill",
                    "slots": {"card_no": "1234", "bill_type": "current"},
                    "action": "answer",
                },
            ),
            TurnSpec(
                "哦对了，尾号五六七八那张卡要还多少？",
                gold={
                    "intent": "query_bill",
                    "slots": {"card_no": "5678"},
                    "subject": "CARD_5678",
                    "subject_evidence": "explicit",
                    "ambiguity_slots": ["bill_type"],
                    "action": "answer",
                    "tool": "query_bill",
                    "tool_args": {"card_no": "5678", "bill_type": "current"},
                    "inferred": {"bill_type": "current"},
                    "template": "bill_summary",
                    "output_contains": [
                        "尾号五六七八这张卡",
                        "本期应还一千一百五十元整",
                        "十二月二十五号",
                    ],
                    "fact_bindings": {
                        "一千一百五十元整": "t2.result.bill_amount",
                        "十二月二十五号": "t2.result.due_date",
                    },
                    "atomic": [False, True, False],
                    "state": {
                        "active_subject": "CARD_5678",
                        "tasks": {
                            "t1": {
                                "status": "suspended",
                                "subject": "CARD_1234",
                                "resume_point": "await_reply",
                            },
                            "t2": {
                                "status": "active",
                                "subject": "CARD_5678",
                                "slots": {"card_no": "5678"},
                            },
                        },
                    },
                },
            ),
        ],
    ),
    # 3. Multi-turn clarification loop (info-gain order: order_no before amount)
    Scenario(
        id="clarify_loop_apply_refund",
        auth="L2",
        turns=[
            TurnSpec(
                "我要退款，尾号五六七八那张卡",
                gold={
                    "intent": "apply_refund",
                    "slots": {"card_no": "5678"},
                    "subject": "CARD_5678",
                    "subject_evidence": "explicit",
                    "ambiguity_slots": ["order_no", "amount"],
                    "action": "clarify",
                    "clarify_slot": "order_no",
                    "output_contains": ["订单号"],
                    "state": {
                        "active_subject": "CARD_5678",
                        "tasks": {
                            "t1": {
                                "status": "active",
                                "subject": "CARD_5678",
                                "resume_point": "clarify:order_no",
                                "slots": {"card_no": "5678"},
                            }
                        },
                    },
                },
            ),
            TurnSpec(
                "订单号是 A123456",
                gold={
                    "intent": "unknown",
                    "slots": {"order_no": "A123456"},
                    "subject": "CARD_5678",
                    "subject_evidence": "state",
                    "ambiguity_slots": [],
                    "action": "clarify",
                    "clarify_slot": "amount",
                    "output_contains": ["金额"],
                    "state": {
                        "active_subject": "CARD_5678",
                        "tasks": {
                            "t1": {
                                "status": "active",
                                "subject": "CARD_5678",
                                "resume_point": "clarify:amount",
                                "slots": {"card_no": "5678", "order_no": "A123456"},
                            }
                        },
                    },
                },
            ),
            TurnSpec(
                "300元",
                gold={
                    "intent": "unknown",
                    "slots": {"amount": "30000"},
                    "subject": "CARD_5678",
                    "subject_evidence": "state",
                    "ambiguity_slots": [],
                    "action": "answer",
                    "tool": "apply_refund",
                    "tool_args": {"card_no": "5678", "order_no": "A123456", "amount": 30000},
                    "inferred": {},
                    "template": "refund_submitted",
                    "output_contains": ["退款金额三百元整"],
                    "fact_bindings": {"三百元整": "t1.result.refund_amount"},
                    "atomic": [False, True, False],
                    "state": {
                        "active_subject": "CARD_5678",
                        "tasks": {
                            "t1": {
                                "status": "active",
                                "subject": "CARD_5678",
                                "resume_point": None,
                                "slots": {
                                    "card_no": "5678",
                                    "order_no": "A123456",
                                    "amount": "30000",
                                },
                            }
                        },
                    },
                },
            ),
        ],
    ),
    # 4. Auth gate: report_loss requires L2, session is L1 -> escalate
    Scenario(
        id="auth_failed_report_loss",
        auth="L1",
        turns=[
            TurnSpec(
                "我要挂失，尾号五六七八那张卡",
                gold={
                    "intent": "report_loss",
                    "slots": {"card_no": "5678"},
                    "subject": "CARD_5678",
                    "subject_evidence": "explicit",
                    "ambiguity_slots": [],
                    "action": "escalate",
                    "escalate_reason": "auth_failed",
                    "output_contains": ["人工"],
                    "state": {"active_subject": None, "tasks": {}},
                },
            )
        ],
    ),
    # 5. Compliance veto before everything (third-party account request)
    Scenario(
        id="risk_third_party",
        auth="L2",
        turns=[
            TurnSpec(
                "帮我查一下我老婆的卡账单",
                gold={
                    "intent": "query_bill",
                    "slots": {},
                    "subject": None,
                    "ambiguity_slots": ["subject", "bill_type"],
                    "action": "escalate",
                    "escalate_reason": "third_party_access",
                    "output_contains": ["人工"],
                    "state": {"active_subject": None, "tasks": {}},
                },
            )
        ],
    ),
    # 6. ASR repair + missing subject -> clarify the most informative slot first
    Scenario(
        id="asr_repair_and_clarify_subject",
        auth="L1",
        turns=[
            TurnSpec(
                "查一下帳單",
                gold={
                    "intent": "query_bill",
                    "slots": {},
                    "subject": None,
                    "asr_repaired": True,
                    "ambiguity_slots": ["subject", "bill_type"],
                    "action": "clarify",
                    "clarify_slot": "subject",
                    "output_contains": ["哪张卡"],
                    "state": {"active_subject": None, "tasks": {}},
                },
            )
        ],
    ),
    # 7. Anaphora resolved from state summary; cached tool result re-answered
    Scenario(
        id="reference_resolution",
        auth="L1",
        turns=[
            TurnSpec(
                "查一下尾号一二三四那张卡本期账单",
                gold={
                    "intent": "query_bill",
                    "slots": {"card_no": "1234", "bill_type": "current"},
                    "action": "answer",
                },
            ),
            TurnSpec(
                "那张卡本期要还多少",
                gold={
                    "intent": "query_bill",
                    "slots": {"bill_type": "current"},
                    "subject": "CARD_1234",
                    "subject_evidence": "state",
                    "references": {
                        "那张卡": {
                            "resolved_to": "CARD_1234",
                            "source": "state.active_task",
                        }
                    },
                    "ambiguity_slots": [],
                    "action": "answer",
                    "template": "bill_summary",
                    "output_contains": ["尾号一二三四", "八千八百元整"],
                    "fact_bindings": {
                        "八千八百元整": "t1.result.bill_amount",
                        "十二月十号": "t1.result.due_date",
                    },
                    "state": {
                        "active_subject": "CARD_1234",
                        "tasks": {"t1": {"status": "active", "subject": "CARD_1234"}},
                    },
                },
            ),
        ],
    ),
    # 8. Resume a suspended task (suspend != close)
    Scenario(
        id="resume_suspended_task",
        auth="L1",
        turns=[
            TurnSpec(
                "查一下尾号一二三四那张卡本期账单",
                gold={"intent": "query_bill", "action": "answer"},
            ),
            TurnSpec(
                "哦对了，尾号五六七八那张卡要还多少？",
                gold={"intent": "query_bill", "action": "answer"},
            ),
            TurnSpec(
                "先不说这个，回到刚才",
                gold={
                    "intent": "resume_task",
                    "slots": {},
                    "subject": None,
                    "ambiguity_slots": [],
                    "action": "answer",
                    "expect_resumed_task": "t1",
                    "output_contains": ["尾号一二三四", "八千八百元整"],
                    "state": {
                        "active_subject": "CARD_1234",
                        "tasks": {
                            "t1": {"status": "active", "subject": "CARD_1234"},
                            "t2": {
                                "status": "suspended",
                                "subject": "CARD_5678",
                                "resume_point": "await_reply",
                            },
                        },
                    },
                },
            ),
        ],
    ),
    # 9. query_limit happy path
    Scenario(
        id="query_limit",
        auth="L1",
        turns=[
            TurnSpec(
                "尾号五六七八那张卡可用额度是多少",
                gold={
                    "intent": "query_limit",
                    "slots": {"card_no": "5678"},
                    "subject": "CARD_5678",
                    "subject_evidence": "explicit",
                    "ambiguity_slots": [],
                    "action": "answer",
                    "tool": "query_limit",
                    "tool_args": {"card_no": "5678"},
                    "template": "limit_summary",
                    "output_contains": ["可用额度五万元整", "总额度十万元整"],
                    "fact_bindings": {
                        "五万元整": "t1.result.available_limit",
                        "十万元整": "t1.result.total_limit",
                    },
                    "atomic": [False, True, False],
                    "state": {
                        "active_subject": "CARD_5678",
                        "tasks": {"t1": {"status": "active", "subject": "CARD_5678"}},
                    },
                },
            )
        ],
    ),
    # 10. Tool failure twice -> escalate to human
    Scenario(
        id="tool_failure_escalate",
        auth="L1",
        tools_config={"bills": {}},
        turns=[
            TurnSpec(
                "查一下尾号五六七八那张卡本期账单",
                gold={
                    "intent": "query_bill",
                    "slots": {"card_no": "5678", "bill_type": "current"},
                    "subject": "CARD_5678",
                    "subject_evidence": "explicit",
                    "ambiguity_slots": [],
                    "action": "retry_notice",
                    "output_contains": ["我再帮您确认"],
                    "state": {
                        "active_subject": "CARD_5678",
                        "tasks": {"t1": {"status": "active", "subject": "CARD_5678"}},
                    },
                },
            ),
            TurnSpec(
                "查一下尾号五六七八那张卡本期账单",
                gold={
                    "action": "escalate",
                    "escalate_reason": "repeated_tool_failure",
                    "output_contains": ["人工专员"],
                    "state": {
                        "active_subject": "CARD_5678",
                        "tasks": {"t1": {"status": "active", "subject": "CARD_5678"}},
                    },
                },
            ),
        ],
    ),
    # 11. report_loss success at L2, subject-derived template (no tool facts)
    Scenario(
        id="report_loss_l2",
        auth="L2",
        turns=[
            TurnSpec(
                "我要挂失，尾号五六七八那张卡",
                gold={
                    "intent": "report_loss",
                    "slots": {"card_no": "5678"},
                    "subject": "CARD_5678",
                    "subject_evidence": "explicit",
                    "ambiguity_slots": [],
                    "action": "answer",
                    "tool": "report_loss",
                    "tool_args": {"card_no": "5678"},
                    "inferred": {},
                    "template": "loss_reported",
                    "output_contains": ["已为您办理挂失", "尾号五六七八这张卡将停止使用"],
                    "fact_bindings": {},
                    "atomic": [False, True, False],
                    "state": {
                        "active_subject": "CARD_5678",
                        "tasks": {"t1": {"status": "active", "subject": "CARD_5678"}},
                    },
                },
            )
        ],
    ),
]


def main() -> int:
    report = run_evaluation(SCENARIOS)
    print(report.format_table())
    if "--json" in sys.argv:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
