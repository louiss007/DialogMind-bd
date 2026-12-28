"""Live smoke test for the DeepSeek adapters (requires DEEPSEEK_API_KEY).

Run: python3 llm_demo.py
"""

from __future__ import annotations

import json
import sys

from dialog_brain import (
    Action,
    DeepSeekAPIError,
    DeepSeekConfig,
    DeepSeekGenerator,
    DeepSeekPlanner,
    DeepSeekUnderstander,
    MockTools,
    Orchestrator,
    build_deepseek_components,
)


def direct_adapter_smoke(client) -> None:
    print("== 直接调用三个适配器 ==")

    print("\n[① 理解层 LLM 抽取]")
    text = "帮我看看尾号五六七八那张卡还欠着多少钱吧"
    raw = DeepSeekUnderstander(client).extract(text, {"active_subject": None})
    print("  utterance =", text)
    print("  raw json  =", json.dumps(raw, ensure_ascii=False))

    print("\n[③ 决策层慢路径 planner]")
    summary = {
        "active_subject": "CARD_5678",
        "active_task": {
            "task_id": "t1",
            "type": "apply_refund",
            "subject": "CARD_5678",
            "slots": {"order_no": "A123456", "amount": "30000"},
        },
        "suspended_tasks": [],
    }
    candidates = [
        Action(
            action="call_tool",
            tool="apply_refund",
            args={"card_no": "5678", "order_no": "A123456", "amount": 30000},
            reason="candidate",
        ).to_dict(),
        Action(action="escalate", reason="user_requested_human", handoff="human").to_dict(),
    ]
    choice = DeepSeekPlanner(client).choose(summary, candidates)
    print("  choice    =", json.dumps(choice, ensure_ascii=False))

    print("\n[④ 生成层 LLM 兜底]")
    action = Action(
        action="answer",
        fact_refs=["t2.result.bill_amount", "t2.result.due_date"],
        template=None,
    )
    fact_pool = {
        "card_tail_spoken": "五六七八",
        "bill_amount_spoken": "一千一百五十元整",
        "due_date_spoken": "十二月二十五号",
    }
    segments = DeepSeekGenerator(client).generate(action, fact_pool)
    print("  segments  =", json.dumps(segments, ensure_ascii=False))


def orchestrator_smoke(client, nlu, decision, generation) -> None:
    print("\n== Orchestrator（规则未命中时走真实 LLM） ==")
    orch = Orchestrator(
        tools=MockTools(),
        nlu=nlu,
        decision=decision,
        generation=generation,
        auth_level="L1",
    )
    result = orch.handle_turn("帮我看看尾号五六七八那张卡还欠着多少钱吧", turn_id="llm1")
    print("  intent    =", result.frame.intent.to_dict())
    print("  slots     =", [s.to_dict() for s in result.frame.slots])
    print("  subject   =", result.frame.subject.to_dict() if result.frame.subject else None)
    print("  ambiguity =", result.frame.ambiguity)
    print("  action    =", json.dumps(result.action.to_dict(), ensure_ascii=False))
    print("  output    =", result.output.trace_text)
    print("  bindings  =", json.dumps(result.output.fact_bindings, ensure_ascii=False))
    for item in result.trace:
        print(f"  {item['step']:<16} {item['ms']:>8.1f} ms")


def main() -> int:
    try:
        config = DeepSeekConfig.from_env()
    except DeepSeekAPIError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2

    print(
        f"model={config.model} base_url={config.base_url} "
        f"api_key={'set' if config.api_key else 'missing'}"
    )
    client, nlu, decision, generation = build_deepseek_components(config)
    try:
        direct_adapter_smoke(client)
        orchestrator_smoke(client, nlu, decision, generation)
    except DeepSeekAPIError as exc:
        print(f"DeepSeek API 调用失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
