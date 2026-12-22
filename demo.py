"""End-to-end demo reproducing the document's two-turn trace.

Run: python3 demo.py
"""

from __future__ import annotations

import json

from dialog_brain import (
    DecisionLayer,
    GenerationLayer,
    MockTools,
    Orchestrator,
    UnderstandingLayer,
)


def show_turn(result) -> None:
    print("=" * 78)
    print(f"[{result.turn_id}] user: {result.frame.raw_text}")
    print("-" * 78)

    frame = result.frame
    print("① 理解层")
    print(
        "  intent =",
        f"{frame.intent.name}({frame.intent.confidence})",
        "| subject =",
        frame.subject.to_dict() if frame.subject else None,
    )
    print("  slots =", [s.to_dict() for s in frame.slots])
    print("  ambiguity =", frame.ambiguity)

    print("② 状态层")
    for task in result.state.tasks:
        print(
            f"  {task.task_id} type={task.type} subject={task.subject} "
            f"status={task.status} slots={{{', '.join(f'{k}={v.normalized}' for k, v in task.slots.items())}}} "
            f"resume_point={task.resume_point}"
        )
    print(
        "  subject_context =",
        result.state.subject_context.to_dict(),
        "| version =",
        result.state.version,
    )

    print("③ 决策层")
    print("  action =", json.dumps(result.action.to_dict(), ensure_ascii=False))
    for item in result.trace:
        if item["step"].startswith("③") and "action" in item["detail"]:
            if item["detail"] != result.action.to_dict():
                print(f"  [{item['step']}] =", json.dumps(item["detail"], ensure_ascii=False))

    print("④ 生成层")
    for seg in result.output.segments:
        mark = " [atomic]" if seg.atomic else ""
        print(f"  {seg.text!r}{mark}")
    print("  fact_bindings =", json.dumps(result.output.fact_bindings, ensure_ascii=False))
    print("  朗读文本 =", result.output.text)

    print("trace")
    for item in result.trace:
        print(f"  {item['step']:<16} {item['ms']:>8.3f} ms")
    print(f"  total            {result.latency_ms:>8.3f} ms")


def main() -> None:
    orchestrator = Orchestrator(
        tools=MockTools(),
        nlu=UnderstandingLayer(asr_confidence=0.91),
        decision=DecisionLayer(),
        generation=GenerationLayer(),
        auth_level="L1",
    )

    r1 = orchestrator.handle_turn("查一下尾号一二三四那张卡本期账单", turn_id="turn1")
    show_turn(r1)

    r2 = orchestrator.handle_turn("哦对了，尾号五六七八那张卡要还多少？", turn_id="turn2")
    show_turn(r2)

    r3 = orchestrator.handle_turn("我要挂失", turn_id="turn3")
    show_turn(r3)


if __name__ == "__main__":
    main()
