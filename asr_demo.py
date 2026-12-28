"""Mock ASR stream demo (integration step 1).

Feed a scripted partial+final ASR stream into the orchestrator.
Run: python3 asr_demo.py
"""

from __future__ import annotations

from dialog_brain import (
    DecisionLayer,
    GenerationLayer,
    MockASR,
    MockTools,
    Orchestrator,
    UnderstandingLayer,
)


def main() -> None:
    orch = Orchestrator(
        tools=MockTools(),
        nlu=UnderstandingLayer(asr_confidence=0.91),
        decision=DecisionLayer(),
        generation=GenerationLayer(),
        auth_level="L1",
    )

    stream = MockASR.from_utterances(
        [
            {"text": "查一下尾号一二三四那张卡本期账单", "confidence": 0.93},
            {"text": "哦对了，尾号五六七八那张卡要还多少？", "confidence": 0.88},
        ],
        emit_partial=True,
    )

    # Audio chunks are just triggers here; MockASR replays the scripted events.
    turns = orch.consume_asr_stream(stream, [b"chunk-1", b"chunk-2", b"chunk-3", b"chunk-4"])
    print(f"ASR stream started={stream.started} closed={stream.closed}")
    print(f"partials ignored; final turns processed={len(turns)}")
    for turn in turns:
        print("=" * 72)
        print(f"[{turn.turn_id}] asr.confidence={turn.frame.asr['confidence']}")
        print("  text   :", turn.frame.raw_text)
        print("  action :", turn.action.action)
        print("  output :", turn.output.trace_text)
        print("  bindings:", turn.output.fact_bindings)
    print("=" * 72)
    print("final task states:")
    for task in orch.state.tasks:
        print(
            f"  {task.task_id} {task.type} subject={task.subject} "
            f"status={task.status} resume_point={task.resume_point}"
        )


if __name__ == "__main__":
    main()
