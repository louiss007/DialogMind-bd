"""Mock TTS demo: Orchestrator GenerationResult -> per-segment audio chunks.

Run: python3 tts_demo.py
"""

from __future__ import annotations

from dialog_brain import (
    DecisionLayer,
    GenerationLayer,
    MockTools,
    MockTTS,
    Orchestrator,
    UnderstandingLayer,
    chunks_to_pcm,
    synthesize_generation,
)


def main() -> None:
    orch = Orchestrator(
        tools=MockTools(),
        nlu=UnderstandingLayer(asr_confidence=0.91),
        decision=DecisionLayer(),
        generation=GenerationLayer(),
        auth_level="L1",
    )
    turn = orch.handle_turn("查一下尾号五六七八那张卡本期账单", turn_id="tts_turn_1")
    print("generation segments:")
    for seg in turn.output.segments:
        print(f"  atomic={seg.atomic!s:<5} {seg.text!r}")

    tts = MockTTS(ms_per_char=120.0, chunk_ms=100.0)
    chunks = synthesize_generation(
        turn.output, tts, turn_id=turn.turn_id, sample_rate=8000, voice="female"
    )
    print("-" * 72)
    print(f"tts provider={tts.provider} voice={tts.voice} closed={tts.closed}")
    for chunk in chunks:
        print(
            f"  seg={chunk.segment_index} final={chunk.is_final!s:<5} "
            f"atomic={chunk.atomic!s:<5} samples={chunk.num_samples:>4} "
            f"bytes={len(chunk.audio):>5} text={chunk.text!r}"
        )
    pcm = chunks_to_pcm(chunks)
    print("-" * 72)
    print(
        f"chunks={len(chunks)} total_pcm_bytes={len(pcm)} "
        f"total_duration_ms={len(pcm) / 2 / 8000 * 1000:.0f}"
    )


if __name__ == "__main__":
    main()
