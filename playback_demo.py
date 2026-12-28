"""PlaybackController demo: atomic barge-in + ASR/AEC coordination.

Run: python3 playback_demo.py
"""

from __future__ import annotations

from dialog_brain import (
    ASRResult,
    DecisionLayer,
    EchoCoordinator,
    GenerationLayer,
    GenerationResult,
    MockTools,
    MockTTS,
    Orchestrator,
    OutputSegment,
    PlaybackController,
    UnderstandingLayer,
)


class PrintSink:
    def __init__(self, on_write=None):
        self.chunks = []
        self.stop_calls = 0
        self.on_write = on_write

    def write(self, chunk):
        self.chunks.append(chunk)
        if self.on_write is not None:
            self.on_write(chunk)

    def stop(self):
        self.stop_calls += 1


class DemoAEC:
    """Toy AEC: records reference signal and suppresses mic while echo is active."""

    def __init__(self):
        self.reference_chunks = 0
        self.reference_bytes = 0
        self.mic_frames = 0

    def feed_reference(self, pcm, sample_rate):
        self.reference_chunks += 1
        self.reference_bytes += len(pcm)

    def process_mic(self, pcm, sample_rate):
        self.mic_frames += 1
        # Suppress residual echo: keep only every other sample amplitude (demo).
        return bytes(len(pcm))

    def reset(self):
        pass


class DemoASR:
    def __init__(self, results):
        self.results = list(results)

    def push_audio(self, chunk):
        return self.results


def build_turn():
    orch = Orchestrator(
        tools=MockTools(),
        nlu=UnderstandingLayer(asr_confidence=0.91),
        decision=DecisionLayer(),
        generation=GenerationLayer(),
        auth_level="L1",
    )
    return orch.handle_turn("查一下尾号五六七八那张卡本期账单", turn_id="pb_turn_1")


def scenario_non_atomic_barge_in(result):
    print("=" * 72)
    print("场景 A：非 atomic 分句处插话 → 立即停止（chunk 边界）")
    aec = DemoAEC()
    sink = PrintSink()
    controller = PlaybackController(sink)
    echo = EchoCoordinator(controller, aec=aec, mode="aec")
    triggered = {"done": False}
    mic_frame = b"\x01\x00" * 80

    def on_write(chunk):
        if chunk.segment_index != 0 or triggered["done"]:
            return
        triggered["done"] = True
        cleaned = echo.process_mic(mic_frame, 8000)
        print(
            f"  [AEC] reference_chunks={aec.reference_chunks} "
            f"mic_frame={len(mic_frame)}B -> cleaned={len(cleaned)}B"
        )
        asr_results = echo.route_mic_frame(
            DemoASR([ASRResult(text="等一下，我先问别的", confidence=0.92, is_final=False)]),
            mic_frame,
            8000,
        )
        print(f"  [ASR] partial={asr_results[0].text!r} -> barge-in 已请求")

    sink.on_write = on_write
    tts = MockTTS()
    playback = controller.play_generation(
        result, tts, turn_id="pb_non_atomic", sample_rate=8000
    )
    print(f"  status={playback.status} interrupted={playback.interrupted}")
    print(
        f"  chunks_played={playback.chunks_played} "
        f"segments_completed={playback.segments_completed}/{playback.segments_total} "
        f"tts_cancelled={tts.cancelled} sink_stop_calls={sink.stop_calls}"
    )
    print(f"  position={playback.interrupted_at.to_dict() if playback.interrupted_at else None}")
    print(
        f"  AEC reference_chunks={echo.reference_chunks} "
        f"reference_bytes={echo.reference_bytes} mic_frames={echo.mic_frames}"
    )


def scenario_atomic_barge_in(result):
    print("=" * 72)
    print("场景 B：atomic 分句播放中插话 → 等整句播完再停，后续分句丢弃")
    sink = PrintSink()
    controller = PlaybackController(sink)
    triggered = {"done": False}
    atomic_index = next(
        (i for i, seg in enumerate(result.segments) if seg.atomic), None
    )
    if atomic_index is None:
        print("  （当前生成结果没有 atomic 分句，跳过）")
        return

    def on_write(chunk):
        if chunk.segment_index == atomic_index and not triggered["done"]:
            triggered["done"] = True
            controller.request_barge_in(
                reason="user_speech", text="我插话", source="gateway_vad"
            )
            print(
                f"  barge-in 到达：当前正在播放 atomic 分句 "
                f"[{chunk.segment_index}] {chunk.text!r}"
            )

    sink.on_write = on_write
    playback = controller.play_generation(
        result, MockTTS(), turn_id="pb_atomic", sample_rate=8000
    )
    played_segments = sorted({c.segment_index for c in sink.chunks})
    print(f"  status={playback.status} deferred_barge_in={playback.deferred_barge_in}")
    print(
        f"  played_segments={played_segments} "
        f"segments_completed={playback.segments_completed}/{playback.segments_total} "
        f"sink_stop_calls={sink.stop_calls}"
    )
    last = sink.chunks[-1]
    print(
        f"  last_chunk: seg={last.segment_index} atomic={last.atomic} "
        f"is_final={last.is_final} text={last.text!r}"
    )
    print(f"  position={playback.interrupted_at.to_dict() if playback.interrupted_at else None}")


def scenario_half_duplex():
    print("=" * 72)
    print("场景 C：半双工门控（无 AEC）：播放期间与回声尾音内静音 ASR 输入")
    sink = PrintSink()
    controller = PlaybackController(sink)
    echo = EchoCoordinator(controller, mode="half_duplex", echo_tail_ms=100.0)
    mic_frame = b"\x01\x00" * 80  # 10ms @ 8k
    observed = {}

    def on_write(chunk):
        if not observed:
            observed["during"] = echo.process_mic(mic_frame, 8000)
            observed["asr_barge"] = echo.feed_asr_result(
                ASRResult(text="插话", confidence=0.9, is_final=False)
            )

    sink.on_write = on_write
    result = GenerationResult(
        segments=[OutputSegment("第一句。", atomic=False)]
    )
    playback = controller.play_generation(
        result, MockTTS(), turn_id="pb_half", sample_rate=8000
    )
    after = echo.process_mic(mic_frame, 8000)
    print(f"  playback={playback.status} during_playback_gated={observed['during'] == bytes(len(mic_frame))}")
    print(f"  asr_barge_in_blocked={observed['asr_barge'] is False} tail_gated={after == bytes(len(mic_frame))}")


def main() -> int:
    turn = build_turn()
    print("生成分句（atomic 标记遵循生成层）：")
    for idx, seg in enumerate(turn.output.segments):
        print(f"  [{idx}] atomic={seg.atomic!s:<5} {seg.text!r}")
    scenario_non_atomic_barge_in(turn.output)
    scenario_atomic_barge_in(turn.output)
    scenario_half_duplex()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
