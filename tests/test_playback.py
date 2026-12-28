import json
import threading
import unittest

from dialog_brain import (
    ASRResult,
    CollectingSink,
    EchoCoordinator,
    GenerationResult,
    MockTTS,
    OutputSegment,
    PlaybackController,
    PlaybackError,
    TTSStreamError,
)


def sample_generation() -> GenerationResult:
    return GenerationResult(
        segments=[
            OutputSegment("尾号五六七八这张卡，", atomic=False),
            OutputSegment("本期应还一千一百五十元整，", atomic=True),
            OutputSegment("最后还款日是十二月二十五号。", atomic=False),
        ],
        fact_bindings={
            "一千一百五十元整": "t2.result.bill_amount",
            "十二月二十五号": "t2.result.due_date",
        },
    )


class CallbackSink:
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


class FakeAEC:
    def __init__(self):
        self.reference_calls = []
        self.mic_calls = []
        self.reset_calls = 0

    def feed_reference(self, pcm, sample_rate):
        self.reference_calls.append((bytes(pcm), int(sample_rate)))

    def process_mic(self, pcm, sample_rate):
        self.mic_calls.append((bytes(pcm), int(sample_rate)))
        return b"\xaa" * len(pcm)

    def reset(self):
        self.reset_calls += 1


class FakeASRStream:
    def __init__(self, events=None):
        self.events = list(events or [])
        self.received = []

    def push_audio(self, chunk):
        self.received.append(chunk)
        if self.events:
            return list(self.events.pop(0))
        return []


class HookAfterFinalTTS(MockTTS):
    """Triggers a barge-in hook after a segment's final chunk is consumed."""

    def __init__(self, hook_segment, controller, **kwargs):
        super().__init__(**kwargs)
        self.hook_segment = hook_segment
        self.controller = controller

    def synthesize_segment(self, segment_index, text, atomic=False):
        yield from super().synthesize_segment(
            segment_index, text, atomic=atomic
        )
        if segment_index == self.hook_segment:
            self.controller.request_barge_in(
                reason="gateway_barge_in", text="", source="gateway"
            )


class PlaybackControllerTests(unittest.TestCase):
    def test_play_generation_completes_in_order_and_preserves_atomic(self):
        sink = CollectingSink()
        controller = PlaybackController(sink)
        tts = MockTTS(ms_per_char=100.0, chunk_ms=100.0)
        result = sample_generation()

        playback = controller.play_generation(
            result, tts, turn_id="turn-ok", sample_rate=8000, voice="female"
        )

        self.assertEqual(playback.status, "completed")
        self.assertFalse(playback.interrupted)
        self.assertFalse(playback.barge_in_requested)
        self.assertEqual(playback.reason, "")
        self.assertEqual(playback.segments_total, 3)
        self.assertEqual(playback.segments_completed, 3)
        self.assertEqual(playback.chunks_played, len(sink.chunks))
        self.assertEqual(playback.chunks_played, sum(len(s.text) for s in result.segments))
        self.assertAlmostEqual(playback.audio_ms, playback.chunks_played * 100.0, places=1)
        self.assertTrue(tts.closed)
        self.assertFalse(tts.cancelled)
        self.assertEqual(sink.stop_calls, 0)
        self.assertFalse(controller.playing)

        # Order, turn_id, segment_index, atomic and is_final preserved.
        indices = [c.segment_index for c in sink.chunks]
        self.assertEqual(indices, sorted(indices))
        self.assertTrue(all(c.turn_id == "turn-ok" for c in sink.chunks))
        for idx, segment in enumerate(result.segments):
            seg_chunks = [c for c in sink.chunks if c.segment_index == idx]
            self.assertTrue(seg_chunks)
            self.assertTrue(seg_chunks[-1].is_final)
            self.assertTrue(all(c.atomic == segment.atomic for c in seg_chunks))
        self.assertIsNotNone(playback.position)
        self.assertEqual(playback.position.segment_index, 2)
        self.assertEqual(playback.position.chunk_index, len(result.segments[2].text) - 1)
        self.assertTrue(playback.position.chunk_is_final)
        self.assertIsNone(playback.interrupted_at)
        event_types = [e["type"] for e in playback.events]
        self.assertEqual(event_types[0], "playback_started")
        self.assertEqual(event_types[-1], "completed")
        self.assertEqual(event_types.count("segment_completed"), 3)
        json.dumps(playback.to_dict(), ensure_ascii=False)

    def test_barge_in_during_non_atomic_stops_at_chunk_boundary(self):
        result = GenerationResult(
            segments=[
                OutputSegment("第一句非原子内容比较长一些。", atomic=False),
                OutputSegment("本期应还一千一百五十元整。", atomic=True),
                OutputSegment("后面还有一句。", atomic=False),
            ]
        )
        sink = CallbackSink()
        controller = PlaybackController(sink)
        snapshots = []

        def on_write(chunk):
            if len(sink.chunks) == 1 and chunk.segment_index == 0:
                snapshots.append(
                    (
                        controller.is_playing,
                        controller.current_segment_index,
                        controller.current_atomic,
                    )
                )
                self.assertTrue(
                    controller.request_barge_in(
                        reason="user_speech", text="等一下", source="asr_partial"
                    )
                )
                # idempotent while playing
                self.assertTrue(controller.request_barge_in(reason="second"))

        sink.on_write = on_write
        tts = MockTTS(ms_per_char=100.0, chunk_ms=100.0)
        playback = controller.play_generation(
            result, tts, turn_id="turn-stop", sample_rate=8000
        )

        self.assertEqual(snapshots, [(True, 0, False)])
        self.assertEqual(playback.status, "interrupted")
        self.assertTrue(playback.interrupted)
        self.assertTrue(playback.barge_in_requested)
        self.assertFalse(playback.deferred_barge_in)
        self.assertEqual(playback.reason, "user_speech")
        self.assertEqual(playback.barge_in_reason, "user_speech")
        self.assertEqual(playback.barge_in_source, "asr_partial")
        self.assertEqual(playback.barge_in_text, "等一下")
        self.assertEqual(playback.chunks_played, 1)
        self.assertEqual(len(sink.chunks), 1)
        self.assertEqual(playback.segments_completed, 0)
        self.assertEqual(playback.segments_total, 3)
        self.assertTrue(tts.cancelled)
        self.assertTrue(tts.closed)
        self.assertEqual(tts.chunks_emitted, 1)
        self.assertEqual(sink.stop_calls, 1)
        self.assertFalse(controller.playing)

        position = playback.position
        self.assertIsNotNone(position)
        self.assertEqual(position.segment_index, 0)
        self.assertEqual(position.chunk_index, 0)
        self.assertFalse(position.atomic)
        self.assertFalse(position.chunk_is_final)
        self.assertAlmostEqual(position.elapsed_ms, 100.0, places=1)
        self.assertEqual(playback.interrupted_at.to_dict(), position.to_dict())

        types = [e["type"] for e in playback.events]
        self.assertIn("barge_in_requested", types)
        self.assertIn("interrupted", types)
        record = next(e for e in playback.events if e["type"] == "barge_in_requested")
        self.assertEqual(record["segment_index"], 0)
        self.assertFalse(record["atomic"])
        self.assertFalse(record["deferred_until_segment_end"])
        self.assertEqual(record["text"], "等一下")
        interrupted_event = next(e for e in playback.events if e["type"] == "interrupted")
        self.assertEqual(interrupted_event["reason"], "user_speech")
        self.assertFalse(interrupted_event["deferred_barge_in"])
        # no later segments were synthesized
        self.assertNotIn(1, {c.segment_index for c in sink.chunks})
        json.dumps(playback.to_dict(), ensure_ascii=False)

    def test_barge_in_during_atomic_defers_until_segment_end(self):
        result = GenerationResult(
            segments=[
                OutputSegment("你好。", atomic=False),
                OutputSegment("本期应还一千一百五十元整。", atomic=True),
                OutputSegment("最后还款日是十二月二十五号。", atomic=False),
            ]
        )
        sink = CallbackSink()
        controller = PlaybackController(sink)
        atomic_len = len(result.segments[1].text)
        triggered = {"done": False}

        def on_write(chunk):
            if chunk.segment_index == 1 and not triggered["done"]:
                triggered["done"] = True
                self.assertEqual(controller.current_segment_index, 1)
                self.assertTrue(controller.current_atomic)
                self.assertTrue(
                    controller.request_barge_in(
                        reason="user_speech", text="我先问别的", source="asr_final"
                    )
                )
                controller.request_barge_in(reason="ignored_second", text="later")

        sink.on_write = on_write
        tts = MockTTS(ms_per_char=100.0, chunk_ms=100.0)
        playback = controller.play_generation(
            result, tts, turn_id="turn-atomic", sample_rate=8000
        )

        self.assertEqual(playback.status, "interrupted")
        self.assertTrue(playback.interrupted)
        self.assertTrue(playback.deferred_barge_in)
        self.assertEqual(playback.reason, "user_speech")
        self.assertEqual(playback.barge_in_reason, "user_speech")
        self.assertEqual(playback.barge_in_text, "我先问别的")
        # segment 0 + the full atomic segment 1 played, segment 2 never started.
        self.assertEqual(playback.segments_completed, 2)
        self.assertEqual(playback.segments_total, 3)
        expected_chunks = len(result.segments[0].text) + atomic_len
        self.assertEqual(playback.chunks_played, expected_chunks)
        self.assertEqual(len(sink.chunks), expected_chunks)
        atomic_chunks = [c for c in sink.chunks if c.segment_index == 1]
        self.assertEqual(len(atomic_chunks), atomic_len)
        self.assertTrue(all(c.atomic for c in atomic_chunks))
        self.assertTrue(atomic_chunks[-1].is_final)
        self.assertNotIn(2, {c.segment_index for c in sink.chunks})
        self.assertTrue(tts.cancelled)
        self.assertTrue(tts.closed)
        self.assertEqual(tts.chunks_emitted, expected_chunks)
        self.assertEqual(sink.stop_calls, 1)

        position = playback.position
        self.assertEqual(position.segment_index, 1)
        self.assertTrue(position.atomic)
        self.assertTrue(position.chunk_is_final)
        self.assertEqual(position.chunk_index, atomic_len - 1)
        self.assertAlmostEqual(position.elapsed_ms, expected_chunks * 100.0, places=1)
        self.assertEqual(playback.interrupted_at.to_dict(), position.to_dict())

        record = next(e for e in playback.events if e["type"] == "barge_in_requested")
        self.assertEqual(record["reason"], "user_speech")
        self.assertTrue(record["deferred_until_segment_end"])
        self.assertTrue(record["atomic"])
        interrupted_event = next(e for e in playback.events if e["type"] == "interrupted")
        self.assertTrue(interrupted_event["deferred_barge_in"])

    def test_barge_in_at_segment_boundary_stops_before_next_segment(self):
        result = GenerationResult(
            segments=[
                OutputSegment("第一句。", atomic=False),
                OutputSegment("第二句。", atomic=False),
            ]
        )
        sink = CallbackSink()
        controller = PlaybackController(sink)
        tts = HookAfterFinalTTS(
            hook_segment=0, controller=controller, ms_per_char=100.0, chunk_ms=100.0
        )
        playback = controller.play_generation(
            result, tts, turn_id="turn-boundary"
        )

        self.assertEqual(playback.status, "interrupted")
        self.assertTrue(playback.interrupted)
        self.assertFalse(playback.deferred_barge_in)
        self.assertEqual(playback.barge_in_reason, "gateway_barge_in")
        self.assertEqual(playback.barge_in_source, "gateway")
        self.assertEqual(playback.segments_completed, 1)
        self.assertEqual(playback.chunks_played, len(result.segments[0].text))
        self.assertTrue(all(c.segment_index == 0 for c in sink.chunks))
        self.assertTrue(tts.cancelled)
        self.assertEqual(sink.stop_calls, 1)
        self.assertTrue(playback.position.chunk_is_final)

    def test_barge_in_when_idle_is_ignored_and_does_not_poison_next_turn(self):
        sink = CollectingSink()
        controller = PlaybackController(sink)
        self.assertFalse(controller.request_barge_in(reason="noise"))
        tts = MockTTS()
        result = GenerationResult(segments=[OutputSegment("你好。", atomic=False)])
        first = controller.play_generation(result, tts, turn_id="turn-idle-1")
        self.assertEqual(first.status, "completed")
        self.assertFalse(first.barge_in_requested)
        self.assertFalse(controller.barge_in_requested)
        self.assertFalse(controller.request_barge_in(reason="noise"))
        second = controller.play_generation(
            result, MockTTS(), turn_id="turn-idle-2"
        )
        self.assertEqual(second.status, "completed")
        self.assertEqual(second.segments_completed, 1)

    def test_play_while_playing_raises_playback_error(self):
        sink = CallbackSink()
        controller = PlaybackController(sink)
        nested_errors = []

        def on_write(chunk):
            if not nested_errors:
                try:
                    controller.play_generation(
                        GenerationResult(segments=[OutputSegment("x", atomic=False)]),
                        MockTTS(),
                        turn_id="nested",
                    )
                except PlaybackError as exc:
                    nested_errors.append(exc)

        sink.on_write = on_write
        result = GenerationResult(segments=[OutputSegment("你好。", atomic=False)])
        playback = controller.play_generation(result, MockTTS(), turn_id="outer")
        self.assertEqual(len(nested_errors), 1)
        self.assertEqual(playback.status, "completed")
        self.assertEqual(playback.turn_id, "outer")

    def test_stream_failure_stops_sink_and_closes_stream(self):
        result = sample_generation()
        sink = CallbackSink()
        controller = PlaybackController(sink)
        echo = EchoCoordinator(controller, mode="passthrough")
        tts = MockTTS(fail_on_segment=1)

        with self.assertRaises(TTSStreamError):
            controller.play_generation(result, tts, turn_id="turn-fail")

        self.assertTrue(tts.closed)
        self.assertEqual(sink.stop_calls, 1)
        self.assertFalse(controller.playing)
        self.assertEqual(echo.turns_stopped, 1)
        # Subsequent playback can proceed normally.
        playback = controller.play_generation(
            GenerationResult(segments=[OutputSegment("恢复。", atomic=False)]),
            MockTTS(),
            turn_id="turn-recover",
        )
        self.assertEqual(playback.status, "completed")

    def test_barge_in_from_another_thread_while_sink_blocks(self):
        class BlockingSink:
            def __init__(self):
                self.chunks = []
                self.stop_calls = 0
                self.entered = threading.Event()
                self.release = threading.Event()

            def write(self, chunk):
                self.chunks.append(chunk)
                self.entered.set()
                self.release.wait(timeout=2.0)

            def stop(self):
                self.stop_calls += 1

        sink = BlockingSink()
        controller = PlaybackController(sink)
        result = GenerationResult(
            segments=[
                OutputSegment("第一句比较长一些。", atomic=False),
                OutputSegment("第二句。", atomic=False),
            ]
        )
        tts = MockTTS(ms_per_char=100.0, chunk_ms=100.0)
        outcome = {}

        def run():
            outcome["playback"] = controller.play_generation(
                result, tts, turn_id="turn-thread", sample_rate=8000
            )

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(sink.entered.wait(timeout=2.0))
        self.assertTrue(controller.is_playing)
        self.assertTrue(
            controller.request_barge_in(
                reason="gateway_barge_in", text="打断", source="gateway"
            )
        )
        sink.release.set()
        worker.join(timeout=3.0)
        self.assertFalse(worker.is_alive())
        playback = outcome["playback"]
        self.assertEqual(playback.status, "interrupted")
        self.assertEqual(playback.reason, "gateway_barge_in")
        self.assertEqual(playback.barge_in_source, "gateway")
        self.assertEqual(playback.chunks_played, 1)
        self.assertEqual(len(sink.chunks), 1)
        self.assertTrue(tts.cancelled)
        self.assertEqual(sink.stop_calls, 1)
        self.assertFalse(controller.is_playing)

    def test_stale_chunks_from_other_turn_or_segment_are_dropped(self):
        from dialog_brain import TTSChunk

        class MixedStream:
            def __init__(self):
                self.started = False
                self.closed = False
                self.cancelled = False

            def start(self, turn_id, sample_rate=8000, voice=None):
                self.started = True

            def synthesize_segment(self, segment_index, text, atomic=False):
                yield TTSChunk(
                    audio=b"\x01\x00" * 80,
                    is_final=True,
                    segment_index=segment_index,
                    turn_id="old-turn",
                    text="stale",
                    atomic=atomic,
                )
                yield TTSChunk(
                    audio=b"\x02\x00" * 80,
                    is_final=True,
                    segment_index=segment_index + 1,
                    turn_id="turn-mix",
                    text="wrong segment",
                    atomic=False,
                )
                yield TTSChunk(
                    audio=b"\x03\x00" * 80,
                    is_final=True,
                    segment_index=segment_index,
                    turn_id="turn-mix",
                    text=text,
                    atomic=atomic,
                )

            def finish(self):
                return []

            def cancel(self):
                self.cancelled = True

            def close(self):
                self.closed = True

        sink = CollectingSink()
        controller = PlaybackController(sink)
        result = GenerationResult(segments=[OutputSegment("你好。", atomic=False)])
        stream = MixedStream()
        playback = controller.play_generation(result, stream, turn_id="turn-mix")
        self.assertEqual(playback.status, "completed")
        self.assertEqual(len(sink.chunks), 1)
        self.assertEqual(sink.chunks[0].text, "你好。")
        self.assertEqual(playback.chunks_played, 1)
        self.assertTrue(stream.closed)


class EchoCoordinatorTests(unittest.TestCase):
    def test_aec_mode_feeds_reference_cleans_mic_and_asr_partial_barges_in(self):
        sink = CallbackSink()
        controller = PlaybackController(sink)
        aec = FakeAEC()
        references = []
        echo = EchoCoordinator(
            controller,
            aec=aec,
            mode="aec",
            reference_callback=references.append,
            min_barge_in_confidence=0.5,
        )
        self.assertIs(controller.echo, echo)
        self.assertIs(echo.controller, controller)

        mic_frame = b"\x01\x00" * 80
        observed = {"clean": None, "low_conf": None, "high_conf": None}
        count = {"n": 0}

        def on_write(chunk):
            count["n"] += 1
            if count["n"] == 1:
                observed["clean"] = echo.process_mic(mic_frame, sample_rate=8000)
                observed["low_conf"] = echo.feed_asr_result(
                    ASRResult(text="嗯", confidence=0.2, is_final=False)
                )
                observed["high_conf"] = echo.feed_asr_result(
                    ASRResult(text="等等", confidence=0.9, is_final=False)
                )

        sink.on_write = on_write
        result = GenerationResult(
            segments=[
                OutputSegment("第一句比较长一些。", atomic=False),
                OutputSegment("第二句。", atomic=False),
            ]
        )
        tts = MockTTS(ms_per_char=100.0, chunk_ms=100.0)
        playback = controller.play_generation(result, tts, turn_id="turn-aec")

        self.assertEqual(observed["clean"], b"\xaa" * len(mic_frame))
        self.assertFalse(observed["low_conf"])
        self.assertTrue(observed["high_conf"])
        self.assertEqual(playback.status, "interrupted")
        self.assertEqual(playback.barge_in_source, "asr")
        self.assertEqual(playback.barge_in_reason, "asr_partial")
        self.assertEqual(playback.barge_in_text, "等等")
        self.assertEqual(playback.chunks_played, 1)
        self.assertEqual(sink.stop_calls, 1)

        # Every chunk written to the sink was fed as the AEC reference first.
        self.assertEqual(len(aec.reference_calls), 1)
        self.assertEqual(aec.reference_calls[0][0], sink.chunks[0].audio)
        self.assertEqual(aec.reference_calls[0][1], 8000)
        self.assertEqual(len(references), 1)
        self.assertIs(references[0], sink.chunks[0])
        self.assertEqual(echo.reference_chunks, 1)
        self.assertEqual(echo.reference_bytes, len(sink.chunks[0].audio))
        self.assertEqual(len(aec.mic_calls), 1)
        self.assertEqual(echo.mic_frames, 1)
        self.assertEqual(echo.processed_frames, 1)
        self.assertEqual(echo.turns_started, 1)
        self.assertEqual(echo.turns_stopped, 1)

        # When idle, ASR results do not request barge-in.
        self.assertFalse(
            echo.feed_asr_result(ASRResult(text="等等", confidence=0.9, is_final=True))
        )
        echo.reset()
        self.assertEqual(aec.reset_calls, 1)

    def test_half_duplex_gates_mic_during_playback_and_echo_tail(self):
        sink = CallbackSink()
        controller = PlaybackController(sink)
        references = []
        echo = EchoCoordinator(
            controller,
            mode="half_duplex",
            echo_tail_ms=100.0,
            reference_callback=references.append,
        )
        mic_frame = b"\x01\x00" * 80  # 10ms @ 8k
        during_playback = {}
        asr = FakeASRStream(
            events=[[ASRResult(text="插话", confidence=0.9, is_final=False)]]
        )

        def on_write(chunk):
            if not during_playback:
                during_playback["clean"] = echo.process_mic(mic_frame, 8000)
                during_playback["barge"] = echo.feed_asr_result(
                    ASRResult(text="插话", confidence=0.9, is_final=False)
                )
                during_playback["routed"] = echo.route_mic_frame(asr, mic_frame, 8000)

        sink.on_write = on_write
        result = GenerationResult(
            segments=[OutputSegment("第一句话。", atomic=False)]
        )
        tts = MockTTS(ms_per_char=100.0, chunk_ms=100.0)
        playback = controller.play_generation(
            result, tts, turn_id="turn-half", sample_rate=8000
        )

        self.assertEqual(playback.status, "completed")
        self.assertFalse(playback.barge_in_requested)
        self.assertEqual(during_playback["clean"], bytes(len(mic_frame)))
        self.assertFalse(during_playback["barge"])
        self.assertEqual(len(asr.received), 1)
        self.assertEqual(asr.received[0], bytes(len(mic_frame)))
        self.assertEqual(len(during_playback["routed"]), 1)
        self.assertEqual(echo.gated_frames, 2)  # process_mic + route_mic_frame
        self.assertEqual(echo.processed_frames, 0)
        self.assertEqual(echo.reference_chunks, playback.chunks_played)
        self.assertEqual(len(references), playback.chunks_played)
        self.assertEqual(echo.turns_stopped, 1)

        # 100ms echo tail @ 8k = 800 samples = 10 frames of 80 samples.
        tail_outputs = [echo.process_mic(mic_frame, 8000) for _ in range(10)]
        self.assertTrue(all(out == bytes(len(mic_frame)) for out in tail_outputs))
        self.assertEqual(echo.gated_frames, 12)
        # After the tail passes, raw mic audio flows again.
        passthrough_frame = b"\x02\x00" * 80
        self.assertEqual(echo.process_mic(passthrough_frame, 8000), passthrough_frame)
        self.assertEqual(echo.processed_frames, 1)
        self.assertFalse(
            echo.feed_asr_result(ASRResult(text="还在说", confidence=0.9, is_final=False))
        )

    def test_passthrough_mode_and_route_mic_frame_triggers_barge_in(self):
        sink = CallbackSink()
        controller = PlaybackController(sink)
        echo = EchoCoordinator(controller, mode="passthrough")
        mic_frame = b"\x03\x00" * 80
        asr = FakeASRStream(
            events=[[ASRResult(text="停一下", confidence=0.8, is_final=False)]]
        )
        routed = []

        def on_write(chunk):
            if not routed:
                routed.extend(echo.route_mic_frame(asr, mic_frame, 8000))

        sink.on_write = on_write
        result = GenerationResult(
            segments=[
                OutputSegment("第一句比较长一些。", atomic=False),
                OutputSegment("第二句。", atomic=False),
            ]
        )
        playback = controller.play_generation(
            result, MockTTS(ms_per_char=100.0, chunk_ms=100.0), turn_id="turn-pass"
        )

        self.assertEqual(echo.process_mic(mic_frame, 8000), mic_frame)
        self.assertEqual(echo.mode, "passthrough")
        self.assertEqual(asr.received, [mic_frame])
        self.assertEqual(len(routed), 1)
        self.assertEqual(routed[0].text, "停一下")
        self.assertTrue(playback.interrupted)
        self.assertEqual(playback.barge_in_reason, "asr_partial")
        self.assertEqual(playback.barge_in_source, "asr")

    def test_echo_mode_validation_and_controller_required(self):
        with self.assertRaises(ValueError):
            EchoCoordinator(mode="weird")
        with self.assertRaises(ValueError):
            EchoCoordinator(mode="aec")
        with self.assertRaises(ValueError):
            EchoCoordinator(mode="passthrough", echo_tail_ms=-1)
        with self.assertRaises(ValueError):
            PlaybackController(None)  # type: ignore[arg-type]

        # Default mode: aec when an AEC is provided, otherwise half_duplex.
        echo_aec = EchoCoordinator(aec=FakeAEC())
        self.assertEqual(echo_aec.mode, "aec")
        echo_half = EchoCoordinator()
        self.assertEqual(echo_half.mode, "half_duplex")


if __name__ == "__main__":
    unittest.main()
