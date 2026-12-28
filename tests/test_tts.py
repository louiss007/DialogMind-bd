import unittest

from dialog_brain import (
    DecisionLayer,
    GenerationLayer,
    GenerationResult,
    MockTools,
    MockTTS,
    Orchestrator,
    OutputSegment,
    TTSCancelledError,
    TTSError,
    TTSStreamError,
    UnderstandingLayer,
    chunks_to_pcm,
    synthesize_generation,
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


class MockTTSTests(unittest.TestCase):
    def test_start_required_and_empty_text(self):
        tts = MockTTS()
        with self.assertRaises(TTSError):
            list(tts.synthesize_segment(0, "你好"))
        tts.start("turn-1", sample_rate=8000, voice="female")
        self.assertTrue(tts.started)
        self.assertEqual(tts.turn_id, "turn-1")
        self.assertEqual(list(tts.synthesize_segment(0, "")), [])
        self.assertEqual(list(tts.finish()), [])
        tts.close()
        self.assertTrue(tts.closed)

    def test_segment_chunks_contract(self):
        tts = MockTTS(ms_per_char=100.0, chunk_ms=100.0)
        tts.start("turn-1", sample_rate=8000, voice="female")
        # 6 chars * 100ms = 600ms = 4800 samples; 100ms chunks = 800 samples
        chunks = list(tts.synthesize_segment(1, "尾号五六七八", atomic=True))
        self.assertEqual(len(chunks), 6)
        for chunk in chunks:
            self.assertEqual(chunk.segment_index, 1)
            self.assertEqual(chunk.turn_id, "turn-1")
            self.assertEqual(chunk.text, "尾号五六七八")
            self.assertTrue(chunk.atomic)
            self.assertEqual(chunk.sample_rate, 8000)
            self.assertEqual(chunk.provider, "mock")
            self.assertEqual(chunk.num_samples, 800)
            self.assertEqual(len(chunk.audio), 1600)
            self.assertEqual(len(chunk.audio) % 2, 0)
        self.assertEqual([c.is_final for c in chunks], [False, False, False, False, False, True])
        self.assertEqual(tts.segments_synthesized, 1)
        self.assertEqual(tts.chunks_emitted, 6)
        self.assertEqual(tts.voice, "female")

    def test_sample_rate_voice_and_chunking_options(self):
        tts = MockTTS(ms_per_char=50.0, chunk_ms=100.0)
        tts.start("turn-2", sample_rate=16000, voice="male")
        chunks = list(tts.synthesize_segment(0, "你好世界", atomic=False))
        # 4 chars * 50ms = 200ms -> at 16k: 3200 samples -> 2 chunks of 1600 samples
        self.assertEqual([c.num_samples for c in chunks], [1600, 1600])
        self.assertTrue(all(c.sample_rate == 16000 for c in chunks))
        self.assertEqual(tts.voice, "male")

    def test_cancel_blocks_subsequent_segments(self):
        tts = MockTTS()
        tts.start("turn-3")
        first = list(tts.synthesize_segment(0, "第一句"))
        self.assertTrue(first)
        tts.cancel()
        with self.assertRaises(TTSCancelledError):
            list(tts.synthesize_segment(1, "第二句"))

    def test_failure_injection(self):
        tts = MockTTS(fail_on_segment=1)
        tts.start("turn-4")
        list(tts.synthesize_segment(0, "第一句"))
        with self.assertRaises(TTSStreamError):
            list(tts.synthesize_segment(1, "第二句"))

    def test_chunk_to_dict_is_json_friendly(self):
        tts = MockTTS()
        tts.start("turn-5")
        chunk = next(iter(tts.synthesize_segment(0, "你好")))
        payload = chunk.to_dict()
        self.assertIsInstance(payload["audio_b64"], str)
        self.assertGreater(payload["audio_bytes"], 0)
        self.assertEqual(payload["turn_id"], "turn-5")
        self.assertEqual(payload["segment_index"], 0)


class GenerationToTTSTests(unittest.TestCase):
    def _build_orchestrator(self):
        return Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level="L1",
        )

    def test_chain_preserves_segments_order_and_atomic(self):
        result = sample_generation()
        callback_seen = []
        tts = MockTTS(ms_per_char=100.0, chunk_ms=100.0, chunk_callback=callback_seen.append)
        chunks = synthesize_generation(result, tts, turn_id="turn-x", sample_rate=8000, voice="female")

        self.assertTrue(tts.closed)
        self.assertEqual(len(callback_seen), len(chunks))
        # segment indices strictly ordered 0,1,2, each segment's final chunk flagged
        indices = [c.segment_index for c in chunks]
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(set(indices), {0, 1, 2})
        for idx, segment in enumerate(result.segments):
            seg_chunks = [c for c in chunks if c.segment_index == idx]
            self.assertTrue(seg_chunks)
            self.assertEqual(seg_chunks[-1].is_final, True)
            self.assertTrue(all(not c.is_final for c in seg_chunks[:-1]))
            self.assertTrue(all(c.text == segment.text for c in seg_chunks))
            self.assertTrue(all(c.atomic == segment.atomic for c in seg_chunks))
            self.assertTrue(all(c.turn_id == "turn-x" for c in seg_chunks))
        # atomic segment audio is flagged; date segment too? only amount marked atomic
        self.assertTrue(any(c.atomic for c in chunks if c.segment_index == 1))
        self.assertFalse(any(c.atomic for c in chunks if c.segment_index == 0))
        # concatenated PCM is non-empty and even length
        pcm = chunks_to_pcm(chunks)
        expected_samples = sum(len(s.text) for s in result.segments) * 800
        self.assertEqual(len(pcm), expected_samples * 2)

    def test_chain_from_orchestrator_output(self):
        orch = self._build_orchestrator()
        turn = orch.handle_turn("查一下尾号一二三四那张卡本期账单", turn_id="turn-1")
        tts = MockTTS()
        chunks = synthesize_generation(turn.output, tts, turn_id=turn.turn_id)
        self.assertEqual(len(chunks) > 0, True)
        self.assertTrue(tts.closed)
        for idx, segment in enumerate(turn.output.segments):
            seg_chunks = [c for c in chunks if c.segment_index == idx]
            self.assertTrue(seg_chunks)
            self.assertEqual(seg_chunks[-1].text, segment.text)
            self.assertEqual(seg_chunks[-1].atomic, segment.atomic)
        self.assertEqual(chunks[-1].segment_index, len(turn.output.segments) - 1)
        self.assertTrue(any(c.is_final for c in chunks if c.segment_index == 1))
        # audio length tracks spoken text length
        expected_samples = sum(len(s.text) for s in turn.output.segments) * int(8000 * 0.12)
        self.assertEqual(len(chunks_to_pcm(chunks)), expected_samples * 2)

    def test_chain_closes_stream_on_error(self):
        result = sample_generation()
        tts = MockTTS(fail_on_segment=1)
        with self.assertRaises(TTSStreamError):
            synthesize_generation(result, tts, turn_id="turn-err")
        self.assertTrue(tts.closed)

    def test_synthesize_does_not_mutate_generation_result(self):
        result = sample_generation()
        before = result.to_dict()
        tts = MockTTS()
        synthesize_generation(result, tts, turn_id="turn-immutable")
        self.assertEqual(result.to_dict(), before)


if __name__ == "__main__":
    unittest.main()
