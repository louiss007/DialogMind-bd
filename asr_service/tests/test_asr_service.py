import json
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr_service import (  # noqa: E402
    ASREngine,
    CTCDecoder,
    ConfidenceCalibrator,
    DialogMindASRStream,
    EnergyVAD,
    FbankConfig,
    FbankExtractor,
    OnnxModelConfig,
    PostProcessor,
    ScriptedBackend,
    ScriptedUtterance,
    ServiceConfig,
    VADConfig,
    chinese_to_int,
    compute_ece,
    pcm16_bytes_to_float32,
    resample_linear,
)
from asr_service.audio import float32_to_pcm16_bytes  # noqa: E402
from asr_service.backends.onnx_ctc import OnnxCTCBackend  # noqa: E402
from asr_service.config import FbankConfig as FeatureConfig  # noqa: E402
from asr_service.features import FbankExtractor as FeatureExtractor  # noqa: E402
from asr_service.vad import EnergyVAD as VAD  # noqa: E402


def tone_pcm(duration_s=0.5, sample_rate=8000, freq=440.0, amp=0.3) -> bytes:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    return float32_to_pcm16_bytes(amp * np.sin(2 * np.pi * freq * t))


def silence_pcm(duration_s=0.5, sample_rate=8000) -> bytes:
    return float32_to_pcm16_bytes(np.zeros(int(sample_rate * duration_s), dtype=np.float32))


class AudioFeatureTests(unittest.TestCase):
    def test_pcm_roundtrip_and_resample(self):
        samples = np.array([0.0, 0.5, -0.5], dtype=np.float32)
        decoded = pcm16_bytes_to_float32(float32_to_pcm16_bytes(samples))
        self.assertEqual(decoded.shape, samples.shape)
        self.assertAlmostEqual(float(decoded[1]), 0.5, places=3)
        resampled = resample_linear(np.ones(800, dtype=np.float32), 8000, 16000)
        self.assertEqual(resampled.shape, (1600,))

    def test_fbank_shape_and_determinism(self):
        cfg = FbankConfig(sample_rate=8000, n_mels=80, n_fft=512)
        pcm = tone_pcm(duration_s=0.5)
        ex1 = FbankExtractor(cfg)
        feats1 = ex1.accept_pcm(pcm)
        self.assertEqual(feats1.shape[0], 80)
        self.assertGreater(feats1.shape[1], 40)
        self.assertTrue(np.isfinite(feats1).all())
        ex2 = FbankExtractor(cfg)
        feats2 = ex2.accept_pcm(pcm)
        np.testing.assert_allclose(feats1, feats2)

    def test_fbank_streaming_matches_batch(self):
        cfg = FbankConfig(sample_rate=8000, n_mels=40, n_fft=256)
        pcm = tone_pcm(duration_s=0.3)
        batch = FbankExtractor(cfg).accept_pcm(pcm)
        streamer = FbankExtractor(cfg)
        chunks = []
        step = 320  # 40ms chunks
        raw = np.frombuffer(pcm, dtype="<i2")
        for i in range(0, raw.size, step):
            chunks.append(streamer.accept_pcm(raw[i : i + step].astype("<i2").tobytes()))
        streamed = np.concatenate([c for c in chunks if c.shape[1] > 0], axis=1)
        self.assertEqual(streamed.shape, batch.shape)
        np.testing.assert_allclose(streamed, batch, atol=1e-4)


class VADTests(unittest.TestCase):
    def setUp(self):
        self.cfg = VADConfig(frame_ms=20, energy_threshold_db=-40, min_speech_ms=100, min_silence_ms=300)
        self.vad = EnergyVAD(self.cfg, 8000)
        self.frame_samples = 160

    def _run_frames(self, samples):
        events = []
        for idx in range(0, samples.size, self.frame_samples):
            frame = samples[idx : idx + self.frame_samples]
            if frame.size < self.frame_samples:
                break
            ev = self.vad.push(frame, idx * 1000.0 / 8000)
            if ev is not None:
                events.append(ev)
        return events

    def test_speech_start_and_endpoint(self):
        tone = np.frombuffer(tone_pcm(duration_s=0.4), dtype="<i2").astype(np.float32) / 32768
        silence = np.zeros(int(8000 * 0.4), dtype=np.float32)
        events = self._run_frames(np.concatenate([tone, silence]))
        types = [e.type for e in events]
        self.assertEqual(types, ["speech_start", "speech_end"])
        self.assertAlmostEqual(events[0].start_ms, 0.0)
        self.assertAlmostEqual(events[1].end_ms, 400.0, delta=20.0)

    def test_short_burst_discarded(self):
        tone = np.frombuffer(tone_pcm(duration_s=0.05), dtype="<i2").astype(np.float32) / 32768
        silence = np.zeros(int(8000 * 0.4), dtype=np.float32)
        events = self._run_frames(np.concatenate([tone, silence]))
        self.assertEqual(events[-1].type, "speech_discard")

    def test_flush_finalizes_active_speech(self):
        tone = np.frombuffer(tone_pcm(duration_s=0.4), dtype="<i2").astype(np.float32) / 32768
        self._run_frames(tone)
        event = self.vad.flush(400.0)
        self.assertIsNotNone(event)
        self.assertEqual(event.type, "speech_end")
        self.assertAlmostEqual(event.end_ms, 400.0, delta=20.0)


class DecoderTests(unittest.TestCase):
    def test_ctc_collapse_and_blank(self):
        vocab = ["<blank>", "a", "b"]
        probs = np.zeros((7, 3), dtype=np.float32)
        for frame, token in enumerate([0, 1, 1, 0, 2, 2, 1]):
            probs[frame, token] = 0.9
            probs[frame, (token + 1) % 3] = 0.05
            probs[frame, (token + 2) % 3] = 0.05
        hyp = CTCDecoder(vocab, blank_id=0).decode_probs(probs)
        self.assertEqual(hyp.text, "aba")
        self.assertEqual(hyp.tokens, [1, 2, 1])
        self.assertAlmostEqual(hyp.confidence, 0.9, places=3)

    def test_ctc_logits_and_empty(self):
        vocab = ["<blank>", "x"]
        logits = np.array([[0.0, 5.0], [5.0, 0.0]])
        hyp = CTCDecoder(vocab).decode_logits(logits)
        self.assertEqual(hyp.text, "x")
        self.assertEqual(CTCDecoder(vocab).decode_probs(np.zeros((0, 2))).text, "")


class PostProcessTests(unittest.TestCase):
    def test_chinese_to_int(self):
        self.assertEqual(chinese_to_int("三百"), 300)
        self.assertEqual(chinese_to_int("十"), 10)
        self.assertEqual(chinese_to_int("二十五"), 25)
        self.assertEqual(chinese_to_int("一千一百五十"), 1150)
        self.assertIsNone(chinese_to_int(""))

    def test_itn_amount_tail_date(self):
        pp = PostProcessor(enable_itn=True)
        self.assertEqual(pp.process("尾号五六七八本期应还三百元"), "尾号5678本期应还300元")
        self.assertEqual(pp.process("最后还款日是十二月二十五号"), "最后还款日是12月25号")

    def test_normalization_without_itn(self):
        pp = PostProcessor(enable_itn=False)
        self.assertEqual(pp.process("  查一下 账单  "), "查一下账单")
        self.assertEqual(pp.process("尾号１２３４"), "尾号1234")


class CalibrationTests(unittest.TestCase):
    def test_temperature_scaling(self):
        cal = ConfidenceCalibrator(temperature=2.0)
        self.assertAlmostEqual(cal.calibrate(0.8), 0.6667, places=3)
        self.assertEqual(ConfidenceCalibrator(1.0).calibrate(0.8), 0.8)

    def test_ece(self):
        self.assertAlmostEqual(compute_ece([1.0, 1.0], [True, True]), 0.0)
        self.assertAlmostEqual(compute_ece([0.9, 0.9], [True, True]), 0.1, places=6)
        self.assertEqual(compute_ece([], []), 0.0)


class EngineTests(unittest.TestCase):
    def _config(self, utterances, **kwargs):
        vad = VADConfig(frame_ms=20, energy_threshold_db=-40, min_speech_ms=100, min_silence_ms=300)
        return ServiceConfig(
            sample_rate=8000,
            backend="scripted",
            scripted_utterances=utterances,
            vad=vad,
            **kwargs,
        )

    def test_single_utterance_partials_and_final(self):
        cfg = self._config(
            [{"text": "查一下尾号五六七八那张卡本期账单", "confidence": 0.91, "frames_per_char": 4}]
        )
        engine = ASREngine(cfg)
        session = engine.create_session("s1")
        audio = tone_pcm(duration_s=0.5) + silence_pcm(duration_s=0.4)
        results = session.push_audio(audio)
        partials = [r for r in results if not r.is_final]
        finals = [r for r in results if r.is_final]
        self.assertGreaterEqual(len(partials), 1)
        self.assertEqual(len(finals), 1)
        final = finals[0]
        self.assertEqual(final.text, "查一下尾号五六七八那张卡本期账单")
        self.assertAlmostEqual(final.confidence, 0.91, places=3)
        self.assertEqual(final.session_id, "s1")
        self.assertEqual(final.turn_id, "asr_t1")
        self.assertEqual(final.timestamps[0]["start_ms"], 0.0)
        self.assertAlmostEqual(final.timestamps[0]["end_ms"], 500.0, delta=20.0)
        payload = partials[0].to_dict()
        self.assertEqual(payload["type"], "partial")
        self.assertFalse(payload["is_final"])
        self.assertEqual(final.to_dict()["type"], "final")

    def test_two_turns_and_finish_stream(self):
        cfg = self._config(
            [
                {"text": "查一下尾号一二三四那张卡本期账单", "confidence": 0.93},
                {"text": "哦对了，尾号五六七八那张卡要还多少？", "confidence": 0.88},
            ]
        )
        session = ASREngine(cfg).create_session("s2")
        audio = (
            tone_pcm(0.4) + silence_pcm(0.4) + tone_pcm(0.4, freq=550.0) + silence_pcm(0.4)
        )
        results = session.push_audio(audio)
        finals = [r for r in results if r.is_final]
        self.assertEqual([r.text for r in finals], [
            "查一下尾号一二三四那张卡本期账单",
            "哦对了，尾号五六七八那张卡要还多少？",
        ])
        self.assertEqual([r.turn_id for r in finals], ["asr_t1", "asr_t2"])
        self.assertEqual(session.finish_stream(), [])

    def test_short_noise_produces_no_final(self):
        cfg = self._config([{"text": "不应该出现", "confidence": 0.9}])
        session = ASREngine(cfg).create_session("s3")
        audio = tone_pcm(duration_s=0.04) + silence_pcm(0.4)
        results = session.push_audio(audio)
        self.assertEqual([r for r in results if r.is_final], [])
        self.assertEqual(session._turn_index, 1)

    def test_finish_stream_flushes_active_utterance(self):
        cfg = self._config([{"text": "查一下尾号五六七八那张卡本期账单", "confidence": 0.9}])
        session = ASREngine(cfg).create_session("s4")
        partial_results = session.push_audio(tone_pcm(duration_s=0.5))
        self.assertFalse(any(r.is_final for r in partial_results))
        finals = session.finish_stream()
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0].text, "查一下尾号五六七八那张卡本期账单")

    def test_itn_config_applied(self):
        cfg = self._config(
            [{"text": "尾号五六七八本期应还三百元", "confidence": 0.9}],
            enable_itn=True,
        )
        session = ASREngine(cfg).create_session("s5")
        results = session.push_audio(tone_pcm(0.4) + silence_pcm(0.4))
        finals = [r for r in results if r.is_final]
        self.assertEqual(finals[0].text, "尾号5678本期应还300元")

    def test_session_lifecycle(self):
        cfg = self._config([])
        engine = ASREngine(cfg)
        session = engine.create_session("s6")
        with self.assertRaises(ValueError):
            engine.create_session("s6")
        self.assertIs(engine.get_session("s6"), session)
        engine.close_session("s6")
        self.assertIsNone(engine.get_session("s6"))
        self.assertTrue(session.closed)

    def test_onnx_backend_requires_model(self):
        with self.assertRaises(FileNotFoundError):
            OnnxCTCBackend(OnnxModelConfig(model_path="/nonexistent.onnx", vocab_path="/nonexistent.json"))


class DialogMindIntegrationTests(unittest.TestCase):
    def test_dialog_mind_consumes_self_hosted_stream(self):
        from dialog_brain import (
            DecisionLayer,
            GenerationLayer,
            MockTools,
            Orchestrator,
            UnderstandingLayer,
        )

        vad = VADConfig(frame_ms=20, energy_threshold_db=-40, min_speech_ms=100, min_silence_ms=300)
        cfg = ServiceConfig(
            sample_rate=8000,
            backend="scripted",
            scripted_utterances=[
                {"text": "查一下尾号一二三四那张卡本期账单", "confidence": 0.93},
                {"text": "哦对了，尾号五六七八那张卡要还多少？", "confidence": 0.88},
            ],
            vad=vad,
        )
        orch = Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level="L1",
        )
        stream = DialogMindASRStream(cfg)
        audio = tone_pcm(0.4) + silence_pcm(0.4) + tone_pcm(0.4, freq=550.0) + silence_pcm(0.4)
        chunks = [audio[i : i + 3200] for i in range(0, len(audio), 3200)]
        turns = orch.consume_asr_stream(stream, chunks)
        self.assertEqual(len(turns), 2)
        r1, r2 = turns
        self.assertEqual(r2.state.task("t1").status, "suspended")
        self.assertEqual(r2.state.task("t2").status, "active")
        self.assertEqual(
            [s.text for s in r2.output.segments],
            [
                "尾号五六七八这张卡，",
                "本期应还一千一百五十元整，",
                "最后还款日是十二月二十五号。",
            ],
        )
        self.assertEqual(r2.frame.asr["confidence"], 0.88)
        self.assertEqual(
            r2.output.fact_bindings,
            {
                "一千一百五十元整": "t2.result.bill_amount",
                "十二月二十五号": "t2.result.due_date",
            },
        )


class ServerTests(unittest.TestCase):
    def _config(self):
        vad = VADConfig(frame_ms=20, energy_threshold_db=-40, min_speech_ms=100, min_silence_ms=300)
        return ServiceConfig(
            sample_rate=8000,
            backend="scripted",
            scripted_utterances=[{"text": "查一下尾号五六七八那张卡本期账单", "confidence": 0.9}],
            vad=vad,
        )

    def test_websocket_stream(self):
        from fastapi.testclient import TestClient
        from asr_service.server import create_app

        client = TestClient(create_app(self._config()))
        audio = tone_pcm(0.4) + silence_pcm(0.4)
        messages = []
        with client.websocket_connect("/v1/asr/stream") as ws:
            ws.send_json({"session_id": "ws1", "sample_rate": 8000, "hotwords": ["尾号"]})
            ready = ws.receive_json()
            self.assertEqual(ready["type"], "ready")
            self.assertEqual(ready["session_id"], "ws1")
            ws.send_bytes(audio)
            ws.send_json({"type": "eos"})
            from starlette.websockets import WebSocketDisconnect

            try:
                while True:
                    messages.append(ws.receive_json())
            except WebSocketDisconnect:
                pass
        finals = [m for m in messages if m.get("type") == "final"]
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]["text"], "查一下尾号五六七八那张卡本期账单")
        self.assertEqual(finals[0]["session_id"], "ws1")
        self.assertEqual(finals[0]["turn_id"], "asr_t1")

    def test_http_transcribe(self):
        from fastapi.testclient import TestClient
        from asr_service.server import create_app

        client = TestClient(create_app(self._config()))
        audio = tone_pcm(0.4) + silence_pcm(0.4)
        resp = client.post("/v1/asr/transcribe", content=audio)
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["results"][0]["text"], "查一下尾号五六七八那张卡本期账单")

    def test_auth_token(self):
        from fastapi.testclient import TestClient
        from asr_service.server import create_app

        cfg = self._config()
        cfg.auth_token = "secret"
        client = TestClient(create_app(cfg))
        resp = client.post("/v1/asr/transcribe", content=tone_pcm(0.4))
        self.assertIn("error", resp.json())
        resp2 = client.post(
            "/v1/asr/transcribe",
            content=tone_pcm(0.4) + silence_pcm(0.4),
            headers={"Authorization": "Bearer secret"},
        )
        self.assertEqual(len(resp2.json()["results"]), 1)
        self.assertEqual(client.get("/healthz").json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
