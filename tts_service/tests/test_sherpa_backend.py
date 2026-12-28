import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import uvicorn

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tts_service import (  # noqa: E402
    RemoteTTSStream,
    ServiceConfig,
    SherpaOnnxConfig,
    SherpaOnnxTTSBackend,
    TTSBackendError,
    TTSServiceEngine,
)
from tts_service.audio import pcm16_bytes_to_float32  # noqa: E402
from tts_service.server import create_app  # noqa: E402


class FakeAudio:
    def __init__(self, samples, sample_rate):
        self.samples = samples
        self.sample_rate = sample_rate


class FakeSherpaTts:
    def __init__(
        self,
        model_sr=22050,
        num_speakers=2,
        amplitude=0.5,
        ms_per_char=50.0,
    ):
        self.sample_rate = model_sr
        self.num_speakers = num_speakers
        self.amplitude = amplitude
        self.ms_per_char = ms_per_char
        self.calls = []

    def generate(self, text, sid=0, speed=1.0):
        self.calls.append({"text": text, "sid": sid, "speed": speed})
        duration = len(text) * self.ms_per_char / 1000.0 / max(speed, 1e-6)
        n = max(1, int(round(self.sample_rate * duration)))
        samples = np.full(n, self.amplitude, dtype=np.float32)
        return FakeAudio(samples, self.sample_rate)


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class UvicornServerThread:
    def __init__(self, app):
        self.port = free_port()
        config = uvicorn.Config(
            app, host="127.0.0.1", port=self.port, log_level="error", ws="websockets"
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 10
        while time.time() < deadline:
            if self.server.started:
                try:
                    with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                        return self
                except OSError:
                    pass
            time.sleep(0.05)
        raise RuntimeError("uvicorn server did not start in time")

    def __exit__(self, exc_type, exc, tb):
        self.server.should_exit = True
        self.thread.join(timeout=5)

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/tts/stream"


class SherpaBackendTests(unittest.TestCase):
    def test_resample_8k_and_volume_scale(self):
        fake = FakeSherpaTts(model_sr=22050, amplitude=0.5, ms_per_char=50.0)
        cfg = SherpaOnnxConfig(
            voices={"female": 1}, speaker_id=0, chunk_ms=100.0, cache_size=0
        )
        backend = SherpaOnnxTTSBackend(cfg, tts=fake)
        backend.prepare("female", sample_rate=8000, speed=1.0, volume=1.0)
        chunks = list(backend.synthesize_unit("你好"))
        # 2 chars * 50ms = 100ms -> 800 samples @ 8k -> 1 chunk of 800 samples
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(chunks[0]) // 2, 800)
        samples = pcm16_bytes_to_float32(chunks[0])
        self.assertAlmostEqual(float(samples[len(samples) // 2]), 0.5, places=2)
        self.assertEqual(fake.calls[0]["sid"], 1)
        self.assertEqual(fake.calls[0]["speed"], 1.0)

        backend2 = SherpaOnnxTTSBackend(cfg, tts=fake)
        backend2.prepare("female", sample_rate=8000, speed=2.0, volume=0.5)
        chunks2 = list(backend2.synthesize_unit("你好"))
        # speed=2 -> 50ms -> 400 samples @ 8k; volume 0.5 -> amplitude 0.25
        self.assertEqual(sum(len(c) // 2 for c in chunks2), 400)
        samples2 = pcm16_bytes_to_float32(b"".join(chunks2))
        self.assertAlmostEqual(float(samples2[len(samples2) // 2]), 0.25, places=2)
        self.assertEqual(fake.calls[-1]["speed"], 2.0)

    def test_resample_16k_and_chunking(self):
        fake = FakeSherpaTts(model_sr=22050, amplitude=0.4, ms_per_char=100.0)
        cfg = SherpaOnnxConfig(speaker_id=0, chunk_ms=100.0, cache_size=0)
        backend = SherpaOnnxTTSBackend(cfg, tts=fake)
        backend.prepare("any_voice", sample_rate=16000)
        # 10 chars * 100ms = 1s -> 16000 samples -> chunks 1600 samples
        chunks = list(backend.synthesize_unit("一二三四五六七八九十"))
        self.assertEqual([len(c) // 2 for c in chunks], [1600] * 10)
        self.assertEqual(fake.calls[0]["sid"], 0)

    def test_voice_unknown_falls_back_to_default_speaker(self):
        fake = FakeSherpaTts(num_speakers=2)
        cfg = SherpaOnnxConfig(voices={"female": 1}, speaker_id=0)
        backend = SherpaOnnxTTSBackend(cfg, tts=fake)
        backend.prepare("unknown_voice", sample_rate=8000)
        self.assertEqual(backend.speaker_id, 0)

    def test_speaker_out_of_range_raises(self):
        fake = FakeSherpaTts(num_speakers=2)
        cfg = SherpaOnnxConfig(voices={"bad": 5})
        backend = SherpaOnnxTTSBackend(cfg, tts=fake)
        with self.assertRaises(TTSBackendError):
            backend.prepare("bad", sample_rate=8000)

    def test_cache_reuses_audio_and_respects_key(self):
        fake = FakeSherpaTts(model_sr=16000, ms_per_char=50.0)
        cfg = SherpaOnnxConfig(cache_size=4, chunk_ms=100.0)
        backend = SherpaOnnxTTSBackend(cfg, tts=fake)
        backend.prepare("female", sample_rate=16000, speed=1.0, volume=1.0)
        first = b"".join(backend.synthesize_unit("你好"))
        second = b"".join(backend.synthesize_unit("你好"))
        self.assertEqual(first, second)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(backend.cache_hits, 1)

        b"".join(backend.synthesize_unit("你好啊"))
        self.assertEqual(len(fake.calls), 2)

        backend.prepare("female", sample_rate=16000, speed=1.2, volume=1.0)
        b"".join(backend.synthesize_unit("你好"))
        self.assertEqual(len(fake.calls), 3)

        backend.prepare("female", sample_rate=8000, speed=1.2, volume=1.0)
        b"".join(backend.synthesize_unit("你好"))
        self.assertEqual(len(fake.calls), 4)

    def test_missing_model_dir_raises_backend_error(self):
        cfg = SherpaOnnxConfig(model_dir="/nonexistent/sherpa_tts_model")
        backend = SherpaOnnxTTSBackend(cfg)
        with self.assertRaises(TTSBackendError):
            backend.prepare("female", sample_rate=8000)

    def test_config_file_parses_sherpa(self):
        cfg = ServiceConfig.load(_ROOT / "tts_service" / "configs" / "sherpa_onnx.json")
        self.assertEqual(cfg.backend, "sherpa_onnx")
        self.assertIn("female_service_01", cfg.sherpa.voices)
        self.assertEqual(cfg.sherpa.chunk_ms, 100.0)
        self.assertEqual(cfg.encoding, "pcm_s16le")

    def test_config_from_dict(self):
        cfg = ServiceConfig.from_dict(
            {
                "backend": "sherpa_onnx",
                "sherpa": {"model_dir": "/tmp/m", "voices": {"a": 1}, "chunk_ms": 50},
            }
        )
        self.assertEqual(cfg.sherpa.model_dir, "/tmp/m")
        self.assertEqual(cfg.sherpa.voices, {"a": 1})
        self.assertEqual(cfg.sherpa.chunk_ms, 50.0)


class SherpaEngineIntegrationTests(unittest.TestCase):
    def _config(self):
        return ServiceConfig(
            sample_rate=8000,
            backend="sherpa_onnx",
            sherpa=SherpaOnnxConfig(
                voices={"female": 1}, speaker_id=0, chunk_ms=100.0, cache_size=8
            ),
        )

    def test_engine_with_fake_sherpa_produces_audio(self):
        fake = FakeSherpaTts(model_sr=22050, amplitude=0.5, ms_per_char=50.0)
        cfg = self._config()
        engine = TTSServiceEngine(
            cfg, backend_factory=lambda: SherpaOnnxTTSBackend(cfg.sherpa, tts=fake)
        )
        session = engine.create_session("s_sherpa")
        session.start_turn("turn-1", sample_rate=8000, voice="female")
        chunks = list(
            session.synthesize_segment(
                0, "尾号五六七八这张卡，本期应还一千一百五十元整。", atomic=True
            )
        )
        self.assertGreater(len(chunks), 2)
        self.assertTrue(chunks[-1].is_final)
        self.assertTrue(all(c.atomic for c in chunks))
        pcm = b"".join(c.audio for c in chunks)
        samples = pcm16_bytes_to_float32(pcm)
        self.assertGreater(float(np.max(np.abs(samples))), 0.1)
        # backend called once per clause unit (2 clauses)
        self.assertEqual(len(fake.calls), 2)
        self.assertTrue(all(call["sid"] == 1 for call in fake.calls))

    def test_remote_websocket_to_dialog_brain_with_fake_sherpa(self):
        from dialog_brain import (
            DecisionLayer,
            GenerationLayer,
            MockTools,
            Orchestrator,
            UnderstandingLayer,
            synthesize_generation,
        )

        fake = FakeSherpaTts(model_sr=22050, amplitude=0.4, ms_per_char=60.0)
        cfg = self._config()
        engine = TTSServiceEngine(
            cfg, backend_factory=lambda: SherpaOnnxTTSBackend(cfg.sherpa, tts=fake)
        )
        app = create_app(cfg, engine=engine)
        orch = Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level="L1",
        )
        turn = orch.handle_turn("查一下尾号五六七八那张卡本期账单", turn_id="sherpa_tts_1")
        with UvicornServerThread(app) as server:
            stream = RemoteTTSStream(
                server.ws_url, sample_rate=8000, voice="female"
            )
            chunks = synthesize_generation(
                turn.output,
                stream,
                turn_id=turn.turn_id,
                sample_rate=8000,
                voice="female",
            )
        self.assertGreater(len(chunks), 5)
        for idx, seg in enumerate(turn.output.segments):
            seg_chunks = [c for c in chunks if c.segment_index == idx]
            self.assertTrue(seg_chunks)
            self.assertTrue(seg_chunks[-1].is_final)
            self.assertTrue(all(c.atomic == seg.atomic for c in seg_chunks))
        pcm = b"".join(c.audio for c in chunks)
        self.assertGreater(len(pcm), 0)
        self.assertGreater(float(np.max(np.abs(pcm16_bytes_to_float32(pcm)))), 0.1)
        self.assertTrue(all(call["sid"] == 1 for call in fake.calls))
        # three generation segments -> three clauses -> fake called 3 times
        self.assertEqual(len(fake.calls), len(turn.output.segments))


if __name__ == "__main__":
    unittest.main()
