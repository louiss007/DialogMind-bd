import asyncio
import base64
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

import uvicorn

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tts_service import (  # noqa: E402
    InProcessTTSStream,
    MockBackendConfig,
    MockTTSBackend,
    RemoteTTSError,
    RemoteTTSStream,
    ServiceConfig,
    TTSBackendError,
    TTSCancelledError,
    TTSConfigError,
    TTSInputError,
    TTSServiceEngine,
    TTSServiceError,
    TextFrontend,
    TextFrontendConfig,
)
from tts_service.server import create_app  # noqa: E402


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

    @property
    def http_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class TextFrontendTests(unittest.TestCase):
    def test_splits_clauses_with_pauses_and_preserves_spoken_text(self):
        fe = TextFrontend(lexicon={"尾号": "wei3 hao4", "应还": "ying1 huan2"})
        text = "尾号五六七八这张卡，本期应还一千一百五十元整。"
        result = fe.process(text)
        self.assertEqual(result.text, text)
        self.assertEqual(
            [(u.text, u.pause_ms) for u in result.units],
            [("尾号五六七八这张卡，", 120), ("本期应还一千一百五十元整。", 220)],
        )
        self.assertEqual(result.pronunciations["尾号"], "wei3 hao4")
        self.assertEqual(result.pronunciations["应还"], "ying1 huan2")
        self.assertEqual(result.lexicon_hits, 2)

    def test_no_text_normalization_of_facts(self):
        fe = TextFrontend()
        result = fe.process("尾号5678应还300元，费率万分之五。")
        self.assertEqual(result.text, "尾号5678应还300元，费率万分之五。")
        self.assertIn("5678", result.text)
        self.assertIn("300元", result.text)

    def test_whitespace_and_input_validation(self):
        fe = TextFrontend()
        self.assertEqual(fe.process("  你好   世界  ").text, "你好 世界")
        with self.assertRaises(TTSInputError):
            fe.process("   ")
        with self.assertRaises(TTSInputError):
            fe.process("你好" * 200)
        with self.assertRaises(TTSInputError):
            fe.process(None)  # type: ignore[arg-type]

    def test_enable_tn_is_rejected(self):
        with self.assertRaises(TTSConfigError):
            TextFrontend(config=TextFrontendConfig(enable_tn=True))
        fe = TextFrontend()
        with self.assertRaises(TTSConfigError):
            fe.process("三百元", enable_tn=True)
        # explicit False is accepted and does nothing
        self.assertEqual(fe.process("三百元", enable_tn=False).text, "三百元")

    def test_lexicon_longest_match_no_overlap(self):
        fe = TextFrontend(lexicon={"银行": "yin2 hang2", "行": "xing2"})
        result = fe.process("去银行")
        self.assertEqual(result.pronunciations, {"银行": "yin2 hang2"})
        self.assertEqual(result.lexicon_hits, 1)


class MockBackendTests(unittest.TestCase):
    def test_synthesis_length_and_chunking(self):
        backend = MockTTSBackend(MockBackendConfig(ms_per_char=120.0, chunk_ms=100.0))
        with self.assertRaises(RuntimeError):
            list(backend.synthesize_unit("你好"))
        backend.prepare("voice_a", 8000, speed=1.0, volume=1.0)
        chunks = list(backend.synthesize_unit("你好"))
        # 2 chars * 120ms = 240ms = 1920 samples @ 8k -> chunks 800, 800, 320
        self.assertEqual([len(c) // 2 for c in chunks], [800, 800, 320])
        self.assertTrue(all(len(c) % 2 == 0 for c in chunks))
        self.assertEqual(backend.units_synthesized, 1)
        self.assertEqual(backend.voice, "voice_a")

        backend.prepare("voice_a", 16000, speed=2.0)
        chunks_fast = list(backend.synthesize_unit("你好"))
        # duration 240ms / 2 = 120ms -> 1920 samples @ 16k
        self.assertEqual(sum(len(c) // 2 for c in chunks_fast), 1920)

    def test_prepare_validation(self):
        backend = MockTTSBackend()
        with self.assertRaises(ValueError):
            backend.prepare("v", 0)
        with self.assertRaises(ValueError):
            backend.prepare("v", 8000, speed=0)
        with self.assertRaises(ValueError):
            backend.prepare("v", 8000, volume=-1)


class EngineTests(unittest.TestCase):
    def _config(self, **kwargs):
        return ServiceConfig(
            sample_rate=8000,
            backend="mock",
            mock=MockBackendConfig(ms_per_char=120.0, chunk_ms=100.0),
            lexicon={"尾号": "wei3 hao4"},
            **kwargs,
        )

    def test_streaming_segment_chunks_and_pause(self):
        engine = TTSServiceEngine(self._config())
        session = engine.create_session("s1")
        session.start_turn("turn-1", sample_rate=8000, voice="female")
        text = "尾号五六七八这张卡，本期应还一千一百五十元整。"
        chunks = list(session.synthesize_segment(0, text, atomic=True))
        self.assertGreater(len(chunks), 2)
        self.assertEqual([c.seq for c in chunks], list(range(len(chunks))))
        self.assertEqual([c.is_final for c in chunks][:-1], [False] * (len(chunks) - 1))
        self.assertTrue(chunks[-1].is_final)
        for c in chunks:
            self.assertEqual(c.segment_index, 0)
            self.assertEqual(c.turn_id, "turn-1")
            self.assertTrue(c.atomic)
            self.assertEqual(c.text, text)
            self.assertEqual(c.sample_rate, 8000)
            self.assertEqual(c.encoding, "pcm_s16le")
        # expected samples: chars * 960 + comma pause 120ms = 960 samples
        expected_samples = len(text) * 960 + 960
        self.assertEqual(sum(c.num_samples for c in chunks), expected_samples)
        metadata = chunks[0].to_metadata_dict()
        self.assertEqual(metadata["type"], "audio")
        self.assertEqual(metadata["audio_bytes"], len(chunks[0].audio))
        self.assertNotIn("audio", metadata)
        self.assertEqual(session.segments_synthesized, 1)

    def test_multiple_segments_keep_order_seq_and_atomic(self):
        engine = TTSServiceEngine(self._config())
        session = engine.create_session("s2")
        session.start_turn("turn-2")
        seg0 = list(session.synthesize_segment(0, "尾号五六七八这张卡，", atomic=False))
        seg1 = list(session.synthesize_segment(1, "本期应还一千一百五十元整，", atomic=True))
        self.assertTrue(all(not c.atomic for c in seg0))
        self.assertTrue(all(c.atomic for c in seg1))
        self.assertTrue(seg0[-1].is_final)
        self.assertTrue(seg1[-1].is_final)
        seqs = [c.seq for c in seg0 + seg1]
        self.assertEqual(seqs, list(range(len(seqs))))
        self.assertEqual(session.segments_synthesized, 2)

    def test_cancel_before_and_during_segment(self):
        engine = TTSServiceEngine(self._config())
        session = engine.create_session("s3")
        session.start_turn("turn-3")
        gen = session.synthesize_segment(0, "尾号五六七八这张卡，本期应还一千一百五十元整。")
        first = next(gen)
        self.assertFalse(first.is_final)
        session.cancel()
        remaining = list(gen)
        self.assertEqual(remaining, [])
        with self.assertRaises(TTSCancelledError):
            list(session.synthesize_segment(1, "下一句。"))

    def test_start_validation_and_lifecycle(self):
        engine = TTSServiceEngine(self._config())
        session = engine.create_session("s4")
        with self.assertRaises(TTSServiceError):
            list(session.synthesize_segment(0, "还没开始"))
        with self.assertRaises(TTSConfigError):
            session.start_turn("t", enable_tn=True)
        with self.assertRaises(TTSConfigError):
            session.start_turn("t", encoding="mp3")
        with self.assertRaises(TTSInputError):
            session.start_turn("t", speed=0)
        session.start_turn("t", sample_rate=16000)
        self.assertFalse(session.cancelled)
        session.close()
        with self.assertRaises(TTSServiceError):
            session.start_turn("t2")
        engine.close_session("s4")
        self.assertIsNone(engine.get_session("s4"))

    def test_engine_session_limits_and_duplicate(self):
        engine = TTSServiceEngine(self._config(max_sessions=1))
        engine.create_session("a")
        with self.assertRaises(TTSConfigError):
            engine.create_session("a")
        with self.assertRaises(TTSServiceError):
            engine.create_session("b")

    def test_text_errors_surface_as_tts_input_error(self):
        engine = TTSServiceEngine(self._config())
        session = engine.create_session("s5")
        session.start_turn("turn-5")
        with self.assertRaises(TTSInputError):
            list(session.synthesize_segment(0, "  "))

    def test_backend_failure_raises_backend_error(self):
        class BrokenBackend(MockTTSBackend):
            def synthesize_unit(self, text, pronunciations=None):
                raise RuntimeError("boom")

        engine = TTSServiceEngine(self._config(), backend_factory=lambda: BrokenBackend())
        session = engine.create_session("s6")
        session.start_turn("turn-6")
        with self.assertRaises(TTSBackendError):
            list(session.synthesize_segment(0, "你好"))


class DialogBrainIntegrationTests(unittest.TestCase):
    def test_in_process_stream_with_synthesize_generation(self):
        from dialog_brain import (
            DecisionLayer,
            GenerationLayer,
            MockTools,
            Orchestrator,
            UnderstandingLayer,
            chunks_to_pcm,
            synthesize_generation,
        )

        orch = Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level="L1",
        )
        turn = orch.handle_turn("查一下尾号五六七八那张卡本期账单", turn_id="tts_turn_1")
        config = ServiceConfig.load(_ROOT / "tts_service" / "configs" / "default.json")
        stream = InProcessTTSStream(config)
        chunks = synthesize_generation(
            turn.output, stream, turn_id=turn.turn_id, sample_rate=8000, voice="female"
        )
        self.assertGreater(len(chunks), 10)
        # every segment represented; atomic preserved; final chunk per segment
        for idx, seg in enumerate(turn.output.segments):
            seg_chunks = [c for c in chunks if c.segment_index == idx]
            self.assertTrue(seg_chunks)
            self.assertTrue(seg_chunks[-1].is_final)
            self.assertTrue(all(c.atomic == seg.atomic for c in seg_chunks))
            self.assertTrue(all(c.text == seg.text for c in seg_chunks))
        self.assertGreater(len(chunks_to_pcm(chunks)), 0)


class ServerTests(unittest.TestCase):
    def _config(self, **kwargs):
        return ServiceConfig(
            sample_rate=8000,
            backend="mock",
            mock=MockBackendConfig(ms_per_char=120.0, chunk_ms=100.0),
            **kwargs,
        )

    def test_http_synthesize(self):
        from fastapi.testclient import TestClient

        client = TestClient(create_app(self._config()))
        text = "尾号五六七八这张卡，本期应还一千一百五十元整。"
        resp = client.post(
            "/v1/tts/synthesize",
            json={"text": text, "voice": "female", "sample_rate": 8000},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        audio = base64.b64decode(payload["audio_b64"])
        self.assertEqual(len(audio), payload["audio_bytes"])
        expected_samples = len(text) * 960 + 960
        self.assertEqual(len(audio) // 2, expected_samples)
        self.assertAlmostEqual(payload["duration_ms"], expected_samples / 8.0, places=1)
        self.assertEqual(payload["voice"], "female")
        self.assertEqual(payload["encoding"], "pcm_s16le")

        bad = client.post("/v1/tts/synthesize", json={"text": text, "enable_tn": True})
        self.assertEqual(bad.status_code, 400)
        empty = client.post("/v1/tts/synthesize", json={"text": " "})
        self.assertEqual(empty.status_code, 400)

    def test_http_auth_token(self):
        from fastapi.testclient import TestClient

        cfg = self._config(auth_token="secret")
        client = TestClient(create_app(cfg))
        resp = client.post("/v1/tts/synthesize", json={"text": "你好"})
        self.assertEqual(resp.status_code, 401)
        ok = client.post(
            "/v1/tts/synthesize",
            json={"text": "你好"},
            headers={"Authorization": "Bearer secret"},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(client.get("/healthz").json()["status"], "ok")

    def test_remote_websocket_to_dialog_brain(self):
        from dialog_brain import (
            DecisionLayer,
            GenerationLayer,
            MockTools,
            Orchestrator,
            UnderstandingLayer,
            chunks_to_pcm,
            synthesize_generation,
        )

        cfg = self._config()
        orch = Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level="L1",
        )
        turn = orch.handle_turn("查一下尾号五六七八那张卡本期账单", turn_id="remote_tts_1")
        with UvicornServerThread(create_app(cfg)) as server:
            stream = RemoteTTSStream(
                server.ws_url, sample_rate=8000, voice="female_service_02"
            )
            chunks = synthesize_generation(
                turn.output,
                stream,
                turn_id=turn.turn_id,
                sample_rate=8000,
                voice="female_service_02",
            )
        self.assertGreater(len(chunks), 10)
        for idx, seg in enumerate(turn.output.segments):
            seg_chunks = [c for c in chunks if c.segment_index == idx]
            self.assertTrue(seg_chunks)
            self.assertEqual(seg_chunks[-1].is_final, True)
            self.assertTrue(all(c.text == seg.text for c in seg_chunks))
            self.assertTrue(all(c.atomic == seg.atomic for c in seg_chunks))
            self.assertTrue(all(c.turn_id == "remote_tts_1" for c in seg_chunks))
            self.assertTrue(all(c.provider == "self_hosted_tts" for c in seg_chunks))
        expected_samples = sum(len(s.text) for s in turn.output.segments) * 960
        self.assertEqual(len(chunks_to_pcm(chunks)) // 2, expected_samples)

    def test_remote_auth_token(self):
        cfg = self._config(auth_token="tts-secret")
        with UvicornServerThread(create_app(cfg)) as server:
            bad = RemoteTTSStream(server.ws_url, sample_rate=8000)
            with self.assertRaises(RemoteTTSError):
                bad.start("turn-unauth")
            bad.close()

            good = RemoteTTSStream(server.ws_url, sample_rate=8000, token="tts-secret")
            good.start("turn-auth")
            try:
                chunks = list(good.synthesize_segment(0, "你好。"))
                self.assertTrue(chunks and chunks[-1].is_final)
                self.assertEqual(good.finish(), [])
            finally:
                good.close()

    def test_websocket_cancel_stops_streaming(self):
        from websockets.sync.client import connect

        cfg = self._config(chunk_delay_ms=20.0)
        text = "尾号五六七八这张卡本期应还一千一百五十元整最后还款日是十二月二十五号请留意还款时间避免逾期"
        with UvicornServerThread(create_app(cfg)) as server:
            ws = connect(server.ws_url, open_timeout=10)
            try:
                ws.send(json.dumps({"session_id": "s_cancel", "turn_id": "t_cancel"}))
                ready = json.loads(ws.recv(timeout=5))
                self.assertEqual(ready["type"], "ready")
                ws.send(
                    json.dumps(
                        {
                            "type": "segment",
                            "segment_index": 0,
                            "text": text,
                            "atomic": False,
                        },
                        ensure_ascii=False,
                    )
                )
                # read first metadata + binary audio pair
                meta = json.loads(ws.recv(timeout=5))
                self.assertEqual(meta["type"], "audio")
                first_audio = ws.recv(timeout=5)
                self.assertIsInstance(first_audio, (bytes, bytearray))
                self.assertEqual(len(first_audio), meta["audio_bytes"])

                ws.send(json.dumps({"type": "cancel"}))
                audio_frames = 1
                got_cancelled = False
                deadline = time.time() + 5
                while time.time() < deadline:
                    raw = ws.recv(timeout=5)
                    if isinstance(raw, (bytes, bytearray)):
                        audio_frames += 1
                        continue
                    msg = json.loads(raw)
                    if msg.get("type") == "audio":
                        # metadata frame; next frame is audio
                        continue
                    if msg.get("type") == "cancelled":
                        got_cancelled = True
                        break
                self.assertTrue(got_cancelled)
                total_chunks = (len(text) * 960 + 799) // 800
                self.assertLess(audio_frames, total_chunks)
            finally:
                ws.close()


if __name__ == "__main__":
    unittest.main()
