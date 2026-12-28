import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import uvicorn

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tts_service import (  # noqa: E402
    CosyVoiceConfig,
    CosyVoiceTTSBackend,
    RemoteTTSStream,
    ServiceConfig,
    TTSBackendError,
    TTSServiceEngine,
    load_cosyvoice,
)
from tts_service.audio import pcm16_bytes_to_float32  # noqa: E402
from tts_service.server import create_app  # noqa: E402


class FakeCosyVoice2:
    def __init__(
        self,
        model_sr=24000,
        chunk_samples=2400,
        amplitude=0.5,
        chunks_per_unit=2,
        available_spks=("中文女",),
        register_spk=True,
    ):
        self.sample_rate = model_sr
        self.chunk_samples = chunk_samples
        self.amplitude = amplitude
        self.chunks_per_unit = chunks_per_unit
        self.available_spks = list(available_spks)
        self.register_spk = register_spk
        self.frontend = SimpleNamespace(spk2info={})
        self.calls = []
        self.add_spk_calls = []
        self.fail_with = None

    def list_available_spks(self):
        return list(self.available_spks)

    def add_zero_shot_spk(self, prompt_text, prompt_wav, zero_shot_spk_id):
        self.add_spk_calls.append(
            {
                "prompt_text": prompt_text,
                "prompt_wav": prompt_wav,
                "zero_shot_spk_id": zero_shot_spk_id,
            }
        )
        if self.register_spk:
            self.frontend.spk2info[zero_shot_spk_id] = {"cached": True}
        return True

    def _emit(self, method, kwargs):
        self.calls.append({"method": method, **kwargs})
        if self.fail_with is not None:
            raise self.fail_with
        chunks = self.chunks_per_unit if kwargs.get("stream") else 1
        speed = kwargs.get("speed", 1.0)
        total = self.chunk_samples * self.chunks_per_unit
        if not kwargs.get("stream") and speed != 1.0:
            total = max(1, int(round(total / speed)))
        if chunks == 1:
            sizes = [total]
        else:
            base = max(1, total // chunks)
            sizes = [base] * chunks
        for n in sizes:
            yield {
                "tts_speech": np.full(
                    (1, n), self.amplitude, dtype=np.float32
                )
            }

    def inference_zero_shot(
        self,
        tts_text,
        prompt_text,
        prompt_wav,
        zero_shot_spk_id="",
        stream=False,
        speed=1.0,
        text_frontend=True,
    ):
        yield from self._emit(
            "zero_shot",
            {
                "text": tts_text,
                "prompt_text": prompt_text,
                "prompt_wav": prompt_wav,
                "zero_shot_spk_id": zero_shot_spk_id,
                "stream": stream,
                "speed": speed,
                "text_frontend": text_frontend,
            },
        )

    def inference_instruct2(
        self,
        tts_text,
        instruct_text,
        prompt_wav,
        zero_shot_spk_id="",
        stream=False,
        speed=1.0,
        text_frontend=True,
    ):
        yield from self._emit(
            "instruct2",
            {
                "text": tts_text,
                "instruct_text": instruct_text,
                "prompt_wav": prompt_wav,
                "zero_shot_spk_id": zero_shot_spk_id,
                "stream": stream,
                "speed": speed,
                "text_frontend": text_frontend,
            },
        )

    def inference_sft(
        self,
        tts_text,
        spk_id,
        stream=False,
        speed=1.0,
        text_frontend=True,
    ):
        yield from self._emit(
            "sft",
            {
                "text": tts_text,
                "spk_id": spk_id,
                "stream": stream,
                "speed": speed,
                "text_frontend": text_frontend,
            },
        )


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


class CosyVoiceBackendTests(unittest.TestCase):
    def _prompt_files(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wav = Path(tmp.name) / "prompt.wav"
        wav.write_bytes(b"RIFFfakewav")
        return tmp.name, wav

    def _config(self, **kwargs):
        base = dict(
            prompt_wav="asset/prompt.wav",
            prompt_text="你好。",
            chunk_ms=100.0,
            cache_size=0,
        )
        base.update(kwargs)
        return CosyVoiceConfig(**base)

    def test_prepare_validation_and_not_prepared(self):
        _, wav = self._prompt_files()
        fake = FakeCosyVoice2()
        backend = CosyVoiceTTSBackend(
            self._config(prompt_wav=str(wav)), tts=fake
        )
        with self.assertRaises(TTSBackendError):
            list(backend.synthesize_unit("你好"))
        with self.assertRaises(ValueError):
            backend.prepare("female", sample_rate=0)
        with self.assertRaises(ValueError):
            backend.prepare("female", sample_rate=8000, speed=0)
        with self.assertRaises(ValueError):
            backend.prepare("female", sample_rate=8000, volume=-1)

    def test_zero_shot_streams_resamples_volume_and_disables_tn(self):
        _, wav = self._prompt_files()
        fake = FakeCosyVoice2(
            model_sr=24000, chunk_samples=2400, amplitude=0.5, chunks_per_unit=2
        )
        cfg = self._config(prompt_wav=str(wav), chunk_ms=100.0, cache_size=0)
        backend = CosyVoiceTTSBackend(cfg, tts=fake)
        backend.prepare("female", sample_rate=8000, speed=1.0, volume=0.5)

        self.assertEqual(backend.model_sample_rate, 24000)
        self.assertEqual(backend.mode, "zero_shot")
        self.assertEqual(len(fake.add_spk_calls), 1)
        self.assertEqual(fake.add_spk_calls[0]["prompt_text"], "你好。")
        self.assertEqual(fake.add_spk_calls[0]["prompt_wav"], str(wav))
        self.assertTrue(fake.add_spk_calls[0]["zero_shot_spk_id"])

        gen = backend.synthesize_unit("尾号五六七八这张卡，本期应还一千一百五十元整。")
        first = next(gen)
        # streaming: first 100ms chunk is available before remaining chunks
        self.assertEqual(len(fake.calls), 1)
        self.assertTrue(fake.calls[0]["stream"])
        self.assertFalse(fake.calls[0]["text_frontend"])
        self.assertEqual(
            fake.calls[0]["text"], "尾号五六七八这张卡，本期应还一千一百五十元整。"
        )
        rest = list(gen)
        chunks = [first] + rest
        # 2 model chunks * 2400 samples @24k = 4800 -> 1600 samples @8k
        # (two 100ms chunks of 800 samples each)
        self.assertEqual([len(c) // 2 for c in chunks], [800, 800])
        samples = pcm16_bytes_to_float32(b"".join(chunks))
        self.assertAlmostEqual(float(samples[len(samples) // 2]), 0.25, places=2)
        self.assertEqual(backend.units_synthesized, 1)

    def test_instruct2_voice_profile_appends_endofprompt(self):
        tmp_dir, _ = self._prompt_files()
        (Path(tmp_dir) / "asset").mkdir()
        wav = Path(tmp_dir) / "asset" / "prompt.wav"
        wav.write_bytes(b"RIFFfakewav")
        fake = FakeCosyVoice2()
        cfg = CosyVoiceConfig(
            repo_dir=tmp_dir,
            voices={
                "instruct_voice": {
                    "prompt_wav": "asset/prompt.wav",
                    "instruct_text": "用亲切专业的客服语气说这句话",
                }
            },
        )
        backend = CosyVoiceTTSBackend(cfg, tts=fake)
        backend.prepare("instruct_voice", sample_rate=16000)

        self.assertEqual(backend.mode, "instruct2")
        self.assertTrue(
            backend.instruct_text.endswith("<|endofprompt|>")
        )
        expected_instruct = "用亲切专业的客服语气说这句话<|endofprompt|>"
        self.assertEqual(backend.instruct_text, expected_instruct)
        self.assertEqual(fake.add_spk_calls[0]["prompt_text"], expected_instruct)
        self.assertEqual(fake.add_spk_calls[0]["prompt_wav"], str(wav))

        b"".join(backend.synthesize_unit("您好。"))
        call = fake.calls[0]
        self.assertEqual(call["method"], "instruct2")
        self.assertEqual(call["instruct_text"], expected_instruct)
        self.assertFalse(call["text_frontend"])

        # explicit <|endofprompt|> is not duplicated
        fake2 = FakeCosyVoice2()
        cfg2 = CosyVoiceConfig(
            voices={
                "v": {
                    "prompt_wav": str(wav),
                    "instruct_text": "用轻柔语气<|endofprompt|>",
                }
            }
        )
        backend2 = CosyVoiceTTSBackend(cfg2, tts=fake2)
        backend2.prepare("v", sample_rate=8000)
        self.assertEqual(backend2.instruct_text, "用轻柔语气<|endofprompt|>")

    def test_sft_voice_and_unknown_voice_errors(self):
        fake = FakeCosyVoice2(available_spks=("中文女",))
        cfg = CosyVoiceConfig()
        backend = CosyVoiceTTSBackend(cfg, tts=fake)
        backend.prepare("中文女", sample_rate=8000)
        self.assertEqual(backend.mode, "sft")
        b"".join(backend.synthesize_unit("你好。"))
        self.assertEqual(fake.calls[0]["method"], "sft")
        self.assertEqual(fake.calls[0]["spk_id"], "中文女")
        self.assertFalse(fake.calls[0]["text_frontend"])

        backend_bad = CosyVoiceTTSBackend(CosyVoiceConfig(), tts=fake)
        with self.assertRaises(TTSBackendError):
            backend_bad.prepare("missing_voice", sample_rate=8000)

    def test_unknown_voice_falls_back_to_top_level_prompt(self):
        _, wav = self._prompt_files()
        fake = FakeCosyVoice2()
        cfg = self._config(prompt_wav=str(wav))
        backend = CosyVoiceTTSBackend(cfg, tts=fake)
        backend.prepare("unlisted_voice", sample_rate=8000)
        self.assertEqual(backend.mode, "zero_shot")
        b"".join(backend.synthesize_unit("你好。"))
        self.assertEqual(fake.calls[0]["method"], "zero_shot")

    def test_missing_prompt_wav_and_prompt_text_raise(self):
        fake = FakeCosyVoice2()
        backend = CosyVoiceTTSBackend(
            CosyVoiceConfig(prompt_wav="/nonexistent/prompt.wav", prompt_text="x"),
            tts=fake,
        )
        with self.assertRaises(TTSBackendError):
            backend.prepare("female", sample_rate=8000)

        _, wav = self._prompt_files()
        backend2 = CosyVoiceTTSBackend(
            CosyVoiceConfig(prompt_wav=str(wav), prompt_text=""), tts=fake
        )
        with self.assertRaises(TTSBackendError):
            backend2.prepare("female", sample_rate=8000)

    def test_speed_non_default_uses_non_stream_path(self):
        _, wav = self._prompt_files()
        fake = FakeCosyVoice2(model_sr=16000, chunk_samples=1600, chunks_per_unit=1)
        cfg = self._config(prompt_wav=str(wav))
        backend = CosyVoiceTTSBackend(cfg, tts=fake)
        backend.prepare("female", sample_rate=8000, speed=2.0)
        chunks = list(backend.synthesize_unit("你好。"))
        call = fake.calls[0]
        self.assertFalse(call["stream"])
        self.assertEqual(call["speed"], 2.0)
        # 1600 @16k / 2 = 800 samples @16k -> 400 samples @8k
        self.assertEqual(sum(len(c) // 2 for c in chunks), 400)

    def test_cache_reuses_audio_and_respects_key(self):
        _, wav = self._prompt_files()
        fake = FakeCosyVoice2(model_sr=24000, chunk_samples=2400, chunks_per_unit=1)
        cfg = self._config(prompt_wav=str(wav), cache_size=4)
        backend = CosyVoiceTTSBackend(cfg, tts=fake)
        backend.prepare("female", sample_rate=8000, speed=1.0, volume=1.0)
        first = b"".join(backend.synthesize_unit("你好。"))
        second = b"".join(backend.synthesize_unit("你好。"))
        self.assertEqual(first, second)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(backend.cache_hits, 1)

        b"".join(backend.synthesize_unit("你好啊。"))
        self.assertEqual(len(fake.calls), 2)

        backend.prepare("female", sample_rate=8000, speed=1.2, volume=1.0)
        b"".join(backend.synthesize_unit("你好。"))
        self.assertEqual(len(fake.calls), 3)

        backend.prepare("female", sample_rate=16000, speed=1.2, volume=1.0)
        b"".join(backend.synthesize_unit("你好。"))
        self.assertEqual(len(fake.calls), 4)

        # speaker is registered once per profile, reused on subsequent prepare
        self.assertEqual(len(fake.add_spk_calls), 1)

    def test_model_without_speaker_cache_falls_back_uncached(self):
        _, wav = self._prompt_files()
        fake = FakeCosyVoice2()
        # Fake without speaker caching behaves like a minimal injected model
        fake.frontend = None
        fake.add_zero_shot_spk = None
        backend = CosyVoiceTTSBackend(
            self._config(prompt_wav=str(wav)), tts=fake
        )
        backend.prepare("female", sample_rate=8000)
        self.assertEqual(backend.zero_shot_spk_id, "")
        b"".join(backend.synthesize_unit("你好。"))
        self.assertEqual(fake.calls[0]["zero_shot_spk_id"], "")

    def test_backend_failure_wrapped_as_backend_error(self):
        _, wav = self._prompt_files()
        fake = FakeCosyVoice2()
        fake.fail_with = RuntimeError("cuda oom")
        backend = CosyVoiceTTSBackend(
            self._config(prompt_wav=str(wav)), tts=fake
        )
        backend.prepare("female", sample_rate=8000)
        with self.assertRaises(TTSBackendError):
            list(backend.synthesize_unit("你好。"))
        self.assertEqual(backend.units_synthesized, 0)

    def test_torch_like_speech_output_is_supported(self):
        class TensorLike:
            def __init__(self, arr):
                self._arr = arr

            def detach(self):
                return self

            def float(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        class FakeTensorModel(FakeCosyVoice2):
            def _emit(self, method, kwargs):
                self.calls.append({"method": method, **kwargs})
                yield {"tts_speech": TensorLike(np.full((1, 2400), 0.5, dtype=np.float32))}

        _, wav = self._prompt_files()
        fake = FakeTensorModel(model_sr=24000)
        backend = CosyVoiceTTSBackend(
            self._config(prompt_wav=str(wav)), tts=fake
        )
        backend.prepare("female", sample_rate=8000)
        pcm = b"".join(backend.synthesize_unit("你好。"))
        self.assertEqual(len(pcm) // 2, 800)
        samples = pcm16_bytes_to_float32(pcm)
        self.assertAlmostEqual(float(samples[len(samples) // 2]), 0.5, places=2)

    def test_missing_repo_or_model_dir_raises_backend_error(self):
        cfg = CosyVoiceConfig(
            repo_dir="/nonexistent/CosyVoice",
            model_dir="/nonexistent/CosyVoice2-0.5B",
        )
        backend = CosyVoiceTTSBackend(cfg)
        with self.assertRaises(TTSBackendError):
            backend.prepare("female", sample_rate=8000)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name) / "CosyVoice"
        (repo / "cosyvoice" / "cli").mkdir(parents=True)
        (repo / "cosyvoice" / "cli" / "cosyvoice.py").write_text("")
        (repo / "third_party" / "Matcha-TTS").mkdir(parents=True)
        cfg2 = CosyVoiceConfig(
            repo_dir=str(repo), model_dir="/nonexistent/CosyVoice2-0.5B"
        )
        with self.assertRaises(TTSBackendError):
            load_cosyvoice(cfg2)

    def test_config_file_parses_cosyvoice(self):
        cfg = ServiceConfig.load(_ROOT / "tts_service" / "configs" / "cosyvoice2.json")
        self.assertEqual(cfg.backend, "cosyvoice")
        self.assertEqual(cfg.provider_name, "self_hosted_tts_cosyvoice")
        self.assertTrue(cfg.cosyvoice.repo_dir.endswith("CosyVoice"))
        self.assertTrue(cfg.cosyvoice.model_dir.endswith("CosyVoice2-0.5B"))
        self.assertEqual(cfg.cosyvoice.prompt_wav, "asset/zero_shot_prompt.wav")
        self.assertIn("希望你以后", cfg.cosyvoice.prompt_text)
        self.assertTrue(cfg.cosyvoice.stream)
        self.assertEqual(cfg.cosyvoice.chunk_ms, 100.0)
        self.assertEqual(cfg.encoding, "pcm_s16le")

    def test_config_from_dict(self):
        cfg = ServiceConfig.from_dict(
            {
                "backend": "cosyvoice2",
                "cosyvoice": {
                    "repo_dir": "/tmp/cv",
                    "model_dir": "/tmp/model",
                    "voices": {"a": {"instruct_text": "慢一点", "mode": "instruct2"}},
                    "chunk_ms": 50,
                    "cache_size": 0,
                },
            }
        )
        self.assertEqual(cfg.backend, "cosyvoice2")
        self.assertEqual(cfg.cosyvoice.repo_dir, "/tmp/cv")
        self.assertEqual(cfg.cosyvoice.model_dir, "/tmp/model")
        self.assertEqual(cfg.cosyvoice.voices["a"]["instruct_text"], "慢一点")
        self.assertEqual(cfg.cosyvoice.chunk_ms, 50.0)
        self.assertEqual(cfg.cosyvoice.cache_size, 0)

    def test_config_env_overrides(self):
        old = {k: os.environ.get(k) for k in (
            "TTS_COSYVOICE_REPO_DIR", "TTS_COSYVOICE_MODEL_DIR", "TTS_BACKEND"
        )}
        try:
            os.environ["TTS_COSYVOICE_REPO_DIR"] = "/env/repo"
            os.environ["TTS_COSYVOICE_MODEL_DIR"] = "/env/model"
            os.environ["TTS_BACKEND"] = "cosyvoice"
            cfg = ServiceConfig.from_env()
            self.assertEqual(cfg.backend, "cosyvoice")
            self.assertEqual(cfg.cosyvoice.repo_dir, "/env/repo")
            self.assertEqual(cfg.cosyvoice.model_dir, "/env/model")
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class CosyVoiceEngineIntegrationTests(unittest.TestCase):
    def _prompt_wav(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wav = Path(tmp.name) / "prompt.wav"
        wav.write_bytes(b"RIFFfakewav")
        return str(wav)

    def test_engine_with_fake_cosyvoice_produces_audio(self):
        fake = FakeCosyVoice2(model_sr=24000, chunk_samples=2400, amplitude=0.4)
        cfg = ServiceConfig(
            sample_rate=8000,
            backend="cosyvoice",
            cosyvoice=CosyVoiceConfig(
                prompt_wav=self._prompt_wav(),
                prompt_text="你好。",
                chunk_ms=100.0,
                cache_size=8,
            ),
        )
        engine = TTSServiceEngine(
            cfg, backend_factory=lambda: CosyVoiceTTSBackend(cfg.cosyvoice, tts=fake)
        )
        session = engine.create_session("s_cosy")
        session.start_turn("turn-1", sample_rate=8000, voice="female")
        chunks = list(
            session.synthesize_segment(
                0, "尾号五六七八这张卡，本期应还一千一百五十元整。", atomic=True
            )
        )
        self.assertGreater(len(chunks), 2)
        self.assertTrue(chunks[-1].is_final)
        self.assertTrue(all(c.atomic for c in chunks))
        self.assertTrue(all(c.provider == "self_hosted_tts" for c in chunks))
        pcm = b"".join(c.audio for c in chunks)
        self.assertGreater(float(np.max(np.abs(pcm16_bytes_to_float32(pcm)))), 0.1)
        # one backend call per clause unit (2 clauses)
        self.assertEqual(len(fake.calls), 2)
        self.assertTrue(all(not c["text_frontend"] for c in fake.calls))
        self.assertTrue(all(c["method"] == "zero_shot" for c in fake.calls))

    def test_remote_websocket_to_dialog_brain_with_fake_cosyvoice(self):
        from dialog_brain import (
            DecisionLayer,
            GenerationLayer,
            MockTools,
            Orchestrator,
            UnderstandingLayer,
            synthesize_generation,
        )

        fake = FakeCosyVoice2(model_sr=24000, chunk_samples=2400, amplitude=0.4)
        cfg = ServiceConfig(
            sample_rate=8000,
            backend="cosyvoice",
            provider_name="self_hosted_tts_cosyvoice",
            cosyvoice=CosyVoiceConfig(
                prompt_wav=self._prompt_wav(),
                prompt_text="你好。",
                chunk_ms=100.0,
                cache_size=8,
            ),
        )
        engine = TTSServiceEngine(
            cfg, backend_factory=lambda: CosyVoiceTTSBackend(cfg.cosyvoice, tts=fake)
        )
        app = create_app(cfg, engine=engine)
        orch = Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level="L1",
        )
        turn = orch.handle_turn("查一下尾号五六七八那张卡本期账单", turn_id="cosy_tts_1")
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
            self.assertTrue(all(c.text == seg.text for c in seg_chunks))
            self.assertTrue(all(c.provider == "self_hosted_tts_cosyvoice" for c in seg_chunks))
        pcm = b"".join(c.audio for c in chunks)
        self.assertGreater(len(pcm), 0)
        self.assertGreater(float(np.max(np.abs(pcm16_bytes_to_float32(pcm)))), 0.1)
        self.assertEqual(len(fake.calls), len(turn.output.segments))
        self.assertTrue(all(c["text_frontend"] is False for c in fake.calls))


if __name__ == "__main__":
    unittest.main()
