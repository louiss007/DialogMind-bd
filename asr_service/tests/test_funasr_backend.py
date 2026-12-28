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
    DialogMindASRStream,
    FunASRBackend,
    FunASRModelConfig,
    ServiceConfig,
    VADConfig,
)
from asr_service.audio import float32_to_pcm16_bytes  # noqa: E402


def tone_pcm(duration_s=0.5, sample_rate=8000, freq=440.0, amp=0.3) -> bytes:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    return float32_to_pcm16_bytes(amp * np.sin(2 * np.pi * freq * t))


def silence_pcm(duration_s=0.5, sample_rate=8000) -> bytes:
    return float32_to_pcm16_bytes(np.zeros(int(sample_rate * duration_s), dtype=np.float32))


class FakeParaformerModel:
    """Simulates FunASR AutoModel.generate incremental streaming output."""

    def __init__(self, scripts, confidence=None):
        self.scripts = scripts  # list[list[str]] per turn; pieces per generate call
        self.confidence = confidence
        self.calls = []
        self._turn_counter = 0

    def generate(
        self,
        input,
        cache,
        is_final,
        chunk_size,
        encoder_chunk_look_back,
        decoder_chunk_look_back,
    ):
        if "fake_state" not in cache:
            cache["fake_state"] = {"turn": self._turn_counter, "call": 0}
            self._turn_counter += 1
        state = cache["fake_state"]
        turn = state["turn"]
        call_idx = state["call"]
        state["call"] += 1
        script = self.scripts[turn] if turn < len(self.scripts) else []
        piece = script[call_idx] if call_idx < len(script) else ""
        self.calls.append(
            {
                "input_len": len(input),
                "is_final": is_final,
                "chunk_size": list(chunk_size),
                "encoder_chunk_look_back": encoder_chunk_look_back,
                "decoder_chunk_look_back": decoder_chunk_look_back,
                "turn": turn,
            }
        )
        out = {"key": f"k{turn}_{call_idx}", "text": piece}
        if self.confidence is not None:
            out["confidence"] = self.confidence
        return [out]


class FunASRBackendTests(unittest.TestCase):
    def test_streaming_chunking_resample_and_finalize(self):
        model = FakeParaformerModel([["欢迎", "大家", "来"]], confidence=0.92)
        cfg = FunASRModelConfig(
            chunk_size=[0, 10, 5], target_sample_rate=16000, default_confidence=0.77
        )
        backend = FunASRBackend(cfg, model=model)
        backend.reset(8000, ["尾号", "账单"])

        # 600ms at 8k = 4800 samples = 30 frames of 20ms
        frame_samples = 160
        for i in range(30):
            hyp = backend.accept_audio(np.zeros(frame_samples, dtype=np.float32))
            if i < 29:
                self.assertEqual(hyp.text, "")
        self.assertEqual(hyp.text, "欢迎")
        self.assertEqual(model.calls[0]["input_len"], 9600)  # resampled to 16k
        self.assertFalse(model.calls[0]["is_final"])
        self.assertEqual(model.calls[0]["chunk_size"], [0, 10, 5])
        self.assertEqual(model.calls[0]["encoder_chunk_look_back"], 4)
        self.assertEqual(model.calls[0]["decoder_chunk_look_back"], 1)

        for _ in range(30):
            hyp = backend.accept_audio(np.zeros(frame_samples, dtype=np.float32))
        self.assertEqual(hyp.text, "欢迎大家")
        self.assertEqual(len(model.calls), 2)

        final = backend.finalize()
        self.assertTrue(final.is_final)
        self.assertEqual(final.text, "欢迎大家来")
        self.assertAlmostEqual(final.confidence, 0.92)
        self.assertEqual(len(model.calls), 3)
        self.assertTrue(model.calls[-1]["is_final"])
        self.assertEqual(model.calls[-1]["input_len"], 320)  # 20ms silence at 16k

    def test_reset_clears_state_and_handles_final_remainder(self):
        model = FakeParaformerModel([["第一句"], ["第二句", "完整"]], confidence=0.8)
        backend = FunASRBackend(FunASRModelConfig(target_sample_rate=16000), model=model)
        backend.reset(16000, [])
        # 100ms audio (less than chunk stride 9600): no generate call yet
        backend.accept_audio(np.zeros(1600, dtype=np.float32))
        self.assertEqual(len(model.calls), 0)
        final = backend.finalize()
        self.assertEqual(final.text, "第一句")
        self.assertEqual(model.calls[-1]["input_len"], 1600)
        self.assertTrue(model.calls[-1]["is_final"])

        backend.reset(16000, [])
        self.assertEqual(backend._committed_text, "")
        backend.accept_audio(np.zeros(9600, dtype=np.float32))
        final2 = backend.finalize()
        self.assertEqual(final2.text, "第二句完整")

    def test_cumulative_output_is_not_duplicated(self):
        model = FakeParaformerModel([["欢迎", "欢迎大家", "欢迎大家来"]], confidence=0.9)
        backend = FunASRBackend(FunASRModelConfig(target_sample_rate=16000), model=model)
        backend.reset(16000, [])
        backend.accept_audio(np.zeros(9600 * 2, dtype=np.float32))
        final = backend.finalize()
        self.assertEqual(final.text, "欢迎大家来")

    def test_default_confidence_used_when_missing(self):
        model = FakeParaformerModel([["完成"]], confidence=None)
        cfg = FunASRModelConfig(target_sample_rate=16000, default_confidence=0.66)
        backend = FunASRBackend(cfg, model=model)
        backend.reset(16000, [])
        backend.accept_audio(np.zeros(1600, dtype=np.float32))
        final = backend.finalize()
        self.assertAlmostEqual(final.confidence, 0.66)

    def test_config_from_dict_parses_funasr(self):
        cfg = ServiceConfig.from_dict(
            {
                "sample_rate": 8000,
                "backend": "funasr",
                "funasr": {"model": "paraformer-zh-streaming", "chunk_size": [0, 8, 4]},
            }
        )
        self.assertEqual(cfg.backend, "funasr")
        self.assertEqual(cfg.funasr.chunk_size, [0, 8, 4])
        self.assertEqual(cfg.funasr.model, "paraformer-zh-streaming")

    def test_accept_features_is_rejected(self):
        backend = FunASRBackend(FunASRModelConfig(), model=FakeParaformerModel([]))
        with self.assertRaises(RuntimeError):
            backend.accept_features(np.zeros((80, 10), dtype=np.float32))


class FunASREngineIntegrationTests(unittest.TestCase):
    def _cfg(self):
        return ServiceConfig(
            sample_rate=8000,
            backend="scripted",  # overridden by explicit backend_factory
            vad=VADConfig(
                frame_ms=20,
                energy_threshold_db=-40,
                min_speech_ms=100,
                min_silence_ms=300,
            ),
        )

    def test_engine_runs_raw_audio_backend_and_dialog_mind(self):
        from dialog_brain import (
            DecisionLayer,
            GenerationLayer,
            MockTools,
            Orchestrator,
            UnderstandingLayer,
        )

        model = FakeParaformerModel(
            [
                ["查一下尾号一二三四", "那张卡本期账单", ""],
                ["哦对了，尾号五六七八", "那张卡要还多少？", ""],
            ],
            confidence=0.9,
        )
        cfg = self._cfg()
        engine = ASREngine(
            cfg,
            backend_factory=lambda: FunASRBackend(
                FunASRModelConfig(target_sample_rate=16000), model=model
            ),
        )
        orch = Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level="L1",
        )
        stream = DialogMindASRStream(engine=engine)
        audio = (
            tone_pcm(1.3)
            + silence_pcm(0.4)
            + tone_pcm(1.3, freq=550.0)
            + silence_pcm(0.4)
        )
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
        self.assertEqual(r2.frame.asr["confidence"], 0.9)

    def test_engine_emits_partials_from_raw_backend(self):
        model = FakeParaformerModel([["尾号", "五六七八", ""]], confidence=0.88)
        cfg = self._cfg()
        engine = ASREngine(
            cfg,
            backend_factory=lambda: FunASRBackend(
                FunASRModelConfig(target_sample_rate=16000), model=model
            ),
        )
        session = engine.create_session("s_funasr")
        audio = tone_pcm(1.3) + silence_pcm(0.4)
        results = session.push_audio(audio)
        partials = [r.text for r in results if not r.is_final]
        finals = [r.text for r in results if r.is_final]
        self.assertEqual(partials, ["尾号", "尾号五六七八"])
        self.assertEqual(finals, ["尾号五六七八"])


if __name__ == "__main__":
    unittest.main()
