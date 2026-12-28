"""FunASR Paraformer-zh-streaming backend adapter.

Wraps the official FunASR streaming API::

    model = AutoModel(model="paraformer-zh-streaming")
    res = model.generate(input=chunk, cache=cache, is_final=is_final,
                         chunk_size=[0, 10, 5],
                         encoder_chunk_look_back=4,
                         decoder_chunk_look_back=1)

Notes:
  * The model expects 16k mono float32 audio; the backend resamples frames from
    the session sample rate (e.g. 8k telephony) to ``target_sample_rate``.
  * Chunk stride follows the official formula ``chunk_size[1] * 960`` samples
    at 16k (``[0, 10, 5]`` -> 600ms). Smaller chunk_size lowers partial latency
    but may reduce accuracy.
  * FunASR returns incremental text deltas per streaming generate call; the
    backend accumulates them (and tolerates cumulative output for safety).
  * FunASR does not expose a calibrated sentence confidence; use
    ``default_confidence`` or pass model outputs with a ``confidence`` field.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

import numpy as np

from ..audio import resample_linear
from ..config import FunASRModelConfig
from ..decoder import Hypothesis

_MODEL_CACHE: dict[tuple[Any, ...], Any] = {}
_MODEL_LOCK = threading.Lock()


def load_funasr_model(config: FunASRModelConfig) -> Any:
    """Load (and cache) the FunASR AutoModel for the given config."""
    key = (
        config.model_path or config.model,
        config.device,
        config.disable_update,
        config.hub,
        config.log_level,
    )
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "funasr is required for the funasr backend; run: pip install funasr"
            ) from exc
        kwargs: dict[str, Any] = {
            "model": config.model_path or config.model,
            "device": config.device,
            "disable_update": config.disable_update,
            "log_level": config.log_level,
        }
        if config.hub:
            kwargs["hub"] = config.hub
        model = AutoModel(**kwargs)
        _MODEL_CACHE[key] = model
        return model


def make_funasr_backend_factory(config: FunASRModelConfig) -> Callable[[], "FunASRBackend"]:
    def _factory() -> "FunASRBackend":
        return FunASRBackend(config, model_factory=lambda: load_funasr_model(config))

    return _factory


class FunASRBackend:
    """Streaming backend for FunASR ``paraformer-zh-streaming``."""

    requires_raw_audio = True

    def __init__(
        self,
        config: Optional[FunASRModelConfig] = None,
        model: Any = None,
        model_factory: Optional[Callable[[], Any]] = None,
    ):
        self.config = config or FunASRModelConfig()
        self._model = model
        self._model_factory = model_factory
        self._session_rate = self.config.target_sample_rate
        self._pending = np.zeros(0, dtype=np.float32)
        self._cache: dict[str, Any] = {}
        self._committed_text = ""
        self._last_confidence = 0.0
        self._last_hyp = Hypothesis("", 0.0, is_final=False)
        self._hotwords: list[str] = []

    @property
    def chunk_stride_16k(self) -> int:
        chunk_size = self.config.chunk_size or [0, 10, 5]
        return int(chunk_size[1] * 960)

    def _get_model(self) -> Any:
        if self._model is None:
            if self._model_factory is not None:
                self._model = self._model_factory()
            else:
                self._model = load_funasr_model(self.config)
        return self._model

    # -- StreamingBackend (raw audio) --------------------------------------

    def reset(self, sample_rate: int, hotwords: list[str]) -> None:
        self._session_rate = int(sample_rate) if sample_rate else self.config.target_sample_rate
        self._pending = np.zeros(0, dtype=np.float32)
        self._cache = {}
        self._committed_text = ""
        self._last_confidence = 0.0
        self._last_hyp = Hypothesis("", 0.0, is_final=False)
        self._hotwords = list(hotwords)

    def accept_audio(self, frame: np.ndarray) -> Hypothesis:
        samples = np.asarray(frame, dtype=np.float32)
        if samples.size:
            if self._pending.size:
                self._pending = np.concatenate([self._pending, samples])
            else:
                self._pending = samples
        stride = self._stride_at_session_rate()
        while self._pending.size >= stride:
            chunk = self._pending[:stride]
            self._pending = self._pending[stride:]
            piece, confidence = self._run_chunk(chunk, is_final=False)
            self._merge_piece(piece, confidence)
        return self._last_hyp

    def accept_features(self, features: np.ndarray) -> Hypothesis:  # pragma: no cover
        raise RuntimeError("FunASRBackend requires raw audio frames, not Fbank features")

    def finalize(self) -> Hypothesis:
        if self._pending.size:
            chunk = self._pending
        else:
            # flush any buffered CIF/decoder tail with a short silence chunk
            # (at session sample rate; _run_chunk resamples to target rate)
            chunk = np.zeros(max(1, int(self._session_rate * 0.02)), dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        piece, confidence = self._run_chunk(chunk, is_final=True)
        self._merge_piece(piece, confidence)
        final_conf = self._last_confidence if self._last_confidence > 0 else self.config.default_confidence
        self._last_hyp = Hypothesis(
            text=self._committed_text,
            confidence=max(0.0, min(1.0, float(final_conf))),
            is_final=True,
        )
        return self._last_hyp

    # -- internals ----------------------------------------------------------

    def _stride_at_session_rate(self) -> int:
        if self._session_rate == self.config.target_sample_rate:
            return self.chunk_stride_16k
        return max(1, int(round(self.chunk_stride_16k * self._session_rate / float(self.config.target_sample_rate))))

    def _run_chunk(self, chunk_session_rate: np.ndarray, is_final: bool) -> tuple[str, float]:
        audio = np.asarray(chunk_session_rate, dtype=np.float32)
        if self._session_rate != self.config.target_sample_rate:
            audio = resample_linear(audio, self._session_rate, self.config.target_sample_rate)
        if audio.size == 0:
            audio = np.zeros(max(1, int(self.config.target_sample_rate * 0.02)), dtype=np.float32)
        model = self._get_model()
        kwargs: dict[str, Any] = {
            "input": audio,
            "cache": self._cache,
            "is_final": is_final,
            "chunk_size": list(self.config.chunk_size),
            "encoder_chunk_look_back": self.config.encoder_chunk_look_back,
            "decoder_chunk_look_back": self.config.decoder_chunk_look_back,
        }
        results = model.generate(**kwargs)
        text_piece, confidence = self._parse_result(results)
        return text_piece, confidence

    def _parse_result(self, results: Any) -> tuple[str, float]:
        if isinstance(results, dict):
            item = results
        elif isinstance(results, list) and results:
            item = results[0] if isinstance(results[0], dict) else {}
        else:
            item = {}
        text = item.get("text", "")
        if not isinstance(text, str):
            text = str(text)
        confidence: Optional[float] = None
        for key in ("confidence", "score"):
            value = item.get(key)
            if isinstance(value, (int, float)):
                confidence = float(value)
                break
        if confidence is None:
            confidence = self.config.default_confidence
        return text, max(0.0, min(1.0, confidence))

    def _merge_piece(self, piece: str, confidence: float) -> None:
        if piece:
            if piece.startswith(self._committed_text):
                # cumulative output from some FunASR versions
                self._committed_text = piece
            else:
                # incremental delta (current ParaformerStreaming behavior)
                self._committed_text += piece
        self._last_confidence = confidence
        self._last_hyp = Hypothesis(
            text=self._committed_text,
            confidence=max(0.0, min(1.0, confidence)),
            is_final=False,
        )
