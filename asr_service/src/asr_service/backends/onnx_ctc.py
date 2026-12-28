"""ONNX Runtime streaming CTC backend (stateless chunk model wrapper).

Expects an ONNX model accepting a feature tensor:
    TFC layout: (1, T, n_mels)   -> logits (1, T, V)
    FTC layout: (1, n_mels, T)   -> logits (1, T, V)
and a JSON vocab file (list of tokens, blank_id configurable).

The wrapper re-runs the model over the buffered utterance features each chunk
and greedy-decodes the result. For real stateful streaming models (cache inputs
such as conv/attention states), extend this class to pass/persist those states.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import OnnxModelConfig
from ..decoder import CTCDecoder, Hypothesis


class OnnxCTCBackend:
    def __init__(self, config: OnnxModelConfig):
        if not config.model_path or not config.vocab_path:
            raise ValueError("onnx backend requires onnx.model_path and onnx.vocab_path")
        model_path = Path(config.model_path)
        vocab_path = Path(config.vocab_path)
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        if not vocab_path.exists():
            raise FileNotFoundError(f"vocab file not found: {vocab_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("onnxruntime is required for the onnx backend") from exc

        self.config = config
        self._session = ort.InferenceSession(
            str(model_path), providers=list(config.providers) or ["CPUExecutionProvider"]
        )
        self._input_name = config.input_name or self._session.get_inputs()[0].name
        self._output_name = config.output_name or self._session.get_outputs()[0].name
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        if not isinstance(vocab, list) or not vocab:
            raise ValueError("vocab JSON must be a non-empty list of tokens")
        self._decoder = CTCDecoder(vocab=vocab, blank_id=config.blank_id)
        self._chunks: list[np.ndarray] = []
        self._last = Hypothesis("", 0.0, is_final=False)
        self._hotwords: list[str] = []

    def reset(self, sample_rate: int, hotwords: list[str]) -> None:
        self._chunks = []
        self._last = Hypothesis("", 0.0, is_final=False)
        self._hotwords = list(hotwords)

    def _buffer_features(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros((0, 0), dtype=np.float32)
        feats = np.concatenate(self._chunks, axis=1).astype(np.float32)  # (F, T)
        max_frames = self.config.max_buffer_frames
        if max_frames > 0 and feats.shape[1] > max_frames:
            feats = feats[:, -max_frames:]
        return feats

    def _run(self, features: np.ndarray) -> Hypothesis:
        if features.size == 0:
            return Hypothesis("", 0.0, is_final=False)
        if self.config.input_layout.upper() == "FTC":
            model_input = features[None, :, :]  # (1, F, T)
        else:
            model_input = features.T[None, :, :]  # (1, T, F)
        outputs = self._session.run([self._output_name], {self._input_name: model_input})
        logits = np.asarray(outputs[0])
        if logits.ndim == 3:
            logits = logits[0]
        return self._decoder.decode_logits(logits)

    def accept_features(self, features: np.ndarray) -> Hypothesis:
        if features.size:
            self._chunks.append(np.asarray(features, dtype=np.float32))
        buffered = self._buffer_features()
        if buffered.size == 0:
            return self._last
        self._last = self._run(buffered)
        return self._last

    def finalize(self) -> Hypothesis:
        buffered = self._buffer_features()
        if buffered.size:
            self._last = self._run(buffered)
        return Hypothesis(
            text=self._last.text,
            confidence=self._last.confidence,
            is_final=True,
            tokens=list(self._last.tokens),
        )
