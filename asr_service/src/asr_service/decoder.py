"""CTC decoding and confidence helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Hypothesis:
    text: str
    confidence: float
    is_final: bool = False
    tokens: list[int] = field(default_factory=list)
    timestamps: list[dict] = field(default_factory=list)


class CTCDecoder:
    """Greedy CTC decoder with repeat collapse and blank removal."""

    def __init__(self, vocab: list[str], blank_id: int = 0):
        if not vocab:
            raise ValueError("vocab must not be empty")
        self.vocab = list(vocab)
        self.blank_id = blank_id

    def decode_probs(self, probs: np.ndarray) -> Hypothesis:
        """probs: (T, V) token probabilities (not logits)."""
        arr = np.asarray(probs, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"expected (T, V) probs, got {arr.shape}")
        if arr.shape[0] == 0:
            return Hypothesis(text="", confidence=0.0)
        argmax_ids = arr.argmax(axis=1)
        max_probs = arr[np.arange(arr.shape[0]), argmax_ids]

        collapsed: list[int] = []
        emitted_probs: list[float] = []
        prev = -1
        for frame_idx, token_id in enumerate(argmax_ids.tolist()):
            if token_id != prev:
                if token_id != self.blank_id:
                    collapsed.append(token_id)
                    emitted_probs.append(float(max_probs[frame_idx]))
                prev = token_id

        pieces = [self.vocab[t] for t in collapsed if 0 <= t < len(self.vocab)]
        text = "".join(pieces).replace("▁", " ").strip()
        confidence = float(np.mean(emitted_probs)) if emitted_probs else 0.0
        confidence = max(0.0, min(1.0, confidence))
        return Hypothesis(
            text=text,
            confidence=confidence,
            is_final=False,
            tokens=collapsed,
        )

    def decode_logits(self, logits: np.ndarray) -> Hypothesis:
        arr = np.asarray(logits, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"expected (T, V) logits, got {arr.shape}")
        shifted = arr - arr.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return self.decode_probs(probs)
