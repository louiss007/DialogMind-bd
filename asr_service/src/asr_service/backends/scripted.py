"""Deterministic scripted backend for tests, demos and offline eval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from ..decoder import Hypothesis


@dataclass
class ScriptedUtterance:
    text: str
    confidence: float = 0.9
    frames_per_char: int = 2

    @classmethod
    def coerce(cls, item: "ScriptedUtterance | dict[str, Any] | str") -> "ScriptedUtterance":
        if isinstance(item, ScriptedUtterance):
            return item
        if isinstance(item, str):
            return cls(text=item)
        if isinstance(item, dict):
            return cls(
                text=str(item.get("text", "")),
                confidence=float(item.get("confidence", 0.9)),
                frames_per_char=int(item.get("frames_per_char", 2)),
            )
        raise TypeError(f"unsupported scripted utterance: {type(item)!r}")


class ScriptedBackend:
    """Emits partial prefixes as audio frames accumulate; full text on finalize.

    Each ``reset`` advances to the next scripted utterance (one per VAD-detected
    speech segment).
    """

    def __init__(self, utterances: Iterable[ScriptedUtterance | dict[str, Any] | str]):
        self._utterances = [ScriptedUtterance.coerce(u) for u in utterances]
        self._next_index = 0
        self._current = ScriptedUtterance("", 0.0)
        self._frames_seen = 0
        self._hotwords: list[str] = []

    def reset(self, sample_rate: int, hotwords: list[str]) -> None:
        self._hotwords = list(hotwords)
        if self._next_index < len(self._utterances):
            self._current = self._utterances[self._next_index]
            self._next_index += 1
        else:
            self._current = ScriptedUtterance("", 0.0)
        self._frames_seen = 0

    def accept_features(self, features: np.ndarray) -> Hypothesis:
        if features.size:
            frames = features.shape[1] if features.ndim == 2 else 0
            self._frames_seen += frames
        return self._partial_from_progress()

    def finalize(self) -> Hypothesis:
        return Hypothesis(
            text=self._current.text,
            confidence=max(0.0, min(1.0, float(self._current.confidence))),
            is_final=True,
        )

    def _partial_from_progress(self) -> Hypothesis:
        text = self._current.text
        if not text or self._frames_seen <= 0:
            return Hypothesis(text="", confidence=0.0, is_final=False)
        chars = self._frames_seen // max(1, self._current.frames_per_char)
        chars = max(1, min(len(text), chars))
        partial = text[:chars]
        progress = chars / float(len(text))
        confidence = self._current.confidence * (0.4 + 0.6 * progress)
        return Hypothesis(
            text=partial,
            confidence=max(0.0, min(1.0, confidence)),
            is_final=False,
        )
