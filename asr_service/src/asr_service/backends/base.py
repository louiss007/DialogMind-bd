"""Pluggable streaming ASR backend interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..decoder import Hypothesis


class StreamingBackend(Protocol):
    """Per-utterance streaming backend fed with Fbank features.

    The engine calls ``reset`` at speech onset, feeds new Fbank frames via
    ``accept_features`` (returns the current partial hypothesis), and calls
    ``finalize`` once the VAD detects utterance end.
    """

    def reset(self, sample_rate: int, hotwords: list[str]) -> None: ...

    def accept_features(self, features: np.ndarray) -> Hypothesis: ...

    def finalize(self) -> Hypothesis: ...


class RawAudioStreamingBackend(Protocol):
    """Per-utterance streaming backend that runs its own audio frontend.

    Set class attribute ``requires_raw_audio = True`` and implement
    ``accept_audio`` (20ms float32 frames at the session sample rate).
    """

    requires_raw_audio: bool

    def reset(self, sample_rate: int, hotwords: list[str]) -> None: ...

    def accept_audio(self, frame: np.ndarray) -> Hypothesis: ...

    def finalize(self) -> Hypothesis: ...
