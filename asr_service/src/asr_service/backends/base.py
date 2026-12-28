"""Pluggable streaming ASR backend interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..decoder import Hypothesis


class StreamingBackend(Protocol):
    """Per-utterance streaming backend.

    The engine calls ``reset`` at speech onset, feeds new Fbank frames via
    ``accept_features`` (returns the current partial hypothesis), and calls
    ``finalize`` once the VAD detects utterance end.
    """

    def reset(self, sample_rate: int, hotwords: list[str]) -> None: ...

    def accept_features(self, features: np.ndarray) -> Hypothesis: ...

    def finalize(self) -> Hypothesis: ...
