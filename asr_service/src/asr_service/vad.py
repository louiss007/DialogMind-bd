"""Energy-based streaming VAD with silence endpointing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from .config import VADConfig


@dataclass
class VADEvent:
    type: str  # speech_start | speech_end | speech_discard
    start_ms: float
    end_ms: float
    reason: str = "silence"


class EnergyVAD:
    """Frame-wise energy VAD.

    Emits:
      * speech_start on the first active frame
      * speech_end after min_silence_ms of trailing silence (or max utterance)
      * speech_discard if total voiced duration < min_speech_ms
    """

    def __init__(self, config: VADConfig, sample_rate: int):
        self.config = config
        self.sample_rate = sample_rate
        self.frame_samples = int(round(sample_rate * config.frame_ms / 1000.0))
        self.in_speech = False
        self._start_ms = 0.0
        self._last_voice_ms = 0.0
        self._voiced_ms = 0.0

    def _is_active(self, frame: np.ndarray) -> bool:
        if frame.size == 0:
            return False
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
        db = 20.0 * math.log10(rms + 1e-12)
        return db >= self.config.energy_threshold_db

    def push(self, frame: np.ndarray, frame_start_ms: float) -> Optional[VADEvent]:
        duration = frame.size * 1000.0 / self.sample_rate
        active = self._is_active(frame)

        if not self.in_speech:
            if not active:
                return None
            self.in_speech = True
            self._start_ms = frame_start_ms
            self._last_voice_ms = frame_start_ms + duration
            self._voiced_ms = duration
            return VADEvent("speech_start", self._start_ms, self._last_voice_ms, reason="onset")

        if active:
            self._last_voice_ms = frame_start_ms + duration
            self._voiced_ms += duration
            if self._last_voice_ms - self._start_ms >= self.config.max_utterance_ms:
                event = self._finalize("max_length")
                return event
            return None

        silence_ms = (frame_start_ms + duration) - self._last_voice_ms
        if silence_ms >= self.config.min_silence_ms:
            return self._finalize("silence")
        return None

    def _finalize(self, reason: str) -> VADEvent:
        start, end, voiced = self._start_ms, self._last_voice_ms, self._voiced_ms
        self.in_speech = False
        self._start_ms = 0.0
        self._last_voice_ms = 0.0
        self._voiced_ms = 0.0
        if voiced < self.config.min_speech_ms:
            return VADEvent("speech_discard", start, end, reason="too_short")
        return VADEvent("speech_end", start, end, reason=reason)

    def flush(self, now_ms: float) -> Optional[VADEvent]:
        if not self.in_speech:
            return None
        return self._finalize("flush")
