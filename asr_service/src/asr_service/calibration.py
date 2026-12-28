"""Confidence calibration and Expected Calibration Error (ECE)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass
class ConfidenceCalibrator:
    """Temperature scaling on token-level probability aggregated to sentence level."""

    temperature: float = 1.0

    def calibrate(self, confidence: float) -> float:
        p = max(1e-6, min(1.0 - 1e-6, float(confidence)))
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if abs(self.temperature - 1.0) < 1e-9:
            return p
        logit = math.log(p / (1.0 - p))
        scaled = logit / self.temperature
        return 1.0 / (1.0 + math.exp(-scaled))


def compute_ece(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10
) -> float:
    """Expected Calibration Error over equal-width confidence bins."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(conf.size)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (conf >= bins[i]) & (conf <= bins[i + 1])
        else:
            mask = (conf >= bins[i]) & (conf < bins[i + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(conf[mask].mean())
        avg_acc = float(corr[mask].mean())
        ece += (count / total) * abs(avg_acc - avg_conf)
    return float(ece)
