"""Audio helpers: PCM16 decoding and simple resampling."""

from __future__ import annotations

import numpy as np


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    """Decode little-endian signed 16-bit PCM bytes to float32 in [-1, 1]."""
    if not data:
        return np.zeros(0, dtype=np.float32)
    if len(data) % 2:
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Lightweight linear resampler for non-critical paths / tests."""
    if src_rate == dst_rate or samples.size == 0:
        return np.asarray(samples, dtype=np.float32)
    duration = samples.size / float(src_rate)
    dst_len = max(1, int(round(duration * dst_rate)))
    src_positions = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_positions = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(dst_positions, src_positions, samples).astype(np.float32)
