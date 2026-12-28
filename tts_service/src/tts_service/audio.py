"""Audio conversion helpers (numpy + optional scipy)."""

from __future__ import annotations

import math

import numpy as np


def resample_audio(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample float32 mono audio between sample rates (polyphase if scipy available)."""
    arr = np.asarray(samples, dtype=np.float32)
    if src_rate == dst_rate or arr.size == 0:
        return arr
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(src_rate), int(dst_rate))
        resampled = resample_poly(arr, int(dst_rate) // g, int(src_rate) // g)
        return resampled.astype(np.float32)
    except Exception:
        duration = arr.size / float(src_rate)
        dst_len = max(1, int(round(duration * dst_rate)))
        src_pos = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
        dst_pos = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
        return np.interp(dst_pos, src_pos, arr).astype(np.float32)


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=np.float32)
    if len(data) % 2:
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
