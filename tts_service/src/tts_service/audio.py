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


class StreamingResampler:
    """Stateful rational resampler for chunk-by-chunk streaming audio.

    Unlike calling ``resample_audio`` per chunk, this keeps filter/buffer state
    across calls so chunk boundaries are continuous (no edge dips/clicks).
    Uses a polyphase FIR (scipy) with a small constant group delay; falls back
    to stateful linear interpolation without scipy.
    """

    def __init__(self, src_rate: int, dst_rate: int):
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        if self.src_rate <= 0 or self.dst_rate <= 0:
            raise ValueError("sample rates must be positive")
        g = math.gcd(self.src_rate, self.dst_rate)
        self.up = self.dst_rate // g
        self.down = self.src_rate // g
        self._h: np.ndarray | None = None
        if self.up != self.down:
            try:
                from scipy.signal import firwin

                half_len = 10 * max(self.up, self.down)
                h = firwin(
                    2 * half_len + 1,
                    1.0 / max(self.up, self.down),
                    window=("kaiser", 5.0),
                )
                self._h = np.asarray(h * self.up, dtype=np.float64)
            except Exception:
                self._h = None
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start = 0
        self._total_in = 0
        self._next_out = 0
        self._taps = (
            (self._h.size - 1) // self.up + 1 if self._h is not None else 0
        )

    def process(self, samples: np.ndarray) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)
        if self.up == self.down:
            return arr.copy()
        self._buf = np.concatenate([self._buf, arr])
        self._total_in += arr.size
        out_count = (self._total_in * self.up + self.down - 1) // self.down
        if out_count <= self._next_out:
            self._trim()
            return np.zeros(0, dtype=np.float32)
        m = np.arange(self._next_out, out_count, dtype=np.int64)
        if self._h is None:
            out = self._linear_interp(m)
        else:
            out = self._polyphase(m)
        self._next_out = int(out_count)
        self._trim()
        return out.astype(np.float32)

    def flush(self) -> np.ndarray:
        """Return any trailing samples (currently none for this design)."""
        return np.zeros(0, dtype=np.float32)

    def _polyphase(self, m: np.ndarray) -> np.ndarray:
        prod = m * self.down
        base = prod // self.up
        phase = prod % self.up
        j = np.arange(self._taps, dtype=np.int64)
        k = phase[:, None] + j[None, :] * self.up
        idx = base[:, None] - j[None, :]
        valid = (k < self._h.size) & (idx >= max(0, self._buf_start))
        k_clipped = np.clip(k, 0, self._h.size - 1)
        coef = self._h[k_clipped]
        local = np.clip(
            idx - self._buf_start, 0, max(self._buf.size - 1, 0)
        )
        vals = self._buf[local].astype(np.float64)
        return np.sum(np.where(valid, vals * coef, 0.0), axis=1)

    def _linear_interp(self, m: np.ndarray) -> np.ndarray:
        pos = m.astype(np.float64) * self.down / self.up
        i0 = np.floor(pos).astype(np.int64)
        frac = pos - i0
        i1 = np.minimum(i0 + 1, self._total_in - 1)
        local0 = np.clip(i0 - self._buf_start, 0, self._buf.size - 1)
        local1 = np.clip(i1 - self._buf_start, 0, self._buf.size - 1)
        x0 = self._buf[local0].astype(np.float64)
        x1 = self._buf[local1].astype(np.float64)
        return x0 * (1.0 - frac) + x1 * frac

    def _trim(self) -> None:
        if self.up == self.down or self._total_in == 0:
            return
        pos = self._next_out * self.down / self.up
        base = int(math.floor(pos))
        if self._h is None:
            keep_from = max(0, base)
        else:
            keep_from = max(0, base - (self._taps - 1))
        if keep_from <= self._buf_start:
            return
        drop = keep_from - self._buf_start
        if drop >= self._buf.size:
            self._buf = np.zeros(0, dtype=np.float32)
        else:
            self._buf = self._buf[drop:]
        self._buf_start = keep_from


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=np.float32)
    if len(data) % 2:
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
