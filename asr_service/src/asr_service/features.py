"""Streaming Fbank feature extractor (numpy only).

Produces log-mel filterbank features with (n_mels, T) layout, keeping frame
boundaries identical to the training pipeline described in the design doc.
"""

from __future__ import annotations

import numpy as np

from .audio import pcm16_bytes_to_float32
from .config import FbankConfig


def _hz_to_mel(freq: float) -> float:
    return 2595.0 * np.log10(1.0 + freq / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


class FbankExtractor:
    def __init__(self, config: FbankConfig):
        self.config = config
        sr = config.sample_rate
        self.frame_len = int(round(sr * config.frame_ms / 1000.0))
        self.hop_len = int(round(sr * config.hop_ms / 1000.0))
        self.n_fft = int(config.n_fft)
        if self.n_fft < self.frame_len:
            self.n_fft = 1 << (self.frame_len - 1).bit_length()
        self._window = np.hamming(self.frame_len).astype(np.float32)
        self._mel_fb = self._build_mel_filterbank()
        self._buffer = np.zeros(0, dtype=np.float32)
        self._prev_sample: float = 0.0
        self._prev_set = False

    @property
    def n_mels(self) -> int:
        return self.config.n_mels

    def _build_mel_filterbank(self) -> np.ndarray:
        cfg = self.config
        high_freq = cfg.high_freq if cfg.high_freq is not None else cfg.sample_rate / 2.0
        fft_freqs = np.linspace(0.0, cfg.sample_rate / 2.0, self.n_fft // 2 + 1)
        mel_points = np.linspace(
            _hz_to_mel(cfg.low_freq), _hz_to_mel(high_freq), cfg.n_mels + 2
        )
        hz_points = _mel_to_hz(mel_points)
        fb = np.zeros((cfg.n_mels, fft_freqs.size), dtype=np.float32)
        for m in range(cfg.n_mels):
            left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
            if center <= left or right <= center:
                continue
            up = (fft_freqs - left) / (center - left)
            down = (right - fft_freqs) / (right - center)
            fb[m] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
        return fb

    def _apply_preemphasis(self, samples: np.ndarray) -> np.ndarray:
        if samples.size == 0:
            return samples
        if not self._prev_set:
            prev = np.concatenate(([samples[0]], samples[:-1]))
            self._prev_set = True
        else:
            prev = np.concatenate(([self._prev_sample], samples[:-1]))
        self._prev_sample = float(samples[-1])
        return samples - np.float32(self.config.preemphasis) * prev

    def _frame_to_fbank(self, frame: np.ndarray) -> np.ndarray:
        windowed = frame * self._window
        spectrum = np.fft.rfft(windowed, n=self.n_fft)
        power = (spectrum.real ** 2 + spectrum.imag ** 2) / float(self.n_fft)
        mel = self._mel_fb @ power.astype(np.float32)
        return np.log(np.maximum(mel, self.config.log_eps)).astype(np.float32)

    def accept_pcm(self, pcm: bytes | np.ndarray) -> np.ndarray:
        """Feed audio samples; returns new feature frames shaped (n_mels, T)."""
        samples = pcm16_bytes_to_float32(pcm) if isinstance(pcm, (bytes, bytearray)) else np.asarray(pcm, dtype=np.float32)
        if samples.size:
            emphasized = self._apply_preemphasis(samples)
            if self._buffer.size:
                self._buffer = np.concatenate([self._buffer, emphasized])
            else:
                self._buffer = emphasized
        frames: list[np.ndarray] = []
        while self._buffer.size >= self.frame_len:
            frame = self._buffer[: self.frame_len]
            frames.append(self._frame_to_fbank(frame))
            self._buffer = self._buffer[self.hop_len :]
        if not frames:
            return np.zeros((self.n_mels, 0), dtype=np.float32)
        return np.stack(frames, axis=1)

    def flush(self) -> np.ndarray:
        """Flush remaining buffered samples as zero-padded tail frames."""
        frames: list[np.ndarray] = []
        while self._buffer.size > 0:
            if self._buffer.size >= self.frame_len:
                frame = self._buffer[: self.frame_len]
            else:
                pad = self.frame_len - self._buffer.size
                frame = np.pad(self._buffer, (0, pad))
            frames.append(self._frame_to_fbank(frame))
            self._buffer = self._buffer[self.hop_len :]
        if not frames:
            return np.zeros((self.n_mels, 0), dtype=np.float32)
        return np.stack(frames, axis=1)
