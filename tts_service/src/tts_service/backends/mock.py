"""Deterministic silent-PCM16 mock TTS backend for tests/demos."""

from __future__ import annotations

from typing import Iterable, Optional

from ..config import MockBackendConfig


class MockTTSBackend:
    provider = "mock"

    def __init__(self, config: Optional[MockBackendConfig] = None):
        self.config = config or MockBackendConfig()
        self.voice: str = "female_service_01"
        self.sample_rate: int = 8000
        self.speed: float = 1.0
        self.volume: float = 1.0
        self.prepared = False
        self.units_synthesized = 0

    def prepare(
        self,
        voice: str,
        sample_rate: int,
        speed: float = 1.0,
        volume: float = 1.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if speed <= 0:
            raise ValueError("speed must be positive")
        if volume < 0:
            raise ValueError("volume must be non-negative")
        self.voice = voice
        self.sample_rate = int(sample_rate)
        self.speed = float(speed)
        self.volume = float(volume)
        self.prepared = True
        self.units_synthesized = 0

    def synthesize_unit(
        self,
        text: str,
        pronunciations: Optional[dict[str, str]] = None,
    ) -> Iterable[bytes]:
        if not self.prepared:
            raise RuntimeError("backend not prepared; call prepare() first")
        if not text:
            return
        ms_per_char = self.config.ms_per_char / max(self.speed, 1e-6)
        total_ms = len(text) * ms_per_char
        total_samples = max(1, int(round(self.sample_rate * total_ms / 1000.0)))
        chunk_samples = max(
            1, int(round(self.sample_rate * self.config.chunk_ms / 1000.0))
        )
        offset = 0
        while offset < total_samples:
            count = min(chunk_samples, total_samples - offset)
            yield bytes(count * 2)  # silent PCM16 LE
            offset += count
        self.units_synthesized += 1
