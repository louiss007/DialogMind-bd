"""Pluggable TTS backend interface."""

from __future__ import annotations

from typing import Iterable, Optional, Protocol


class TTSBackend(Protocol):
    """Synthesizes one text unit into PCM16 audio chunks at the prepared rate."""

    def prepare(
        self,
        voice: str,
        sample_rate: int,
        speed: float = 1.0,
        volume: float = 1.0,
    ) -> None: ...

    def synthesize_unit(
        self,
        text: str,
        pronunciations: Optional[dict[str, str]] = None,
    ) -> Iterable[bytes]: ...
