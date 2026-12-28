"""TTS contract, MockTTS, and GenerationResult -> audio chunk chain (TTS step 1).

Layer ④ produces ``GenerationResult`` whose segments are already spoken-form
Chinese with ``atomic`` markers. This module defines the TTS-side contract so a
real vendor/self-hosted adapter can be dropped in later:

  * ``TTSChunk``  : audio slice + segment/turn/atomic metadata
  * ``TTSStream`` : streaming synthesis Protocol
  * ``MockTTS``   : deterministic silent PCM16 synthesizer for tests/demos
  * ``synthesize_generation`` : drives a TTSStream over a GenerationResult
  * ``chunks_to_pcm``         : concatenate chunk audio

Facts are never synthesized here: ``GenerationResult`` text already passed
layer ④ assertions and read-rules (speech.py), so TTS must not re-normalize.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Optional, Protocol

from .contracts import GenerationResult


class TTSError(Exception):
    pass


class TTSStreamError(TTSError):
    pass


class TTSCancelledError(TTSError):
    pass


@dataclass
class TTSChunk:
    audio: bytes = field(repr=False)
    is_final: bool
    segment_index: int
    turn_id: str
    text: str = ""
    atomic: bool = False
    sample_rate: int = 8000
    provider: str = "mock"
    timestamps: Optional[dict[str, Any]] = None

    @property
    def num_samples(self) -> int:
        return len(self.audio) // 2

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable view (audio base64-encoded) for wire protocols/logs."""
        return {
            "audio_b64": base64.b64encode(self.audio).decode("ascii"),
            "audio_bytes": len(self.audio),
            "is_final": self.is_final,
            "segment_index": self.segment_index,
            "turn_id": self.turn_id,
            "text": self.text,
            "atomic": self.atomic,
            "sample_rate": self.sample_rate,
            "provider": self.provider,
            "timestamps": self.timestamps,
        }


class TTSStream(Protocol):
    """Streaming TTS contract (synchronous iterables).

    Lifecycle per assistant turn:
        start(turn_id, sample_rate, voice)
        synthesize_segment(segment_index, text, atomic) -> Iterable[TTSChunk]
        ... one call per OutputSegment in order ...
        finish() -> Iterable[TTSChunk]
        close()
    ``cancel()`` may be called between segments (barge-in); subsequent
    synthesis calls must not produce more audio for that turn.
    """

    def start(
        self,
        turn_id: str,
        sample_rate: int = 8000,
        voice: Optional[str] = None,
    ) -> None: ...

    def synthesize_segment(
        self,
        segment_index: int,
        text: str,
        atomic: bool = False,
    ) -> Iterable[TTSChunk]: ...

    def finish(self) -> Iterable[TTSChunk]: ...

    def cancel(self) -> None: ...

    def close(self) -> None: ...


class MockTTS:
    """Deterministic silent-PCM16 TTS stream for tests, demos and local dev.

    Audio duration is ``len(text) * ms_per_char`` split into ``chunk_ms``
    chunks. Each segment's last chunk has ``is_final=True``.
    """

    provider = "mock"

    def __init__(
        self,
        ms_per_char: float = 120.0,
        chunk_ms: float = 100.0,
        fail_on_segment: Optional[int] = None,
        chunk_callback: Optional[Any] = None,
    ):
        self.ms_per_char = float(ms_per_char)
        self.chunk_ms = float(chunk_ms)
        self.fail_on_segment = fail_on_segment
        # Optional callable(chunk) invoked as each chunk is yielded (for tests
        # simulating progressive playback / timing).
        self.chunk_callback = chunk_callback

        self.started = False
        self.closed = False
        self.cancelled = False
        self.turn_id: Optional[str] = None
        self.sample_rate: int = 8000
        self.voice: Optional[str] = None
        self.segments_synthesized: int = 0
        self.chunks_emitted: int = 0
        self._current_segment_index: Optional[int] = None

    # -- TTSStream implementation -----------------------------------------

    def start(
        self,
        turn_id: str,
        sample_rate: int = 8000,
        voice: Optional[str] = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.started = True
        self.closed = False
        self.cancelled = False
        self.turn_id = turn_id
        self.sample_rate = int(sample_rate)
        self.voice = voice
        self.segments_synthesized = 0
        self.chunks_emitted = 0
        self._current_segment_index = None

    def synthesize_segment(
        self,
        segment_index: int,
        text: str,
        atomic: bool = False,
    ) -> Iterator[TTSChunk]:
        self._require_started()
        if self.cancelled:
            raise TTSCancelledError("TTS stream was cancelled")
        if self.fail_on_segment is not None and segment_index == self.fail_on_segment:
            raise TTSStreamError(f"simulated synthesis failure on segment {segment_index}")
        self._current_segment_index = segment_index
        if not text:
            return
        total_samples = max(1, len(text)) * self._samples_per_char()
        chunk_samples = max(1, int(round(self.sample_rate * self.chunk_ms / 1000.0)))

        offset = 0
        while offset < total_samples:
            count = min(chunk_samples, total_samples - offset)
            is_final = offset + count >= total_samples
            audio = bytes(count * 2)  # silent PCM16 little-endian
            chunk = TTSChunk(
                audio=audio,
                is_final=is_final,
                segment_index=segment_index,
                turn_id=self.turn_id or "",
                text=text,
                atomic=atomic,
                sample_rate=self.sample_rate,
                provider=self.provider,
            )
            offset += count
            self.chunks_emitted += 1
            if self.chunk_callback is not None:
                self.chunk_callback(chunk)
            yield chunk
        self.segments_synthesized += 1

    def finish(self) -> Iterable[TTSChunk]:
        self._require_started()
        return []

    def cancel(self) -> None:
        self.cancelled = True

    def close(self) -> None:
        self.closed = True

    # -- helpers -----------------------------------------------------------

    def _require_started(self) -> None:
        if not self.started:
            raise TTSError("TTS stream not started; call start(turn_id) first")

    def _samples_per_char(self) -> int:
        return max(1, int(round(self.sample_rate * self.ms_per_char / 1000.0)))


def synthesize_generation(
    result: GenerationResult,
    stream: TTSStream,
    turn_id: str,
    sample_rate: int = 8000,
    voice: Optional[str] = None,
) -> list[TTSChunk]:
    """Drive a TTSStream over every segment of a GenerationResult.

    Preserves segment order and propagates each segment's ``atomic`` flag onto
    its chunks. Always closes the stream (even on error).
    """
    stream.start(turn_id, sample_rate=sample_rate, voice=voice)
    chunks: list[TTSChunk] = []
    try:
        for index, segment in enumerate(result.segments):
            for chunk in stream.synthesize_segment(index, segment.text, atomic=segment.atomic):
                chunks.append(chunk)
        chunks.extend(stream.finish())
    finally:
        stream.close()
    return chunks


def chunks_to_pcm(chunks: Iterable[TTSChunk]) -> bytes:
    """Concatenate chunk audio into one PCM16 byte stream."""
    return b"".join(chunk.audio for chunk in chunks)
