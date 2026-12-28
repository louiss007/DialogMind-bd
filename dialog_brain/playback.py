"""Playback controller: atomic-aware barge-in + ASR/AEC coordination.

Why this exists
---------------
Layer ④ produces ``GenerationResult`` whose segments carry an ``atomic`` flag.
Amount / rate / card-tail / due-date sentences are ``atomic=True`` and MUST NOT
be cut off mid-sentence; other sentences may be interrupted when the user
barges in (barge-in / 插话).  The controller also bridges TTS playback and ASR
input so the assistant's own voice is not recognized as user speech.

Playback semantics
------------------
* Chunks are played strictly in order; ``turn_id``/``segment_index`` mismatches
  from a stale turn are dropped.
* ``atomic=False`` segment: a barge-in stops playback before the next chunk
  (chunk boundary, <= chunk_ms latency).  The TTS stream is cancelled and all
  later chunks / segments are discarded.
* ``atomic=True`` segment: once the segment has started, a barge-in is
  *deferred* until the segment's ``is_final`` chunk has been played, then
  playback stops before the next segment.  The atomic sentence is never cut.
* Played audio is reported to the echo coordinator as the **playback reference
  signal**; the user microphone frame is then routed through:
    - ``aec`` mode: external echo canceller (reference + mic -> cleaned mic);
    - ``half_duplex`` mode: mic is gated to silence while playing and for
      ``echo_tail_ms`` after stop (no ASR-driven barge-in while gated);
    - ``passthrough`` mode: caller/gateway already handles AEC.
* Interruption records the exact ``PlaybackPosition`` (turn/segment/chunk/
  elapsed ms/text) for audit.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from .asr import ASRResult
from .contracts import GenerationResult
from .tts import TTSCancelledError, TTSChunk, TTSStream

ECHO_MODE_AEC = "aec"
ECHO_MODE_HALF_DUPLEX = "half_duplex"
ECHO_MODE_PASSTHROUGH = "passthrough"
_ECHO_MODES = (ECHO_MODE_AEC, ECHO_MODE_HALF_DUPLEX, ECHO_MODE_PASSTHROUGH)


class PlaybackError(RuntimeError):
    """Raised when playback cannot be started (e.g. already in progress)."""


class AudioSink(Protocol):
    """Downstream audio playback endpoint (phone gateway / speaker / test sink)."""

    def write(self, chunk: TTSChunk) -> None: ...

    def stop(self) -> None: ...


class EchoCanceller(Protocol):
    """External acoustic echo canceller (e.g. WebRTC AEC / speexdsp).

    ``feed_reference`` receives exactly the audio chunks written to the sink;
    ``process_mic`` receives microphone PCM and returns echo-suppressed PCM.
    Implementations must be safe to call from playback and ASR threads.
    """

    def feed_reference(self, pcm: bytes, sample_rate: int) -> None: ...

    def process_mic(self, pcm: bytes, sample_rate: int) -> bytes: ...

    def reset(self) -> None: ...


@dataclass
class PlaybackPosition:
    """Audit record for the last played / interrupt position."""

    turn_id: str
    segment_index: int
    chunk_index: int
    atomic: bool
    text: str
    elapsed_ms: float
    sample_rate: int
    chunk_is_final: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "segment_index": self.segment_index,
            "chunk_index": self.chunk_index,
            "atomic": self.atomic,
            "text": self.text,
            "elapsed_ms": self.elapsed_ms,
            "sample_rate": self.sample_rate,
            "chunk_is_final": self.chunk_is_final,
        }


@dataclass
class PlaybackResult:
    """Summary of one playback turn (for trace / audit / tests)."""

    turn_id: str
    status: str = "completed"  # completed | interrupted
    interrupted: bool = False
    barge_in_requested: bool = False
    deferred_barge_in: bool = False
    reason: str = ""
    barge_in_reason: str = ""
    barge_in_source: str = ""
    barge_in_text: str = ""
    segments_total: int = 0
    segments_completed: int = 0
    chunks_played: int = 0
    audio_ms: float = 0.0
    position: Optional[PlaybackPosition] = None
    interrupted_at: Optional[PlaybackPosition] = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "status": self.status,
            "interrupted": self.interrupted,
            "barge_in_requested": self.barge_in_requested,
            "deferred_barge_in": self.deferred_barge_in,
            "reason": self.reason,
            "barge_in_reason": self.barge_in_reason,
            "barge_in_source": self.barge_in_source,
            "barge_in_text": self.barge_in_text,
            "segments_total": self.segments_total,
            "segments_completed": self.segments_completed,
            "chunks_played": self.chunks_played,
            "audio_ms": round(self.audio_ms, 3),
            "position": self.position.to_dict() if self.position else None,
            "interrupted_at": (
                self.interrupted_at.to_dict() if self.interrupted_at else None
            ),
            "events": list(self.events),
        }


class CollectingSink:
    """AudioSink that records played chunks (tests, demos, offline eval)."""

    def __init__(self) -> None:
        self.chunks: list[TTSChunk] = []
        self.stop_calls = 0
        self.stopped = False

    def write(self, chunk: TTSChunk) -> None:
        self.chunks.append(chunk)

    def stop(self) -> None:
        self.stop_calls += 1
        self.stopped = True

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def pcm(self) -> bytes:
        return b"".join(chunk.audio for chunk in self.chunks)


class PlaybackController:
    """Atomic-aware streaming playback + barge-in controller."""

    def __init__(
        self,
        sink: AudioSink,
        *,
        echo: Optional["EchoCoordinator"] = None,
    ):
        if sink is None:
            raise ValueError("sink is required")
        self.sink = sink
        self.echo: Optional[EchoCoordinator] = None
        self._lock = threading.RLock()
        self._barge_in = threading.Event()
        self._playing = False
        self._turn_id: Optional[str] = None
        self._sample_rate: int = 8000
        self._current_segment_index: Optional[int] = None
        self._current_atomic = False
        self._defer_segment_index: Optional[int] = None
        self._barge_in_reason = ""
        self._barge_in_source = ""
        self._barge_in_text = ""
        self._barge_in_record: Optional[dict[str, Any]] = None
        if echo is not None:
            self.attach_echo(echo)

    # -- state / wiring -----------------------------------------------------

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def barge_in_requested(self) -> bool:
        return self._barge_in.is_set()

    @property
    def current_turn_id(self) -> Optional[str]:
        return self._turn_id

    @property
    def current_segment_index(self) -> Optional[int]:
        return self._current_segment_index

    @property
    def current_atomic(self) -> bool:
        return self._current_atomic

    def attach_echo(self, echo: "EchoCoordinator") -> "EchoCoordinator":
        self.echo = echo
        echo.bind(self)
        return echo

    def request_barge_in(
        self,
        *,
        reason: str = "user_speech",
        text: str = "",
        source: str = "user",
    ) -> bool:
        """Request barge-in from any thread / hook / audio callback.

        Returns ``True`` if playback is active and the request was accepted
        (idempotent for repeated calls); ``False`` when nothing is playing.
        Whether the stop happens immediately or after the current atomic
        segment is decided by the playback loop.
        """
        with self._lock:
            if not self._playing:
                return False
            if self._barge_in.is_set():
                return True
            self._barge_in.set()
            self._barge_in_reason = reason or "user_speech"
            self._barge_in_source = source or "user"
            self._barge_in_text = text or ""
            if self._current_segment_index is not None and self._current_atomic:
                self._defer_segment_index = self._current_segment_index
            else:
                self._defer_segment_index = None
            self._barge_in_record = {
                "type": "barge_in_requested",
                "turn_id": self._turn_id,
                "segment_index": self._current_segment_index,
                "atomic": self._current_atomic,
                "deferred_until_segment_end": self._defer_segment_index is not None,
                "reason": self._barge_in_reason,
                "source": self._barge_in_source,
                "text": self._barge_in_text,
            }
            return True

    # -- playback -----------------------------------------------------------

    def play_generation(
        self,
        result: GenerationResult,
        stream: TTSStream,
        turn_id: str,
        *,
        sample_rate: int = 8000,
        voice: Optional[str] = None,
    ) -> PlaybackResult:
        """Synthesize and play all segments of ``result`` with barge-in support."""
        with self._lock:
            if self._playing:
                raise PlaybackError("playback is already in progress")
            self._playing = True
            self._turn_id = turn_id
            self._sample_rate = int(sample_rate)
            self._current_segment_index = None
            self._current_atomic = False
            self._defer_segment_index = None
            self._barge_in_reason = ""
            self._barge_in_source = ""
            self._barge_in_text = ""
            self._barge_in_record = None
            self._barge_in.clear()

        out = PlaybackResult(turn_id=turn_id, segments_total=len(result.segments))
        out.events.append(
            {
                "type": "playback_started",
                "turn_id": turn_id,
                "sample_rate": int(sample_rate),
                "segments": len(result.segments),
            }
        )

        echo = self.echo
        if echo is not None:
            echo.on_playback_started(turn_id, int(sample_rate))

        stream_started = False
        sink_stopped = False
        interrupted = False
        deferred_honored = False
        stop_reason = ""

        def stop_now(reason: str, *, deferred: bool = False) -> None:
            nonlocal interrupted, deferred_honored, sink_stopped, stop_reason
            interrupted = True
            stop_reason = reason or "barge_in"
            if deferred:
                deferred_honored = True
            if stream_started:
                try:
                    stream.cancel()
                except Exception as exc:  # pragma: no cover - defensive
                    out.events.append({"type": "cancel_error", "error": str(exc)})
            if not sink_stopped:
                sink_stopped = True
                try:
                    self.sink.stop()
                except Exception as exc:  # pragma: no cover - defensive
                    out.events.append({"type": "sink_stop_error", "error": str(exc)})

        def play_chunk(
            chunk: TTSChunk,
            segment_index: int,
            chunk_index: int,
            fallback_text: str,
            segment_atomic: bool,
        ) -> PlaybackPosition:
            if echo is not None:
                echo.on_reference(chunk)
            self.sink.write(chunk)
            sr = (
                int(chunk.sample_rate)
                if getattr(chunk, "sample_rate", 0) and chunk.sample_rate > 0
                else int(sample_rate)
            )
            chunk_ms = (len(chunk.audio) / 2.0) * 1000.0 / sr
            out.chunks_played += 1
            out.audio_ms += chunk_ms
            position = PlaybackPosition(
                turn_id=turn_id,
                segment_index=segment_index,
                chunk_index=chunk_index,
                atomic=bool(segment_atomic or chunk.atomic),
                text=chunk.text or fallback_text,
                elapsed_ms=round(out.audio_ms, 3),
                sample_rate=sr,
                chunk_is_final=bool(chunk.is_final),
            )
            out.position = position
            return position

        try:
            stream.start(turn_id, sample_rate=sample_rate, voice=voice)
            stream_started = True

            for idx, segment in enumerate(result.segments):
                with self._lock:
                    if self._barge_in.is_set():
                        interrupted = True
                        stop_reason = self._barge_in_reason or "barge_in"
                        break
                    self._current_segment_index = idx
                    self._current_atomic = bool(segment.atomic)
                out.events.append(
                    {
                        "type": "segment_started",
                        "segment_index": idx,
                        "atomic": bool(segment.atomic),
                        "text": segment.text,
                    }
                )
                segment_atomic = bool(segment.atomic)
                segment_incomplete = False
                chunk_index = 0
                raw_iter = stream.synthesize_segment(
                    idx, segment.text, atomic=segment_atomic
                )
                try:
                    for chunk in raw_iter:
                        # Drop stale / out-of-order chunks (e.g. old turn leaks).
                        if chunk.turn_id and chunk.turn_id != turn_id:
                            continue
                        if chunk.segment_index != idx:
                            continue
                        chunk_atomic = bool(segment_atomic or chunk.atomic)

                        with self._lock:
                            pending = self._barge_in.is_set()
                            defer = self._defer_segment_index
                            barge_reason = self._barge_in_reason or "barge_in"
                        if pending:
                            protecting_atomic = (
                                defer == idx and segment_atomic and chunk_atomic
                            )
                            if not protecting_atomic:
                                segment_incomplete = True
                                stop_now(barge_reason)
                                break

                        position = play_chunk(
                            chunk, idx, chunk_index, segment.text, segment_atomic
                        )
                        chunk_index += 1

                        with self._lock:
                            pending = self._barge_in.is_set()
                            defer = self._defer_segment_index
                            barge_reason = self._barge_in_reason or "barge_in"
                        if pending:
                            if defer is None:
                                segment_incomplete = not bool(position.chunk_is_final)
                                stop_now(barge_reason)
                                break
                            if defer == idx and segment_atomic:
                                if chunk.is_final:
                                    stop_now(barge_reason, deferred=True)
                                    break
                                # Keep playing the rest of the atomic segment.
                                continue
                            segment_incomplete = not bool(position.chunk_is_final)
                            stop_now(barge_reason)
                            break
                except TTSCancelledError:
                    segment_incomplete = True
                    if self._barge_in.is_set():
                        stop_now(self._barge_in_reason or "barge_in")
                    else:
                        stop_now("stream_cancelled")
                finally:
                    close = getattr(raw_iter, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            pass

                if not segment_incomplete:
                    out.segments_completed += 1
                with self._lock:
                    pending = self._barge_in.is_set()
                    defer = self._defer_segment_index
                    barge_reason = self._barge_in_reason or "barge_in"
                    self._current_segment_index = None
                    self._current_atomic = False
                    self._defer_segment_index = None
                if interrupted:
                    break
                if pending:
                    deferred = bool(defer == idx and segment_atomic)
                    stop_now(barge_reason, deferred=deferred)
                    break
                out.events.append(
                    {"type": "segment_completed", "segment_index": idx}
                )

            if not interrupted:
                finish_iter = stream.finish()
                try:
                    for chunk in finish_iter:
                        if chunk.turn_id and chunk.turn_id != turn_id:
                            continue
                        with self._lock:
                            pending = self._barge_in.is_set()
                            barge_reason = self._barge_in_reason or "barge_in"
                        if pending:
                            stop_now(barge_reason)
                            break
                        sr = (
                            int(chunk.sample_rate)
                            if chunk.sample_rate and chunk.sample_rate > 0
                            else int(sample_rate)
                        )
                        if echo is not None:
                            echo.on_reference(chunk)
                        self.sink.write(chunk)
                        out.chunks_played += 1
                        out.audio_ms += (len(chunk.audio) / 2.0) * 1000.0 / sr
                        out.position = PlaybackPosition(
                            turn_id=turn_id,
                            segment_index=chunk.segment_index,
                            chunk_index=0,
                            atomic=bool(chunk.atomic),
                            text=chunk.text,
                            elapsed_ms=round(out.audio_ms, 3),
                            sample_rate=sr,
                            chunk_is_final=bool(chunk.is_final),
                        )
                finally:
                    close = getattr(finish_iter, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            pass
        except TTSCancelledError:
            # Cancelled outside the per-chunk checks (e.g. before first chunk).
            if not interrupted:
                reason = (
                    self._barge_in_reason
                    if self._barge_in.is_set()
                    else "stream_cancelled"
                )
                stop_now(reason)
        except Exception:
            # TTS synthesis failure: stop any partial audio, then surface error.
            if stream_started:
                try:
                    stream.cancel()
                except Exception:
                    pass
            if not sink_stopped:
                sink_stopped = True
                try:
                    self.sink.stop()
                except Exception:
                    pass
            raise
        finally:
            with self._lock:
                record = self._barge_in_record
            if echo is not None:
                # Set the half-duplex echo tail before _playing flips to False
                # so mic frames can never slip through at the stop boundary.
                echo.on_playback_stopped(
                    turn_id, stop_reason if interrupted else "completed"
                )
            with self._lock:
                self._playing = False
                self._current_segment_index = None
                self._current_atomic = False
                self._defer_segment_index = None
                self._barge_in.clear()
            if record is not None:
                out.barge_in_requested = True
                out.barge_in_reason = str(record.get("reason", ""))
                out.barge_in_source = str(record.get("source", ""))
                out.barge_in_text = str(record.get("text", ""))
                out.events.append(record)
            if interrupted:
                out.status = "interrupted"
                out.interrupted = True
                out.reason = stop_reason
                out.deferred_barge_in = deferred_honored
                out.interrupted_at = out.position
                out.events.append(
                    {
                        "type": "interrupted",
                        "reason": stop_reason,
                        "deferred_barge_in": deferred_honored,
                        "position": out.position.to_dict() if out.position else None,
                    }
                )
            else:
                out.status = "completed"
                out.interrupted = False
                out.deferred_barge_in = False
                out.events.append(
                    {
                        "type": "completed",
                        "chunks_played": out.chunks_played,
                        "audio_ms": round(out.audio_ms, 3),
                    }
                )
            try:
                stream.close()
            except Exception as exc:  # pragma: no cover - defensive
                out.events.append({"type": "close_error", "error": str(exc)})
        return out


class EchoCoordinator:
    """Coordinates playback reference signal with ASR input and barge-in.

    Modes:
      * ``aec``: an :class:`EchoCanceller` receives every played chunk as the
        reference signal; mic frames are cleaned by ``process_mic`` before
        going to ASR; ASR partial/final results may trigger barge-in.
      * ``half_duplex``: no AEC; mic input is replaced by silence while the
        assistant is playing and for ``echo_tail_ms`` after playback stops.
        ASR-derived barge-in is suppressed (use gateway/hardware signal to
        call :meth:`PlaybackController.request_barge_in` directly if needed).
      * ``passthrough``: echo cancellation is handled upstream (phone gateway);
        mic PCM and ASR-derived barge-in pass straight through.
    """

    def __init__(
        self,
        controller: Optional[PlaybackController] = None,
        *,
        aec: Optional[EchoCanceller] = None,
        mode: Optional[str] = None,
        echo_tail_ms: float = 200.0,
        reference_callback: Optional[Callable[[TTSChunk], None]] = None,
        min_barge_in_confidence: float = 0.0,
    ):
        if mode is None:
            mode = ECHO_MODE_AEC if aec is not None else ECHO_MODE_HALF_DUPLEX
        if mode not in _ECHO_MODES:
            raise ValueError(
                f"unknown echo mode {mode!r}; expected one of {_ECHO_MODES}"
            )
        if mode == ECHO_MODE_AEC and aec is None:
            raise ValueError("aec mode requires an EchoCanceller instance")
        if echo_tail_ms < 0:
            raise ValueError("echo_tail_ms must be non-negative")
        self.mode = mode
        self.aec = aec
        self.echo_tail_ms = float(echo_tail_ms)
        self.reference_callback = reference_callback
        self.min_barge_in_confidence = float(min_barge_in_confidence)
        self.controller: Optional[PlaybackController] = None

        self._lock = threading.RLock()
        self._sample_rate = 8000
        self._tail_samples = 0
        self.reference_chunks = 0
        self.reference_bytes = 0
        self.mic_frames = 0
        self.gated_frames = 0
        self.processed_frames = 0
        self.turns_started = 0
        self.turns_stopped = 0
        if controller is not None:
            controller.attach_echo(self)

    # -- controller hooks ---------------------------------------------------

    def bind(self, controller: PlaybackController) -> None:
        self.controller = controller
        if getattr(controller, "echo", None) is not self:
            controller.echo = self

    def on_playback_started(self, turn_id: str, sample_rate: int) -> None:
        with self._lock:
            self._sample_rate = int(sample_rate) if sample_rate else 8000
            self._tail_samples = 0
            self.turns_started += 1

    def on_reference(self, chunk: TTSChunk) -> None:
        with self._lock:
            self.reference_chunks += 1
            self.reference_bytes += len(chunk.audio)
        if self.mode == ECHO_MODE_AEC and self.aec is not None:
            self.aec.feed_reference(chunk.audio, int(chunk.sample_rate))
        if self.reference_callback is not None:
            self.reference_callback(chunk)

    def on_playback_stopped(self, turn_id: str, reason: str) -> None:
        with self._lock:
            self.turns_stopped += 1
            if self.mode == ECHO_MODE_HALF_DUPLEX and self.echo_tail_ms > 0:
                self._tail_samples = int(
                    round(self._sample_rate * self.echo_tail_ms / 1000.0)
                )
            else:
                self._tail_samples = 0

    # -- mic -> ASR path ----------------------------------------------------

    def process_mic(
        self, pcm: bytes, sample_rate: Optional[int] = None
    ) -> bytes:
        """Process one microphone frame before it reaches ASR."""
        data = bytes(pcm)
        with self._lock:
            self.mic_frames += 1
        if not data:
            return b""
        sr = int(sample_rate or self._sample_rate or 8000)

        if self.mode == ECHO_MODE_PASSTHROUGH:
            with self._lock:
                self.processed_frames += 1
            return data

        if self.mode == ECHO_MODE_AEC:
            assert self.aec is not None
            cleaned = bytes(self.aec.process_mic(data, sr))
            with self._lock:
                self.processed_frames += 1
            return cleaned

        # half_duplex: silence while playing and during the echo tail.
        controller = self.controller
        playing = controller is not None and controller.is_playing
        with self._lock:
            if playing:
                self.gated_frames += 1
                return bytes(len(data))
            if self._tail_samples > 0:
                samples = max(1, len(data) // 2)
                self._tail_samples = max(0, self._tail_samples - samples)
                self.gated_frames += 1
                return bytes(len(data))
            self.processed_frames += 1
        return data

    def feed_asr_result(self, result: ASRResult) -> bool:
        """Trigger barge-in from an ASR partial/final result when appropriate."""
        if result is None:
            return False
        text = (result.text or "").strip()
        if not text:
            return False
        if result.confidence < self.min_barge_in_confidence:
            return False
        if self.mode == ECHO_MODE_HALF_DUPLEX:
            return False
        controller = self.controller
        if controller is None or not controller.is_playing:
            return False
        reason = "asr_final" if result.is_final else "asr_partial"
        return controller.request_barge_in(
            reason=reason, text=text, source="asr"
        )

    def route_mic_frame(
        self,
        asr_stream: Any,
        pcm: bytes,
        sample_rate: Optional[int] = None,
    ) -> list[ASRResult]:
        """Process a mic frame, feed it to ``asr_stream`` and handle barge-in.

        Half-duplex gating still feeds silence so ASR frame timing stays
        aligned; AEC/passthrough results from ASR may trigger barge-in via
        :meth:`feed_asr_result`.
        """
        processed = self.process_mic(pcm, sample_rate=sample_rate)
        results = list(asr_stream.push_audio(processed))
        for item in results:
            self.feed_asr_result(item)
        return results

    def reset(self) -> None:
        with self._lock:
            self._tail_samples = 0
        if self.mode == ECHO_MODE_AEC and self.aec is not None:
            reset = getattr(self.aec, "reset", None)
            if callable(reset):
                reset()
