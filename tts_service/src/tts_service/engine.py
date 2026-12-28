"""TTS session engine: text frontend -> backend units -> chunked PCM audio."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable, Iterator, Optional

from .backends.base import TTSBackend
from .backends.mock import MockTTSBackend
from .config import ServiceConfig
from .errors import TTSBackendError, TTSCancelledError, TTSConfigError, TTSInputError, TTSServiceError
from .protocol import TTSAudioChunk
from .text_frontend import FrontendResult, TextFrontend

BackendFactory = Callable[[], TTSBackend]


def default_backend_factory(config: ServiceConfig) -> BackendFactory:
    if config.backend == "mock":
        return lambda: MockTTSBackend(config.mock)
    if config.backend == "sherpa_onnx":
        from .backends.sherpa import make_sherpa_backend_factory

        return make_sherpa_backend_factory(config.sherpa)
    if config.backend in ("cosyvoice", "cosyvoice2"):
        from .backends.cosyvoice import make_cosyvoice_backend_factory

        return make_cosyvoice_backend_factory(config.cosyvoice)
    raise ValueError(f"unknown backend: {config.backend}")


def _silence_bytes(duration_ms: float, sample_rate: int) -> bytes:
    samples = max(1, int(round(sample_rate * duration_ms / 1000.0)))
    return bytes(samples * 2)


class TTSSession:
    def __init__(
        self,
        config: ServiceConfig,
        backend: TTSBackend,
        session_id: str,
        frontend: Optional[TextFrontend] = None,
    ):
        self.config = config
        self.backend = backend
        self.session_id = session_id
        self.frontend = frontend or TextFrontend(config.lexicon, config.text)

        self.turn_id: Optional[str] = None
        self.voice: str = config.default_voice
        self.sample_rate: int = config.sample_rate
        self.encoding: str = config.encoding
        self.speed: float = 1.0
        self.volume: float = 1.0
        self.enable_tn: bool = False

        self._seq = 0
        self._cancelled = threading.Event()
        self._closed = False
        self.segments_synthesized = 0
        self.chunks_emitted = 0
        self.last_frontend: Optional[FrontendResult] = None
        self._started = False

    # -- lifecycle / control ------------------------------------------------

    def start_turn(
        self,
        turn_id: str,
        sample_rate: Optional[int] = None,
        voice: Optional[str] = None,
        speed: float = 1.0,
        volume: float = 1.0,
        encoding: Optional[str] = None,
        enable_tn: Optional[bool] = None,
    ) -> None:
        if self._closed:
            raise TTSServiceError("session is closed")
        if enable_tn:
            raise TTSConfigError(
                "enable_tn is not supported: text is already spoken-form from GenerationResult"
            )
        if speed <= 0:
            raise TTSInputError("speed must be positive")
        if volume < 0:
            raise TTSInputError("volume must be non-negative")
        rate = int(sample_rate or self.config.sample_rate)
        if rate <= 0:
            raise TTSInputError("sample_rate must be positive")
        voice_id = voice or self.config.default_voice
        enc = encoding or self.config.encoding
        if enc != "pcm_s16le":
            raise TTSConfigError(f"unsupported encoding: {enc} (MVP supports pcm_s16le)")

        self.turn_id = turn_id
        self.sample_rate = rate
        self.voice = voice_id
        self.encoding = enc
        self.speed = float(speed)
        self.volume = float(volume)
        self.enable_tn = False
        self._cancelled.clear()
        self._seq = 0
        self.segments_synthesized = 0
        self.chunks_emitted = 0
        self._started = True
        try:
            self.backend.prepare(voice_id, rate, self.speed, self.volume)
        except Exception as exc:
            raise TTSBackendError(f"backend prepare failed: {exc}") from exc

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def started(self) -> bool:
        return self._started

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        self._closed = True
        self._cancelled.set()
        self._started = False

    # -- synthesis ----------------------------------------------------------

    def synthesize_segment(
        self,
        segment_index: int,
        text: str,
        atomic: bool = False,
        enable_tn: Optional[bool] = None,
    ) -> Iterator[TTSAudioChunk]:
        if self._closed:
            raise TTSServiceError("session is closed")
        if not self._started:
            raise TTSServiceError("turn not started; call start_turn() first")
        if self._cancelled.is_set():
            raise TTSCancelledError("turn was cancelled")

        frontend_result = self.frontend.process(text, enable_tn=enable_tn)
        self.last_frontend = frontend_result

        def raw_chunks() -> Iterator[bytes]:
            units = frontend_result.units
            for idx, unit in enumerate(units):
                try:
                    produced = self.backend.synthesize_unit(
                        unit.text, pronunciations=frontend_result.pronunciations
                    )
                    for audio in produced:
                        if audio:
                            yield audio
                except TTSBackendError:
                    raise
                except Exception as exc:
                    raise TTSBackendError(f"backend synthesis failed: {exc}") from exc
                if idx < len(units) - 1 and unit.pause_ms > 0:
                    yield _silence_bytes(unit.pause_ms, self.sample_rate)

        previous: Optional[bytes] = None
        for audio in raw_chunks():
            if self._cancelled.is_set():
                return
            if previous is not None:
                yield self._make_chunk(
                    previous, segment_index, text, atomic, is_final=False
                )
            previous = audio
        if previous is not None and not self._cancelled.is_set():
            yield self._make_chunk(
                previous, segment_index, text, atomic, is_final=True
            )
        if not self._cancelled.is_set():
            self.segments_synthesized += 1

    def finish(self) -> Iterator[TTSAudioChunk]:
        if not self._started:
            raise TTSServiceError("turn not started")
        return iter(())

    # -- internals ----------------------------------------------------------

    def _make_chunk(
        self,
        audio: bytes,
        segment_index: int,
        text: str,
        atomic: bool,
        is_final: bool,
    ) -> TTSAudioChunk:
        chunk = TTSAudioChunk(
            audio=audio,
            is_final=is_final,
            segment_index=segment_index,
            turn_id=self.turn_id or "",
            seq=self._seq,
            atomic=atomic,
            sample_rate=self.sample_rate,
            encoding=self.encoding,
            text=text,
            provider=self.config.provider_name,
        )
        self._seq += 1
        self.chunks_emitted += 1
        return chunk


class TTSServiceEngine:
    """Session manager + backend factory."""

    def __init__(
        self,
        config: Optional[ServiceConfig] = None,
        backend_factory: Optional[BackendFactory] = None,
    ):
        self.config = config or ServiceConfig()
        # Validate frontend config (e.g. enable_tn must be False).
        self.frontend = TextFrontend(self.config.lexicon, self.config.text)
        self.backend_factory = backend_factory or default_backend_factory(self.config)
        self.sessions: dict[str, TTSSession] = {}

    def create_session(self, session_id: str) -> TTSSession:
        if session_id in self.sessions:
            raise TTSConfigError(f"session already exists: {session_id}")
        if len(self.sessions) >= self.config.max_sessions:
            raise TTSServiceError("too many active sessions")
        session = TTSSession(
            self.config, self.backend_factory(), session_id, frontend=self.frontend
        )
        self.sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[TTSSession]:
        return self.sessions.get(session_id)

    def close_session(self, session_id: str) -> None:
        session = self.sessions.pop(session_id, None)
        if session is not None:
            session.close()
