"""Streaming ASR session engine: VAD endpointing + features + backend + postprocess."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .audio import pcm16_bytes_to_float32
from .backends.base import StreamingBackend
from .backends.scripted import ScriptedBackend, ScriptedUtterance
from .calibration import ConfidenceCalibrator
from .config import ServiceConfig
from .features import FbankExtractor
from .postprocess import PostProcessor
from .protocol import RecognitionResult
from .vad import EnergyVAD

BackendFactory = Callable[[], StreamingBackend]


def default_backend_factory(config: ServiceConfig) -> BackendFactory:
    if config.backend == "scripted":
        utterances = [ScriptedUtterance.coerce(u) for u in config.scripted_utterances]
        return lambda: ScriptedBackend(utterances)
    if config.backend == "onnx":
        from .backends.onnx_ctc import OnnxCTCBackend

        return lambda: OnnxCTCBackend(config.onnx)
    if config.backend == "funasr":
        from .backends.funasr import make_funasr_backend_factory

        return make_funasr_backend_factory(config.funasr)
    raise ValueError(f"unknown backend: {config.backend}")


class ASRSession:
    def __init__(
        self,
        config: ServiceConfig,
        backend: StreamingBackend,
        session_id: str,
        calibrator: Optional[ConfidenceCalibrator] = None,
    ):
        self.config = config
        self.backend = backend
        self.session_id = session_id
        self.sample_rate = config.sample_rate
        self.hotwords = list(config.hotwords)
        self.enable_itn = config.enable_itn
        self.vad = EnergyVAD(config.vad, config.sample_rate)
        self.vad_frame_samples = self.vad.frame_samples
        self.calibrator = calibrator or ConfidenceCalibrator()
        self._uses_raw_audio = bool(getattr(backend, "requires_raw_audio", False))

        self._pending = np.zeros(0, dtype=np.float32)
        self._stream_ms = 0.0
        self._turn_active = False
        self._turn_extractor: Optional[FbankExtractor] = None
        self._turn_index = 0
        self._current_turn_id: Optional[str] = None
        self._turn_start_ms = 0.0
        self._last_partial_text = ""
        self._closed = False

    # -- configuration / lifecycle -----------------------------------------

    def configure(
        self,
        hotwords: Optional[list[str]] = None,
        enable_itn: Optional[bool] = None,
        enable_punctuation: Optional[bool] = None,
    ) -> None:
        if hotwords is not None:
            self.hotwords = list(hotwords)
        if enable_itn is not None:
            self.enable_itn = bool(enable_itn)
        if enable_punctuation is not None:
            self.config.enable_punctuation = bool(enable_punctuation)

    def close(self) -> None:
        self._closed = True
        self._pending = np.zeros(0, dtype=np.float32)
        self._turn_active = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def offtime_ms(self) -> float:
        return self._stream_ms

    # -- audio ingestion ----------------------------------------------------

    def push_audio(self, pcm: bytes | np.ndarray) -> list[RecognitionResult]:
        samples = (
            pcm16_bytes_to_float32(pcm)
            if isinstance(pcm, (bytes, bytearray))
            else np.asarray(pcm, dtype=np.float32)
        )
        if samples.size == 0:
            return []
        if self._pending.size:
            self._pending = np.concatenate([self._pending, samples])
        else:
            self._pending = samples
        return self._process_pending()

    def _process_pending(self) -> list[RecognitionResult]:
        results: list[RecognitionResult] = []
        frame_samples = self.vad_frame_samples
        frame_ms = frame_samples * 1000.0 / self.sample_rate
        while self._pending.size >= frame_samples:
            frame = self._pending[:frame_samples]
            self._pending = self._pending[frame_samples:]
            frame_start_ms = self._stream_ms
            self._stream_ms += frame_ms
            results.extend(self._process_frame(frame, frame_start_ms))
        return results

    def _process_frame(self, frame: np.ndarray, frame_start_ms: float) -> list[RecognitionResult]:
        results: list[RecognitionResult] = []
        event = self.vad.push(frame, frame_start_ms)

        if event is not None and event.type == "speech_start":
            self._start_turn(event.start_ms)
            feed_current = True
        elif event is not None and event.type == "speech_end":
            # silence frame ends the utterance; include only when force-finalized
            feed_current = event.reason == "max_length"
        elif event is not None and event.type == "speech_discard":
            feed_current = False
        else:
            feed_current = self._turn_active

        if feed_current and self._turn_active:
            if self._uses_raw_audio:
                hyp = self.backend.accept_audio(frame)
                partial = self._build_partial(hyp, frame_start_ms)
                if partial is not None:
                    results.append(partial)
            elif self._turn_extractor is not None:
                feats = self._turn_extractor.accept_pcm(frame)
                if feats.shape[1] > 0:
                    hyp = self.backend.accept_features(feats)
                    partial = self._build_partial(hyp, frame_start_ms)
                    if partial is not None:
                        results.append(partial)

        if event is not None and event.type == "speech_end":
            final = self._finish_turn(event.start_ms, event.end_ms)
            if final is not None:
                results.append(final)
        elif event is not None and event.type == "speech_discard":
            self._abort_turn()
        return results

    def finish_stream(self) -> list[RecognitionResult]:
        results: list[RecognitionResult] = []
        if self._pending.size:
            frame_samples = self.vad_frame_samples
            remainder = self._pending.size % frame_samples
            if remainder:
                pad = frame_samples - remainder
                self._pending = np.pad(self._pending, (0, pad))
            results.extend(self._process_pending())

        now_ms = self._stream_ms
        event = self.vad.flush(now_ms)
        if event is not None and event.type == "speech_end":
            final = self._finish_turn(event.start_ms, event.end_ms)
            if final is not None:
                results.append(final)
        elif event is not None and event.type == "speech_discard":
            self._abort_turn()
        elif self._turn_active:
            final = self._finish_turn(self._turn_start_ms, now_ms)
            if final is not None:
                results.append(final)
        return results

    # -- turn lifecycle -----------------------------------------------------

    def _start_turn(self, start_ms: float) -> None:
        self._turn_active = True
        self._turn_start_ms = start_ms
        self._current_turn_id = f"asr_t{self._turn_index + 1}"
        self._turn_extractor = None if self._uses_raw_audio else FbankExtractor(self.config.feature)
        self._last_partial_text = ""
        self.backend.reset(self.sample_rate, self.hotwords)

    def _abort_turn(self) -> None:
        self._turn_active = False
        self._turn_extractor = None
        self._last_partial_text = ""
        self._current_turn_id = None
        self._turn_index += 1

    def _processor(self) -> PostProcessor:
        return PostProcessor(
            enable_itn=self.enable_itn,
            enable_punctuation=self.config.enable_punctuation,
            hotwords=self.hotwords,
        )

    def _build_partial(self, hyp, frame_start_ms: float) -> Optional[RecognitionResult]:
        processor = self._processor()
        text = processor.process(hyp.text)
        if not text or text == self._last_partial_text:
            return None
        self._last_partial_text = text
        turn_id = self._current_turn_id or f"asr_t{self._turn_index + 1}"
        return RecognitionResult(
            session_id=self.session_id,
            turn_id=turn_id,
            text=text,
            confidence=self.calibrator.calibrate(hyp.confidence),
            is_final=False,
            timestamps=[{"start_ms": round(self._turn_start_ms, 1), "end_ms": round(frame_start_ms + 20.0, 1)}],
            provider=self.config.provider_name,
        )

    def _finish_turn(self, start_ms: float, end_ms: float) -> Optional[RecognitionResult]:
        if not self._turn_active:
            return None
        if not self._uses_raw_audio:
            if self._turn_extractor is None:
                self._turn_active = False
                return None
            tail = self._turn_extractor.flush()
            if tail.shape[1] > 0:
                self.backend.accept_features(tail)
        hyp = self.backend.finalize()
        turn_id = self._current_turn_id or f"asr_t{self._turn_index + 1}"
        self._turn_index += 1
        self._turn_active = False
        self._turn_extractor = None
        self._current_turn_id = None
        self._last_partial_text = ""

        text = self._processor().process(hyp.text)
        if not text:
            return None  # do not emit empty finals into the dialog brain
        return RecognitionResult(
            session_id=self.session_id,
            turn_id=turn_id,
            text=text,
            confidence=self.calibrator.calibrate(hyp.confidence),
            is_final=True,
            timestamps=[{"start_ms": round(start_ms, 1), "end_ms": round(end_ms, 1)}],
            provider=self.config.provider_name,
        )


class ASREngine:
    """Session manager + default backend factory."""

    def __init__(
        self,
        config: Optional[ServiceConfig] = None,
        backend_factory: Optional[BackendFactory] = None,
    ):
        self.config = config or ServiceConfig()
        self.backend_factory = backend_factory or default_backend_factory(self.config)
        self.sessions: dict[str, ASRSession] = {}

    def create_session(self, session_id: str) -> ASRSession:
        if session_id in self.sessions:
            raise ValueError(f"session already exists: {session_id}")
        session = ASRSession(self.config, self.backend_factory(), session_id)
        self.sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[ASRSession]:
        return self.sessions.get(session_id)

    def close_session(self, session_id: str) -> None:
        session = self.sessions.pop(session_id, None)
        if session is not None:
            session.close()
