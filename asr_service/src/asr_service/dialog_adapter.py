"""In-process adapter implementing dialog_brain.asr.ASRStream."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .engine import ASREngine, ASRSession, BackendFactory
from .config import ServiceConfig


class DialogMindASRStream:
    """ASRStream implementation backed by the self-hosted ASR engine.

    Usage::

        stream = DialogMindASRStream(config)
        turns = orchestrator.consume_asr_stream(stream, audio_chunks)
    """

    def __init__(
        self,
        config: Optional[ServiceConfig] = None,
        backend_factory: Optional[BackendFactory] = None,
        engine: Optional[ASREngine] = None,
    ):
        self.engine = engine or ASREngine(config, backend_factory)
        self._session: Optional[ASRSession] = None
        self._session_id: Optional[str] = None

    def start(self, session_id: str) -> None:
        self._session_id = session_id
        self._session = self.engine.create_session(session_id)

    def _require_session(self) -> ASRSession:
        if self._session is None:
            raise RuntimeError("ASR stream not started; call start(session_id) first")
        return self._session

    def push_audio(self, chunk: bytes) -> list:
        session = self._require_session()
        return [r.to_dialog_brain_result() for r in session.push_audio(chunk)]

    def finish_stream(self) -> list:
        if self._session is None:
            return []
        return [r.to_dialog_brain_result() for r in self._session.finish_stream()]

    def close(self) -> None:
        if self._session is not None and self._session_id is not None:
            self.engine.close_session(self._session_id)
        self._session = None
        self._session_id = None
