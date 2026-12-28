"""Adapters implementing dialog_brain.asr.ASRStream.

  * DialogMindASRStream: in-process (wraps ASREngine directly)
  * RemoteASRStream:     over WebSocket to a running asr_service server
"""

from __future__ import annotations

import json
from typing import Any, Optional
from urllib.parse import quote

import numpy as np

from .engine import ASREngine, ASRSession, BackendFactory
from .config import ServiceConfig
from .protocol import RecognitionResult


class RemoteASRError(RuntimeError):
    pass


class _RemoteStreamClosed(Exception):
    """Internal: remote WebSocket closed by peer."""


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


class RemoteASRStream:
    """ASRStream implementation talking to ``WS /v1/asr/stream`` over WebSocket.

    Uses the sync websockets client so it plugs into the synchronous
    ``Orchestrator.consume_asr_stream`` without an event loop.
    The server acknowledges every audio chunk with ``{"type": "ack"}``; this
    client reads results until the ack, so no timing sleep is needed.
    """

    def __init__(
        self,
        url: str,
        sample_rate: int = 8000,
        hotwords: Optional[list[str]] = None,
        enable_itn: Optional[bool] = None,
        enable_punctuation: Optional[bool] = None,
        token: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.url = url
        self.sample_rate = sample_rate
        self.hotwords = hotwords
        self.enable_itn = enable_itn
        self.enable_punctuation = enable_punctuation
        self.token = token
        self.timeout = timeout
        self._ws: Any = None

    # -- ASRStream implementation -----------------------------------------

    def start(self, session_id: str) -> None:
        try:
            from websockets.sync.client import connect
        except ImportError as exc:
            raise RuntimeError(
                "websockets is required for RemoteASRStream; run: pip install websockets"
            ) from exc
        try:
            self._ws = connect(
                self._build_url(),
                open_timeout=self.timeout,
                close_timeout=2,
                max_size=None,
            )
            config: dict[str, Any] = {
                "session_id": session_id,
                "sample_rate": self.sample_rate,
            }
            if self.hotwords is not None:
                config["hotwords"] = list(self.hotwords)
            if self.enable_itn is not None:
                config["enable_itn"] = bool(self.enable_itn)
            if self.enable_punctuation is not None:
                config["enable_punctuation"] = bool(self.enable_punctuation)
            self._ws.send(json.dumps(config, ensure_ascii=False))
            msg = self._recv_json()
        except Exception as exc:
            self._close_ws()
            raise RemoteASRError(f"failed to connect/start ASR session: {exc}") from exc
        if msg.get("type") != "ready":
            self._close_ws()
            raise RemoteASRError(f"ASR service did not become ready: {msg}")
        if msg.get("session_id") not in (None, session_id):
            self._close_ws()
            raise RemoteASRError(f"session id mismatch: {msg}")

    def push_audio(self, chunk: bytes) -> list:
        ws = self._require_ws()
        try:
            ws.send(chunk)
        except Exception as exc:
            raise RemoteASRError(f"failed to send audio chunk: {exc}") from exc
        results: list = []
        while True:
            try:
                msg = self._recv_json()
            except _RemoteStreamClosed as exc:
                raise RemoteASRError(f"ASR stream closed unexpectedly: {exc}") from exc
            msg_type = msg.get("type")
            if msg_type == "ack":
                break
            if msg_type == "error":
                raise RemoteASRError(
                    f"ASR service error: {msg.get('code')} {msg.get('message', '')}"
                )
            if msg_type in ("partial", "final"):
                results.append(RecognitionResult.from_dict(msg).to_dialog_brain_result())
        return results

    def finish_stream(self) -> list:
        ws = self._ws
        if ws is None:
            return []
        results: list = []
        try:
            ws.send(json.dumps({"type": "eos"}))
            while True:
                try:
                    msg = self._recv_json()
                except _RemoteStreamClosed:
                    break  # server closes after eos — normal end of stream
                msg_type = msg.get("type")
                if msg_type == "error":
                    raise RemoteASRError(
                        f"ASR service error: {msg.get('code')} {msg.get('message', '')}"
                    )
                if msg_type in ("partial", "final"):
                    results.append(RecognitionResult.from_dict(msg).to_dialog_brain_result())
        except RemoteASRError:
            raise
        except Exception:
            pass
        return results

    def close(self) -> None:
        self._close_ws()

    # -- internals ---------------------------------------------------------

    def _build_url(self) -> str:
        if not self.token:
            return self.url
        sep = "&" if "?" in self.url else "?"
        return f"{self.url}{sep}token={quote(self.token)}"

    def _require_ws(self):
        if self._ws is None:
            raise RemoteASRError("ASR stream not started; call start(session_id) first")
        return self._ws

    def _recv_json(self) -> dict[str, Any]:
        ws = self._require_ws()
        try:
            raw = ws.recv(timeout=self.timeout)
        except TimeoutError as exc:
            raise RemoteASRError(f"timed out waiting for ASR service after {self.timeout}s") from exc
        except Exception as exc:
            if "ConnectionClosed" in type(exc).__name__:
                raise _RemoteStreamClosed(str(exc)) from exc
            raise RemoteASRError(f"failed to receive from ASR service: {exc}") from exc
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RemoteASRError(f"invalid JSON from ASR service: {raw[:120]}") from exc
        if not isinstance(data, dict):
            raise RemoteASRError("ASR service returned non-object JSON")
        return data

    def _close_ws(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None
