"""Adapters implementing dialog_brain.tts.TTSStream.

  * InProcessTTSStream: wraps TTSServiceEngine directly
  * RemoteTTSStream:    talks to WebSocket /v1/tts/stream on a running server
"""

from __future__ import annotations

import json
from typing import Any, Iterator, Optional
from urllib.parse import quote
import uuid

from .config import ServiceConfig
from .engine import TTSServiceEngine, TTSSession
from .errors import TTSCancelledError, TTSServiceError
from .protocol import TTSAudioChunk


class RemoteTTSError(RuntimeError):
    pass


class _RemoteClosed(Exception):
    """Internal: remote WebSocket closed by peer."""


def _to_dialog_chunk(chunk: TTSAudioChunk):
    from dialog_brain.tts import TTSChunk

    return TTSChunk(
        audio=chunk.audio,
        is_final=chunk.is_final,
        segment_index=chunk.segment_index,
        turn_id=chunk.turn_id,
        text=chunk.text,
        atomic=chunk.atomic,
        sample_rate=chunk.sample_rate,
        provider=chunk.provider,
        timestamps=chunk.timestamps,
    )


class InProcessTTSStream:
    """TTSStream implementation backed by an in-process engine."""

    def __init__(
        self,
        config: Optional[ServiceConfig] = None,
        engine: Optional[TTSServiceEngine] = None,
    ):
        self.engine = engine or TTSServiceEngine(config)
        self._session: Optional[TTSSession] = None
        self._session_id: Optional[str] = None

    def start(
        self,
        turn_id: str,
        sample_rate: int = 8000,
        voice: Optional[str] = None,
    ) -> None:
        session_id = f"inproc_{turn_id}_{uuid.uuid4().hex[:8]}"
        self._session_id = session_id
        self._session = self.engine.create_session(session_id)
        self._session.start_turn(turn_id, sample_rate=sample_rate, voice=voice)

    def _require(self) -> TTSSession:
        if self._session is None:
            raise TTSServiceError("TTS stream not started; call start(turn_id) first")
        return self._session

    def synthesize_segment(
        self,
        segment_index: int,
        text: str,
        atomic: bool = False,
    ) -> Iterator:
        session = self._require()
        for chunk in session.synthesize_segment(segment_index, text, atomic=atomic):
            yield _to_dialog_chunk(chunk)

    def finish(self) -> list:
        session = self._require()
        return [_to_dialog_chunk(c) for c in session.finish()]

    def cancel(self) -> None:
        if self._session is not None:
            self._session.cancel()

    def close(self) -> None:
        if self._session is not None and self._session_id is not None:
            self.engine.close_session(self._session_id)
        self._session = None
        self._session_id = None


class RemoteTTSStream:
    """TTSStream implementation over WebSocket to a running tts_service server.

    Protocol: JSON metadata frame followed by a binary audio frame per chunk.
    Server control frames: ready / done / cancelled / error.
    """

    def __init__(
        self,
        url: str,
        sample_rate: int = 8000,
        voice: Optional[str] = None,
        encoding: str = "pcm_s16le",
        speed: float = 1.0,
        volume: float = 1.0,
        token: Optional[str] = None,
        timeout: float = 30.0,
        session_id: Optional[str] = None,
    ):
        self.url = url
        self.sample_rate = int(sample_rate)
        self.voice = voice
        self.encoding = encoding
        self.speed = float(speed)
        self.volume = float(volume)
        self.token = token
        self.timeout = timeout
        self.session_id = session_id
        self._ws: Any = None
        self._turn_id: Optional[str] = None
        self._cancelled = False
        self._pending_meta: Optional[dict[str, Any]] = None

    # -- TTSStream implementation -----------------------------------------

    def start(
        self,
        turn_id: str,
        sample_rate: int = 8000,
        voice: Optional[str] = None,
    ) -> None:
        try:
            from websockets.sync.client import connect
        except ImportError as exc:
            raise RuntimeError(
                "websockets is required for RemoteTTSStream; run: pip install websockets"
            ) from exc
        self._turn_id = turn_id
        self._cancelled = False
        self._pending_meta = None
        try:
            self._ws = connect(
                self._build_url(),
                open_timeout=self.timeout,
                close_timeout=2,
                max_size=None,
            )
            config = {
                "session_id": self.session_id or f"tts_{uuid.uuid4().hex[:12]}",
                "turn_id": turn_id,
                "sample_rate": int(sample_rate),
                "voice": voice or self.voice,
                "encoding": self.encoding,
                "speed": self.speed,
                "volume": self.volume,
                "enable_tn": False,
            }
            self._ws.send(json.dumps(config, ensure_ascii=False))
            # wait for ready (control frame only)
            while True:
                frame = self._recv_frame()
                if isinstance(frame, (bytes, bytearray)):
                    continue
                msg = json.loads(frame)
                if msg.get("type") == "ready":
                    break
                if msg.get("type") == "error":
                    raise RemoteTTSError(
                        f"TTS service error: {msg.get('code')} {msg.get('message', '')}"
                    )
        except RemoteTTSError:
            self._close_ws()
            raise
        except Exception as exc:
            self._close_ws()
            raise RemoteTTSError(f"failed to connect/start TTS session: {exc}") from exc

    def synthesize_segment(
        self,
        segment_index: int,
        text: str,
        atomic: bool = False,
    ) -> Iterator:
        ws = self._require_ws()
        if self._cancelled:
            raise TTSCancelledError("TTS stream was cancelled")
        try:
            ws.send(
                json.dumps(
                    {
                        "type": "segment",
                        "segment_index": int(segment_index),
                        "text": text,
                        "atomic": bool(atomic),
                    },
                    ensure_ascii=False,
                )
            )
        except Exception as exc:
            raise RemoteTTSError(f"failed to send segment: {exc}") from exc

        while True:
            frame = self._recv_frame()
            if isinstance(frame, (bytes, bytearray)):
                if self._pending_meta is None:
                    raise RemoteTTSError("received audio frame without metadata")
                meta = self._pending_meta
                self._pending_meta = None
                chunk = TTSAudioChunk.from_metadata(meta, bytes(frame))
                yield _to_dialog_chunk(chunk)
                if chunk.is_final and chunk.segment_index == int(segment_index):
                    return
                continue
            data = self._parse_json(frame)
            msg_type = data.get("type")
            if msg_type == "audio":
                self._pending_meta = data
                continue
            if msg_type == "error":
                raise RemoteTTSError(
                    f"TTS service error: {data.get('code')} {data.get('message', '')}"
                )
            if msg_type == "cancelled":
                self._cancelled = True
                return
            if msg_type == "done":
                return

    def finish(self) -> list:
        ws = self._ws
        if ws is None:
            return []
        results: list = []
        try:
            ws.send(json.dumps({"type": "finish"}))
            while True:
                try:
                    frame = self._recv_frame()
                except _RemoteClosed:
                    break
                if isinstance(frame, (bytes, bytearray)):
                    if self._pending_meta is None:
                        continue
                    meta = self._pending_meta
                    self._pending_meta = None
                    results.append(
                        _to_dialog_chunk(TTSAudioChunk.from_metadata(meta, bytes(frame)))
                    )
                    continue
                data = self._parse_json(frame)
                msg_type = data.get("type")
                if msg_type == "audio":
                    self._pending_meta = data
                elif msg_type == "done":
                    break
                elif msg_type == "cancelled":
                    self._cancelled = True
                    break
                elif msg_type == "error":
                    raise RemoteTTSError(
                        f"TTS service error: {data.get('code')} {data.get('message', '')}"
                    )
        except RemoteTTSError:
            raise
        except Exception:
            pass
        return results

    def cancel(self) -> None:
        self._cancelled = True
        if self._ws is not None:
            try:
                self._ws.send(json.dumps({"type": "cancel"}))
            except Exception:
                pass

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
            raise RemoteTTSError("TTS stream not started; call start(turn_id) first")
        return self._ws

    def _recv_frame(self):
        ws = self._require_ws()
        try:
            return ws.recv(timeout=self.timeout)
        except TimeoutError as exc:
            raise RemoteTTSError(f"timed out waiting for TTS service after {self.timeout}s") from exc
        except Exception as exc:
            if "ConnectionClosed" in type(exc).__name__:
                raise _RemoteClosed(str(exc)) from exc
            raise RemoteTTSError(f"failed to receive from TTS service: {exc}") from exc

    @staticmethod
    def _parse_json(frame: str) -> dict[str, Any]:
        try:
            data = json.loads(frame)
        except json.JSONDecodeError as exc:
            raise RemoteTTSError(f"invalid JSON from TTS service: {str(frame)[:120]}") from exc
        if not isinstance(data, dict):
            raise RemoteTTSError("TTS service returned non-object JSON")
        return data

    def _close_ws(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None
