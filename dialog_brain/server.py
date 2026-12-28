"""HTTP service wrapper for the dialog_brain orchestrator (pure stdlib).

Endpoints:
  * ``GET  /healthz``          -> service health / session count
  * ``POST /v1/dialog/turn``   -> run one user turn in a session

The service is session-scoped: each ``session_id`` keeps its own
``Orchestrator`` (state/version/task stack) and concurrent turns for the same
session are serialized with a lock. This is a lightweight deployment entry
point built on ``http.server.ThreadingHTTPServer`` so dialog_brain stays
dependency-free (standard library only).

Environment:
  DIALOG_HOST        listen host (default 0.0.0.0)
  DIALOG_PORT        listen port (default 8070)
  DIALOG_AUTH_LEVEL  L0 | L1 | L2 (default L1)
  DIALOG_ASR_CONFIDENCE  default ASR confidence passed to the understanding layer
  DIALOG_MAX_SESSIONS    LRU session capacity (default 100)
  DIALOG_AUTH_TOKEN  optional Bearer token for POST /v1/dialog/turn
"""

from __future__ import annotations

from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
import sys
import threading
import traceback
from typing import Any, Optional
from urllib.parse import urlparse

from .decision import DecisionLayer
from .generation import GenerationLayer
from .nlu import UnderstandingLayer
from .orchestrator import Orchestrator, TurnResult
from .tools import MockTools

_MAX_BODY_BYTES = 1_048_576
_VALID_AUTH_LEVELS = ("L0", "L1", "L2")


class DialogService:
    """Session manager around Orchestrator (per-session state + serialization)."""

    def __init__(
        self,
        *,
        auth_level: str = "L1",
        max_sessions: int = 100,
        asr_confidence: float = 0.91,
    ):
        if auth_level not in _VALID_AUTH_LEVELS:
            raise ValueError(
                f"invalid auth_level {auth_level!r}; expected one of {_VALID_AUTH_LEVELS}"
            )
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self.auth_level = auth_level
        self.max_sessions = int(max_sessions)
        self.asr_confidence = float(asr_confidence)
        self._sessions: "OrderedDict[str, tuple[threading.RLock, Orchestrator]]" = OrderedDict()
        self._sessions_lock = threading.Lock()
        self.turns_handled = 0

    @property
    def session_count(self) -> int:
        with self._sessions_lock:
            return len(self._sessions)

    def _get_session(
        self, session_id: str
    ) -> tuple[threading.RLock, Orchestrator]:
        with self._sessions_lock:
            entry = self._sessions.get(session_id)
            if entry is None:
                orchestrator = Orchestrator(
                    tools=MockTools(),
                    nlu=UnderstandingLayer(asr_confidence=self.asr_confidence),
                    decision=DecisionLayer(),
                    generation=GenerationLayer(),
                    session_id=session_id,
                    auth_level=self.auth_level,
                )
                entry = (threading.RLock(), orchestrator)
                self._sessions[session_id] = entry
                while len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)
            return entry

    def handle_turn(
        self,
        text: str,
        *,
        session_id: Optional[str] = None,
        turn_id: Optional[str] = None,
    ) -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        if len(sid) > 128:
            raise ValueError("session_id too long (max 128)")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        lock, orchestrator = self._get_session(sid)
        with lock:
            turn: TurnResult = orchestrator.handle_turn(
                text, turn_id=turn_id
            )
            self.turns_handled += 1
            payload = {
                "session_id": sid,
                "turn_id": turn.turn_id,
                "action": turn.action.to_dict(),
                "output": turn.output.to_dict(),
                "state_version": turn.state.version,
                "latency_ms": turn.latency_ms,
                "trace": turn.trace,
            }
        return payload


class DialogHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(service: DialogService, auth_token: Optional[str]):
    class DialogHandler(BaseHTTPRequestHandler):
        server_version = "DialogMindDialogBrain/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
            sys.stderr.write(
                "[dialog_brain] %s - %s\n"
                % (self.address_string(), fmt % args)
            )

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not auth_token:
                return True
            auth = self.headers.get("Authorization", "")
            if not auth.lower().startswith("bearer "):
                return False
            return auth[7:].strip() == auth_token

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/healthz":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "dialog_brain",
                        "auth_level": service.auth_level,
                        "active_sessions": service.session_count,
                        "turns_handled": service.turns_handled,
                    },
                )
                return
            self._send_json(404, {"error": {"code": "not_found", "message": "unknown path"}})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path != "/v1/dialog/turn":
                self._send_json(
                    404, {"error": {"code": "not_found", "message": "unknown path"}}
                )
                return
            if not self._authorized():
                self._send_json(
                    401,
                    {"error": {"code": "unauthorized", "message": "invalid token"}},
                )
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(
                    400, {"error": {"code": "invalid_content_length", "message": "bad Content-Length"}}
                )
                return
            if length <= 0:
                self._send_json(
                    400, {"error": {"code": "empty_body", "message": "json body required"}}
                )
                return
            if length > _MAX_BODY_BYTES:
                self._send_json(
                    413, {"error": {"code": "body_too_large", "message": "body exceeds limit"}}
                )
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(
                    400, {"error": {"code": "invalid_json", "message": "invalid json"}}
                )
                return
            if not isinstance(payload, dict):
                self._send_json(
                    400, {"error": {"code": "invalid_body", "message": "json object required"}}
                )
                return
            text = payload.get("text")
            session_id = payload.get("session_id")
            turn_id = payload.get("turn_id")
            if session_id is not None and not isinstance(session_id, str):
                self._send_json(
                    400,
                    {"error": {"code": "invalid_session_id", "message": "session_id must be string"}},
                )
                return
            if turn_id is not None and not isinstance(turn_id, str):
                self._send_json(
                    400,
                    {"error": {"code": "invalid_turn_id", "message": "turn_id must be string"}},
                )
                return
            try:
                result = service.handle_turn(
                    text, session_id=session_id, turn_id=turn_id
                )
            except ValueError as exc:
                self._send_json(
                    400, {"error": {"code": "invalid_request", "message": str(exc)}}
                )
                return
            except Exception as exc:  # pragma: no cover - defensive
                traceback.print_exc()
                self._send_json(
                    500,
                    {"error": {"code": "internal_error", "message": str(exc)}},
                )
                return
            self._send_json(200, result)

    return DialogHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8070,
    *,
    service: Optional[DialogService] = None,
    auth_token: Optional[str] = None,
) -> DialogHTTPServer:
    svc = service or DialogService()
    handler = _make_handler(svc, auth_token)
    return DialogHTTPServer((host, int(port)), handler)


def main() -> None:
    host = os.environ.get("DIALOG_HOST", "0.0.0.0")
    try:
        port = int(os.environ.get("DIALOG_PORT", "8070"))
        auth_level = os.environ.get("DIALOG_AUTH_LEVEL", "L1").strip()
        asr_confidence = float(os.environ.get("DIALOG_ASR_CONFIDENCE", "0.91"))
        max_sessions = int(os.environ.get("DIALOG_MAX_SESSIONS", "100"))
    except ValueError as exc:
        raise SystemExit(f"invalid dialog_brain service env: {exc}") from exc
    auth_token = os.environ.get("DIALOG_AUTH_TOKEN") or None
    service = DialogService(
        auth_level=auth_level,
        max_sessions=max_sessions,
        asr_confidence=asr_confidence,
    )
    httpd = create_server(host, port, service=service, auth_token=auth_token)

    def _shutdown(signum: int, frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(
        f"dialog_brain service listening on http://{host}:{port} "
        f"(auth_level={auth_level}, max_sessions={max_sessions}, "
        f"auth_token={'on' if auth_token else 'off'})",
        flush=True,
    )
    try:
        httpd.serve_forever(poll_interval=0.25)
    finally:
        httpd.server_close()
        print("dialog_brain service stopped", flush=True)


if __name__ == "__main__":
    main()
