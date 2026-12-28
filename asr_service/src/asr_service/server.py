"""FastAPI service: WebSocket streaming /v1/asr/stream + HTTP /v1/asr/transcribe."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect

from .config import ServiceConfig
from .engine import ASREngine


def _check_token(websocket: WebSocket, expected: Optional[str]) -> bool:
    if not expected:
        return True
    token = websocket.query_params.get("token")
    if token is None:
        auth = websocket.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
    return token == expected


def create_app(
    config: Optional[ServiceConfig] = None,
    engine: Optional[ASREngine] = None,
) -> FastAPI:
    cfg = config or ServiceConfig.from_env()
    eng = engine or ASREngine(cfg)
    app = FastAPI(title="DialogMind ASR Service", version="0.1.0")
    app.state.config = cfg
    app.state.engine = eng

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": cfg.backend,
            "provider": cfg.provider_name,
            "active_sessions": len(eng.sessions),
        }

    @app.websocket("/v1/asr/stream")
    async def asr_stream(websocket: WebSocket) -> None:
        if not _check_token(websocket, cfg.auth_token):
            await websocket.close(code=4401)
            return
        await websocket.accept()

        session_id: Optional[str] = None
        session = None
        configured = False
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                if message.get("bytes") is not None:
                    if session is None:
                        session_id = f"s_{uuid.uuid4().hex[:12]}"
                        session = eng.create_session(session_id)
                    for result in session.push_audio(message["bytes"]):
                        await websocket.send_json(result.to_dict())
                    # Per-audio-chunk delimiter so synchronous clients know
                    # when all results for this chunk have been delivered.
                    await websocket.send_json({"type": "ack"})
                    continue

                if message.get("text") is None:
                    continue
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {"type": "error", "code": "invalid_json", "message": "invalid json"}
                    )
                    continue
                if not isinstance(data, dict):
                    await websocket.send_json(
                        {"type": "error", "code": "invalid_message", "message": "json object required"}
                    )
                    continue

                msg_type = data.get("type")
                if msg_type == "eos":
                    if session is not None:
                        for result in session.finish_stream():
                            await websocket.send_json(result.to_dict())
                    break

                if not configured:
                    sample_rate = data.get("sample_rate")
                    if sample_rate is not None and int(sample_rate) != cfg.sample_rate:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "code": "unsupported_sample_rate",
                                "message": f"unsupported sample_rate {sample_rate}, expected {cfg.sample_rate}",
                            }
                        )
                        await websocket.close(code=4400)
                        return
                    session_id = str(data.get("session_id") or f"s_{uuid.uuid4().hex[:12]}")
                    session = eng.create_session(session_id)
                    hotwords = data.get("hotwords")
                    session.configure(
                        hotwords=list(hotwords) if isinstance(hotwords, list) else None,
                        enable_itn=data.get("enable_itn") if isinstance(data.get("enable_itn"), bool) else None,
                        enable_punctuation=data.get("enable_punctuation")
                        if isinstance(data.get("enable_punctuation"), bool)
                        else None,
                    )
                    configured = True
                    await websocket.send_json({"type": "ready", "session_id": session_id})
        except WebSocketDisconnect:
            pass
        finally:
            if session_id is not None:
                eng.close_session(session_id)
            try:
                await websocket.close()
            except Exception:
                pass

    @app.post("/v1/asr/transcribe")
    async def transcribe(request: Request) -> dict[str, Any]:
        if cfg.auth_token:
            auth = request.headers.get("authorization", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if token != cfg.auth_token:
                return {"error": {"code": "unauthorized"}}
        body = await request.body()
        session_id = f"http_{uuid.uuid4().hex[:8]}"
        session = eng.create_session(session_id)
        try:
            results = session.push_audio(body)
            results.extend(session.finish_stream())
        finally:
            eng.close_session(session_id)
        finals = [r.to_dict() for r in results if r.is_final]
        return {"session_id": session_id, "results": finals}

    return app


def main() -> None:
    import uvicorn

    host = os.environ.get("ASR_HOST", "0.0.0.0")
    port = int(os.environ.get("ASR_PORT", "8080"))
    uvicorn.run(create_app(), host=host, port=port)


app = create_app()
