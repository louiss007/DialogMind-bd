"""FastAPI TTS service: WS /v1/tts/stream + HTTP /v1/tts/synthesize + /healthz."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from typing import Any, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from .config import ServiceConfig
from .engine import TTSServiceEngine
from .errors import TTSCancelledError, TTSConfigError, TTSInputError, TTSServiceError
from .text_frontend import TextFrontend


def _check_token(websocket: WebSocket, expected: Optional[str]) -> bool:
    if not expected:
        return True
    token = websocket.query_params.get("token")
    if token is None:
        auth = websocket.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
    return token == expected


def _check_http_token(request: Request, expected: Optional[str]) -> bool:
    if not expected:
        return True
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    return token == expected


def create_app(
    config: Optional[ServiceConfig] = None,
    engine: Optional[TTSServiceEngine] = None,
) -> FastAPI:
    cfg = config or ServiceConfig.from_env()
    # Validate config eagerly (e.g. enable_tn must be False).
    eng = engine or TTSServiceEngine(cfg)
    app = FastAPI(title="DialogMind TTS Service", version="0.1.0")
    app.state.config = cfg
    app.state.engine = eng

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": cfg.backend,
            "provider": cfg.provider_name,
            "active_sessions": len(eng.sessions),
            "enable_tn": False,
        }

    @app.websocket("/v1/tts/stream")
    async def tts_stream(websocket: WebSocket) -> None:
        if not _check_token(websocket, cfg.auth_token):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        send_lock = asyncio.Lock()
        session = None
        session_id: Optional[str] = None
        active_task: Optional[asyncio.Task] = None

        async def send_json_safe(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        async def send_error(code: str, message: str) -> None:
            try:
                await send_json_safe({"type": "error", "code": code, "message": message})
            except Exception:
                pass

        try:
            first = await websocket.receive()
            if first.get("type") == "websocket.disconnect":
                return
            first_text = first.get("text")
            if first_text is None:
                await send_error("expected_config_json", "first frame must be a JSON config")
                await websocket.close(code=4400)
                return
            try:
                data = json.loads(first_text)
            except json.JSONDecodeError:
                await send_error("invalid_json", "invalid json config")
                await websocket.close(code=4400)
                return
            if not isinstance(data, dict):
                await send_error("invalid_config", "config must be a json object")
                await websocket.close(code=4400)
                return

            turn_id = str(data.get("turn_id") or f"turn_{uuid.uuid4().hex[:8]}")
            session_id = str(data.get("session_id") or f"s_{uuid.uuid4().hex[:12]}")
            try:
                session = eng.create_session(session_id)
                session.start_turn(
                    turn_id,
                    sample_rate=data.get("sample_rate"),
                    voice=data.get("voice"),
                    speed=float(data.get("speed", 1.0)),
                    volume=float(data.get("volume", 1.0)),
                    encoding=data.get("encoding"),
                    enable_tn=bool(data.get("enable_tn", False)),
                )
            except (TTSConfigError, TTSInputError, TTSServiceError) as exc:
                await send_error("config_error", str(exc))
                await websocket.close(code=4400)
                return
            except (TypeError, ValueError) as exc:
                await send_error("config_error", f"invalid config value: {exc}")
                await websocket.close(code=4400)
                return

            await send_json_safe(
                {"type": "ready", "session_id": session_id, "turn_id": turn_id}
            )

            async def stream_segment(segment_index: int, text: str, atomic: bool) -> None:
                try:
                    for chunk in session.synthesize_segment(
                        segment_index, text, atomic=atomic
                    ):
                        if session.cancelled:
                            break
                        async with send_lock:
                            await websocket.send_json(chunk.to_metadata_dict())
                            await websocket.send_bytes(chunk.audio)
                        if cfg.chunk_delay_ms > 0:
                            await asyncio.sleep(cfg.chunk_delay_ms / 1000.0)
                        else:
                            await asyncio.sleep(0)
                except TTSCancelledError:
                    return
                except (TTSInputError, TTSConfigError) as exc:
                    await send_error("invalid_segment", str(exc))
                except TTSServiceError as exc:
                    await send_error("synthesis_error", str(exc))
                except Exception as exc:  # pragma: no cover - defensive
                    await send_error("internal_error", str(exc))

            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("text") is None:
                    continue
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    await send_error("invalid_json", "invalid json message")
                    continue
                if not isinstance(payload, dict):
                    await send_error("invalid_message", "json object required")
                    continue

                msg_type = payload.get("type")
                if msg_type == "segment":
                    if active_task is not None and not active_task.done():
                        await active_task
                    try:
                        seg_index = int(payload.get("segment_index", 0))
                    except (TypeError, ValueError):
                        await send_error("invalid_segment", "segment_index must be int")
                        continue
                    seg_text = str(payload.get("text", ""))
                    atomic = bool(payload.get("atomic", False))
                    active_task = asyncio.create_task(
                        stream_segment(seg_index, seg_text, atomic)
                    )
                elif msg_type == "cancel":
                    session.cancel()
                    if active_task is not None:
                        try:
                            await active_task
                        except Exception:
                            pass
                        active_task = None
                    await send_json_safe(
                        {"type": "cancelled", "turn_id": session.turn_id}
                    )
                elif msg_type == "finish":
                    if active_task is not None:
                        try:
                            await active_task
                        except Exception:
                            pass
                        active_task = None
                    await send_json_safe({"type": "done", "turn_id": session.turn_id})
                    break
                else:
                    await send_error(
                        "unknown_message", f"unsupported message type: {msg_type}"
                    )
        except WebSocketDisconnect:
            pass
        finally:
            if active_task is not None and not active_task.done():
                try:
                    await active_task
                except Exception:
                    pass
            if session_id is not None:
                eng.close_session(session_id)
            try:
                await websocket.close()
            except Exception:
                pass

    @app.post("/v1/tts/synthesize")
    async def synthesize(request: Request) -> Any:
        if not _check_http_token(request, cfg.auth_token):
            return JSONResponse(
                {"error": {"code": "unauthorized", "message": "invalid token"}},
                status_code=401,
            )
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(
                {"error": {"code": "invalid_json", "message": "json body required"}},
                status_code=400,
            )
        if not isinstance(payload, dict):
            return JSONResponse(
                {"error": {"code": "invalid_body", "message": "json object required"}},
                status_code=400,
            )
        text = payload.get("text", "")
        session_id = f"http_{uuid.uuid4().hex[:8]}"
        turn_id = str(payload.get("turn_id") or session_id)
        session = eng.create_session(session_id)
        try:
            sample_rate = int(payload.get("sample_rate", cfg.sample_rate))
            session.start_turn(
                turn_id,
                sample_rate=sample_rate,
                voice=payload.get("voice"),
                speed=float(payload.get("speed", 1.0)),
                volume=float(payload.get("volume", 1.0)),
                encoding=payload.get("encoding", cfg.encoding),
                enable_tn=bool(payload.get("enable_tn", False)),
            )
            chunks = list(
                session.synthesize_segment(
                    0, str(text), atomic=bool(payload.get("atomic", True))
                )
            )
            chunks.extend(session.finish())
        except (TTSConfigError, TTSInputError) as exc:
            return JSONResponse(
                {"error": {"code": "invalid_request", "message": str(exc)}},
                status_code=400,
            )
        except TTSServiceError as exc:
            return JSONResponse(
                {"error": {"code": "synthesis_error", "message": str(exc)}},
                status_code=500,
            )
        finally:
            eng.close_session(session_id)

        audio = b"".join(c.audio for c in chunks)
        sample_rate = session.sample_rate
        duration_ms = (len(audio) / 2.0 / sample_rate * 1000.0) if sample_rate else 0.0
        return {
            "session_id": session_id,
            "turn_id": turn_id,
            "sample_rate": sample_rate,
            "encoding": session.encoding,
            "voice": session.voice,
            "audio_b64": base64.b64encode(audio).decode("ascii"),
            "audio_bytes": len(audio),
            "duration_ms": round(duration_ms, 2),
            "chunk_count": len(chunks),
        }

    return app


def main() -> None:
    import uvicorn

    host = os.environ.get("TTS_HOST", "0.0.0.0")
    port = int(os.environ.get("TTS_PORT", "8090"))
    uvicorn.run(create_app(), host=host, port=port)


app = create_app()
