"""End-to-end demo: DialogMind GenerationResult -> TTS WebSocket server -> chunks.

Run: python3 tts_service/scripts/e2e_demo.py
"""

from __future__ import annotations

import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tts_service import RemoteTTSStream, ServiceConfig  # noqa: E402
from tts_service.server import create_app  # noqa: E402
from dialog_brain import (  # noqa: E402
    DecisionLayer,
    GenerationLayer,
    MockTools,
    Orchestrator,
    UnderstandingLayer,
    chunks_to_pcm,
    synthesize_generation,
)


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def start_server(app, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="error", ws="websockets"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    url = f"http://127.0.0.1:{port}/healthz"
    while time.time() < deadline:
        if server.started:
            try:
                with urllib.request.urlopen(url, timeout=0.5) as resp:
                    if resp.status == 200:
                        return server, thread
            except Exception:
                pass
        time.sleep(0.05)
    raise RuntimeError("TTS server did not become healthy")


def main() -> int:
    config = ServiceConfig.load(_ROOT / "tts_service" / "configs" / "default.json")
    orchestrator = Orchestrator(
        tools=MockTools(),
        nlu=UnderstandingLayer(asr_confidence=0.91),
        decision=DecisionLayer(),
        generation=GenerationLayer(),
        auth_level="L1",
    )
    turn = orchestrator.handle_turn("查一下尾号五六七八那张卡本期账单", turn_id="tts_turn_1")
    print("generation segments:")
    for idx, seg in enumerate(turn.output.segments):
        print(f"  [{idx}] atomic={seg.atomic!s:<5} {seg.text!r}")
    print("fact_bindings:", turn.output.fact_bindings)

    port = free_port()
    server, thread = start_server(create_app(config), port)
    ws_url = f"ws://127.0.0.1:{port}/v1/tts/stream"
    print(f"TTS server listening on ws://127.0.0.1:{port} (sample_rate={config.sample_rate})")
    try:
        stream = RemoteTTSStream(
            ws_url,
            sample_rate=config.sample_rate,
            voice="female_service_01",
            token=config.auth_token,
        )
        t0 = time.perf_counter()
        chunks = synthesize_generation(
            turn.output,
            stream,
            turn_id=turn.turn_id,
            sample_rate=config.sample_rate,
            voice="female_service_01",
        )
        elapsed = time.perf_counter() - t0
        print("-" * 72)
        print(f"chunks={len(chunks)} elapsed={elapsed:.3f}s")
        for chunk in chunks:
            print(
                f"  seg={chunk.segment_index} final={chunk.is_final!s:<5} "
                f"atomic={chunk.atomic!s:<5} samples={chunk.num_samples:>4} "
                f"bytes={len(chunk.audio):>5} text={chunk.text!r}"
            )
        pcm = chunks_to_pcm(chunks)
        print("-" * 72)
        print(
            f"total_pcm_bytes={len(pcm)} "
            f"total_duration_ms={len(pcm) / 2 / config.sample_rate * 1000:.0f}"
        )
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
