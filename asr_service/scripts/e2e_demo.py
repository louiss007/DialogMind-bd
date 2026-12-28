"""End-to-end integration demo: ASR WebSocket server + DialogMind orchestrator.

Modes:
  * default (scripted backend): deterministic synthetic audio, no model download
  * --tts: FunASR paraformer-zh-streaming backend + macOS `say` Mandarin TTS audio

Run:
  python3 asr_service/scripts/e2e_demo.py
  python3 asr_service/scripts/e2e_demo.py --tts
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import uvicorn

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr_service import RemoteASRStream, ServiceConfig  # noqa: E402
from asr_service.audio import float32_to_pcm16_bytes, resample_linear  # noqa: E402
from asr_service.server import create_app  # noqa: E402
from dialog_brain import (  # noqa: E402
    DecisionLayer,
    GenerationLayer,
    MockTools,
    Orchestrator,
    UnderstandingLayer,
)

DEFAULT_TTS_SENTENCES = [
    "查一下尾号一二三四那张卡本期账单",
    "哦对了，尾号五六七八那张卡要还多少？",
]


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
    deadline = time.time() + 15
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
    raise RuntimeError("ASR server did not become healthy in time")


def tone_pcm(duration_s=0.4, sample_rate=8000, freq=440.0, amp=0.3) -> bytes:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    return float32_to_pcm16_bytes(amp * np.sin(2 * np.pi * freq * t))


def silence_pcm(duration_s=0.4, sample_rate=8000) -> bytes:
    return float32_to_pcm16_bytes(np.zeros(int(sample_rate * duration_s), dtype=np.float32))


def synthesize_audio(sentences: list[str], sample_rate: int) -> bytes:
    """Use macOS `say` (Tingting) to synthesize Mandarin audio as PCM16."""
    if sys.platform != "darwin":
        raise RuntimeError("--tts mode currently uses macOS `say`")
    try:
        import soundfile
    except ImportError as exc:
        raise RuntimeError("soundfile is required for --tts audio reading") from exc

    parts: list[bytes] = []
    with tempfile.TemporaryDirectory() as tmp:
        for idx, sentence in enumerate(sentences):
            wav_path = Path(tmp) / f"tts_{idx}.wav"
            subprocess.run(
                [
                    "say",
                    "-v",
                    "Tingting",
                    "-o",
                    str(wav_path),
                    "--data-format=LEI16@16000",
                    sentence,
                ],
                check=True,
            )
            samples, sr = soundfile.read(str(wav_path), dtype="float32")
            if samples.ndim > 1:
                samples = samples[:, 0]
            if sr != sample_rate:
                samples = resample_linear(samples, sr, sample_rate)
            peak = float(np.max(np.abs(samples))) if samples.size else 0.0
            if peak > 0:
                samples = samples * (0.6 / peak)
            parts.append(float32_to_pcm16_bytes(samples.astype(np.float32)))
            parts.append(silence_pcm(0.8, sample_rate))
    parts.append(silence_pcm(0.5, sample_rate))
    return b"".join(parts)


def build_audio(use_tts: bool, config: ServiceConfig) -> bytes:
    sr = config.sample_rate
    if use_tts:
        return synthesize_audio(DEFAULT_TTS_SENTENCES, sr)
    return (
        tone_pcm(0.4, sr)
        + silence_pcm(0.4, sr)
        + tone_pcm(0.4, sr, freq=550.0)
        + silence_pcm(0.4, sr)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts", action="store_true", help="macOS TTS + FunASR real model")
    parser.add_argument("--config", default=None, help="service config JSON path")
    args = parser.parse_args()

    if args.config:
        config_path = Path(args.config)
    elif args.tts:
        config_path = _ROOT / "asr_service" / "configs" / "funasr.json"
    else:
        config_path = _ROOT / "asr_service" / "configs" / "default.json"

    config = ServiceConfig.load(config_path)
    print(
        f"config={config_path.name} backend={config.backend} "
        f"sample_rate={config.sample_rate} auth={'set' if config.auth_token else 'none'}"
    )

    port = free_port()
    server, thread = start_server(create_app(config), port)
    ws_url = f"ws://127.0.0.1:{port}/v1/asr/stream"
    print(f"ASR server listening on ws://127.0.0.1:{port}")

    orchestrator = Orchestrator(
        tools=MockTools(),
        nlu=UnderstandingLayer(asr_confidence=0.91),
        decision=DecisionLayer(),
        generation=GenerationLayer(),
        auth_level="L1",
    )
    stream = RemoteASRStream(
        ws_url,
        sample_rate=config.sample_rate,
        hotwords=config.hotwords,
        token=config.auth_token,
        timeout=120.0,
    )

    try:
        audio = build_audio(args.tts, config)
        print(f"audio bytes={len(audio)} duration={len(audio) / 2 / config.sample_rate:.2f}s")
        chunk_bytes = int(config.sample_rate * 0.1) * 2  # 100ms
        chunks = [audio[i : i + chunk_bytes] for i in range(0, len(audio), chunk_bytes)]
        t0 = time.perf_counter()
        turns = orchestrator.consume_asr_stream(stream, chunks)
        elapsed = time.perf_counter() - t0
        print(f"final turns={len(turns)} elapsed={elapsed:.2f}s")
        for turn in turns:
            print("=" * 78)
            print(f"[{turn.turn_id}] asr text: {turn.frame.raw_text}")
            print(
                f"  asr.confidence={turn.frame.asr['confidence']} "
                f"intent={turn.frame.intent.name}({turn.frame.intent.confidence})"
            )
            print(
                "  slots=",
                json.dumps([s.to_dict() for s in turn.frame.slots], ensure_ascii=False),
            )
            print("  subject=", turn.frame.subject.to_dict() if turn.frame.subject else None)
            print("  ambiguity=", turn.frame.ambiguity)
            print("  action=", json.dumps(turn.action.to_dict(), ensure_ascii=False))
            print("  output=", turn.output.trace_text)
            print(
                "  bindings=",
                json.dumps(turn.output.fact_bindings, ensure_ascii=False),
            )
        print("=" * 78)
        print("state tasks:")
        for task in orchestrator.state.tasks:
            print(
                f"  {task.task_id} type={task.type} subject={task.subject} "
                f"status={task.status} resume_point={task.resume_point}"
            )
        if not turns:
            print("no final turns produced")
            return 1
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
