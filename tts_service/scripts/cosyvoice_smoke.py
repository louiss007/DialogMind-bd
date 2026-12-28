"""Real TTS backend smoke: DialogMind -> TTS WebSocket server (CosyVoice 2) -> WAV.

Requires:
  * a Python environment with CosyVoice 2 dependencies (torch/torchaudio/
    transformers/hyperpyyaml/soundfile/...);
  * the FunAudioLLM/CosyVoice checkout (including third_party/Matcha-TTS);
  * the CosyVoice2-0.5B model directory (iic/CosyVoice2-0.5B).
Paths are configured in tts_service/configs/cosyvoice2.json.

Run: python3 tts_service/scripts/cosyvoice_smoke.py [--out /tmp/tts_cosyvoice_demo.wav]
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import urllib.request
import wave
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
)


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def start_server(app, port: int):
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
    raise RuntimeError("TTS server did not become healthy")


def _print_setup_hints() -> None:
    print(
        "setup hints:\n"
        "  git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git "
        "~/.cache/tts_models/CosyVoice\n"
        "  python -m venv --system-site-packages ~/.cache/tts_models/cosyvoice_venv\n"
        "  # install CosyVoice deps: torch/torchaudio/transformers==4.51.3/"
        "hyperpyyaml/conformer/diffusers/x-transformers/openai-whisper/\n"
        "  #   wetext/inflect/soundfile/scipy/modelscope/onnxruntime/librosa/hydra-core\n"
        "  # download model: python -c \"from modelscope import snapshot_download; "
        "snapshot_download('iic/CosyVoice2-0.5B', "
        "local_dir='~/.cache/tts_models/CosyVoice2-0.5B')\"\n"
        "  # run this script with that environment's python",
        file=sys.stderr,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/tmp/tts_cosyvoice_demo.wav")
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "torch is not installed in this Python interpreter; "
            "run cosyvoice_smoke.py with the CosyVoice environment's python",
            file=sys.stderr,
        )
        _print_setup_hints()
        return 2

    config = ServiceConfig.load(_ROOT / "tts_service" / "configs" / "cosyvoice2.json")
    repo_dir = Path(config.cosyvoice.repo_dir).expanduser()
    model_dir = Path(config.cosyvoice.model_dir).expanduser()
    if not repo_dir.exists() or not (repo_dir / "cosyvoice" / "cli" / "cosyvoice.py").exists():
        print(f"CosyVoice repo_dir not found: {repo_dir}", file=sys.stderr)
        _print_setup_hints()
        return 2
    if not model_dir.exists():
        print(f"CosyVoice model_dir not found: {model_dir}", file=sys.stderr)
        _print_setup_hints()
        return 2

    orchestrator = Orchestrator(
        tools=MockTools(),
        nlu=UnderstandingLayer(asr_confidence=0.91),
        decision=DecisionLayer(),
        generation=GenerationLayer(),
        auth_level="L1",
    )
    turn = orchestrator.handle_turn("查一下尾号五六七八那张卡本期账单", turn_id="tts_cosy_1")
    print("generation segments:")
    for idx, seg in enumerate(turn.output.segments):
        print(f"  [{idx}] atomic={seg.atomic!s:<5} {seg.text!r}")

    port = free_port()
    server, thread = start_server(create_app(config), port)
    ws_url = f"ws://127.0.0.1:{port}/v1/tts/stream"
    print(
        f"TTS server ws://127.0.0.1:{port} backend={config.backend} "
        f"sample_rate={config.sample_rate} model_dir={model_dir} "
        f"fp16={config.cosyvoice.fp16} stream={config.cosyvoice.stream}"
    )

    chunks = []
    ttfb = None
    t_start = time.perf_counter()
    try:
        stream = RemoteTTSStream(
            ws_url,
            sample_rate=config.sample_rate,
            voice=config.default_voice,
            token=config.auth_token,
            timeout=300.0,
        )
        stream.start(turn.turn_id, sample_rate=config.sample_rate, voice=config.default_voice)
        try:
            for idx, seg in enumerate(turn.output.segments):
                for chunk in stream.synthesize_segment(idx, seg.text, atomic=seg.atomic):
                    if ttfb is None:
                        ttfb = time.perf_counter() - t_start
                    chunks.append(chunk)
            chunks.extend(stream.finish())
        finally:
            stream.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    elapsed = time.perf_counter() - t_start

    pcm = b"".join(c.audio for c in chunks)
    duration_ms = len(pcm) / 2.0 / config.sample_rate * 1000.0
    print(f"chunks={len(chunks)} audio_bytes={len(pcm)} duration_ms={duration_ms:.0f}")
    print(
        f"elapsed={elapsed:.2f}s ttfb={ttfb:.3f}s "
        f"rtf={elapsed / max(duration_ms / 1000.0, 1e-6):.2f}"
    )
    for c in chunks[:8]:
        print(
            f"  seg={c.segment_index} final={c.is_final!s:<5} atomic={c.atomic!s:<5} "
            f"samples={c.num_samples:>5} text={c.text!r}"
        )
    if len(chunks) > 8:
        print(f"  ... ({len(chunks) - 8} more chunks)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(config.sample_rate)
        wf.writeframes(pcm)
    print(f"saved wav: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
