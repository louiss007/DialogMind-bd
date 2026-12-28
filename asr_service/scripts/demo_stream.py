"""Streaming ASR service demo using the scripted backend.

Run: python3 asr_service/scripts/demo_stream.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr_service import ASREngine, ServiceConfig  # noqa: E402
from asr_service.audio import float32_to_pcm16_bytes  # noqa: E402


def tone(duration_s: float, sample_rate: int = 8000, freq: float = 440.0, amp: float = 0.3) -> bytes:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    return float32_to_pcm16_bytes(amp * np.sin(2 * np.pi * freq * t))


def silence(duration_s: float, sample_rate: int = 8000) -> bytes:
    return float32_to_pcm16_bytes(np.zeros(int(sample_rate * duration_s), dtype=np.float32))


def main() -> None:
    config = ServiceConfig.load(_ROOT / "asr_service" / "configs" / "default.json")
    engine = ASREngine(config)
    session = engine.create_session("demo_session")

    audio = (
        tone(0.4)
        + silence(0.4)
        + tone(0.4, freq=550.0)
        + silence(0.4)
    )
    print(f"sample_rate={config.sample_rate} backend={config.backend} provider={config.provider_name}")
    print(f"audio duration={len(audio) / 2 / config.sample_rate:.2f}s")
    print("-" * 72)

    results = session.push_audio(audio)
    for result in results:
        payload = result.to_dict()
        mark = "FINAL  " if result.is_final else "partial"
        print(
            f"[{mark}] {payload['turn_id']} conf={payload['confidence']:.3f} "
            f"ts={payload['timestamps']} text={payload['text']}"
        )
    for result in session.finish_stream():
        print(f"[FINAL  ] {result.turn_id} text={result.text}")
    print("-" * 72)
    print(f"finals={sum(1 for r in results if r.is_final)} offtime_ms={session.offtime_ms}")


if __name__ == "__main__":
    main()
