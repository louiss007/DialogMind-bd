"""Real FunASR paraformer-zh-streaming smoke test through the ASR engine.

Requires: pip install funasr (model auto-downloads from ModelScope on first run).
Run: python3 asr_service/scripts/funasr_smoke.py [path/to/16k.wav]
"""

from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr_service import ASREngine, ServiceConfig  # noqa: E402
from asr_service.audio import float32_to_pcm16_bytes, resample_linear  # noqa: E402


def find_example_wav() -> Path | None:
    patterns = [
        "~/.cache/modelscope/hub/models/iic/*paraformer*online*/example/asr_example.wav",
        "~/.cache/modelscope/hub/models/funasr/paraformer-zh-streaming/example/asr_example.wav",
        "~/.cache/modelscope/hub/**/asr_example.wav",
    ]
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.expanduser(pattern), recursive=True))
        if matches:
            return Path(matches[0])
    return None


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile

        samples, sr = soundfile.read(str(path), dtype="float32")
        if samples.ndim > 1:
            samples = samples[:, 0]
        return samples.astype(np.float32), int(sr)
    except ImportError:
        from scipy.io import wavfile

        sr, data = wavfile.read(str(path))
        if data.dtype == np.int16:
            samples = data.astype(np.float32) / 32768.0
        else:
            samples = data.astype(np.float32)
        return samples, int(sr)


def main() -> int:
    wav_path = Path(sys.argv[1]) if len(sys.argv) > 1 else find_example_wav()
    if wav_path is None or not wav_path.exists():
        print("example wav not found; pass a 16k mono wav path as argument", file=sys.stderr)
        return 2

    samples, src_sr = read_wav(wav_path)
    config = ServiceConfig.load(_ROOT / "asr_service" / "configs" / "funasr.json")
    target_sr = config.sample_rate  # 8k telephony by default
    if src_sr != target_sr:
        samples = resample_linear(samples, src_sr, target_sr)
    pcm = float32_to_pcm16_bytes(samples)

    print(
        f"wav={wav_path} src_sr={src_sr} service_sr={target_sr} "
        f"duration={len(samples) / target_sr:.2f}s backend={config.backend}"
    )

    engine = ASREngine(config)
    session = engine.create_session("funasr_smoke")
    t0 = time.perf_counter()
    results = []
    chunk_bytes = int(target_sr * 0.1) * 2  # 100ms
    for i in range(0, len(pcm), chunk_bytes):
        results.extend(session.push_audio(pcm[i : i + chunk_bytes]))
    results.extend(session.finish_stream())
    elapsed = time.perf_counter() - t0

    partials = [r for r in results if not r.is_final]
    finals = [r for r in results if r.is_final]
    print(f"partials={len(partials)} finals={len(finals)} elapsed={elapsed:.2f}s")
    for p in partials:
        print(f"  [partial] {p.turn_id} conf={p.confidence:.3f} {p.text}")
    for f in finals:
        print(f"  [FINAL]   {f.turn_id} conf={f.confidence:.3f} ts={f.timestamps} {f.text}")
    full_text = "".join(f.text for f in finals)
    expected = "欢迎大家来体验达摩院推出的语音识别模型"
    print(f"joined: {full_text}")
    print(f"expected: {expected}")
    print(f"match: {expected == full_text}")
    return 0 if expected == full_text else 1


if __name__ == "__main__":
    raise SystemExit(main())
