"""Real TTS backend using sherpa-onnx offline VITS models.

Tested with Chinese VITS/piper models exporting:
    model.onnx + lexicon.txt + tokens.txt
(e.g. vits-piper-zh_CN-xiao_ya-medium-int8 from sherpa-onnx tts-models release).

The model runs on CPU/GPU via onnxruntime; synthesis is per text unit (clause)
and output is resampled to the session sample rate (8k/16k telephony), scaled
by volume, converted to PCM16 and split into chunk_ms audio chunks.

NOTE on model licensing: check the model card before production use (e.g. the
xiao_ya piper demo model card is non-commercial). The backend code is
model-agnostic; point `sherpa.model_dir` at a license-cleared or self-trained
sherpa-onnx VITS model.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import threading
from typing import Any, Iterable, Optional

import numpy as np

from ..audio import float32_to_pcm16_bytes, resample_audio
from ..config import SherpaOnnxConfig
from ..errors import TTSBackendError

_MODEL_CACHE: dict[tuple[Any, ...], tuple[Any, threading.Lock]] = {}
_MODEL_LOAD_LOCK = threading.Lock()


def _resolve_path(model_dir: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = model_dir / path
    return path


def load_sherpa_tts(config: SherpaOnnxConfig) -> tuple[Any, threading.Lock]:
    """Load (and cache) a sherpa_onnx.OfflineTts instance + its inference lock."""
    model_dir = Path(config.model_dir).expanduser()
    if not config.model_dir:
        raise TTSBackendError("sherpa.model_dir is not configured")
    if not model_dir.exists():
        raise TTSBackendError(f"sherpa model_dir not found: {model_dir}")

    if config.model_file:
        model_path = _resolve_path(model_dir, config.model_file)
    else:
        candidates = sorted(model_dir.glob("*.onnx"))
        if not candidates:
            raise TTSBackendError(f"no .onnx model file found in {model_dir}")
        model_path = candidates[0]
    if not model_path.exists():
        raise TTSBackendError(f"sherpa model file not found: {model_path}")

    lexicon_path = (
        _resolve_path(model_dir, config.lexicon_file) if config.lexicon_file else None
    )
    tokens_path = _resolve_path(model_dir, config.tokens_file)
    dict_dir = (
        str(_resolve_path(model_dir, config.dict_dir)) if config.dict_dir else None
    )
    rule_fsts = [str(_resolve_path(model_dir, p)) for p in config.rule_fsts]
    if lexicon_path is not None and not lexicon_path.exists():
        raise TTSBackendError(f"sherpa lexicon file not found: {lexicon_path}")
    if not tokens_path.exists():
        raise TTSBackendError(f"sherpa tokens file not found: {tokens_path}")

    key = (
        str(model_path),
        str(lexicon_path) if lexicon_path else None,
        str(tokens_path),
        dict_dir,
        tuple(rule_fsts),
        int(config.num_threads),
        config.provider,
        bool(config.debug),
        int(config.max_num_sentences),
    )
    with _MODEL_LOAD_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise TTSBackendError(
                "sherpa-onnx is required for the sherpa_onnx backend; "
                "run: pip install sherpa-onnx"
            ) from exc
        try:
            vits_kwargs: dict[str, Any] = {
                "model": str(model_path),
                "tokens": str(tokens_path),
            }
            if lexicon_path is not None:
                vits_kwargs["lexicon"] = str(lexicon_path)
            if dict_dir:
                vits_kwargs["dict_dir"] = dict_dir
            vits = sherpa_onnx.OfflineTtsVitsModelConfig(**vits_kwargs)
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                vits=vits,
                num_threads=int(config.num_threads),
                provider=config.provider,
                debug=bool(config.debug),
            )
            cfg_kwargs: dict[str, Any] = {
                "model": model_cfg,
                "max_num_sentences": int(config.max_num_sentences),
            }
            if rule_fsts:
                cfg_kwargs["rule_fsts"] = ",".join(rule_fsts)
            tts_cfg = sherpa_onnx.OfflineTtsConfig(**cfg_kwargs)
            tts = sherpa_onnx.OfflineTts(tts_cfg)
        except Exception as exc:
            raise TTSBackendError(f"failed to load sherpa-onnx TTS model: {exc}") from exc
        pair = (tts, threading.Lock())
        _MODEL_CACHE[key] = pair
        return pair


class SherpaOnnxTTSBackend:
    """TTSBackend backed by sherpa-onnx OfflineTts (VITS models)."""

    provider = "sherpa_onnx"

    def __init__(self, config: Optional[SherpaOnnxConfig] = None, tts: Any = None):
        self.config = config or SherpaOnnxConfig()
        self._injected_tts = tts
        self._tts: Any = None
        self._tts_lock: Optional[threading.Lock] = None
        self._cache: "OrderedDict[tuple[Any, ...], bytes]" = OrderedDict()

        self.voice: str = ""
        self.sample_rate: int = 8000
        self.speed: float = 1.0
        self.volume: float = 1.0
        self.speaker_id: int = int(self.config.speaker_id)
        self.prepared = False
        self.units_synthesized = 0
        self.cache_hits = 0

    def prepare(
        self,
        voice: str,
        sample_rate: int,
        speed: float = 1.0,
        volume: float = 1.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if speed <= 0:
            raise ValueError("speed must be positive")
        if volume < 0:
            raise ValueError("volume must be non-negative")
        tts = self._ensure_model()
        num_speakers = int(getattr(tts, "num_speakers", 0) or 0)
        speaker_id = int(self.config.voices.get(voice, self.config.speaker_id))
        if num_speakers > 0 and not (0 <= speaker_id < num_speakers):
            raise TTSBackendError(
                f"speaker id {speaker_id} out of range for voice {voice!r} "
                f"(model has {num_speakers} speakers)"
            )
        self.voice = voice
        self.sample_rate = int(sample_rate)
        self.speed = float(speed)
        self.volume = float(volume)
        self.speaker_id = speaker_id
        self.prepared = True

    def synthesize_unit(
        self,
        text: str,
        pronunciations: Optional[dict[str, str]] = None,
    ) -> Iterable[bytes]:
        if not self.prepared:
            raise TTSBackendError("backend not prepared; call prepare() first")
        if not text:
            return
        pcm = self._synthesize_pcm(text)
        if not pcm:
            return
        chunk_samples = max(
            1, int(round(self.sample_rate * self.config.chunk_ms / 1000.0))
        )
        chunk_bytes = chunk_samples * 2
        for offset in range(0, len(pcm), chunk_bytes):
            yield pcm[offset : offset + chunk_bytes]
        self.units_synthesized += 1

    # -- internals ----------------------------------------------------------

    def _ensure_model(self) -> Any:
        if self._tts is not None:
            return self._tts
        if self._injected_tts is not None:
            self._tts = self._injected_tts
            self._tts_lock = threading.Lock()
            return self._tts
        self._tts, self._tts_lock = load_sherpa_tts(self.config)
        return self._tts

    def _model_sample_rate(self, tts: Any, audio: Any) -> int:
        sr = getattr(audio, "sample_rate", 0) or getattr(tts, "sample_rate", 0)
        if not sr:
            raise TTSBackendError("sherpa model did not report sample_rate")
        return int(sr)

    def _synthesize_pcm(self, text: str) -> bytes:
        tts = self._ensure_model()
        cache_key = (
            text,
            self.speaker_id,
            self.sample_rate,
            self.speed,
            self.volume,
            self.config.voices.get(self.voice, self.config.speaker_id),
        )
        if self.config.cache_size > 0:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                self.cache_hits += 1
                return cached

        lock = self._tts_lock or threading.Lock()
        try:
            with lock:
                audio = tts.generate(text, sid=self.speaker_id, speed=self.speed)
        except Exception as exc:
            raise TTSBackendError(f"sherpa-onnx synthesis failed: {exc}") from exc

        samples = np.asarray(getattr(audio, "samples", []), dtype=np.float32)
        if samples.size == 0:
            return b""
        model_sr = self._model_sample_rate(tts, audio)
        if model_sr != self.sample_rate:
            samples = resample_audio(samples, model_sr, self.sample_rate)
        if self.volume != 1.0:
            samples = samples * self.volume
        pcm = float32_to_pcm16_bytes(samples)

        if self.config.cache_size > 0:
            self._cache[cache_key] = pcm
            while len(self._cache) > self.config.cache_size:
                self._cache.popitem(last=False)
        return pcm


def make_sherpa_backend_factory(config: SherpaOnnxConfig):
    def _factory() -> SherpaOnnxTTSBackend:
        return SherpaOnnxTTSBackend(config)

    return _factory
