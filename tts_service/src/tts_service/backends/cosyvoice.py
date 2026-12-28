"""Real streaming TTS backend using FunAudioLLM CosyVoice 2.

Tested with CosyVoice2-0.5B (iic/CosyVoice2-0.5B) and the upstream
FunAudioLLM/CosyVoice repository (cosyvoice/ + third_party/Matcha-TTS).

Design notes:
- CosyVoice's own text normalization is ALWAYS disabled (``text_frontend=False``):
  ``GenerationResult`` text from dialog_brain is already spoken-form Chinese
  (amounts / rates / dates / card tails); letting CosyVoice run TN again would
  double-convert facts.
- Voices resolve in order:
  * ``instruct2``: voice profile has ``instruct_text`` (uses reference
    ``prompt_wav``; ``<|endofprompt|>`` is appended when missing);
  * ``zero_shot``: voice profile has ``prompt_wav`` + ``prompt_text``;
  * ``sft``: voice id is a built-in CosyVoice speaker (no reference wav).
  Speaker features are pre-extracted once via ``add_zero_shot_spk`` and cached
  inside the model frontend, so per-clause synthesis does not re-encode the
  prompt wav.
- CosyVoice 2's native streaming path yields audio progressively; each yielded
  chunk is resampled to the session rate, volume-scaled, PCM16 encoded and
  split into ``chunk_ms`` slices. NOTE: CosyVoice 2's streaming path ignores
  ``speed``; when ``speed != 1.0`` the backend uses the model's official
  non-stream speed path and then chunks the resulting audio.
- Model loading and GPU inference are serialized with a shared lock (same
  pattern as the sherpa-onnx backend).
- A small ``load_wav`` compatibility shim based on soundfile is installed when
  loading CosyVoice: torchaudio >= 2.9 removed native backends and requires
  torchcodec for ``torchaudio.load``, while CosyVoice calls
  ``torchaudio.load(..., backend='soundfile')``.

Licensing: CosyVoice repository code is Apache-2.0; verify the model weights
license/card before production use.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from pathlib import Path
import sys
import threading
from typing import Any, Iterable, Optional

import numpy as np

from ..audio import (
    StreamingResampler,
    float32_to_pcm16_bytes,
    resample_audio,
)
from ..config import CosyVoiceConfig
from ..errors import TTSBackendError

_MODEL_CACHE: dict[tuple[Any, ...], tuple[Any, threading.Lock]] = {}
_MODEL_LOAD_LOCK = threading.Lock()

_PROFILE_FIELDS = (
    "prompt_wav",
    "prompt_text",
    "instruct_text",
    "mode",
    "zero_shot_spk_id",
)
_VALID_MODES = ("zero_shot", "instruct2", "sft")
_INSTRUCT_END_TOKEN = "<|endofprompt|>"


def _resolve_path(base_dir: Optional[Path], value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path


def _load_wav_compat(wav: Any, target_sr: int, min_sr: int = 16000):
    """CosyVoice ``load_wav`` replacement compatible with torchaudio >= 2.9."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise TTSBackendError("torch is required for the cosyvoice backend") from exc

    try:
        import soundfile as sf

        data, sample_rate = sf.read(str(wav), dtype="float32", always_2d=True)
        speech = torch.from_numpy(np.asarray(data, dtype=np.float32).T).float()
    except ImportError:
        import torchaudio

        speech, sample_rate = torchaudio.load(wav)

    speech = speech.mean(dim=0, keepdim=True)
    if int(sample_rate) != int(target_sr):
        if int(sample_rate) < int(min_sr):
            raise AssertionError(
                f"wav sample rate {sample_rate} must be greater than {min_sr}"
            )
        try:
            import torchaudio

            speech = torchaudio.functional.resample(
                speech, int(sample_rate), int(target_sr)
            )
        except Exception:
            flattened = speech.mean(dim=0).detach().cpu().numpy().astype(np.float32)
            resampled = resample_audio(flattened, int(sample_rate), int(target_sr))
            speech = torch.from_numpy(resampled).unsqueeze(0).float()
    return speech


def _validate_layout(repo_dir: Path, model_dir: str) -> str:
    if not repo_dir.exists() or not repo_dir.is_dir():
        raise TTSBackendError(f"cosyvoice repo_dir not found: {repo_dir}")
    if not (repo_dir / "cosyvoice" / "cli" / "cosyvoice.py").exists():
        raise TTSBackendError(
            f"cosyvoice repo_dir does not look like a CosyVoice checkout: {repo_dir}"
        )
    if not (repo_dir / "third_party" / "Matcha-TTS").exists():
        raise TTSBackendError(
            "cosyvoice repo_dir is missing third_party/Matcha-TTS; "
            "clone with --recursive or run `git submodule update --init --recursive`"
        )

    model_path = Path(model_dir).expanduser()
    if model_path.exists():
        resolved = str(model_path)
        if not (model_path / "cosyvoice2.yaml").exists():
            raise TTSBackendError(
                f"cosyvoice model_dir is missing cosyvoice2.yaml: {model_path}"
            )
        return resolved
    raw = str(model_dir).strip()
    if model_dir.startswith(("/", "~", ".")) or (len(raw) > 1 and raw[1] == ":"):
        raise TTSBackendError(f"cosyvoice model_dir not found: {model_path}")
    # Non-existing non-path values are passed to CosyVoice, which triggers
    # ModelScope snapshot_download (e.g. "iic/CosyVoice2-0.5B").
    return raw


def load_cosyvoice(config: CosyVoiceConfig) -> tuple[Any, threading.Lock]:
    """Load (and cache) a CosyVoice2 instance + its inference lock."""
    if not str(config.model_dir).strip():
        raise TTSBackendError("cosyvoice.model_dir is not configured")
    if not str(config.repo_dir).strip():
        raise TTSBackendError("cosyvoice.repo_dir is not configured")

    repo_dir = Path(config.repo_dir).expanduser()
    model_dir = _validate_layout(repo_dir, str(config.model_dir))

    key = (
        str(repo_dir),
        model_dir,
        bool(config.load_jit),
        bool(config.load_trt),
        bool(config.fp16),
    )
    with _MODEL_LOAD_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached

        for path in (
            str(repo_dir / "third_party" / "Matcha-TTS"),
            str(repo_dir),
        ):
            if path not in sys.path:
                sys.path.insert(0, path)

        try:
            import cosyvoice.cli.frontend as cosy_voice_frontend
            import cosyvoice.utils.file_utils as cosy_voice_file_utils
            from cosyvoice.cli.cosyvoice import CosyVoice2
        except ImportError as exc:
            raise TTSBackendError(
                "failed to import cosyvoice dependencies: "
                f"{exc}. Install CosyVoice dependencies (torch/torchaudio/"
                "transformers/hyperpyyaml/etc.) in the TTS service environment "
                "or point cosyvoice.repo_dir at the checkout."
            ) from exc

        # Compatibility shim for torchaudio >= 2.9 (torchcodec removed backends).
        cosy_voice_file_utils.load_wav = _load_wav_compat
        cosy_voice_frontend.load_wav = _load_wav_compat

        try:
            model = CosyVoice2(
                model_dir,
                load_jit=bool(config.load_jit),
                load_trt=bool(config.load_trt),
                fp16=bool(config.fp16),
            )
        except Exception as exc:
            raise TTSBackendError(f"failed to load CosyVoice2 model: {exc}") from exc
        pair = (model, threading.Lock())
        _MODEL_CACHE[key] = pair
        return pair


def _speech_to_float32(speech: Any) -> np.ndarray:
    if hasattr(speech, "detach"):
        tensor = speech.detach()
        if hasattr(tensor, "float"):
            try:
                tensor = tensor.float()
            except Exception:
                pass
        if hasattr(tensor, "cpu"):
            tensor = tensor.cpu()
        if hasattr(tensor, "numpy"):
            speech = tensor.numpy()
    arr = np.asarray(speech, dtype=np.float32)
    return arr.reshape(-1)


class CosyVoiceTTSBackend:
    """TTSBackend backed by FunAudioLLM CosyVoice 2."""

    provider = "cosyvoice"

    def __init__(self, config: Optional[CosyVoiceConfig] = None, tts: Any = None):
        self.config = config or CosyVoiceConfig()
        self._injected_tts = tts
        self._tts: Any = None
        self._tts_lock: Optional[threading.Lock] = None
        self._cache: "OrderedDict[tuple[Any, ...], bytes]" = OrderedDict()

        self.voice: str = ""
        self.sample_rate: int = 8000
        self.speed: float = 1.0
        self.volume: float = 1.0
        self.mode: str = ""
        self.prompt_wav: str = ""
        self.prompt_text: str = ""
        self.instruct_text: str = ""
        self.zero_shot_spk_id: str = ""
        self.model_sample_rate: int = 0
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
        self.model_sample_rate = self._model_sample_rate(tts)
        profile = self._resolve_profile(voice, tts)
        lock = self._tts_lock or threading.Lock()
        spk_id = self._ensure_speaker(tts, lock, voice, profile)

        self.voice = voice
        self.sample_rate = int(sample_rate)
        self.speed = float(speed)
        self.volume = float(volume)
        self.mode = profile["mode"]
        self.prompt_wav = profile["prompt_wav"]
        self.prompt_text = profile["prompt_text"]
        self.instruct_text = profile["instruct_text"]
        self.zero_shot_spk_id = spk_id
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

        cache_key = (
            text,
            self.voice,
            self.sample_rate,
            self.speed,
            self.volume,
            self.mode,
            self.prompt_wav,
            self.prompt_text,
            self.instruct_text,
            self.zero_shot_spk_id,
        )
        if self.config.cache_size > 0:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                self.cache_hits += 1
                yield from self._split_pcm(cached)
                return

        collected = bytearray()
        produced = False
        try:
            for pcm_chunk in self._iter_pcm_chunks(text):
                if not pcm_chunk:
                    continue
                produced = True
                if self.config.cache_size > 0:
                    collected.extend(pcm_chunk)
                yield pcm_chunk
        except TTSBackendError:
            raise
        except Exception as exc:
            raise TTSBackendError(f"cosyvoice synthesis failed: {exc}") from exc

        if produced:
            self.units_synthesized += 1
            if self.config.cache_size > 0 and collected:
                self._cache[cache_key] = bytes(collected)
                while len(self._cache) > self.config.cache_size:
                    self._cache.popitem(last=False)

    # -- internals ----------------------------------------------------------

    def _ensure_model(self) -> Any:
        if self._tts is not None:
            return self._tts
        if self._injected_tts is not None:
            self._tts = self._injected_tts
            self._tts_lock = threading.Lock()
            return self._tts
        self._tts, self._tts_lock = load_cosyvoice(self.config)
        return self._tts

    def _model_sample_rate(self, tts: Any) -> int:
        sr = int(getattr(tts, "sample_rate", 0) or 0)
        if sr <= 0:
            raise TTSBackendError("cosyvoice model did not report sample_rate")
        return sr

    def _resolve_profile(self, voice: str, tts: Any) -> dict[str, str]:
        repo_dir = (
            Path(self.config.repo_dir).expanduser()
            if str(self.config.repo_dir).strip()
            else None
        )
        profile = {
            "prompt_wav": str(self.config.prompt_wav or ""),
            "prompt_text": str(self.config.prompt_text or ""),
            "instruct_text": str(self.config.instruct_text or ""),
            "mode": "",
            "zero_shot_spk_id": "",
        }
        override = self.config.voices.get(voice)
        if override:
            for field in _PROFILE_FIELDS:
                value = override.get(field)
                if value is not None:
                    profile[field] = str(value)

        mode = profile["mode"].strip().lower()
        if not mode:
            if profile["instruct_text"]:
                mode = "instruct2"
            elif profile["prompt_wav"] or profile["prompt_text"]:
                mode = "zero_shot"
            else:
                mode = "sft"
        if mode not in _VALID_MODES:
            raise TTSBackendError(
                f"unknown cosyvoice voice mode {mode!r} for voice {voice!r}; "
                f"expected one of {_VALID_MODES}"
            )
        profile["mode"] = mode

        if mode in ("zero_shot", "instruct2"):
            if not profile["prompt_wav"]:
                raise TTSBackendError(
                    f"cosyvoice voice {voice!r} in {mode} mode requires prompt_wav"
                )
            prompt_path = _resolve_path(repo_dir, profile["prompt_wav"])
            if not prompt_path.exists():
                raise TTSBackendError(
                    f"cosyvoice prompt_wav not found for voice {voice!r}: {prompt_path}"
                )
            profile["prompt_wav"] = str(prompt_path)
            if mode == "zero_shot":
                if not profile["prompt_text"]:
                    raise TTSBackendError(
                        f"cosyvoice voice {voice!r} in zero_shot mode requires prompt_text"
                    )
            else:
                if not profile["instruct_text"]:
                    raise TTSBackendError(
                        f"cosyvoice voice {voice!r} in instruct2 mode requires instruct_text"
                    )
                if _INSTRUCT_END_TOKEN not in profile["instruct_text"]:
                    profile["instruct_text"] += _INSTRUCT_END_TOKEN
        else:
            available = self._available_speakers(tts)
            if voice not in available:
                raise TTSBackendError(
                    f"cosyvoice sft voice {voice!r} not in built-in speakers "
                    f"{available!r}; configure prompt_wav/prompt_text or instruct_text"
                )
        return profile

    def _available_speakers(self, tts: Any) -> list[str]:
        lister = getattr(tts, "list_available_spks", None)
        if not callable(lister):
            return []
        try:
            return [str(spk) for spk in lister()]
        except Exception:
            return []

    def _ensure_speaker(
        self,
        tts: Any,
        lock: threading.Lock,
        voice: str,
        profile: dict[str, str],
    ) -> str:
        if profile["mode"] == "sft":
            return ""
        spk_id = profile["zero_shot_spk_id"].strip()
        if not spk_id:
            digest_src = "|".join(
                (
                    profile["mode"],
                    profile["prompt_wav"],
                    profile["prompt_text"],
                    profile["instruct_text"],
                )
            )
            digest = hashlib.sha1(digest_src.encode("utf-8")).hexdigest()[:12]
            spk_id = f"tts_{digest}"

        frontend = getattr(tts, "frontend", None)
        spk2info = getattr(frontend, "spk2info", None)
        registered = isinstance(spk2info, dict) and spk_id in spk2info
        if not registered:
            adder = getattr(tts, "add_zero_shot_spk", None)
            if callable(adder):
                prompt_for_spk = (
                    profile["instruct_text"]
                    if profile["mode"] == "instruct2"
                    else profile["prompt_text"]
                )
                with lock:
                    try:
                        result = adder(prompt_for_spk, profile["prompt_wav"], spk_id)
                    except Exception as exc:
                        raise TTSBackendError(
                            f"cosyvoice failed to register speaker for voice "
                            f"{voice!r}: {exc}"
                        ) from exc
                if result is False:
                    raise TTSBackendError(
                        f"cosyvoice failed to register speaker for voice {voice!r}"
                    )
                if isinstance(spk2info, dict) and spk_id not in spk2info:
                    spk2info[spk_id] = {"cached": True}
            else:
                # Injected fake/model without speaker caching: call uncached.
                spk_id = ""
        return spk_id

    def _iter_pcm_chunks(self, text: str) -> Iterable[bytes]:
        tts = self._ensure_model()
        # CosyVoice 2's streaming path does not apply speed; use the official
        # non-stream speed path in that case.
        use_stream = bool(self.config.stream) and self.speed == 1.0
        kwargs = {
            "stream": use_stream,
            "speed": self.speed,
            # Architecture constraint: generation text is already spoken-form.
            "text_frontend": False,
        }
        if self.mode == "zero_shot":
            outputs = tts.inference_zero_shot(
                text,
                self.prompt_text,
                self.prompt_wav,
                zero_shot_spk_id=self.zero_shot_spk_id,
                **kwargs,
            )
        elif self.mode == "instruct2":
            outputs = tts.inference_instruct2(
                text,
                self.instruct_text,
                self.prompt_wav,
                zero_shot_spk_id=self.zero_shot_spk_id,
                **kwargs,
            )
        else:
            outputs = tts.inference_sft(text, self.voice, **kwargs)

        resampler = (
            StreamingResampler(self.model_sample_rate, self.sample_rate)
            if self.model_sample_rate != self.sample_rate
            else None
        )
        lock = self._tts_lock or threading.Lock()
        with lock:
            try:
                for output in outputs:
                    if isinstance(output, dict):
                        speech = output.get("tts_speech")
                    elif hasattr(output, "tts_speech"):
                        speech = output.tts_speech
                    else:
                        speech = output
                    if speech is None:
                        continue
                    samples = _speech_to_float32(speech)
                    if samples.size == 0:
                        continue
                    if resampler is not None:
                        samples = resampler.process(samples)
                    if samples.size == 0:
                        continue
                    if self.volume != 1.0:
                        samples = samples * self.volume
                    pcm = float32_to_pcm16_bytes(samples)
                    if pcm:
                        yield from self._split_pcm(pcm)
                if resampler is not None:
                    tail = resampler.flush()
                    if tail.size:
                        if self.volume != 1.0:
                            tail = tail * self.volume
                        pcm = float32_to_pcm16_bytes(tail)
                        if pcm:
                            yield from self._split_pcm(pcm)
            finally:
                close = getattr(outputs, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

    def _split_pcm(self, pcm: bytes) -> Iterable[bytes]:
        chunk_samples = max(
            1, int(round(self.sample_rate * self.config.chunk_ms / 1000.0))
        )
        chunk_bytes = chunk_samples * 2
        for offset in range(0, len(pcm), chunk_bytes):
            yield pcm[offset : offset + chunk_bytes]


def make_cosyvoice_backend_factory(config: CosyVoiceConfig):
    def _factory() -> CosyVoiceTTSBackend:
        return CosyVoiceTTSBackend(config)

    return _factory
