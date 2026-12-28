"""Configuration dataclasses and JSON/env loading for the ASR service."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class VADConfig:
    frame_ms: int = 20
    energy_threshold_db: float = -40.0
    min_speech_ms: int = 100
    min_silence_ms: int = 300
    max_utterance_ms: int = 20000


@dataclass
class FbankConfig:
    sample_rate: int = 8000
    n_mels: int = 80
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    n_fft: int = 512
    low_freq: float = 20.0
    high_freq: Optional[float] = None
    preemphasis: float = 0.97
    log_eps: float = 1e-10


@dataclass
class OnnxModelConfig:
    model_path: str = ""
    vocab_path: str = ""
    input_name: Optional[str] = None
    output_name: Optional[str] = None
    input_layout: str = "TFC"  # TFC: (1, T, F); FTC: (1, F, T)
    blank_id: int = 0
    max_buffer_frames: int = 800
    providers: list[str] = field(default_factory=lambda: ["CPUExecutionProvider"])


@dataclass
class FunASRModelConfig:
    """Config for the FunASR Paraformer streaming backend."""

    model: str = "paraformer-zh-streaming"
    model_path: Optional[str] = None  # local directory override; if None use model hub id
    device: str = "cpu"
    chunk_size: list[int] = field(default_factory=lambda: [0, 10, 5])
    encoder_chunk_look_back: int = 4
    decoder_chunk_look_back: int = 1
    target_sample_rate: int = 16000
    default_confidence: float = 0.85
    disable_update: bool = True
    hub: Optional[str] = None  # "ms" | "hf"
    log_level: str = "ERROR"


@dataclass
class ServiceConfig:
    sample_rate: int = 8000
    encoding: str = "pcm_s16le"
    language: str = "zh-CN"
    hotwords: list[str] = field(default_factory=list)
    enable_itn: bool = False
    enable_punctuation: bool = False
    vad: VADConfig = field(default_factory=VADConfig)
    feature: FbankConfig = field(default_factory=FbankConfig)
    backend: str = "scripted"  # scripted | onnx | funasr
    scripted_utterances: list[dict[str, Any]] = field(default_factory=list)
    onnx: OnnxModelConfig = field(default_factory=OnnxModelConfig)
    funasr: FunASRModelConfig = field(default_factory=FunASRModelConfig)
    auth_token: Optional[str] = None
    max_session_idle_s: float = 30.0
    provider_name: str = "self_hosted"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ServiceConfig":
        vad_data = dict(data.get("vad") or {})
        feature_data = dict(data.get("feature") or {})
        onnx_data = dict(data.get("onnx") or {})
        funasr_data = dict(data.get("funasr") or {})
        sample_rate = int(data.get("sample_rate", 8000))
        feature_data.setdefault("sample_rate", sample_rate)
        return cls(
            sample_rate=sample_rate,
            encoding=data.get("encoding", "pcm_s16le"),
            language=data.get("language", "zh-CN"),
            hotwords=list(data.get("hotwords") or []),
            enable_itn=bool(data.get("enable_itn", False)),
            enable_punctuation=bool(data.get("enable_punctuation", False)),
            vad=VADConfig(**vad_data),
            feature=FbankConfig(**feature_data),
            backend=data.get("backend", "scripted"),
            scripted_utterances=list(data.get("scripted_utterances") or []),
            onnx=OnnxModelConfig(**onnx_data),
            funasr=FunASRModelConfig(**funasr_data),
            auth_token=data.get("auth_token"),
            max_session_idle_s=float(data.get("max_session_idle_s", 30.0)),
            provider_name=data.get("provider_name", "self_hosted"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ServiceConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        """Build config from env: ASR_CONFIG (json path) + a few overrides."""
        config_path = os.environ.get("ASR_CONFIG")
        if config_path:
            cfg = cls.load(config_path)
        else:
            cfg = cls()
        if os.environ.get("ASR_BACKEND"):
            cfg.backend = os.environ["ASR_BACKEND"].strip()
        if os.environ.get("ASR_AUTH_TOKEN"):
            cfg.auth_token = os.environ["ASR_AUTH_TOKEN"].strip()
        if os.environ.get("ASR_MODEL_PATH"):
            cfg.onnx.model_path = os.environ["ASR_MODEL_PATH"].strip()
        if os.environ.get("ASR_VOCAB_PATH"):
            cfg.onnx.vocab_path = os.environ["ASR_VOCAB_PATH"].strip()
        if os.environ.get("ASR_FUNASR_MODEL"):
            cfg.funasr.model = os.environ["ASR_FUNASR_MODEL"].strip()
        if os.environ.get("ASR_FUNASR_MODEL_PATH"):
            cfg.funasr.model_path = os.environ["ASR_FUNASR_MODEL_PATH"].strip()
        if os.environ.get("ASR_FUNASR_DEVICE"):
            cfg.funasr.device = os.environ["ASR_FUNASR_DEVICE"].strip()
        return cfg
