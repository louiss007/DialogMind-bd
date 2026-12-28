"""Configuration dataclasses and JSON/env loading for the TTS service."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


DEFAULT_PUNCT_PAUSES_MS: dict[str, int] = {
    "，": 120,
    "、": 90,
    "；": 170,
    "：": 170,
    "。": 220,
    "！": 220,
    "？": 220,
    ",": 120,
    ";": 170,
    ":": 170,
    ".": 220,
    "!": 220,
    "?": 220,
}


@dataclass
class MockBackendConfig:
    ms_per_char: float = 120.0
    chunk_ms: float = 100.0


@dataclass
class TextFrontendConfig:
    # Per design, TN must remain disabled: GenerationResult text is already
    # spoken-form Chinese from speech.py; re-normalizing would double-convert.
    enable_tn: bool = False
    max_text_length: int = 200
    pause_ms_by_punct: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_PUNCT_PAUSES_MS)
    )


@dataclass
class SherpaOnnxConfig:
    """Config for the sherpa-onnx (VITS) real TTS backend."""

    model_dir: str = ""  # directory with *.onnx, lexicon.txt, tokens.txt
    model_file: str = ""  # optional; auto-detected from model_dir if empty
    lexicon_file: str = "lexicon.txt"
    tokens_file: str = "tokens.txt"
    dict_dir: Optional[str] = None
    rule_fsts: list[str] = field(default_factory=list)
    voices: dict[str, int] = field(default_factory=dict)  # voice id -> speaker id
    speaker_id: int = 0
    num_threads: int = 2
    provider: str = "cpu"
    debug: bool = False
    max_num_sentences: int = 1
    chunk_ms: float = 100.0
    cache_size: int = 32


@dataclass
class CosyVoiceConfig:
    """Config for the CosyVoice 2 real TTS backend.

    ``voices`` maps a voice id to a per-voice profile overriding the top-level
    ``prompt_wav`` / ``prompt_text`` / ``instruct_text`` / ``mode`` /
    ``zero_shot_spk_id`` fields. Relative paths resolve against ``repo_dir``.
    """

    repo_dir: str = ""  # CosyVoice checkout (cosyvoice/ + third_party/Matcha-TTS)
    model_dir: str = ""  # local model dir or ModelScope model id
    prompt_wav: str = ""  # reference audio for zero-shot / instruct2
    prompt_text: str = ""  # transcript of prompt_wav for zero-shot
    instruct_text: str = ""  # if set, uses inference_instruct2
    voices: dict[str, dict[str, Any]] = field(default_factory=dict)
    fp16: bool = False
    load_jit: bool = False
    load_trt: bool = False
    stream: bool = True
    chunk_ms: float = 100.0
    cache_size: int = 32


@dataclass
class ServiceConfig:
    sample_rate: int = 8000
    encoding: str = "pcm_s16le"
    default_voice: str = "female_service_01"
    backend: str = "mock"  # mock | sherpa_onnx | cosyvoice
    mock: MockBackendConfig = field(default_factory=MockBackendConfig)
    sherpa: SherpaOnnxConfig = field(default_factory=SherpaOnnxConfig)
    cosyvoice: CosyVoiceConfig = field(default_factory=CosyVoiceConfig)
    text: TextFrontendConfig = field(default_factory=TextFrontendConfig)
    lexicon: dict[str, str] = field(default_factory=dict)
    chunk_delay_ms: float = 0.0  # optional pacing between streamed chunks
    auth_token: Optional[str] = None
    max_sessions: int = 100
    provider_name: str = "self_hosted_tts"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ServiceConfig":
        mock_data = dict(data.get("mock") or {})
        sherpa_data = dict(data.get("sherpa") or {})
        cosyvoice_data = dict(data.get("cosyvoice") or {})
        if "voices" in cosyvoice_data:
            cosyvoice_data["voices"] = {
                str(k): dict(v or {})
                for k, v in dict(cosyvoice_data["voices"] or {}).items()
            }
        text_data = dict(data.get("text") or {})
        pauses = text_data.pop("pause_ms_by_punct", None)
        text_cfg = TextFrontendConfig(**text_data)
        if pauses:
            merged = dict(DEFAULT_PUNCT_PAUSES_MS)
            merged.update({str(k): int(v) for k, v in pauses.items()})
            text_cfg.pause_ms_by_punct = merged
        return cls(
            sample_rate=int(data.get("sample_rate", 8000)),
            encoding=data.get("encoding", "pcm_s16le"),
            default_voice=data.get("default_voice", "female_service_01"),
            backend=data.get("backend", "mock"),
            mock=MockBackendConfig(**mock_data),
            sherpa=SherpaOnnxConfig(**sherpa_data),
            cosyvoice=CosyVoiceConfig(**cosyvoice_data),
            text=text_cfg,
            lexicon={str(k): str(v) for k, v in (data.get("lexicon") or {}).items()},
            chunk_delay_ms=float(data.get("chunk_delay_ms", 0.0)),
            auth_token=data.get("auth_token"),
            max_sessions=int(data.get("max_sessions", 100)),
            provider_name=data.get("provider_name", "self_hosted_tts"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ServiceConfig":
        config_path = Path(path)
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        cfg = cls.from_dict(payload)
        lexicon_path = payload.get("lexicon_path")
        if lexicon_path:
            lex_file = (config_path.parent / lexicon_path).resolve()
            if lex_file.exists():
                loaded = json.loads(lex_file.read_text(encoding="utf-8"))
                merged = dict(loaded)
                merged.update(cfg.lexicon)
                cfg.lexicon = {str(k): str(v) for k, v in merged.items()}
        return cfg

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        config_path = os.environ.get("TTS_CONFIG")
        cfg = cls.load(config_path) if config_path else cls()
        if os.environ.get("TTS_BACKEND"):
            cfg.backend = os.environ["TTS_BACKEND"].strip()
        if os.environ.get("TTS_AUTH_TOKEN"):
            cfg.auth_token = os.environ["TTS_AUTH_TOKEN"].strip()
        if os.environ.get("TTS_DEFAULT_VOICE"):
            cfg.default_voice = os.environ["TTS_DEFAULT_VOICE"].strip()
        if os.environ.get("TTS_CHUNK_DELAY_MS"):
            cfg.chunk_delay_ms = float(os.environ["TTS_CHUNK_DELAY_MS"])
        if os.environ.get("TTS_SHERPA_MODEL_DIR"):
            cfg.sherpa.model_dir = os.environ["TTS_SHERPA_MODEL_DIR"].strip()
        if os.environ.get("TTS_COSYVOICE_REPO_DIR"):
            cfg.cosyvoice.repo_dir = os.environ["TTS_COSYVOICE_REPO_DIR"].strip()
        if os.environ.get("TTS_COSYVOICE_MODEL_DIR"):
            cfg.cosyvoice.model_dir = os.environ["TTS_COSYVOICE_MODEL_DIR"].strip()
        return cfg
