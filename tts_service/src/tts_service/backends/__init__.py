"""TTS backends."""

from .base import TTSBackend
from .cosyvoice import (
    CosyVoiceTTSBackend,
    load_cosyvoice,
    make_cosyvoice_backend_factory,
)
from .mock import MockTTSBackend
from .sherpa import (
    SherpaOnnxTTSBackend,
    load_sherpa_tts,
    make_sherpa_backend_factory,
)

__all__ = [
    "CosyVoiceTTSBackend",
    "MockTTSBackend",
    "SherpaOnnxTTSBackend",
    "TTSBackend",
    "load_cosyvoice",
    "load_sherpa_tts",
    "make_cosyvoice_backend_factory",
    "make_sherpa_backend_factory",
]
