"""Self-hosted streaming TTS service package (MVP)."""

from .backends import (
    CosyVoiceTTSBackend,
    MockTTSBackend,
    SherpaOnnxTTSBackend,
    TTSBackend,
    load_cosyvoice,
    load_sherpa_tts,
    make_cosyvoice_backend_factory,
    make_sherpa_backend_factory,
)
from .config import (
    DEFAULT_PUNCT_PAUSES_MS,
    CosyVoiceConfig,
    MockBackendConfig,
    ServiceConfig,
    SherpaOnnxConfig,
    TextFrontendConfig,
)
from .dialog_adapter import (
    InProcessTTSStream,
    RemoteTTSError,
    RemoteTTSStream,
)
from .engine import TTSServiceEngine, TTSSession
from .errors import (
    TTSBackendError,
    TTSCancelledError,
    TTSConfigError,
    TTSInputError,
    TTSServiceError,
)
from .protocol import TTSAudioChunk
from .text_frontend import FrontendResult, TextFrontend, TextUnit

__all__ = [
    "CosyVoiceConfig",
    "CosyVoiceTTSBackend",
    "DEFAULT_PUNCT_PAUSES_MS",
    "FrontendResult",
    "InProcessTTSStream",
    "MockBackendConfig",
    "MockTTSBackend",
    "RemoteTTSError",
    "RemoteTTSStream",
    "ServiceConfig",
    "SherpaOnnxConfig",
    "SherpaOnnxTTSBackend",
    "TTSAudioChunk",
    "TTSBackend",
    "TTSBackendError",
    "TTSCancelledError",
    "TTSConfigError",
    "TTSInputError",
    "TTSServiceEngine",
    "TTSServiceError",
    "TTSSession",
    "TextFrontend",
    "TextFrontendConfig",
    "TextUnit",
    "load_cosyvoice",
    "make_cosyvoice_backend_factory",
]
