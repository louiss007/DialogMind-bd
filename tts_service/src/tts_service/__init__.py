"""Self-hosted streaming TTS service package (MVP)."""

from .backends import (
    MockTTSBackend,
    SherpaOnnxTTSBackend,
    TTSBackend,
    load_sherpa_tts,
    make_sherpa_backend_factory,
)
from .config import (
    DEFAULT_PUNCT_PAUSES_MS,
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
]
