"""Self-hosted streaming ASR service package (MVP)."""

from .audio import pcm16_bytes_to_float32, resample_linear
from .backends import (
    FunASRBackend,
    RawAudioStreamingBackend,
    ScriptedBackend,
    ScriptedUtterance,
    StreamingBackend,
    load_funasr_model,
    make_funasr_backend_factory,
)
from .calibration import ConfidenceCalibrator, compute_ece
from .config import FbankConfig, FunASRModelConfig, OnnxModelConfig, ServiceConfig, VADConfig
from .decoder import CTCDecoder, Hypothesis
from .dialog_adapter import DialogMindASRStream, RemoteASRError, RemoteASRStream
from .engine import ASREngine, ASRSession
from .features import FbankExtractor
from .postprocess import PostProcessor, chinese_to_int
from .protocol import RecognitionResult
from .vad import EnergyVAD, VADEvent

__all__ = [
    "ASREngine",
    "ASRSession",
    "CTCDecoder",
    "ConfidenceCalibrator",
    "DialogMindASRStream",
    "EnergyVAD",
    "FbankConfig",
    "FbankExtractor",
    "FunASRBackend",
    "FunASRModelConfig",
    "Hypothesis",
    "OnnxModelConfig",
    "PostProcessor",
    "RawAudioStreamingBackend",
    "RecognitionResult",
    "RemoteASRError",
    "RemoteASRStream",
    "ScriptedBackend",
    "ScriptedUtterance",
    "ServiceConfig",
    "StreamingBackend",
    "VADConfig",
    "VADEvent",
    "chinese_to_int",
    "compute_ece",
    "load_funasr_model",
    "make_funasr_backend_factory",
    "pcm16_bytes_to_float32",
    "resample_linear",
]
