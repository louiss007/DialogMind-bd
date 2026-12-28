"""Self-hosted streaming ASR service package (MVP)."""

from .audio import pcm16_bytes_to_float32, resample_linear
from .backends import ScriptedBackend, ScriptedUtterance, StreamingBackend
from .calibration import ConfidenceCalibrator, compute_ece
from .config import FbankConfig, OnnxModelConfig, ServiceConfig, VADConfig
from .decoder import CTCDecoder, Hypothesis
from .dialog_adapter import DialogMindASRStream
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
    "Hypothesis",
    "OnnxModelConfig",
    "PostProcessor",
    "RecognitionResult",
    "ScriptedBackend",
    "ScriptedUtterance",
    "ServiceConfig",
    "StreamingBackend",
    "VADConfig",
    "VADEvent",
    "chinese_to_int",
    "compute_ece",
    "pcm16_bytes_to_float32",
    "resample_linear",
]
