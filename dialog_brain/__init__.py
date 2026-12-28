"""DialogMind four-layer dialog brain.

Layers (each has a structured contract, no natural language crosses layers
downward except the final spoken output):

    ① Understanding  -> SemanticFrame
    ② State          -> DialogueState (pure functions, no model)
    ③ Decision       -> Action
    ④ Generation     -> GenerationResult (spoken segments + atomic flags + bindings)
"""

from .asr import ASRResult, ASRStream, MockASR
from .contracts import (
    Action,
    AuthInfo,
    DialogueState,
    GenerationResult,
    Intent,
    OutputSegment,
    Reference,
    SemanticFrame,
    Slot,
    Subject,
    SubjectContext,
    Task,
)
from .decision import DecisionLayer
from .generation import GenerationAssertionError, GenerationError, GenerationLayer
from .llm import (
    DeepSeekAPIError,
    DeepSeekClient,
    DeepSeekConfig,
    DeepSeekGenerator,
    DeepSeekPlanner,
    DeepSeekUnderstander,
    build_deepseek_components,
)
from .nlu import UnderstandingLayer
from .orchestrator import Orchestrator, TurnResult
from .playback import (
    AudioSink,
    CollectingSink,
    EchoCanceller,
    EchoCoordinator,
    PlaybackController,
    PlaybackError,
    PlaybackPosition,
    PlaybackResult,
)
from .state_layer import (
    InvariantViolation,
    ToolResult,
    apply,
    apply_tool_result,
    check_invariants,
    replay,
    state_summary,
)
from .tools import MockTools, ToolError
from .tts import (
    MockTTS,
    TTSCancelledError,
    TTSChunk,
    TTSError,
    TTSStream,
    TTSStreamError,
    chunks_to_pcm,
    synthesize_generation,
)

__all__ = [
    "ASRResult",
    "ASRStream",
    "Action",
    "AudioSink",
    "AuthInfo",
    "CollectingSink",
    "DecisionLayer",
    "DeepSeekAPIError",
    "DeepSeekClient",
    "DeepSeekConfig",
    "DeepSeekGenerator",
    "DeepSeekPlanner",
    "DeepSeekUnderstander",
    "DialogueState",
    "EchoCanceller",
    "EchoCoordinator",
    "GenerationAssertionError",
    "GenerationError",
    "GenerationLayer",
    "GenerationResult",
    "Intent",
    "InvariantViolation",
    "MockASR",
    "MockTTS",
    "MockTools",
    "Orchestrator",
    "OutputSegment",
    "PlaybackController",
    "PlaybackError",
    "PlaybackPosition",
    "PlaybackResult",
    "Reference",
    "SemanticFrame",
    "Slot",
    "Subject",
    "SubjectContext",
    "TTSCancelledError",
    "TTSChunk",
    "TTSError",
    "TTSStream",
    "TTSStreamError",
    "Task",
    "ToolError",
    "ToolResult",
    "TurnResult",
    "UnderstandingLayer",
    "apply",
    "apply_tool_result",
    "build_deepseek_components",
    "check_invariants",
    "chunks_to_pcm",
    "replay",
    "state_summary",
    "synthesize_generation",
]
