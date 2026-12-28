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

__all__ = [
    "ASRResult",
    "ASRStream",
    "Action",
    "AuthInfo",
    "DecisionLayer",
    "DeepSeekAPIError",
    "DeepSeekClient",
    "DeepSeekConfig",
    "DeepSeekGenerator",
    "DeepSeekPlanner",
    "DeepSeekUnderstander",
    "DialogueState",
    "GenerationAssertionError",
    "GenerationError",
    "GenerationLayer",
    "GenerationResult",
    "Intent",
    "InvariantViolation",
    "MockASR",
    "MockTools",
    "Orchestrator",
    "OutputSegment",
    "Reference",
    "SemanticFrame",
    "Slot",
    "Subject",
    "SubjectContext",
    "Task",
    "ToolError",
    "ToolResult",
    "TurnResult",
    "UnderstandingLayer",
    "apply",
    "apply_tool_result",
    "build_deepseek_components",
    "check_invariants",
    "replay",
    "state_summary",
]
