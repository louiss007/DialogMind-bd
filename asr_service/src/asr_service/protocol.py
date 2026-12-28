"""Wire protocol result object and conversion to DialogMind's ASRResult."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RecognitionResult:
    session_id: str
    turn_id: str
    text: str
    confidence: float
    is_final: bool
    timestamps: list[dict[str, Any]] = field(default_factory=list)
    provider: str = "self_hosted"

    @property
    def type(self) -> str:
        return "final" if self.is_final else "partial"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "text": self.text,
            "confidence": round(float(self.confidence), 6),
            "is_final": self.is_final,
            "timestamps": list(self.timestamps),
            "provider": self.provider,
        }

    def to_dialog_brain_result(self):
        """Convert to dialog_brain.asr.ASRResult (lazy import keeps service standalone)."""
        from dialog_brain.asr import ASRResult

        return ASRResult(
            text=self.text,
            confidence=self.confidence,
            is_final=self.is_final,
            turn_id=self.turn_id,
            session_id=self.session_id,
            timestamps=list(self.timestamps),
            provider=self.provider,
        )
