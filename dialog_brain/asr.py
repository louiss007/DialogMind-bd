"""ASR adapter contract + scripted Mock ASR (integration step 1).

Real ASR vendors / self-hosted models plug in by implementing ``ASRStream``
and emitting ``ASRResult`` objects. Only final results are handed to the
dialog brain; partial results are exposed to upstream UI/barge-in logic only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol, Sequence


@dataclass
class ASRResult:
    text: str
    confidence: float = 1.0
    is_final: bool = True
    turn_id: Optional[str] = None
    session_id: Optional[str] = None
    timestamps: Optional[list[dict[str, Any]]] = None
    provider: str = "mock"

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, float(self.confidence)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "is_final": self.is_final,
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "timestamps": self.timestamps,
            "provider": self.provider,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ASRResult":
        return cls(
            text=data["text"],
            confidence=float(data.get("confidence", 1.0)),
            is_final=bool(data.get("is_final", True)),
            turn_id=data.get("turn_id"),
            session_id=data.get("session_id"),
            timestamps=data.get("timestamps"),
            provider=data.get("provider", "mock"),
        )


class ASRStream(Protocol):
    """Streaming ASR interface. Implementations may wrap a vendor or local model."""

    def start(self, session_id: str) -> None: ...

    def push_audio(self, chunk: bytes) -> list[ASRResult]: ...

    def finish_stream(self) -> list[ASRResult]: ...

    def close(self) -> None: ...


class MockASR:
    """Scripted text-replay ASR stream for tests, demos and offline eval.

    Each ``push_audio`` call consumes one scripted event and returns it as an
    ``ASRResult`` (so a script can interleave partial and final results).
    ``from_utterances`` builds a convenient partial+final script from text.
    """

    def __init__(
        self,
        events: Iterable[ASRResult | dict[str, Any] | str],
        session_id: Optional[str] = None,
        provider: str = "mock",
    ):
        self._events: list[ASRResult] = [self._coerce(e, provider) for e in events]
        self._index = 0
        self.session_id = session_id
        self.started = False
        self.closed = False

    @classmethod
    def from_utterances(
        cls,
        utterances: Sequence[str | dict[str, Any]],
        emit_partial: bool = True,
        provider: str = "mock",
    ) -> "MockASR":
        events: list[dict[str, Any]] = []
        for idx, item in enumerate(utterances, start=1):
            if isinstance(item, str):
                data: dict[str, Any] = {"text": item}
            else:
                data = dict(item)
            text = data["text"]
            turn_id = data.get("turn_id", f"asr_t{idx}")
            confidence = data.get("confidence", 1.0)
            if emit_partial and text:
                partial_len = max(1, len(text) // 2)
                events.append(
                    {
                        "text": text[:partial_len],
                        "confidence": max(0.0, float(confidence) * 0.6),
                        "is_final": False,
                        "turn_id": turn_id,
                        "timestamps": data.get("timestamps"),
                    }
                )
            events.append(
                {
                    "text": text,
                    "confidence": confidence,
                    "is_final": True,
                    "turn_id": turn_id,
                    "timestamps": data.get("timestamps"),
                }
            )
        return cls(events, provider=provider)

    # -- ASRStream implementation ------------------------------------------

    def start(self, session_id: str) -> None:
        self.session_id = session_id
        self.started = True

    def push_audio(self, chunk: bytes) -> list[ASRResult]:
        if self._index >= len(self._events):
            return []
        result = self._events[self._index]
        self._index += 1
        if result.session_id is None:
            result.session_id = self.session_id
        return [result]

    def finish_stream(self) -> list[ASRResult]:
        # Flush any scripted events that were not triggered by audio chunks.
        remaining: list[ASRResult] = []
        while self._index < len(self._events):
            result = self._events[self._index]
            self._index += 1
            if result.session_id is None:
                result.session_id = self.session_id
            remaining.append(result)
        return remaining

    def close(self) -> None:
        self.closed = True

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _coerce(item: ASRResult | dict[str, Any] | str, provider: str) -> ASRResult:
        if isinstance(item, ASRResult):
            if item.provider == "mock" and provider != "mock":
                item.provider = provider
            return item
        if isinstance(item, str):
            return ASRResult(text=item, provider=provider)
        if isinstance(item, dict):
            result = ASRResult.from_dict(item)
            if result.provider == "mock":
                result.provider = provider
            return result
        raise TypeError(f"unsupported MockASR event: {type(item)!r}")
