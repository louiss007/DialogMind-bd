"""TTS wire-protocol chunk object."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TTSAudioChunk:
    audio: bytes = field(repr=False)
    is_final: bool
    segment_index: int
    turn_id: str
    seq: int = 0
    atomic: bool = False
    sample_rate: int = 8000
    encoding: str = "pcm_s16le"
    text: str = ""
    provider: str = "self_hosted_tts"
    timestamps: Optional[dict[str, Any]] = None

    @property
    def num_samples(self) -> int:
        return len(self.audio) // 2

    @property
    def duration_ms(self) -> float:
        if self.encoding != "pcm_s16le" or self.sample_rate <= 0:
            return 0.0
        return len(self.audio) / 2.0 / self.sample_rate * 1000.0

    def to_metadata_dict(self) -> dict[str, Any]:
        """Metadata frame sent before the binary audio frame."""
        return {
            "type": "audio",
            "turn_id": self.turn_id,
            "segment_index": self.segment_index,
            "seq": self.seq,
            "is_final": self.is_final,
            "atomic": self.atomic,
            "sample_rate": self.sample_rate,
            "encoding": self.encoding,
            "audio_bytes": len(self.audio),
            "text": self.text,
            "provider": self.provider,
            "timestamps": self.timestamps,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.to_metadata_dict()
        payload["audio_b64"] = base64.b64encode(self.audio).decode("ascii")
        return payload

    @classmethod
    def from_metadata(cls, meta: dict[str, Any], audio: bytes) -> "TTSAudioChunk":
        return cls(
            audio=audio,
            is_final=bool(meta.get("is_final", False)),
            segment_index=int(meta.get("segment_index", 0)),
            turn_id=str(meta.get("turn_id", "")),
            seq=int(meta.get("seq", 0)),
            atomic=bool(meta.get("atomic", False)),
            sample_rate=int(meta.get("sample_rate", 8000)),
            encoding=str(meta.get("encoding", "pcm_s16le")),
            text=str(meta.get("text", "")),
            provider=str(meta.get("provider", "self_hosted_tts")),
            timestamps=meta.get("timestamps"),
        )
