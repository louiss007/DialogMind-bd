"""Text frontend: normalization guard, clause splitting, pronunciation lexicon.

IMPORTANT: GenerationResult text is already spoken-form Chinese produced by
dialog_brain.speech (amounts, dates, card tails, rates). This frontend must
NOT run number/unit text normalization (TN) again; enable_tn is rejected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

from .config import DEFAULT_PUNCT_PAUSES_MS, TextFrontendConfig
from .errors import TTSConfigError, TTSInputError

_PUNCT_CHARS = "，。！？；：、,.!?;:"
_CLAUSE_RE = re.compile(rf"[^{re.escape(_PUNCT_CHARS)}]+[{re.escape(_PUNCT_CHARS)}]*")


@dataclass
class TextUnit:
    text: str
    pause_ms: int = 0


@dataclass
class FrontendResult:
    text: str
    units: list[TextUnit] = field(default_factory=list)
    pronunciations: dict[str, str] = field(default_factory=dict)
    lexicon_hits: int = 0


class TextFrontend:
    def __init__(self, lexicon: Optional[dict[str, str]] = None, config: Optional[TextFrontendConfig] = None):
        self.config = config or TextFrontendConfig()
        if self.config.enable_tn:
            raise TTSConfigError(
                "text.enable_tn must stay disabled: GenerationResult text is already spoken-form"
            )
        self.lexicon = dict(lexicon or {})
        self._lexicon_keys = sorted(self.lexicon.keys(), key=len, reverse=True)

    def process(self, text: str, enable_tn: Optional[bool] = None) -> FrontendResult:
        if enable_tn:
            raise TTSConfigError(
                "enable_tn is not supported: facts are already spoken-form; "
                "re-running TN would corrupt amounts/dates/card tails"
            )
        if not isinstance(text, str):
            raise TTSInputError("text must be a string")
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            raise TTSInputError("empty text")
        if len(normalized) > self.config.max_text_length:
            raise TTSInputError(
                f"text too long: {len(normalized)} > {self.config.max_text_length}"
            )

        units: list[TextUnit] = []
        for match in _CLAUSE_RE.finditer(normalized):
            clause = match.group(0).strip()
            if not clause:
                continue
            pause_ms = self._pause_for(clause[-1])
            units.append(TextUnit(text=clause, pause_ms=pause_ms))
        if not units:
            units = [TextUnit(text=normalized, pause_ms=0)]

        pronunciations, hits = self._lookup_lexicon(normalized)
        return FrontendResult(
            text=normalized,
            units=units,
            pronunciations=pronunciations,
            lexicon_hits=hits,
        )

    def _pause_for(self, last_char: str) -> int:
        pauses = self.config.pause_ms_by_punct or DEFAULT_PUNCT_PAUSES_MS
        return int(pauses.get(last_char, 0))

    def _lookup_lexicon(self, text: str) -> tuple[dict[str, str], int]:
        if not self.lexicon:
            return {}, 0
        covered = [False] * len(text)
        pronunciations: dict[str, str] = {}
        hits = 0
        for word in self._lexicon_keys:
            start = 0
            while True:
                idx = text.find(word, start)
                if idx < 0:
                    break
                end = idx + len(word)
                if not any(covered[idx:end]):
                    pronunciations[word] = self.lexicon[word]
                    for k in range(idx, end):
                        covered[k] = True
                    hits += 1
                start = end
        return pronunciations, hits
