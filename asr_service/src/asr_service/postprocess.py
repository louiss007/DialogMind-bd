"""Text post-processing: normalization, optional ITN, hotword-aware cleanup."""

from __future__ import annotations

import re
from typing import Iterable, Optional

_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CN_NUM_CHARS = "零〇一二两三四五六七八九十百千万"
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def chinese_to_int(text: str) -> Optional[int]:
    """Convert simple Chinese integers like 三百 / 一千一百五十 to int."""
    if not text:
        return None
    total = 0
    section = 0
    number = 0
    seen = False
    for ch in text:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
            seen = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            seen = True
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
            else:
                if number == 0 and unit == 10 and section == 0 and total == 0:
                    number = 1
                section += number * unit
            number = 0
        else:
            return None
    if not seen:
        return None
    return total + section + number


class PostProcessor:
    def __init__(
        self,
        enable_itn: bool = False,
        enable_punctuation: bool = False,
        hotwords: Optional[Iterable[str]] = None,
    ):
        self.enable_itn = enable_itn
        self.enable_punctuation = enable_punctuation
        self.hotwords = list(hotwords or [])

    def process(self, text: str) -> str:
        result = self._normalize(text)
        if self.enable_itn:
            result = self._apply_itn(result)
        if not self.enable_punctuation:
            # Do not add punctuation; explicit switch kept for a future punctuator model.
            pass
        return result.strip()

    @staticmethod
    def _normalize(text: str) -> str:
        if not text:
            return ""
        result = text.translate(_FULLWIDTH_DIGITS)
        result = re.sub(r"\s+", " ", result)
        # remove spaces between CJK characters
        result = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", result)
        return result.strip()

    def _apply_itn(self, text: str) -> str:
        # 三百元 -> 300元 (DialogMind L1 amount regex expects Arabic digits)
        amount_re = re.compile(rf"([{_CN_NUM_CHARS}]+)(元|块)")

        def _amount_repl(match: re.Match[str]) -> str:
            value = chinese_to_int(match.group(1))
            if value is None:
                return match.group(0)
            return f"{value}{match.group(2)}"

        result = amount_re.sub(_amount_repl, text)

        # 尾号五六七八 -> 尾号5678
        tail_re = re.compile(r"(尾号)([零〇一二三四五六七八九]{4})")
        digit_map = {"零": "0", "〇": "0", "一": "1", "二": "2", "三": "3",
                     "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}

        def _tail_repl(match: re.Match[str]) -> str:
            digits = "".join(digit_map[ch] for ch in match.group(2))
            return f"{match.group(1)}{digits}"

        result = tail_re.sub(_tail_repl, result)

        # 十二月二十五号 -> 12月25号 (only when both month and day are present)
        date_re = re.compile(rf"([{_CN_NUM_CHARS}]{{1,3}})月([{_CN_NUM_CHARS}]{{1,3}})(号|日)")
        def _date_repl(match: re.Match[str]) -> str:
            month = chinese_to_int(match.group(1))
            day = chinese_to_int(match.group(2))
            if month is None or day is None:
                return match.group(0)
            return f"{month}月{day}{match.group(3)}"
        result = date_re.sub(_date_repl, result)
        return result
