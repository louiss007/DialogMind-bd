"""Chinese spoken-form rendering (self-owned read-rules module).

Never rely on TTS vendor text normalization for money / rates / dates:
元-角-分 three-part form, '整' for whole amounts, explicit '零', rates in
万分之, dates as 月/号, card tails digit-by-digit.
"""

from __future__ import annotations

from decimal import Decimal
import re

DIGITS = "零一二三四五六七八九"


def _four_to_chinese(g: int) -> str:
    """0 < g < 10000."""
    s = f"{g:04d}"
    units = ["千", "百", "十", ""]
    out: list[str] = []
    started = False
    pending_zero = False
    for ch, unit in zip(s, units):
        d = int(ch)
        if d == 0:
            if started:
                pending_zero = True
        else:
            if pending_zero:
                out.append("零")
                pending_zero = False
            out.append(DIGITS[d] + unit)
            started = True
    return "".join(out)


def int_to_chinese(n: int) -> str:
    if n < 0:
        raise ValueError("negative integer not supported")
    if n == 0:
        return "零"
    groups: list[int] = []
    while n > 0:
        groups.append(n % 10000)
        n //= 10000
    big_units = ["", "万", "亿", "万亿"]
    parts: list[str] = []
    need_zero = False
    for idx in range(len(groups) - 1, -1, -1):
        g = groups[idx]
        if g == 0:
            need_zero = True
            continue
        if parts and (need_zero or g < 1000):
            parts.append("零")
        parts.append(_four_to_chinese(g) + big_units[idx])
        need_zero = False
    out = "".join(parts)
    # 12 -> 十二 (not 一十二); 110 -> 一百一十 stays intact
    if out.startswith("一十"):
        out = out[1:]
    return out


def amount_fen_to_speech(fen: int) -> str:
    """115000 -> 一千一百五十元整; 115050 -> 一千一百五十元五角; 115005 -> 一千一百五十元零五分."""
    if fen < 0:
        return "负" + amount_fen_to_speech(-fen)
    yuan, rem = divmod(int(fen), 100)
    jiao, cent = divmod(rem, 10)
    if rem == 0:
        return f"{int_to_chinese(yuan)}元整"
    parts: list[str] = []
    if yuan > 0:
        parts.append(f"{int_to_chinese(yuan)}元")
    if jiao > 0:
        parts.append(f"{DIGITS[jiao]}角")
    elif yuan > 0 and cent > 0:
        parts.append("零")
    if cent > 0:
        parts.append(f"{DIGITS[cent]}分")
    return "".join(parts)


def rate_bps_to_speech(bps: int | float | Decimal) -> str:
    """Annual rate in basis points -> spoken Chinese. 5 -> 万分之五."""
    d = Decimal(str(bps))
    if d < 0:
        return "负" + rate_bps_to_speech(-d)
    whole = int(d)
    frac = d - whole
    text = "万分之" + int_to_chinese(whole)
    if frac > 0:
        frac_str = format(frac.normalize(), "f").split(".", 1)[1]
        text += "点" + "".join(DIGITS[int(c)] for c in frac_str)
    return text


def _parse_month_day(value: str | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]), int(value[1])
    if isinstance(value, str):
        m = re.fullmatch(r"(?:\d{4}-)?(\d{1,2})-(\d{1,2})", value.strip())
        if m:
            return int(m.group(1)), int(m.group(2))
    raise ValueError(f"unsupported date format: {value!r}")


def date_to_speech(value: str | tuple[int, int]) -> str:
    """(12, 25) or '2025-12-25' -> 十二月二十五号."""
    month, day = _parse_month_day(value)
    return f"{int_to_chinese(month)}月{int_to_chinese(day)}号"


def tail_spoken(digits: str) -> str:
    """'5678' -> 五六七八 (digit-by-digit)."""
    return "".join(DIGITS[int(c)] for c in digits if c.isdigit())
