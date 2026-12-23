"""Missing, invalid, stale and low-quality signal checks."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Quality:
    usable: bool
    reasons: tuple[str, ...]


def assess_quality(value: float | None, timestamp_s: float | None, now_s: float, *, max_age_s: float, quality: float = 1.0, minimum_quality: float = 0.5) -> Quality:
    reasons: list[str] = []
    if value is None or not isfinite(value):
        reasons.append("missing_or_invalid_value")
    if timestamp_s is None or not isfinite(timestamp_s) or not isfinite(now_s):
        reasons.append("missing_or_invalid_timestamp")
    else:
        age = now_s - timestamp_s
        if age > max_age_s:
            reasons.append("stale_signal")
        if age < -0.05:
            reasons.append("timestamp_in_future")
    if not isfinite(quality) or not 0 <= quality <= 1:
        reasons.append("invalid_quality")
    elif quality < minimum_quality:
        reasons.append("low_quality")
    if not isfinite(max_age_s) or max_age_s <= 0 or not 0 <= minimum_quality <= 1:
        raise ValueError("invalid quality configuration")
    return Quality(not reasons, tuple(reasons))
