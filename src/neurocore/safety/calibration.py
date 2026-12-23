"""Temperature scaling adapted from NeuroSafe; it cannot change the leading label."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, isfinite, log


def _scaled(row: Sequence[float], temperature: float) -> list[float]:
    logits = [log(max(value, 1e-12)) / temperature for value in row]
    peak = max(logits)
    weights = [exp(value - peak) for value in logits]
    total = sum(weights)
    return [value / total for value in weights]


@dataclass(frozen=True)
class TemperatureCalibrator:
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not isfinite(self.temperature) or not 0.25 <= self.temperature <= 5.0:
            raise ValueError("temperature must be in [0.25, 5]")

    @classmethod
    def fit(cls, rows: Sequence[Sequence[float]], labels: Sequence[int]) -> TemperatureCalibrator:
        if not rows or len(rows) != len(labels):
            raise ValueError("rows and labels must be non-empty and paired")
        width = len(rows[0])
        if width < 2:
            raise ValueError("at least two classes are required")

        def loss(temperature: float) -> float:
            total = 0.0
            for row, label in zip(rows, labels, strict=True):
                if len(row) != width or not 0 <= int(label) < width or any(not isfinite(value) or value < 0 for value in row):
                    raise ValueError("invalid probability row or label")
                total -= log(max(_scaled(row, temperature)[int(label)], 1e-12))
            return total / len(rows)

        low, high = 0.25, 5.0
        best = 1.0
        for _ in range(4):
            grid = [low + (high - low) * step / 20 for step in range(21)]
            best = min(grid, key=loss)
            width_step = (high - low) / 20
            low, high = max(0.25, best - width_step), min(5.0, best + width_step)
        return cls(float(best))

    def apply(self, probabilities: dict[str, float]) -> dict[str, float]:
        values = list(probabilities.values())
        if not values or any(not isfinite(value) or value < 0 for value in values) or abs(sum(values) - 1) > 1e-6:
            return dict(probabilities)
        return dict(zip(probabilities, _scaled(values, self.temperature), strict=True))
