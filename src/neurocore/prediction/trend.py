"""Conservative finite-horizon trend forecasts."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Forecast:
    horizon_s: float
    predicted_value: float
    threshold: float
    risk: bool
    confidence: float
    samples: int


class LinearTrend:
    """Least-squares trend with a fit-quality confidence, not a failure-date claim."""

    @staticmethod
    def forecast(times_s: object, values: object, *, horizon_s: float, threshold: float, direction: str = "above") -> Forecast:
        times, measurements = np.asarray(times_s, dtype=float), np.asarray(values, dtype=float)
        if times.ndim != 1 or times.shape != measurements.shape or len(times) < 3 or not np.all(np.isfinite(times)) or not np.all(np.isfinite(measurements)):
            raise ValueError("at least three paired finite samples are required")
        if np.any(np.diff(times) <= 0) or not isfinite(horizon_s) or horizon_s <= 0 or not isfinite(threshold):
            raise ValueError("times, horizon and threshold are invalid")
        design = np.column_stack((times - times[0], np.ones(len(times))))
        slope, intercept = np.linalg.lstsq(design, measurements, rcond=None)[0]
        fitted = design @ np.array([slope, intercept])
        residual = float(np.sum((measurements - fitted) ** 2))
        total = float(np.sum((measurements - measurements.mean()) ** 2))
        confidence = max(0.0, min(1.0, 1.0 - residual / total)) if total > 1e-12 else 0.0
        predicted = float(intercept + slope * (times[-1] - times[0] + horizon_s))
        risk = predicted >= threshold if direction == "above" else predicted <= threshold
        if direction not in ("above", "below"):
            raise ValueError("direction must be 'above' or 'below'")
        return Forecast(float(horizon_s), predicted, float(threshold), bool(risk), confidence, len(times))
