import numpy as np
import pytest

from neurocore.prediction import LinearTrend
from neurocore.signals import (
    assess_quality,
    fft_features,
    mean,
    moving_average,
    peak,
    rate_of_change,
    rms,
    variance,
)


def test_signal_features():
    values = [1.0, -1.0, 1.0, -1.0]
    assert rms(values) == pytest.approx(1.0)
    assert mean(values) == 0 and variance(values) == 1 and peak(values) == 1
    assert moving_average(values, 2).tolist() == [0.0, 0.0, 0.0]
    assert np.allclose(rate_of_change([1, 3, 6], [0, 1, 2]), [2, 3])
    spectrum = fft_features(np.sin(2 * np.pi * 5 * np.arange(100) / 100), 100)
    assert spectrum["dominant_frequency_hz"] == pytest.approx(5.0)


def test_quality_and_trend_uncertainty():
    assert assess_quality(1.0, 1.0, 1.1, max_age_s=0.2).usable
    assert "stale_signal" in assess_quality(1.0, 0.0, 1.0, max_age_s=0.2).reasons
    assert not assess_quality(None, 1.0, 1.0, max_age_s=0.2).usable
    forecast = LinearTrend.forecast([0, 1, 2, 3], [10, 20, 30, 40], horizon_s=2, threshold=55)
    assert forecast.risk and forecast.predicted_value == pytest.approx(60)
    assert forecast.confidence == pytest.approx(1.0)
    with pytest.raises(ValueError):
        LinearTrend.forecast([0, 1], [1, 2], horizon_s=1, threshold=3)
