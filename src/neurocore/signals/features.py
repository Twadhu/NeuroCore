"""Deterministic signal features using NumPy and explicit sample times."""

from __future__ import annotations

import numpy as np


def _values(values: object) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or len(data) == 0 or not np.all(np.isfinite(data)):
        raise ValueError("values must be a non-empty finite one-dimensional sequence")
    return data


def mean(values: object) -> float:
    return float(np.mean(_values(values)))


def variance(values: object) -> float:
    return float(np.var(_values(values)))


def rms(values: object) -> float:
    data = _values(values)
    return float(np.sqrt(np.mean(data * data)))


def peak(values: object) -> float:
    return float(np.max(np.abs(_values(values))))


def moving_average(values: object, window: int) -> np.ndarray:
    data = _values(values)
    if isinstance(window, bool) or not isinstance(window, int) or not 1 <= window <= len(data):
        raise ValueError("window must be an integer in 1..len(values)")
    return np.convolve(data, np.ones(window) / window, mode="valid")


def rate_of_change(values: object, times_s: object) -> np.ndarray:
    data, times = _values(values), _values(times_s)
    if data.shape != times.shape or len(data) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing and match values")
    return np.diff(data) / np.diff(times)


def fft_features(values: object, sample_rate_hz: float) -> dict[str, object]:
    data = _values(values)
    if len(data) < 2 or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("FFT needs at least two samples and a positive sample rate")
    frequencies = np.fft.rfftfreq(len(data), 1.0 / sample_rate_hz)
    magnitudes = np.abs(np.fft.rfft(data - data.mean())) * 2.0 / len(data)
    dominant = int(np.argmax(magnitudes[1:]) + 1) if len(magnitudes) > 1 else 0
    return {"frequencies_hz": frequencies, "magnitudes": magnitudes, "dominant_frequency_hz": float(frequencies[dominant]), "dominant_magnitude": float(magnitudes[dominant])}
