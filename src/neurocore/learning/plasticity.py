"""Reward-modulated eligibility traces, generalized from NeuroSafe."""

from collections.abc import Iterable
from math import exp, isfinite


class RewardModulatedPlasticity:
    """Bounded three-factor learning with an explicit trusted-outcome gate."""

    def __init__(self, channels: Iterable[str], *, learning_rate: float = 0.025, trace_time_constant_s: float = 0.75, minimum_weight: float = 0.75, maximum_weight: float = 1.25) -> None:
        names = tuple(dict.fromkeys(str(channel) for channel in channels))
        if not names or any(not name for name in names):
            raise ValueError("channels must contain at least one non-empty name")
        if not isfinite(learning_rate) or not 0 < learning_rate <= 0.1:
            raise ValueError("learning_rate must be finite and in (0, 0.1]")
        if not isfinite(trace_time_constant_s) or trace_time_constant_s <= 0:
            raise ValueError("trace_time_constant_s must be finite and positive")
        if not 0 < minimum_weight < 1 < maximum_weight:
            raise ValueError("weight bounds must satisfy 0 < minimum < 1 < maximum")
        self.channels = names
        self.learning_rate = float(learning_rate)
        self.trace_time_constant_s = float(trace_time_constant_s)
        self.minimum_weight = float(minimum_weight)
        self.maximum_weight = float(maximum_weight)
        self.weights = dict.fromkeys(names, 1.0)
        self.eligibility = dict.fromkeys(names, 0.0)
        self.last_time: float | None = None
        self.last_reward: float | None = None
        self.update_count = 0

    def _advance_time(self, now: float) -> None:
        if isinstance(now, bool) or not isfinite(now):
            raise ValueError("plasticity time must be finite")
        if self.last_time is not None:
            if now < self.last_time:
                raise ValueError("plasticity time cannot move backwards")
            decay = exp(-(now - self.last_time) / self.trace_time_constant_s)
            for name in self.channels:
                self.eligibility[name] *= decay
        self.last_time = float(now)

    def record(self, fired_channels: Iterable[str], now: float) -> None:
        fired = tuple(dict.fromkeys(str(name) for name in fired_channels))
        unknown = set(fired) - set(self.channels)
        if unknown:
            raise ValueError(f"unknown channels: {', '.join(sorted(unknown))}")
        self._advance_time(now)
        for name in fired:
            self.eligibility[name] = min(1.0, self.eligibility[name] + 0.65)

    def apply_reward(self, reward: float, now: float, *, trusted: bool) -> dict[str, object]:
        if not isinstance(trusted, bool):
            raise TypeError("trusted must be a boolean")
        if not trusted:
            self.clear_eligibility()
            return self.diagnostics()
        if isinstance(reward, bool) or not isfinite(reward) or not -1 <= reward <= 1:
            raise ValueError("reward must be finite and in [-1, 1]")
        self._advance_time(now)
        for name in self.channels:
            trace = self.eligibility[name]
            if trace <= 1e-12:
                continue
            previous = self.weights[name]
            self.weights[name] = min(self.maximum_weight, max(self.minimum_weight, previous + self.learning_rate * reward * trace))
            self.update_count += abs(self.weights[name] - previous) > 1e-12
            self.eligibility[name] = 0.0
        self.last_reward = float(reward)
        return self.diagnostics()

    def weighted_score(self, channel: str, score: float) -> float:
        if channel not in self.weights:
            raise KeyError(f"unknown channel: {channel}")
        if not isfinite(score) or score < 0:
            raise ValueError("score must be finite and non-negative")
        return float(score) * self.weights[channel]

    def clear_eligibility(self) -> None:
        for name in self.channels:
            self.eligibility[name] = 0.0
        self.last_time = None

    def diagnostics(self) -> dict[str, object]:
        return {"weights": dict(self.weights), "eligibility": dict(self.eligibility), "last_reward": self.last_reward, "update_count": self.update_count, "weight_bounds": [self.minimum_weight, self.maximum_weight]}
