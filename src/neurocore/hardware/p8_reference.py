"""Scalar P7/P8 numerical references for portable embedded equivalence tests.

The float64 implementation deliberately avoids NumPy vector arithmetic in the
step path so its operation order matches the C99 reference. Float32 uses explicit
single-precision state. Q16.16 uses signed 32-bit state, signed 64-bit MACs,
round-to-nearest with ties away from zero, and saturation on every stored value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

Q_ONE = 1 << 16
Q_MIN = -(1 << 31)
Q_MAX = (1 << 31) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


@dataclass(frozen=True)
class PortableP8Step:
    physical_predicted: np.ndarray
    auxiliary_predicted: np.ndarray
    evidence: float
    alarm: bool
    learning_authorized: bool
    update_applied: bool
    warmup: bool
    saturations: int = 0
    int64_overflows: int = 0
    decision_ambiguous: bool = False


class PortableP8Reference:
    """Two-channel P7 predictor plus static P8 monitor.

    ``decision_margin=0`` preserves P8 behavior. A positive opt-in margin shifts
    the alarm/event boundaries and blocks learning within one margin of either
    shifted boundary. This explicitly abstains on ambiguous numerical decisions;
    it is not a worst-case cross-precision equivalence proof. P8.2 callers may
    instead supply one authoritative Q16 step so only arithmetic is replicated.
    """

    feature_dimensions = 15
    dimensions = 2
    action_dimensions = 2
    action_taps = 3

    def __init__(
        self,
        weights: object,
        residual_variance: object,
        monitor_scale: object,
        interval_quantile: object,
        threshold: float,
        *,
        physical_weight: float = 0.25,
        float32: bool = False,
        shared_weights: object | None = None,
        decision_margin: float = 0.0,
    ) -> None:
        if decision_margin < 0:
            raise ValueError("decision_margin must be nonnegative")
        self.dtype = np.float32 if float32 else np.float64
        self.decision_margin = self._x(decision_margin)
        self.weights = np.asarray(weights, dtype=self.dtype).reshape(15, 2).copy()
        self.shared_weights = (
            np.zeros((15, 2), dtype=self.dtype)
            if shared_weights is None
            else np.asarray(shared_weights, dtype=self.dtype).reshape(15, 2).copy()
        )
        self.residual_variance = np.asarray(residual_variance, dtype=self.dtype).reshape(2).copy()
        self.monitor_scale = np.asarray(monitor_scale, dtype=self.dtype).reshape(2).copy()
        self.interval_quantile = np.asarray(interval_quantile, dtype=self.dtype).reshape(2).copy()
        self.threshold = self._x(threshold)
        self.physical_weight = self._x(physical_weight)
        self.fast = np.zeros(2, dtype=self.dtype)
        self.medium = np.zeros(2, dtype=self.dtype)
        self.slow = np.zeros(2, dtype=self.dtype)
        self.actions = np.zeros((3, 2), dtype=self.dtype)
        self.monitor_previous = np.zeros(2, dtype=self.dtype)
        self.dropout_streak = np.zeros(2, dtype=np.int64)
        self.initialized = False
        self.learning_updates = 0

    def _x(self, value: object) -> Any:
        return self.dtype(value)

    @classmethod
    def from_event_memory(cls, core, entity_id: str, context_id: str, session_id: str, monitor, **kwargs):
        """Copy a pre-fitted P7 adapter and static monitor into scalar state."""

        core.open(entity_id, context_id, session_id)
        adapter = core.adapters[(entity_id, context_id)]
        scale, _ = monitor._scale_for(entity_id)  # Explicit reference extraction, no scoring.
        reference = cls(
            core.shared_weights + adapter.weights,
            adapter.residual_variance,
            scale,
            monitor.interval_quantile,
            monitor.threshold,
            physical_weight=monitor.physical_weight,
            shared_weights=core.shared_weights,
            **kwargs,
        )
        reference.learning_updates = adapter.learning_updates
        return reference

    def observe(
        self,
        observed: object,
        action: object,
        health: object,
        *,
        learn: bool = False,
        authoritative_step: PortableP8Step | None = None,
    ) -> PortableP8Step:
        obs = np.asarray(observed, dtype=self.dtype).reshape(2)
        act = np.asarray(action, dtype=self.dtype).reshape(2)
        health_array = np.asarray(health, dtype=self.dtype).reshape(2)
        if not self.initialized:
            predicted = obs.copy()
            auxiliary = obs.copy()
            self.fast = obs.copy()
            self.medium = obs.copy()
            self.slow = obs.copy()
            self.monitor_previous = obs.copy()
            self.dropout_streak = np.asarray(health_array <= 0, dtype=np.int64)
            self.initialized = True
            warmup = True
            evidence = self._x(0)
            alarm = authorized = updated = ambiguous = False
        else:
            features = np.concatenate((
                np.ones(1, dtype=self.dtype), self.fast, self.medium, self.slow,
                np.asarray([self._x(math.tanh(float(value))) for value in self.fast], dtype=self.dtype),
                self.actions.reshape(-1),
            ))
            predicted = np.zeros(2, dtype=self.dtype)
            for channel in range(2):
                accumulator = self._x(0)
                for index in range(15):
                    accumulator = self._x(accumulator + self._x(features[index] * self.weights[index, channel]))
                predicted[channel] = accumulator
            current_dropout = self.dropout_streak + np.asarray(health_array <= 0, dtype=np.int64)
            predicted_variance = np.maximum(
                self.residual_variance * (self._x(1) + self._x(0.25) * current_dropout),
                self._x(1e-4),
            )
            residual = obs - predicted
            healthy = health_array > 0
            weighted = residual * health_array
            if np.any(healthy):
                standardized = weighted[healthy] / np.sqrt(predicted_variance[healthy])
                surprise = self._x(math.sqrt(float(np.mean(standardized**2))))
            else:
                surprise = self._x(0)
            persistence = self.monitor_previous.copy()
            auxiliary = self.physical_weight * predicted + (self._x(1) - self.physical_weight) * persistence
            interval_scale = self.monitor_scale * (self._x(1) + self._x(0.25) * current_dropout)
            auxiliary_residual = (obs - auxiliary) * health_array
            evidence = self._x(0)
            if np.any(healthy):
                z = auxiliary_residual[healthy] / interval_scale[healthy]
                evidence = self._x(math.sqrt(float(np.mean(z**2))))
            alarm_boundary = self.threshold + self.decision_margin
            event_boundary = self._x(1) + self.decision_margin
            ambiguous = bool(
                learn
                and self.decision_margin > 0
                and np.any(healthy)
                and (
                    abs(evidence - alarm_boundary) <= self.decision_margin
                    or (
                        self.learning_updates >= 8
                        and abs(surprise - event_boundary) <= self.decision_margin
                    )
                )
            )
            alarm = bool(np.any(healthy) and evidence > alarm_boundary)
            authorized = bool(learn and np.any(healthy) and not alarm and not ambiguous)
            if authoritative_step is not None:
                # P8.2 single-source integer gate: only arithmetic is replicated;
                # all learning-relevant decisions come from one Q16 authority.
                alarm = authoritative_step.alarm
                authorized = authoritative_step.learning_authorized
                ambiguous = authoritative_step.decision_ambiguous
            if authorized:
                rate = self._x(0.03) * health_array
                self.residual_variance = np.maximum(
                    (self._x(1) - rate) * self.residual_variance
                    + rate * np.maximum(residual**2, self._x(1e-4)),
                    self._x(1e-4),
                )
            updated = (
                authoritative_step.update_applied
                if authoritative_step is not None
                else bool(authorized and (surprise > event_boundary or self.learning_updates < 8))
            )
            if updated:
                denominator = self._x(1e-4)
                for value in features:
                    denominator = self._x(denominator + self._x(value * value))
                for index in range(15):
                    for channel in range(2):
                        adapter_weight = self._x(self.weights[index, channel] - self.shared_weights[index, channel])
                        self.weights[index, channel] = self._x(
                            self._x(adapter_weight * self._x(1 - 1e-5))
                            + self._x(self._x(0.2) * features[index] * weighted[channel] / denominator)
                        )
                for channel in range(2):
                    squared = self._x(0)
                    for index in range(15):
                        squared = self._x(squared + self._x(self.weights[index, channel] ** 2))
                    norm = self._x(math.sqrt(float(squared)))
                    scale = max(self._x(1), self._x(norm / self._x(25)))
                    for index in range(15):
                        self.weights[index, channel] = self._x(
                            self.shared_weights[index, channel] + self._x(self.weights[index, channel] / scale)
                        )
                self.learning_updates += 1
            filled = health_array * obs + (self._x(1) - health_array) * predicted
            self.fast = self._x(0.35) * filled + self._x(0.65) * self.fast
            self.medium = self._x(0.08) * filled + self._x(0.92) * self.medium
            self.slow = self._x(0.01) * filled + self._x(0.99) * self.slow
            self.monitor_previous = health_array * obs + (self._x(1) - health_array) * auxiliary
            self.dropout_streak = np.where(healthy, 0, self.dropout_streak + 1)
            warmup = False
        self.actions[1:] = self.actions[:-1]
        self.actions[0] = act
        return PortableP8Step(
            predicted.copy(), auxiliary.copy(), float(evidence), alarm, authorized, updated, warmup,
            decision_ambiguous=ambiguous,
        )


class Q16P8Reference:
    """Saturating Q16.16 counterpart with quantized NLMS adaptation."""

    def __init__(
        self,
        weights: object,
        residual_variance: object,
        monitor_scale: object,
        interval_quantile: object,
        threshold: float,
        *,
        physical_weight: float = 0.25,
        shared_weights: object | None = None,
        decision_margin: float = 0.0,
    ) -> None:
        if decision_margin < 0:
            raise ValueError("decision_margin must be nonnegative")
        self.saturations = 0
        self.int64_overflows = 0
        self.weights = np.asarray([[self.q(value) for value in row] for row in np.asarray(weights).reshape(15, 2)], dtype=np.int32)
        shared = np.zeros((15, 2)) if shared_weights is None else np.asarray(shared_weights).reshape(15, 2)
        self.shared_weights = np.asarray([[self.q(value) for value in row] for row in shared], dtype=np.int32)
        self.residual_variance = np.asarray([self.q(value) for value in np.asarray(residual_variance).reshape(2)], dtype=np.int32)
        self.monitor_scale = np.asarray([self.q(value) for value in np.asarray(monitor_scale).reshape(2)], dtype=np.int32)
        self.interval_quantile = np.asarray([self.q(value) for value in np.asarray(interval_quantile).reshape(2)], dtype=np.int32)
        self.threshold = self.q(threshold)
        self.decision_margin = self.q(decision_margin)
        self.physical_weight = self.q(physical_weight)
        self.fast = np.zeros(2, dtype=np.int32)
        self.medium = np.zeros(2, dtype=np.int32)
        self.slow = np.zeros(2, dtype=np.int32)
        self.actions = np.zeros((3, 2), dtype=np.int32)
        self.monitor_previous = np.zeros(2, dtype=np.int32)
        self.dropout_streak = np.zeros(2, dtype=np.int64)
        self.initialized = False
        self.learning_updates = 0

    def q(self, value: object) -> int:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("non-finite fixed-point input")
        rounded = math.floor(numeric * Q_ONE + 0.5) if numeric >= 0 else math.ceil(numeric * Q_ONE - 0.5)
        if rounded > Q_MAX or rounded < Q_MIN:
            self.saturations += 1
        return max(Q_MIN, min(Q_MAX, rounded))

    def sat(self, value: int) -> int:
        if value > Q_MAX or value < Q_MIN:
            self.saturations += 1
        return max(Q_MIN, min(Q_MAX, int(value)))

    def i64(self, value: int) -> int:
        if value > I64_MAX or value < I64_MIN:
            self.int64_overflows += 1
            return I64_MAX if value > 0 else I64_MIN
        return value

    @staticmethod
    def shift_round(value: int, bits: int = 16) -> int:
        half = 1 << (bits - 1)
        return (value + half) >> bits if value >= 0 else -((-value + half) >> bits)

    def mul(self, left: int, right: int) -> int:
        return self.sat(self.shift_round(self.i64(int(left) * int(right))))

    def dot(self, features: np.ndarray, channel: int) -> int:
        accumulator = 0
        for index in range(15):
            product = self.i64(int(features[index]) * int(self.weights[index, channel]))
            accumulator = self.i64(accumulator + product)
        return self.sat(self.shift_round(accumulator))

    def div(self, numerator: int, denominator: int) -> int:
        numerator = int(numerator)
        denominator = int(denominator)
        if denominator == 0:
            self.int64_overflows += 1
            return self.sat(Q_MAX if numerator >= 0 else Q_MIN)
        scaled = self.i64(int(numerator) * Q_ONE)
        quotient = abs(scaled) // abs(denominator)
        remainder = abs(scaled) % abs(denominator)
        if 2 * remainder >= abs(denominator):
            quotient += 1
        if (scaled < 0) != (denominator < 0):
            quotient = -quotient
        return self.sat(quotient)

    @staticmethod
    def from_float(value: int) -> float:
        return value / Q_ONE

    def observe(self, observed: object, action: object, health: object, *, learn: bool = False) -> PortableP8Step:
        obs = np.asarray([self.q(value) for value in np.asarray(observed).reshape(2)], dtype=np.int32)
        act = np.asarray([self.q(value) for value in np.asarray(action).reshape(2)], dtype=np.int32)
        health_array = np.asarray([self.q(value) for value in np.asarray(health).reshape(2)], dtype=np.int32)
        if not self.initialized:
            predicted = obs.copy()
            auxiliary = obs.copy()
            self.fast = obs.copy()
            self.medium = obs.copy()
            self.slow = obs.copy()
            self.monitor_previous = obs.copy()
            self.dropout_streak = np.asarray(health_array <= 0, dtype=np.int64)
            self.initialized = True
            self.actions[1:] = self.actions[:-1]
            self.actions[0] = act
            return PortableP8Step(
                obs.astype(float) / Q_ONE, auxiliary.astype(float) / Q_ONE,
                0.0, False, False, False, True, self.saturations, self.int64_overflows,
            )
        features = np.concatenate((
            np.asarray([Q_ONE], dtype=np.int32), self.fast, self.medium, self.slow,
            np.asarray([self.q(math.tanh(value / Q_ONE)) for value in self.fast], dtype=np.int32),
            self.actions.reshape(-1),
        ))
        predicted = np.asarray([self.dot(features, channel) for channel in range(2)], dtype=np.int32)
        current_dropout = self.dropout_streak + np.asarray(health_array <= 0, dtype=np.int64)
        predicted_variance = np.asarray([
            max(self.q(1e-4), self.mul(
                self.residual_variance[channel], Q_ONE + self.q(0.25 * current_dropout[channel])
            ))
            for channel in range(2)
        ], dtype=np.int32)
        residual = np.asarray([self.sat(int(obs[c]) - int(predicted[c])) for c in range(2)], dtype=np.int32)
        healthy = health_array > 0
        weighted = self.mul_vector(residual, health_array)
        surprise = 0.0
        if np.any(healthy):
            z = [self.div(weighted[c], self.q(math.sqrt(predicted_variance[c] / Q_ONE))) for c in range(2) if healthy[c]]
            surprise = math.sqrt(sum((value / Q_ONE) ** 2 for value in z) / len(z))
        auxiliary = np.asarray([
            self.sat(self.mul(self.physical_weight, predicted[c]) + self.mul(Q_ONE - self.physical_weight, self.monitor_previous[c]))
            for c in range(2)
        ], dtype=np.int32)
        interval_scale = np.asarray([
            self.sat(int(self.monitor_scale[c]) + self.mul(self.monitor_scale[c], self.q(0.25 * current_dropout[c])))
            for c in range(2)
        ], dtype=np.int32)
        auxiliary_residual = self.mul_vector(np.asarray([self.sat(int(obs[c]) - int(auxiliary[c])) for c in range(2)], dtype=np.int32), health_array)
        z_values = [self.div(auxiliary_residual[c], interval_scale[c]) for c in range(2) if healthy[c]]
        evidence = math.sqrt(sum((value / Q_ONE) ** 2 for value in z_values) / len(z_values)) if z_values else 0.0
        alarm_boundary = self.threshold + self.decision_margin
        event_boundary = Q_ONE + self.decision_margin
        ambiguous = bool(
            learn
            and self.decision_margin > 0
            and np.any(healthy)
            and (
                abs(evidence - alarm_boundary / Q_ONE) <= self.decision_margin / Q_ONE
                or (
                    self.learning_updates >= 8
                    and abs(surprise - event_boundary / Q_ONE) <= self.decision_margin / Q_ONE
                )
            )
        )
        alarm = bool(z_values and evidence > alarm_boundary / Q_ONE)
        authorized = bool(learn and np.any(healthy) and not alarm and not ambiguous)
        if authorized:
            for channel in range(2):
                rate = self.mul(self.q(0.03), int(health_array[channel]))
                squared = max(self.mul(residual[channel], residual[channel]), self.q(1e-4))
                self.residual_variance[channel] = max(self.q(1e-4), self.sat(
                    self.mul(Q_ONE - rate, self.residual_variance[channel]) + self.mul(rate, squared)
                ))
        updated = bool(authorized and (surprise > event_boundary / Q_ONE or self.learning_updates < 8))
        if updated:
            denominator = self.q(1e-4)
            for value in features:
                denominator = self.sat(denominator + self.mul(value, value))
            for index in range(15):
                for channel in range(2):
                    adapter_weight = self.sat(int(self.weights[index, channel]) - int(self.shared_weights[index, channel]))
                    leaked = self.mul(adapter_weight, self.q(1 - 1e-5))
                    scaled_feature = self.mul(self.q(0.2), features[index])
                    delta = self.div(self.mul(scaled_feature, weighted[channel]), denominator)
                    self.weights[index, channel] = self.sat(int(leaked) + delta)
            for channel in range(2):
                squared = sum(int(self.weights[index, channel]) ** 2 for index in range(15))
                norm = math.isqrt(self.i64(squared))
                scale = max(Q_ONE, self.shift_round(norm * self.q(1 / 25)))
                for index in range(15):
                    self.weights[index, channel] = self.sat(
                        int(self.shared_weights[index, channel])
                        + self.div(self.weights[index, channel], scale)
                    )
            self.learning_updates += 1
        filled = self.add_vector(self.mul_vector(health_array, obs), self.mul_vector(Q_ONE - health_array, predicted))
        self.fast = self.add_vector(self.mul_vector(self.q(0.35), filled), self.mul_vector(self.q(0.65), self.fast))
        self.medium = self.add_vector(self.mul_vector(self.q(0.08), filled), self.mul_vector(self.q(0.92), self.medium))
        self.slow = self.add_vector(self.mul_vector(self.q(0.01), filled), self.mul_vector(self.q(0.99), self.slow))
        self.monitor_previous = self.add_vector(self.mul_vector(health_array, obs), self.mul_vector(Q_ONE - health_array, auxiliary))
        self.dropout_streak = np.where(healthy, 0, self.dropout_streak + 1)
        self.actions[1:] = self.actions[:-1]
        self.actions[0] = act
        return PortableP8Step(
            predicted.astype(float) / Q_ONE, auxiliary.astype(float) / Q_ONE,
            evidence, alarm, authorized, updated, False, self.saturations, self.int64_overflows,
            decision_ambiguous=ambiguous,
        )

    def mul_vector(self, left: Any, right: Any) -> np.ndarray:
        left_array = np.broadcast_to(np.asarray(left, dtype=np.int64), (2,))
        right_array = np.broadcast_to(np.asarray(right, dtype=np.int64), (2,))
        return np.asarray([self.mul(int(left_array[c]), int(right_array[c])) for c in range(2)], dtype=np.int32)

    def add_vector(self, left: Any, right: Any) -> np.ndarray:
        left_array = np.broadcast_to(np.asarray(left, dtype=np.int64), (2,))
        right_array = np.broadcast_to(np.asarray(right, dtype=np.int64), (2,))
        return np.asarray([
            self.sat(int(left_array[c]) + int(right_array[c])) for c in range(2)
        ], dtype=np.int32)
