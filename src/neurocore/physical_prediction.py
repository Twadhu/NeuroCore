"""Action-conditioned multi-timescale physical prediction circuit."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhysicalPrediction:
    entity_id: str
    context_id: str
    predicted: np.ndarray
    observed: np.ndarray
    prediction_error: float
    surprise: float
    persistent_deviation: bool
    sensor_health: np.ndarray
    sequence: int
    learning_updates: int


@dataclass
class _EquipmentState:
    fast: np.ndarray
    medium: np.ndarray
    slow: np.ndarray
    transition: np.ndarray
    previous: np.ndarray | None
    previous_action: np.ndarray | None
    residual_ema: float
    mismatch_streak: int
    sequence: int
    learning_updates: int
    sensor_health: np.ndarray


class ActionPhysicalPredictionCircuit:
    """Predict the next normalized sensory vector from state and operating action.

    This is a deterministic, small, entity-isolated research circuit. It learns
    only numerical normal transitions supplied by the application. It does not
    infer labels or authorize control.
    """

    def __init__(
        self,
        dimensions: int,
        action_dimensions: int = 2,
        *,
        fast_alpha: float = 0.35,
        medium_alpha: float = 0.08,
        slow_alpha: float = 0.01,
        residual_floor: float = 0.02,
        surprise_multiplier: float = 3.0,
        persistent_windows: int = 5,
    ) -> None:
        if not 1 <= dimensions <= 128 or not 1 <= action_dimensions <= 32:
            raise ValueError("invalid physical dimensions")
        if not 0 < fast_alpha < 1 or not 0 < medium_alpha < fast_alpha or not 0 < slow_alpha < medium_alpha:
            raise ValueError("invalid timescale rates")
        if residual_floor < 0 or surprise_multiplier <= 0 or persistent_windows < 1:
            raise ValueError("invalid prediction thresholds")
        self.dimensions = int(dimensions)
        self.action_dimensions = int(action_dimensions)
        self.fast_alpha = float(fast_alpha)
        self.medium_alpha = float(medium_alpha)
        self.slow_alpha = float(slow_alpha)
        self.residual_floor = float(residual_floor)
        self.surprise_multiplier = float(surprise_multiplier)
        self.persistent_windows = int(persistent_windows)
        self.states: dict[tuple[str, str], _EquipmentState] = {}

    def _sensory(self, values: object) -> tuple[np.ndarray, np.ndarray]:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if len(vector) != self.dimensions or not np.all(np.isfinite(vector)):
            raise ValueError("observed sensory vector has wrong shape")
        health = np.ones(self.dimensions, dtype=float)
        return vector, health

    def _action(self, values: object) -> np.ndarray:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if len(vector) != self.action_dimensions or not np.all(np.isfinite(vector)):
            raise ValueError("action/context vector has wrong shape")
        return vector

    def open(self, entity_id: str, context_id: str = "default") -> None:
        if not entity_id or not context_id:
            raise ValueError("entity and context identifiers are required")
        key = (entity_id, context_id)
        if key not in self.states:
            self.states[key] = _EquipmentState(
                fast=np.zeros(self.dimensions),
                medium=np.zeros(self.dimensions),
                slow=np.zeros(self.dimensions),
                transition=np.zeros((self.action_dimensions + self.dimensions, self.dimensions)),
                previous=None,
                previous_action=None,
                residual_ema=0.0,
                mismatch_streak=0,
                sequence=0,
                learning_updates=0,
                sensor_health=np.ones(self.dimensions),
            )

    def observe(
        self,
        entity_id: str,
        sensory: object,
        *,
        action: object | None = None,
        context_id: str = "default",
        sensor_health: object | None = None,
        learn_normal: bool = False,
    ) -> PhysicalPrediction:
        observed, default_health = self._sensory(sensory)
        action_vector = self._action(action if action is not None else np.zeros(self.action_dimensions))
        if sensor_health is None:
            health = default_health
        else:
            health = np.asarray(sensor_health, dtype=float).reshape(-1)
            if len(health) != self.dimensions or not np.all(np.isfinite(health)) or np.any((health < 0) | (health > 1)):
                raise ValueError("sensor health must contain dimensions in [0, 1]")
        self.open(entity_id, context_id)
        key = (entity_id, context_id)
        state = self.states[key]
        state.sequence += 1

        if state.previous is None:
            predicted = state.fast.copy()
            if not np.any(state.fast):
                predicted = observed.copy()
            error = 0.0
            surprise = 0.0
        else:
            features = np.concatenate((state.previous, state.previous_action))
            predicted = state.fast + features @ state.transition
            valid = health > 0
            delta = observed - predicted
            delta[~valid] = 0
            error = float(np.linalg.norm(delta))
            scale = max(float(np.linalg.norm(predicted)), self.residual_floor)
            surprise = error / scale
            state.residual_ema = 0.2 * surprise + 0.8 * state.residual_ema
            if surprise > self.surprise_multiplier:
                state.mismatch_streak += 1
            else:
                state.mismatch_streak = 0

        state.fast = self.fast_alpha * observed + (1 - self.fast_alpha) * state.fast
        state.medium = self.medium_alpha * observed + (1 - self.medium_alpha) * state.medium
        state.slow = self.slow_alpha * observed + (1 - self.slow_alpha) * state.slow
        state.sensor_health = health

        if (
            learn_normal
            and state.previous is not None
            and ("surprise" not in locals() or surprise <= self.surprise_multiplier)
        ):
            features = np.concatenate((state.previous, state.previous_action))
            target = observed
            design = features.reshape(1, -1)
            ridge = 1e-3
            update = np.linalg.solve(
                design.T @ design + ridge * np.eye(design.shape[1]),
                design.T @ target.reshape(1, -1),
            )
            state.transition += 0.1 * update
            state.learning_updates += 1

        state.previous = observed.copy()
        state.previous_action = action_vector.copy()
        return PhysicalPrediction(
            entity_id=entity_id,
            context_id=context_id,
            predicted=predicted,
            observed=observed,
            prediction_error=error,
            surprise=surprise,
            persistent_deviation=state.mismatch_streak >= self.persistent_windows,
            sensor_health=health,
            sequence=state.sequence,
            learning_updates=state.learning_updates,
        )

    def checkpoint(self, entity_id: str, context_id: str = "default") -> dict:
        self.open(entity_id, context_id)
        state = self.states[(entity_id, context_id)]
        return {
            "schema": "neurocore.physical-prediction-state",
            "version": 1,
            "entity_id": entity_id,
            "context_id": context_id,
            "dimensions": self.dimensions,
            "action_dimensions": self.action_dimensions,
            "fast_alpha": self.fast_alpha,
            "medium_alpha": self.medium_alpha,
            "slow_alpha": self.slow_alpha,
            "residual_floor": self.residual_floor,
            "surprise_multiplier": self.surprise_multiplier,
            "persistent_windows": self.persistent_windows,
            "fast": state.fast.copy(),
            "medium": state.medium.copy(),
            "slow": state.slow.copy(),
            "transition": state.transition.copy(),
            "previous": None if state.previous is None else state.previous.copy(),
            "previous_action": None if state.previous_action is None else state.previous_action.copy(),
            "residual_ema": state.residual_ema,
            "mismatch_streak": state.mismatch_streak,
            "sequence": state.sequence,
            "learning_updates": state.learning_updates,
            "sensor_health": state.sensor_health.copy(),
        }

    def restore(self, checkpoint: Mapping[str, object]) -> None:
        if checkpoint.get("schema") != "neurocore.physical-prediction-state" or checkpoint.get("version") != 1:
            raise ValueError("unsupported physical prediction checkpoint")
        entity_id = str(checkpoint["entity_id"])
        context_id = str(checkpoint["context_id"])
        state = _EquipmentState(
            fast=np.asarray(checkpoint["fast"], dtype=float),
            medium=np.asarray(checkpoint["medium"], dtype=float),
            slow=np.asarray(checkpoint["slow"], dtype=float),
            transition=np.asarray(checkpoint["transition"], dtype=float),
            previous=None if checkpoint["previous"] is None else np.asarray(checkpoint["previous"], dtype=float),
            previous_action=None if checkpoint["previous_action"] is None else np.asarray(checkpoint["previous_action"], dtype=float),
            residual_ema=float(checkpoint["residual_ema"]),
            mismatch_streak=int(checkpoint["mismatch_streak"]),
            sequence=int(checkpoint["sequence"]),
            learning_updates=int(checkpoint["learning_updates"]),
            sensor_health=np.asarray(checkpoint["sensor_health"], dtype=float),
        )
        if len(state.fast) != self.dimensions or state.transition.shape != (self.action_dimensions + self.dimensions, self.dimensions):
            raise ValueError("checkpoint dimensions do not match circuit")
        self.states[(entity_id, context_id)] = state
