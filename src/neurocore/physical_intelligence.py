"""Compact event-gated physical prediction with explicit transfer semantics.

The circuit is a research predictor, not a controller or a fault-diagnosis
authority. It uses a shared linear readout, entity/context residual adapters,
session-local multi-timescale state, delayed action taps, and health-masked
NLMS updates. All arrays use NumPy and all scheduling is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EventPrediction:
    """One chronological prediction and its pre-update diagnostics."""

    entity_id: str
    context_id: str
    session_id: str
    predicted: np.ndarray
    observed: np.ndarray
    predicted_std: np.ndarray
    prediction_error: float
    surprise: float
    persistent_deviation: bool
    sensor_health: np.ndarray
    sequence: int
    learning_updates: int
    update_applied: bool
    warmup: bool
    timestamp: float | None
    event_id: str | None


@dataclass
class _AdapterState:
    weights: np.ndarray
    residual_variance: np.ndarray
    mismatch_streak: int = 0
    learning_updates: int = 0
    learning_events: int = 0


@dataclass
class _SessionState:
    fast: np.ndarray
    medium: np.ndarray
    slow: np.ndarray
    actions: np.ndarray
    dropout_streak: np.ndarray
    sequence: int = 0
    initialized: bool = False
    last_timestamp: float | None = None


class EventPredictiveMemory:
    """Predict normalized observations from state and delayed actions.

    ``action`` supplied at step *t* is available to predictions at later steps,
    never to the prediction for step *t* itself. ``session_id`` resets only
    transient state. Learned adapters are keyed by ``(entity_id, context_id)``;
    the shared readout is retained for every entity, context, and session.

    Health is an external contract input in ``[0, 1]``. Zero-health samples do
    not update weights or residual variance and are replaced by predictions for
    transient-state propagation. The circuit does not infer sensor health.
    """

    schema = "neurocore.event-predictive-memory"
    version = 1

    def __init__(
        self,
        dimensions: int,
        action_dimensions: int = 2,
        *,
        action_taps: int = 2,
        fast_alpha: float = 0.35,
        medium_alpha: float = 0.08,
        slow_alpha: float = 0.01,
        learning_rate: float = 0.2,
        leakage: float = 1e-5,
        event_threshold: float = 1.0,
        surprise_threshold: float = 3.0,
        persistent_windows: int = 5,
        variance_rate: float = 0.03,
        variance_floor: float = 1e-4,
        dropout_uncertainty_growth: float = 0.25,
        max_weight_norm: float = 25.0,
    ) -> None:
        if not 1 <= dimensions <= 128 or not 0 <= action_dimensions <= 32:
            raise ValueError("invalid physical dimensions")
        if not 1 <= action_taps <= 16:
            raise ValueError("action_taps must be in [1, 16]")
        if not 0 < slow_alpha < medium_alpha < fast_alpha < 1:
            raise ValueError("timescale rates must satisfy slow < medium < fast < 1")
        if not 0 < learning_rate <= 2 or not 0 <= leakage < 1:
            raise ValueError("invalid learning rate or leakage")
        if event_threshold < 0 or surprise_threshold <= 0 or persistent_windows < 1:
            raise ValueError("invalid event or surprise threshold")
        if not 0 < variance_rate <= 1 or variance_floor <= 0:
            raise ValueError("invalid variance configuration")
        if dropout_uncertainty_growth < 0 or max_weight_norm <= 0:
            raise ValueError("invalid uncertainty or weight bound")
        self.dimensions = int(dimensions)
        self.action_dimensions = int(action_dimensions)
        self.action_taps = int(action_taps)
        self.fast_alpha = float(fast_alpha)
        self.medium_alpha = float(medium_alpha)
        self.slow_alpha = float(slow_alpha)
        self.learning_rate = float(learning_rate)
        self.leakage = float(leakage)
        self.event_threshold = float(event_threshold)
        self.surprise_threshold = float(surprise_threshold)
        self.persistent_windows = int(persistent_windows)
        self.variance_rate = float(variance_rate)
        self.variance_floor = float(variance_floor)
        self.dropout_uncertainty_growth = float(dropout_uncertainty_growth)
        self.max_weight_norm = float(max_weight_norm)
        self.feature_dimensions = 1 + 4 * self.dimensions + self.action_taps * self.action_dimensions
        self.shared_weights = np.zeros((self.feature_dimensions, self.dimensions), dtype=float)
        self.shared_variance = np.full(self.dimensions, self.variance_floor, dtype=float)
        self.shared_updates = 0
        self.adapters: dict[tuple[str, str], _AdapterState] = {}
        self.sessions: dict[tuple[str, str, str], _SessionState] = {}

    def _vector(self, values: object, size: int, name: str) -> np.ndarray:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if len(vector) != size or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} has wrong shape or non-finite values")
        return vector

    def _health(self, values: object | None) -> np.ndarray:
        if values is None:
            return np.ones(self.dimensions, dtype=float)
        health = self._vector(values, self.dimensions, "sensor health")
        if np.any((health < 0) | (health > 1)):
            raise ValueError("sensor health must be in [0, 1]")
        return health

    @staticmethod
    def _identity(entity_id: str, context_id: str, session_id: str) -> None:
        if not entity_id or not context_id or not session_id:
            raise ValueError("entity, context, and session identifiers are required")

    def open(
        self,
        entity_id: str,
        context_id: str = "default",
        session_id: str = "default",
        *,
        transfer_from: tuple[str, str] | None = None,
    ) -> None:
        """Create missing persistent/transient state without resetting either."""

        self._identity(entity_id, context_id, session_id)
        adapter_key = (entity_id, context_id)
        if adapter_key not in self.adapters:
            if transfer_from is None:
                weights = np.zeros_like(self.shared_weights)
                variance = self.shared_variance.copy()
            else:
                if transfer_from not in self.adapters:
                    raise KeyError(f"unknown transfer source: {transfer_from!r}")
                source = self.adapters[transfer_from]
                weights = source.weights.copy()
                variance = source.residual_variance.copy()
            self.adapters[adapter_key] = _AdapterState(weights=weights, residual_variance=variance)
        session_key = (entity_id, context_id, session_id)
        if session_key not in self.sessions:
            self.sessions[session_key] = _SessionState(
                fast=np.zeros(self.dimensions),
                medium=np.zeros(self.dimensions),
                slow=np.zeros(self.dimensions),
                actions=np.zeros((self.action_taps, self.action_dimensions)),
                dropout_streak=np.zeros(self.dimensions, dtype=np.int64),
            )

    def _features(self, session: _SessionState) -> np.ndarray:
        # Newest action first. Current actions are appended only after prediction.
        actions = session.actions.reshape(-1)
        return np.concatenate(
            (
                np.ones(1),
                session.fast,
                session.medium,
                session.slow,
                np.tanh(session.fast),
                actions,
            )
        )

    def features(
        self,
        entity_id: str,
        context_id: str = "default",
        session_id: str = "default",
    ) -> np.ndarray:
        """Return a copy of the current feature vector for inspection/tests."""

        self.open(entity_id, context_id, session_id)
        return self._features(self.sessions[(entity_id, context_id, session_id)]).copy()

    def observe(
        self,
        entity_id: str,
        sensory: object,
        *,
        action: object | None = None,
        context_id: str = "default",
        session_id: str = "default",
        sensor_health: object | None = None,
        learn: bool = False,
        update_shared: bool = False,
        event_gated: bool = True,
        transfer_from: tuple[str, str] | None = None,
        timestamp: float | None = None,
        event_id: str | None = None,
    ) -> EventPrediction:
        observed = self._vector(sensory, self.dimensions, "observed sensory vector")
        action_vector = (
            np.zeros(self.action_dimensions)
            if action is None
            else self._vector(action, self.action_dimensions, "action vector")
        )
        health = self._health(sensor_health)
        self.open(entity_id, context_id, session_id, transfer_from=transfer_from)
        adapter = self.adapters[(entity_id, context_id)]
        session = self.sessions[(entity_id, context_id, session_id)]
        if timestamp is not None:
            if not np.isfinite(timestamp):
                raise ValueError("timestamp must be finite")
            if session.last_timestamp is not None and timestamp < session.last_timestamp:
                raise ValueError("timestamps must be nondecreasing within a session")
            session.last_timestamp = float(timestamp)
        session.sequence += 1

        if not session.initialized:
            predicted = observed.copy()
            predicted_variance = adapter.residual_variance.copy()
            error = 0.0
            surprise = 0.0
            update_applied = False
            adapter.mismatch_streak = 0
            session.fast = observed.copy()
            session.medium = observed.copy()
            session.slow = observed.copy()
            session.initialized = True
            session.dropout_streak = np.asarray(health <= 0, dtype=np.int64)
        else:
            features = self._features(session)
            predicted = features @ (self.shared_weights + adapter.weights)
            current_dropout = session.dropout_streak + np.asarray(health <= 0, dtype=np.int64)
            predicted_variance = adapter.residual_variance * (
                1.0 + self.dropout_uncertainty_growth * current_dropout
            )
            predicted_variance = np.maximum(predicted_variance, self.variance_floor)
            residual = observed - predicted
            healthy = health > 0
            weighted_residual = residual * health
            if np.any(healthy):
                error = float(np.sqrt(np.mean(weighted_residual[healthy] ** 2)))
                standardized = weighted_residual[healthy] / np.sqrt(predicted_variance[healthy])
                surprise = float(np.sqrt(np.mean(standardized**2)))
            else:
                error = 0.0
                surprise = 0.0
            if np.any(healthy) and surprise > self.surprise_threshold:
                adapter.mismatch_streak += 1
            else:
                adapter.mismatch_streak = 0

            selected_updates = self.shared_updates if update_shared else adapter.learning_updates
            update_applied = bool(
                learn
                and np.any(healthy)
                and (not event_gated or surprise > self.event_threshold or selected_updates < 8)
            )
            if learn and np.any(healthy):
                # Variance is learned only on declared normal/training data.
                adapter_variance = adapter.residual_variance
                rate = self.variance_rate * health
                adapter_variance[:] = (
                    (1.0 - rate) * adapter_variance + rate * np.maximum(residual**2, self.variance_floor)
                )
                adapter_variance[:] = np.maximum(adapter_variance, self.variance_floor)

            if update_applied:
                weights = self.shared_weights if update_shared else adapter.weights
                denominator = self.variance_floor + float(features @ features)
                delta = (
                    self.learning_rate
                    * np.outer(features, weighted_residual)
                    / denominator
                )
                weights *= 1.0 - self.leakage
                weights += delta
                norms = np.linalg.norm(weights, axis=0)
                scale = np.maximum(1.0, norms / self.max_weight_norm)
                weights /= scale
                if update_shared:
                    self.shared_updates += 1
                    self.shared_variance = adapter.residual_variance.copy()
                else:
                    adapter.learning_updates += 1
                adapter.learning_events += 1

            # Dropout values never enter state as observations. Fractional health
            # blends measurement and prediction; zero health is prediction-only.
            filled = health * observed + (1.0 - health) * predicted
            session.fast = self.fast_alpha * filled + (1.0 - self.fast_alpha) * session.fast
            session.medium = self.medium_alpha * filled + (1.0 - self.medium_alpha) * session.medium
            session.slow = self.slow_alpha * filled + (1.0 - self.slow_alpha) * session.slow
            session.dropout_streak = np.where(health > 0, 0, session.dropout_streak + 1)

        session.actions[1:] = session.actions[:-1]
        session.actions[0] = action_vector
        return EventPrediction(
            entity_id=entity_id,
            context_id=context_id,
            session_id=session_id,
            predicted=predicted.copy(),
            observed=observed.copy(),
            predicted_std=np.sqrt(np.maximum(predicted_variance, self.variance_floor)),
            prediction_error=error,
            surprise=surprise,
            persistent_deviation=adapter.mismatch_streak >= self.persistent_windows,
            sensor_health=health.copy(),
            sequence=session.sequence,
            learning_updates=self.shared_updates if update_shared else adapter.learning_updates,
            update_applied=update_applied,
            warmup=not session.sequence > 1,
            timestamp=timestamp,
            event_id=event_id,
        )

    def checkpoint(
        self,
        entity_id: str | None = None,
        context_id: str = "default",
        session_id: str = "default",
    ) -> dict[str, object]:
        """Return a deterministic, JSON-compatible full circuit checkpoint."""

        if entity_id is not None:
            self.open(entity_id, context_id, session_id)
        arrays: dict[str, object] = {
            "shared_weights": self.shared_weights.tolist(),
            "shared_variance": self.shared_variance.tolist(),
        }
        for (entity, context), adapter in sorted(self.adapters.items()):
            prefix = f"adapter:{entity}:{context}"
            arrays[prefix + ":weights"] = adapter.weights.tolist()
            arrays[prefix + ":variance"] = adapter.residual_variance.tolist()
        for (entity, context, session), state in sorted(self.sessions.items()):
            prefix = f"session:{entity}:{context}:{session}"
            arrays[prefix + ":fast"] = state.fast.tolist()
            arrays[prefix + ":medium"] = state.medium.tolist()
            arrays[prefix + ":slow"] = state.slow.tolist()
            arrays[prefix + ":actions"] = state.actions.tolist()
            arrays[prefix + ":dropout"] = state.dropout_streak.tolist()
        return {
            "schema": self.schema,
            "version": self.version,
            "config": self.configuration(),
            "shared_updates": self.shared_updates,
            "adapters": {
                f"{entity}\0{context}": {
                    "mismatch_streak": adapter.mismatch_streak,
                    "learning_updates": adapter.learning_updates,
                    "learning_events": adapter.learning_events,
                }
                for (entity, context), adapter in sorted(self.adapters.items())
            },
            "sessions": {
                f"{entity}\0{context}\0{session}": {
                    "sequence": state.sequence,
                    "initialized": state.initialized,
                    "last_timestamp": state.last_timestamp,
                }
                for (entity, context, session), state in sorted(self.sessions.items())
            },
            "arrays": arrays,
        }

    def configuration(self) -> dict[str, float | int]:
        return {
            "dimensions": self.dimensions,
            "action_dimensions": self.action_dimensions,
            "action_taps": self.action_taps,
            "fast_alpha": self.fast_alpha,
            "medium_alpha": self.medium_alpha,
            "slow_alpha": self.slow_alpha,
            "learning_rate": self.learning_rate,
            "leakage": self.leakage,
            "event_threshold": self.event_threshold,
            "surprise_threshold": self.surprise_threshold,
            "persistent_windows": self.persistent_windows,
            "variance_rate": self.variance_rate,
            "variance_floor": self.variance_floor,
            "dropout_uncertainty_growth": self.dropout_uncertainty_growth,
            "max_weight_norm": self.max_weight_norm,
        }

    def restore(self, checkpoint: Mapping[str, object]) -> None:
        """Restore a checkpoint produced by :meth:`checkpoint` atomically."""

        if checkpoint.get("schema") != self.schema or checkpoint.get("version") != self.version:
            raise ValueError("unsupported event predictive-memory checkpoint")
        config = dict(checkpoint["config"])
        candidate = type(self)(**config)
        arrays = checkpoint["arrays"]
        candidate.shared_weights = np.asarray(arrays["shared_weights"], dtype=float)
        candidate.shared_variance = np.asarray(arrays["shared_variance"], dtype=float)
        candidate.shared_updates = int(checkpoint["shared_updates"])
        for key, metadata in checkpoint["adapters"].items():
            entity, context = key.split("\0")
            prefix = f"adapter:{entity}:{context}"
            candidate.adapters[(entity, context)] = _AdapterState(
                weights=np.asarray(arrays[prefix + ":weights"], dtype=float),
                residual_variance=np.asarray(arrays[prefix + ":variance"], dtype=float),
                mismatch_streak=int(metadata["mismatch_streak"]),
                learning_updates=int(metadata["learning_updates"]),
                learning_events=int(metadata["learning_events"]),
            )
        for key, metadata in checkpoint["sessions"].items():
            entity, context, session = key.split("\0")
            prefix = f"session:{entity}:{context}:{session}"
            candidate.sessions[(entity, context, session)] = _SessionState(
                fast=np.asarray(arrays[prefix + ":fast"], dtype=float),
                medium=np.asarray(arrays[prefix + ":medium"], dtype=float),
                slow=np.asarray(arrays[prefix + ":slow"], dtype=float),
                actions=np.asarray(arrays[prefix + ":actions"], dtype=float),
                dropout_streak=np.asarray(arrays[prefix + ":dropout"], dtype=np.int64),
                sequence=int(metadata["sequence"]),
                initialized=bool(metadata["initialized"]),
                last_timestamp=metadata["last_timestamp"],
            )
        if candidate.shared_weights.shape != (
            candidate.feature_dimensions,
            candidate.dimensions,
        ):
            raise ValueError("checkpoint dimensions do not match circuit")
        self.__dict__.update(candidate.__dict__)

    def resource_report(self) -> dict[str, int | float]:
        """Return exact live NumPy array bytes and analytic operation counts."""

        persistent_arrays = 2 + 2 * len(self.adapters)
        transient_arrays = 5 * len(self.sessions)
        persistent_bytes = int(
            self.shared_weights.nbytes
            + self.shared_variance.nbytes
            + sum(a.weights.nbytes + a.residual_variance.nbytes for a in self.adapters.values())
        )
        transient_bytes = int(
            sum(
                s.fast.nbytes + s.medium.nbytes + s.slow.nbytes + s.actions.nbytes + s.dropout_streak.nbytes
                for s in self.sessions.values()
            )
        )
        return {
            "feature_dimensions": self.feature_dimensions,
            "persistent_arrays": persistent_arrays,
            "transient_arrays": transient_arrays,
            "persistent_state_bytes": persistent_bytes,
            "transient_state_bytes": transient_bytes,
            "prediction_multiply_adds": self.feature_dimensions * self.dimensions,
            "update_multiply_adds_when_triggered": self.feature_dimensions * self.dimensions,
            "learning_events": sum(a.learning_events for a in self.adapters.values()),
        }
