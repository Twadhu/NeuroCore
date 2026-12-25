"""Calibrated auxiliary prediction and deviation evidence for streaming systems.

The monitor is deliberately separate from :class:`EventPredictiveMemory`.  It
never infers normal/fault labels and never modifies a physical predictor.  All
calibration records must be declared normal by the caller; online quantile
updates additionally require explicit per-sample learning authorization.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

NORMALIZER = 0.6744897501960817


@dataclass(frozen=True)
class ReliabilityDecision:
    """Pre-update monitor outputs for one chronological observation."""

    auxiliary_predicted: np.ndarray
    residual: np.ndarray
    scale: np.ndarray
    interval_half_width: np.ndarray
    evidence: float
    threshold: float
    alarm: bool
    abstain: bool
    learning_authorized: bool
    quantile_updated: bool
    unseen_entity_fallback: bool


@dataclass
class _MonitorSession:
    previous: np.ndarray
    dropout_streak: np.ndarray
    fast: np.ndarray
    slow: np.ndarray
    positive_cusum: np.ndarray
    negative_cusum: np.ndarray
    initialized: bool = False


class ReliableDeviationMonitor:
    """Normal-only calibration with deterministic sessions and checkpoints.

    ``physical_predicted`` remains external.  The auxiliary prediction is a
    convex blend of that prediction and health-filled persistence.  Supported
    evidence modes are instantaneous RMS, unsigned/signed two-timescale
    evidence, and unsigned/signed leaky CUSUM-like accumulation.
    """

    schema = "neurocore.reliable-deviation-monitor"
    version = 1
    evidence_modes: ClassVar[set[str]] = {
        "instant",
        "unsigned_timescales",
        "signed_timescales",
        "unsigned_cusum",
        "signed_cusum",
    }

    def __init__(
        self,
        dimensions: int,
        *,
        scale_mode: str = "rms",
        entity_conditioned: bool = False,
        evidence_mode: str = "instant",
        physical_weight: float = 1.0,
        threshold_quantile: float = 0.95,
        conformal: bool = False,
        adaptive_quantile: bool = False,
        quantile_rate: float = 0.01,
        dropout_uncertainty_growth: float = 0.25,
        scale_floor: float = 1e-6,
        block_learning_on_alarm: bool = True,
    ) -> None:
        if not 1 <= dimensions <= 128:
            raise ValueError("invalid monitor dimensions")
        if scale_mode not in ("rms", "robust"):
            raise ValueError("scale_mode must be rms or robust")
        if evidence_mode not in self.evidence_modes:
            raise ValueError("unsupported evidence mode")
        if not 0.0 <= physical_weight <= 1.0:
            raise ValueError("physical_weight must be in [0, 1]")
        if not 0.0 < threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must be in (0, 1)")
        if not 0.0 < quantile_rate <= 1.0 or scale_floor <= 0:
            raise ValueError("invalid quantile rate or scale floor")
        self.dimensions = int(dimensions)
        self.scale_mode = scale_mode
        self.entity_conditioned = bool(entity_conditioned)
        self.evidence_mode = evidence_mode
        self.physical_weight = float(physical_weight)
        self.threshold_quantile = float(threshold_quantile)
        self.conformal = bool(conformal)
        self.adaptive_quantile = bool(adaptive_quantile)
        self.quantile_rate = float(quantile_rate)
        self.dropout_uncertainty_growth = float(dropout_uncertainty_growth)
        self.scale_floor = float(scale_floor)
        self.block_learning_on_alarm = bool(block_learning_on_alarm)
        self.global_scale = np.ones(self.dimensions)
        self.entity_scales: dict[str, np.ndarray] = {}
        self.interval_quantile = np.full(self.dimensions, 1.96)
        self.threshold = float("inf")
        self.fitted = False
        self.calibration_records = 0
        self.sessions: dict[tuple[str, str, str], _MonitorSession] = {}

    def configuration(self) -> dict[str, Any]:
        return {
            "dimensions": self.dimensions,
            "scale_mode": self.scale_mode,
            "entity_conditioned": self.entity_conditioned,
            "evidence_mode": self.evidence_mode,
            "physical_weight": self.physical_weight,
            "threshold_quantile": self.threshold_quantile,
            "conformal": self.conformal,
            "adaptive_quantile": self.adaptive_quantile,
            "quantile_rate": self.quantile_rate,
            "dropout_uncertainty_growth": self.dropout_uncertainty_growth,
            "scale_floor": self.scale_floor,
            "block_learning_on_alarm": self.block_learning_on_alarm,
        }

    @staticmethod
    def _array(record: Mapping[str, Any], name: str, dimensions: int) -> np.ndarray:
        value = np.asarray(record[name], dtype=float).reshape(-1)
        if value.shape != (dimensions,) or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} has wrong shape or non-finite values")
        return value

    def _scale(self, residuals: np.ndarray, health: np.ndarray) -> np.ndarray:
        if self.scale_mode == "rms":
            denominator = np.maximum(health.sum(axis=0), 1.0)
            scale = np.sqrt(np.sum(residuals**2, axis=0) / denominator)
        else:
            scale = np.empty(self.dimensions)
            for channel in range(self.dimensions):
                valid = health[:, channel] > 0
                values = np.abs(residuals[valid, channel])
                scale[channel] = np.median(values) / NORMALIZER if len(values) else 1.0
        return np.maximum(scale, self.scale_floor)

    @staticmethod
    def _identity(record: Mapping[str, Any]) -> tuple[str, str, str]:
        entity = str(record.get("entity_id", record.get("entity", "default")))
        context = str(record.get("context_id", record.get("context", "default")))
        session = str(record.get("session_id", record.get("session", "default")))
        if not entity or not context or not session:
            raise ValueError("monitor identities must not be empty")
        return entity, context, session

    def _new_session(self) -> _MonitorSession:
        return _MonitorSession(
            previous=np.zeros(self.dimensions),
            dropout_streak=np.zeros(self.dimensions, dtype=np.int64),
            fast=np.zeros(self.dimensions),
            slow=np.zeros(self.dimensions),
            positive_cusum=np.zeros(self.dimensions),
            negative_cusum=np.zeros(self.dimensions),
        )

    def _state(
        self,
        sessions: dict[tuple[str, str, str], _MonitorSession],
        key: tuple[str, str, str],
    ) -> _MonitorSession:
        if key not in sessions:
            sessions[key] = self._new_session()
        return sessions[key]

    def _score(
        self,
        state: _MonitorSession,
        standardized: np.ndarray,
        health: np.ndarray,
    ) -> float:
        healthy = health > 0
        if not np.any(healthy):
            return 0.0
        z = standardized[healthy]
        if self.evidence_mode == "instant":
            return float(np.sqrt(np.mean(z**2)))
        if self.evidence_mode.startswith("unsigned"):
            if self.evidence_mode == "unsigned_timescales":
                state.fast[healthy] = 0.35 * z + 0.65 * state.fast[healthy]
                state.slow[healthy] = 0.03 * z + 0.97 * state.slow[healthy]
                evidence = np.maximum(np.abs(state.fast), np.abs(state.slow))
            else:
                state.fast[healthy] = np.maximum(
                    0.0, 0.90 * state.fast[healthy] + z - 1.25
                )
                evidence = state.fast
        else:
            signed = standardized
            if self.evidence_mode == "signed_timescales":
                state.fast[healthy] = 0.20 * signed[healthy] + 0.80 * state.fast[healthy]
                state.slow[healthy] = 0.02 * signed[healthy] + 0.98 * state.slow[healthy]
                evidence = np.maximum(np.abs(state.fast), np.abs(state.slow))
            else:
                state.positive_cusum[healthy] = np.maximum(
                    0.0, 0.90 * state.positive_cusum[healthy] + signed[healthy] - 0.75
                )
                state.negative_cusum[healthy] = np.maximum(
                    0.0, 0.90 * state.negative_cusum[healthy] - signed[healthy] - 0.75
                )
                evidence = np.maximum(state.positive_cusum, state.negative_cusum)
        return float(np.sqrt(np.mean(evidence[healthy] ** 2)))

    def fit(self, records: Iterable[Mapping[str, Any]]) -> None:
        """Fit scales, threshold, and interval using declared-normal records only."""

        rows = list(records)
        if not rows:
            raise ValueError("normal calibration records are required")
        prepared = []
        for record in rows:
            observed = self._array(record, "observed", self.dimensions)
            predicted = self._array(record, "physical_predicted", self.dimensions)
            health = self._array(record, "health", self.dimensions)
            if np.any((health < 0) | (health > 1)):
                raise ValueError("health must be in [0, 1]")
            if not np.any(health > 0):
                continue
            persistence = self._array(record, "persistence_predicted", self.dimensions)
            auxiliary = self.physical_weight * predicted + (1 - self.physical_weight) * persistence
            prepared.append((record, observed, auxiliary, health))
        if not prepared:
            raise ValueError("calibration contains no healthy observations")
        residuals = np.asarray([(observed - predicted) * health for _, observed, predicted, health in prepared])
        health = np.asarray([row[3] for row in prepared])
        self.global_scale = self._scale(residuals, health)
        self.entity_scales = {}
        if self.entity_conditioned:
            for entity in sorted({self._identity(row[0])[0] for row in prepared}):
                selected = [row for row in prepared if self._identity(row[0])[0] == entity]
                selected_residuals = np.asarray([
                    (observed - predicted) * row_health
                    for _, observed, predicted, row_health in selected
                ])
                selected_health = np.asarray([row[3] for row in selected])
                self.entity_scales[entity] = self._scale(selected_residuals, selected_health)

        scoring_sessions: dict[tuple[str, str, str], _MonitorSession] = {}
        scores = []
        standardized_magnitude = [[] for _ in range(self.dimensions)]
        for record, observed, auxiliary, row_health in prepared:
            identity = self._identity(record)
            state = self._state(scoring_sessions, identity)
            scale, _ = self._scale_for(identity[0])
            residual = (observed - auxiliary) * row_health
            healthy = row_health > 0
            standardized = np.zeros(self.dimensions)
            standardized[healthy] = residual[healthy] / scale[healthy]
            scores.append(self._score(state, standardized, row_health))
            for channel in range(self.dimensions):
                if healthy[channel]:
                    standardized_magnitude[channel].append(abs(standardized[channel]))
        self.threshold = float(np.quantile(scores, self.threshold_quantile))
        if self.conformal:
            self.interval_quantile = np.asarray([
                max(float(np.quantile(values, self.threshold_quantile)), self.scale_floor)
                if values else 1.96
                for values in standardized_magnitude
            ])
        else:
            self.interval_quantile = np.full(self.dimensions, 1.96)
        self.calibration_records = len(prepared)
        self.fitted = True
        self.sessions = {}

    def _scale_for(self, entity: str) -> tuple[np.ndarray, bool]:
        if self.entity_conditioned and entity in self.entity_scales:
            return self.entity_scales[entity], False
        return self.global_scale, self.entity_conditioned

    def observe(
        self,
        *,
        entity_id: str,
        context_id: str,
        session_id: str,
        observed: object,
        physical_predicted: object,
        sensor_health: object,
        learning_requested: bool = False,
    ) -> ReliabilityDecision:
        """Score a sample; only authorized declared-normal samples may adapt q."""

        if not self.fitted:
            raise RuntimeError("fit normal calibration records before monitoring")
        observed_array = np.asarray(observed, dtype=float).reshape(-1)
        physical_array = np.asarray(physical_predicted, dtype=float).reshape(-1)
        health = np.asarray(sensor_health, dtype=float).reshape(-1)
        for value, name in (
            (observed_array, "observed"),
            (physical_array, "physical_predicted"),
            (health, "health"),
        ):
            if value.shape != (self.dimensions,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} has wrong shape or non-finite values")
        if np.any((health < 0) | (health > 1)):
            raise ValueError("health must be in [0, 1]")
        key = (entity_id, context_id, session_id)
        state = self._state(self.sessions, key)
        persistence = observed_array.copy() if not state.initialized else state.previous.copy()
        auxiliary = self.physical_weight * physical_array + (1 - self.physical_weight) * persistence
        scale, fallback = self._scale_for(entity_id)
        current_dropout = state.dropout_streak + (health <= 0)
        interval_scale = scale * (1.0 + self.dropout_uncertainty_growth * current_dropout)
        half_width = self.interval_quantile * interval_scale
        residual = (observed_array - auxiliary) * health
        healthy = health > 0
        standardized = np.zeros(self.dimensions)
        standardized[healthy] = residual[healthy] / interval_scale[healthy]
        evidence = self._score(state, standardized, health) if state.initialized else 0.0
        abstain = not state.initialized or not np.any(healthy)
        alarm = bool(not abstain and evidence > self.threshold)
        # Warm-up and all-missing samples cannot authorize adaptation.
        authorized = bool(learning_requested and state.initialized and np.any(healthy))
        if self.block_learning_on_alarm and alarm:
            authorized = False
        quantile_updated = bool(self.conformal and self.adaptive_quantile and authorized)
        if quantile_updated:
            for channel in np.flatnonzero(healthy):
                inside = abs(standardized[channel]) <= self.interval_quantile[channel]
                direction = self.threshold_quantile if not inside else self.threshold_quantile - 1.0
                self.interval_quantile[channel] = max(
                    self.scale_floor,
                    self.interval_quantile[channel] + self.quantile_rate * direction,
                )
        state.previous = health * observed_array + (1 - health) * auxiliary
        state.dropout_streak = np.where(healthy, 0, state.dropout_streak + 1)
        state.initialized = True
        return ReliabilityDecision(
            auxiliary_predicted=auxiliary.copy(),
            residual=residual.copy(),
            scale=scale.copy(),
            interval_half_width=half_width.copy(),
            evidence=float(evidence),
            threshold=float(self.threshold),
            alarm=alarm,
            abstain=abstain,
            learning_authorized=authorized,
            quantile_updated=quantile_updated,
            unseen_entity_fallback=fallback,
        )

    def checkpoint(self) -> dict[str, Any]:
        """Return a JSON-compatible deterministic full monitor checkpoint."""

        arrays: dict[str, Any] = {
            "global_scale": self.global_scale.tolist(),
            "interval_quantile": self.interval_quantile.tolist(),
        }
        for entity, scale in sorted(self.entity_scales.items()):
            arrays[f"entity:{entity}:scale"] = scale.tolist()
        sessions = {}
        for key, state in sorted(self.sessions.items()):
            encoded = "\0".join(key)
            sessions[encoded] = {
                "previous": state.previous.tolist(),
                "dropout_streak": state.dropout_streak.tolist(),
                "fast": state.fast.tolist(),
                "slow": state.slow.tolist(),
                "positive_cusum": state.positive_cusum.tolist(),
                "negative_cusum": state.negative_cusum.tolist(),
                "initialized": state.initialized,
            }
        return {
            "schema": self.schema,
            "version": self.version,
            "config": self.configuration(),
            "threshold": self.threshold,
            "fitted": self.fitted,
            "calibration_records": self.calibration_records,
            "arrays": arrays,
            "sessions": sessions,
        }

    def restore(self, checkpoint: Mapping[str, Any]) -> None:
        """Atomically restore a checkpoint produced by :meth:`checkpoint`."""

        if checkpoint.get("schema") != self.schema or checkpoint.get("version") != self.version:
            raise ValueError("unsupported reliability monitor checkpoint")
        candidate = type(self)(**dict(checkpoint["config"]))
        arrays = checkpoint["arrays"]
        candidate.global_scale = np.asarray(arrays["global_scale"], dtype=float)
        candidate.interval_quantile = np.asarray(arrays["interval_quantile"], dtype=float)
        for key in arrays:
            if key.startswith("entity:") and key.endswith(":scale"):
                entity = key[len("entity:") : -len(":scale")]
                candidate.entity_scales[entity] = np.asarray(arrays[key], dtype=float)
        for encoded, values in checkpoint["sessions"].items():
            key = tuple(encoded.split("\0"))
            if len(key) != 3:
                raise ValueError("invalid monitor session identity")
            candidate.sessions[key] = _MonitorSession(
                previous=np.asarray(values["previous"], dtype=float),
                dropout_streak=np.asarray(values["dropout_streak"], dtype=np.int64),
                fast=np.asarray(values["fast"], dtype=float),
                slow=np.asarray(values["slow"], dtype=float),
                positive_cusum=np.asarray(values["positive_cusum"], dtype=float),
                negative_cusum=np.asarray(values["negative_cusum"], dtype=float),
                initialized=bool(values["initialized"]),
            )
        if candidate.global_scale.shape != (candidate.dimensions,):
            raise ValueError("checkpoint dimensions do not match monitor")
        candidate.threshold = float(checkpoint["threshold"])
        candidate.fitted = bool(checkpoint["fitted"])
        candidate.calibration_records = int(checkpoint["calibration_records"])
        self.__dict__.update(candidate.__dict__)

    def copy(self) -> ReliableDeviationMonitor:
        return copy.deepcopy(self)

    def resource_report(self) -> dict[str, int]:
        persistent_bytes = int(
            self.global_scale.nbytes
            + self.interval_quantile.nbytes
            + sum(scale.nbytes for scale in self.entity_scales.values())
        )
        transient_bytes = int(sum(
            state.previous.nbytes
            + state.dropout_streak.nbytes
            + state.fast.nbytes
            + state.slow.nbytes
            + state.positive_cusum.nbytes
            + state.negative_cusum.nbytes
            for state in self.sessions.values()
        ))
        return {
            "monitor_persistent_state_bytes": persistent_bytes,
            "monitor_transient_state_bytes": transient_bytes,
            "monitor_persistent_arrays": 2 + len(self.entity_scales),
            "monitor_transient_arrays": 6 * len(self.sessions),
            "monitor_prediction_multiply_adds": 2 * self.dimensions,
        }
