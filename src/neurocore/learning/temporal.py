"""Temporal spiking association with competitive recurrence and reward-modulated STDP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..api.contracts import SpikeEvent
from ..api.runtime import ChannelEncoder, NeuralRuntime
from ..backends.numpy import NumpyBackend
from ..network.graph import (
    HomeostasisConfig,
    NetworkDescription,
    PopulationSpec,
    ProjectionSpec,
    STDPConfig,
)
from .association import AssociationResult


@dataclass(frozen=True)
class TemporalState:
    """Serializable per-entity sensory smoother state."""

    ema: np.ndarray
    sequence: int


@dataclass(frozen=True)
class TemporalAssociationConfig:
    """Independent P3 mechanisms for controlled ablation and recovery experiments."""

    signed_encoding: bool = True
    recurrent: bool = True
    lateral_inhibition: bool = True
    competitive_readout: bool = True
    reward_modulated: bool = True
    mistake_driven: bool = True


class TemporalPatternAssociator:
    """Learn ordered normalized observations through recurrent competitive SNNs.

    Four evidence populations encode the current sample, its exponential moving
    average, and positive/negative temporal changes. Signed current and average
    evidence use separate positive/negative populations. Verified labels first
    undergo teacher-free inference; mistakes activate a teacher and apply
    class-targeted reward to pending synaptic eligibility.
    Application labels and thresholds remain application-owned.
    """

    def __init__(
        self,
        labels: Sequence[str],
        *,
        input_size: int | None = None,
        seed: int = 0,
        window_steps: int = 6,
        settle_steps: int = 8,
        ema_alpha: float = 0.35,
        config: TemporalAssociationConfig | None = None,
    ) -> None:
        self.config = config or TemporalAssociationConfig()
        self.labels = tuple(labels)
        self.input_size = len(self.labels) if input_size is None else input_size
        if len(self.labels) < 2 or len(set(self.labels)) != len(self.labels) or any(not label for label in self.labels):
            raise ValueError("labels must be unique and non-empty")
        if isinstance(self.input_size, bool) or not isinstance(self.input_size, int) or self.input_size < 1:
            raise ValueError("input_size must be a positive integer")
        if window_steps < 2 or settle_steps < 1 or not 0 < ema_alpha <= 1:
            raise ValueError("invalid temporal encoding parameters")
        self.window_steps = window_steps
        self.settle_steps = settle_steps
        self.ema_alpha = float(ema_alpha)
        channels = (
            ("current", "average", "increase", "decrease", "current_negative", "average_negative")
            if self.config.signed_encoding else ("current", "average", "increase", "decrease")
        )
        self._channels = channels
        populations = tuple(
            PopulationSpec(name, self.input_size, refractory_us=0) for name in channels
        ) + (
            PopulationSpec(
                "output", len(self.labels), threshold=0.65, refractory_us=2_000,
                homeostasis=HomeostasisConfig(
                    target_rate_hz=20.0, adaptation_rate=0.01,
                    minimum_threshold=0.65, maximum_threshold=2.0,
                ),
            ),
        )
        plasticity = STDPConfig(
            a_plus=0.03, a_minus=0.035, maximum_weight=1.0,
            reward_modulated=self.config.reward_modulated, eligibility_tau_us=500_000, reward_scale=0.2,
        )
        projections = tuple(
            ProjectionSpec(
                f"association_{name}", name, "output", 0.2,
                plasticity=plasticity,
            ) for name in channels
        )
        output = len(self.labels)
        recurrent_projections = []
        if self.config.lateral_inhibition:
            recurrent_projections.append(ProjectionSpec(
                "lateral_inhibition", "output", "output", -0.35,
                pairs=tuple((pre, post) for pre in range(output) for post in range(output) if pre != post),
            ))
        if self.config.recurrent:
            recurrent_projections.append(ProjectionSpec(
                "self_recurrence", "output", "output", 0.06,
                pairs=tuple((index, index) for index in range(output)),
            ))
        projections += tuple(recurrent_projections)
        config_id = sum(flag << index for index, flag in enumerate(asdict(self.config).values()))
        # Preserve P3 checkpoint network IDs for the default mechanism set.
        network_suffix = "" if config_id == 63 else f"-{config_id}"
        network = NetworkDescription(
            f"temporal-association-{self.input_size}-{output}{network_suffix}", populations, projections, seed=seed,
        )
        self.runtime = NeuralRuntime(NumpyBackend(), network, ChannelEncoder({"unused": (0,)}))
        self._states: dict[tuple[str, str], TemporalState] = {}

    def _windows(self, values: Sequence[float] | Sequence[Sequence[float]]) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if (
            array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != self.input_size
            or not np.all(np.isfinite(array)) or np.any(array < 0) or np.any(array > 1)
        ):
            raise ValueError("temporal values must have shape (windows, input_size) and lie in [0, 1]")
        return array

    def observe(
        self,
        entity_id: str,
        values: Sequence[float] | Sequence[Sequence[float]],
        *,
        context_id: str = "default",
        label: str | None = None,
        learn: bool = False,
        trusted: bool = False,
    ) -> AssociationResult:
        windows = self._windows(values)
        if label is not None and (label not in self.labels or not learn or not trusted):
            raise ValueError("a valid teacher label requires learn=True and trusted=True")
        if label is None or not learn or not self.config.mistake_driven:
            return self._run(
                entity_id, windows, context_id=context_id, label=label, learn=learn, trusted=trusted,
            )
        key = (entity_id, context_id)
        original = self._states.get(key)
        original_ema = windows[0].copy() if original is None else original.ema.copy()
        prediction = self._run(entity_id, windows, context_id=context_id)
        if prediction.label == label:
            return AssociationResult(
                prediction.entity_id, prediction.context_id, prediction.probabilities,
                prediction.label, prediction.spikes, True,
            )
        sequence = self.runtime.checkpoint(entity_id, context_id)["sequence"]
        self._states[key] = TemporalState(original_ema, sequence)
        return self._run(
            entity_id, windows, context_id=context_id, label=label, learn=True, trusted=trusted,
        )

    def _run(
        self,
        entity_id: str,
        values: Sequence[float] | Sequence[Sequence[float]],
        *,
        context_id: str = "default",
        label: str | None = None,
        learn: bool = False,
        trusted: bool = False,
    ) -> AssociationResult:
        windows = self._windows(values)
        if label is not None and (label not in self.labels or not learn or not trusted):
            raise ValueError("a valid teacher label requires learn=True and trusted=True")
        key = (entity_id, context_id)
        self.runtime.open_session(entity_id, context_id)
        temporal = self._states.get(key)
        if temporal is None:
            checkpoint = self.runtime.checkpoint(entity_id, context_id)
            temporal = TemporalState(windows[0].copy(), checkpoint["sequence"])
        sequence = temporal.sequence + 1
        self.runtime.set_learning(entity_id, learn, context_id)
        self.runtime.reset_activity(entity_id, context_id)
        neural = self.runtime.checkpoint(entity_id, context_id)["neural_state"]
        start = neural["time_us"]
        events: list[SpikeEvent] = []
        ema = temporal.ema.copy()
        output_offset = len(self._channels) * self.input_size
        target_offset = output_offset + self.labels.index(label) if label is not None else None
        for window_index, current in enumerate(windows):
            delta = current - ema
            ema = self.ema_alpha * current + (1 - self.ema_alpha) * ema
            if self.config.signed_encoding:
                current_centered = current - current.mean()
                average_centered = ema - ema.mean()
                encoded = np.concatenate((
                    np.maximum(current_centered, 0), np.maximum(average_centered, 0),
                    np.maximum(delta, 0), np.maximum(-delta, 0),
                    np.maximum(-current_centered, 0), np.maximum(-average_centered, 0),
                ))
            else:
                encoded = np.concatenate((current, ema, np.maximum(delta, 0), np.maximum(-delta, 0)))
            window_start = start + window_index * self.window_steps * 1_000
            for step in range(self.window_steps):
                for index in np.flatnonzero(encoded > 0):
                    events.append(SpikeEvent(
                        window_start + step * 1_000, int(index),
                        max(1e-9, 0.5 * float(encoded[index])),
                    ))
            if target_offset is not None:
                events.append(SpikeEvent(
                    window_start + (self.window_steps - 1) * 1_000, target_offset, 1.0,
                ))
        duration_us = (len(windows) * self.window_steps + self.settle_steps) * 1_000
        result = self.runtime.process_events(
            entity_id, events, duration_us, context_id=context_id, sequence=sequence,
        )
        self._states[key] = TemporalState(ema, sequence)
        counts = {name: 0 for name in self.labels}
        first_spike = {name: duration_us + 1 for name in self.labels}
        for event in result.observation.events:
            if event.neuron_id >= output_offset:
                name = self.labels[event.neuron_id - output_offset]
                counts[name] += 1
                first_spike[name] = min(first_spike[name], event.time_us - start)
        if target_offset is not None and self.config.reward_modulated:
            rewards = {
                output_offset + index: 1.0 if name == label else -1.0
                for index, name in enumerate(self.labels)
            }
            self.runtime.apply_reward(
                entity_id, rewards, context_id=context_id, trusted=True,
            )
        total = sum(counts.values())
        probabilities = {
            name: count / total if total else 1 / len(self.labels)
            for name, count in counts.items()
        }
        if total and self.config.competitive_readout:
            winner = min(self.labels, key=lambda name: (first_spike[name], -counts[name]))
        else:
            winner = max(counts, key=counts.get) if total else None
        return AssociationResult(
            entity_id, context_id, probabilities, winner, counts, learn and label is not None,
        )

    def checkpoint(self, entity_id: str, context_id: str = "default") -> Mapping[str, Any]:
        state = self._states[(entity_id, context_id)]
        return {
            "schema": "neurocore.temporal-association-state",
            "version": 2,
            "config": asdict(self.config),
            "labels": self.labels,
            "input_size": self.input_size,
            "ema_alpha": self.ema_alpha,
            "entity_id": entity_id,
            "context_id": context_id,
            "ema": state.ema.copy(),
            "runtime": self.runtime.checkpoint(entity_id, context_id),
        }

    def restore(self, checkpoint: Mapping[str, Any]) -> None:
        required = {
            "schema", "version", "labels", "input_size", "ema_alpha", "entity_id",
            "context_id", "ema", "runtime",
        }
        version = checkpoint["version"]
        if version == 2:
            required.add("config")
        valid_config = version == 1 or checkpoint.get("config") == asdict(self.config)
        if (
            set(checkpoint) != required or checkpoint["schema"] != "neurocore.temporal-association-state"
            or version not in (1, 2) or tuple(checkpoint["labels"]) != self.labels
            or checkpoint["input_size"] != self.input_size or checkpoint["ema_alpha"] != self.ema_alpha
            or not valid_config
        ):
            raise ValueError("unsupported or mismatched temporal association checkpoint")
        ema = np.asarray(checkpoint["ema"], dtype=float)
        if ema.shape != (self.input_size,) or not np.all(np.isfinite(ema)) or np.any(ema < 0) or np.any(ema > 1):
            raise ValueError("temporal association checkpoint EMA is invalid")
        entity_id, context_id = checkpoint["entity_id"], checkpoint["context_id"]
        self.runtime.open_session(entity_id, context_id, checkpoint["runtime"])
        self._states[(entity_id, context_id)] = TemporalState(
            ema.copy(), checkpoint["runtime"]["sequence"],
        )
