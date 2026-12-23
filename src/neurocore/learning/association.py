"""Reusable supervised spiking pattern association with entity-local memories."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..api.runtime import NeuralRuntime
from ..backends.numpy import NumpyBackend
from ..network.graph import NetworkDescription, PopulationSpec, ProjectionSpec, STDPConfig


@dataclass(frozen=True)
class AssociationResult:
    entity_id: str
    context_id: str
    probabilities: dict[str, float]
    label: str | None
    spikes: dict[str, int]
    learned: bool


class SpikingPatternAssociator:
    """Small supervised SNN for normalized features and application-owned labels.

    A teacher is accepted only when both ``learn`` and ``trusted`` are true. The
    class does not interpret EEG cues, faults, maintenance, or safety decisions.
    """

    def __init__(self, labels: Sequence[str], *, seed: int = 0, input_steps: int = 10) -> None:
        self.labels = tuple(labels)
        if len(self.labels) < 2 or len(set(self.labels)) != len(self.labels) or any(not label for label in self.labels):
            raise ValueError("labels must be unique and non-empty")
        if input_steps < 2:
            raise ValueError("input_steps must be at least two")
        self.input_steps = input_steps
        self.duration_us = (input_steps + 10) * 1_000
        network = NetworkDescription(
            f"pattern-association-{len(self.labels)}",
            (
                PopulationSpec("input", len(self.labels), refractory_us=0),
                PopulationSpec("output", len(self.labels), refractory_us=0),
            ),
            (ProjectionSpec(
                "association", "input", "output", 0.05,
                plasticity=STDPConfig(a_plus=0.02, a_minus=0.025, maximum_weight=4.0),
            ),),
            seed=seed,
        )
        # A non-empty encoder is required by the generic runtime; event-based
        # association deliberately bypasses it through process_events().
        from ..api.runtime import ChannelEncoder
        self.runtime = NeuralRuntime(NumpyBackend(), network, ChannelEncoder({"unused": (0,)}))
        self._sequences: dict[tuple[str, str], int] = {}

    def _vector(self, values: Sequence[float]) -> np.ndarray:
        vector = np.asarray(values, dtype=float)
        if vector.shape != (len(self.labels),) or not np.all(np.isfinite(vector)) or np.any(vector < 0) or np.any(vector > 1):
            raise ValueError("association values must be finite and in [0, 1]")
        return vector

    def observe(
        self,
        entity_id: str,
        values: Sequence[float],
        *,
        context_id: str = "default",
        label: str | None = None,
        learn: bool = False,
        trusted: bool = False,
    ) -> AssociationResult:
        vector = self._vector(values)
        if label is not None and (label not in self.labels or not learn or not trusted):
            raise ValueError("a valid teacher label requires learn=True and trusted=True")
        vector = np.clip((vector - 0.25) / 0.75, 0.0, 1.0)
        key = (entity_id, context_id)
        self.runtime.open_session(entity_id, context_id)
        if key not in self._sequences:
            self._sequences[key] = self.runtime.checkpoint(entity_id, context_id)["sequence"]
        self._sequences[key] += 1
        sequence = self._sequences[key]
        self.runtime.set_learning(entity_id, learn, context_id)
        state = self.runtime.checkpoint(entity_id, context_id)["neural_state"]
        start = state["time_us"]
        from ..api.contracts import SpikeEvent
        events = [
            SpikeEvent(start + step * 1_000, index, 0.15 * float(value) or 1e-9)
            for index, value in enumerate(vector) if value > 0
            for step in range(self.input_steps)
        ]
        if label is not None:
            teacher = len(self.labels) + self.labels.index(label)
            events.append(SpikeEvent(start + (self.input_steps - 1) * 1_000, teacher, 1.1))
        result = self.runtime.process_events(
            entity_id, events, self.duration_us,
            context_id=context_id, sequence=sequence,
        )
        counts = {name: 0 for name in self.labels}
        for event in result.observation.events:
            if event.neuron_id >= len(self.labels):
                counts[self.labels[event.neuron_id - len(self.labels)]] += 1
        total = sum(counts.values())
        probabilities = {name: count / total if total else 1 / len(self.labels) for name, count in counts.items()}
        winner = max(counts, key=counts.get) if total else None
        return AssociationResult(entity_id, context_id, probabilities, winner, counts, learn and label is not None)

    def checkpoint(self, entity_id: str, context_id: str = "default"):
        return self.runtime.checkpoint(entity_id, context_id)
