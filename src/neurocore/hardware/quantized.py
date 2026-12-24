"""Hardware-oriented fixed-point, sparse, event-routed neural execution contracts.

This is an executable software feasibility model, not a physical chip design.
All arithmetic in the recurrent state and local learning path is integer-based.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import count

import numpy as np


@dataclass(frozen=True)
class QuantizationConfig:
    weight_bits: int = 8
    state_bits: int = 24
    weight_scale: int = 100

    def __post_init__(self) -> None:
        if not 2 <= self.weight_bits <= 16 or not 8 <= self.state_bits <= 32 or self.weight_scale < 1:
            raise ValueError("unsupported fixed-point precision")

    @property
    def weight_bounds(self) -> tuple[int, int]:
        limit = 1 << (self.weight_bits - 1)
        return -limit, limit - 1

    def quantize(self, weights) -> np.ndarray:
        values = np.asarray(weights, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("weights must be finite")
        lower, upper = self.weight_bounds
        return np.clip(np.rint(values * self.weight_scale), lower, upper).astype(np.int16)


@dataclass(frozen=True)
class FixedPointSpike:
    time_tick: int
    neuron_id: int
    current: int = 1

    def __post_init__(self) -> None:
        if (
            isinstance(self.time_tick, bool) or not isinstance(self.time_tick, int) or self.time_tick < 0
            or isinstance(self.neuron_id, bool) or not isinstance(self.neuron_id, int) or self.neuron_id < 0
            or isinstance(self.current, bool) or not isinstance(self.current, int) or self.current == 0
        ):
            raise ValueError("invalid fixed-point spike")


@dataclass(frozen=True)
class SparseConnectivity:
    """CSR forward routing plus CSC indices for postsynaptic local learning."""

    neuron_count: int
    indptr: np.ndarray
    indices: np.ndarray
    reverse_indptr: np.ndarray
    reverse_indices: np.ndarray
    edge_ids_by_target: np.ndarray
    initial_weights_q: np.ndarray
    config: QuantizationConfig

    @classmethod
    def from_edges(cls, neuron_count: int, edges, config: QuantizationConfig | None = None):
        config = config or QuantizationConfig()
        if isinstance(neuron_count, bool) or not isinstance(neuron_count, int) or neuron_count < 1:
            raise ValueError("neuron_count must be positive")
        clean = []
        for edge in edges:
            if len(edge) != 3:
                raise ValueError("edges must contain pre, post, weight")
            pre, post, weight = int(edge[0]), int(edge[1]), float(edge[2])
            if not 0 <= pre < neuron_count or not 0 <= post < neuron_count:
                raise ValueError("edge neuron index is outside the network")
            clean.append((pre, post, weight))
        order = sorted(range(len(clean)), key=lambda index: clean[index][:2])
        pairs = [clean[index][:2] for index in order]
        indptr = np.zeros(neuron_count + 1, dtype=np.int32)
        for pre, _ in pairs:
            indptr[pre + 1] += 1
        np.cumsum(indptr, out=indptr)
        target_order = sorted(range(len(pairs)), key=lambda index: (pairs[index][1], pairs[index][0]))
        reverse_indptr = np.zeros(neuron_count + 1, dtype=np.int32)
        for _, post in pairs:
            reverse_indptr[post + 1] += 1
        np.cumsum(reverse_indptr, out=reverse_indptr)
        return cls(
            neuron_count, indptr,
            np.asarray([post for _, post in pairs], dtype=np.int32),
            reverse_indptr,
            np.asarray([pre for pre, _ in pairs], dtype=np.int32)[target_order],
            np.asarray(target_order, dtype=np.int32),
            config.quantize([clean[index][2] for index in order]), config,
        )

    @property
    def synapse_count(self) -> int:
        return len(self.indices)

    def outgoing(self, neuron_id: int) -> slice:
        return slice(int(self.indptr[neuron_id]), int(self.indptr[neuron_id + 1]))

    def incoming(self, neuron_id: int) -> np.ndarray:
        section = slice(int(self.reverse_indptr[neuron_id]), int(self.reverse_indptr[neuron_id + 1]))
        return self.edge_ids_by_target[section]


@dataclass(frozen=True)
class HardwareResourceEstimate:
    neurons: int
    synapses: int
    weight_bytes: int
    connectivity_bytes: int
    neuron_state_bytes: int
    learning_state_bytes: int
    dense_weight_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.weight_bytes + self.connectivity_bytes + self.neuron_state_bytes + self.learning_state_bytes


class FixedPointLIFCore:
    """Deterministic tick-based LIF core with sparse event routing and local STDP."""

    def __init__(
        self, connectivity: SparseConnectivity, *, threshold: int = 100,
        decay_shift: int = 5, refractory_ticks: int = 2,
        trace_decay_shift: int = 5, learning_shift: int = 4,
    ) -> None:
        if threshold < 1 or not 1 <= decay_shift <= 30 or refractory_ticks < 0 or not 1 <= trace_decay_shift <= 30 or not 1 <= learning_shift <= 30:
            raise ValueError("invalid fixed-point dynamics")
        self.connectivity = connectivity
        self.threshold = int(threshold)
        self.decay_shift = decay_shift
        self.refractory_ticks = refractory_ticks
        self.trace_decay_shift = trace_decay_shift
        self.learning_shift = learning_shift
        self.voltage = np.zeros(
            connectivity.neuron_count,
            dtype=np.int16 if connectivity.config.state_bits <= 16 else np.int32,
        )
        self.refractory = np.zeros(connectivity.neuron_count, dtype=np.int32)
        self.weights_q = connectivity.initial_weights_q.copy()
        self.pre_trace = np.zeros(connectivity.synapse_count, dtype=np.int32)
        self.post_trace = np.zeros(connectivity.synapse_count, dtype=np.int32)
        self.time_tick = 0
        self._queue = []
        self._sequence = count()

    def _presynaptic(self, neuron_id: int) -> None:
        section = self.connectivity.outgoing(neuron_id)
        updated = self.weights_q[section].astype(np.int32) - (self.post_trace[section] >> self.learning_shift)
        lower, upper = self.connectivity.config.weight_bounds
        self.weights_q[section] = np.clip(updated, lower, upper)
        self.pre_trace[section] += 16

    def _postsynaptic(self, neuron_id: int) -> None:
        edges = self.connectivity.incoming(neuron_id)
        updated = self.weights_q[edges].astype(np.int32) + (self.pre_trace[edges] >> self.learning_shift)
        lower, upper = self.connectivity.config.weight_bounds
        self.weights_q[edges] = np.clip(updated, lower, upper)
        self.post_trace[edges] += 16

    def _clip_weights(self) -> None:
        lower, upper = self.connectivity.config.weight_bounds
        np.clip(self.weights_q, lower, upper, out=self.weights_q)

    def step(self, events=(), duration_ticks: int = 1) -> tuple[FixedPointSpike, ...]:
        if isinstance(duration_ticks, bool) or not isinstance(duration_ticks, int) or duration_ticks < 1:
            raise ValueError("duration_ticks must be positive")
        end = self.time_tick + duration_ticks
        for event in events:
            if not isinstance(event, FixedPointSpike) or not self.time_tick <= event.time_tick < end:
                raise ValueError("event must be a FixedPointSpike inside the step interval")
            if event.neuron_id >= self.connectivity.neuron_count:
                raise ValueError("event neuron index is outside the network")
            heapq.heappush(self._queue, (event.time_tick, next(self._sequence), event.neuron_id, event.current))
        emitted = []
        for tick in range(self.time_tick, end):
            self.pre_trace -= self.pre_trace >> self.trace_decay_shift
            self.post_trace -= self.post_trace >> self.trace_decay_shift
            current = np.zeros(self.connectivity.neuron_count, dtype=np.int32)
            external = []
            while self._queue and self._queue[0][0] == tick:
                _, _, neuron_id, value = heapq.heappop(self._queue)
                current[neuron_id] += value
                external.append(neuron_id)
            for neuron_id in external:
                self._presynaptic(neuron_id)
            active = self.refractory == 0
            self.voltage[active] += current[active] - (self.voltage[active] >> self.decay_shift)
            self.voltage[~active] = 0
            fired = np.flatnonzero(active & (self.voltage >= self.threshold))
            for neuron_id in fired.tolist():
                self._presynaptic(neuron_id)
                self._postsynaptic(neuron_id)
            self._clip_weights()
            self.voltage[fired] = 0
            self.refractory = np.maximum(self.refractory - 1, 0)
            self.refractory[fired] = self.refractory_ticks
            for neuron_id in fired.tolist():
                emitted.append(FixedPointSpike(tick, neuron_id))
                section = self.connectivity.outgoing(neuron_id)
                for edge in range(section.start, section.stop):
                    weight = int(self.weights_q[edge])
                    if weight:
                        target = int(self.connectivity.indices[edge])
                        heapq.heappush(self._queue, (tick + 1, next(self._sequence), target, weight))
        self.time_tick = end
        return tuple(emitted)

    def resource_estimate(self) -> HardwareResourceEstimate:
        state_bytes = self.connectivity.config.state_bits // 8
        return HardwareResourceEstimate(
            self.connectivity.neuron_count, self.connectivity.synapse_count,
            self.weights_q.nbytes,
            sum(array.nbytes for array in (
                self.connectivity.indptr, self.connectivity.indices,
                self.connectivity.reverse_indptr, self.connectivity.reverse_indices,
                self.connectivity.edge_ids_by_target,
            )),
            self.voltage.nbytes + self.refractory.nbytes,
            self.pre_trace.nbytes + self.post_trace.nbytes,
            self.connectivity.neuron_count**2 * state_bytes,
        )

    def state(self) -> dict:
        """Serializable software checkpoint for deterministic feasibility experiments."""
        return {
            "time_tick": self.time_tick, "voltage": self.voltage.copy(),
            "refractory": self.refractory.copy(), "weights_q": self.weights_q.copy(),
            "pre_trace": self.pre_trace.copy(), "post_trace": self.post_trace.copy(),
            "pending_events": tuple(self._queue),
        }
