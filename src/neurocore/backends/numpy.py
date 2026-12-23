"""Dependency-light persistent LIF backend using deterministic NumPy operations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import count
from math import exp
from typing import Any

import numpy as np

from ..api.contracts import (
    BackendCapabilities,
    BackendObservation,
    NeuralReadout,
    SpikeEvent,
    _identifier,
)
from ..network.events import EventQueue
from ..network.graph import NetworkDescription
from .base import CompiledNetwork, NeuralBackend, RuntimeHandle

CHECKPOINT_SCHEMA = "neurocore.numpy-lif-state"
CHECKPOINT_VERSION = 1


@dataclass
class _State:
    compiled: CompiledNetwork
    handle: RuntimeHandle
    voltage: np.ndarray
    refractory_us: np.ndarray
    time_us: int = 0
    queue: EventQueue | None = None
    closed: bool = False


class NumpyBackend(NeuralBackend):
    """Persistent recurrent LIF simulation; STDP and homeostasis are not implied."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            event_driven=True,
            recurrent_state=True,
            stdp=False,
            homeostasis=False,
            deterministic_replay=True,
            state_export=True,
        )

    def compile(self, description: NetworkDescription) -> CompiledNetwork:
        # Validate recurrent topology at compile time rather than during deployment.
        for projection in description.projections:
            tuple(description.projection_pairs(projection))
        return CompiledNetwork(description, "numpy")

    def deploy(
        self,
        compiled: CompiledNetwork,
        entity_id: str,
        context_id: str = "default",
        checkpoint: Mapping[str, Any] | None = None,
    ) -> RuntimeHandle:
        if not isinstance(compiled, CompiledNetwork) or compiled.backend_name != "numpy":
            raise ValueError("compiled network does not belong to the NumPy backend")
        _identifier(entity_id, "entity_id")
        _identifier(context_id, "context_id")
        if not hasattr(self, "_states"):
            self._states: dict[int, _State] = {}
            self._ids = count(1)
        handle = RuntimeHandle(next(self._ids), entity_id, context_id)
        n = compiled.description.neuron_count
        state = _State(compiled, handle, np.zeros(n), np.zeros(n, dtype=np.int64), queue=EventQueue())
        self._states[handle.handle_id] = state
        if checkpoint is not None:
            self._restore(state, checkpoint)
        return handle

    def _state(self, handle: RuntimeHandle) -> _State:
        try:
            state = self._states[handle.handle_id]
        except (AttributeError, KeyError) as exc:
            raise ValueError("unknown runtime handle") from exc
        if state.closed or state.handle != handle:
            raise ValueError("runtime handle is closed or invalid")
        return state

    def step(self, handle: RuntimeHandle, events: Iterable[SpikeEvent], duration_us: int) -> BackendObservation:
        state = self._state(handle)
        description = state.compiled.description
        if isinstance(duration_us, bool) or not isinstance(duration_us, int) or duration_us <= 0 or duration_us % description.dt_us:
            raise ValueError("duration_us must be a positive multiple of the network dt_us")
        start, end = state.time_us, state.time_us + duration_us
        incoming = list(events)
        for event in incoming:
            if not isinstance(event, SpikeEvent) or not start <= event.time_us < end:
                raise ValueError("events must be SpikeEvent objects inside the step interval")
            if event.neuron_id >= description.neuron_count:
                raise ValueError("event neuron_id is outside the network")
            state.queue.push(event)

        decay = np.array([
            exp(-description.dt_us / population.tau_m_us)
            for population in description.populations
            for _ in range(population.size)
        ])
        threshold = np.concatenate([np.full(p.size, p.threshold) for p in description.populations])
        reset = np.concatenate([np.full(p.size, p.reset) for p in description.populations])
        leak = np.concatenate([np.full(p.size, p.leak) for p in description.populations])
        refractory = np.concatenate([np.full(p.size, p.refractory_us, dtype=np.int64) for p in description.populations])
        projections = [
            (tuple(description.projection_pairs(spec)), spec.weight, spec.delay_us)
            for spec in description.projections
        ]
        emitted: list[SpikeEvent] = []
        counts = np.zeros(description.neuron_count, dtype=np.int64)

        for tick in range(start + description.dt_us, end + description.dt_us, description.dt_us):
            current = np.zeros(description.neuron_count)
            for event in state.queue.pop_due(tick):
                current[event.neuron_id] += event.weight
            active = state.refractory_us <= 0
            state.voltage = np.where(active, state.voltage * decay + current + leak * description.dt_us / 1_000_000, reset)
            fired = np.flatnonzero(active & (state.voltage >= threshold))
            state.voltage[fired] = reset[fired]
            state.refractory_us = np.maximum(state.refractory_us - description.dt_us, 0)
            state.refractory_us[fired] = refractory[fired]
            for neuron_id in fired.tolist():
                event = SpikeEvent(tick, int(neuron_id))
                emitted.append(event)
                counts[neuron_id] += 1
                for pairs, weight, delay_us in projections:
                    for pre, post in pairs:
                        if pre == neuron_id:
                            state.queue.push(SpikeEvent(tick + delay_us, post, weight))
        state.time_us = end
        readouts: dict[str, NeuralReadout] = {}
        seconds = duration_us / 1_000_000
        for spec in description.readouts:
            selected = counts[description.population_slice(spec.population)]
            value = float(selected.sum())
            score = value / selected.size / seconds if spec.mode == "rate_hz" else value
            readouts[spec.name] = NeuralReadout(spec.name, {spec.population: score}, int(selected.sum()), start, end)
        return BackendObservation(start, end, tuple(emitted), readouts)

    def reset(self, handle: RuntimeHandle) -> None:
        state = self._state(handle)
        state.voltage.fill(0)
        state.refractory_us.fill(0)
        state.time_us = 0
        state.queue = EventQueue()

    def read_state(self, handle: RuntimeHandle) -> Mapping[str, Any]:
        state = self._state(handle)
        return {
            "schema": CHECKPOINT_SCHEMA,
            "version": CHECKPOINT_VERSION,
            "network_id": state.compiled.description.network_id,
            "entity_id": handle.entity_id,
            "context_id": handle.context_id,
            "time_us": state.time_us,
            "voltage": state.voltage.copy(),
            "refractory_us": state.refractory_us.copy(),
            "pending_events": self._pending(state),
        }

    @staticmethod
    def _pending(state: _State) -> tuple[SpikeEvent, ...]:
        # Accessing the private heap here avoids mutating state during export.
        return tuple(row[3] for row in sorted(state.queue._heap))

    def _restore(self, state: _State, checkpoint: Mapping[str, Any]) -> None:
        description = state.compiled.description
        required = {"schema", "version", "network_id", "entity_id", "context_id", "time_us", "voltage", "refractory_us", "pending_events"}
        if set(checkpoint) != required or checkpoint["schema"] != CHECKPOINT_SCHEMA or checkpoint["version"] != CHECKPOINT_VERSION:
            raise ValueError("unsupported neural checkpoint")
        if checkpoint["network_id"] != description.network_id:
            raise ValueError("checkpoint network does not match")
        voltage = np.asarray(checkpoint["voltage"], dtype=float)
        refractory = np.asarray(checkpoint["refractory_us"], dtype=np.int64)
        if voltage.shape != (description.neuron_count,) or refractory.shape != voltage.shape:
            raise ValueError("checkpoint state has the wrong shape")
        if not np.all(np.isfinite(voltage)) or np.any(refractory < 0):
            raise ValueError("checkpoint contains invalid state")
        state.voltage, state.refractory_us = voltage.copy(), refractory.copy()
        state.time_us = int(checkpoint["time_us"])
        if state.time_us < 0:
            raise ValueError("checkpoint time is invalid")
        state.queue = EventQueue(checkpoint["pending_events"])

    def close(self, handle: RuntimeHandle) -> None:
        self._state(handle).closed = True
