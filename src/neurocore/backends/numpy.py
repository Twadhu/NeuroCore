"""Persistent signed LIF networks with pair-based STDP and homeostasis."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import count
from math import exp, isfinite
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
CHECKPOINT_VERSION = 3


@dataclass
class _State:
    compiled: CompiledNetwork
    handle: RuntimeHandle
    voltage: np.ndarray
    refractory_us: np.ndarray
    thresholds: np.ndarray
    pre_trace: dict[str, np.ndarray]
    post_trace: dict[str, np.ndarray]
    rates_hz: np.ndarray
    weights: dict[str, np.ndarray]
    initial_weights: dict[str, np.ndarray]
    eligibility: dict[str, np.ndarray]
    modulation: np.ndarray
    time_us: int = 0
    queue: EventQueue = field(default_factory=EventQueue)
    learning_enabled: bool = True
    history: list[dict[str, Any]] = field(default_factory=list)
    closed: bool = False


class NumpyBackend(NeuralBackend):
    """NumPy reference backend; learning is local to each deployed handle."""

    def __init__(self, *, history_limit: int = 10_000) -> None:
        if history_limit < 1:
            raise ValueError("history_limit must be positive")
        self.history_limit = history_limit
        self._states: dict[int, _State] = {}
        self._ids = count(1)

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(True, True, True, True, True, True)

    def compile(self, description: NetworkDescription) -> CompiledNetwork:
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
        handle = RuntimeHandle(next(self._ids), entity_id, context_id)
        n = compiled.description.neuron_count
        weights = {
            projection.name: np.full(len(tuple(compiled.description.projection_pairs(projection))), projection.weight)
            for projection in compiled.description.projections
        }
        state = _State(
            compiled, handle, np.zeros(n), np.zeros(n, dtype=np.int64),
            np.concatenate([np.full(p.size, p.threshold) for p in compiled.description.populations]),
            {name: np.zeros(len(value)) for name, value in weights.items()},
            {name: np.zeros(len(value)) for name, value in weights.items()},
            np.zeros(n), weights,
            {name: value.copy() for name, value in weights.items()},
            {name: np.zeros(len(value)) for name, value in weights.items()},
            np.zeros(n),
        )
        self._states[handle.handle_id] = state
        if checkpoint is not None:
            self._restore(state, checkpoint)
        return handle

    def _state(self, handle: RuntimeHandle) -> _State:
        try:
            state = self._states[handle.handle_id]
        except KeyError as exc:
            raise ValueError("unknown runtime handle") from exc
        if state.closed or state.handle != handle:
            raise ValueError("runtime handle is closed or invalid")
        return state

    def set_learning(self, handle: RuntimeHandle, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a boolean")
        self._state(handle).learning_enabled = enabled

    def weights(self, handle: RuntimeHandle) -> dict[str, np.ndarray]:
        return {name: value.copy() for name, value in self._state(handle).weights.items()}

    def learning_history(self, handle: RuntimeHandle) -> tuple[dict[str, Any], ...]:
        return tuple(dict(record, weight_changes=dict(record["weight_changes"])) for record in self._state(handle).history)

    def apply_reward(
        self, handle: RuntimeHandle, reward: float | Mapping[int, float], *, trusted: bool = False,
    ) -> dict[str, float]:
        """Convert pending eligibility into bounded weights using verified feedback."""
        state = self._state(handle)
        if not trusted:
            raise ValueError("reward requires a trusted outcome")
        modulation = np.zeros(state.compiled.description.neuron_count)
        if isinstance(reward, Mapping):
            for neuron_id, value in reward.items():
                if isinstance(neuron_id, bool) or not isinstance(neuron_id, int) or not 0 <= neuron_id < len(modulation):
                    raise ValueError("reward neuron_id is outside the network")
                if not isfinite(value) or not -1 <= value <= 1:
                    raise ValueError("reward values must be finite and in [-1, 1]")
                modulation[neuron_id] = value
        else:
            if not isfinite(reward) or not -1 <= reward <= 1:
                raise ValueError("reward must be finite and in [-1, 1]")
            modulation.fill(reward)
        state.modulation = modulation
        changes: dict[str, float] = {}
        if not state.learning_enabled or not np.any(modulation):
            return changes
        for spec, _, post_ids in self._projections(state.compiled.description):
            config = spec.plasticity
            if config is None or not config.reward_modulated:
                continue
            update = config.reward_scale * state.eligibility[spec.name] * modulation[post_ids]
            if np.any(update):
                weights = state.weights[spec.name]
                weights[:] = np.clip(weights + update, config.minimum_weight, config.maximum_weight)
                state.eligibility[spec.name] *= 0.0
                changes[spec.name] = float(np.abs(update).sum())
        state.history.append({
            "time_us": state.time_us, "weight_changes": changes,
            "mean_rate_hz": float(state.rates_hz.mean()),
            "max_rate_hz": float(state.rates_hz.max()),
            "mean_threshold": float(state.thresholds.mean()),
            "learning_enabled": state.learning_enabled,
            "reward": float(modulation.sum()),
        })
        del state.history[:-self.history_limit]
        return changes

    def _projections(self, description: NetworkDescription) -> list[tuple[Any, np.ndarray, np.ndarray]]:
        result = []
        for spec in description.projections:
            pairs = np.asarray(tuple(description.projection_pairs(spec)), dtype=np.int64).reshape(-1, 2)
            result.append((spec, pairs[:, 0], pairs[:, 1]))
        return result

    def _apply_stdp(self, state: _State, projections: list, fired: np.ndarray, *, pre: bool, post: bool) -> dict[str, float]:
        changes: dict[str, float] = {}
        if not state.learning_enabled or not len(fired):
            return changes
        for spec, pre_ids, post_ids in projections:
            if spec.plasticity is None:
                continue
            weights = state.weights[spec.name]
            update = np.zeros(len(weights))
            if pre:
                mask = np.isin(pre_ids, fired)
                update[mask] -= spec.plasticity.a_minus * state.post_trace[spec.name][mask]
            if post:
                mask = np.isin(post_ids, fired)
                update[mask] += spec.plasticity.a_plus * state.pre_trace[spec.name][mask]
            if np.any(update):
                if spec.plasticity.reward_modulated:
                    state.eligibility[spec.name] += update
                else:
                    weights[:] = np.clip(weights + update, spec.plasticity.minimum_weight, spec.plasticity.maximum_weight)
                    changes[spec.name] = changes.get(spec.name, 0.0) + float(np.abs(update).sum())
            if pre:
                state.pre_trace[spec.name][np.isin(pre_ids, fired)] += 1.0
            if post:
                state.post_trace[spec.name][np.isin(post_ids, fired)] += 1.0
        return changes

    @staticmethod
    def _merge_changes(target: dict[str, float], source: dict[str, float]) -> None:
        for name, value in source.items():
            target[name] = target.get(name, 0.0) + value

    def step(self, handle: RuntimeHandle, events: Iterable[SpikeEvent], duration_us: int) -> BackendObservation:
        state = self._state(handle)
        description = state.compiled.description
        if isinstance(duration_us, bool) or not isinstance(duration_us, int) or duration_us <= 0 or duration_us % description.dt_us:
            raise ValueError("duration_us must be a positive multiple of the network dt_us")
        start, end = state.time_us, state.time_us + duration_us
        for event in events:
            if not isinstance(event, SpikeEvent) or not start <= event.time_us < end:
                raise ValueError("events must be SpikeEvent objects inside the step interval")
            if event.neuron_id >= description.neuron_count:
                raise ValueError("event neuron_id is outside the network")
            state.queue.push(event)

        decay = np.array([exp(-description.dt_us / p.tau_m_us) for p in description.populations for _ in range(p.size)])
        reset = np.concatenate([np.full(p.size, p.reset) for p in description.populations])
        leak = np.concatenate([np.full(p.size, p.leak) for p in description.populations])
        refractory = np.concatenate([np.full(p.size, p.refractory_us, dtype=np.int64) for p in description.populations])
        rate_tau = np.concatenate([np.full(p.size, p.homeostasis.rate_tau_us if p.homeostasis else 100_000) for p in description.populations])
        alpha = 1 - np.exp(-description.dt_us / rate_tau)
        target = np.concatenate([np.full(p.size, p.homeostasis.target_rate_hz if p.homeostasis else 0.0) for p in description.populations])
        adaptation = np.concatenate([np.full(p.size, p.homeostasis.adaptation_rate if p.homeostasis else 0.0) for p in description.populations])
        minimum = np.concatenate([np.full(p.size, p.homeostasis.minimum_threshold if p.homeostasis else p.threshold) for p in description.populations])
        maximum = np.concatenate([np.full(p.size, p.homeostasis.maximum_threshold if p.homeostasis else p.threshold) for p in description.populations])
        trace_decay_plus = {
            spec.name: exp(-description.dt_us / spec.plasticity.tau_plus_us)
            for spec in description.projections if spec.plasticity
        }
        trace_decay_minus = {
            spec.name: exp(-description.dt_us / spec.plasticity.tau_minus_us)
            for spec in description.projections if spec.plasticity
        }
        eligibility_decay = {
            spec.name: exp(-description.dt_us / spec.plasticity.eligibility_tau_us)
            for spec in description.projections
            if spec.plasticity and spec.plasticity.reward_modulated
        }
        projections = self._projections(description)
        emitted: list[SpikeEvent] = []
        counts = np.zeros(description.neuron_count, dtype=np.int64)
        step_changes: dict[str, float] = {}

        for tick in range(start + description.dt_us, end + description.dt_us, description.dt_us):
            # Traces are projection-local, so overlapping projections cannot
            # contaminate one another's eligibility dynamics.
            for spec, _, _ in projections:
                if spec.plasticity:
                    state.pre_trace[spec.name] *= trace_decay_plus[spec.name]
                    state.post_trace[spec.name] *= trace_decay_minus[spec.name]
                    if spec.name in eligibility_decay:
                        state.eligibility[spec.name] *= eligibility_decay[spec.name]
            current = np.zeros(description.neuron_count)
            due = state.queue.pop_due(tick)
            for event in due:
                current[event.neuron_id] += event.weight
                if event.channel is None or not event.channel.startswith("_synapse:"):
                    self._merge_changes(step_changes, self._apply_stdp(state, projections, np.array([event.neuron_id]), pre=True, post=False))
            active = state.refractory_us <= 0
            state.voltage = np.where(active, state.voltage * decay + current + leak * description.dt_us / 1_000_000, reset)
            fired = np.flatnonzero(active & (state.voltage >= state.thresholds))
            self._merge_changes(step_changes, self._apply_stdp(state, projections, fired, pre=True, post=True))
            state.voltage[fired] = reset[fired]
            state.refractory_us = np.maximum(state.refractory_us - description.dt_us, 0)
            state.refractory_us[fired] = refractory[fired]
            instantaneous = np.bincount(fired, minlength=description.neuron_count) / (description.dt_us / 1_000_000)
            state.rates_hz += alpha * (instantaneous - state.rates_hz)
            if state.learning_enabled:
                state.thresholds = np.clip(
                    state.thresholds + adaptation * (state.rates_hz - target) / np.maximum(target, 1.0) * description.dt_us / rate_tau,
                    minimum, maximum,
                )
            for neuron_id in fired.tolist():
                emitted.append(SpikeEvent(tick, int(neuron_id)))
                counts[neuron_id] += 1
                for spec, pre_ids, post_ids in projections:
                    indices = np.flatnonzero(pre_ids == neuron_id)
                    for index in indices.tolist():
                        weight = float(state.weights[spec.name][index])
                        if weight != 0:
                            state.queue.push(SpikeEvent(tick + spec.delay_us, int(post_ids[index]), weight, f"_synapse:{spec.name}"))
        state.time_us = end
        readouts: dict[str, NeuralReadout] = {}
        seconds = duration_us / 1_000_000
        for spec in description.readouts:
            selected = counts[description.population_slice(spec.population)]
            value = float(selected.sum())
            score = value / selected.size / seconds if spec.mode == "rate_hz" else value
            readouts[spec.name] = NeuralReadout(spec.name, {spec.population: score}, int(selected.sum()), start, end)
        record = {
            "time_us": end,
            "weight_changes": step_changes,
            "mean_rate_hz": float(state.rates_hz.mean()),
            "max_rate_hz": float(state.rates_hz.max()),
            "mean_threshold": float(state.thresholds.mean()),
            "learning_enabled": state.learning_enabled,
        }
        state.history.append(record)
        del state.history[:-self.history_limit]
        stability = {key: record[key] for key in ("mean_rate_hz", "max_rate_hz", "mean_threshold")}
        return BackendObservation(start, end, tuple(emitted), readouts, stability)

    def reset_activity(self, handle: RuntimeHandle) -> None:
        """Start an independent trial without erasing learned or temporal state."""
        state = self._state(handle)
        state.voltage.fill(0)
        state.refractory_us.fill(0)
        state.queue = EventQueue()
        for traces in (state.pre_trace, state.post_trace, state.eligibility):
            for value in traces.values():
                value.fill(0)

    def reset(self, handle: RuntimeHandle) -> None:
        state = self._state(handle)
        for array in (state.voltage, state.refractory_us, state.rates_hz):
            array.fill(0)
        for traces in (state.pre_trace, state.post_trace, state.eligibility):
            for value in traces.values():
                value.fill(0)
        state.modulation.fill(0)
        state.thresholds = np.concatenate([np.full(p.size, p.threshold) for p in state.compiled.description.populations])
        state.weights = {name: value.copy() for name, value in state.initial_weights.items()}
        state.time_us = 0
        state.queue = EventQueue()
        state.history.clear()

    def read_state(self, handle: RuntimeHandle) -> Mapping[str, Any]:
        state = self._state(handle)
        return {
            "schema": CHECKPOINT_SCHEMA, "version": CHECKPOINT_VERSION,
            "network_id": state.compiled.description.network_id,
            "entity_id": handle.entity_id, "context_id": handle.context_id,
            "time_us": state.time_us, "voltage": state.voltage.copy(),
            "refractory_us": state.refractory_us.copy(), "thresholds": state.thresholds.copy(),
            "pre_trace": {name: value.copy() for name, value in state.pre_trace.items()},
            "post_trace": {name: value.copy() for name, value in state.post_trace.items()},
            "eligibility": {name: value.copy() for name, value in state.eligibility.items()},
            "modulation": state.modulation.copy(),
            "rates_hz": state.rates_hz.copy(), "weights": self.weights(handle),
            "pending_events": self._pending(state), "event_sequence": state.queue.next_sequence,
            "learning_enabled": state.learning_enabled,
            "history": tuple(dict(row, weight_changes=dict(row["weight_changes"])) for row in state.history),
        }

    @staticmethod
    def _pending(state: _State) -> tuple[SpikeEvent, ...]:
        return tuple(row[3] for row in sorted(state.queue._heap))

    def _restore(self, state: _State, checkpoint: Mapping[str, Any]) -> None:
        description = state.compiled.description
        required = {
            "schema", "version", "network_id", "entity_id", "context_id", "time_us", "voltage",
            "refractory_us", "thresholds", "pre_trace", "post_trace", "rates_hz", "weights",
            "pending_events", "event_sequence", "learning_enabled", "history",
        }
        version = checkpoint["version"]
        if version == CHECKPOINT_VERSION:
            required |= {"eligibility", "modulation"}
        if set(checkpoint) != required or checkpoint["schema"] != CHECKPOINT_SCHEMA or version not in (2, CHECKPOINT_VERSION):
            raise ValueError("unsupported neural checkpoint")
        if checkpoint["network_id"] != description.network_id:
            raise ValueError("checkpoint network does not match")
        arrays = {}
        for name in ("voltage", "refractory_us", "thresholds", "rates_hz"):
            arrays[name] = np.asarray(checkpoint[name], dtype=np.int64 if name == "refractory_us" else float)
            if arrays[name].shape != (description.neuron_count,) or not np.all(np.isfinite(arrays[name])):
                raise ValueError(f"checkpoint {name} has invalid shape or values")
        if np.any(arrays["refractory_us"] < 0) or np.any(arrays["rates_hz"] < 0):
            raise ValueError("checkpoint contains invalid state")
        if set(checkpoint["weights"]) != set(state.weights):
            raise ValueError("checkpoint projections do not match")
        for name, target in state.weights.items():
            value = np.asarray(checkpoint["weights"][name], dtype=float)
            if value.shape != target.shape or not np.all(np.isfinite(value)):
                raise ValueError("checkpoint weights have invalid shape or values")
            state.weights[name] = value.copy()
        for trace_name in ("pre_trace", "post_trace"):
            if set(checkpoint[trace_name]) != set(state.weights):
                raise ValueError(f"checkpoint {trace_name} projections do not match")
            for name, target in getattr(state, trace_name).items():
                value = np.asarray(checkpoint[trace_name][name], dtype=float)
                if value.shape != target.shape or not np.all(np.isfinite(value)) or np.any(value < 0):
                    raise ValueError(f"checkpoint {trace_name} has invalid shape or values")
                getattr(state, trace_name)[name] = value.copy()
        if version == CHECKPOINT_VERSION:
            if set(checkpoint["eligibility"]) != set(state.eligibility):
                raise ValueError("checkpoint eligibility projections do not match")
            for name, target in state.eligibility.items():
                value = np.asarray(checkpoint["eligibility"][name], dtype=float)
                if value.shape != target.shape or not np.all(np.isfinite(value)):
                    raise ValueError("checkpoint eligibility has invalid shape or values")
                state.eligibility[name] = value.copy()
            modulation = np.asarray(checkpoint["modulation"], dtype=float)
            if modulation.shape != (description.neuron_count,) or not np.all(np.isfinite(modulation)) or np.any(np.abs(modulation) > 1):
                raise ValueError("checkpoint modulation has invalid shape or values")
            state.modulation = modulation.copy()
        state.voltage = arrays["voltage"].copy()
        state.refractory_us = arrays["refractory_us"].copy()
        state.thresholds = arrays["thresholds"].copy()
        state.rates_hz = arrays["rates_hz"].copy()
        state.time_us = int(checkpoint["time_us"])
        if state.time_us < 0 or not isinstance(checkpoint["learning_enabled"], bool):
            raise ValueError("checkpoint time or learning control is invalid")
        state.learning_enabled = checkpoint["learning_enabled"]
        state.queue = EventQueue(checkpoint["pending_events"], next_sequence=int(checkpoint["event_sequence"]))
        state.history = [dict(row, weight_changes=dict(row["weight_changes"])) for row in checkpoint["history"]]

    def close(self, handle: RuntimeHandle) -> None:
        self._state(handle).closed = True
