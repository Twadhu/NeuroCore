"""Shared runtime lifecycle, deterministic sensory encoding, and entity isolation."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..api.contracts import BackendObservation, SensoryFrame, SpikeEvent
from ..backends.base import CompiledNetwork, NeuralBackend, RuntimeHandle
from ..network.graph import NetworkDescription


@dataclass(frozen=True)
class ChannelEncoder:
    """Map bounded scalar channels to Poisson-driven input populations."""

    rates_hz: Mapping[str, tuple[int, ...]]
    maximum_rate_hz: float = 100.0

    def __post_init__(self) -> None:
        if not self.rates_hz or self.maximum_rate_hz <= 0:
            raise ValueError("encoder requires channels and a positive maximum rate")
        if len(set(self.rates_hz)) != len(self.rates_hz):
            raise ValueError("encoder channels must be unique")
        for channel, neurons in self.rates_hz.items():
            if not channel or not neurons or len(set(neurons)) != len(neurons) or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in neurons):
                raise ValueError("encoder neuron identifiers must be unique non-negative integers")

    def encode(self, frame: SensoryFrame, duration_us: int, dt_us: int, rng: np.random.Generator) -> list[SpikeEvent]:
        if set(frame.channels) - set(self.rates_hz):
            raise ValueError("frame contains channels not present in the encoder")
        events: list[SpikeEvent] = []
        steps = duration_us // dt_us
        for channel, neurons in self.rates_hz.items():
            if channel not in frame.channels:
                continue
            value = frame.channels[channel]
            if value > 1:
                raise ValueError("encoder channel values must be in [0, 1]")
            probability = value * frame.quality * self.maximum_rate_hz * dt_us / 1_000_000
            for step in range(steps):
                fired = np.flatnonzero(rng.random(len(neurons)) < probability)
                for index in fired.tolist():
                    events.append(SpikeEvent(frame.timestamp_us + step * dt_us, neurons[index], channel=channel))
        return events


@dataclass(frozen=True)
class RuntimeResult:
    entity_id: str
    context_id: str
    sequence: int
    observation: BackendObservation


@dataclass
class _Session:
    handle: RuntimeHandle
    rng: np.random.Generator
    sequence: int = -1


class NeuralRuntime:
    """Owns independent persistent neural sessions over one compiled network."""

    def __init__(self, backend: NeuralBackend, description: NetworkDescription, encoder: ChannelEncoder, *, max_sessions: int = 64) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        for channel, neurons in encoder.rates_hz.items():
            if any(neuron >= description.neuron_count for neuron in neurons):
                raise ValueError(f"encoder channel {channel} addresses a neuron outside the network")
        self.backend = backend
        self.compiled: CompiledNetwork = backend.compile(description)
        self.encoder = encoder
        self.max_sessions = max_sessions
        self._sessions: dict[tuple[str, str], _Session] = {}

    @staticmethod
    def _seed(description: NetworkDescription, entity_id: str, context_id: str) -> int:
        digest = hashlib.sha256(f"{description.seed}:{entity_id}:{context_id}".encode()).digest()
        return int.from_bytes(digest[:8], "little")

    def open_session(self, entity_id: str, context_id: str = "default", checkpoint: Mapping[str, Any] | None = None) -> RuntimeHandle:
        key = (entity_id, context_id)
        if key in self._sessions:
            if checkpoint is not None:
                raise ValueError("cannot restore a checkpoint into an existing session")
            return self._sessions[key].handle
        if len(self._sessions) >= self.max_sessions:
            raise RuntimeError("runtime session capacity reached")
        neural_state = None
        rng_state = None
        sequence = -1
        if checkpoint is not None:
            required = {"schema", "version", "network_id", "entity_id", "context_id", "neural_state", "rng_state", "sequence"}
            if set(checkpoint) != required or checkpoint["schema"] != "neurocore.runtime-state" or checkpoint["version"] != 2:
                raise ValueError("unsupported runtime checkpoint")
            if checkpoint["network_id"] != self.compiled.description.network_id or (checkpoint["entity_id"], checkpoint["context_id"]) != key:
                raise ValueError("runtime checkpoint identity or network does not match")
            neural_state = checkpoint["neural_state"]
            rng_state = checkpoint["rng_state"]
            sequence = checkpoint["sequence"]
            if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < -1:
                raise ValueError("runtime checkpoint sequence is invalid")
        handle = self.backend.deploy(self.compiled, entity_id, context_id, neural_state)
        rng = np.random.default_rng(self._seed(self.compiled.description, entity_id, context_id))
        if rng_state is not None:
            rng.bit_generator.state = deepcopy(rng_state)
        self._sessions[key] = _Session(handle, rng, sequence)
        return handle

    def process(self, frame: SensoryFrame, duration_us: int | None = None) -> RuntimeResult:
        duration = self.compiled.description.dt_us if duration_us is None else duration_us
        session = self._sessions.get((frame.entity_id, frame.context_id))
        if session is None:
            self.open_session(frame.entity_id, frame.context_id)
            session = self._sessions[(frame.entity_id, frame.context_id)]
        if frame.sequence <= session.sequence:
            raise ValueError("frame sequence must increase within each session")
        state = self.backend.read_state(session.handle)
        if frame.timestamp_us != state["time_us"]:
            raise ValueError("frame timestamp must equal the session neural time")
        events = self.encoder.encode(frame, duration, self.compiled.description.dt_us, session.rng)
        observation = self.backend.step(session.handle, events, duration)
        session.sequence = frame.sequence
        return RuntimeResult(frame.entity_id, frame.context_id, frame.sequence, observation)

    def process_events(
        self,
        entity_id: str,
        events: Iterable[SpikeEvent],
        duration_us: int,
        *,
        context_id: str = "default",
        sequence: int = 0,
    ) -> RuntimeResult:
        """Advance a session with application-encoded events, bypassing ChannelEncoder."""
        key = (entity_id, context_id)
        if key not in self._sessions:
            self.open_session(entity_id, context_id)
        session = self._sessions[key]
        if sequence <= session.sequence:
            raise ValueError("event sequence must increase within each session")
        observation = self.backend.step(session.handle, events, duration_us)
        session.sequence = sequence
        return RuntimeResult(entity_id, context_id, sequence, observation)

    def checkpoint(self, entity_id: str, context_id: str = "default") -> Mapping[str, Any]:
        session = self._sessions[(entity_id, context_id)]
        return {
            "schema": "neurocore.runtime-state",
            "version": 2,
            "network_id": self.compiled.description.network_id,
            "entity_id": entity_id,
            "context_id": context_id,
            "neural_state": self.backend.read_state(session.handle),
            "rng_state": deepcopy(session.rng.bit_generator.state),
            "sequence": session.sequence,
        }

    def set_learning(self, entity_id: str, enabled: bool, context_id: str = "default") -> None:
        self.backend.set_learning(self._handle(entity_id, context_id), enabled)

    def weights(self, entity_id: str, context_id: str = "default") -> dict[str, np.ndarray]:
        return self.backend.weights(self._handle(entity_id, context_id))

    def learning_history(self, entity_id: str, context_id: str = "default") -> tuple[dict[str, Any], ...]:
        return self.backend.learning_history(self._handle(entity_id, context_id))

    def apply_reward(
        self, entity_id: str, reward: float | Mapping[int, float], *,
        context_id: str = "default", trusted: bool = False,
    ) -> Mapping[str, float]:
        return self.backend.apply_reward(
            self._handle(entity_id, context_id), reward, trusted=trusted,
        )

    def reset_activity(self, entity_id: str, context_id: str = "default") -> None:
        self.backend.reset_activity(self._handle(entity_id, context_id))

    def reset(self, entity_id: str, context_id: str = "default") -> None:
        key = (entity_id, context_id)
        self.backend.reset(self._handle(entity_id, context_id))
        session = self._sessions[key]
        session.rng = np.random.default_rng(self._seed(self.compiled.description, entity_id, context_id))
        session.sequence = -1

    def close_session(self, entity_id: str, context_id: str = "default") -> None:
        key = (entity_id, context_id)
        self.backend.close(self._handle(entity_id, context_id))
        del self._sessions[key]

    def close(self) -> None:
        for entity_id, context_id in list(self._sessions):
            self.close_session(entity_id, context_id)

    def _handle(self, entity_id: str, context_id: str) -> RuntimeHandle:
        try:
            return self._sessions[(entity_id, context_id)].handle
        except KeyError as exc:
            raise ValueError("unknown runtime session") from exc
