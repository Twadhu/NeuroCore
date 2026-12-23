"""Backend-neutral data contracts for neural and application runtimes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType


def _identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(f"{name} must contain 1..128 non-blank characters")
    return value


def _time(value: int, name: str = "timestamp_us") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class SpikeEvent:
    """A timestamped spike addressed by its global neuron identifier."""

    time_us: int
    neuron_id: int
    weight: float = 1.0
    channel: str | None = None

    def __post_init__(self) -> None:
        _time(self.time_us, "time_us")
        if isinstance(self.neuron_id, bool) or not isinstance(self.neuron_id, int) or self.neuron_id < 0:
            raise ValueError("neuron_id must be a non-negative integer")
        if not isfinite(self.weight) or self.weight == 0:
            raise ValueError("weight must be finite and non-zero")
        if self.channel is not None:
            _identifier(self.channel, "channel")


@dataclass(frozen=True)
class SensoryFrame:
    """Application-neutral observations; values must be finite and non-negative."""

    entity_id: str
    context_id: str
    timestamp_us: int
    channels: Mapping[str, float]
    quality: float = 1.0
    sequence: int = 0
    provenance: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _identifier(self.entity_id, "entity_id")
        _identifier(self.context_id, "context_id")
        _time(self.timestamp_us)
        _time(self.sequence, "sequence")
        if not self.channels:
            raise ValueError("channels cannot be empty")
        clean: dict[str, float] = {}
        for name, value in self.channels.items():
            _identifier(name, "channel name")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError("channel values must be finite and non-negative")
            clean[name] = float(value)
        if not isfinite(self.quality) or not 0 <= self.quality <= 1:
            raise ValueError("quality must be in [0, 1]")
        object.__setattr__(self, "channels", MappingProxyType(clean))
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))


@dataclass(frozen=True)
class NeuralReadout:
    """A neural observation, never an approved control or maintenance action."""

    name: str
    scores: Mapping[str, float]
    spike_count: int
    start_us: int
    end_us: int

    def __post_init__(self) -> None:
        _identifier(self.name, "name")
        _time(self.start_us, "start_us")
        _time(self.end_us, "end_us")
        if self.end_us < self.start_us or self.spike_count < 0:
            raise ValueError("invalid readout interval or spike count")
        object.__setattr__(self, "scores", MappingProxyType(dict(self.scores)))


@dataclass(frozen=True)
class BackendCapabilities:
    event_driven: bool
    recurrent_state: bool
    stdp: bool
    homeostasis: bool
    deterministic_replay: bool
    state_export: bool
    hardware_targets: tuple[str, ...] = ()


@dataclass(frozen=True)
class BackendObservation:
    start_us: int
    end_us: int
    events: tuple[SpikeEvent, ...]
    readouts: Mapping[str, NeuralReadout]
    stability: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "readouts", MappingProxyType(dict(self.readouts)))
        object.__setattr__(self, "stability", MappingProxyType(dict(self.stability)))
