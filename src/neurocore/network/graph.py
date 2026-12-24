"""Validated network, plasticity, and homeostasis descriptions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from ..api.contracts import _identifier


@dataclass(frozen=True)
class HomeostasisConfig:
    """Exponential rate tracking with bounded adaptive spike thresholds."""

    target_rate_hz: float = 5.0
    rate_tau_us: int = 100_000
    adaptation_rate: float = 0.01
    minimum_threshold: float = 0.5
    maximum_threshold: float = 5.0

    def __post_init__(self) -> None:
        values = (self.target_rate_hz, self.adaptation_rate, self.minimum_threshold, self.maximum_threshold)
        if not all(isfinite(value) for value in values) or self.target_rate_hz <= 0 or self.adaptation_rate < 0:
            raise ValueError("invalid homeostasis target or adaptation rate")
        if self.rate_tau_us <= 0 or not 0 < self.minimum_threshold <= self.maximum_threshold:
            raise ValueError("invalid homeostasis time constant or threshold bounds")


@dataclass(frozen=True)
class PopulationSpec:
    name: str
    size: int
    tau_m_us: int = 20_000
    threshold: float = 1.0
    reset: float = 0.0
    refractory_us: int = 2_000
    leak: float = 0.0
    homeostasis: HomeostasisConfig | None = None

    def __post_init__(self) -> None:
        _identifier(self.name, "population name")
        if isinstance(self.size, bool) or not isinstance(self.size, int) or not 1 <= self.size <= 1_000_000:
            raise ValueError("population size must be in 1..1000000")
        if self.tau_m_us <= 0 or self.refractory_us < 0:
            raise ValueError("invalid membrane or refractory time")
        if not all(isfinite(value) for value in (self.threshold, self.reset, self.leak)) or self.threshold <= self.reset:
            raise ValueError("threshold must exceed reset and all values must be finite")
        if self.homeostasis and not self.homeostasis.minimum_threshold <= self.threshold <= self.homeostasis.maximum_threshold:
            raise ValueError("initial threshold must lie within homeostatic bounds")


@dataclass(frozen=True)
class STDPConfig:
    """Nearest-trace pair-based exponential STDP with fixed sign bounds."""

    a_plus: float = 0.01
    a_minus: float = 0.012
    tau_plus_us: int = 20_000
    tau_minus_us: int = 20_000
    minimum_weight: float = 0.0
    maximum_weight: float = 2.0
    reward_modulated: bool = False
    eligibility_tau_us: int = 200_000
    reward_scale: float = 1.0

    def __post_init__(self) -> None:
        values = (
            self.a_plus, self.a_minus, self.minimum_weight, self.maximum_weight,
            self.reward_scale,
        )
        if not all(isfinite(value) for value in values) or self.a_plus < 0 or self.a_minus < 0:
            raise ValueError("invalid STDP amplitudes or bounds")
        if self.tau_plus_us <= 0 or self.tau_minus_us <= 0 or self.minimum_weight > self.maximum_weight:
            raise ValueError("invalid STDP time constants or weight bounds")
        if self.eligibility_tau_us <= 0 or self.reward_scale < 0:
            raise ValueError("invalid eligibility time constant or reward scale")
        if self.minimum_weight < 0 < self.maximum_weight:
            raise ValueError("STDP bounds cannot change a synapse's sign")


@dataclass(frozen=True)
class ProjectionSpec:
    name: str
    pre: str
    post: str
    weight: float
    delay_us: int = 1_000
    pairs: tuple[tuple[int, int], ...] | None = None
    plasticity: STDPConfig | None = None

    def __post_init__(self) -> None:
        _identifier(self.name, "projection name")
        _identifier(self.pre, "pre")
        _identifier(self.post, "post")
        if not isfinite(self.weight) or self.delay_us < 0:
            raise ValueError("projection weight must be finite and delay non-negative")
        if self.plasticity and not self.plasticity.minimum_weight <= self.weight <= self.plasticity.maximum_weight:
            raise ValueError("initial synaptic weight is outside plasticity bounds")
        if self.pairs is not None:
            normalized = tuple((int(a), int(b)) for a, b in self.pairs)
            if len(set(normalized)) != len(normalized):
                raise ValueError("projection pairs must be unique")
            object.__setattr__(self, "pairs", normalized)


@dataclass(frozen=True)
class ReadoutSpec:
    name: str
    population: str
    mode: str = "rate_hz"

    def __post_init__(self) -> None:
        _identifier(self.name, "readout name")
        _identifier(self.population, "population")
        if self.mode not in {"rate_hz", "spike_count"}:
            raise ValueError("readout mode must be rate_hz or spike_count")


@dataclass(frozen=True)
class NetworkDescription:
    network_id: str
    populations: tuple[PopulationSpec, ...]
    projections: tuple[ProjectionSpec, ...] = ()
    readouts: tuple[ReadoutSpec, ...] = ()
    dt_us: int = 1_000
    seed: int = 0
    schema_version: int = 1
    provenance: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.network_id, "network_id")
        if self.schema_version != 1 or self.dt_us <= 0:
            raise ValueError("unsupported schema or invalid dt_us")
        names = [item.name for item in self.populations]
        if not names or len(set(names)) != len(names):
            raise ValueError("populations must have unique names")
        offsets: dict[str, int] = {}
        sizes: dict[str, int] = {}
        offset = 0
        for population in self.populations:
            offsets[population.name], sizes[population.name] = offset, population.size
            offset += population.size
        projection_names = [item.name for item in self.projections]
        if len(set(projection_names)) != len(projection_names):
            raise ValueError("projections must have unique names")
        for projection in self.projections:
            if projection.pre not in sizes or projection.post not in sizes:
                raise ValueError(f"unknown population in projection {projection.name}")
            if projection.pre == projection.post and projection.pairs is None:
                raise ValueError("recurrent projections require explicit pairs")
            if projection.pairs is not None:
                for pre, post in projection.pairs:
                    if not 0 <= pre < sizes[projection.pre] or not 0 <= post < sizes[projection.post]:
                        raise ValueError(f"projection {projection.name} contains an out-of-range pair")
        readout_names = [item.name for item in self.readouts]
        if len(set(readout_names)) != len(readout_names) or any(item.population not in sizes for item in self.readouts):
            raise ValueError("readouts must have unique names and known populations")
        object.__setattr__(self, "_offsets", offsets)
        object.__setattr__(self, "_sizes", sizes)
        object.__setattr__(self, "neuron_count", offset)

    @property
    def offsets(self) -> dict[str, int]:
        return dict(self._offsets)

    def population_slice(self, name: str) -> slice:
        start = self._offsets[name]
        return slice(start, start + self._sizes[name])

    def neuron_id(self, population: str, index: int) -> int:
        if not 0 <= index < self._sizes[population]:
            raise IndexError("population neuron index out of range")
        return self._offsets[population] + index

    def projection_pairs(self, projection: ProjectionSpec) -> Iterable[tuple[int, int]]:
        if projection.pairs is not None:
            for pre, post in projection.pairs:
                yield self.neuron_id(projection.pre, pre), self.neuron_id(projection.post, post)
            return
        for pre in range(self._sizes[projection.pre]):
            for post in range(self._sizes[projection.post]):
                yield self.neuron_id(projection.pre, pre), self.neuron_id(projection.post, post)
