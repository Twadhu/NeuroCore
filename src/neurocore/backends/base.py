"""Execution contract shared by simulation and future neuromorphic backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ..api.contracts import BackendCapabilities, BackendObservation, SpikeEvent
from ..network.graph import NetworkDescription


@dataclass(frozen=True)
class CompiledNetwork:
    description: NetworkDescription
    backend_name: str


@dataclass(frozen=True)
class RuntimeHandle:
    handle_id: int
    entity_id: str
    context_id: str


class NeuralBackend(ABC):
    """A backend owns neural state, but never application safety or actuation."""

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities: ...

    @abstractmethod
    def compile(self, description: NetworkDescription) -> CompiledNetwork: ...

    @abstractmethod
    def deploy(
        self,
        compiled: CompiledNetwork,
        entity_id: str,
        context_id: str = "default",
        checkpoint: Mapping[str, Any] | None = None,
    ) -> RuntimeHandle: ...

    @abstractmethod
    def step(
        self,
        handle: RuntimeHandle,
        events: Iterable[SpikeEvent],
        duration_us: int,
    ) -> BackendObservation: ...

    def reset_activity(self, handle: RuntimeHandle) -> None:
        raise NotImplementedError("this backend does not support transient activity reset")

    @abstractmethod
    def reset(self, handle: RuntimeHandle) -> None: ...

    @abstractmethod
    def read_state(self, handle: RuntimeHandle) -> Mapping[str, Any]: ...

    @abstractmethod
    def close(self, handle: RuntimeHandle) -> None: ...

    def set_learning(self, handle: RuntimeHandle, enabled: bool) -> None:
        raise NotImplementedError("this backend does not support learning controls")

    def weights(self, handle: RuntimeHandle) -> Mapping[str, Any]:
        raise NotImplementedError("this backend does not expose synaptic weights")

    def learning_history(self, handle: RuntimeHandle) -> tuple[dict[str, Any], ...]:
        raise NotImplementedError("this backend does not expose learning history")

    def apply_reward(
        self, handle: RuntimeHandle, reward: float | Mapping[int, float], *, trusted: bool = False,
    ) -> Mapping[str, float]:
        raise NotImplementedError("this backend does not support reward-modulated learning")
