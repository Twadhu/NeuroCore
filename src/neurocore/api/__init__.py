"""Backend-neutral neural contracts and shared runtime."""

from .contracts import (
    BackendCapabilities,
    BackendObservation,
    NeuralReadout,
    SensoryFrame,
    SpikeEvent,
)
from .runtime import ChannelEncoder, NeuralRuntime, RuntimeResult

__all__ = [
    "BackendCapabilities", "BackendObservation", "ChannelEncoder", "NeuralReadout",
    "NeuralRuntime", "RuntimeResult", "SensoryFrame", "SpikeEvent",
]
