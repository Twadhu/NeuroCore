"""Backend-neutral neural contracts and shared runtime."""

from .checkpoint import RuntimeCheckpointError, load_runtime_checkpoint, save_runtime_checkpoint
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
    "NeuralRuntime", "RuntimeCheckpointError", "RuntimeResult", "SensoryFrame", "SpikeEvent",
    "load_runtime_checkpoint", "save_runtime_checkpoint",
]
