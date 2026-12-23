"""NeuroCore: generic neuromorphic processing and independent safety primitives."""

from .api import (
    BackendCapabilities,
    BackendObservation,
    ChannelEncoder,
    NeuralReadout,
    NeuralRuntime,
    RuntimeResult,
    SensoryFrame,
    SpikeEvent,
)
from .backends import CompiledNetwork, NeuralBackend, NumpyBackend, RuntimeHandle
from .brain import (
    BrainConfig,
    ChannelReliability,
    CircuitResult,
    NeuralPrediction,
    SpikingDecisionCircuit,
    StreamingBrain,
)
from .learning import RewardModulatedPlasticity
from .memory import (
    ContextMatch,
    ContextMemory,
    LearningCheckpointError,
    load_learning_checkpoint,
    save_learning_checkpoint,
)
from .network import NetworkDescription, PopulationSpec, ProjectionSpec, ReadoutSpec
from .prediction import Forecast, LinearTrend
from .safety import (
    ActionProposal,
    AuditRecord,
    OperatingMode,
    SafetyContext,
    SafetyDecision,
    SafetyGate,
    SafetyGateConfig,
    SafetyResult,
)

__all__ = [
    "ActionProposal",
    "AuditRecord",
    "BackendCapabilities",
    "BackendObservation",
    "BrainConfig",
    "ChannelEncoder",
    "ChannelReliability",
    "CircuitResult",
    "CompiledNetwork",
    "ContextMatch",
    "ContextMemory",
    "Forecast",
    "LearningCheckpointError",
    "LinearTrend",
    "NetworkDescription",
    "NeuralBackend",
    "NeuralPrediction",
    "NeuralReadout",
    "NeuralRuntime",
    "NumpyBackend",
    "OperatingMode",
    "PopulationSpec",
    "ProjectionSpec",
    "ReadoutSpec",
    "RewardModulatedPlasticity",
    "RuntimeHandle",
    "RuntimeResult",
    "SafetyContext",
    "SafetyDecision",
    "SafetyGate",
    "SafetyGateConfig",
    "SafetyResult",
    "SensoryFrame",
    "SpikeEvent",
    "SpikingDecisionCircuit",
    "StreamingBrain",
    "load_learning_checkpoint",
    "save_learning_checkpoint",
]

__version__ = "0.1.0"
