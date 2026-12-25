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
    load_runtime_checkpoint,
    save_runtime_checkpoint,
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
from .hardware import (
    FixedPointLIFCore,
    FixedPointSpike,
    HardwareResourceEstimate,
    PortableP8Reference,
    PortableP8Step,
    Q16P8Reference,
    QuantizationConfig,
    SparseConnectivity,
)
from .learning import RewardModulatedPlasticity
from .memory import (
    ContextMatch,
    ContextMemory,
    LearningCheckpointError,
    load_learning_checkpoint,
    save_learning_checkpoint,
)
from .network import (
    HomeostasisConfig,
    NetworkDescription,
    PopulationSpec,
    ProjectionSpec,
    ReadoutSpec,
    STDPConfig,
)
from .physical_intelligence import EventPrediction, EventPredictiveMemory
from .physical_prediction import ActionPhysicalPredictionCircuit, PhysicalPrediction
from .prediction import Forecast, LinearTrend
from .reliability import ReliabilityDecision, ReliableDeviationMonitor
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
    "ActionPhysicalPredictionCircuit",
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
    "EventPrediction",
    "EventPredictiveMemory",
    "FixedPointLIFCore",
    "FixedPointSpike",
    "Forecast",
    "HardwareResourceEstimate",
    "HomeostasisConfig",
    "LearningCheckpointError",
    "LinearTrend",
    "NetworkDescription",
    "NeuralBackend",
    "NeuralPrediction",
    "NeuralReadout",
    "NeuralRuntime",
    "NumpyBackend",
    "OperatingMode",
    "PhysicalPrediction",
    "PopulationSpec",
    "PortableP8Reference",
    "PortableP8Step",
    "ProjectionSpec",
    "Q16P8Reference",
    "QuantizationConfig",
    "ReadoutSpec",
    "ReliabilityDecision",
    "ReliableDeviationMonitor",
    "RewardModulatedPlasticity",
    "RuntimeHandle",
    "RuntimeResult",
    "STDPConfig",
    "SafetyContext",
    "SafetyDecision",
    "SafetyGate",
    "SafetyGateConfig",
    "SafetyResult",
    "SensoryFrame",
    "SparseConnectivity",
    "SpikeEvent",
    "SpikingDecisionCircuit",
    "StreamingBrain",
    "load_learning_checkpoint",
    "load_runtime_checkpoint",
    "save_learning_checkpoint",
    "save_runtime_checkpoint",
]

__version__ = "0.1.0"
