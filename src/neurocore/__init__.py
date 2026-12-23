"""NeuroCore: generic neuromorphic processing and independent safety primitives."""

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
    "ActionProposal", "AuditRecord", "BrainConfig", "ChannelReliability", "CircuitResult",
    "ContextMatch", "ContextMemory", "Forecast", "LearningCheckpointError", "LinearTrend",
    "NeuralPrediction", "OperatingMode", "RewardModulatedPlasticity", "SafetyContext",
    "SafetyDecision", "SafetyGate", "SafetyGateConfig", "SafetyResult", "SpikingDecisionCircuit",
    "StreamingBrain", "load_learning_checkpoint", "save_learning_checkpoint",
]

__version__ = "0.1.0"
