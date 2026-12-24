"""Bounded learning rules that require trusted outcomes."""

from .association import AssociationResult, SpikingPatternAssociator
from .plasticity import RewardModulatedPlasticity
from .temporal import TemporalPatternAssociator, TemporalState

__all__ = [
    "AssociationResult", "RewardModulatedPlasticity", "SpikingPatternAssociator",
    "TemporalPatternAssociator", "TemporalState",
]
