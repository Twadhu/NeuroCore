"""Bounded learning rules that require trusted outcomes."""

from .association import AssociationResult, SpikingPatternAssociator
from .plasticity import RewardModulatedPlasticity

__all__ = ["AssociationResult", "RewardModulatedPlasticity", "SpikingPatternAssociator"]
