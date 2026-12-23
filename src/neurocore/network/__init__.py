"""Backend-neutral network representation and event processing."""

from .events import EventQueue
from .graph import NetworkDescription, PopulationSpec, ProjectionSpec, ReadoutSpec

__all__ = ["EventQueue", "NetworkDescription", "PopulationSpec", "ProjectionSpec", "ReadoutSpec"]
