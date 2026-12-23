"""Backend-neutral network representation and event processing."""

from .events import EventQueue
from .graph import (
    HomeostasisConfig,
    NetworkDescription,
    PopulationSpec,
    ProjectionSpec,
    ReadoutSpec,
    STDPConfig,
)

__all__ = ["EventQueue", "HomeostasisConfig", "NetworkDescription", "PopulationSpec", "ProjectionSpec", "ReadoutSpec", "STDPConfig"]
