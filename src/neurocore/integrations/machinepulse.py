"""MachinePulse integration boundary; fault evidence and policy remain external."""

from .base import RuntimeAdapter


class MachinePulseAdapter(RuntimeAdapter):
    """Accept normalized physics/temporal features for one identified machine.

    Maintenance feedback and fault taxonomy stay in MachinePulse. No NeuroCore
    source is duplicated in the application.
    """

    application = "machinepulse"
