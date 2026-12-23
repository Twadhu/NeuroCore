"""NeuroSafe integration boundary; EEG decoding and actuation remain external."""

from .base import RuntimeAdapter


class NeuroSafeAdapter(RuntimeAdapter):
    """Accept normalized EEG or other sensory features and return neural readouts.

    This interface deliberately does not replace CSP/LDA, issue ROS commands, or
    modify NeuroSafe's independent safety policy.
    """

    application = "neurosafe"
