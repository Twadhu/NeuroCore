"""Executable hardware contracts; no hardware dependency is required."""

from .p8_reference import PortableP8Reference, PortableP8Step, Q16P8Reference
from .quantized import (
    FixedPointLIFCore,
    FixedPointSpike,
    HardwareResourceEstimate,
    QuantizationConfig,
    SparseConnectivity,
)

__all__ = [
    "FixedPointLIFCore",
    "FixedPointSpike",
    "HardwareResourceEstimate",
    "PortableP8Reference",
    "PortableP8Step",
    "Q16P8Reference",
    "QuantizationConfig",
    "SparseConnectivity",
]
