"""Shared implementation for thin application integration adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..api.contracts import NeuralReadout, SensoryFrame
from ..api.runtime import NeuralRuntime, RuntimeResult


@dataclass(frozen=True)
class ApplicationObservation:
    application: str
    entity_id: str
    context_id: str
    sequence: int
    readouts: Mapping[str, NeuralReadout]
    spike_count: int


class RuntimeAdapter:
    application = "generic"

    def __init__(self, runtime: NeuralRuntime) -> None:
        self.runtime = runtime

    def process(
        self,
        entity_id: str,
        channels: Mapping[str, float],
        timestamp_us: int,
        sequence: int,
        *,
        context_id: str = "default",
        quality: float = 1.0,
        provenance: Mapping[str, str] | None = None,
        duration_us: int | None = None,
    ) -> ApplicationObservation:
        frame = SensoryFrame(
            entity_id=entity_id,
            context_id=context_id,
            timestamp_us=timestamp_us,
            channels=channels,
            quality=quality,
            sequence=sequence,
            provenance={} if provenance is None else provenance,
        )
        result: RuntimeResult = self.runtime.process(frame, duration_us)
        return ApplicationObservation(
            self.application,
            result.entity_id,
            result.context_id,
            result.sequence,
            result.observation.readouts,
            len(result.observation.events),
        )
