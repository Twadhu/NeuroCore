"""Deterministic ordering for simultaneous and delayed spike events."""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from itertools import count

from ..api.contracts import SpikeEvent


class EventQueue:
    """A min-heap ordered by time, neuron, then insertion sequence."""

    def __init__(self, events: Iterable[SpikeEvent] = ()) -> None:
        self._sequence = count()
        self._heap: list[tuple[int, int, int, SpikeEvent]] = []
        for event in events:
            self.push(event)

    def push(self, event: SpikeEvent) -> None:
        heapq.heappush(self._heap, (event.time_us, event.neuron_id, next(self._sequence), event))

    def pop_due(self, time_us: int) -> list[SpikeEvent]:
        due: list[SpikeEvent] = []
        while self._heap and self._heap[0][0] <= time_us:
            due.append(heapq.heappop(self._heap)[3])
        return due

    def __len__(self) -> int:
        return len(self._heap)
