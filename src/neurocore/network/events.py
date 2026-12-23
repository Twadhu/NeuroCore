"""Deterministic ordering for simultaneous and delayed spike events."""

from __future__ import annotations

import heapq
from collections.abc import Iterable

from ..api.contracts import SpikeEvent


class EventQueue:
    """A min-heap ordered by time, neuron, then insertion sequence."""

    def __init__(self, events: Iterable[SpikeEvent] = (), *, next_sequence: int = 0) -> None:
        self._next_sequence = next_sequence
        self._heap: list[tuple[int, int, int, SpikeEvent]] = []
        for event in events:
            self.push(event)

    @property
    def next_sequence(self) -> int:
        return self._next_sequence

    def push(self, event: SpikeEvent) -> None:
        heapq.heappush(self._heap, (event.time_us, event.neuron_id, self._next_sequence, event))
        self._next_sequence += 1

    def pop_due(self, time_us: int) -> list[SpikeEvent]:
        due: list[SpikeEvent] = []
        while self._heap and self._heap[0][0] <= time_us:
            due.append(heapq.heappop(self._heap)[3])
        return due

    def __len__(self) -> int:
        return len(self._heap)
