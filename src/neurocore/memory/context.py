"""Small bounded context memory; observation and learning are separate operations."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class ContextMatch:
    name: str | None
    distance: float
    known: bool


class ContextMemory:
    """Store bounded feature centroids only after trusted feedback.

    Persistent faults do not teach a context by themselves. Applications decide what
    constitutes a trusted experimental or diagnostic outcome.
    """

    def __init__(self, dimensions: int, *, max_contexts: int = 16, learning_rate: float = 0.05, known_distance: float = 0.25) -> None:
        if not 1 <= dimensions <= 128 or not 1 <= max_contexts <= 64:
            raise ValueError("invalid context dimensions or capacity")
        if not 0 < learning_rate <= 0.25 or not isfinite(known_distance) or known_distance <= 0:
            raise ValueError("invalid context learning parameters")
        self.dimensions = int(dimensions)
        self.max_contexts = int(max_contexts)
        self.learning_rate = float(learning_rate)
        self.known_distance = float(known_distance)
        self.centers: dict[str, np.ndarray] = {}
        self.counts: dict[str, int] = {}

    def _vector(self, values: object) -> np.ndarray:
        vector = np.asarray(values, dtype=float)
        if vector.shape != (self.dimensions,) or not np.all(np.isfinite(vector)):
            raise ValueError("context vector has wrong shape or invalid values")
        return vector

    def observe(self, values: object) -> ContextMatch:
        vector = self._vector(values)
        if not self.centers:
            return ContextMatch(None, float("inf"), False)
        name = min(self.centers, key=lambda key: float(np.linalg.norm(vector - self.centers[key])))
        distance = float(np.linalg.norm(vector - self.centers[name]))
        return ContextMatch(name, distance, distance <= self.known_distance)

    def update(self, name: str, values: object, *, trusted: bool) -> None:
        if not isinstance(trusted, bool):
            raise TypeError("trusted must be a boolean")
        if not trusted:
            return
        if not name or len(name) > 64:
            raise ValueError("context name must contain 1..64 characters")
        vector = self._vector(values)
        if name not in self.centers:
            if len(self.centers) >= self.max_contexts:
                victim = min(self.counts, key=self.counts.get)
                del self.centers[victim], self.counts[victim]
            self.centers[name], self.counts[name] = vector.copy(), 1
            return
        self.centers[name] += self.learning_rate * (vector - self.centers[name])
        self.counts[name] += 1

    def to_dict(self) -> dict[str, object]:
        return {"dimensions": self.dimensions, "contexts": [{"name": name, "center": self.centers[name].tolist(), "samples": self.counts[name]} for name in sorted(self.centers)]}

    @classmethod
    def from_dict(cls, data: dict[str, object], **parameters: object) -> ContextMemory:
        dimensions = data.get("dimensions")
        rows = data.get("contexts")
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or not isinstance(rows, list) or len(rows) > 64:
            raise ValueError("invalid context memory")
        memory = cls(dimensions, **parameters)
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"name", "center", "samples"}:
                raise ValueError("invalid context row")
            name, samples = row["name"], row["samples"]
            if not isinstance(name, str) or not name or isinstance(samples, bool) or not isinstance(samples, int) or not 1 <= samples <= 10**9:
                raise ValueError("invalid context name or sample count")
            memory.update(name, row["center"], trusted=True)
            memory.counts[name] = samples
        if len(memory.centers) != len(rows):
            raise ValueError("duplicate context names")
        return memory
