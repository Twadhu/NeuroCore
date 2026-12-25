"""Anchored latent diagnosis: one small Gaussian posterior, many fault questions.

The filter keeps a joint Gaussian over physical state, nuisance parameters and a
*fault vector* ``f`` whose zero is the commissioned healthy machine. Everything the
diagnosis needs afterwards is the marginal ``N(mu, P)`` of that fault vector:

* detection is a composite test, "is any fault vector inside the healthy box
  compatible with the data?", so tiny persistent model error does not become an
  alarm merely because the record is long;
* a hypothesis "only the faults in S are active" is tested by dropping S from
  ``(mu, P)``. For a Gaussian, minimising over the free coordinates equals
  marginalising them, so no bank of parallel filters is needed;
* hypotheses that fit equally well are returned together as an ambiguity set, and
  large posterior variance is reported as insufficient information.

All arrays carry a leading batch axis. Kalman filtering, GLR isolation and
equivalence margins are established methods; see the research report for prior art.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

HEALTHY = "healthy"
FAULT = "fault"
AMBIGUOUS = "ambiguous"
INSUFFICIENT = "insufficient_information"


@dataclass(frozen=True)
class FaultSpace:
    """Names, healthy half-widths, and the smallest fault worth certifying absent."""

    names: tuple[str, ...]
    margin: tuple[float, ...]
    design: tuple[float, ...]

    def __post_init__(self) -> None:
        if not len(self.names) == len(self.margin) == len(self.design):
            raise ValueError("names, margin and design need equal lengths")
        if any(m < 0 for m in self.margin):
            raise ValueError("margins must be non-negative")
        if any(d <= m for d, m in zip(self.design, self.margin)):
            raise ValueError("design faults must exceed the healthy margin")


def box_distance(mean, covariance, half_width, sweeps: int = 40):
    """``min (mean-f)' P^-1 (mean-f)`` over ``|f_j| <= half_width_j``.

    Cyclic coordinate descent on a strictly convex QP: every sweep is feasible and
    monotone, so stopping early overestimates the distance, never underestimates it.
    """
    mean = np.asarray(mean, dtype=float)
    half_width = np.asarray(half_width, dtype=float)
    size = mean.shape[-1]
    if size == 0:
        return np.zeros(mean.shape[:-1])
    scale = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    correlation = covariance / (scale[..., :, None] * scale[..., None, :])
    precision = np.linalg.inv(correlation + 1e-9 * np.eye(size))
    target, bound = mean / scale, half_width / scale
    point = np.clip(target, -bound, bound)
    diagonal = np.diagonal(precision, axis1=-2, axis2=-1)
    for _ in range(sweeps):
        previous = point.copy()
        for j in range(size):
            gradient = np.sum(precision[..., j, :] * (point - target), axis=-1)
            point[..., j] = np.clip(
                point[..., j] - gradient / diagonal[..., j], -bound[..., j], bound[..., j]
            )
        if np.max(np.abs(point - previous), initial=0.0) < 1e-9:
            break
    error = point - target
    return np.einsum("...i,...ij,...j->...", error, precision, error)


def subset_distance(mean, covariance, half_width, free: tuple[int, ...]):
    """Distance to the healthy box after the faults in ``free`` explain what they can."""
    keep = [j for j in range(np.shape(mean)[-1]) if j not in free]
    return box_distance(
        np.asarray(mean)[..., keep],
        np.asarray(covariance)[..., keep, :][..., :, keep],
        np.asarray(half_width)[keep],
    )


@dataclass(frozen=True)
class Diagnosis:
    status: str
    statistic: float
    candidates: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]


def diagnose(mean, covariance, space: FaultSpace, threshold: float,
             *, gap: float = 6.0, residual_limit: float = 9.0, z: float = 1.645) -> Diagnosis:
    """Decide one record: fault set, ambiguity set, certified healthy, or insufficient."""
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    sd = np.sqrt(np.diag(covariance))
    # A fault is "not excluded" when its credible interval still reaches a design fault.
    unresolved = tuple(
        name for name, m, s, d in zip(space.names, mean, sd, space.design) if abs(m) + z * s >= d
    )
    statistic = float(box_distance(mean, covariance, space.margin))
    if statistic <= threshold:
        return Diagnosis(INSUFFICIENT if unresolved else HEALTHY, statistic, (), unresolved)
    indices = range(len(space.names))
    for order in (1, 2):
        costs = {
            subset: float(subset_distance(mean, covariance, space.margin, subset))
            for subset in combinations(indices, order)
        }
        best = min(costs.values())
        if best <= residual_limit or order == 2:
            chosen = sorted((c, s) for s, c in costs.items() if c <= best + gap)
            # A set larger than one is an honest "these explain the data equally well".
            names = tuple(tuple(space.names[j] for j in s) for _, s in chosen)
            return Diagnosis(FAULT if len(names) == 1 else AMBIGUOUS, statistic, names, unresolved)
    raise AssertionError("unreachable")


class AnchoredFilter:
    """Batched extended Kalman filter with scalar updates and event-gated plasticity.

    Fault coordinates have zero-mean anchors: the filter estimates displacement from
    commissioning and never redefines commissioning. ``events`` temporarily widens a
    chosen covariance block when innovations are persistently too large, which gives
    fast onset tracking without keeping the filter permanently noisy.
    """

    def __init__(self, mean, covariance, *, event_rate: float = 0.2, event_level: float = 4.0):
        self.x = np.array(mean, dtype=float)
        self.P = np.array(covariance, dtype=float)
        if self.x.ndim != 2 or self.P.shape != self.x.shape + (self.x.shape[1],):
            raise ValueError("expected mean (batch, n) and covariance (batch, n, n)")
        self.event_rate = event_rate
        self.event_level = event_level
        self.surprise = np.ones(len(self.x))
        self.events = np.zeros(len(self.x), dtype=int)

    def predict(self, mean, jacobian, noise) -> None:
        self.x = np.asarray(mean, dtype=float)
        self.P = jacobian @ self.P @ np.swapaxes(jacobian, -1, -2)
        index = np.arange(self.x.shape[1])
        self.P[:, index, index] += noise

    def update(self, innovation, row, variance, valid):
        """One scalar measurement; returns the normalised innovation (0 where invalid)."""
        valid = np.asarray(valid, dtype=bool)
        projected = np.einsum("bij,bj->bi", self.P, row)
        total = np.einsum("bi,bi->b", projected, row) + variance
        gain = np.where(valid, 1.0, 0.0)[:, None] * projected / total[:, None]
        safe = np.where(valid, innovation, 0.0)
        self.x = self.x + gain * safe[:, None]
        self.P = self.P - gain[:, :, None] * projected[:, None, :]
        self.P = 0.5 * (self.P + np.swapaxes(self.P, -1, -2))
        normalised = safe / np.sqrt(total)
        clipped = np.minimum(normalised**2, 25.0)
        self.surprise = np.where(
            valid, (1 - self.event_rate) * self.surprise + self.event_rate * clipped, self.surprise
        )
        return normalised

    def open_plasticity(self, added_variance) -> np.ndarray:
        """Widen coordinates where surprise is high, then rearm the detector."""
        opened = self.surprise > self.event_level
        index = np.arange(self.x.shape[1])
        self.P[:, index, index] += np.where(opened[:, None], added_variance, 0.0)
        self.surprise = np.where(opened, 1.0, self.surprise)
        self.events = self.events + opened
        return opened

    def marginal(self, indices):
        indices = np.asarray(indices)
        return self.x[:, indices], self.P[:, indices[:, None], indices[None, :]]
