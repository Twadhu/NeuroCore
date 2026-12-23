"""Leaky integrate-and-fire evidence competition for generic hypotheses.

Adapted from NeuroSafe's ``spiking_brain.py`` at commit c2ee417. The neuron and
synapse model is unchanged in kind: Poisson afferents drive excitatory LIF pools,
slow recurrent excitation accumulates evidence, and a shared inhibitory pool makes
pools compete. Application labels replace robot motion commands.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import exp, isfinite
from time import time

import numpy as np


def _labels(values: Sequence[str]) -> tuple[str, ...]:
    labels = tuple(str(value) for value in values)
    if len(labels) < 2 or any(not value for value in labels) or len(set(labels)) != len(labels):
        raise ValueError("hypotheses need at least two unique, non-empty labels")
    return labels


@dataclass(frozen=True)
class NeuralPrediction:
    """A raw model result. It is not an approved action."""

    label: str
    probabilities: dict[str, float]
    created_at: float = field(default_factory=time)
    spikes: int = 0

    @property
    def confidence(self) -> float:
        return float(self.probabilities.get(self.label, 0.0))

    @property
    def valid(self) -> bool:
        values = list(self.probabilities.values())
        return bool(values) and all(isfinite(v) and 0 <= v <= 1 for v in values) and abs(sum(values) - 1) <= 1e-6 and self.label in self.probabilities


@dataclass(frozen=True)
class BrainConfig:
    neurons_per_pool: int = 24
    inhibitory_neurons: int = 24
    dt_s: float = 0.002
    tau_m_s: float = 0.020
    tau_ampa_s: float = 0.005
    tau_nmda_s: float = 0.080
    tau_gaba_s: float = 0.010
    refractory_s: float = 0.004
    afferent_rate_hz: float = 1000.0
    background_rate_hz: float = 150.0
    w_input: float = 0.18
    w_self: float = 1.10
    w_cross: float = 0.0
    nmda_gain: float = 0.55
    nmda_saturation: float = 1.0
    w_exc_to_inh: float = 5.0
    w_inh: float = 3.0
    rate_tau_s: float = 0.060
    decision_rate_hz: float = 22.0
    decision_margin_hz: float = 8.0
    minimum_decision_s: float = 0.10
    segment_s: float = 0.40
    tail_s: float = 0.40
    max_segments: int = 3

    def validate(self) -> None:
        for name in ("dt_s", "tau_m_s", "tau_ampa_s", "tau_nmda_s", "tau_gaba_s", "rate_tau_s", "segment_s", "afferent_rate_hz", "decision_rate_hz"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.neurons_per_pool < 2 or self.inhibitory_neurons < 1:
            raise ValueError("pools need at least two excitatory and one inhibitory neuron")
        if min(self.decision_margin_hz, self.minimum_decision_s, self.tail_s) < 0:
            raise ValueError("margin, minimum decision time and tail must be non-negative")
        if not 1 <= self.max_segments <= 32:
            raise ValueError("max_segments must be in 1..32")


@dataclass
class CircuitResult:
    """Batch result; decision -1 means ambiguous or insufficient evidence."""

    decision: np.ndarray
    time_s: np.ndarray
    confidence: np.ndarray
    rates_hz: np.ndarray
    evidence: np.ndarray
    spikes: np.ndarray
    hypotheses: tuple[str, ...]
    conflicts: np.ndarray
    raster: np.ndarray | None = None
    rate_trace: np.ndarray | None = None

    def prediction(self, index: int, created_at: float | None = None) -> NeuralPrediction | None:
        decision = int(self.decision[index])
        if decision < 0:
            return None
        confidence = float(self.confidence[index])
        rest = (1.0 - confidence) / (len(self.hypotheses) - 1)
        probabilities = dict.fromkeys(self.hypotheses, rest)
        probabilities[self.hypotheses[decision]] = confidence
        return NeuralPrediction(self.hypotheses[decision], probabilities, time() if created_at is None else created_at, int(self.spikes[index]))


def _conflicts(readings: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Strong, different channel leaders abstain instead of being broken by random spikes."""

    latest = readings[:, -1]
    output = np.zeros(readings.shape[0], dtype=bool)
    for trial in range(readings.shape[0]):
        leaders: set[int] = set()
        for channel in range(readings.shape[2]):
            if not active[trial, channel]:
                continue
            values = latest[trial, channel]
            leader = int(values.argmax())
            runner_up = float(np.partition(values, -2)[-2])
            if values[leader] >= 0.35 and values[leader] - runner_up >= 0.05:
                leaders.add(leader)
        output[trial] = len(leaders) > 1
    return output


class SpikingDecisionCircuit:
    """Independent circuit copies over a batch of time-dependent evidence."""

    def __init__(self, hypotheses: Sequence[str], config: BrainConfig | None = None, *, seed: int = 0) -> None:
        self.hypotheses = _labels(hypotheses)
        self.config = config or BrainConfig()
        self.config.validate()
        self.seed = int(seed)

    def run(self, readings: np.ndarray, gains: np.ndarray | Sequence[float], active: np.ndarray | None = None, *, trace: bool = False) -> CircuitResult:
        """Run readings shaped (batch, segments, channels, hypotheses)."""

        cfg = self.config
        data = np.asarray(readings, dtype=float)
        if data.ndim != 4 or data.shape[-1] != len(self.hypotheses) or data.shape[1] < 1:
            raise ValueError("readings must have shape (batch, segments, channels, hypotheses)")
        if not np.all(np.isfinite(data)) or np.any(data < 0):
            raise ValueError("readings must be finite and non-negative")
        batch, segments, channels, kinds = data.shape
        weights = np.asarray(gains, dtype=float).reshape(-1)
        if weights.shape != (channels,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("gains must be finite, non-negative, one per channel")
        mask = np.ones((batch, channels), bool) if active is None else np.asarray(active, bool)
        if mask.shape != (batch, channels):
            raise ValueError("active must have shape (batch, channels)")
        conflict = _conflicts(data, mask)

        rng = np.random.default_rng(self.seed)
        dt = cfg.dt_s
        ne, ni = cfg.neurons_per_pool, cfg.inhibitory_neurons
        decay_a, decay_n, decay_g = exp(-dt / cfg.tau_ampa_s), exp(-dt / cfg.tau_nmda_s), exp(-dt / cfg.tau_gaba_s)
        refractory_steps = max(1, round(cfg.refractory_s / dt))
        steps_per_segment = max(1, round(cfg.segment_s / dt))
        total_steps = segments * steps_per_segment + round(cfg.tail_s / dt)
        alpha = dt / cfg.rate_tau_s
        drive = np.einsum("bsck,bc,c->bsk", data, mask.astype(float), weights) * cfg.afferent_rate_hz
        drive = np.concatenate([drive, drive[:, -1:, :]], axis=1)

        v_e, v_i = np.zeros((batch, kinds, ne)), np.zeros((batch, ni))
        i_a, i_n, i_g, i_i = np.zeros((batch, kinds, ne)), np.zeros((batch, kinds)), np.zeros(batch), np.zeros((batch, ni))
        refractory = np.zeros((batch, kinds, ne), dtype=np.int16)
        rate = np.zeros((batch, kinds))
        decision = np.full(batch, -1)
        decided_at = np.full(batch, np.nan)
        confidence = np.full(batch, np.nan)
        spikes = np.zeros(batch)
        spikes_e_prev, inhibitory_prev = np.zeros((batch, kinds)), np.zeros(batch)
        raster: list[np.ndarray] = []
        rate_trace: list[np.ndarray] = []

        for step in range(total_steps):
            segment = min(step // steps_per_segment, segments)
            lam = (drive[:, segment, :] + cfg.background_rate_hz) * dt
            counts = rng.poisson(np.broadcast_to(lam[:, :, None], (batch, kinds, ne)))
            i_a = i_a * decay_a + cfg.w_input * counts
            others = spikes_e_prev.sum(1, keepdims=True) - spikes_e_prev
            i_n = i_n * decay_n + (cfg.w_self * spikes_e_prev + cfg.w_cross * others) / ne
            i_g = i_g * decay_g + cfg.w_inh * inhibitory_prev / ni
            nmda = cfg.nmda_gain * cfg.nmda_saturation * np.tanh(i_n / cfg.nmda_saturation)
            current = i_a + nmda[:, :, None] - i_g[:, None, None]
            ready = refractory == 0
            v_e = np.where(ready, v_e + dt / cfg.tau_m_s * (current - v_e), 0.0)
            fired = v_e >= 1.0
            v_e = np.where(fired, 0.0, v_e)
            refractory = np.where(fired, refractory_steps, np.maximum(refractory - 1, 0))
            spikes_e = fired.sum(2)

            inhibitory_input = cfg.w_exc_to_inh * spikes_e.sum(1) / ne
            i_i = i_i * decay_a + inhibitory_input[:, None] + cfg.w_input * rng.poisson(cfg.background_rate_hz * dt, size=(batch, ni))
            v_i += dt / cfg.tau_m_s * (i_i - v_i)
            fired_i = v_i >= 1.0
            v_i = np.where(fired_i, 0.0, v_i)
            inhibitory_prev = fired_i.sum(1).astype(float)
            spikes_e_prev = spikes_e.astype(float)
            rate += alpha * (spikes_e / ne / dt - rate)
            spikes += spikes_e.sum(1)
            if trace:
                raster.append(fired[0].reshape(-1).copy())
                rate_trace.append(rate[0].copy())
            now = (step + 1) * dt
            if now >= cfg.minimum_decision_s:
                pending = (decision < 0) & ~conflict
                if pending.any():
                    leader = rate.argmax(1)
                    top = rate[np.arange(batch), leader]
                    second = np.partition(rate, -2, axis=1)[:, -2]
                    crossed = pending & (top >= cfg.decision_rate_hz) & (top - second >= cfg.decision_margin_hz)
                    if crossed.any():
                        decision[crossed] = leader[crossed]
                        decided_at[crossed] = now
                        confidence[crossed] = (top / np.maximum(rate.sum(1), 1e-9))[crossed]
            if ((decision >= 0) | conflict).all() and not trace:
                break

        evidence = np.zeros((batch, channels))
        decided = decision >= 0
        if decided.any():
            index = np.arange(batch)[decided]
            evidence[decided] = data[index, :, :, decision[decided]].mean(1) * mask[decided]
        return CircuitResult(decision, decided_at, confidence, rate, evidence, spikes, self.hypotheses, conflict, np.array(raster) if trace else None, np.array(rate_trace) if trace else None)


@dataclass
class ChannelReliability:
    """Bounded channel trust, adapted only from explicitly trusted outcomes."""

    channels: tuple[str, ...]
    rate: float = 0.08
    lower: float = 0.25
    upper: float = 1.0
    gains: dict[str, float] = field(init=False)
    updates: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.channels = tuple(self.channels)
        if not self.channels or len(set(self.channels)) != len(self.channels) or any(not name for name in self.channels):
            raise ValueError("channel names must be unique and non-empty")
        if not isfinite(self.rate) or not 0 < self.rate <= 0.5:
            raise ValueError("rate must be in (0, 0.5]")
        if not 0 < self.lower < 1 <= self.upper:
            raise ValueError("bounds must satisfy 0 < lower < 1 <= upper")
        self.gains = dict.fromkeys(self.channels, 1.0)

    def vector(self) -> np.ndarray:
        return np.array([self.gains[name] for name in self.channels])

    def update(self, reward: float, agrees: Sequence[bool], active: Sequence[bool], *, trusted: bool) -> None:
        if not isinstance(trusted, bool):
            raise TypeError("trusted must be a boolean")
        if not trusted:
            return
        if not isfinite(reward) or not -1 <= reward <= 1:
            raise ValueError("reward must be finite and in [-1, 1]")
        votes, present = np.asarray(agrees, bool), np.asarray(active, bool)
        if votes.shape != (len(self.channels),) or present.shape != votes.shape:
            raise ValueError("agrees and active must have one entry per channel")
        if present.sum() < 2:
            return
        for index, name in enumerate(self.channels):
            if present[index]:
                side = 1.0 if votes[index] else -1.0
                self.gains[name] = min(self.upper, max(self.lower, self.gains[name] * exp(self.rate * reward * side)))
        self.updates += 1


class StreamingBrain:
    """Bounded streaming wrapper for generic application hypotheses."""

    def __init__(self, channels: Sequence[str], hypotheses: Sequence[str], config: BrainConfig | None = None, *, seed: int = 0, learner: ChannelReliability | None = None) -> None:
        self.channels = tuple(channels)
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError("channels must be unique and non-empty")
        self.circuit = SpikingDecisionCircuit(hypotheses, config, seed=seed)
        self.learner = learner or ChannelReliability(self.channels)
        self._readings: list[np.ndarray] = []
        self._active: list[np.ndarray] = []
        self.last_result: CircuitResult | None = None
        self.last_status = "collecting"
        self._rounds = 0

    @property
    def hypotheses(self) -> tuple[str, ...]:
        return self.circuit.hypotheses

    def reset(self) -> None:
        self._readings.clear()
        self._active.clear()

    def push(self, readings: dict[str, dict[str, float]], now: float) -> NeuralPrediction | None:
        if not isfinite(now):
            raise ValueError("now must be finite")
        frame = np.zeros((len(self.channels), len(self.hypotheses)))
        present = np.zeros(len(self.channels), bool)
        for index, name in enumerate(self.channels):
            probabilities = readings.get(name)
            if not probabilities:
                continue
            values = np.array([float(probabilities.get(label, 0.0)) for label in self.hypotheses])
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                continue
            frame[index], present[index] = values, True
        stacked = np.stack([*self._readings, frame])
        active = np.stack([*self._active, present])
        if _conflicts(stacked[None, -1:, :, :], np.any(active, axis=0)[None])[0]:
            self.reset()
            self.last_result = None
            self.last_status = "conflict"
            return None
        self._readings, self._active = list(stacked[-self.circuit.config.max_segments:]), list(active[-self.circuit.config.max_segments:])
        data = np.stack(self._readings)[None]
        mask = np.any(np.stack(self._active), axis=0)[None]
        self._rounds += 1
        self.last_result = SpikingDecisionCircuit(self.hypotheses, self.circuit.config, seed=self.circuit.seed + self._rounds).run(data, self.learner.vector(), mask)
        prediction = self.last_result.prediction(0, now)
        if prediction is None:
            self.last_status = "ambiguous"
            return None
        self.last_status = "decided"
        self.reset()
        return prediction

    def diagnostics(self) -> dict[str, object]:
        result = self.last_result
        return {
            "status": self.last_status,
            "hypotheses": list(self.hypotheses),
            "active_populations": ([] if result is None else np.where(result.rates_hz[0] > 1.0)[0].tolist()),
            "pool_rates_hz": ([] if result is None else result.rates_hz[0].round(4).tolist()),
            "spikes": (0 if result is None else int(result.spikes[0])),
            "channel_gains": dict(self.learner.gains),
            "trusted_updates": self.learner.updates,
        }
