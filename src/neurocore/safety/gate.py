"""Reusable independent SafetyGate for simulation-first applications.

Safety ideas adapted from NeuroSafe's SafetyGate, GuardedGate and HealthMonitor.
The gate owns its frozen configuration; neural code receives no setter or bypass.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite, log
from time import time


class OperatingMode(str, Enum):
    OBSERVATION = "observation"
    SIMULATION = "simulation"
    HARDWARE = "hardware"


class SafetyDecision(str, Enum):
    APPROVED = "approved"
    RESTRICTED = "restricted"
    REJECTED = "rejected"
    OBSERVED = "observed"


@dataclass(frozen=True)
class ActionProposal:
    name: str
    probabilities: dict[str, float]
    created_at: float = field(default_factory=time)
    demand: float = 1.0
    compensation_active: bool = False
    compensation_started_at: float | None = None
    independent_support: bool = False

    @property
    def confidence(self) -> float:
        return float(self.probabilities.get(self.name, 0.0))

    @property
    def valid(self) -> bool:
        values = list(self.probabilities.values())
        return bool(self.name) and bool(values) and all(isfinite(value) and 0 <= value <= 1 for value in values) and abs(sum(values) - 1) <= 1e-6 and self.name in self.probabilities and isfinite(self.created_at) and isfinite(self.demand) and 0 <= self.demand <= 1


@dataclass(frozen=True)
class SafetyContext:
    now: float = field(default_factory=time)
    signal_timestamps: dict[str, float] = field(default_factory=dict)
    signal_quality: dict[str, float] = field(default_factory=dict)
    measurements: dict[str, float] = field(default_factory=dict)
    emergency_stop: bool = False
    independent_limits: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)


@dataclass(frozen=True)
class SafetyGateConfig:
    execute_threshold: float = 0.80
    restrict_threshold: float = 0.60
    maximum_entropy: float = 0.95
    max_action_age_s: float = 0.50
    future_tolerance_s: float = 0.05
    max_signal_age_s: float = 0.50
    minimum_signal_quality: float = 0.50
    restricted_demand: float = 0.50
    required_signals: tuple[str, ...] = ()
    allowed_actions: tuple[str, ...] = ()
    safe_action: str = "safe_stop"
    persistence_required: int = 2
    persistence_window: int = 3
    recovery_clean_windows: int = 2
    max_compensation_s: float = 5.0
    audit_limit: int = 256

    def validate(self) -> None:
        if not 0 <= self.restrict_threshold <= self.execute_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 <= restrict <= execute <= 1")
        for name in ("maximum_entropy", "minimum_signal_quality", "restricted_demand"):
            value = getattr(self, name)
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("max_action_age_s", "max_signal_age_s", "max_compensation_s"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not isfinite(self.future_tolerance_s) or self.future_tolerance_s < 0:
            raise ValueError("future tolerance must be non-negative and finite")
        if not 1 <= self.persistence_required <= self.persistence_window or self.recovery_clean_windows < 0:
            raise ValueError("invalid persistence or hysteresis settings")
        if not self.safe_action or not 1 <= self.audit_limit <= 10000:
            raise ValueError("invalid safe action or audit limit")


@dataclass(frozen=True)
class SafetyResult:
    requested_action: str
    output_action: str
    decision: SafetyDecision
    demand: float
    confidence: float
    entropy: float
    reasons: tuple[str, ...]

    @property
    def approved(self) -> bool:
        return self.decision in (SafetyDecision.APPROVED, SafetyDecision.RESTRICTED)


@dataclass(frozen=True)
class AuditRecord:
    created_at: float
    mode: str
    requested_action: str
    output_action: str
    decision: str
    demand: float
    reasons: tuple[str, ...]


def normalized_entropy(probabilities: dict[str, float]) -> float:
    if len(probabilities) <= 1:
        return 0.0
    values = [value for value in probabilities.values() if value > 0]
    return float(-sum(value * log(value) for value in values) / log(len(probabilities)))


class SafetyGate:
    """Authorize only simulated actions; observation never emits control output."""

    def __init__(self, config: SafetyGateConfig | None = None, *, mode: OperatingMode = OperatingMode.OBSERVATION) -> None:
        self.config = config or SafetyGateConfig()
        self.config.validate()
        self.mode = OperatingMode(mode)
        self._latched = False
        self._recent: deque[str] = deque(maxlen=self.config.persistence_window)
        self._restricted_remaining = 0
        self._audit: deque[AuditRecord] = deque(maxlen=self.config.audit_limit)

    @property
    def latched(self) -> bool:
        return self._latched

    @property
    def audit(self) -> tuple[AuditRecord, ...]:
        return tuple(self._audit)

    def reset(self, now: float, *, emergency_cleared: bool = False) -> None:
        if not isfinite(now):
            raise ValueError("reset time must be finite")
        if self._latched and not emergency_cleared:
            raise RuntimeError("emergency stop requires an explicit cleared confirmation")
        self._latched = False
        self._recent.clear()
        self._restricted_remaining = 0

    def _result(self, proposal: ActionProposal, decision: SafetyDecision, action: str, demand: float, entropy: float, reasons: list[str], now: float) -> SafetyResult:
        result = SafetyResult(proposal.name, action, decision, float(demand), proposal.confidence, entropy, tuple(dict.fromkeys(reasons)))
        self._audit.append(AuditRecord(float(now), self.mode.value, result.requested_action, result.output_action, result.decision.value, result.demand, result.reasons))
        return result

    def _reject(self, proposal: ActionProposal, entropy: float, reasons: list[str], now: float) -> SafetyResult:
        self._recent.clear()
        return self._result(proposal, SafetyDecision.REJECTED, self.config.safe_action, 0.0, entropy, reasons, now)

    def evaluate(self, proposal: ActionProposal, context: SafetyContext) -> SafetyResult:
        cfg = self.config
        now = context.now
        entropy = normalized_entropy(proposal.probabilities) if proposal.valid else 1.0
        if context.emergency_stop:
            self._latched = True
        if self.mode == OperatingMode.OBSERVATION:
            return self._result(proposal, SafetyDecision.OBSERVED, cfg.safe_action, 0.0, entropy, ["observation_mode", *(["emergency_stop_latched"] if self._latched else [])], now)
        if self.mode == OperatingMode.HARDWARE:
            return self._reject(proposal, entropy, ["hardware_mode_not_implemented"], now)
        if self._latched:
            return self._reject(proposal, entropy, ["emergency_stop_latched"], now)

        faults: list[str] = []
        if not proposal.valid:
            faults.append("invalid_action_or_probabilities")
        if not isfinite(now) or not isfinite(proposal.created_at):
            faults.append("invalid_timestamp")
        else:
            age = now - proposal.created_at
            if age > cfg.max_action_age_s:
                faults.append("stale_action")
            if age < -cfg.future_tolerance_s:
                faults.append("timestamp_in_future")
        for name in cfg.required_signals:
            timestamp = context.signal_timestamps.get(name)
            quality = context.signal_quality.get(name, 0.0)
            if timestamp is None or not isfinite(timestamp):
                faults.append(f"missing_signal:{name}")
            elif now - timestamp > cfg.max_signal_age_s:
                faults.append(f"stale_signal:{name}")
            elif timestamp - now > cfg.future_tolerance_s:
                faults.append(f"future_signal:{name}")
            if not isfinite(quality) or quality < cfg.minimum_signal_quality:
                faults.append(f"low_quality_signal:{name}")
        for name, value in context.measurements.items():
            if not isfinite(value):
                faults.append(f"invalid_measurement:{name}")
                continue
            lower, upper = context.independent_limits.get(name, (None, None))
            if lower is not None and value < lower or upper is not None and value > upper:
                faults.append(f"independent_limit:{name}")
        if cfg.allowed_actions and proposal.name not in (*cfg.allowed_actions, cfg.safe_action):
            faults.append("action_not_allowed")
        if proposal.compensation_active:
            started = proposal.compensation_started_at
            if not proposal.independent_support:
                faults.append("compensation_without_independent_support")
            if started is None or not isfinite(started) or not 0 <= now - started <= cfg.max_compensation_s:
                faults.append("compensation_timeout_or_invalid_start")
            if proposal.demand > cfg.restricted_demand:
                faults.append("compensation_demand_too_high")
        if faults:
            return self._reject(proposal, entropy, faults, now)
        if proposal.name == cfg.safe_action:
            self._recent.clear()
            self._restricted_remaining = 0
            return self._result(proposal, SafetyDecision.APPROVED, cfg.safe_action, 0.0, entropy, ["safe_action"], now)
        if entropy > cfg.maximum_entropy:
            return self._reject(proposal, entropy, ["uncertainty_too_high"], now)
        if proposal.confidence < cfg.restrict_threshold:
            return self._reject(proposal, entropy, ["confidence_too_low"], now)

        self._recent.append(proposal.name)
        votes = sum(value == proposal.name for value in self._recent)
        if votes < cfg.persistence_required:
            # A persistence wait is not a new fault; retain the evidence window.
            return self._result(proposal, SafetyDecision.REJECTED, cfg.safe_action, 0.0, entropy, ["awaiting_decision_persistence"], now)
        if proposal.confidence >= cfg.execute_threshold and self._restricted_remaining == 0:
            return self._result(proposal, SafetyDecision.APPROVED, proposal.name, proposal.demand, entropy, ["confidence_and_independent_checks_accepted"], now)
        if proposal.confidence >= cfg.execute_threshold:
            self._restricted_remaining -= 1
            reasons = ["restriction_hysteresis"]
        else:
            self._restricted_remaining = cfg.recovery_clean_windows
            reasons = ["moderate_confidence"]
        return self._result(proposal, SafetyDecision.RESTRICTED, proposal.name, min(proposal.demand, cfg.restricted_demand), entropy, reasons, now)
