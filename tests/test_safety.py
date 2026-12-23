import pytest

from neurocore.safety import (
    ActionProposal,
    OperatingMode,
    SafetyContext,
    SafetyDecision,
    SafetyGate,
    SafetyGateConfig,
)


def proposal(name="continue", confidence=0.95, now=10.0, **kwargs):
    return ActionProposal(name, {name: confidence, "other": 1 - confidence}, now, **kwargs)


def context(now=10.0, **kwargs):
    values = {"now": now, "signal_timestamps": {"speed": now}, "signal_quality": {"speed": 1.0}}
    values.update(kwargs)
    return SafetyContext(**values)


def gate(**kwargs):
    options = {"required_signals": ("speed",), "allowed_actions": ("continue", "reduce_demand", "use_virtual_sensor")}
    options.update(kwargs)
    return SafetyGate(SafetyGateConfig(**options), mode=OperatingMode.SIMULATION)


def test_observation_never_emits_control_and_hardware_is_disabled():
    observation = SafetyGate(SafetyGateConfig(persistence_required=1), mode=OperatingMode.OBSERVATION)
    result = observation.evaluate(proposal(), context())
    assert result.decision is SafetyDecision.OBSERVED and result.demand == 0
    hardware = SafetyGate(SafetyGateConfig(persistence_required=1), mode=OperatingMode.HARDWARE)
    assert hardware.evaluate(proposal(), context()).decision is SafetyDecision.REJECTED


def test_confident_action_requires_persistence_then_approves():
    safety = gate()
    assert "awaiting_decision_persistence" in safety.evaluate(proposal(), context()).reasons
    result = safety.evaluate(proposal(now=10.1), context(now=10.1))
    assert result.approved and result.output_action == "continue" and result.demand == 1
    assert safety.audit


def test_stale_missing_invalid_and_independent_limits_reject():
    safety = gate(persistence_required=1)
    assert "stale_action" in safety.evaluate(proposal(now=1), context()).reasons
    assert "stale_signal:speed" in safety.evaluate(proposal(), context(signal_timestamps={"speed": 0})).reasons
    assert "invalid_action_or_probabilities" in safety.evaluate(proposal(confidence=1.5), context()).reasons
    limited = context(measurements={"temperature_c": 95.0}, independent_limits={"temperature_c": (None, 90.0)})
    assert "independent_limit:temperature_c" in safety.evaluate(proposal(), limited).reasons


def test_emergency_stop_latches_until_explicit_reset():
    safety = gate(persistence_required=1)
    assert safety.evaluate(proposal(), context(emergency_stop=True)).decision is SafetyDecision.REJECTED
    assert "emergency_stop_latched" in safety.evaluate(proposal(), context()).reasons
    with pytest.raises(RuntimeError):
        safety.reset(11)
    safety.reset(11, emergency_cleared=True)
    assert safety.evaluate(proposal(now=11), context(now=11)).approved


def test_compensation_is_bounded_timed_and_independently_supported():
    safety = gate(persistence_required=1)
    unsupported = proposal("use_virtual_sensor", compensation_active=True, independent_support=False, compensation_started_at=9.0)
    assert "compensation_without_independent_support" in safety.evaluate(unsupported, context()).reasons
    high = proposal("use_virtual_sensor", demand=0.9, compensation_active=True, independent_support=True, compensation_started_at=9.0)
    assert "compensation_demand_too_high" in safety.evaluate(high, context()).reasons
    expired = proposal("use_virtual_sensor", demand=0.4, compensation_active=True, independent_support=True, compensation_started_at=1.0)
    assert "compensation_timeout_or_invalid_start" in safety.evaluate(expired, context()).reasons
    valid = proposal("use_virtual_sensor", demand=0.4, compensation_active=True, independent_support=True, compensation_started_at=9.0)
    assert safety.evaluate(valid, context()).approved


def test_moderate_confidence_restricts_and_hysteresis_releases_gradually():
    safety = gate(persistence_required=1, recovery_clean_windows=1)
    moderate = proposal(confidence=0.7)
    restricted = safety.evaluate(moderate, context())
    assert restricted.decision is SafetyDecision.RESTRICTED and restricted.demand == 0.5
    held = safety.evaluate(proposal(now=10.1), context(now=10.1))
    assert held.decision is SafetyDecision.RESTRICTED
    released = safety.evaluate(proposal(now=10.2), context(now=10.2))
    assert released.decision is SafetyDecision.APPROVED
