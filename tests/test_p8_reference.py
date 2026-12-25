from __future__ import annotations

import numpy as np
import pytest

from neurocore import (
    EventPredictiveMemory,
    PortableP8Reference,
    Q16P8Reference,
    ReliableDeviationMonitor,
)


def references(seed: int = 81):
    rng = np.random.default_rng(seed)
    core = EventPredictiveMemory(2, action_dimensions=2, action_taps=3)
    core.shared_weights = rng.normal(0, 0.04, (15, 2))
    core.shared_variance = np.array([0.01, 0.02])
    core.open("entity", "context", "session")
    adapter = core.adapters[("entity", "context")]
    adapter.weights = rng.normal(0, 0.01, (15, 2))
    adapter.residual_variance = np.array([0.01, 0.02])
    records = []
    previous = np.zeros(2)
    for index in range(80):
        observed = rng.normal(0, 0.1, 2)
        records.append({
            "entity_id": "entity", "context_id": "context", "session_id": "calibration",
            "observed": observed, "physical_predicted": np.zeros(2),
            "persistence_predicted": previous, "health": np.ones(2), "index": index,
        })
        previous = observed
    monitor = ReliableDeviationMonitor(2, physical_weight=0.25)
    monitor.fit(records)
    scalar = PortableP8Reference.from_event_memory(core, "entity", "context", "session", monitor)
    return core, monitor, scalar


def test_scalar_float64_matches_event_memory_and_monitor() -> None:
    core, monitor, scalar = references()
    rng = np.random.default_rng(82)
    for index in range(100):
        observed = rng.normal(0, 0.3, 2)
        action = rng.uniform(-1, 1, 2)
        health = np.ones(2)
        if index % 17 == 0:
            health[index % 2] = 0
        expected = scalar.observe(observed, action, health, learn=True)
        report = core.observe(
            "entity", observed, action=action, context_id="context", session_id="session",
            sensor_health=health, learn=expected.learning_authorized,
        )
        decision = monitor.observe(
            entity_id="entity", context_id="context", session_id="session",
            observed=observed, physical_predicted=report.predicted,
            sensor_health=health, learning_requested=True,
        )
        np.testing.assert_allclose(expected.physical_predicted, report.predicted, atol=1e-12, rtol=0)
        np.testing.assert_allclose(expected.auxiliary_predicted, decision.auxiliary_predicted, atol=1e-12, rtol=0)
        assert abs(expected.evidence - decision.evidence) <= 1e-12
        assert expected.alarm == decision.alarm
        assert expected.learning_authorized == decision.learning_authorized
        assert expected.update_applied == report.update_applied


@pytest.mark.xfail(
    reason="Pre-registered Q16.16 long-run target fails after event-gate divergence at step 1705",
    strict=True,
)
def test_float32_and_q16_remain_finite_over_extended_operation() -> None:
    core, monitor, _ = references()
    float32 = PortableP8Reference.from_event_memory(
        core, "entity", "context", "session", monitor, float32=True
    )
    q16 = Q16P8Reference(
        core.shared_weights + core.adapters[("entity", "context")].weights,
        core.adapters[("entity", "context")].residual_variance,
        monitor.global_scale, monitor.interval_quantile, monitor.threshold,
        shared_weights=core.shared_weights,
    )
    rng = np.random.default_rng(83)
    float_errors = []
    fixed_errors = []
    reference = PortableP8Reference.from_event_memory(core, "entity", "context", "session", monitor)
    for index in range(2000):
        observed = np.clip(rng.normal(0, 0.25, 2), -3, 3)
        action = rng.uniform(-1, 1, 2)
        health = np.ones(2)
        if index % 97 in (10, 11, 12):
            health[index % 2] = 0
        expected = reference.observe(observed, action, health, learn=True)
        single = float32.observe(observed, action, health, learn=True)
        fixed = q16.observe(observed, action, health, learn=True)
        float_errors.extend(np.abs(expected.physical_predicted - single.physical_predicted))
        fixed_errors.extend(np.abs(expected.physical_predicted - fixed.physical_predicted))
        assert np.all(np.isfinite(single.physical_predicted))
        assert np.all(np.isfinite(fixed.physical_predicted))
        assert np.all(np.isfinite(q16.weights))
    assert max(float_errors) < 5e-4
    assert max(fixed_errors) < 5e-3
    assert q16.saturations == 0
    assert q16.int64_overflows == 0


def test_q16_saturation_is_reported() -> None:
    q16 = Q16P8Reference(
        np.full((15, 2), 1e9), [1e9, 1e9], [1e9, 1e9], [1e9, 1e9], 1e9
    )
    assert q16.saturations > 0
    step = q16.observe([1e9, -1e9], [1e9, 1e9], [1, 1])
    assert step.saturations > 0
    assert np.all(np.isfinite(step.physical_predicted))


def test_p8_1_ambiguous_decision_guard_on_preserved_adverse_trace() -> None:
    """The P8.1 opt-in guard passes the trace retained as an xfail above."""

    core, monitor, _ = references()
    kwargs = {"decision_margin": 0.01}
    reference = PortableP8Reference.from_event_memory(
        core, "entity", "context", "session", monitor, **kwargs
    )
    q16 = Q16P8Reference(
        core.shared_weights + core.adapters[("entity", "context")].weights,
        core.adapters[("entity", "context")].residual_variance,
        monitor.global_scale, monitor.interval_quantile, monitor.threshold,
        shared_weights=core.shared_weights,
        **kwargs,
    )
    rng = np.random.default_rng(83)
    maximum_error = 0.0
    ambiguous = 0
    for index in range(2000):
        observed = np.clip(rng.normal(0, 0.25, 2), -3, 3)
        action = rng.uniform(-1, 1, 2)
        health = np.ones(2)
        if index % 97 in (10, 11, 12):
            health[index % 2] = 0
        expected = reference.observe(observed, action, health, learn=True)
        fixed = q16.observe(observed, action, health, learn=True)
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(expected.physical_predicted - fixed.physical_predicted))),
        )
        assert expected.update_applied == fixed.update_applied
        ambiguous += int(expected.decision_ambiguous or fixed.decision_ambiguous)
    assert maximum_error < 5e-3
    assert ambiguous > 0
    assert q16.saturations == 0
    assert q16.int64_overflows == 0


def test_p8_2_single_source_integer_gate_synchronizes_adverse_trace() -> None:
    core, monitor, _ = references()
    kwargs = {"decision_margin": 0.01}
    reference = PortableP8Reference.from_event_memory(
        core, "entity", "context", "session", monitor, **kwargs
    )
    q16 = Q16P8Reference(
        core.shared_weights + core.adapters[("entity", "context")].weights,
        core.adapters[("entity", "context")].residual_variance,
        monitor.global_scale, monitor.interval_quantile, monitor.threshold,
        shared_weights=core.shared_weights,
        **kwargs,
    )
    rng = np.random.default_rng(83)
    maximum_error = 0.0
    for index in range(2000):
        observed = np.clip(rng.normal(0, 0.25, 2), -3, 3)
        action = rng.uniform(-1, 1, 2)
        health = np.ones(2)
        if index % 97 in (10, 11, 12):
            health[index % 2] = 0
        fixed = q16.observe(observed, action, health, learn=True)
        expected = reference.observe(
            observed, action, health, learn=True, authoritative_step=fixed
        )
        assert expected.alarm == fixed.alarm
        assert expected.learning_authorized == fixed.learning_authorized
        assert expected.update_applied == fixed.update_applied
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(expected.physical_predicted - fixed.physical_predicted))),
        )
    assert maximum_error <= 5e-3
    assert q16.saturations == 0
    assert q16.int64_overflows == 0
