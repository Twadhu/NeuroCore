from __future__ import annotations

import json

import numpy as np
import pytest

from neurocore import ReliableDeviationMonitor


def record(index: int, *, entity: str = "a", residual: float = 0.1) -> dict:
    return {
        "entity_id": entity,
        "context_id": "c",
        "session_id": f"s-{entity}",
        "observed": np.array([1.0 + residual, -1.0 + residual]),
        "physical_predicted": np.array([1.0, -1.0]),
        "persistence_predicted": np.array([1.0, -1.0]),
        "health": np.ones(2),
        "index": index,
    }


def fitted_monitor(**overrides) -> ReliableDeviationMonitor:
    options = {"dimensions": 2, "entity_conditioned": True, "evidence_mode": "signed_cusum"}
    options.update(overrides)
    monitor = ReliableDeviationMonitor(**options)
    monitor.fit([record(index) for index in range(1, 80)])
    return monitor


def test_missing_health_abstains_and_cannot_authorize_learning() -> None:
    monitor = fitted_monitor()
    monitor.observe(
        entity_id="a", context_id="c", session_id="test",
        observed=[1, -1], physical_predicted=[1, -1], sensor_health=[1, 1],
    )
    before = monitor.checkpoint()
    decision = monitor.observe(
        entity_id="a", context_id="c", session_id="test",
        observed=[99, 99], physical_predicted=[1, -1], sensor_health=[0, 0],
        learning_requested=True,
    )
    assert decision.abstain
    assert not decision.alarm
    assert not decision.learning_authorized
    assert not decision.quantile_updated
    assert decision.evidence == 0.0
    assert decision.interval_half_width[0] > before["arrays"]["interval_quantile"][0] * before["arrays"]["global_scale"][0]


def test_unseen_entity_uses_global_scale() -> None:
    monitor = fitted_monitor()
    decision = monitor.observe(
        entity_id="unseen", context_id="new", session_id="test",
        observed=[1, -1], physical_predicted=[1, -1], sensor_health=[1, 1],
    )
    np.testing.assert_array_equal(decision.scale, monitor.global_scale)
    assert decision.unseen_entity_fallback


def test_checkpoint_round_trip_is_deterministic_and_json_compatible() -> None:
    monitor = fitted_monitor(conformal=True, adaptive_quantile=True)
    for index in range(4):
        monitor.observe(
            entity_id="a", context_id="c", session_id="test",
            observed=[1.1 + index * 0.01, -0.9], physical_predicted=[1, -1],
            sensor_health=[1, 1], learning_requested=True,
        )
    encoded = json.dumps(monitor.checkpoint(), sort_keys=True)
    restored = ReliableDeviationMonitor(2)
    restored.restore(json.loads(encoded))
    kwargs = {
        "entity_id": "a", "context_id": "c", "session_id": "test",
        "observed": [1.3, -0.8], "physical_predicted": [1, -1],
        "sensor_health": [1, 1], "learning_requested": True,
    }
    expected = monitor.observe(**kwargs)
    actual = restored.observe(**kwargs)
    for field_name in expected.__dataclass_fields__:
        left = getattr(expected, field_name)
        right = getattr(actual, field_name)
        if isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        else:
            assert left == right
    assert json.dumps(restored.checkpoint(), sort_keys=True) == json.dumps(monitor.checkpoint(), sort_keys=True)


def test_fault_statistics_and_quantile_do_not_update_without_authorization() -> None:
    monitor = fitted_monitor(conformal=True, adaptive_quantile=True)
    monitor.observe(
        entity_id="a", context_id="c", session_id="test",
        observed=[1, -1], physical_predicted=[1, -1], sensor_health=[1, 1],
    )
    before = monitor.checkpoint()
    decision = monitor.observe(
        entity_id="a", context_id="c", session_id="test",
        observed=[20, 20], physical_predicted=[1, -1], sensor_health=[1, 1],
        learning_requested=False,
    )
    assert decision.alarm
    assert not decision.learning_authorized
    assert not decision.quantile_updated
    assert before["arrays"] == monitor.checkpoint()["arrays"]


def test_calibration_does_not_leave_hidden_session_evidence() -> None:
    monitor = fitted_monitor()
    assert monitor.sessions == {}
    assert monitor.calibration_records == 79
    assert np.isfinite(monitor.threshold)


def test_invalid_health_and_unfitted_use_fail_closed() -> None:
    monitor = ReliableDeviationMonitor(2)
    with pytest.raises(RuntimeError):
        monitor.observe(
            entity_id="a", context_id="c", session_id="s", observed=[0, 0],
            physical_predicted=[0, 0], sensor_health=[1, 1],
        )
    with pytest.raises(ValueError):
        monitor.fit([{**record(0), "health": np.array([2.0, 1.0])}])
