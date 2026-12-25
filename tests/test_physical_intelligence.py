from __future__ import annotations

import json

import numpy as np
import pytest

from neurocore.physical_intelligence import EventPredictiveMemory


def train_shared(circuit: EventPredictiveMemory) -> None:
    for index in range(30):
        value = np.array([0.1 * index, -0.05 * index])
        circuit.observe(
            "machine",
            value,
            action=[1.0],
            context_id="source",
            session_id="training",
            learn=True,
            update_shared=True,
            event_gated=False,
        )


def test_new_session_resets_transient_state_but_retains_learning() -> None:
    circuit = EventPredictiveMemory(2, action_dimensions=1)
    train_shared(circuit)
    learned = circuit.shared_weights.copy()
    first = circuit.observe(
        "machine", [3.0, 3.0], context_id="source", session_id="new-recording"
    )
    second = circuit.observe(
        "machine",
        [3.1, 3.1],
        action=[1.0],
        context_id="source",
        session_id="new-recording",
    )
    assert first.warmup
    assert not second.warmup
    np.testing.assert_array_equal(circuit.shared_weights, learned)
    assert np.linalg.norm(second.predicted) > 0


def test_new_context_uses_shared_model_instead_of_empty_prediction() -> None:
    circuit = EventPredictiveMemory(2, action_dimensions=1)
    train_shared(circuit)
    circuit.observe("machine", [3.0, 3.0], context_id="unseen", session_id="one")
    clone = EventPredictiveMemory(2, action_dimensions=1)
    clone.restore(circuit.checkpoint())
    expected = clone.observe(
        "machine", [3.1, 3.1], action=[1.0], context_id="unseen", session_id="one"
    ).predicted
    report = circuit.observe(
        "machine", [3.1, 3.1], action=[1.0], context_id="unseen", session_id="one"
    )
    np.testing.assert_allclose(report.predicted, expected, atol=1e-12)
    assert np.linalg.norm(clone.shared_weights) > 0
    assert np.count_nonzero(circuit.adapters[("machine", "unseen")].weights) == 0


def test_every_timescale_and_delayed_action_tap_enters_features() -> None:
    circuit = EventPredictiveMemory(2, action_dimensions=1, action_taps=2)
    circuit.observe("e", [1.0, 2.0], action=[0.25], session_id="s")
    circuit.observe("e", [2.0, 4.0], action=[0.75], session_id="s")
    features = circuit.features("e", session_id="s")
    session = circuit.sessions[("e", "default", "s")]
    np.testing.assert_allclose(features[1:3], session.fast)
    np.testing.assert_allclose(features[3:5], session.medium)
    np.testing.assert_allclose(features[5:7], session.slow)
    np.testing.assert_allclose(features[7:9], np.tanh(session.fast))
    np.testing.assert_allclose(features[9:], [0.75, 0.25])


def test_zero_health_blocks_learning_and_raw_dropout_state() -> None:
    circuit = EventPredictiveMemory(2, action_dimensions=1)
    train_shared(circuit)
    circuit.observe("machine", [3.0, 3.0], context_id="source", session_id="dropout")
    before_weights = circuit.shared_weights.copy()
    before_adapter = circuit.adapters[("machine", "source")].weights.copy()
    before_variance = circuit.adapters[("machine", "source")].residual_variance.copy()
    before_std = circuit.observe(
        "machine",
        [3.1, 3.1],
        action=[1.0],
        context_id="source",
        session_id="dropout",
    ).predicted_std
    report = circuit.observe(
        "machine",
        [100.0, -100.0],
        action=[1.0],
        context_id="source",
        session_id="dropout",
        sensor_health=[0.0, 0.0],
        learn=True,
        event_gated=False,
    )
    np.testing.assert_array_equal(circuit.shared_weights, before_weights)
    np.testing.assert_array_equal(
        circuit.adapters[("machine", "source")].weights, before_adapter
    )
    np.testing.assert_array_equal(
        circuit.adapters[("machine", "source")].residual_variance, before_variance
    )
    assert not report.update_applied
    assert np.all(report.predicted_std > before_std)
    assert np.max(np.abs(circuit.sessions[("machine", "source", "dropout")].fast)) < 10


def test_event_gate_skips_small_errors_but_updates_large_errors() -> None:
    circuit = EventPredictiveMemory(1, action_dimensions=0, event_threshold=2.0)
    circuit.observe("e", [0.0], learn=True, update_shared=True, event_gated=False)
    for _ in range(8):
        circuit.observe("e", [0.0], learn=True, update_shared=True, event_gated=False)
    updates = circuit.shared_updates
    quiet = circuit.observe("e", [0.0], learn=True, update_shared=True)
    event = circuit.observe("e", [2.0], learn=True, update_shared=True)
    assert not quiet.update_applied
    assert circuit.shared_updates == updates + 1
    assert event.update_applied


def test_checkpoint_roundtrip_is_deterministic_and_json_compatible() -> None:
    circuit = EventPredictiveMemory(2, action_dimensions=1)
    train_shared(circuit)
    circuit.observe("machine", [3.0, 3.0], context_id="source", session_id="checkpoint")
    payload = json.loads(json.dumps(circuit.checkpoint()))
    restored = EventPredictiveMemory(1)
    restored.restore(payload)
    kwargs = {
        "entity_id": "machine",
        "sensory": [3.2, 3.1],
        "action": [0.5],
        "context_id": "source",
        "session_id": "checkpoint",
        "sensor_health": [1.0, 0.5],
        "learn": True,
    }
    expected = circuit.observe(**kwargs)
    actual = restored.observe(**kwargs)
    np.testing.assert_allclose(actual.predicted, expected.predicted)
    np.testing.assert_allclose(actual.predicted_std, expected.predicted_std)
    np.testing.assert_allclose(
        restored.adapters[("machine", "source")].weights,
        circuit.adapters[("machine", "source")].weights,
    )
    assert actual.update_applied == expected.update_applied


def test_transfer_from_copies_persistent_memory_only() -> None:
    circuit = EventPredictiveMemory(1, action_dimensions=0)
    circuit.observe("e", [1.0], context_id="old", session_id="a")
    circuit.observe("e", [2.0], context_id="old", session_id="a", learn=True)
    circuit.open("e", "new", "b", transfer_from=("e", "old"))
    np.testing.assert_array_equal(
        circuit.adapters[("e", "new")].weights,
        circuit.adapters[("e", "old")].weights,
    )
    assert not circuit.sessions[("e", "new", "b")].initialized


def test_large_errors_remain_finite_and_weights_stay_bounded() -> None:
    circuit = EventPredictiveMemory(2, action_dimensions=1, max_weight_norm=2.0)
    circuit.observe("e", [0.0, 0.0])
    for _ in range(100):
        report = circuit.observe(
            "e",
            [1e6, -1e6],
            action=[1e3],
            learn=True,
            event_gated=False,
        )
        assert np.isfinite(report.prediction_error)
    norms = np.linalg.norm(circuit.adapters[("e", "default")].weights, axis=0)
    assert np.all(norms <= 2.0 + 1e-12)
    assert np.all(np.isfinite(circuit.adapters[("e", "default")].weights))


def test_subject_and_session_contract_isolated_without_control_output() -> None:
    circuit = EventPredictiveMemory(2, action_dimensions=1)
    circuit.observe("subject-a", [0.2, 0.1], context_id="movement", session_id="one")
    circuit.observe("subject-b", [2.0, 1.0], context_id="movement", session_id="one")
    circuit.adapters[("subject-a", "movement")].weights[:] = 3.0
    assert np.count_nonzero(circuit.adapters[("subject-b", "movement")].weights) == 0
    report = circuit.observe(
        "subject-a", [0.3, 0.2], context_id="movement", session_id="two"
    )
    assert report.entity_id == "subject-a"
    assert report.session_id == "two"
    assert not hasattr(report, "control_authorized")


def test_invalid_inputs_and_unknown_transfer_are_rejected() -> None:
    circuit = EventPredictiveMemory(2)
    with pytest.raises(ValueError, match="wrong shape"):
        circuit.observe("e", [1.0])
    with pytest.raises(ValueError, match="health"):
        circuit.observe("e", [1.0, 2.0], sensor_health=[-1.0, 2.0])
    with pytest.raises(KeyError, match="unknown transfer"):
        circuit.open("e", "new", "s", transfer_from=("missing", "source"))


def test_asynchronous_event_contract_and_checkpoint_timestamp() -> None:
    circuit = EventPredictiveMemory(1, action_dimensions=0)
    first = circuit.observe(
        "subject",
        [0.1],
        context_id="movement",
        session_id="eeg",
        timestamp=0.01,
        event_id="movement-onset",
    )
    second = circuit.observe(
        "subject",
        [0.2],
        context_id="movement",
        session_id="eeg",
        timestamp=0.037,
    )
    assert first.event_id == "movement-onset"
    assert second.timestamp == 0.037
    with pytest.raises(ValueError, match="nondecreasing"):
        circuit.observe(
            "subject",
            [0.3],
            context_id="movement",
            session_id="eeg",
            timestamp=0.02,
        )
    restored = EventPredictiveMemory(1, action_dimensions=0)
    restored.restore(circuit.checkpoint())
    assert restored.sessions[("subject", "movement", "eeg")].last_timestamp == 0.037
