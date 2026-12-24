import numpy as np

from neurocore import (
    ActionPhysicalPredictionCircuit,
    load_runtime_checkpoint,
    save_runtime_checkpoint,
)


def test_entity_context_state_is_isolated():
    circuit = ActionPhysicalPredictionCircuit(dimensions=3, action_dimensions=2)
    first = circuit.observe("machine-a", [0.1, 0.2, 0.3], action=[0.5, 0.2])
    second = circuit.observe("machine-b", [0.9, 0.8, 0.7], action=[0.2, 0.8])
    assert first.entity_id == "machine-a"
    assert second.entity_id == "machine-b"
    assert not np.array_equal(first.observed, second.observed)


def test_prediction_updates_after_transition_and_sensor_health():
    circuit = ActionPhysicalPredictionCircuit(dimensions=3, action_dimensions=2)
    circuit.observe("machine-a", [0.1, 0.2, 0.3], action=[0.5, 0.2], learn_normal=True)
    result = circuit.observe(
        "machine-a",
        [0.2, 0.3, 0.4],
        action=[0.6, 0.3],
        sensor_health=[1.0, 1.0, 0.0],
        learn_normal=True,
    )
    assert result.sequence == 2
    assert result.sensor_health.tolist() == [1.0, 1.0, 0.0]
    assert np.isfinite(result.surprise)


def test_physical_prediction_checkpoint_save_load_and_restore(tmp_path):
    circuit = ActionPhysicalPredictionCircuit(dimensions=2, action_dimensions=1)
    circuit.observe("machine-a", [0.2, 0.3], action=[0.4], context_id="loaded", learn_normal=True)
    circuit.observe("machine-a", [0.3, 0.4], action=[0.5], context_id="loaded", learn_normal=True)
    checkpoint = circuit.checkpoint("machine-a", "loaded")
    path = tmp_path / "physical.json"
    save_runtime_checkpoint(path, checkpoint)
    restored = load_runtime_checkpoint(path)

    restored_circuit = ActionPhysicalPredictionCircuit(dimensions=2, action_dimensions=1)
    restored_circuit.restore(restored)
    result = restored_circuit.observe(
        "machine-a", [0.4, 0.5], action=[0.6], context_id="loaded"
    )
    assert result.sequence == 3
