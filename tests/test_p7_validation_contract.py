import numpy as np

from neurocore import ActionPhysicalPredictionCircuit


def test_p7_entity_context_isolation_contract():
    circuit = ActionPhysicalPredictionCircuit(dimensions=3, action_dimensions=2)
    circuit.observe("machine-a", [0.1, 0.2, 0.3], action=[0.5, 0.2], context_id="loaded")
    circuit.observe("machine-b", [0.8, 0.7, 0.6], action=[0.2, 0.8], context_id="loaded")
    assert set(circuit.states) == {("machine-a", "loaded"), ("machine-b", "loaded")}


def test_p7_missing_sensor_contract():
    circuit = ActionPhysicalPredictionCircuit(dimensions=3, action_dimensions=2)
    circuit.observe("machine-a", [0.1, 0.2, 0.3], action=[0.5, 0.2])
    result = circuit.observe(
        "machine-a",
        [0.2, 0.3, 999.0],
        action=[0.6, 0.3],
        sensor_health=[1.0, 1.0, 0.0],
        learn_normal=True,
    )
    assert result.sensor_health[-1] == 0.0
    assert np.isfinite(result.surprise)


def test_p7_prediction_contract_has_no_actuator_authority():
    circuit = ActionPhysicalPredictionCircuit(dimensions=2, action_dimensions=1)
    result = circuit.observe("machine-a", [0.1, 0.2], action=[0.4])
    assert hasattr(result, "predicted")
    assert hasattr(result, "persistent_deviation")
    assert not hasattr(result, "actuator_command")
    assert not hasattr(result, "safety_decision")
