import numpy as np
import pytest

from neurocore.brain import BrainConfig, ChannelReliability, SpikingDecisionCircuit, StreamingBrain

LABELS = ("normal", "bearing_fault", "thermal_fault")


def vote(label: str, strength: float = 0.85) -> dict[str, float]:
    return {name: strength if name == label else (1 - strength) / 2 for name in LABELS}


def test_generic_spiking_circuit_decides_and_abstains():
    circuit = SpikingDecisionCircuit(LABELS, seed=3)
    row = np.array([[[[vote("bearing_fault")[name] for name in LABELS]]]])
    strong = np.tile(row, (8, 3, 1, 1))
    result = circuit.run(strong, np.ones(1))
    assert np.all(result.decision == 1)
    assert all(result.prediction(index).valid for index in range(8))
    uniform = np.full((4, 3, 1, 3), 1 / 3)
    assert np.all(circuit.run(uniform, np.ones(1)).decision == -1)


def test_streaming_conflict_missing_and_corrupt_evidence():
    brain = StreamingBrain(("electrical", "vibration"), LABELS, seed=2)
    for step in range(8):
        result = brain.push({"electrical": vote("bearing_fault", 0.75), "vibration": vote("thermal_fault", 0.75)}, step * 0.1)
        assert result is None
        assert brain.last_status == "conflict"
    corrupt = StreamingBrain(("electrical",), LABELS).push({"electrical": {name: float("nan") for name in LABELS}}, 1.0)
    assert corrupt is None
    missing = StreamingBrain(("electrical", "vibration"), LABELS, seed=1)
    result = None
    for step in range(10):
        result = missing.push({"electrical": vote("normal")}, step * 0.1)
        if result:
            break
    assert result is not None and result.label == "normal"


def test_reliability_requires_trusted_feedback_and_is_bounded():
    learner = ChannelReliability(("a", "b"), rate=0.1)
    learner.update(1.0, (True, False), (True, True), trusted=False)
    assert learner.gains == {"a": 1.0, "b": 1.0}
    for _ in range(100):
        learner.update(1.0, (True, False), (True, True), trusted=True)
    assert learner.gains["a"] == 1.0 and learner.gains["b"] == learner.lower


def test_bad_circuit_input_is_rejected():
    circuit = SpikingDecisionCircuit(LABELS)
    with pytest.raises(ValueError):
        circuit.run(np.full((1, 1, 1, 3), np.nan), np.ones(1))
    with pytest.raises(ValueError):
        SpikingDecisionCircuit(("same", "same"))
    with pytest.raises(ValueError):
        BrainConfig(dt_s=0).validate()
