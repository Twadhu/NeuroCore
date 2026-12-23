import json

import pytest

from neurocore.brain import ChannelReliability
from neurocore.learning import RewardModulatedPlasticity
from neurocore.memory import (
    ContextMemory,
    LearningCheckpointError,
    load_learning_checkpoint,
    save_learning_checkpoint,
)


def test_plasticity_is_bounded_and_requires_trusted_reward():
    rule = RewardModulatedPlasticity(("x",), learning_rate=0.1)
    rule.record(("x",), 0.0)
    rule.apply_reward(1.0, 0.1, trusted=False)
    assert rule.weights["x"] == 1.0 and rule.eligibility["x"] == 0.0
    for step in range(100):
        rule.record(("x",), float(step + 1))
        rule.apply_reward(1.0, step + 1.1, trusted=True)
    assert rule.weights["x"] == rule.maximum_weight


def test_persistent_observation_does_not_create_context():
    memory = ContextMemory(2)
    for _ in range(20):
        memory.observe((5.0, 5.0))
        memory.update("persistent-fault", (5.0, 5.0), trusted=False)
    assert memory.centers == {}
    memory.update("known-normal", (1.0, 1.0), trusted=True)
    assert memory.observe((1.0, 1.0)).known


def test_checkpoint_round_trip_and_tamper_rejection(tmp_path):
    reliability, plasticity, contexts = ChannelReliability(("a", "b")), RewardModulatedPlasticity(("x",)), ContextMemory(2)
    reliability.update(1, (True, False), (True, True), trusted=True)
    contexts.update("normal", (0.1, 0.2), trusted=True)
    path = tmp_path / "state.json"
    save_learning_checkpoint(path, reliability, plasticity, contexts)
    restored = load_learning_checkpoint(path)
    assert restored[0].gains == reliability.gains
    assert restored[2].observe((0.1, 0.2)).known
    document = json.loads(path.read_text())
    document["reliability"]["gains"]["a"] = 0.9
    path.write_text(json.dumps(document))
    with pytest.raises(LearningCheckpointError):
        load_learning_checkpoint(path)
