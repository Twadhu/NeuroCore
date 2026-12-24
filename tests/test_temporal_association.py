import numpy as np
import pytest

from neurocore import load_runtime_checkpoint, save_runtime_checkpoint
from neurocore.learning import TemporalAssociationConfig, TemporalPatternAssociator

FORWARD = ((1.0, 0.0), (0.5, 0.5), (0.0, 1.0))
REVERSE = tuple(reversed(FORWARD))


def test_temporal_competitive_associator_learns_order_and_isolates_entities():
    associator = TemporalPatternAssociator(("forward", "reverse"), input_size=2)
    for _ in range(20):
        associator.observe("machine-a", FORWARD, label="forward", learn=True, trusted=True)
        associator.observe("machine-a", REVERSE, label="reverse", learn=True, trusted=True)
    forward = associator.observe("machine-a", FORWARD)
    reverse = associator.observe("machine-a", REVERSE)
    unseen = associator.observe("machine-b", FORWARD)
    assert forward.label == "forward"
    assert reverse.label == "reverse"
    assert all(weight == 0.2 for weights in associator.runtime.weights("machine-b").values() if "association" in weights for weight in [weights[0]])
    assert unseen.entity_id == "machine-b"
    with pytest.raises(ValueError, match="shape"):
        associator.observe("machine-a", (1.0, 0.0, 0.0))


def test_temporal_checkpoint_exactly_restores_smoother_weights_and_replay(tmp_path):
    associator = TemporalPatternAssociator(("forward", "reverse"), input_size=2)
    for _ in range(5):
        associator.observe("machine-a", FORWARD, label="forward", learn=True, trusted=True)
    checkpoint = associator.checkpoint("machine-a")
    path = tmp_path / "temporal.json"
    save_runtime_checkpoint(path, checkpoint)
    restored = TemporalPatternAssociator(("forward", "reverse"), input_size=2)
    restored.restore(load_runtime_checkpoint(path))
    expected = associator.observe("machine-a", REVERSE, label="reverse", learn=True, trusted=True)
    actual = restored.observe("machine-a", REVERSE, label="reverse", learn=True, trusted=True)
    assert actual.spikes == expected.spikes
    assert actual.probabilities == expected.probabilities
    for name in associator.runtime.weights("machine-a"):
        np.testing.assert_array_equal(
            associator.runtime.weights("machine-a")[name], restored.runtime.weights("machine-a")[name],
        )
    np.testing.assert_array_equal(associator._states[("machine-a", "default")].ema, restored._states[("machine-a", "default")].ema)


def test_default_configuration_restores_p3_version_one_checkpoint():
    associator = TemporalPatternAssociator(("forward", "reverse"), input_size=2)
    associator.observe("machine-a", FORWARD, label="forward", learn=True, trusted=True)
    checkpoint = associator.checkpoint("machine-a")
    checkpoint["version"] = 1
    del checkpoint["config"]
    restored = TemporalPatternAssociator(("forward", "reverse"), input_size=2)
    restored.restore(checkpoint)
    assert restored.observe("machine-a", FORWARD).spikes == associator.observe("machine-a", FORWARD).spikes


@pytest.mark.parametrize("mechanism", [
    "signed_encoding", "recurrent", "lateral_inhibition", "competitive_readout",
    "reward_modulated", "mistake_driven",
])
def test_each_p3_mechanism_can_be_disabled_and_checkpointed(mechanism):
    config = TemporalAssociationConfig(**{mechanism: False})
    associator = TemporalPatternAssociator(("forward", "reverse"), input_size=2, config=config)
    associator.observe("machine-a", FORWARD, label="forward", learn=True, trusted=True)
    checkpoint = associator.checkpoint("machine-a")
    restored = TemporalPatternAssociator(("forward", "reverse"), input_size=2, config=config)
    restored.restore(checkpoint)
    assert restored.observe("machine-a", REVERSE).spikes == associator.observe("machine-a", REVERSE).spikes


def test_zero_reward_leaves_temporal_association_weights_unchanged():
    associator = TemporalPatternAssociator(("forward", "reverse"), input_size=2)
    associator.observe("machine-a", FORWARD)
    before = associator.runtime.weights("machine-a")
    associator.observe("machine-a", REVERSE)
    for name, weights in before.items():
        np.testing.assert_array_equal(weights, associator.runtime.weights("machine-a")[name])
