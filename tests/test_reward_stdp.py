import numpy as np
import pytest

from neurocore import NetworkDescription, NumpyBackend, PopulationSpec, ProjectionSpec, SpikeEvent
from neurocore.network import STDPConfig


def reward_network():
    return NetworkDescription(
        "reward-stdp",
        (PopulationSpec("pre", 1, refractory_us=0), PopulationSpec("post", 1, refractory_us=0)),
        (ProjectionSpec(
            "synapse", "pre", "post", 0.5,
            plasticity=STDPConfig(
                a_plus=0.1, a_minus=0.1, maximum_weight=1.0,
                reward_modulated=True, reward_scale=1.0,
            ),
        ),),
    )


def deploy(name="entity"):
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(reward_network()), name)
    return backend, handle


def test_eligibility_waits_for_trusted_reward_and_preserves_sign_and_bounds():
    backend, handle = deploy()
    backend.step(handle, [SpikeEvent(0, 0, 0.1), SpikeEvent(5_000, 1, 1.1)], 6_000)
    assert backend.weights(handle)["synapse"][0] == 0.5
    assert backend.read_state(handle)["eligibility"]["synapse"][0] > 0
    with pytest.raises(ValueError, match="trusted"):
        backend.apply_reward(handle, 1.0)
    assert backend.apply_reward(handle, 0.0, trusted=True) == {}
    assert backend.weights(handle)["synapse"][0] == 0.5
    backend.apply_reward(handle, 1.0, trusted=True)
    assert 0.5 < backend.weights(handle)["synapse"][0] <= 1.0

    negative, other = deploy("negative")
    negative.step(other, [SpikeEvent(0, 0, 0.1), SpikeEvent(5_000, 1, 1.1)], 6_000)
    negative.apply_reward(other, -1.0, trusted=True)
    assert 0.0 <= negative.weights(other)["synapse"][0] < 0.5


def test_targeted_reward_only_changes_addressed_postsynaptic_synapses():
    network = NetworkDescription(
        "targeted-reward",
        (PopulationSpec("pre", 1, refractory_us=0), PopulationSpec("post", 2, refractory_us=0)),
        (ProjectionSpec(
            "synapse", "pre", "post", 0.5,
            plasticity=STDPConfig(a_plus=0.1, a_minus=0.1, maximum_weight=1.0, reward_modulated=True),
        ),),
    )
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(network), "targeted")
    backend.step(handle, [
        SpikeEvent(0, 0, 0.1), SpikeEvent(5_000, 1, 1.1), SpikeEvent(5_000, 2, 1.1),
    ], 6_000)
    backend.apply_reward(handle, {1: 1.0, 2: -1.0}, trusted=True)
    weights = backend.weights(handle)["synapse"]
    assert weights[0] > 0.5 and weights[1] < 0.5


def test_eligibility_checkpoint_restores_exact_delayed_reward():
    backend, handle = deploy()
    backend.step(handle, [SpikeEvent(0, 0, 0.1), SpikeEvent(5_000, 1, 1.1)], 6_000)
    checkpoint = backend.read_state(handle)
    restored = NumpyBackend()
    other = restored.deploy(restored.compile(reward_network()), "entity", checkpoint=checkpoint)
    backend.apply_reward(handle, {1: 0.75}, trusted=True)
    restored.apply_reward(other, {1: 0.75}, trusted=True)
    np.testing.assert_array_equal(backend.weights(handle)["synapse"], restored.weights(other)["synapse"])
    np.testing.assert_array_equal(backend.read_state(handle)["modulation"], restored.read_state(other)["modulation"])
    assert backend.learning_history(handle) == restored.learning_history(other)


def test_version_2_checkpoint_restores_with_empty_eligibility():
    backend, handle = deploy()
    backend.step(handle, [SpikeEvent(0, 0, 0.1), SpikeEvent(5_000, 1, 1.1)], 6_000)
    checkpoint = dict(backend.read_state(handle))
    checkpoint["version"] = 2
    checkpoint.pop("eligibility")
    checkpoint.pop("modulation")
    restored = NumpyBackend()
    other = restored.deploy(restored.compile(reward_network()), "entity", checkpoint=checkpoint)
    np.testing.assert_array_equal(restored.weights(other)["synapse"], backend.weights(handle)["synapse"])
    assert np.all(restored.read_state(other)["eligibility"]["synapse"] == 0)


def test_activity_reset_preserves_weights_time_and_homeostasis():
    backend, handle = deploy()
    backend.step(handle, [SpikeEvent(0, 0, 0.1), SpikeEvent(5_000, 1, 1.1)], 6_000)
    before = backend.read_state(handle)
    backend.reset_activity(handle)
    after = backend.read_state(handle)
    np.testing.assert_array_equal(before["weights"]["synapse"], after["weights"]["synapse"])
    np.testing.assert_array_equal(before["thresholds"], after["thresholds"])
    np.testing.assert_array_equal(before["rates_hz"], after["rates_hz"])
    assert before["time_us"] == after["time_us"]
    assert np.all(after["voltage"] == 0) and not after["pending_events"]
    assert np.all(after["eligibility"]["synapse"] == 0)
