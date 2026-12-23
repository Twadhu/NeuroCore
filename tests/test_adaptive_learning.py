import json

import numpy as np
import pytest

from neurocore import (
    ChannelEncoder,
    NetworkDescription,
    NeuralRuntime,
    NumpyBackend,
    PopulationSpec,
    ProjectionSpec,
    SensoryFrame,
    SpikeEvent,
)
from neurocore.api.checkpoint import (
    RuntimeCheckpointError,
    load_runtime_checkpoint,
    save_runtime_checkpoint,
)
from neurocore.network import HomeostasisConfig, STDPConfig


def plastic_network(*, inhibitory=False):
    bounds = {"minimum_weight": -1.0, "maximum_weight": 0.0} if inhibitory else {"minimum_weight": 0.0, "maximum_weight": 1.0}
    return NetworkDescription(
        "stdp-inhibitory" if inhibitory else "stdp-excitatory",
        (PopulationSpec("pre", 1, refractory_us=0), PopulationSpec("post", 1, refractory_us=0)),
        (ProjectionSpec(
            "synapse", "pre", "post", -0.5 if inhibitory else 0.5,
            plasticity=STDPConfig(a_plus=0.1, a_minus=0.1, **bounds),
        ),),
    )


def test_pair_stdp_is_causal_bounded_and_disableable():
    causal = NumpyBackend()
    handle = causal.deploy(causal.compile(plastic_network()), "causal")
    causal.step(handle, [SpikeEvent(0, 0, 0.1), SpikeEvent(5_000, 1, 1.1)], 6_000)
    potentiated = float(causal.weights(handle)["synapse"][0])
    assert potentiated > 0.5

    anticausal = NumpyBackend()
    other = anticausal.deploy(anticausal.compile(plastic_network()), "anticausal")
    anticausal.step(other, [SpikeEvent(0, 1, 1.1), SpikeEvent(5_000, 0, 0.1)], 6_000)
    depressed = float(anticausal.weights(other)["synapse"][0])
    assert depressed < 0.5
    assert 0 <= depressed <= 1 and 0 <= potentiated <= 1

    anticausal.set_learning(other, False)
    frozen = anticausal.weights(other)["synapse"].copy()
    anticausal.step(other, [SpikeEvent(6_000, 1, 1.1), SpikeEvent(7_000, 0, 0.1)], 2_000)
    np.testing.assert_array_equal(anticausal.weights(other)["synapse"], frozen)


def test_inhibitory_projection_uses_signed_weight_without_changing_sign():
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(plastic_network(inhibitory=True)), "inhibition")
    backend.step(handle, [SpikeEvent(0, 0)], 1_000)
    observation = backend.step(handle, [SpikeEvent(1_000, 1, 1.1)], 1_000)
    assert [(event.time_us, event.neuron_id) for event in observation.events] == []
    assert backend.weights(handle)["synapse"][0] <= 0
    with pytest.raises(ValueError, match="sign"):
        STDPConfig(minimum_weight=-1, maximum_weight=1)


def test_homeostasis_raises_threshold_and_reports_stability():
    config = HomeostasisConfig(target_rate_hz=2, rate_tau_us=20_000, adaptation_rate=2.0, minimum_threshold=1, maximum_threshold=3)
    network = NetworkDescription("homeostasis", (PopulationSpec("neuron", 1, refractory_us=0, homeostasis=config),))
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(network), "stable")
    for start in range(0, 100_000, 1_000):
        observation = backend.step(handle, [SpikeEvent(start, 0, 1.1)], 1_000)
    state = backend.read_state(handle)
    assert state["thresholds"][0] > 1
    assert state["thresholds"][0] <= 3
    assert np.all(np.isfinite(state["rates_hz"]))
    assert observation.stability["max_rate_hz"] >= 0
    assert backend.learning_history(handle)[-1]["mean_threshold"] == pytest.approx(state["thresholds"].mean())


def test_complete_runtime_checkpoint_exactly_continues_rng_weights_and_sequence(tmp_path):
    network = NetworkDescription(
        "restartable",
        (PopulationSpec("pre", 1, refractory_us=0), PopulationSpec("post", 1, refractory_us=0)),
        (ProjectionSpec("learned", "pre", "post", 0.4, plasticity=STDPConfig()),),
    )
    def make_runtime():
        return NeuralRuntime(NumpyBackend(), network, ChannelEncoder({"pre": (0,), "post": (1,)}, maximum_rate_hz=500))

    original = make_runtime()
    for sequence in range(12):
        original.process(SensoryFrame("machine-a", "loaded", sequence * 1_000, {"pre": 0.8, "post": 0.7}, sequence=sequence))
    path = tmp_path / "session.json"
    save_runtime_checkpoint(path, original.checkpoint("machine-a", "loaded"))
    checkpoint = load_runtime_checkpoint(path)
    restored = make_runtime()
    restored.open_session("machine-a", "loaded", checkpoint)

    for sequence in range(12, 40):
        frame = SensoryFrame("machine-a", "loaded", sequence * 1_000, {"pre": 0.9, "post": 0.8}, sequence=sequence)
        expected = original.process(frame)
        actual = restored.process(frame)
        assert actual.observation.events == expected.observation.events
        assert actual.observation.stability == expected.observation.stability
    for name in original.weights("machine-a", "loaded"):
        np.testing.assert_array_equal(original.weights("machine-a", "loaded")[name], restored.weights("machine-a", "loaded")[name])
    assert original.learning_history("machine-a", "loaded") == restored.learning_history("machine-a", "loaded")
    with pytest.raises(ValueError, match="sequence"):
        restored.process(SensoryFrame("machine-a", "loaded", 40_000, {"pre": 1}, sequence=1))


def test_checkpoint_integrity_and_entity_isolation(tmp_path):
    network = plastic_network()
    backend = NumpyBackend()
    compiled = backend.compile(network)
    first = backend.deploy(compiled, "entity-a")
    second = backend.deploy(compiled, "entity-b")
    backend.step(first, [SpikeEvent(0, 0, 0.1), SpikeEvent(2_000, 1, 1.1)], 3_000)
    assert backend.weights(first)["synapse"][0] != backend.weights(second)["synapse"][0]
    assert backend.weights(second)["synapse"][0] == 0.5

    runtime = NeuralRuntime(NumpyBackend(), network, ChannelEncoder({"pre": (0,)}))
    runtime.open_session("entity-a")
    path = tmp_path / "checkpoint.json"
    save_runtime_checkpoint(path, runtime.checkpoint("entity-a"))
    document = json.loads(path.read_text())
    document["payload"]["sequence"] = 99
    path.write_text(json.dumps(document))
    with pytest.raises(RuntimeCheckpointError, match="checksum"):
        load_runtime_checkpoint(path)
