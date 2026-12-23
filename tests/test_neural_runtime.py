import numpy as np
import pytest

from neurocore import (
    ChannelEncoder,
    NetworkDescription,
    NeuralRuntime,
    NumpyBackend,
    PopulationSpec,
    ProjectionSpec,
    ReadoutSpec,
    SensoryFrame,
    SpikeEvent,
)
from neurocore.integrations import MachinePulseAdapter, NeuroSafeAdapter
from neurocore.network import EventQueue


def simple_network(seed=0):
    return NetworkDescription(
        "persistent-test",
        (PopulationSpec("input", 1, tau_m_us=1_000_000, refractory_us=0),),
        readouts=(ReadoutSpec("input_rate", "input"),),
        seed=seed,
    )


def frame(sequence, timestamp_us, value=1.0, entity="machine-1"):
    return SensoryFrame(entity, "default", timestamp_us, {"signal": value}, sequence=sequence)


def test_persistent_membrane_accumulates_across_steps_and_reset_clears_it():
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(simple_network()), "entity")
    for start in (0, 1_000):
        result = backend.step(handle, [SpikeEvent(start, 0, 0.4)], 1_000)
        assert not result.events
    assert backend.read_state(handle)["voltage"][0] > 0.7
    result = backend.step(handle, [SpikeEvent(2_000, 0, 0.4)], 1_000)
    assert [event.time_us for event in result.events] == [3_000]
    assert result.readouts["input_rate"].scores["input"] == pytest.approx(1_000)
    backend.reset(handle)
    assert backend.read_state(handle)["time_us"] == 0
    assert np.array_equal(backend.read_state(handle)["voltage"], np.zeros(1))


def test_recurrent_projection_and_delayed_spikes_survive_step_boundaries():
    network = NetworkDescription(
        "recurrent",
        (
            PopulationSpec("source", 1, refractory_us=0),
            PopulationSpec("loop", 2, refractory_us=0),
        ),
        (
            ProjectionSpec("forward", "source", "loop", 1.1, pairs=((0, 0),)),
            ProjectionSpec("recurrent", "loop", "loop", 1.1, pairs=((0, 1), (1, 0))),
        ),
        (ReadoutSpec("loop_rate", "loop"),),
    )
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(network), "entity")
    first = backend.step(handle, [SpikeEvent(0, 0)], 1_000)
    assert [(event.time_us, event.neuron_id) for event in first.events] == [(1_000, 0)]
    second = backend.step(handle, [], 1_000)
    third = backend.step(handle, [], 1_000)
    assert [(event.time_us, event.neuron_id) for event in second.events] == [(2_000, 1)]
    assert [(event.time_us, event.neuron_id) for event in third.events] == [(3_000, 2)]
    assert len(backend.read_state(handle)["pending_events"]) == 1


def test_event_queue_orders_simultaneous_events_by_neuron_and_insertion():
    queue = EventQueue([SpikeEvent(2_000, 1), SpikeEvent(1_000, 2), SpikeEvent(1_000, 0)])
    assert [(event.time_us, event.neuron_id) for event in queue.pop_due(2_000)] == [
        (1_000, 0), (1_000, 2), (2_000, 1)
    ]


def test_checkpoint_restores_voltage_time_and_pending_events():
    backend = NumpyBackend()
    compiled = backend.compile(simple_network())
    handle = backend.deploy(compiled, "entity")
    backend.step(handle, [SpikeEvent(0, 0, 0.4)], 1_000)
    checkpoint = backend.read_state(handle)
    restored = backend.deploy(compiled, "entity-copy", checkpoint=checkpoint)
    expected = backend.step(handle, [SpikeEvent(1_000, 0, 0.4)], 1_000)
    actual = backend.step(restored, [SpikeEvent(1_000, 0, 0.4)], 1_000)
    assert actual.events == expected.events
    np.testing.assert_array_equal(backend.read_state(restored)["voltage"], backend.read_state(handle)["voltage"])
    with pytest.raises(ValueError, match="network does not match"):
        other = NetworkDescription("other", (PopulationSpec("input", 1),))
        backend.deploy(backend.compile(other), "bad", checkpoint=checkpoint)


def test_runtime_replay_is_deterministic_and_entities_are_isolated():
    def run():
        runtime = NeuralRuntime(
            NumpyBackend(), simple_network(seed=7), ChannelEncoder({"signal": (0,)}, maximum_rate_hz=500)
        )
        outputs = []
        for sequence in range(30):
            outputs.append(runtime.process(frame(sequence, sequence * 1_000)).observation.events)
        return runtime, outputs

    first, expected = run()
    second, actual = run()
    assert actual == expected
    other = NeuralRuntime(
        NumpyBackend(), simple_network(seed=7), ChannelEncoder({"signal": (0,)}, maximum_rate_hz=500)
    )
    other.open_session("machine-1")
    other.open_session("machine-2")
    assert other._handle("machine-1", "default") != other._handle("machine-2", "default")
    assert np.array_equal(
        other.checkpoint("machine-1")["neural_state"]["voltage"], other.checkpoint("machine-2")["neural_state"]["voltage"]
    )
    first.close()
    second.close()
    other.close()


def test_application_adapters_share_runtime_without_sharing_neural_state():
    runtime = NeuralRuntime(
        NumpyBackend(), simple_network(), ChannelEncoder({"eeg": (0,), "physics": (0,)}, maximum_rate_hz=1_000)
    )
    robot = NeuroSafeAdapter(runtime).process("robot-1", {"eeg": 1.0}, 0, 0)
    machine = MachinePulseAdapter(runtime).process("machine-1", {"physics": 1.0}, 0, 0)
    assert robot.application == "neurosafe" and machine.application == "machinepulse"
    assert runtime.checkpoint("robot-1")["neural_state"]["entity_id"] == "robot-1"
    assert runtime.checkpoint("machine-1")["neural_state"]["entity_id"] == "machine-1"


def test_invalid_inputs_and_stale_frames_are_rejected():
    with pytest.raises(ValueError):
        SensoryFrame("entity", "default", 0, {"bad": float("nan")})
    with pytest.raises(ValueError):
        NetworkDescription("bad", (PopulationSpec("p", 1),), (ProjectionSpec("self", "p", "p", 1),))
    runtime = NeuralRuntime(NumpyBackend(), simple_network(), ChannelEncoder({"signal": (0,)}))
    runtime.process(frame(0, 0))
    with pytest.raises(ValueError, match="sequence"):
        runtime.process(frame(0, 1_000))
    with pytest.raises(ValueError, match="timestamp"):
        runtime.process(frame(1, 0))
    with pytest.raises(ValueError, match="interval"):
        backend = NumpyBackend()
        handle = backend.deploy(backend.compile(simple_network()), "entity")
        backend.step(handle, [SpikeEvent(2_000, 0)], 1_000)
