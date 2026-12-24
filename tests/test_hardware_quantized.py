import numpy as np

from neurocore.hardware import (
    FixedPointLIFCore,
    FixedPointSpike,
    QuantizationConfig,
    SparseConnectivity,
)


def make_core(weight=0.1):
    connectivity = SparseConnectivity.from_edges(2, [(0, 1, weight)])
    return FixedPointLIFCore(connectivity)


def test_quantized_weights_are_signed_and_bounded():
    config = QuantizationConfig(weight_bits=8, weight_scale=100)
    np.testing.assert_array_equal(config.quantize([-2, -0.5, 0, 0.006, 2]), [-128, -50, 0, 1, 127])


def test_causal_and_anticausal_local_stdp_have_opposite_directions():
    causal = make_core()
    causal.step([FixedPointSpike(0, 0), FixedPointSpike(2, 1, 100)], 4)
    anticausal = make_core()
    anticausal.step([FixedPointSpike(0, 1, 100), FixedPointSpike(2, 0)], 4)
    assert causal.weights_q[0] > 10
    assert anticausal.weights_q[0] < 10


def test_sparse_inhibitory_event_delivery_and_resource_estimate():
    core = make_core(-0.5)
    emitted = core.step([FixedPointSpike(0, 0, 100)], 3)
    assert [event.neuron_id for event in emitted] == [0]
    assert core.voltage[1] < 0
    resources = core.resource_estimate()
    assert resources.total_bytes > 0
    assert resources.synapses == 1
    assert resources.dense_weight_bytes == 12


def test_fixed_point_replay_is_deterministic_and_weights_do_not_overflow():
    connectivity = SparseConnectivity.from_edges(2, [(0, 1, -1.27), (1, 0, 1.27)])
    events = [FixedPointSpike(tick, tick % 2, 100) for tick in range(100)]
    first = FixedPointLIFCore(connectivity)
    second = FixedPointLIFCore(connectivity)
    assert first.step(events, 100) == second.step(events, 100)
    assert first.state()["time_tick"] == 100
    assert np.all(first.weights_q >= -128) and np.all(first.weights_q <= 127)
    assert first.state()["pending_events"] == second.state()["pending_events"]
