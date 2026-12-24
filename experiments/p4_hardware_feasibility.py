"""Measure fixed-point sparse execution drift against an equivalent float model."""

from __future__ import annotations

import heapq
import json
import time
from pathlib import Path

import numpy as np

from neurocore.hardware import (
    FixedPointLIFCore,
    FixedPointSpike,
    QuantizationConfig,
    SparseConnectivity,
)


def floating_reference(neuron_count, edges, events, ticks, *, threshold=100, decay_shift=5, refractory_ticks=2):
    voltage = np.zeros(neuron_count, dtype=float)
    refractory = np.zeros(neuron_count, dtype=np.int32)
    queue = []
    sequence = 0
    outgoing = [[] for _ in range(neuron_count)]
    for pre, post, weight in edges:
        outgoing[pre].append((post, weight))
    for event in events:
        heapq.heappush(queue, (event.time_tick, sequence, event.neuron_id, float(event.current)))
        sequence += 1
    emitted = []
    for tick in range(ticks):
        current = np.zeros(neuron_count)
        while queue and queue[0][0] == tick:
            _, _, neuron_id, value = heapq.heappop(queue)
            current[neuron_id] += value
        active = refractory == 0
        voltage[active] += current[active] - voltage[active] / (1 << decay_shift)
        voltage[~active] = 0
        fired = np.flatnonzero(active & (voltage >= threshold))
        voltage[fired] = 0
        refractory = np.maximum(refractory - 1, 0)
        refractory[fired] = refractory_ticks
        for neuron_id in fired.tolist():
            emitted.append((tick, neuron_id))
            for target, weight in outgoing[neuron_id]:
                heapq.heappush(queue, (tick + 1, sequence, target, weight))
                sequence += 1
    return emitted, voltage


def run(output="experiments/results/p4_hardware_feasibility.json", *, seed=7, neurons=64, ticks=200):
    rng = np.random.default_rng(seed)
    edges = [(index, (index + 1) % neurons, 0.9) for index in range(neurons)]
    edges += [(index, (index + 7) % neurons, 0.15) for index in range(neurons)]
    config = QuantizationConfig(weight_bits=8, state_bits=24, weight_scale=100)
    connectivity = SparseConnectivity.from_edges(neurons, edges, config)
    events = [FixedPointSpike(int(tick), int(index), 100) for tick, index in enumerate(rng.integers(0, neurons, 40))]
    core = FixedPointLIFCore(connectivity, learning_shift=30)
    started = time.perf_counter()
    quantized_spikes = core.step(events, ticks)
    quantized_seconds = time.perf_counter() - started
    started = time.perf_counter()
    float_spikes, float_voltage = floating_reference(
        neurons, [(pre, post, weight * config.weight_scale) for pre, post, weight in edges], events, ticks,
    )
    float_seconds = time.perf_counter() - started
    quantized_pairs = {(event.time_tick, event.neuron_id) for event in quantized_spikes}
    float_pairs = set(float_spikes)
    union = quantized_pairs | float_pairs
    resources = core.resource_estimate()
    report = {
        "scope": "software-only fixed-point feasibility; sparse recurrent routing, no physical-chip claim",
        "neurons": neurons, "synapses": len(edges), "ticks": ticks, "input_events": len(events),
        "weight_bits": config.weight_bits, "state_bits": config.state_bits,
        "maximum_initial_weight_quantization_error": float(np.max(np.abs(
            core.connectivity.initial_weights_q / config.weight_scale - np.asarray([edge[2] for edge in sorted(edges)])
        ))),
        "quantized_spikes": len(quantized_pairs), "float_spikes": len(float_pairs),
        "spike_jaccard_agreement": len(quantized_pairs & float_pairs) / len(union) if union else 1.0,
        "maximum_final_voltage_absolute_drift": float(np.max(np.abs(core.voltage - float_voltage))),
        "quantized_execution_seconds": quantized_seconds, "float_execution_seconds": float_seconds,
        "resources": {
            "weight_bytes": resources.weight_bytes, "connectivity_bytes": resources.connectivity_bytes,
            "neuron_state_bytes": resources.neuron_state_bytes, "learning_state_bytes": resources.learning_state_bytes,
            "total_bytes": resources.total_bytes, "dense_float32_weight_bytes": neurons * neurons * 4,
            "sparse_total_vs_dense_float32": resources.total_bytes / (neurons * neurons * 4),
        },
        "limitations": "Tick-based neuron updates with event-routed sparse synapses; traces use dense per-synapse arrays. No timing, energy, silicon, or asynchronous-hardware claim.",
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
