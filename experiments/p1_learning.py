"""Reproducible P1 scientific smoke experiments with quantitative outputs."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from neurocore import (
    ChannelEncoder,
    NetworkDescription,
    NeuralRuntime,
    NumpyBackend,
    PopulationSpec,
    ProjectionSpec,
    SpikeEvent,
)
from neurocore.api.checkpoint import load_runtime_checkpoint, save_runtime_checkpoint
from neurocore.network import HomeostasisConfig, STDPConfig

RESULTS = Path(__file__).parent / "results"


def timing_experiment():
    rows = []
    for delta_ms in (-40, -20, -10, -5, -2, 2, 5, 10, 20, 40):
        network = NetworkDescription(
            f"timing-{delta_ms}",
            (PopulationSpec("pre", 1, refractory_us=0), PopulationSpec("post", 1, refractory_us=0)),
            (ProjectionSpec("synapse", "pre", "post", 0.5, plasticity=STDPConfig(a_plus=0.1, a_minus=0.1)),),
        )
        backend = NumpyBackend()
        handle = backend.deploy(backend.compile(network), "timing")
        pre_us, post_us = (0, delta_ms * 1_000) if delta_ms > 0 else (-delta_ms * 1_000, 0)
        backend.step(handle, [SpikeEvent(pre_us, 0, 0.1), SpikeEvent(post_us, 1, 1.1)], 45_000)
        rows.append((delta_ms, float(backend.weights(handle)["synapse"][0] - 0.5)))
    return rows


def association_network():
    return NetworkDescription(
        "association",
        (
            PopulationSpec("input_a", 4, refractory_us=0),
            PopulationSpec("input_b", 4, refractory_us=0),
            PopulationSpec("output", 2, refractory_us=0),
        ),
        (ProjectionSpec(
            "association", "input_a", "output", 0.05,
            plasticity=STDPConfig(a_plus=0.02, a_minus=0.025, maximum_weight=4.0),
        ), ProjectionSpec(
            "association_b", "input_b", "output", 0.05,
            plasticity=STDPConfig(a_plus=0.02, a_minus=0.025, maximum_weight=4.0),
        )),
    )


def pattern_events(start, pattern, amplitude=1.0, dropout=False, teacher=False):
    offset = 0 if pattern == "a" else 4
    events = []
    for index in range(4):
        if dropout and index == 2:
            continue
        for step in range(10):
            events.append(SpikeEvent(start + step * 1_000, offset + index, 0.15 * amplitude))
    if teacher:
        events.append(SpikeEvent(start + 9_000, 8 + (0 if pattern == "a" else 1), 1.1))
    return events


def train_association():
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(association_network()), "learner")
    history = []
    started = perf_counter()
    for trial in range(120):
        pattern = "a" if trial % 2 == 0 else "b"
        backend.step(handle, pattern_events(trial * 20_000, pattern, teacher=True), 20_000)
        history.append(float(backend.weights(handle)["association"][0::2].mean()))
    elapsed = perf_counter() - started
    return backend, handle, history, elapsed


def evaluate(backend, handle, checkpoint=None):
    if checkpoint is not None:
        handle = backend.deploy(backend.compile(association_network()), "evaluation", checkpoint=checkpoint)
    backend.set_learning(handle, False)
    start = backend.read_state(handle)["time_us"]
    results = {}
    conditions = [("full_a", "a", 1.0, False), ("full_b", "b", 1.0, False),
                  ("variant_a", "a", 0.9, True), ("variant_b", "b", 0.9, True)]
    correct = 0
    for index, (name, pattern, amplitude, dropout) in enumerate(conditions):
        observation = backend.step(handle, pattern_events(start + index * 20_000, pattern, amplitude, dropout), 20_000)
        counts = [sum(event.neuron_id == 8 + output for event in observation.events) for output in range(2)]
        predicted = int(np.argmax(counts)) if max(counts) else -1
        expected = 0 if pattern == "a" else 1
        correct += predicted == expected
        results[name] = {"counts": counts, "correct": predicted == expected}
    return results, correct / len(conditions)


def evaluation_checkpoint(backend, handle):
    checkpoint = deepcopy(backend.read_state(handle))
    for name in ("voltage", "refractory_us", "rates_hz"):
        checkpoint[name] = np.zeros_like(checkpoint[name])
    for name in ("pre_trace", "post_trace"):
        checkpoint[name] = {key: np.zeros_like(value) for key, value in checkpoint[name].items()}
    checkpoint["pending_events"] = ()
    checkpoint["history"] = ()
    return checkpoint


def homeostasis_experiment():
    config = HomeostasisConfig(target_rate_hz=10, rate_tau_us=50_000, adaptation_rate=2.0, minimum_threshold=1, maximum_threshold=100)
    network = NetworkDescription("homeostasis", (PopulationSpec("neuron", 1, refractory_us=0, homeostasis=config),))
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(network), "stable")
    rates, thresholds = [], []
    for start in range(0, 500_000, 1_000):
        observation = backend.step(handle, [SpikeEvent(start, 0, 1.1)], 1_000)
        rates.append(observation.stability["mean_rate_hz"])
        thresholds.append(observation.stability["mean_threshold"])
    return rates, thresholds


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    timing = timing_experiment()
    backend, handle, learning_curve, training_seconds = train_association()
    baseline_backend = NumpyBackend()
    baseline_handle = baseline_backend.deploy(baseline_backend.compile(association_network()), "baseline")
    baseline, baseline_accuracy = evaluate(baseline_backend, baseline_handle)
    learned, learned_accuracy = evaluate(backend, handle, evaluation_checkpoint(backend, handle))

    runtime = NeuralRuntime(NumpyBackend(), association_network(), ChannelEncoder({"unused": (0,)}))
    runtime.open_session("entity-a")
    original_handle = runtime._handle("entity-a", "default")
    for trial in range(40):
        runtime.backend.step(original_handle, pattern_events(trial * 20_000, "a" if trial % 2 == 0 else "b", teacher=True), 20_000)
    save_runtime_checkpoint(RESULTS / "entity-a.json", runtime.checkpoint("entity-a"))
    restored = NeuralRuntime(NumpyBackend(), association_network(), ChannelEncoder({"unused": (0,)}))
    restored.open_session("entity-a", checkpoint=load_runtime_checkpoint(RESULTS / "entity-a.json"))
    np.testing.assert_array_equal(runtime.weights("entity-a")["association"], restored.weights("entity-a")["association"])
    restored.set_learning("entity-a", False)
    checkpoint_results, checkpoint_accuracy = evaluate(restored.backend, restored._handle("entity-a", "default"))
    assert checkpoint_results["full_a"]["correct"]

    other = runtime.backend.deploy(runtime.compiled, "entity-b")
    assert np.all(runtime.backend.weights(other)["association"] == 0.05)
    isolation = not np.array_equal(runtime.weights("entity-a")["association"], runtime.backend.weights(other)["association"])

    rates, thresholds = homeostasis_experiment()
    early_rate = float(np.mean(rates[50:100]))
    late_rate = float(np.mean(rates[-50:]))
    metrics = {
        "stdp_timing": [{"delta_ms": row[0], "weight_change": row[1]} for row in timing],
        "association": {
            "training_trials": 120, "baseline_accuracy": baseline_accuracy,
            "learned_accuracy": learned_accuracy, "generalization_accuracy": (
                learned["variant_a"]["correct"] + learned["variant_b"]["correct"]
            ) / 2,
            "baseline": baseline, "learned": learned, "training_wall_seconds": training_seconds,
        },
        "checkpoint": {"restored_accuracy": checkpoint_accuracy, "weights_exact": True, "results": checkpoint_results},
        "entity_isolation": isolation,
        "homeostasis": {
            "target_hz": 10, "early_mean_rate_hz": early_rate, "late_mean_rate_hz": late_rate,
            "final_threshold": thresholds[-1], "maximum_threshold": max(thresholds),
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot([row[0] for row in timing], [row[1] for row in timing], "o-")
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set(title="Pair-based STDP timing", xlabel="post minus pre (ms)", ylabel="weight change")
    axes[0, 1].plot(learning_curve)
    axes[0, 1].set(title="Association learning curve", xlabel="training trial", ylabel="mean A→correct weight")
    axes[1, 0].bar(["Baseline", "Learned", "Variants"], [baseline_accuracy, learned_accuracy, metrics["association"]["generalization_accuracy"]])
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].set(title="Controlled association test", ylabel="accuracy")
    axes[1, 1].plot(rates, label="estimated rate (Hz)")
    axes[1, 1].axhline(10, linestyle="--", color="gray", label="target")
    axes[1, 1].set(title="Homeostatic regulation", xlabel="time (ms)", ylabel="rate (Hz)")
    twin = axes[1, 1].twinx()
    twin.plot(thresholds, color="tab:orange", alpha=0.7, label="threshold")
    twin.set_ylabel("adaptive threshold")
    axes[1, 1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / "p1_learning.png", dpi=160)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
