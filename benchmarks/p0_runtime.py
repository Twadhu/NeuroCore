"""Reproducible P0 smoke benchmark; not a hardware or large-network benchmark."""

from __future__ import annotations

import json
from statistics import median
from time import perf_counter

from neurocore import (
    ChannelEncoder,
    NetworkDescription,
    NeuralRuntime,
    NumpyBackend,
    PopulationSpec,
    ReadoutSpec,
    SensoryFrame,
)

STEPS = 200
SEEDS = range(10)


def replay(seed: int) -> tuple[list[tuple[int, int]], float]:
    network = NetworkDescription(
        f"benchmark-{seed}",
        (PopulationSpec("input", 8, refractory_us=0),),
        readouts=(ReadoutSpec("activity", "input"),),
        seed=seed,
    )
    runtime = NeuralRuntime(
        NumpyBackend(), network, ChannelEncoder({"signal": tuple(range(8))}, maximum_rate_hz=500)
    )
    trace: list[tuple[int, int]] = []
    started = perf_counter()
    for sequence in range(STEPS):
        result = runtime.process(SensoryFrame(
            "machine-1", "nominal", sequence * 1_000, {"signal": 0.8}, sequence=sequence
        ))
        trace.extend((event.time_us, event.neuron_id) for event in result.observation.events)
    elapsed = perf_counter() - started
    runtime.close()
    return trace, elapsed


def main() -> None:
    traces = []
    timings = []
    for seed in SEEDS:
        first, first_time = replay(seed)
        second, _ = replay(seed)
        assert first == second, f"replay mismatch for seed {seed}"
        traces.append(first)
        timings.append(first_time)
    print(json.dumps({
        "seeds": len(timings),
        "steps_per_replay": STEPS,
        "simulated_step_us": 1_000,
        "deterministic_replays": True,
        "median_wall_ms_per_replay": round(median(timings) * 1_000, 3),
        "median_simulated_seconds_per_wall_second": round(STEPS / 1_000 / median(timings), 2),
        "total_emitted_spikes": sum(map(len, traces)),
    }, indent=2))


if __name__ == "__main__":
    main()
