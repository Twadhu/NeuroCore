"""Replay the preserved adverse Q16 trace with an ambiguous-decision guard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neurocore import (
    EventPredictiveMemory,
    PortableP8Reference,
    Q16P8Reference,
    ReliableDeviationMonitor,
)


def references(seed=81):
    rng = np.random.default_rng(seed)
    core = EventPredictiveMemory(2, action_dimensions=2, action_taps=3)
    core.shared_weights = rng.normal(0, 0.04, (15, 2))
    core.shared_variance = np.array([0.01, 0.02])
    core.open("entity", "context", "session")
    adapter = core.adapters[("entity", "context")]
    adapter.weights = rng.normal(0, 0.01, (15, 2))
    adapter.residual_variance = np.array([0.01, 0.02])
    records = []
    previous = np.zeros(2)
    for _ in range(80):
        observed = rng.normal(0, 0.1, 2)
        records.append({
            "entity_id": "entity", "context_id": "context", "session_id": "calibration",
            "observed": observed, "physical_predicted": np.zeros(2),
            "persistence_predicted": previous, "health": np.ones(2), "index": 0,
        })
        previous = observed
    monitor = ReliableDeviationMonitor(2, physical_weight=0.25)
    monitor.fit(records)
    return core, monitor


def run(margin, model_seed=81, observation_seed=83, steps=2000):
    core, monitor = references(model_seed)
    kwargs = {"decision_margin": margin}
    reference = PortableP8Reference.from_event_memory(
        core, "entity", "context", "session", monitor, **kwargs
    )
    fixed = Q16P8Reference(
        core.shared_weights + core.adapters[("entity", "context")].weights,
        core.adapters[("entity", "context")].residual_variance,
        monitor.global_scale, monitor.interval_quantile, monitor.threshold,
        shared_weights=core.shared_weights,
        **kwargs,
    )
    rng = np.random.default_rng(observation_seed)
    maximum_error = 0.0
    first_update_mismatch = None
    ambiguous = 0
    updates = 0
    for index in range(steps):
        observed = np.clip(rng.normal(0, 0.25, 2), -3, 3)
        action = rng.uniform(-1, 1, 2)
        health = np.ones(2)
        if index % 97 in (10, 11, 12):
            health[index % 2] = 0
        expected = reference.observe(observed, action, health, learn=True)
        actual = fixed.observe(observed, action, health, learn=True)
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(expected.physical_predicted - actual.physical_predicted))),
        )
        if expected.update_applied != actual.update_applied and first_update_mismatch is None:
            first_update_mismatch = index
        ambiguous += int(expected.decision_ambiguous or actual.decision_ambiguous)
        updates += int(actual.update_applied)
        assert np.all(np.isfinite(actual.physical_predicted))
    return {
        "decision_margin": margin,
        "model_seed": model_seed,
        "observation_seed": observation_seed,
        "steps": steps,
        "maximum_prediction_error": maximum_error,
        "target": 0.005,
        "pass": maximum_error < 0.005 and fixed.saturations == 0 and fixed.int64_overflows == 0,
        "first_update_mismatch": first_update_mismatch,
        "ambiguous_observations": ambiguous,
        "fixed_updates": updates,
        "saturations": fixed.saturations,
        "int64_overflows": fixed.int64_overflows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--margins", default="0,0.01,0.05,0.1")
    parser.add_argument("--model-seed", type=int, default=81)
    parser.add_argument("--observation-seed", type=int, default=83)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--output", default="reports/p8_1/robust_gate.json")
    args = parser.parse_args()
    results = [
        run(float(value), args.model_seed, args.observation_seed, args.steps)
        for value in args.margins.split(",")
    ]
    report = {
        "schema": "neurocore.p8-1-robust-gate",
        "trace": {
            "model_seed": args.model_seed,
            "observation_seed": args.observation_seed,
            "steps": args.steps,
        },
        "mechanism": "learning is blocked inside an explicit region around shifted alarm/event boundaries",
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
