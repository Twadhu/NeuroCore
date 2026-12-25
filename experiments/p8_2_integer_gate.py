"""P8.2 single-source Q16-authoritative learning-gate validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from p8_1_robust_gate import references

from neurocore import PortableP8Reference, Q16P8Reference


def run(model_seed, observation_seed, steps, margin=0.01):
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
    decision_disagreements = 0
    updates = 0
    for index in range(steps):
        observed = np.clip(rng.normal(0, 0.25, 2), -3, 3)
        action = rng.uniform(-1, 1, 2)
        health = np.ones(2)
        if index % 97 in (10, 11, 12):
            health[index % 2] = 0
        actual = fixed.observe(observed, action, health, learn=True)
        expected = reference.observe(
            observed, action, health, learn=True, authoritative_step=actual
        )
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(expected.physical_predicted - actual.physical_predicted))),
        )
        decision_disagreements += int(
            expected.alarm != actual.alarm
            or expected.learning_authorized != actual.learning_authorized
            or expected.update_applied != actual.update_applied
        )
        updates += int(actual.update_applied)
        assert np.all(np.isfinite(actual.physical_predicted))
    return {
        "model_seed": model_seed,
        "observation_seed": observation_seed,
        "steps": steps,
        "decision_margin_inside_q16_gate": margin,
        "maximum_prediction_error": maximum_error,
        "target": 0.005,
        "pass": maximum_error <= 0.005 and fixed.saturations == 0 and fixed.int64_overflows == 0,
        "decision_disagreements": decision_disagreements,
        "updates": updates,
        "saturations": fixed.saturations,
        "int64_overflows": fixed.int64_overflows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-seed", type=int, default=81)
    parser.add_argument("--observation-seed", type=int, default=83)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--margin", type=float, default=0.01)
    parser.add_argument("--output", default="reports/p8_2/integer_gate_original.json")
    args = parser.parse_args()
    result = run(args.model_seed, args.observation_seed, args.steps, args.margin)
    report = {
        "schema": "neurocore.p8-2-integer-authoritative-gate",
        "mechanism": "Q16 executes first and supplies alarm, authorization, and update decisions to the floating reference",
        "scope": "Decision agreement by construction; not a global numerical stability proof",
        "result": result,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
