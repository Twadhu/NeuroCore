"""Independent Brian2 cross-check of NeuroCore pair-STDP causal direction."""

from __future__ import annotations

import json
from pathlib import Path


def run(output="experiments/results/p4_brian2_verification.json"):
    from brian2 import (
        NeuronGroup,
        SpikeGeneratorGroup,
        StateMonitor,
        Synapses,
        ms,
        run,
        start_scope,
    )

    from neurocore import (
        NetworkDescription,
        NumpyBackend,
        PopulationSpec,
        ProjectionSpec,
        SpikeEvent,
    )
    from neurocore.network import STDPConfig

    start_scope()
    source = SpikeGeneratorGroup(2, [0, 1], [0, 5] * ms)
    neurons = NeuronGroup(2, "v:1", threshold="v > 0.5", reset="v = 0", method="exact")
    neurons.v = 0
    drive = Synapses(source, neurons, on_pre="v_post += 1.0")
    drive.connect(i=[0, 1], j=[0, 1])
    synapse = Synapses(
        source, neurons,
        """
        w : 1
        dApre/dt = -Apre / (20*ms) : 1 (event-driven)
        dApost/dt = -Apost / (20*ms) : 1 (event-driven)
        """,
        on_pre="v_post += w; Apre += 1; w = clip(w - 0.01 * Apost, 0, 1)",
        on_post="Apost += 1; w = clip(w + 0.01 * Apre, 0, 1)",
    )
    synapse.connect(i=0, j=1)
    synapse.w = 0.5
    monitor = StateMonitor(synapse, "w", record=True)
    run(10 * ms)
    brian_weight = float(monitor.w[0, -1])

    network = NetworkDescription(
        "brian-cross-check",
        (PopulationSpec("pre", 1, refractory_us=0), PopulationSpec("post", 1, refractory_us=0)),
        (ProjectionSpec("synapse", "pre", "post", 0.5, plasticity=STDPConfig(a_plus=0.01, maximum_weight=1)),),
    )
    backend = NumpyBackend()
    handle = backend.deploy(backend.compile(network), "cross-check")
    backend.step(handle, [SpikeEvent(0, 0, 0.1), SpikeEvent(5_000, 1, 1.1)], 6_000)
    neurocore_weight = float(backend.weights(handle)["synapse"][0])
    report = {
        "component": "Brian2 independent LIF/synapse simulation",
        "scope": "causal pre-before-post direction check, not exact numerical equivalence",
        "brian2_weight": brian_weight, "neurocore_weight": neurocore_weight,
        "both_potentiate": brian_weight > 0.5 and neurocore_weight > 0.5,
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
