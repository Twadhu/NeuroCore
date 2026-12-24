# NeuroCore

NeuroCore is a small Python library for neuromorphic evidence processing, bounded online learning, context memory, finite-horizon trends, signal features, and independent action safety.

It is research software. It does not control physical hardware. Neural predictions and approved actions are separate data types.

## Install

Python 3.10 or newer is required. No GPU, ROS, Gazebo, EEG, Qt, or deep learning package is needed.

```bash
python -m venv .venv
# Windows: .venv\Scripts\python -m pip install -e .[dev]
# Ubuntu: .venv/bin/python -m pip install -e '.[dev]'
pytest
```

For two-repository development, install NeuroCore first and then install the application with its dependency resolution disabled only when the matching NeuroCore commit is already installed:

```bash
python -m pip install -e ./NeuroCore
python -m pip install -e ./PulseTech --no-deps
```

## Minimal neural example

```python
from neurocore import StreamingBrain

labels = ("normal", "mechanical_resistance", "unknown")
brain = StreamingBrain(("electrical", "vibration"), labels, seed=7)
prediction = brain.push({
    "electrical": {"normal": 0.05, "mechanical_resistance": 0.9, "unknown": 0.05},
    "vibration": {"normal": 0.1, "mechanical_resistance": 0.8, "unknown": 0.1},
}, now=1.0)
```

A `None` result means insufficient, missing, ambiguous, or conflicting evidence. `brain.diagnostics()` exposes pool rates, spikes, channel gains, and trusted learning counts.

## Persistent neural runtime (P0)

The new runtime complements the batch-oriented `StreamingBrain`; it does not change its behavior. A `NetworkDescription` defines LIF populations, explicit recurrent projections, and readouts. `NumpyBackend` retains membrane voltage, refractory state, simulation time, and delayed spikes across calls. Each `(entity_id, context_id)` has an independent session and deterministic sensory random stream.

```python
from neurocore import (
    ChannelEncoder, NetworkDescription, NeuralRuntime, NumpyBackend,
    PopulationSpec, ReadoutSpec, SensoryFrame,
)

network = NetworkDescription(
    "machine-monitor",
    populations=(PopulationSpec("input", 4),),
    readouts=(ReadoutSpec("activity", "input"),),
)
runtime = NeuralRuntime(
    NumpyBackend(), network, ChannelEncoder({"vibration": (0, 1, 2, 3)})
)
result = runtime.process(SensoryFrame(
    entity_id="machine-17", context_id="loaded", timestamp_us=0,
    channels={"vibration": 0.8}, sequence=0,
))
assert result.observation.readouts["activity"].end_us == 1_000
checkpoint = runtime.checkpoint("machine-17", "loaded")
```

`NeuroSafeAdapter` and `MachinePulseAdapter` accept normalized application features through the same runtime. They do not replace EEG decoding, fault evidence construction, application policies, or safety checks.

## Adaptive synaptic learning (P1)

`STDPConfig` enables projection-local pair-based exponential STDP with independent pre/post traces, causal potentiation, anti-causal depression, bounded weights, and fixed excitatory or inhibitory sign. `PopulationSpec.homeostasis` enables exponential firing-rate estimates and bounded adaptive thresholds. `runtime.set_learning(entity_id, enabled)` freezes both weight and threshold adaptation without stopping simulation.

```python
from neurocore import ProjectionSpec, STDPConfig, load_runtime_checkpoint, save_runtime_checkpoint

projection = ProjectionSpec(
    "learned-input", "sensory", "output", 0.1,
    plasticity=STDPConfig(a_plus=0.01, a_minus=0.012, maximum_weight=2.0),
)
save_runtime_checkpoint("machine-17.json", runtime.checkpoint("machine-17", "loaded"))
restored = load_runtime_checkpoint("machine-17.json")
```

Runtime checkpoints are versioned, SHA-256 checked, atomically written JSON. They include neural state, learned weights, projection-local traces, adaptive thresholds, firing rates, pending events and event order, learning history/control, sensory RNG state, and input sequence. Checkpoints are bound to network, entity, and context identity. Applications remain responsible for access control and for deciding whether experience is trusted.

Run the reproducible experiments with the optional plotting dependency installed:

```bash
python experiments/p1_learning.py
```

The checked-in metrics and plots are in `experiments/results/`. In the controlled teacher-forced experiment, baseline accuracy was 0/4 and learned accuracy was 4/4, including two attenuated/dropped-input variants. Under the reported sustained stimulus, homeostasis reduced the late mean estimated rate to 14.66 Hz from an early 45.99 Hz. These are small deterministic simulations, not biological validation, benchmark-wide learning guarantees, or evidence of hardware performance. CPGs and neuromorphic hardware deployment remain unimplemented.

## Temporal reward-modulated learning (P3)

`TemporalPatternAssociator` adds ordered-window encoding, centered signed current/average evidence, temporal deltas, recurrent competition, and mistake-driven reward-modulated STDP. `STDPConfig(reward_modulated=True)` accumulates decaying eligibility; `runtime.apply_reward(..., trusted=True)` applies scalar or class-targeted verified feedback. Temporal checkpoints include neural state and per-entity EMA state. P2 immediate STDP remains available for controlled comparisons.

```python
from neurocore.learning import TemporalPatternAssociator

associator = TemporalPatternAssociator(("forward", "reverse"), input_size=2)
result = associator.observe(
    "machine-17", ((1.0, 0.0), (0.5, 0.5), (0.0, 1.0)),
    label="forward", learn=True, trusted=True,
)
checkpoint = associator.checkpoint("machine-17")
```

See `docs/P3_MECHANISMS.md` for rejected variants and research references. Application notebooks provide recorded and raw PhysioNet routes and multi-seed motor simulations. These mechanisms are experimental and do not establish biological equivalence, physical fault-prediction superiority, or safe autonomous compensation.

## Safety modes

- `OBSERVATION`: compute and inspect results, but emit no control action.
- `SIMULATION`: evaluate bounded actions against confidence, freshness, independent limits, persistence, compensation, and emergency-stop rules.
- `HARDWARE`: intentionally disabled and rejects actions.

An emergency stop latches. `reset(..., emergency_cleared=True)` is required after the operator has cleared the physical or simulated emergency condition. There is no safety bypass.

## Learning integrity

`ChannelReliability.update`, `RewardModulatedPlasticity.apply_reward`, and `ContextMemory.update` require `trusted=True`. Merely observing a persistent condition never makes it normal. Checkpoints contain only bounded learning state, use SHA-256 integrity checks, reject malformed values, and are written atomically.

## Origin

Algorithms and safety patterns were adapted from the MIT-licensed NeuroSafe project. See `docs/ORIGIN.md` for source files and changes.
