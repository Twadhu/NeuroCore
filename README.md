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

## Safety modes

- `OBSERVATION`: compute and inspect results, but emit no control action.
- `SIMULATION`: evaluate bounded actions against confidence, freshness, independent limits, persistence, compensation, and emergency-stop rules.
- `HARDWARE`: intentionally disabled and rejects actions.

An emergency stop latches. `reset(..., emergency_cleared=True)` is required after the operator has cleared the physical or simulated emergency condition. There is no safety bypass.

## Learning integrity

`ChannelReliability.update`, `RewardModulatedPlasticity.apply_reward`, and `ContextMemory.update` require `trusted=True`. Merely observing a persistent condition never makes it normal. Checkpoints contain only bounded learning state, use SHA-256 integrity checks, reject malformed values, and are written atomically.

## Origin

Algorithms and safety patterns were adapted from the MIT-licensed NeuroSafe project. See `docs/ORIGIN.md` for source files and changes.
