# NeuroSafe code origin

Source: https://github.com/Twadhu/neurosafe-safetygate

Verified source revision: `c2ee417b2f8ab8ccd947071215d9a1b6bd770726` (main when inspected).

NeuroCore preserves the MIT license and copyright notice. The original NeuroSafe repository was cloned read-only for inspection and was not modified.

| NeuroSafe source | NeuroCore adaptation |
| --- | --- |
| `src/neurosafe/spiking_brain.py` | `brain/circuit.py`: LIF neurons, Poisson afferents, NMDA-like recurrence, inhibition, spike evidence, generic string hypotheses, conflict abstention, bounded streaming history |
| `src/neurosafe/spiking_brain.py` | `ChannelReliability`: bounded multiplicative trust with an explicit trusted-feedback requirement |
| `src/neurosafe/embodied/plasticity.py` | `learning/plasticity.py`: reward-modulated eligibility traces without motor skills or robot directions |
| `src/neurosafe/embodied/context.py` | `memory/context.py`: bounded generic feature contexts instead of robot body gains |
| `src/neurosafe/embodied/checkpoint.py` | `memory/checkpoint.py`: schema, size, range and checksum validation plus atomic writes |
| `src/neurosafe/safety_gate.py` | `safety/gate.py`: confidence, entropy, timestamps, independent limits, safe action and reasons without collision or wheelchair rules |
| `src/neurosafe/guard.py` and `health.py` | Persistence, hysteresis, latched emergency stop, audit records, and explicit recovery |
| `src/neurosafe/calibration.py` | `safety/calibration.py`: label-independent temperature scaling |

No EEG datasets, research outputs, robot worlds, hardware drivers, Qt code, or unrelated application code were copied. The scientific simplifications remain: point neurons, current-based synapses, dimensionless neural units, and a shared inhibitory pool. Spike counts are not measurements of energy use or evidence of diagnostic superiority.
