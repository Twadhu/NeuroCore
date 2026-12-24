# P6 action-conditioned physical prediction

## Purpose

P6 is an original experimental NeuroCore circuit for next-state physical
prediction. It is not a fault classifier and does not authorize actions.

## State

- fast sensory EMA;
- medium sensory EMA;
- slow sensory EMA;
- entity/context-specific action-to-sensation transition matrix;
- residual EMA;
- mismatch streak;
- sensor-health mask;
- sequence and learning counters.

## Evidence

The circuit predicts a future normalized sensory vector from the previous
sensory vector and action/context vector. The surprise score is the Euclidean
prediction error normalized by predicted magnitude and a residual floor.
Persistent deviation is a streak threshold, not a fault diagnosis.

## Checkpoints

Checkpoints use the `neurocore.physical-prediction-state` schema and the
existing SHA-256 atomic runtime checkpoint format. Equipment identity and
context identity are restored independently.

## Limitations

The initial transition matrix is linear and low-dimensional. It is not causal
evidence for intervention-conditioned behavior. Passive Paderborn/CWRU data
show only observational predictive quality.
