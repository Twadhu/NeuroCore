# NeuroCore

**A reusable, persistent physical intelligence runtime.** The research explores bounded state, contextual memory, uncertainty, local learning and hardware-oriented execution. MachinePulse is its industrial diagnostic application. NeuroCore is not an implemented custom processor and is not a clinical or safety controller.

[MachinePulse Studio competition release](https://github.com/Twadhu/PulseTech/releases/tag/studio2-umil-competition-20261228) · [Research index](RESEARCH_INDEX.md) · [Architecture](SYSTEM_ARCHITECTURE.md) · [Engineering roadmap](ENGINEERING_ROADMAP.md)

![MachinePulse Studio running UMIL on simulated records](https://github.com/Twadhu/PulseTech/blob/main/MachinePulse_UMIL_Live_Screenshot.webp?raw=true)

*Application screenshot from MachinePulse, not a NeuroCore hardware prototype.*

## Engineering scope

- P0 persistent LIF populations, recurrent projections, timestamped spikes, isolated sessions, deterministic replay and snapshots, implemented on research feature branches.
- Anchored joint physical state, nuisance and fault uncertainty in [PR #13](https://github.com/Twadhu/NeuroCore/pull/13).
- Mission 07 scalar unified runtime, memory ownership, evidence accumulation and external authorization interfaces in [PR #14](https://github.com/Twadhu/NeuroCore/pull/14). This is a reference, not a complete motor estimator.
- Host C numeric parity studies, quantization experiments and known negative findings. SNN hardware efficiency remains an empirical question.

```mermaid
flowchart TB
  O[Typed observation and timestamps] --> P[Persistent physical state]
  C[Commissioned knowledge and context] --> P
  P --> E[Evidence and uncertainty]
  E --> I[Hypothesis and temporal interfaces]
  E --> M[Isolated shadow memory]
  C -. immutable reference .-> M
  I --> D[Qualified advisory or abstention]
  M --> G[External authorization boundary]
  G --> C
  D --> A[Application integration]
```

## Obtain runnable references

Default branch is a documentation entry point. Fetch the exact source archive in [Mission 07 PR #14](https://github.com/Twadhu/NeuroCore/pull/14); extract into a separate directory and follow its original integration guide and tests. For the working application use the [Studio release](https://github.com/Twadhu/PulseTech/releases/tag/studio2-umil-competition-20261228). Avoid copying motor parameters into unrelated EEG models.

## Scientific evidence and limitations

Mission 07 reported 31 scalar reference tests, 10,000 host C parity steps and 100 rejected fault-contamination attempts; no physical validation. Earlier fixed-point work showed Q15 covariance failures and 41.054% alarm disagreement; a Q16 strict experiment diverged. The 64-neuron sparse experiment used 3,848 bytes vs 16,384 for dense connection storage, but only 56.443% spike agreement. These were host estimates/experiments, not measured chip results. See the original source reports and [verification inventory](INTEGRATION_VERIFICATION_REPORT.md).

The [integration matrix](RESEARCH_INTEGRATION_MATRIX.json) distinguishes implemented reference mechanisms, adapter-only experiments, archive, rejected production candidates and unverified physical requirements. See [development guide](DEVELOPMENT_GUIDE.md). Applications own their physics, units, calibration and diagnostics; NeuroCore owns reusable contracts and bounded state. Neither research nor application may override external safety. No historical PR has been implicitly merged.
