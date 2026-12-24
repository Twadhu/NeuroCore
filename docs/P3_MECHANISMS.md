# P3 neural mechanisms and scientific controls

## Implemented mechanisms

- `STDPConfig(reward_modulated=True)` changes pair-based STDP updates into signed, exponentially decaying synaptic eligibility. A separate trusted scalar or per-postsynaptic-neuron reward converts eligibility to bounded weight changes. Immediate STDP remains the default and P2 control.
- Neural checkpoints version 3 include eligibility and the latest modulation vector. Version 2 checkpoints remain restorable with zero eligibility/modulation.
- `TemporalPatternAssociator` accepts ordered `(window, feature)` observations. Six input populations encode centered positive/negative current evidence, centered positive/negative exponential-average evidence, and positive/negative temporal changes.
- Fixed output self-recurrence and lateral inhibition provide recurrent competition. First-spike timing is the primary readout and spike count breaks timing ties; an observation with no output spikes abstains.
- A trial boundary clears transient voltage, refractory state, queued spikes, traces, and eligibility while preserving weights, thresholds, rate estimates, simulation time, and the higher-level temporal EMA.
- Verified training performs teacher-free inference first. Correct trials do not reinforce shared features. Mistakes run a teacher pass from the original EMA and apply class-targeted reward.
- Temporal association checkpoints include the runtime checkpoint, input identity, EMA parameters/state, labels, and sequence.

## Rejected intermediate variants

These were controlled implementation experiments, not application-data results:

1. Stronger lateral inhibition alone did not resolve simultaneous output spikes and suppressed centered inputs excessively.
2. Continuous reward on every trial saturated weights on shared features and caused exact output ties.
3. Amplifying delta channels without centering regressed the binary ordered-sequence control and did not fix three-class discrimination.
4. Synaptic-drive tie-breaking selected the wrong class in the three-class control and was removed.
5. Centered encoding with weak input drive produced no inference spikes. Retaining the same threshold and increasing event gain passed both binary and three-class controls.

No unsuccessful variant is presented as an application improvement. Final application claims must come only from the checked-in multi-seed JSON artifacts.

## Research relationship

No external source code was copied. The eligibility mechanism follows the established three-factor R-STDP formulation described by Florian (2007) and the NGC-learn MSTDP-ET tutorial: STDP events update a leaky eligibility trace, and reward multiplies that trace to produce a weight change. Brian2 remains an optional independent verification target; it is not a runtime dependency. OpenWorm/c302 remain references for explicit recurrent circuits, not sources of application classifiers.

References:

- Florian, R. V. (2007), *Reinforcement learning through modulation of spike-timing-dependent synaptic plasticity*: https://www.florian.io/papers/2007_Florian_Modulated_STDP.pdf
- NGC-learn, *Reward-Modulated Spike-Timing-Dependent Plasticity*: https://ngc-learn.readthedocs.io/en/latest/tutorials/neurocog/mod_stdp.html
- Brian2 STDP example: https://github.com/brian-team/brian2/blob/master/examples/synapses/STDP.py

## Reproduction

From each application repository on its P3 branch:

```bash
python -m neurosafe.eeg_p3_experiments
python -m machinepulse.neurocore_p3_experiments
```

The NeuroSafe local experiment reuses recorded PhysioNet decoder probabilities and participant-disjoint splits. Raw EDF execution is available through `python -m neurosafe.raw_eeg_p3 --subjects 1-20`; raw results are not claimed until that command completes. The notebooks under each application's `notebooks/` directory document Colab inputs, outputs, dependencies, and artifact return.
