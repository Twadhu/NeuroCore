# P7 EventPredictiveMemory architecture

## Status

`EventPredictiveMemory` is a compact research predictor implemented in `src/neurocore/physical_intelligence.py`. It is not a controller, safety authority, sensor-fault diagnoser, or claim of biological fidelity. The P6 `ActionPhysicalPredictionCircuit` remains present and unchanged.

The mechanism combines established components: a shared linear readout, entity/context residual adapters, multi-timescale state, delayed action taps, health-masked NLMS, event-gated updates, and empirical residual variance. The research question is whether this explicit combination gives a useful transfer/resource trade-off; novelty is not assumed.

## State ownership

| Identifier/state | Lifetime | Purpose |
|---|---|---|
| Shared readout \(W_0\) | Whole circuit | Normal dynamics learned from declared source data and available to every entity/context/session. |
| `(entity_id, context_id)` adapter \(\Delta W_{e,c}\) | Persistent across sessions | Bounded residual dynamics for an entity and physical context. Optionally copied from an explicit source adapter. |
| `(entity_id, context_id, session_id)` temporal state | One recording/session | Fast/medium/slow state, delayed actions, dropout streak, sequence, and last timestamp. |
| Residual variance | Shared or adapter-owned | Per-channel empirical scale used for standardized surprise; learned only on declared training data. |

Creating a new session never resets an adapter. Creating a new context creates a zero residual adapter but retains \(W_0\). `transfer_from=(source_entity, source_context)` explicitly copies persistent adapter weights and variance; it does not copy transient session state.

## Prediction

At the start of step \(t\), before observing \(y_t\), the feature vector is

\[
\phi_t = [1, f_{t-1}, m_{t-1}, s_{t-1}, \tanh(f_{t-1}),
          a_{t-1}, a_{t-2}, \ldots, a_{t-T}].
\]

The current action is appended only after prediction, so it cannot affect the current observation retroactively. The prediction is

\[
\hat y_t = \phi_t^T (W_0 + \Delta W_{e,c}).
\]

For the synthetic benchmark \(D=2\), two action channels, and three action taps, \(\phi_t\in\mathbb{R}^{15}\), and prediction requires 30 multiply–accumulate operations plus vector additions and two tanh evaluations.

The first sample of a session is a declared warmup: its prediction equals the observation and initializes temporal state. Warmup samples are excluded from benchmark errors.

## Health-masked residual and surprise

Health \(h_t\in[0,1]^D\) is supplied externally. The circuit does not infer it. The weighted residual is

\[
r_t = h_t \odot (y_t - \hat y_t).
\]

Per-channel residual variance is updated only when `learn=True` on declared normal/training observations:

\[
v_t = (1-\eta h_t)\odot v_{t-1}
      + \eta h_t\odot\max((y_t-\hat y_t)^2, v_{\min}).
\]

Dropout increases predictive variance without incorporating raw dropout values:

\[
\tilde v_t = v_{t-1}\odot(1+\gamma d_t),
\]

where \(d_t\) includes the current and consecutive missing-sample counts. Surprise is the root-mean-square standardized residual over channels with \(h_i>0\):

\[
S_t = \sqrt{\frac{1}{|H_t|}\sum_{i\in H_t}
      \frac{r_{t,i}^2}{\tilde v_{t,i}}}.
\]

If all channels are missing, prediction error and surprise are reported as zero for that observation, no learning occurs, and no detection decision is implied. Empirical surprise is not a distribution-free probability or calibrated causal claim.

## Event-gated residual NLMS

An update requires `learn=True`, at least one healthy channel, and either an above-threshold surprise or one of the first eight updates for the selected shared/adapter readout. Setting `event_gated=False` disables only the surprise gate.

For adapter learning,

\[
\Delta W \leftarrow (1-\lambda)\Delta W
+ \mu\frac{\phi_t r_t^T}{\epsilon + \phi_t^T\phi_t}.
\]

`update_shared=True` applies the same local rule to \(W_0\) instead. Column norms are clipped to `max_weight_norm`. This bounds stored weights; it is **not** a proof of closed-loop stability or convergence under arbitrary nonstationarity.

The PulseTech benchmark uses weighted ridge fits for the declared offline source phase, then residual NLMS for online adaptation. RLS, NLMS, neural, and spiking controls receive the same feature and health information.

## Temporal-state propagation

After prediction and any update, the observation used for state propagation is

\[
\tilde y_t = h_t\odot y_t + (1-h_t)\odot\hat y_t.
\]

The states are updated as

\[
f_t = \alpha_f\tilde y_t + (1-\alpha_f)f_{t-1},
\]
\[
m_t = \alpha_m\tilde y_t + (1-\alpha_m)m_{t-1},
\]
\[
s_t = \alpha_s\tilde y_t + (1-\alpha_s)s_{t-1},
\]

with \(0<\alpha_s<\alpha_m<\alpha_f<1\). Zero-health raw values therefore cannot enter state or learning. Prediction-only propagation can accumulate model bias during long dropout; this is a limitation, not a guarantee of observability.

## Event and readout contract

`observe(...)` accepts:

- numerical sensory and action vectors;
- `entity_id`, `context_id`, and `session_id`;
- optional health in `[0,1]`;
- optional finite, nondecreasing `timestamp` and an `event_id`;
- `learn`, `update_shared`, `event_gated`, and optional transfer source.

`EventPrediction` exposes the pre-update prediction, observed vector, predictive standard deviation, scalar error and surprise, persistent-deviation flag, update status, sequence, timestamp, and event identifier. It contains no control authorization.

Timestamps provide deterministic asynchronous event ordering. Current timescale constants are per-event rather than continuous-time rates; variable-\(\Delta t\) dynamics remain future work.

## Checkpoint and determinism

`checkpoint()` serializes the full circuit—configuration, shared state, every adapter, every session, action history, dropout streak, update counters, and timestamp—into JSON-compatible arrays. `restore()` constructs and validates a candidate circuit before replacing current state. Tests verify identical subsequent predictions after a JSON round trip.

No random numbers are used by the core. Benchmark stochasticity is restricted to explicit seeded environment and baseline initialization generators.

## NeuroSafe boundary

For NeuroSafe, `entity_id` is the subject, `context_id` is the declared movement/task context, and `session_id` is the acquisition session. Subject memories are isolated. Predictions and uncertainty are advisory readouts only. CSP/LDA, SafetyGate, wheelchair behavior, and robot control are outside this circuit and unchanged. Passive EEG correlations are not causal action-effect evidence.
