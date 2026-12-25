# NeuroCore P8 integration contract

## Scope

Contract version **1** connects MachinePulse observations to advisory NeuroCore P8 predictions and diagnostics. It does not modify Copilot's industrial P8/P9/P10 branches and does not authorize actuation. NeuroSafe remains a separate application and safety policy.

Machine-readable schemas:

- `contracts/machinepulse-p8-observation-v1.schema.json`
- `contracts/machinepulse-p8-diagnostic-v1.schema.json`

## Observation semantics

Every request contains a finite timestamp, unique event identifier, machine/entity identity, operating context, session identity, observed vector, delayed action history, health mask, explicit missing flags, requested horizons, learning request, and checkpoint-compatibility declaration.

- Timestamps are nondecreasing within a session.
- `observed`, `sensor_health`, and `missing` have equal lengths.
- Health is externally supplied in `[0, 1]`; NeuroCore does not infer it.
- A missing channel has `missing[c] = true` and normally `sensor_health[c] = 0`. Its numeric placeholder is not admitted to learning or temporal state.
- The current action is appended only after prediction. Action history is newest first and cannot contain future actions.
- `learning_requested` is true only in an externally declared normal-learning region. The monitor can still deny authorization on warm-up, missing health, or alarm.
- A new session resets transient state, not learned shared/adapter state. Unknown entities use the monitor's declared global fallback.
- Checkpoint restore is atomic and requires matching schema, version, dimensions, and configuration.

## Diagnostic semantics

`physical_predicted` is the P7 physical prediction used for rollout. `auxiliary_predicted` is the detection-only P7/persistence blend. They must not be interchanged in metrics or downstream code.

The response contains per-channel uncertainty, scalar deviation evidence and its frozen threshold, alarm, abstention, learning authorization, actual update status, checkpoint identity, and exact live resource accounting. `energy` is `not_measured`; `control_authority` is `none_advisory_only`.

Warm-up and all-missing samples abstain. An alarm is deviation evidence, not a diagnosis, safe-state command, or guarantee of equipment failure. Low error after adaptation is not proof of health.

## Checkpoint versions

- `neurocore.event-predictive-memory`, version 1: immutable P7 physical state.
- `neurocore.reliable-deviation-monitor`, version 1: P8 scale, quantile, threshold, and sequential/session state.
- `machinepulse.p8-model`, version 1: combined application checkpoint envelope.

Restore both components before resuming a session. A physical-only checkpoint is insufficient to reproduce sequential monitor state.

## Resource reporting

Report persistent and transient numerical array payloads separately, plus prediction MACs and triggered-update MACs. Object overhead, allocator overhead, code size, network serialization, and host Python overhead are not included in array payload. Host timings are not MCU timings.

## NeuroSafe advisory boundary

NeuroSafe may consume generic prediction/uncertainty diagnostics through its existing adapter, but P8 adds no medical inference, CSP/LDA replacement, SafetyGate replacement, wheelchair command, or robot command. Passing software tests is not evidence of medical or physical safety.
