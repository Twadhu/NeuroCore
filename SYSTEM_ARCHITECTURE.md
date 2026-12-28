# System architecture

Studio 2.0 UMIL is the current integration baseline. The original source ZIP is frozen. New host changes are isolated. NeuroCore should expose typed observation, persistent state, bounded memory, authorization and checkpoint interfaces. MachinePulse owns P11 physics and sensor units, context profiles, experiments, UI, journal and application diagnostics.

```mermaid
flowchart LR
  O[Observation quality] --> X[Physical state]
  R[Commissioned epoch] --> X
  X --> E[Evidence ledger]
  E --> H[Hypothesis adapter]
  H --> D[Advisory and abstention]
  E --> S[Context-local shadow]
  S --> M[External maintenance receipt]
  M --> R
  D --> J[Audit export]
```

## Ownership and contracts
| Owner | Write authority | Read / propose |
|---|---|---|
| Acquisition | Timestamp, unit, validity, saturation, calibration version | Physical state |
| Physical session | Per-machine trajectory and covariance | Evidence, context |
| Commissioning | Frozen reference keyed by machine and maintenance epoch | Diagnostic methods read only |
| Shadow memory | Per-context bounded proposals | Never replaces reference autonomously |
| Research worker | Versioned response, model-conditional uncertainty, candidates | No actuator, safety or reference write |
| Application | Advisory and evidence history | No safety certification |
| External authorized maintainer | Scoped maintenance decision, checkpoint and rollback | Validate real evidence independently |

UMIL schema `umil.research/1.0` receives ordered observed records, machine/context, epoch, units and quality, not simulation truth. Response keeps candidate sets, contradictions, unresolved alternatives, uncertainty, hashes and exact status; preserve absence of statement. The primary two-fault Fix 1 and comparator priors are not interchangeable; do not vote or average posterior shares. Timeout and missing dependencies refuse. Journal is auditable but not tamper-proof. Mission 07's scalar reference cannot substitute for the 13-parameter covariance model.

## Target structure (migration plan, not current main)
PulseTech: studio/ (runtime, UI, adapters), data/ (licensed data and manifests), tests/, research/ (immutable originals), docs/, hardware/, competition/.
NeuroCore: src/neurocore/ (state, contracts, memory, learning, events, checkpoint), embedded/ (portable C), tests/, research/, docs/. Keep application-specific motor physics in MachinePulse. Version contracts, pin dependency direction PulseTech -> NeuroCore, no reverse import. Never transfer motor-trained weights to NeuroSafe.

Physical validity is separate from mathematical correctness; missing or contradictory readings must yield abstention where required. Fault latches cannot clear from context switches or unverified recovery. No software-controlled physical investigation before independent protection and supervisor approval.
