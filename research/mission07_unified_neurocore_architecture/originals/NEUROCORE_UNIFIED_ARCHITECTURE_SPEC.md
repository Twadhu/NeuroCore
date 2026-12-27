# Mission 07 | Unified NeuroCore physical intelligence architecture
**Status:** independent reference design and synthetic verification, 27 December 2026. Not integrated product or physical safety assurance. See audit and experiments inside code bundle. Mission 06 owns temporal-law research.

## 1. Architectural decision
Use **one authoritative physical state per asset, one versioned commissioned reference per context, a separately owned bounded adaptive shadow, and a restrictive evidence transaction**. Interpreters consume the same immutable snapshot instead of competing estimates. A consistently referenced physical state is not necessarily correct: shared model error becomes a common-mode hazard, not independent evidence.

A. Independently adapting predictor, classifier, novelty detector and investigator, then vote: easy to swap, repeats prediction, can learn different definitions of healthy, double-count shared channels and forget fault evidence. Useful for independent shadow validation, not action authority. B. Joint Bayesian latent-state inference over x, context, degradation and unknown laws: elegant when generative model identifiable and priors calibrated; approximate posterior collapse, hypothesis birth and difficult worst-case runtime are risks. C. Selected: typed set-valued physical state with explicit reference and evidence ownership, optional probabilistic or neural readouts downstream. Compact and testable; conservative uncertainty may increase abstention. Product adapters may use square-root filtering or interval sets without changing transaction or safety semantics.

## 2. State and ownership
Let asset i, context c, sample k, maintenance epoch e, configuration hash v, revision r. Full state S_i=(X_i,A_i,M_i,L_i,H_i,T_i,R_i,Q_i), with immutable model K_v shared across assets. Context labels are observed or externally commissioned identities, not new physical state at each switch.

| State | Meaning | Sole writer | Readers |
|---|---|---|---|
| K_v | Physical equations, sensor units/bounds, catalog, schema | Configuration authority before run | All |
| X_i | Physical enclosure, valid flag, last tick | Estimator transaction | All via snapshot |
| A_ic | Commissioned baseline, anchor hash, epoch | External full-machine recommission only | Estimator, diagnosis, learning gate |
| M_ic | Adaptive shadow, one previous shadow, revision | Authorized memory transaction | Learner, reducer |
| L_i | Fault latch, monotone frame count, latest fault hash | Evidence reducer; latch cleared only by recovery transaction | All |
| H_i | Current candidate set, open flag, overflow | Diagnostic reducer | Temporal, planner, UI |
| T_i | Bounded opaque temporal state, adapter version | Adapter proposes; validated transaction commits bytes | Temporal adapter |
| R_i | Receipt chain, last 8 hashes, epoch, revision, grant sequence | Coordinator | External journal/replay |
| Q_i | Latest evidence, recovery streak, request eligibility | Coordinator | Planner and independent authority |
| External permission | Interlocks, mode, credentials, maintenance proof, real actuator limits | Independent safety authority (not implemented) | Advisory screen only |

No shared mutable learned state across assets. Context switch keeps X_i, tick, latch continuous. Novel context cannot create anchor. Adding one requires explicit commissioning extension. Shadow may veto HEALTHY, cannot turn anchored deviation into healthy.

## 3. Mathematical contract
General proposal: x[k+1]=F_v(x[k],u[k],w[k]), y[k]=G_v(x[k],c[k],a_ic,f[k],e[k]); w in W and e in E or explicit distributions. Healthy a_ic immutable per maintenance epoch. Fault f not folded into x or reference. Uncertainty is typed: support, assumptions, model/calibration version, covariance or correlation lineage, validity. Distinguish missing, stale, contradictory, unsupported and valid but broad. Confidence is not calibrated probability.

Prediction X^- = Reach_F(X,u,W). Update X_next = X^- intersection ReferencePreimage(y_ref,E_ref). Empty set means contradiction. A reference channel assumed independent of diagnosed channels; if unsupported, abstain. Diagnostic channels do not update X in fixture. For general plants use conservative outer approximations, retain joint constraints or correlation if attribution requires them. Marginal boxes cannot prove joint feasibility; shared causes invalidate likelihood independence.

Runnable scalar synthetic model only: x in [-10000,10000], integer |u|<=1000; x'=3x/4+u+w, |w|<=1. y0=x+e0, |e0|<=2; yj=x+a_j+f_j+e_j, |e_j|<=1 for j=1,2. Readings |y|<=12000, anchors |a|<=10000. Integer outward rounding:
    p=max(-10000,floor(3*l/4)+u-1)
    q=min(10000,ceil(3*h/4)+u+1)
    [p,q] <- [p,q] intersect [y0-2,y0+2] if present
    R_j=[y_j-q-a_j-1, y_j-p-a_j+1]
Complete valid frame: FAULT if some R_j entirely >=9 or <=-9. HEALTHY compatibility iff both R_j subset [-7,7] and shadow residuals likewise. Otherwise insufficient. No claim of no fault below threshold or model mismatch. R_j encloses additive deviation under assumptions, not cause. Missing any channel or unknown context means insufficient; >2 missing y0 frames or inconsistent reference latches invalidity until recommission.

Catalog compatibility uses conservative interval intersection with three boxes: A bias [9,60]; A gain-like [12,80]; B bias [9,60]; other channel [-7,7]. Identifiers describe signatures, not physical causes. No singleton exhaustive. Empty catalog plus FAULT yields UNKNOWN_DEVIATION, not proof of new law. Overflow reports count and abstains from labels, never retains top K as exhaustive.

### Invariants and conditional proofs
1. Containment: assume x0 in X0, true inputs and error bounds valid, true state stays in domain. Monotonicity of 3/4 and outward rounding enclose F(X,u,W); independently valid reference intersection preserves true x. Inductively all noncontradictory steps contain x. Residual formula then contains true f_j. If assumptions fail, false exclusion or wrong compatibility possible.
2. Reference integrity: within epoch only RECOMMISSION writes A. Observations, temporal reply, investigation, learning and shadow rollback do not modify anchor. Inductively repeated observations cannot assimilate fault into authoritative anchor. Authorized shadow update cannot suppress anchored FAULT. Honest external commissioning and process integrity required.
3. Isolation: transaction reads/replaces only S_i; K immutable. Context update targets one c; recommission resets asset's c. Interleaving assets preserves per-asset trace by induction if adapters deterministic and stateless apart from supplied bytes. No concurrency/thread-safety proof.
4. Restrictive join: temporal reviewer can remove candidate labels or downgrade HEALTHY to INSUFFICIENT, cannot clear FAULT, contradiction, history or grant. Malformed reply vetoes. Open-world flag remains true.
5. Replay: canonical inputs, contiguous per-asset tick, pure kernel, deterministic adapter, identical grants and initial state imply identical outputs/checkpoints inductively. External interlock and grant bytes are inputs. Digest protects content only with trusted external digest, not secure storage.

No general learning convergence claim. Open-loop scalar perturbation decays as (3/4)^k for same input/disturbance. Before rounding, interval width d_next<=.75*d+2; rounding adds at most 2, hence d_next<=.75*d+4 and d<=max(d0,16). Valid reference intersection gives width <=4. No arbitrary plant stability proof.

### Controlled memory
Candidate b' externally attested; |b'-a|_infinity<=2, |b'-b|_infinity<=1, b'-a in current residual enclosure; same context, fresh complete evidence, no fault/recovery/invalid/review, matching revision and grant. Equivalent to feasibility in intersection of boxes and R. Future optimization min ||b'-proposal||^2 over intersection; fixture uses supplied integer candidate and exact checks. Closure/Zone/WCRM update proposals shadow-only until independent witness, context and contamination assumptions validated. HEALTHY alone never teacher. WCRM can mathematically justify some memory contractions during faults with bounded nuisance-cancelling witnesses; this reference intentionally does not implement or authorize fault-time learning. A future learner can submit a versioned witness certificate or Zone/Closure proposal to the separate memory gate, with source evidence, support, candidate bounds and proof/assumption version. Promotion requires independent validation, not a union of reported scores. Rollback reverts one shadow version, increases revision; physical time and faults persist.

## 4. Evidence and API
FrameEvidence frozen: machine,context,tick,epoch,revision, model_hash,anchor_hash,frame_hash, raw observation tuple (u,y0,y1,y2), physical interval and validity, kernel status, residuals or None, completeness, candidate_count, candidates, capacity_exhausted, occurrence, attribution, reason, fault_latched, recovery_pending, healthy_streak, shadow_revision, external interlock/raw screen, temporal_review/status, open_world_possible, control_authority=NONE. Units declared by model; fixture integer ticks, not SI. Frame hash covers complete observation including interlock. Never replace missing data with zero. Evidence refers to pre-grant revision; stale evidence cannot authorize new action.

| Occurrence | Meaning |
|---|---|
| HEALTHY | Complete reference-compatible with no unresolved latch; conditional, not certified safe |
| FAULT | Established anchored deviation under assumptions |
| INSUFFICIENT | Missing, stale, novel context, ambiguity, shadow disagreement, or temporal veto |
| CONTRADICTORY | Reference inconsistent with reachable state; history and invalidity latch |
| UNVERIFIED_RECOVERY | Current compatibility but prior fault/maintenance not independently cleared |

Attribution NONE, CANDIDATE_SET, UNKNOWN_DEVIATION, CAPACITY_EXHAUSTED or REVIEW_REQUIRED. Open-world possibility always true. If missing data after fault, current occurrence INSUFFICIENT and latch true. Distinct production uncertainty payload could carry calibrated likelihood/e-value, common evidence ID, support, method version, time, validity horizon, assumptions and lineage. Sequential evidence must declare filtration and error budget; no double-counting overlapping evidence. Unknown-law/exoneration scope-limited; truncation metadata obligatory.

Python API: Runtime(commissioning,config,temporal,verifier); process(Observation)->FrameEvidence; process_many(iterable)->tuple (caller-side batch unbounded; streaming bounded internal); snapshot(machine)->deep copy; state_digest(machine)->SHA256; propose(machine,kind)->InvestigationRequest advisory; apply(Grant)->ActionResult; checkpoint()->canonical bytes; restore(bytes,expected_sha256,config,temporal,verifier,watermarks). C m7_step(lo,hi,u,mask,y0,y1,y2,b1,b2)->m7_result, signed int32 slots: status 0 OK,1 missing,2 contradiction,3 invalid; mask bits 0-2 input valid, residual mask bits 1-2 output valid. Caller owns timestamp and unit checks.

## 5. Authorization lifecycle
External grant scoped to machine, action, context, expected digest, monotone auth_seq, exact payload and proof_ref. Local HMAC fixture key, injected verifier and read-only interlock demonstrate interface only; no production identity, trust store, safety controller or secure key storage. No actuator API. Rejected grant leaves state unchanged. Policy must verify human/device identity and maintenance proof, never auto-sign from classifier. Active excitation denied even with grant. Only external reference check advisory allowed under fresh complete data, valid state, interlock, |y|<=5000 and |X|<=5000, no recovery/review.
- FAULT or CONTRADICTORY latches history; count is frames, not episodes.
- RECOMMISSION(full existing context map, physical prior) requires external grant, increments epoch and resets shadow/temporal/invalidity. Latch, count/hash, chain and tick preserved. Recovery pending; new deviation invalidates recovery.
- Three contiguous compatible frames same context, no veto, permit separate VERIFY_RECOVERY grant; clear latch/pending, invalidate last evidence. Next frame can report healthy. Fixture policy, not recovery certificate.
- ROLLBACK_SHADOW scoped grant; cannot undo fault, time or anchor.
- SHA256 chain and ring eight hashes bound local storage; external full event journal and trusted latest watermark required for durable audit. No durable external journal/crash-atomic storage implemented. Restore validates schema/model/adapter, canonical bytes, bounds and expected hash. Exact trusted per-asset (revision,chain) watermark required by live policy; omission only for offline replay. Never rewind epoch/latch to fix learning. Serialized single writer, not thread-safe or crash-safe.

## 6. Mission 06 adapter
Implemented TemporalAdapter.update(FrameEvidence,previous:bytes)->TemporalReply(state:bytes,review_required:bool,code:str). adapter_id stable and checked at restore. Frame contains raw integer readings/input, observation hash, current physical interval, epoch/revision, anchor hash, validity and missingness. MockTemporal only saturating consecutive-fault counter, not temporal-law research. Reject malformed/oversize (>128 bytes) replies/exceptions; veto cannot erase fault. Adapter stateless apart from returned bytes for replay; arbitrary plugin time/malicious code not sandboxed.

Proposed versioned production adapter: map sensor vector, units, delta time, action, intervention markers, previous/current physical snapshot IDs, model/anchor registry IDs, uncertainty/lineage and missing masks to Mission 06 TemporalInputV2. Output evidence references, support/contradictions, method scope/error budget, review, bounded state/version, no actuator. For longer history use declared preallocated application-owned memory; checkpoint transactionally or authenticate external snapshot/version. Do not silently truncate/reuse 128-byte cap. Restrictive reducer may consume candidate narrowing advisory only after validation. Current adapter accepts veto only. Recommission resets temporal; rollback does not rewind time. Reject incompatible adapter/model/units/time. Async reply attached to original revision; stale results logged, no current authorization. Production deadlines/queue overflow must fail closed, not enforced by synchronous reference.

## 7. Scheduling and boundaries
Always propagate physical time even without spike/diagnostic event. Missing sample explicit. Fast path consumes ordered frame, propagates state/quality, forms evidence. Slow path prioritizes evidence changes, uncertainty growth, fault trigger and heartbeat. Keep reference and missingness clock fast; skipped computation analytically propagates or widens uncertainty. Bounded queues, fixed hypothesis capacity, backpressure and deadlines needed. Generic complexity sparse bounded interval transition O(n) for O(n) edges; dense O(n^2), correlated filter typically O(n^3), catalog O(H*d) for H hypotheses/d diagnostic dimensions. Fixture O(1) per frame, Python deep copy/hash scale with bounded contexts and receipts. External histories and batch buffers caller-owned.

## 8. Failure and falsification
Reference bias can mask shared faults; mismatch creates false contradiction/compatibility; correlated evidence not independent; context labels can be wrong; healthy and fault signatures overlap; subthreshold fault may go undetected; sequential tests need valid conditional laws; malicious authority/process may falsify commissioning; missing/novel/overflow/invalid adapter triggers abstention. No active discrimination, compensation, physical assurance or diagnostic superiority claimed. Architecture chosen for ownership and boundedness. Mission 06 supplies temporal-law evidence later.
