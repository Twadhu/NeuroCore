# Mission 07 reference runtime
Independent research, synthetic scalar relaxation system. No repositories modified. No real machinery, no Mission 06 temporal-law evaluation, no hardware claims. See docs/AUDIT.md, the architecture specification and integration guide. This reference is not a safety-rated or production-secure implementation.

## Reproduce
On Linux/WSL with Python >=3.10 (standard library only), GCC supporting C99 and UBSan, GNU binutils (size), sha256sum, unzip:
    sha256sum -c SHA256SUMS.txt
    sha256sum -c PREREGISTRATION_LOCK.sha256
    python -m unittest discover -s tests -v
    python run_experiments.py --output reproduced_results.json

Check acceptance.passed, unit test counts, zero parity mismatch, matching checksums, identical ablation outputs and memory protection. Timings and host paths vary. Numerical runs use frozen preregistered seeds. The archive includes exact result JSON; do not overwrite it. Native Windows requires build/loader changes; no Windows run claimed. No package install needed. For C-only:
    gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic c/m7_kernel.c c/bench.c -o /tmp/m7_bench
    /tmp/m7_bench 200000

The harness performs 10,000 Python/C cases including invalid int32 extremes and missing mask, 200,000-frame host timing repeats, UBSan on benchmark, 1,200-frame shared/replicated ablation and workload, and 100 repeated fault frames. Tests include 1,000 randomized containment cases and full capacity. No large parameter sweeps. Host clocks differ. All numbers in results JSON are from executed code rather than estimated MCU/FPGA/ASIC.

## File map
- mission07/kernel.py and c/: transparent bounded integer physical estimator.
- mission07/runtime.py: single writer, immutable evidence, context shadow, fixture authority, latch, recovery, checkpoint, mock temporal.
- mission07/numerics.py: optional scalar Joseph covariance illustration, not used in authoritative kernel.
- tests/: targeted tests, no real fault experiments.
- docs/: prior work provenance and read-only PR/source inventory, design and migration docs, initial failed test log and first experiment results/log, final experiment log.
- preregistered.json and lock: acceptance and fixed configuration recorded before tests.
- mission07_results.json: final observed results.
- examples/demo.py: small nonphysical sequence with known candidate set, unknown deviation, maintenance and recovery.

## Preserved failures
Initial unit test for rejecting booleans transformed the input via the fixture helper before Observation validation. Corrected the test to submit the raw bool, not the algorithm. During verification the frame contract was strengthened to include raw signal tuple, stale-frame checks and explicit configuration semantics, with additional targeted tests. First experiment harness printed correct equality in shared_state_ablation but reused the variable name m for a machine key before computing acceptance.shared_equal; this caused a false overall failure. Fixed harness to read stored identical_outputs, no changes to seeds, thresholds, model, workload or outputs; reran all experiments. Both first failures retained. SHA256 lock contains unchanged preregistration content hash, with portable relative filename. Prior studies' failed metrics and strict xfail are retained in audit rather than hidden.

## Limits
No production runtime integration. Python has dynamic allocation, not hard real-time; reference caps internal history and state, not caller-owned batches or arbitrary adapter execution. Local HMAC fixture is not production identity, external watermark owner/journal absent. Certified healthy reference depends on independent commissioning and model/error assumptions. Single reference may be biased or share fault; healthy compatibility is not safety guarantee. No active physical investigation; even externally authorized active requests denied. Only a mock temporal module is included. C implements numerical kernel, not the whole runtime. Tests and finite ablations do not prove arbitrary stability, all faults or hardware feasibility.
