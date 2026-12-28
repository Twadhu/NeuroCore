# Engineering roadmap

| Stage | Deliverable | Exit gate |
|---|---|---|
| 0 | Frozen Studio competition package, source index, archive/live separation | ZIP and manifest; offline replay, user PC acceptance |
| 1 | Versioned host contracts and evidence provenance | Malformed response, wrong request, wrong digest, refusal and no-write regression tests |
| 2 | MachinePulse Edge acquisition | Calibrated voltage/current, encoder, housing/ambient temperature; timestamps, missingness, saturation, drift and uncertainty |
| 3 | Guarded low-voltage DC motor laboratory bench | Supervisor-approved independent electrical protection, rated components, current limited supply, guard, manual reset, independent references |
| 4 | RP2350 or equivalent MCU | Bounded C/C++ acquisition/preprocess, host golden vectors then actual MCU timing and numerical range tests |
| 5 | Measured diagnosis | Held-out machines/conditions and truth; false alarms, misses, ambiguity and calibration; no synthetic-to-real claim |
| 6 | FPGA feasibility | Compare optimized conventional vs event-driven scheduling and local state at measured throughput/energy |
| 7 | Custom NeuroCore accelerator | Only measured operations with demonstrated benefit; numerical and verification plan before ASIC |

Mission08 proposed Pico 2, encoder DC motor, INA226 and rated shunt, separate housing/ambient thermometers, fuse/protection, enclosure and independent references. See [original BOM and protocol](https://github.com/Twadhu/PulseTech/pull/26). Costs are planning estimates, not purchase quotes. No live hardware exists in this verification. Do not connect or energize an unreviewed bench. No automatic actuator control. Preserve conventional numerical path until experiments justify other architecture.
