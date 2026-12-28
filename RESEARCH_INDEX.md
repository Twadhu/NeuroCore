# Research index

Updated 2026-12-28. Study claims below are reported by original authors unless explicitly stated as independent verification. Original reports, code, result files and provenance are located in each linked PR. All research branches were unmerged at audit. Do not infer integration from branch existence.

| Study | Source | Evidence and disposition |
|---|---|---|
| P0-P4 foundation | NC [#1-6](https://github.com/Twadhu/NeuroCore/pull/2); PT [#1-4](https://github.com/Twadhu/PulseTech/pull/3) | Persistent SNN and adaptive experiments, negative transfer and poor held-out performance; retain research, reject P3 production decisions. |
| P6-P8.2 | NC [#7](https://github.com/Twadhu/NeuroCore/pull/7), [#9](https://github.com/Twadhu/NeuroCore/pull/9), [#10-12](https://github.com/Twadhu/NeuroCore/pull/12); PT [#7-11](https://github.com/Twadhu/PulseTech/pull/11) | Predictive memory / host fixed-point. Prior high missed faults and adverse numerical divergence. |
| P8.3 / P11 | PT [#17](https://github.com/Twadhu/PulseTech/pull/17), [#19](https://github.com/Twadhu/PulseTech/pull/19) | P11 corrected physics is runnable in the product; do not mix prior invalid physical model results. |
| Anchored diagnosis | NC [#13](https://github.com/Twadhu/NeuroCore/pull/13), PT [#18](https://github.com/Twadhu/PulseTech/pull/18) | Archived full study; scalar comparator optional. 443 exact, 152 correct ambiguity, 3 wrong, 2 undecided of 600 synthetic episodes, not re-run here. |
| WCRM / Zone | PT [#20](https://github.com/Twadhu/PulseTech/pull/20) | Witness validity is conditional; Zone not recommended for promotion. WCRM memory fixture executable in UMIL. |
| Closure | PT [#21](https://github.com/Twadhu/PulseTech/pull/21) | Round 1 invalid: physics mismatch. 19.8% gradual and 21.4% cooling improvements miss 25% targets. No protected memory promotion. |
| Mission 03 Certified | PT [#24](https://github.com/Twadhu/PulseTech/pull/24) | Exact BLWR nominal 0 observed false alarms but 95.71% healthy UNKNOWN; mismatch containment violations. Synthetic fixture only. |
| Mission 04 Active | PT [#22](https://github.com/Twadhu/PulseTech/pull/22) | Active method comparator; invalid noise-bound certificates not authorized. Investigation advisory. |
| Mission 05 Open-world / R2 | PT [#23](https://github.com/Twadhu/PulseTech/pull/23), [#29](https://github.com/Twadhu/PulseTech/pull/29) | R2: 9/13 goals; 6.7% confident errors vs 31% matched baseline; wrong exclusion 22%. Explicit unknown and candidate sets. |
| Mission 06 temporal | PT [#25](https://github.com/Twadhu/PulseTech/pull/25) | Frozen temporal comparator only; superseded for primary execution and known crash. |
| Mission 06 two faults Fix 1 | PT [#30](https://github.com/Twadhu/PulseTech/pull/30) | 103 episodes replayed by authors, 101 identical except time, 2 formerly crashed now open; 1,265 not repeated. No improved targets. |
| Mission 07 unified runtime | NC [#14](https://github.com/Twadhu/NeuroCore/pull/14) | Isolated scalar runtime; ownership and authorization reference, not production motor kernel. |
| Mission 08 physical bridge | PT [#26](https://github.com/Twadhu/PulseTech/pull/26) | Host C tests, public dataset prediction, acquisition and BOM; no actual hardware validation. |
| UMIL | PT [#27](https://github.com/Twadhu/PulseTech/pull/27) | Frozen engine with versioned adapter; live simulated and explicitly archived methods. |
| Competition product | PT [#28](https://github.com/Twadhu/PulseTech/pull/28), [release](https://github.com/Twadhu/PulseTech/releases/tag/studio2-umil-competition-20261228) | Original Studio 1/2 and UMIL preserved, runnable separate ZIP. |

## Reproduce
Start with the release manifest. Inspect each PR for exact source and original guide; extract the original archive separately; validate its SHA-256, setup and pinned dependencies before executing. For two-fault Fix 1 use the replacement source only, never edit original scores. Preserve failures and train/test separation; do not combine incomparable metrics. Earlier PRs are not automatically integrated.
