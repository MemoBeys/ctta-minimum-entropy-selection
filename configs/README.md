# `configs/`: one file per experiment

Derived from the original run queues (`preregistration/queues_original/*.jsonl`) and the recorded `config.json` of
every run. Seeds are listed explicitly; each GPU row gives the bridge arguments, the original queue and stage, and the
recorded run(s) it produced (run id, wall-clock seconds, exit code, validity, bridge version).

| File | Type | Experiment | Seeds |
|---|---|---|---|
| `00_smoke_manual.json` | GPU | Manual smoke/identity runs (setup; BN-shift logging identity check) | 0, 1 |
| `01_baseline_replication.json` | GPU | K3 replication: Source, BN-norm, Tent-reset, Tent-continual; smoke, pre-flight, full; official order | 0–3 |
| `02_round1_H01_signals_offline.json` | CPU | H01 batch-level signals (H02 closed unrun) | 1–3 |
| `03_round1_H03_bn_shift.json` | GPU + CPU | H03 BN-norm runs with BN-shift logging, then signal/boundary analysis | 1–3 |
| `04_round2_H05_selector_offline.json` | CPU | H05 minimum-entropy selector on the exploration seeds | 1–3 |
| `05_round2_KT01_reversed_order.json` | GPU + CPU | KT01 Tent-continual on the reversed corruption order, then decomposition | 1–3 |
| `06_D01_H05_validation_seeds4-7.json` | GPU | D01 BN-norm and Tent-continual on fresh seeds | 4–7 |
| `07_D01b_tent_reset_seeds4-7.json` | GPU | D01b Tent-reset on fresh seeds | 4–7 |
| `08_A01_ablations_offline.json` | CPU | A01a rate-matched random, A01b max-probability, position-only, oracles | 1–7 |
| `09_K5_test_opening_offline.json` | CPU | Single test opening (K5) | 1–7 |
| `10_R01_posthoc_val_offline.json` | CPU | Post-hoc val analyses after the test opening (reset protocol, within-seed oracle) | 1–7 |
| `11_stats_audit_offline.json` | CPU | Independent statistics audit, tables/figures, verification | 1–7 |
| `12_P01_cifar100c_pilot.json` | GPU + CPU | P01 CIFAR-100-C pilot (registered after the main protocol; Supp. S13): Source, BN-norm, Tent-continual, Tent-reset with the CIFAR-100-C bridge `rakip_kos_c100.py`; replication gate and single test opening | 1–3 |

GPU configs run with `python scripts/run_queue.py configs/<file>` (see the main README for time estimates). The
"seed" is the within-corruption permutation of the stream (seed 0 = official fixed order), not a model-training seed.
