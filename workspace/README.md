# `workspace/`: the original research code, in its original layout

This folder is the experiment workspace exactly as the original scripts expect it. **Every Python file here is
byte-identical to the file that produced the recorded results** (SHA-256 below); none was edited for publication,
so identifiers and comments are in Turkish. The scripts find their inputs relative to their own location
(`workspace/` = workspace root): `data/`, `runs/`, `sonuclar/` (results), `rakip/tent` (official Tent code, installed by
`scripts/setup_tent.sh`; *rakip* = "the competitor/baseline"), `hipotezler/` (cards; only needed by
`sec_offline.py`, provided by `scripts/rerun_original_analyses.py`).

For the CPU reproduction you do not need to run anything here directly: `scripts/rerun_original_analyses.py` runs the
offline scripts in a scratch copy of this layout and compares their outputs with the archived ones.

## Files

| File | Purpose | SHA-256 (= recorded) |
|---|---|---|
| `scripts/rakip_kos.py` | **Tent run bridge.** Imports the unmodified official Tent code (`conf`, `cifar10c`, `tent`, `norm`) and RobustBench, re-implements the evaluation loop of `cifar10c.evaluate()` with the same loader, setup functions and batch slicing, and adds: per-sample logging (`preds_<corruption>.npy`: prediction, max-probability, entropy, stream position), val/test split errors (`metrics.json` without test keys; test errors in `test_kilitli.json`), seeded within-corruption order (`--seed`; 0 = official fixed order), the continual protocol (`--protokol continual`: reset only before the first corruption), the reversed order (`--bozulma-sirasi ters`), optional BN-shift logging (`--bn-log`, observational), and **gradient checkpointing for Tent** (`--ckpt-seg 8`, default). Refuses to run without CUDA. | `ed8137e8728713df90b550e8e2e6f50d28f73f56d4a7f2c95bcf6a594a882656` |
| `scripts/history/rakip_kos.py.k3-oncesi` | Bridge version used for all K3 replication runs (2026-10-04, before `--bn-log`). | `0a282e6dae7d71fc96f547c347dea3800bbe04433a7e7265d8bc80c05a115cce` |
| `scripts/history/rakip_kos.py.bnlog-sonrasi` | Version with `--bn-log`, used for the round-1 (H03) runs. Identity check of the flag-on path against K3 smoke runs: 0 of 1,000, 2 of 20,000 and 0 of 30,000 predictions differed (cuDNN nondeterminism). The current version adds only `--bozulma-sirasi` (reversed order, default off) and the `bozulma_sirasi` key in `metrics.json`; it was used for the KT01 and D01 runs. | `6ed400db63517f5f18119f45c5aeed5c2966f64d26444fd8013135df03854872` |
| `scripts/rakip_ozdeslik.py` | Identity test of the checkpointing wrapper with the real WRN-28-10 weights (result: `rakip/duman/ozdeslik_ckpt_b32.json`). | `baa9e74b72ad507f1257e7f9a9f2b18900b7fb52522cbddd2663341265a455d4` |
| `scripts/veri_hazirla.py` | Data preparation: CIFAR-10-C integrity, severity slices, the class-balanced val/test split (`data/splits/c10c_s5_seed0.json`, seed 0), leakage checks (output `data/veri_hazirla_ciktisi.json`). Needs CIFAR-10-C and clean CIFAR-10. | `5cc60d30c6820dc29d2586c6933a959775772e7fb6100bf068fa1b20b55c3af8` |
| `scripts/veri_nn_eslesme.py` | Nearest-neighbour check that severity-5 image i derives from clean test image i (output `data/veri_nn_eslesme_ciktisi.json`). | `ee2ca110320320541b08e45e6f8be287e5c78010eff081ec0aca86adbfb859e4` |
| `scripts/hata_kirilim.py` | K3.5 error analysis on the recorded predictions (val only) -> `sonuclar/hata-kirilim.csv`. | `d19bd92c7a142d08e2e5203dd6de284cda745c2d8f2fe7ddf2114e6f88c95559` |
| `varyantlar/H01_sinyal/sinyal_olc.py` | Card H01: batch-level signals S1–S6 and their AUROC -> `sonuclar/H01-*`. | `78eb5f472e5b1113dff3b3183782d9867840b964d8e67f13240afb7e8eafc39d` |
| `varyantlar/H03_bnkayma/analiz.py` | Card H03: BN-shift signals and boundary detection -> `sonuclar/H03-*`. | `200d662212e6147d1e8e71c385e86df71e9708a7eb8d48bbabe9a82cd6246580` |
| `varyantlar/ortak/zskor.py` | Smoothed online z-score detector (Niloy et al. parameters: lag 10, threshold 15, influence 0.1) used by H03. | `716cd5ef2fdbf831613c6b28ca903645e15328e15f943a853d8ab6dfd3af8510` |
| `varyantlar/H05_ornek_minent/sec_offline.py` | **Card H05: the minimum-entropy selector** (`sec()`: Tent-continual iff `ent_tc < ent_norm`, else BN-norm), with unit tests of label-freeness, offline evaluation on seeds 1–3 (val) -> `sonuclar/H05-sonuc.*`. | `e796c4f57f5372d99a1549c757ac526c3682166b428f9b5265c49a233d940514` |
| `varyantlar/KT01_ters/analiz.py` | Card KT01: reversed-order analysis (integrity, position/type regression, Kendall W) -> `sonuclar/KT01-*`, `H05-sonuc-ters.json`. | `55eccb94272e99dadfb03c7f782affac020df1296f1555a658eda9c582dc2523` |
| `varyantlar/D01_dogrulama/analiz.py` | D01 decision (`val`) and the single test opening K5 (`test --kilit-ac`): H05, A01a, A01b, position-only control, oracles, Tent-reset, Source, reversed stream -> `sonuclar/D01-val.json`, `sonuclar/K5-test.json`. Its hash is the one recorded in `preregistration/test-lock.log`. | `2ba2242999ec2c190c51b50e42098c8ba5b608f32bfb359aa5ba744fb1cce8e2` |
| `varyantlar/R01_hakem/analiz.py` | Post-hoc val-only analyses (H05 rule under the reset protocol; within-seed corruption-level oracle) -> `sonuclar/R01-hakem-val.json`. | `4f553b7c7e7b76589da06df1e35d455ccbdff50dc0b40664ce4a13cdeefaaba4` |
| `scripts/rakip_kos_c100.py` | **CIFAR-100-C pilot bridge** (P01, Supp. S13). Imports `rakip_kos.py` unchanged (same seeded permutation, output schema and pins) and differs only in: data `robustbench.data.load_cifar100c`, model RobustBench `Hendrycks2020AugMix_ResNeXt` (CoTTA's CIFAR-100-C model; `MODEL.ARCH`/`CORRUPTION.DATASET` override, hyperparameters from the official `cfgs/<method>.yaml`, asserted), gradient checkpointing over the 9 ResNeXt bottleneck blocks for Tent (`--ckpt-seg 9`), split `data/splits/c100c_s5_seed0.json`; no `--bn-log` / `--bozulma-sirasi`. Used for all 17 pilot runs (file unchanged since 2026-11-15 16:58, before the first run). | `8705209f8c16d44658c7b896b36b9ee43a4741743f1767bb3bb1bf7890bf2656` |
| `scripts/rakip_ozdeslik_c100.py` | Identity test of the ResNeXt checkpointing wrapper with the real weights on real CIFAR-100-C gaussian_noise-5 batches (batch 32, 5 Tent steps, 9 segments vs none; outputs and BN parameters identical, maximum difference 0.0; result `rakip/duman/ozdeslik_c100_ckpt9_b32.json`). | `f05296e18a09c6178122007447a49fad35e8dd9da23246dd880d4d371a280463` |
| `scripts/veri_hazirla_c100.py` | Pilot data preparation: CIFAR-100-C integrity against the Zenodo MD5, SHA-256 of every file (`data/c100c_manifest.json`), severity-5 label check, class-balanced split `data/splits/c100c_s5_seed0.json` (seed 0; 20/80 images per class). | `01b8e492b43c923d7b27ec4df3007048f516ffcabf69a1376c84d692ec2c27c3` |
| `varyantlar/P01_c100/p01_analiz.py` | P01 replication gate (`kapi`: reads only `metrics.json`, never test files) and the pilot's single test opening (`test --kilit-ac`) -> `sonuclar/P01-kapi.json`, `sonuclar/P01-test.{json,csv}`. Written before the runs; its hash is the one recorded in `preregistration/test-lock.log`. | `5985df7e36fc0c68384a421e9857b5d4897480a092f459e372b6d2030fb8aef7` |
| `varyantlar/P01_c100/ac_kos.py` | Mains-power guard used to launch the pilot runs on the laptop: starts a command only on AC power and stops it if the machine switches to battery (after the battery-throttled runs of the main study); does not change the command or its output. | `20c4288a32fcf6e244a7c748a28926ae6e92c4ed7f085f601f373e293d4f0183` |
| `varyantlar/*/README.md` | Original usage notes of the variants (Turkish). | |
| `env/smoke/bellek_duman*.py` + `.json` | K1 memory smoke test on the 4 GB GPU (FP32 Tent at batch 200: out of memory; AMP and FP32 + checkpointing fit) and the first checkpointing identity test (batch 16). | |
| `env/requirements.lock` | `pip freeze` of the original environment. | |
| `data/splits/c10c_s5_seed0.json` | Val (2,000) / test (8,000) indices within the severity-5 slice, identical for all corruptions. SHA-256 `0ebefa5a…3471`. | |
| `data/CIFAR-10-C.sha256` | SHA-256 of the 20 CIFAR-10-C `.npy` files used (reference for `scripts/download_cifar10c.py`). | |
| `data/splits/c100c_s5_seed0.json` | Pilot val (2,000) / test (8,000) indices within the CIFAR-100-C severity-5 slice (20/80 per class), identical for all corruptions. SHA-256 `583c74ab…5cdfc`. | |
| `data/CIFAR-100-C.sha256`, `data/c100c_manifest.json` | SHA-256 of the 20 CIFAR-100-C `.npy` files (reference for `scripts/download_cifar100c.py`) and the original data manifest of the pilot (tar size, MD5, SHA-256, label check, split). | |

Run identifiers in the scripts (e.g. `20261004-135241_norm_s1`) refer to the recorded runs in the Zenodo archive.
`D01_dogrulama/analiz.py`, `R01_hakem/analiz.py` and `analysis/stats_audit.py` select runs by their `config.json`
fields (variant, seed, queue) and therefore also work on newly produced runs; `sinyal_olc.py`, `H03_bnkayma/analiz.py`,
`sec_offline.py`, `KT01_ters/analiz.py` and `hata_kirilim.py` default to the recorded run identifiers (some accept
`--kosum`/`--ters` arguments), so after a full GPU re-run those identifiers must be updated.

## Official Tent code: no modification

`rakip/tent` must be the unmodified official repository at commit `e9e926a668d85244c66a6d5c006efbd2b82e83e8`
(`scripts/setup_tent.sh` checks this). All behaviour changes are wrappers inside `rakip_kos.py`:

| # | Wrapper | Why | Measured effect |
|---|---|---|---|
| S1 | Tent only: `base_model.forward` replaced (per instance) by an equivalent of RobustBench `WideResNet.forward` that runs the 12 residual blocks through `torch.utils.checkpoint.checkpoint_sequential(segments=8, use_reentrant=False)`; the block list is kept in a closure, so `state_dict()` and `Tent.reset()` are unchanged. | FP32 Tent at batch 200 does not fit in 4 GB (K1 smoke test: out of memory); reducing the batch would change the protocol. | Identity tests: (i) `env/smoke/bellek_duman_ckpt.py`: re-implemented WRN with random weights and random input, batch 16, 3 Tent steps, checkpointing (4 segments) vs none: max output difference 0.0; (ii) `scripts/rakip_ozdeslik.py`: real WRN-28-10 weights, real gaussian_noise-5 batches, batch 32, 5 Tent steps, 8 segments vs none: output and final BN-parameter max difference 0.0 in all 5 steps, under both `cudnn.deterministic=True` and the run setting `cudnn.benchmark=True`. A batch-200 comparison is impossible on this GPU. Only runtime increases. |
| S2 | `cifar10c.evaluate()` loop re-implemented (config via `conf.merge_from_file(cfgs/<method>.yaml)` + `merge_from_list`; same loader, setup and slicing) with per-sample outputs. | Per-sample outputs and val/test errors are not available from `clean_accuracy`. | Source on gaussian_noise-5: 72.32 % = `robustbench.utils.clean_accuracy` 72.32 %. |
| S3 | `--seed s ≥ 1`: within-corruption order `np.random.default_rng([s, official_index]).permutation(10000)`; `--seed 0` = official order (`shuffle=False`). | The official code has no seed effect; independent repetitions need different orders. | Source is order-independent (identical errors for s0 and s1). |
| S4 | `--protokol continual`: `model.reset()` only before the first corruption. | Continual protocol of CoTTA's "TENT-continual". | — |

Software differences to the official README (torch 2.5.1 instead of 1.8.1, RobustBench v1.1 instead of v0.1, pandas
2.2.3, geotorch 0.3.0 installed without dependencies) did not change the anchor values (gaussian_noise-5: Tent 24.83 vs
24.8 in the literature, Source 72.32 vs 72.3). The RobustBench `Standard` checkpoint was fetched with the same Google
Drive id as RobustBench uses, because RobustBench's downloader saved an HTML warning page instead
(`scripts/setup_tent.sh`; SHA-256 `6ed1c75d…3d44`, 291,987,963 bytes).
