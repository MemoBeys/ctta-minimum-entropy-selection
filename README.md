# Sample-level minimum-entropy selection in continual test-time adaptation (BN-norm and continual Tent)

Code, configurations, pre-registration records and reproduction scripts for

> Mehmet YIGIT and Ufuk ASIL. **Gains and Limits of Sample-Level Minimum-Entropy Selection in Continual Test-Time
> Adaptation: BN-norm and Continual Tent.** *Signal, Image and Video Processing*, under review, 2026.
> DOI: `<PAPER_DOI>`

Recorded run outputs (predictions of every run): Zenodo, DOI `<ZENODO_DOI>`. Repository: `<GITHUB_URL>`.

```bibtex
@article{yigit2026minentropy,
  title   = {Gains and Limits of Sample-Level Minimum-Entropy Selection in Continual Test-Time Adaptation:
             {BN}-norm and Continual {Tent}},
  author  = {YIGIT, Mehmet and ASIL, Ufuk},
  journal = {Signal, Image and Video Processing},
  year    = {2026},
  note    = {Under review},
  doi     = {<PAPER_DOI>}
}
```

## Summary

The study measures what a known rule from dynamic classifier selection achieves when it is applied, per test sample,
to the outputs of two off-the-shelf test-time adaptation strategies that share one model: BN-norm (test-batch
batch-normalization statistics) and continual Tent. The rule (record H05) reports Tent-continual's prediction when
its entropy is strictly lower than BN-norm's and BN-norm's prediction otherwise; it uses no labels, source data,
corruption identity or stream position, and it does not feed back into adaptation. On continual CIFAR-10-C
(severity 5, RobustBench WRN-28-10, official Tent code) the rule was fixed after exploration seeds 1–3, validated on
fresh seeds 4–7 and evaluated on a test split opened once. Seven-seed test error is 18.86 %, 1.53 and 0.85
percentage points below BN-norm and Tent-continual; rate-matched random selection is 1.02 pp worse than the rule,
the boundary-aware Tent-reset (18.52 %) remains numerically ahead, part of the gain cannot be separated from the
beginning of the stream, and the selector is worse calibrated than BN-norm. A reversed-order stream decomposes
Tent-continual's loss into position and corruption-type components; three label-free signals and a boundary
detector failed their pre-registered thresholds. A pilot registered after the main protocol (record P01; continual
CIFAR-100-C, severity 5, RobustBench AugMix ResNeXt-29, seeds 1–3) found the limit of the rule: Tent-continual
collapses there (test error 62.92 % versus 35.57 % for BN-norm), and the rule (56.99 %) is 5.93 pp better than
Tent-continual but 21.41 pp worse than BN-norm in all three seeds (pre-registered reading: "partial"). Section
"Known limitations" below lists the scope of these results.

## Repository layout

```
README.md                    this file
LICENSE                      MIT
environment.yml              conda environment for the GPU runs
requirements.txt             pinned GPU environment (+ requirements-nodeps.txt, installed with --no-deps)
requirements-cpu.txt         numpy + scipy: everything the quick reproduction needs
expected_numbers.json        583 numbers typed from the manuscript and supplement (148 of them for the CIFAR-100-C pilot)
analysis/
  stats_audit.py             independent re-computation of all statistics from per-sample predictions
  paper_artifacts.py         all tables + figure-data files + outputs/paper_numbers.json
  p01_cifar100c.py           CIFAR-100-C pilot (Supp. S13, Tables S8–S10), called by paper_artifacts.py
  common.py                  paths, run selection, selector reference implementations (H05, A01a, A01b, position-only)
  paper_pipeline_original/   manuscript-workspace scripts (evidence ledger, LaTeX tables, figure data; provenance)
configs/                     one JSON file per experiment (runs, seeds, arguments, recorded run ids and durations)
figures/paper_figures.tex    the data figures (TikZ/pgfplots code from the manuscript) drawn from outputs/
paper_reference/             the manuscript's own figure-data files and Fig. 1 chart TikZ (reference for the verifier)
preregistration/
  README.md                  English index of all cards, decision rules, outcomes, dates; glossary of internal terms
  cards_original/            the 10 hypothesis cards, the P01 pilot card and its result note, verbatim (Turkish) + SHA-256 list
  queues_original/           run queues and pre-registered expectation files (paths sanitized; original hashes kept)
  test-lock.log              record of the single test-split opening
scripts/
  fetch_recorded_outputs.py  get the Zenodo archive, extract safely, verify MANIFEST.sha256
  download_cifar10c.py       CIFAR-10-C from Zenodo 10.5281/zenodo.2535967 with SHA-256 checks (--labels-only, --verify-only)
  download_cifar100c.py      CIFAR-100-C (pilot) from Zenodo 10.5281/zenodo.3555552, same interface
  verify_paper_numbers.py    compares regenerated numbers and figure data with the paper; exit code 1 on mismatch
  compare_tables_with_paper.py  cell-by-cell comparison of outputs/tables/*.md with the LaTeX tables of the manuscript
  rerun_original_analyses.py re-runs the original offline analysis scripts and diffs them with the archived results
  setup_tent.sh              clones the official Tent code at e9e926a (unmodified) and fetches the model checkpoint
  run_queue.py               runs the GPU rows of a config through the Tent bridge
  maintainer/                how the Zenodo archive was built and sanitized (not needed for reproduction)
workspace/                   original research code in its original layout, byte-identical to the recorded versions
  scripts/rakip_kos.py       Tent run bridge (wrappers around the unmodified official code); rakip_kos_c100.py = pilot bridge
  varyantlar/                H01, H03, H05 (selector), KT01, D01/K5, R01, P01_c100 (pilot gate + test opening) scripts
  data/splits/               val/test splits (2,000/8,000 per corruption; CIFAR-10-C and CIFAR-100-C); *.sha256 of the data
  env/                       original lock file and the 4 GB GPU memory smoke tests
```

Not in this repository: CIFAR-10-C and CIFAR-100-C (download scripts provided), the official Tent code (installed by
`scripts/setup_tent.sh`; it is not copied), the model checkpoint, the recorded run outputs (Zenodo), internal working
notes of the authors.

## Installation

Quick reproduction (CPU only; Python 3.10, tested with 3.10.12 on Linux):

```bash
python3 -m venv .venv-cpu
. .venv-cpu/bin/activate
pip install -r requirements-cpu.txt
```

Full reproduction (CUDA GPU): see "Full reproduction".

## Data

CIFAR-10-C (Hendrycks & Dietterich, CC BY 4.0) comes from its official Zenodo record (DOI 10.5281/zenodo.2535967).
`scripts/download_cifar10c.py` checks the tar against the MD5 published on Zenodo and every extracted file against
`workspace/data/CIFAR-10-C.sha256` (the SHA-256 values of the files used in the study):

```bash
python scripts/download_cifar10c.py                    # full data (2.9 GB) -> $TTA_WS/data/CIFAR-10-C/
python scripts/download_cifar10c.py --labels-only      # only labels.npy (50 kB, HTTP range request into the tar)
python scripts/download_cifar10c.py --verify-only      # check files that are already present
```

Only severity 5 (rows 40000:50000 of each file) is used. The val/test split
(`workspace/data/splits/c10c_s5_seed0.json`, class-balanced, seed 0) is part of the repository.

The CIFAR-100-C pilot (Supp. S13) uses CIFAR-100-C (Hendrycks & Dietterich, CC BY 4.0, Zenodo DOI
10.5281/zenodo.3555552). `scripts/download_cifar100c.py` works like the CIFAR-10-C script (tar MD5
`11f0ed0f…6d3`, file SHA-256 values in `workspace/data/CIFAR-100-C.sha256`); its split
`workspace/data/splits/c100c_s5_seed0.json` (20 val / 80 test images per class, seed 0) is part of the repository:

```bash
python scripts/download_cifar100c.py --labels-only     # only labels.npy (50 kB) -> $TTA_WS/data/CIFAR-100-C/
python scripts/download_cifar100c.py                   # full data (2.9 GB), needed only for the pilot's GPU runs
```

## Quick reproduction (recorded predictions, CPU, about one minute)

Regenerates every table, every figure-data file and every reported statistic of the paper and supplement from the
recorded per-sample predictions, and checks them against the numbers printed in the paper. Download
`ctta-h05-recorded-outputs-v1.tar.gz` (40 MiB) from Zenodo (`<ZENODO_DOI>`), then, from the repository root, with the
virtual environment above activated:

```bash
export TTA_WS="$PWD/recorded"
ARCHIVE=path/to/ctta-h05-recorded-outputs-v1.tar.gz
python scripts/fetch_recorded_outputs.py --archive "$ARCHIVE" --dest "$TTA_WS"
python scripts/download_cifar10c.py --labels-only
python scripts/download_cifar100c.py --labels-only
python analysis/stats_audit.py
python analysis/paper_artifacts.py
python scripts/verify_paper_numbers.py
```

Expected end of the output: `numbers: 583/583 match the paper at printed precision`,
`figure-data files: 8/8 match the manuscript's pgfplots data`, `figure TikZ files: 1/1 byte-identical to the
manuscript's`, `ALL CHECKS PASSED`.
With the manuscript sources at hand, the regenerated tables can also be compared cell by cell with the LaTeX tables
(rows, columns and every printed number; expected end: `tables identical: 12/12`):

```bash
python scripts/compare_tables_with_paper.py --main path/to/main_en.tex --supp path/to/supplementary.tex
```

`stats_audit.py` also prints "uyuşmayan 2": its built-in comparison uses two values of an earlier Turkish draft that
were later corrected in the manuscript (see the header of `analysis/stats_audit.py`); the verifier is the comparison
against the submitted text.

Optional:

```bash
python scripts/rerun_original_analyses.py      # re-run the original offline scripts (H01, H03, H05, KT01, D01, K5 test opening, R01, error breakdown, P01 gate and test opening); diff with the archive
tectonic figures/paper_figures.tex             # draw Fig. 1 (chart panel), Fig. 2, Figs. S1-S4 from outputs/ (needs a TeX engine)
```

The TeX run prints harmless "Missing character ... nullfont" warnings; they come from the manuscript's TikZ code
(the same warnings appear with the manuscript's own data files).

`rerun_original_analyses.py` should end with `ALL ORIGINAL ANALYSIS OUTPUTS REPRODUCED`. Outputs:
`outputs/stats_audit_out.json`, `outputs/paper_numbers.json`, `outputs/tables/*.md` (Tables 1–2, S1–S10), `outputs/figure_data/*.dat`,
`outputs/figure_tex/f0_grafik_A.tex`.

Fig. 1 image strip (optional; needs the full CIFAR-10-C images and Pillow). The twelve example images of Fig. 1 are
drawn from the recorded seed-4 predictions by the manuscript's own scripts, under the sampling rule
`analysis/paper_pipeline_original/figures/gorsel_secim_kurali.md` (written before drawing; fixed draw seed 20261115):

```bash
pip install pillow==12.3.0
python scripts/download_cifar10c.py                                  # full CIFAR-10-C into $TTA_WS/data (2.9 GB)
cp -r workspace/data/splits "$TTA_WS/data/"
export TTA_PAPER_WS="$PWD/outputs/hero"
mkdir -p "$TTA_PAPER_WS/analiz" "$TTA_PAPER_WS/figures/data" "$TTA_PAPER_WS/paper/figures/data"
cp outputs/stats_audit_out.json "$TTA_PAPER_WS/analiz/"
python analysis/paper_pipeline_original/figures/scripts/f0_ornek_cek.py --ws-deney "$TTA_WS"
python analysis/paper_pipeline_original/figures/scripts/f0_hero.py
```

This writes the complete figure body (`$TTA_PAPER_WS/paper/figures/f0_hero_A.tex`, `f0_serit.tex`,
`f0_grafik_A.tex`, `img/*.png`) as used by the manuscript. In our test these files, the sampled examples
(`figures/data/f0_ornekler.json`) and the category rates were byte-identical to the manuscript's, and the twelve
images were pixel-identical. The images are CIFAR-10-C crops and are therefore not distributed here.

## Map: every table and figure → command → output → key numbers

All rows are produced by the quick reproduction (`stats_audit.py` then `paper_artifacts.py`); the verifier checks
the listed numbers and all other numbers of the row (see `expected_numbers.json`, field `where`).

| Paper item | Content | Output file | Key expected numbers |
|---|---|---|---|
| Table 1 (main) | Mean error, continual stream, n = 7 | `outputs/tables/table1_main.md` | test: H05 18.86 ± 0.48; BN-norm 20.39 ± 0.02; Tent-continual 19.71 ± 0.73; Tent-reset 18.52 ± 0.07; position-only 19.29 ± 0.09; sample oracle 14.35 ± 0.15; val corruption-level oracle 19.17 ± 0.31; Source 43.32 |
| Table 2 (main) | Seed-paired differences, CI, d_z, Holm | `outputs/tables/table2_main_and_S5.md` | test H05 − BN-norm −1.53 ± 0.47 [−1.96, −1.10], 7/7, d_z −3.28, p_Holm 5.1e-4; H05 − Tent-continual −0.85 [−1.11, −0.59], p_Holm 6.0e-4; H05 − position-only −0.44 [−0.81, −0.06], p_Holm 0.029; A01a − H05 1.02 [0.84, 1.21]; A01b − H05 −0.07, p_Holm 0.014; fresh seeds 4–7: val −1.53, test −1.68 (4/4) |
| Fig. 1 (main) | Stream examples (top) and seven-seed test error (bottom) | `outputs/figure_data/f0_hero_seed.dat`, `f0_hero_ozet.dat`, `outputs/figure_tex/f0_grafik_A.tex` (bottom panel); image strip: optional commands above | Source 43.32; BN-norm, Tent-continual, H05 per seed with 95 % CI; references 18.52 (Tent-reset), 14.35 (sample oracle); −1.53 / −0.85 pp, 7/7; caption: disagreement 15.1 %, categories (i) 1.96 %, (ii) 4.93 %, (iii) 4.51 %; (iii) corruptions shot, glass, brightness, contrast |
| Fig. 2 (main) | Per-corruption test Δ vs BN-norm | `outputs/figure_data/f1_bozulma_hata.dat` (`test_d_*`) | noise group Tent-continual −3.31 to −7.01; impulse H05 −6.24; glass −3.97, frost −1.34, jpeg −3.11; fog +0.43, brightness +1.21, contrast +0.80 |
| Main text (Sec. 5) | Additional numbers | `outputs/paper_numbers.json` (`TXT.*`) | relative gains 7.5 % / 4.3 %; ECE 17.95 / 17.69 / 13.87; selection rate 73.9 → 91.5 %, ρ = 0.75, 13/14 (p = 0.002); disagreement 16.1 %; reset-protocol rule 19.25 ± 0.04; contributions k 0–2 / 3–14: −0.91 / −0.62 (test) |
| Algorithm S1 (supp) | Online use of H05 | `analysis/common.py::h05_select`; `workspace/varyantlar/H05_ornek_minent/sec_offline.py::sec` | (no numbers) |
| Table S1 (supp) | Experiment log | `outputs/tables/tableS1_experiment_log.md` | 52 valid runs (33 full), 6.08 GPU-h, 4 invalid; per stage 14/15/7/4/12 runs, 0.33/2.56/0.38/0.70/2.11 h |
| Supp. S4 text | Hardware and runtime | `outputs/paper_numbers.json` (`HW.*`) | stream time BN-norm 352.5 s, Tent-continual 829.4 s; peak memory 2.72 / 3.26 GB (seeds 1–3) |
| Table S2 (supp) | Replication, full 10,000 images | `outputs/tables/tableS2_replication.md` | Source 43.52; BN-norm 20.46 ± 0.02 (s0 20.44); Tent-reset 18.60 ± 0.07 (s0 18.59); Tent-continual 20.21 ± 1.00 (19.48 / 19.80 / 21.36; s0 20.46) |
| Fig. S1 (supp) | Seed distribution per method | `outputs/figure_data/f2_seed_noktalar.dat`, `f2_seed_ozet.dat` | 7 methods × 7 seeds, val and test |
| Fig. S2 (supp) | Per-corruption Δ, val and test | `outputs/figure_data/f1_bozulma_hata.dat` | as Fig. 2, plus `val_d_*` columns |
| Fig. S3 (supp) | H05 Tent-selection rate per corruption | `outputs/figure_data/f4_secim_orani.dat` | gaussian 73.9 %, brightness 91.5 %, snow–pixelate 87.6–91.5 % |
| Fig. S4 (supp) | KT01: Tent-continual − BN-norm by position, both orders | `outputs/figure_data/f3_kt01_konum.dat`, `f3_kt01_bag.dat` | gaussian −2.52 (k = 0) / +1.45 (k = 14 reversed); pixelate +1.92 / −3.35; γ = 0.37 [0.25, 0.49], β = 1.83 [1.37, 2.27] |
| Table S3 (supp) | KT01 official vs reversed | `outputs/tables/tableS3_kt01.md` | H05 − BN-norm val −1.04 / −1.25, test −1.34 / −1.40 (3/3); H05 − position-only −0.03 / −0.67 (val); α 0.93, R² 0.80; Kendall W 0.82 / 0.30; Tent-continual < BN-norm 5/15 / 6/15 |
| Table S4 (supp) | Failed signals | `outputs/tables/tableS4_failed_signals.md` | AUROC S1 0.94 (reversed 0.83), S5 0.57, B0 0.28 [0.08, 0.55], Bdeep 0.57; boundaries 12/42, between groups 5/9, FP 0 |
| Table S5 (supp) | Full statistics, both splits | `outputs/tables/table2_main_and_S5.md` | val H05 − BN-norm −1.32 [−1.89, −0.74], p_t 0.0013, p_W 0.016, p_Holm 0.0040; A01b val 6/7 (1 tie), p_W 0.031; both splits as one family: 0.059; Shapiro p = 0.018 |
| Table S6 (supp) | Pre-registered expectations, measured | `outputs/tables/tableS6_preregistered.md` | H05 −1.04, K −0.18, K_s −0.71 / −0.35 / 0.51; KT01 integrity 0.9982 / 0.9989 / 0.9995 (threshold ≥ 0.999), twice-run block 0.9985; D01 −1.53 (4/4), smallest H05 − oracle −0.18; A01a 1.15 (7/7) |
| Table S7 (supp) | Complementary analyses (test) | `outputs/tables/tableS7_complementary.md` | McNemar largest p 4.1e-16 / 4.1e-30 / 5.9e-6; OR_MH 1.45 / 1.76 / 1.12 / 1.13; k/15 12 / 12 / 9 / 6; CI s×c H05 − position-only [−1.29, 0.30] |
| Supp. S13 text, Table S8 (supp) | CIFAR-100-C pilot P01: mean test error, n = 3 | `outputs/tables/tableS8_c100_pilot.md` | reading "partial"; Source 46.64; BN-norm 35.57 (0.04); Tent-continual 62.92 (0.69); Tent-reset 31.55 (0.10); H05 56.99 (0.46); Δ_N +21.41 (+20.93 to +21.89, 3/3 > 0); Δ_T −5.93 (−6.23 to −5.76, 3/3 < 0); H05 selects Tent 81.28 %; disagreement 59.68 %; replication (full stream) 46.44 / 35.42 / 62.75; 17 runs (1 smoke, 6 pre-flight, 10 full), 2,000/8,000 split |
| Table S9 (supp) | Pilot per corruption (test, seeds 1–3) | `outputs/tables/tableS9_c100_per_corruption.md` | Tent-continual below BN-norm only on the noise group; jpeg Tent-continual 93.81, selection 92.5 %; impulse H05 39.97 vs 43.34 / 41.75 (exploratory: H05 below both on the noise group) |
| Table S10 (supp) | Pilot expectations E1–E4 | `outputs/tables/tableS10_c100_preregistered.md` | E1 35.57; 62.92 (met); E2 3/3, +21.41 (met); E3 3/3, −5.93 (met); E4 86.57, 86.28, 86.37 (not met) |
| Abstract, Discussion (main) | Pilot sentences | `outputs/paper_numbers.json` (`P01.*`) | 62.92 / 35.57 / 56.99; 5.93 pp better than Tent-continual, 21.41 pp worse than BN-norm (all three seeds); 81.3 % |

Not regenerated (not computed from runs): literature values and acceptance ranges (fixed before the runs), the
pre-registered thresholds, the daily budget counter in the Table S1 footnote, and the model's parameter count.

Note on rounding: the verifier accepts a printed value when it is a correct rounding of the computed value. The
tables (`outputs/tables/*.md`) use the rule of the manuscript's table builder, Python's float formatting of the computed
value (`f"{x:.2f}"`). Two values are exact decimal ties: in Table S3 (test, official order) H05 − position-only is
exactly −11/40 = −0.275 pp (float −0.27499999…, printed −0.27), and the Spearman correlation over the 15 corruption
means in Supp. S9 is exactly 0.925 (float 0.92499999…; printed 0.93 in the text).

## Full reproduction (GPU)

Hardware used: one NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, 3.68 GB usable), 7 GB RAM, Linux, driver 580.178.04,
CUDA 12.4 wheels, PyTorch 2.5.1. Steps:

```bash
conda env create -f environment.yml && conda activate ctta-h05      # or: python3.10 -m venv + pip install -r requirements.txt
pip install --no-deps -r requirements-nodeps.txt
bash scripts/setup_tent.sh                                            # official Tent @ e9e926a + checkpoint (SHA-256 checked)
python scripts/download_cifar10c.py --dest workspace/data            # 2.9 GB, MD5 + SHA-256 checked
python scripts/run_queue.py configs/01_baseline_replication.json --stage 3
python scripts/run_queue.py configs/03_round1_H03_bn_shift.json --stage 3
python scripts/run_queue.py configs/05_round2_KT01_reversed_order.json --stage 3
python scripts/run_queue.py configs/06_D01_H05_validation_seeds4-7.json
python scripts/run_queue.py configs/07_D01b_tent_reset_seeds4-7.json
```

New runs are written to `workspace/runs/`. Then run the offline analyses inside `workspace/` (order: H01, H05, H03,
KT01, D01 `val`, D01 `test --kilit-ac`, R01; the commands are in `configs/0*_offline.json`), and
`python analysis/stats_audit.py --ws workspace` followed by `python analysis/paper_artifacts.py --ws workspace`.
Note that some original scripts default to the recorded run identifiers (see `workspace/README.md`).

CIFAR-100-C pilot (P01): with the full CIFAR-100-C data (`python scripts/download_cifar100c.py --dest workspace/data`),

```bash
python scripts/run_queue.py configs/12_P01_cifar100c_pilot.json --stage 3     # bridge workspace/scripts/rakip_kos_c100.py
```

then, inside `workspace/`, `python varyantlar/P01_c100/p01_analiz.py kapi` (replication gate) and
`python varyantlar/P01_c100/p01_analiz.py test --kilit-ac` (single test opening); `analysis/paper_artifacts.py`
recomputes Tables S8–S10. The RobustBench `Hendrycks2020AugMix_ResNeXt` checkpoint is downloaded by RobustBench on the
first run (SHA-256 `ce86bde2…3d78`, checked by `scripts/setup_tent.sh` when present; recorded in every `metrics.json`).
Tent runs use gradient checkpointing over the 9 ResNeXt blocks (identity test: `workspace/scripts/rakip_ozdeslik_c100.py`,
maximum difference 0.0). Peak memory 1.75 GB (BN-norm), 2.84 GB (Tent).

GPU time, from the wall-clock durations of the recorded runs (`.done` stamps):

| Config | Full runs (stage 3) | Recorded GPU time |
|---|---|---|
| `01_baseline_replication` | 15 (Source, BN-norm, Tent-reset, Tent-continual × seeds 1–3; 3 official-order runs) | 2.56 h |
| `03_round1_H03_bn_shift` | 3 | 0.28 h |
| `05_round2_KT01_reversed_order` | 3 | 0.65 h |
| `06_D01_H05_validation_seeds4-7` | 8 | 1.23 h |
| `07_D01b_tent_reset_seeds4-7` | 4 | 0.88 h |
| **All full runs** | **33** | **5.61 h** |
| incl. smoke and pre-flight runs (`00`, stages 1–2) | 52 valid runs | 6.08 h |
| `12_P01_cifar100c_pilot` (separate pilot, Supp. S13) | 10 (Source s1; BN-norm, Tent-continual, Tent-reset × seeds 1–3); 17 runs incl. smoke/pre-flight | 0.94 h (1.02 h incl. smoke/pre-flight) |

Per run (15 corruptions × 10,000 images): Source and BN-norm 5.3–6.4 min, Tent-reset and Tent-continual 13.0–15.9
min on this GPU (pilot: Source and BN-norm 2.3–2.6 min, Tent 7.7–7.8 min). The paper needs only the stage-3 runs;
the smoke/pre-flight runs were setup checks.

**Gradient checkpointing.** Tent in FP32 at the official batch size of 200 does not fit into 4 GB (memory smoke test:
out of memory), and reducing the batch would change the protocol. The bridge therefore runs Tent's forward pass with
`torch.utils.checkpoint.checkpoint_sequential` over the 12 residual blocks (8 segments, `use_reentrant=False`);
BN-norm and Source runs do not use it. Checkpointing recomputes activations and does not change the arithmetic: on a
re-implemented WRN with random weights (batch 16, 3 Tent steps, 4 segments) and with the real WRN-28-10 weights on real
gaussian_noise-5 batches (batch 32, 5 Tent steps, 8 segments, both `cudnn.deterministic` and the run setting
`cudnn.benchmark`) the outputs and BN parameters with and without checkpointing were identical (maximum absolute
difference 0). A comparison at batch 200 is not possible on this GPU. On a GPU with more memory, checkpointing can be
switched off with `--ckpt-seg 0`; the results should be the same up to the nondeterminism described below. Peak
memory: 2.72 GB (BN-norm), 3.26 GB (Tent-continual).

## Seeds and nondeterminism

- A seed is the within-corruption order of the 10,000 images: seed 0 is the official fixed order of the Tent code,
  seed s ≥ 1 uses `np.random.default_rng([s, official_corruption_index]).permutation(10000)`, identical for all methods,
  so all comparisons are paired. Seeds 1–3: exploration; seeds 4–7: fresh seeds of the pre-registered validation (D01).
  Torch/NumPy/Python RNGs are seeded with the official `RNG_SEED = 1`.
- The official configuration sets `cudnn.benchmark = True`; it was kept. Kernel selection can differ between
  processes, which causes small floating-point differences: BN-norm run with the reset and with the continual protocol
  (which must be identical, BN-norm being stateless) differed in 1 of 20,000 predictions. A GPU re-run is therefore
  expected to reproduce the errors closely but not bit-for-bit.
- KT01 (reversed order) had a pre-registered integrity check: prediction agreement with Tent-reset on the first
  corruption of the reversed stream ≥ 0.999. The measured agreements were 0.9982, 0.9989 and 0.9995 (seeds 1–3), i.e.
  below the threshold in two seeds, with validation-error differences of −0.05, +0.05 and 0.00 pp. The same block run
  twice with identical settings (smoke run and full run, seed 1) agreed at 0.9985. The runs were counted as valid and
  the deviation is reported in the paper (Supp. S11, Table S6).
- Everything downstream of the recorded predictions is deterministic: `stats_audit.py` uses fixed bootstrap seeds
  (20,000 replicates), A01a uses one fixed draw per (seed, corruption), and re-running the original offline scripts
  reproduces the archived result files to within 1e-9.

## Pre-registration

Each hypothesis card was written, with its expected effect and decision thresholds, before the corresponding runs;
the H05 card was written after the labeled error analysis of the seed 1–3 validation runs (so seeds 1–3 are
exploration data), and the rule was then frozen before seeds 4–7 and before the single opening of the test split
(recorded in `preregistration/test-lock.log`; the evaluation script is byte-identical to
`workspace/varyantlar/D01_dogrulama/analiz.py`). The original cards are kept verbatim in Turkish; the internal
terminology (K1–K5, tur, kart, TUT/ÖLDÜR, D01, A01a/b, KT01, test kilidi, …) is explained in English in
`preregistration/README.md`, together with an index of every card (hypothesis, decision rule and thresholds, runs,
outcome, dates) and the limits of the timing evidence.

## Known limitations (from the paper)

- *Scope.* One dataset (CIFAR-10-C) at severity 5, one BN-based model (WRN-28-10), a Tent-only pool, and a single
  alternative order. Complementarity may differ with more classes, lower severities, or architectures without BN;
  stronger continual methods (EATA, CoTTA), a competitor reset with a sample-equivalent period, and source-calibrated
  signals were not tested.
- *Selection versus fusion.* Logged outputs contain only predictions, entropy, and MSP, so softmax averaging or
  confidence-weighted fusion would need a rerun storing probability vectors; selection was thus not separated from
  other uses of the second model's output (confined to the 16.1 % disagreement samples).
- *Unit of inference.* Seeds are within-corruption sample permutations of the same model and the same 15 corruptions
  (BN-norm seed std 0.06 pp on val, 0.02 pp on test); the p values and CIs cover only sample-order variance (n = 7;
  n = 3 in the reversed stream), that is, the mean over these 15 corruptions. Image-level McNemar tests (post hoc,
  complementary) support H05–BN-norm in all seven seeds (largest p = 4.1e-16) but are descriptive, because samples are
  dependent within a batch.
- *Exploration and splits.* Seeds 1–3 provide exploratory baselines, whereas confirmatory validation primarily relies on
  the strictly held-out fresh seeds 4–7 evaluated across the stream partitions.
- *Deviations* (Supp. S11). The H05–BN-norm difference exceeded the pre-registered expectation threshold without
  crossing a labeled ceiling; β and the reversed-order Kendall W exhibited moderate divergence; the reversed-stream
  evaluations exhibited minor numerical variations consistent with hardware-level cuDNN nondeterminism; hardware
  profiling under concurrent backbones remains an avenue for future engineering optimization.
- *CIFAR-100-C pilot* (Supp. S13). Registered after the main protocol, with one model, three seeds, and one order; its
  results are descriptive (n = 3, no p values). It shows that the gain does not carry over when one member collapses,
  but not where the boundary between complementary and collapsing regimes lies (e.g., at lower severities or with
  stabilized members such as EATA).
- In addition (paper, Sec. 3.2, Supp. S1 and S11): the selector was evaluated offline on separately recorded BN-norm and
  Tent-continual runs; equivalence with an online two-model run holds by design but was not tested experimentally, and
  the runtime and memory of a combined implementation were not measured.

## License

The code in this repository is released under the MIT License (see `LICENSE`). CIFAR-10-C and CIFAR-100-C are distributed by their authors under CC BY 4.0 and are not included. The official Tent code is not
included (it is cloned from its repository under its own license). The Zenodo archive of recorded outputs is released
under the Creative Commons Attribution 4.0 International license (CC BY 4.0).

## Citation

Please cite the paper (BibTeX above) and, when using the recorded outputs, the Zenodo record (`<ZENODO_DOI>`).

## Contact

Corresponding author: Mehmet YIGIT, Ostim Technical University (`<CONTACT_EMAIL>`).
