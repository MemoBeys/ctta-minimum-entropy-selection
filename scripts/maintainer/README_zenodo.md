# Recorded run outputs: minimum-entropy selection in continual TTA (CIFAR-10-C, CIFAR-100-C pilot)

Recorded outputs of every GPU run behind the paper

> Mehmet YIGIT and Ufuk ASIL, *Gains and Limits of Sample-Level Minimum-Entropy Selection in Continual Test-Time
> Adaptation: BN-norm and Continual Tent*. Under review at Signal, Image and Video Processing.

- Code, documentation and reproduction instructions: `https://github.com/MemoBeys/ctta-minimum-entropy-selection`
- This archive: https://doi.org/10.5281/zenodo.24655128

All tables and figure data of the paper can be regenerated from this archive on a CPU in a few minutes. The only
other inputs are the CIFAR-10-C label file and, for the CIFAR-100-C pilot (record P01; Supplementary Section S13,
Tables S8–S10), the CIFAR-100-C label file; the code repository fetches both from the official records (Hendrycks &
Dietterich, Zenodo, DOI 10.5281/zenodo.2535967 and 10.5281/zenodo.3555552) and checks them by SHA-256. **This
archive contains no CIFAR-10-C or CIFAR-100-C images or labels.**

## Contents (`ctta-h05-recorded-outputs-v1/`)

| Path | What |
|---|---|
| `runs/<run_id>/preds_<corruption>.npy` | 719 files (556 CIFAR-10-C, 163 CIFAR-100-C pilot). One NumPy structured array per run and corruption, 10,000 rows in the original CIFAR-10-C (or, for `c100_*` runs, CIFAR-100-C) image order (severity-5 rows 40000:50000): `pred` (uint8, predicted class), `maxp` (float16, maximum softmax probability), `ent` (float16, prediction entropy, natural log), `sira` (uint16, position of the image in the stream; 65535 = not in the stream for short smoke runs). |
| `runs/<run_id>/metrics.json` | Errors on the full stream (`rep_*`, 10,000 images) and on the validation split (`val_*`, 2,000 images) per corruption, runtime, peak GPU memory, protocol, seed, commits. Byte-identical to the original. |
| `runs/<run_id>/test_kilitli.json` | Test-split errors (8,000 images). "kilitli" = locked: written at run time but not read before the single test opening (see below). Byte-identical. |
| `runs/<run_id>/bnstat_*.npy`, `bnstat_meta.json` | Round-1 (H03) runs only: per-batch BN-input shift (symmetric KL to the source statistics) for 25 BN layers. |
| `runs/<run_id>/progress.json`, `.done` | Last progress record; completion stamp (`rc` = exit code, `sure_sn` = wall-clock seconds). Byte-identical. |
| `runs/<run_id>/config.json`, `stdout.log` | Run configuration (variant `varyant`, `seed`, queue `kuyruk`, stage `asama` 1 = smoke / 2 = pre-flight / 3 = full, command) and console log. **Sanitized** (see below). |
| `runs/<run_id>/GECERSIZ.md` | "Invalid" marker, kept verbatim (Turkish). The 4 marked runs (two interrupted by system shutdowns; two slowed down by battery power throttling, of which one hit the queue time limit and one was stopped) are excluded from every computation; their partial outputs are kept for transparency. |
| `runs/kuyruklar/` | Queue launch (`*.baslat.json`, sanitized) and completion (`*.KUYRUK.done`) records. |
| `sonuclar/*.json`, `sonuclar/*.csv` | Result files written by the original offline analysis scripts (H01, H03, H05, KT01, D01/K5, R01, error breakdown, replication provenance, leaderboard; CIFAR-100-C pilot: `P01-kapi.json` replication gate, `P01-test.json`/`P01-test.csv`). `sonuclar/K5-test.json` is the output of the single test opening of the main study, `sonuclar/P01-test.json` that of the pilot. |
| `recorded_analysis/stats_audit_out.json` | Recorded output of the independent statistics audit (`analysis/stats_audit.py` in the code repository). |
| `SANITIZATION.json` | Per-file record of every substitution (see below). |
| `MANIFEST.sha256` | SHA-256 of every file in this directory (`sha256sum -c MANIFEST.sha256`). |

Run identifiers are `<YYYYMMDD-HHMMSS>_<variant>_s<seed>`; variants: `norm` = BN-norm, `tent` = Tent-reset (official
protocol), `tent_cont` = Tent-continual, `source` = no adaptation, `*_resmi` = official fixed order (seed 0),
`KT01_tentcont_ters` = Tent-continual on the reversed corruption order, `H03_norm_bnlog` = BN-norm with BN-shift
logging, `c100_*` = CIFAR-100-C pilot P01 (RobustBench `Hendrycks2020AugMix_ResNeXt`; `c100_tent_reset` = Tent-reset at
corruption boundaries, `c100_tent_cont` = Tent-continual), `*duman*` / `*onucus*` = smoke / pre-flight runs. The code repository's `configs/` lists every run.

## Sanitization (performed before archiving)

Only plain-text files that contained machine-specific strings were changed, by literal substitution:
the absolute path of the experiment workspace became `<WS_D>`, the absolute path of the manuscript workspace
`<WS_M>`, the home directory `<HOME>`, and the machine host name `<HOST>`. No number, prediction or other byte was
altered. The changed files are `runs/*/config.json`, `runs/*/stdout.log`, `runs/kuyruklar/*.baslat.json`,
`sonuclar/{D01-val.json, D01-val.kapanis.json, K5-test.json, leaderboard.csv}` and
`recorded_analysis/stats_audit_out.json`; `SANITIZATION.json` lists, for each, the number of substitutions and the
SHA-256 of the original and of the sanitized file. All `preds_*.npy`, `bnstat_*.npy`, `metrics.json`,
`test_kilitli.json`, `progress.json` and `.done` files are byte-identical to the originals.

Consequence for the test-lock record: the code repository's `preregistration/test-lock.log` gives the SHA-256 of
`sonuclar/K5-test.json` at the moment of the single test opening (`fb77022e…f52c`). That value is the
`original_sha256` of `sonuclar/K5-test.json` in `SANITIZATION.json`; the archived (sanitized) copy has a different
hash because its absolute run paths were replaced. The code repository's `scripts/rerun_original_analyses.py`
re-executes the test evaluation from the recorded predictions and reproduces every number in `K5-test.json`.
The pilot's test opening (`P01-test.json`, SHA-256 `28e6ae21…f814`, recorded in `preregistration/test-lock.log`)
contains no path and is archived byte-identical.

Files not archived: process files (`.heartbeat`, `.pid`), internal working notes, and the CIFAR-10-C and CIFAR-100-C data.

## Integrity and reproduction

```bash
sha256sum -c MANIFEST.sha256        # every line must report OK
```
then follow "Quick reproduction" in the code repository README (`https://github.com/MemoBeys/ctta-minimum-entropy-selection`).

## License

Creative Commons Attribution 4.0 International (CC BY 4.0). The predictions are derived from CIFAR-10-C and CIFAR-100-C
(CC BY 4.0, Hendrycks & Dietterich 2019) and the RobustBench `Standard` WRN-28-10 and `Hendrycks2020AugMix_ResNeXt`
models.
