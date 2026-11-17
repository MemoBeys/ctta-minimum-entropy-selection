# Pre-registration records

Every hypothesis of the study was written down as a "card" (Turkish *kart*) with its expected effect and its decision
thresholds before the corresponding runs or analyses. This folder keeps those records **verbatim, in the original
Turkish**; they are not translated or edited so that they remain the exact documents that were used. This README is an
English index and glossary. The paper summarizes the records in Supplementary Sections S3 and S11 (Tables S4 and S6) and, for the CIFAR-100-C pilot P01, in Section S13 (Table S10).

| Path | Content |
|---|---|
| `cards_original/*.md` | The 10 hypothesis cards of the main study, the card of the CIFAR-100-C pilot (`P01-cifar100c-pilot.md`) and its result note written after the pilot's test opening (`P01-sonuc.md`), byte-identical to the originals (`cards_original.sha256`). |
| `queues_original/*.jsonl` | Run queues: one JSON line per GPU run (variant, seed, stage, time limit, command). |
| `queues_original/*.beklenti.json` | Expectation files (*beklenti* = expectation): pre-registered acceptance ranges that the queue runner checked automatically per stage. |
| `queues_original/SANITIZATION.json` | Original SHA-256 and modification time of every queue/expectation file; the only change is that the absolute workspace path inside commands was replaced by `<WS_D>`. |
| `test-lock.log` | Test-lock record (*test kilidi*): the single opening of the test split, with the SHA-256 of the evaluation script and of its output. Verbatim (it contains no machine paths). |

`scripts/rerun_original_analyses.py` copies `cards_original/` into its scratch workspace because the H05 analysis
script records the SHA-256 of the card it implements; the archived `sonuclar/H05-sonuc.json` contains
`kart_dosyasi_sha256 = 313783ba…`, which equals the SHA-256 of `cards_original/H05.md`.

## Timing evidence (read this before relying on file dates)

Each card header states the date it was written ("Ön-kayıt tarihi"). File modification times (mtime, Europe/Istanbul
time, from the original workspace) are given below as recorded; git does not preserve them. For the round-1 cards
(H01–H04) the mtime is *later* than the corresponding analysis because the status lines of the cards were edited
after approval and the round-plan file was rewritten; as stated in the paper (Supp. S3), the pre-run evidence for the
first round therefore rests on the queue expectation files (e.g. `tur1-H03.beklenti.json`, mtime 2026-10-05 19:01,
before the first H03 run at 19:07). The H05 card was written **after** the labeled error analysis of the seed 1–3
validation runs, so seeds 1–3 are exploration data for H05; the rule was frozen before the fresh seeds 4–7 (D01) were
run and before the test split was opened.

## Index

| Card (file) | Question / hypothesis | Pre-registered decision rule and thresholds | Runs / inputs | Outcome | Written (header; file mtime) | Runs / analysis |
|---|---|---|---|---|---|---|
| **H01** (`H01.md`) | Do batch-level label-free signals (S1 = mean BN-norm entropy, …, S5 = uniformity of the prediction marginal) separate corruptions on which Tent-continual beats BN-norm (target T2)? Measurement, no GPU. | Signal "present" if pooled AUROC_T2 ≥ 0.75 and AUROC_T2 (positions 3–14) ≥ 0.65 and ≥ 0.70 in 3/3 seeds. If S5 is not present, H02 is closed unrun. | Recorded BN-norm and Tent-continual runs, seeds 1–3 (config `02_round1_H01_signals_offline`). | S1 0.94 (passes; would need a labeled threshold to act as a selector → REVIEW, closed); S5 0.57 (fails) → H02 closed. | 2026-10-04; 2026-10-05 19:06 | analysis 2026-10-05 19:04 |
| **H02** (`H02.md`) | Parameter-free selector: per batch, report the strategy with the more uniform prediction marginal. | KILL if mean Δ > −0.15 pp or ≥ 2/3 seeds Δ > 0; KEEP if mean Δ ≤ −0.30, 3/3 seeds Δ < 0 and no late-stream loss (> +0.10). Prerequisite: S5 present (H01). | — | **KILL** (not run; S5 gate failed). | 2026-10-04; 2026-10-05 19:06 | not run |
| **H03** (`H03.md`) | (A) Is the BN-input shift from the source statistics (layer 0 "B0", deep layers "Bdeep") a selector signal? (B) How accurate is label-free corruption-boundary detection with the z-score rule of Niloy et al. (lag 10, threshold 15, influence 0.1) on the layer-0 shift series? | (A) same "present" rule as H01. (B) gate for H04: between-group recall ≥ 7/9 and total recall ≥ 21/42 and false positives ≤ 15 per stream and median delay ≤ 3 batches. | BN-norm with `--bn-log`, seeds 1–3 (GPU, config `03_round1_H03_bn_shift`; 3 valid full runs, 3 invalid). | (A) B0 AUROC 0.28, Bdeep (k 3–14) 0.57 → **NONE**; (B) 12/42, between groups 5/9, FP 0 → **FAILED**, H04 closed. | 2026-10-04; 2026-10-05 22:45 | runs 2026-10-05 19:07–22:36; analysis 22:43 |
| **H04** (`H04.md`) | Continual Tent with a reset at each detected shift (H03 detector). | KILL if mean Δn > −0.15 or mean Δt > −0.30 or ≥ 2/3 seeds Δn > 0; KEEP if mean Δn ≤ −0.30, 3/3 seeds Δn < 0 and mean Δt ≤ −0.50 (Δn, Δt: versus BN-norm, Tent-continual). Prerequisite: H03-B gate. | — | **KILL** (not run; H03-B gate failed). | 2026-10-04; 2026-10-05 22:56 | not run |
| **H03c** (`H03c.md`) | Detector threshold calibrated to a false-alarm rate on clean (source) CIFAR-10 streams. | KILL if the calibrated threshold e* > 15; gate for H04b as in H03-B. | — | **Out of scope** (needs source data; the source-free constraint was kept). Not run. | 2026-10-05; 2026-10-05 23:08 | not run |
| **H04b** (`H04b.md`) | Reset with the H03c detector, with a rate-matched random-reset control. | KILL/KEEP as H04 plus Δr (versus random resets) ≤ −0.30 for KEEP and > −0.10 for KILL. Prerequisite: H03c gate. | — | **KILL** (not run; prerequisite not met). | 2026-10-05; 2026-10-05 23:09 | not run |
| **H05** (`H05.md`) | **The evaluated selector.** Per sample, report Tent-continual iff its entropy is strictly lower than BN-norm's (ties → BN-norm); no parameters, labels, corruption identity or position. Evaluated offline on seeds 1–3 (val). | KILL if mean Δ > −0.15 pp or ≥ 2/3 seeds Δ > 0; **KEEP if mean Δ ≤ −0.30 and 3/3 seeds Δ < 0 and mean K ≤ +0.10** (K = contribution of positions 3–14); otherwise REVIEW. Expected Δ ∈ [−1.00, +0.30]; "implausibly good" if Δ < −1.27 (→ REVIEW/red-flag checks). "Position-dissociated gain" label only if K_s ≤ −0.10 in 3/3 seeds. KT01 add-on: if mean Δ > 0 on the reversed stream, KEEP → REVIEW. | Recorded runs, seeds 1–3 (config `04_round2_H05_selector_offline`). | **KEEP**: Δ = −1.04 (3/3), K = −0.18; Δ outside the expected range (better); label not assigned (K_s −0.71 / −0.35 / +0.51); KEEP retained on the reversed stream (−1.25, 3/3). | 2026-10-05; 2026-10-05 23:06 | analysis 2026-10-05 23:21 |
| **KT01** (`KT01.md`) | Reversed corruption order: does Tent-continual's gain/loss come from stream position or corruption type? Control/measurement. | Ranges: Tent-continual reversed val ∈ [19.80, 21.80]; γ (position) ∈ [0.10, 0.40]; β (type) ∈ [0.50, 1.50]; 4–7 corruptions with Tent-continual < BN-norm; AUROC S1 ∈ [0.50, 0.90]; position-only Δ_n ∈ [−0.50, 0.00]; oracle Δ_n ∈ [−1.20, −0.30]; position-independent share ∈ [0, 0.90]; H1a ρ ≥ 0.40; Kendall W ≥ 0.60. Integrity: agreement with Tent-reset on the first reversed corruption ≥ 0.999. | Tent-continual reversed, seeds 1–3 (GPU, config `05_round2_KT01_reversed_order`). | γ 0.37 and ρ 0.86 inside; β 1.83 and W 0.30 outside; integrity 0.9982 / 0.9989 / 0.9995 below 0.999 — runs counted as valid (blocks run twice with identical settings agree at 0.9985; attributed to cuDNN nondeterminism). | 2026-10-05; 2026-10-05 23:10 | runs 2026-10-05 23:15–23:57 |
| **D01** (`D01-H05-dogrulama.md`) | Independent validation of the frozen H05 rule on fresh seeds 4–7. | **VALIDATED: mean Δ ≤ −0.30 and 4/4 seeds Δ < 0**; NOT VALIDATED: mean Δ > −0.15 or ≥ 2/4 seeds Δ > 0; otherwise PARTIAL. Secondary (n = 7): paired t and Wilcoxon tests. Red flag: H05 < corruption-level oracle − 0.3 or Δ_s < −2.5 in any seed. Test split stays locked. | BN-norm and Tent-continual seeds 4–7; Tent-reset seeds 4–7 (D01b) (configs `06_…`, `07_…`). | **VALIDATED**: Δ = −1.53 pp (4/4); no red flag (smallest H05 − within-seed oracle −0.18). | 2026-10-07; 2026-10-07 18:39:54 | runs 2026-10-07 18:39:58–20:46 |
| **A01** (`A01-H05-ablasyon.md`) | Ablations of H05: A01a rate-matched random selection (information control), A01b maximum-softmax-probability selection, A01c fixed controls (position-only, oracles). | A01a: "entropy ranking necessary" if mean(A01a − H05) ≥ 0.30 pp and ≥ 6/7 seeds positive; otherwise "gain comes from the selection rate". A01b: reported only, cannot replace H05. Evaluated on val (after D01) and on test at the same single opening. | Seeds 1–7 (config `08_A01_ablations_offline`). | A01a: 1.15 pp (val), 1.02 pp (test), 7/7 → **entropy ranking necessary**. A01b: −0.07 pp (reported). | 2026-10-07 18:50; 2026-10-07 18:50 | val 2026-10-07 19:54; test 20:47 |
| **P01** (`P01-cifar100c-pilot.md`; result `P01-sonuc.md`) | CIFAR-100-C pilot: does H05 beat both BN-norm and Tent-continual with 100 classes and another BN model (RobustBench `Hendrycks2020AugMix_ResNeXt`, the CIFAR-100-C model of CoTTA)? Severity 5, continual stream, seeds 1–3; registered after the main protocol and before peer review; descriptive (n = 3, no p values). | Reading rule on test: "generalizes" if Δ_N < 0 and Δ_T < 0 in 3/3 seeds; "partial" if only one holds in 3/3 seeds; otherwise "does not generalize". Expectations E1 (BN-norm ∈ [33, 38], Tent-continual ≥ 45), E2 (Δ_N > 0 in 3/3, mean ∈ [+5, +25]), E3 (Δ_T < 0 in 3/3), E4 (Tent selection rate > 90 % in the last five corruptions, pooled). Replication gate before the test opening. | Source, BN-norm, Tent-continual, Tent-reset (GPU, config `12_P01_cifar100c_pilot`; 17 runs, all rc = 0). | **Partial**: Δ_N = +21.41 pp (3/3 positive), Δ_T = −5.93 pp (3/3 negative); E1–E3 met, E4 not met (86.57 / 86.28 / 86.37 %). | card committed 2026-11-15 16:53 (before the data download) | runs 2026-11-15 22:13–23:15; test opening 23:15:57 |

Test opening (K5): `test-lock.log` records that the test split was opened once, on 2026-10-07T20:47:18+03:00, with
`varyantlar/D01_dogrulama/analiz.py` (SHA-256 `2ba22429…`, byte-identical to `workspace/varyantlar/D01_dogrulama/analiz.py`
in this repository), writing `sonuclar/K5-test.json` (SHA-256 `fb77022e…` before archiving; see the Zenodo
README for why the archived copy has a different hash). Analyses added after the opening (R01, the statistics audit,
the complementary analyses of Supp. S12) are non-pre-registered and are labeled so in the paper.

Pilot test opening (P01): `test-lock.log` records a second, separate opening on 2026-11-15T23:15:57+03:00 for the
CIFAR-100-C pilot only, with `varyantlar/P01_c100/p01_analiz.py` (SHA-256 `5985df7e…aef7`, byte-identical to
`workspace/varyantlar/P01_c100/p01_analiz.py`), writing `sonuclar/P01-test.json` (SHA-256 `28e6ae21…f814`; archived
unchanged). The pilot's runs, data and split are disjoint from the main study; nothing of the main study was
changed or re-opened. Analyses of the pilot that are not in its card are labeled exploratory in the paper.

## Glossary of internal terms

| Term | Meaning |
|---|---|
| kart (card) | A pre-registration record for one hypothesis (`cards_original/`). |
| H01–H05, H03c, H04b | Hypothesis cards (H05 = the minimum-entropy selector). "c"/"b" = follow-up cards. |
| A01, A01a, A01b, A01c | Ablation card of H05: rate-matched random selection (a), max-probability selection (b), fixed controls (c). |
| D01, D01b | Independent validation of H05 on fresh seeds 4–7; D01b adds Tent-reset runs on seeds 4–7. |
| KT01 (K-TERS) | Control with the reversed corruption order (*ters* = reversed). |
| P01 | CIFAR-100-C pilot, registered after the main protocol and before peer review (Supp. S13). *sonuç* = result; *kısmi* = partial (reading rule); *genelleşir / genelleşmez* = generalizes / does not generalize. Run variants `c100_*`; *ac_kos* = mains-power guard used to launch the pilot runs. |
| R01 | Non-pre-registered val-only analyses added after the test opening, during an internal review round (*hakem* = reviewer). |
| K1 … K5 | Workflow stages: K1 environment and budget, K2 data, K3 baseline setup and replication, K3.5 error analysis, K4 hypothesis rounds (K4a writing cards, K4b running them), K5 single test opening and final decision. (In the paper's problem definition K1–K3 instead denote the label-free, source-free and oracle-free constraints; Supp. "Reading guide".) |
| tur (round) | One batch of cards run together (round 1: H01–H04; round 2: H05, KT01, H03c, H04b). |
| aşama (stage) | Queue stage of a run: 1 = smoke (*duman*), 2 = pre-flight (*ön-uçuş*, first three corruptions), 3 = full. |
| TUT / ÖLDÜR / İNCELE | KEEP / KILL / REVIEW: the pre-registered decisions of a card. DOĞRULANDI / DOĞRULANMADI / KISMEN = VALIDATED / NOT VALIDATED / PARTIAL (D01). YOK = NONE (signal absent). |
| kapı (gate) | A pre-registered threshold that decides whether a follow-up card may run. |
| test kilidi (test lock) | The rule that test-split errors are written to `test_kilitli.json` at run time but read only once, at K5; `test-lock.log` records that opening. |
| beklenti (expectation) | Pre-registered acceptance ranges checked by the queue runner (`*.beklenti.json`). |
| kuyruk (queue) | A run queue (`*.jsonl`). |
| GEÇERSİZ (invalid) | Marker file `GECERSIZ.md` of an excluded run (system shutdown or battery throttling). |
| norm, tent, tent_cont, source | BN-norm, Tent-reset (official protocol), Tent-continual, no adaptation. `*_resmi` = official fixed order (seed 0). |
| resmî / ters | official / reversed corruption order. |
| val / test / rep | 2,000-image validation split / 8,000-image test split / full 10,000-image stream (replication) per corruption. |
| konum-yalnız (position-only) | Control that reports Tent-continual for the first three corruptions and BN-norm afterwards. |
| bozulma-oracle / örnek-oracle | Corruption-level oracle / sample-level oracle (labeled bounds). |
| K, K_s | Contribution of stream positions 3–14 to Δ(H05 − BN-norm), mean / per seed. |
| şef ("chief") | Role label of the experiment-orchestration step in the authors' workflow, which was supported by LLM-based tools (see the paper's statement on AI tools); decisions marked *kullanıcı kararı* ("user decision") were taken by the authors. |
