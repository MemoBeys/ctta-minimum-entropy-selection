#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""paper_artifacts.py -- build every table and every figure-data file of the paper from the recorded outputs.

No GPU. Inputs (read-only):
  * <TTA_WS>/runs/*/{preds_<c>.npy, metrics.json, config.json, .done, GECERSIZ.md}   (recorded predictions)
  * CIFAR-10-C labels (labels.npy, rows 40000:50000) and the val/test split
  * outputs/stats_audit_out.json, written by analysis/stats_audit.py (run that first)
  * CIFAR-100-C labels (pilot P01; scripts/download_cifar100c.py --labels-only) and workspace/data/splits/c100c_s5_seed0.json
  * <TTA_WS>/sonuclar/{KT01-ozet.json, H03-ozet.json, H05-sonuc.json}: outputs of the original offline analysis
    scripts (workspace/varyantlar/...), used for Kendall's W, the reversed-stream AUROC of signal S1, the boundary-
    detection counts and the float16 sensitivity. scripts/rerun_original_analyses.sh regenerates these files from the
    recorded runs and checks them against the archived copies.

Outputs (default <repo>/outputs, override with --out-dir):
  tables/*.md                       Markdown versions of Tables 1-2 (main) and S1-S10 (supplement; S8-S10 = CIFAR-100-C
                                    pilot, computed by analysis/p01_cifar100c.py)
  figure_data/*.dat                 pgfplots data files with the same names/columns as the manuscript sources
                                    (Fig. 1 chart: f0_hero_*.dat; Figs. 2, S1-S4: f1-f4_*.dat)
  figure_tex/f0_grafik_A.tex        TikZ of the Fig. 1 chart (same code as the manuscript's f0_hero.py);
                                    f0_grafik_A_render.tex is the same with the data path used by figures/paper_figures.tex
  paper_numbers.json                flat {key: value} map at full precision, consumed by scripts/verify_paper_numbers.py

Usage:  python analysis/paper_artifacts.py [--ws DIR] [--audit FILE] [--out-dir DIR]
"""
import argparse
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

from common import (CORRUPTIONS, MAIN_QUEUES, REPO, REVERSED, SHORT, a01a_select, a01b_select, all_runs,
                    h05_select, load_labels, load_masks, load_preds, select_runs, valid_run, ws_root)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ws", default=None, help="workspace root with runs/ and sonuclar/ (env TTA_WS; default <repo>/workspace)")
ap.add_argument("--audit", default=None, help="stats_audit output (default <out-dir>/stats_audit_out.json)")
ap.add_argument("--out-dir", default=str(REPO / "outputs"))
A = ap.parse_args()

WS = ws_root(A.ws)
OUT = Path(A.out_dir).resolve()
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figure_data").mkdir(parents=True, exist_ok=True)
AUD = json.loads(Path(A.audit or OUT / "stats_audit_out.json").read_text(encoding="utf-8"))
T3, T4, HOLM, EK6, AUC, SP8, GB, VAL = (AUD["tablo3"], AUD["tablo4"], AUD["holm"], AUD["madde6_tamamlayici"],
                                        AUD["madde8_auroc"], AUD["madde8_spearman_secim_orani"],
                                        AUD["madde8_gamma_beta"], AUD["degerler"])
SON = WS / "sonuclar"
KT01 = json.loads((SON / "KT01-ozet.json").read_text(encoding="utf-8"))
H03 = json.loads((SON / "H03-ozet.json").read_text(encoding="utf-8"))
H05R = json.loads((SON / "H05-sonuc.json").read_text(encoding="utf-8"))

lab = load_labels(WS)
MASK = load_masks(WS)
NUM = {}   # flat paper-number map


def put(key, value):
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    NUM[key] = value
    return value


# ============================================================================ per-sample correctness from preds
S7 = [1, 2, 3, 4, 5, 6, 7]
S3 = [1, 2, 3]
RUN = {"N": select_runs(WS, "norm", MAIN_QUEUES), "T": select_runs(WS, "tent_cont", MAIN_QUEUES),
       "TR": select_runs(WS, "tent", MAIN_QUEUES), "SRC": select_runs(WS, "source", MAIN_QUEUES),
       "Tters": select_runs(WS, "KT01_tentcont_ters", ["tur2-KT01"])}
assert sorted(RUN["N"]) == S7 and sorted(RUN["T"]) == S7 and sorted(RUN["TR"]) == S7, RUN
assert sorted(RUN["SRC"]) == S3 and sorted(RUN["Tters"]) == S3, RUN
P = {m: {s: {c: load_preds(d, c) for c in CORRUPTIONS} for s, d in RUN[m].items()} for m in RUN}

CORR = {m: {} for m in ["N", "T", "TR", "SRC", "H05", "A01a", "A01b", "KON", "Tters", "H05ters", "KONters"]}
SEL = {}   # H05 Tent-selection indicator, official order
SELR = {}  # reversed stream
for s in S7:
    rows = {m: [] for m in ["N", "T", "TR", "H05", "A01a", "A01b", "KON"]}
    sel = []
    for k, c in enumerate(CORRUPTIONS):
        a, b, r = P["N"][s][c], P["T"][s][c], P["TR"][s][c]
        assert np.array_equal(a["sira"], b["sira"]), (s, c)   # same stream for paired comparison
        rows["N"].append(a["pred"] == lab)
        rows["T"].append(b["pred"] == lab)
        rows["TR"].append(r["pred"] == lab)
        rows["H05"].append(h05_select(a["ent"], b["ent"], a["pred"], b["pred"]) == lab)
        rows["A01a"].append(a01a_select(a["ent"], b["ent"], a["pred"], b["pred"], s, k) == lab)
        rows["A01b"].append(a01b_select(a["maxp"], b["maxp"], a["pred"], b["pred"]) == lab)
        rows["KON"].append((b["pred"] if k < 3 else a["pred"]) == lab)
        sel.append(b["ent"] < a["ent"])
    for m, v in rows.items():
        CORR[m][s] = np.array(v)
    SEL[s] = np.array(sel)
for s in S3:
    CORR["SRC"][s] = np.array([P["SRC"][s][c]["pred"] == lab for c in CORRUPTIONS])
    ct, ch, ck, sl = [], [], [], []
    for c in CORRUPTIONS:
        a, b = P["N"][s][c], P["Tters"][s][c]
        ct.append(b["pred"] == lab)
        ch.append(h05_select(a["ent"], b["ent"], a["pred"], b["pred"]) == lab)
        ck.append((b["pred"] if c in REVERSED[:3] else a["pred"]) == lab)
        sl.append(b["ent"] < a["ent"])
    CORR["Tters"][s], CORR["H05ters"][s], CORR["KONters"][s], SELR[s] = map(np.array, (ct, ch, ck, sl))


def err(m, split, seeds):
    """(n_seeds, 15) per-corruption error [%]."""
    return np.array([100 * (1 - CORR[m][s][:, MASK[split]].mean(1)) for s in seeds])


# cross-check against the audit (independent code path, same rule)
for m, name in [("N", "BN-norm"), ("T", "Tent-continual"), ("H05", "H05"), ("TR", "Tent-reset"), ("KON", "Konum-yalniz")]:
    for sp in ("val", "test"):
        assert abs(err(m, sp, S7).mean() - T3[name][sp]["ort"]) < 1e-9, (m, sp)


# ============================================================================ formatting helpers
def _half_up(x, nd):
    """Round half away from zero after removing binary noise (e.g. 0.9249999999999998 -> 0.925 -> 0.93)."""
    q = Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = f"{q:.{nd}f}"
    return s[1:] if float(q) == 0 and s.startswith("-") else s


def f2(x):
    """Two decimals as printed in the manuscript's tables: Python's float formatting of the computed value (the rule of
    the manuscript's table builder, paper_pipeline_original/evidence/scripts/build_tables.py::num), '-0.00' -> '0.00'.
    It differs from half-up rounding only at exact decimal ties: Table S3, test, official order, H05 - position-only
    is exactly -11/40 = -0.275 pp (float -0.27499999...), printed -0.27."""
    s = f"{float(x):.2f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def pfmt(p):
    """p values as printed in the paper: <1e-3 -> 1-decimal scientific; 0.125 exact; otherwise 2 significant digits."""
    if p is None:
        return "--"
    if p < 1e-3:
        e = math.floor(math.log10(p))
        m = _half_up(p / 10 ** e, 1)
        if m == "10.0":
            m, e = "1.0", e + 1
        return f"{m}e{e}"
    if abs(p - 0.125) < 1e-12:
        return "0.125"
    nd = 1 - math.floor(math.log10(p))
    return _half_up(p, nd)


def md_table(title, header, rows, notes=None):
    out = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    if notes:
        out += ["", *[f"*{n}*" for n in notes]]
    return "\n".join(out) + "\n"


TABLES = {}

# ============================================================================ Table 1 (main): tab:ana
t1_rows = []
for key, name, label in [("SRC", "Source", "Source (no adaptation)"), ("N", "BN-norm", "BN-norm (reference)"),
                         ("T", "Tent-continual", "Tent-continual"), ("H05", "H05", "H05 minimum-entropy"),
                         ("TR", "Tent-reset", "Tent-reset [boundaries]"), ("CO", None, "Corruption-level oracle"),
                         ("KON", "Konum-yalniz", "Position-only [position]"), ("OO", "Ornek-oracle", "Sample-level oracle [labels]")]:
    if key == "CO":
        v = T3["Bozulma-oracle seed-ici (val)"]["val"]
        put("T1.CO.val.mean", v["ort"]); put("T1.CO.val.std", v["std"])
        t1_rows.append([label, f"{f2(v['ort'])} ± {f2(v['std'])}", "--"])
        continue
    cells = [label]
    for sp in ("val", "test"):
        v = T3[name][sp]
        put(f"T1.{key}.{sp}.mean", v["ort"]); put(f"T1.{key}.{sp}.std", v["std"]); put(f"T1.{key}.{sp}.n", v["n"])
        cells.append(f"{f2(v['ort'])} ± {f2(v['std'])}")
    t1_rows.append(cells)
tcbn = T4["test"]["TC-BN [onkayitsiz]"]
put("T1.foot.TC-BN.test.p_t", tcbn["p_t"]); put("T1.foot.TC-BN.test.k_neg", tcbn["k_neg"])
TABLES["table1_main"] = md_table(
    "Table 1 (main, tab:ana) -- mean error [%] in the continual stream, seed mean ± std (n=7; Source n=3)",
    ["Method", "Val [%]", "Test [%]"], t1_rows,
    [f"Tent-continual test vs BN-norm: nominal p_t = {pfmt(tcbn['p_t'])}, {tcbn['k_neg']}/7 seeds (non-pre-registered).",
     "Corruption-level oracle: within-seed, labeled, val only (computed after the test split was opened).",
     "Source: independent of the permutation; seeds 1-3 only."])

# ============================================================================ Table 2 (main) and Table S5 (supp): tab:istatistik
FAM5 = HOLM["B_onerilen_bolme_basina_5_altkume_haric (p_t)"]
# (key, label in main Table 2, label in Table S5)
CMP = [("H05-BN", "H05 − BN-norm", "H05 − BN-norm"),
       ("H05-BN(s4-7)", "H05 − BN-norm (fresh seeds 4–7)", "H05 − BN-norm (seeds 4–7)"),
       ("H05-TC", "H05 − Tent-continual", "H05 − Tent-continual"),
       ("H05-KON", "H05 − position-only", "H05 − position-only"),
       ("A01a-H05", "A01a random (rate-matched) − H05", "A01a random − H05"),
       ("A01b-H05", "A01b MSP − H05", "A01b maxp − H05")]
rows_s5, rows_t2 = [], []
for sp in ("val", "test"):
    rows_s5.append([f"**{sp}**"] + [""] * 8)
    rows_t2.append([f"**{sp}**"] + [""] * 6)
    for key, label_t2, label in CMP:
        r = T4[sp][key]
        n = r["n"]
        holm = FAM5.get(f"{sp}|{key}")
        for fld, val in [("delta", r["delta"]), ("sd", r["sd"]), ("lo", r["GA95_t"][0]), ("hi", r["GA95_t"][1]),
                         ("k_neg", r["k_neg"]), ("n_tie", r["n_esit_sifir"]), ("d_z", r["cohen_dz"]), ("p_t", r["p_t"]),
                         ("p_W", r["p_W_kesin"]), ("p_perm", r["p_perm_isaret_cevirme_kesin"]), ("shapiro_p", r["shapiro_p"])]:
            put(f"T2.{sp}.{key}.{fld}", val)
        if holm is not None:
            put(f"T2.{sp}.{key}.p_holm", holm)
        tie = "§" if r["n_esit_sifir"] else ""   # § = one seed with an exactly zero difference (dropped in p_W)
        cells = [n, f"{f2(r['delta'])} ± {f2(r['sd'])}", f"[{f2(r['GA95_t'][0])}, {f2(r['GA95_t'][1])}]",
                 f"{r['k_neg']}/{n}{tie}", f2(r["cohen_dz"]) if n == 7 else "--", pfmt(r["p_t"]), pfmt(r["p_W_kesin"]),
                 pfmt(holm) if holm is not None else "--"]
        rows_s5.append([label] + cells)
        if sp == "test" or key in ("H05-BN", "H05-BN(s4-7)"):   # main Table 2: test family + the two val H05 − BN-norm rows
            rows_t2.append([label_t2] + cells[:5] + cells[7:])
put("TXT.holm_both_splits.test.H05-KON", HOLM["D_iki_bolme_tek_aile_10_altkume_haric (p_t)"]["test|H05-KON"])
TABLES["table2_main_and_S5"] = md_table(
    "Table 2 (main, tab:istatistik) -- seed-paired differences (first − second term, pp)",
    ["Comparison", "n", "Δ ± sd", "95% CI", "Δ<0", "d_z", "p_Holm"], rows_t2,
    ["p_Holm: Holm over the five pre-registered n=7 comparisons per split (fresh-seed rows excluded, read with the D01 rule).",
     f"Both splits as one family: test H05 − position-only p_Holm = {pfmt(NUM['TXT.holm_both_splits.test.H05-KON'])}."]) + "\n" + md_table(
    "Table S5 (supp, tab:istatistik) -- seed-paired differences and tests, both splits", ["Comparison [pp]", "n", "Δ ± std",
                                                                                         "95% CI", "Δ<0", "d_z", "p_t", "p_W", "p_Holm"], rows_s5,
    ["p_W: exact two-sided Wilcoxon signed-rank test, zero differences dropped. § In one seed the difference is exactly zero "
     "(dropped in the Wilcoxon test).", "p_Holm: as in Table 2; seeds 4–7 rows are outside the family (D01 rule)."])

# ============================================================================ text numbers (main Sections 4-5, supp S6-S8)
for sp in ("val", "test"):
    r = T4[sp]["TC-BN [onkayitsiz]"]
    for fld, val in [("delta", r["delta"]), ("lo", r["GA95_t"][0]), ("hi", r["GA95_t"][1]), ("d_z", r["cohen_dz"]),
                     ("p_t", r["p_t"]), ("p_W", r["p_W_kesin"]), ("k_neg", r["k_neg"])]:
        put(f"TXT.TC-BN.{sp}.{fld}", val)
    r = T4[sp]["TR-H05 [onkayitsiz]"]   # reported in the paper as H05 − Tent-reset (positive = Tent-reset better)
    put(f"TXT.H05-TR.{sp}.delta", -r["delta"]); put(f"TXT.H05-TR.{sp}.lo", -r["GA95_t"][1])
    put(f"TXT.H05-TR.{sp}.hi", -r["GA95_t"][0]); put(f"TXT.H05-TR.{sp}.p_t", r["p_t"])
    put(f"TXT.H05-TR.{sp}.TR_better_seeds", r["k_neg"])
put("TXT.rel_gain_vs_BN.test.pct", 100 * -T4["test"]["H05-BN"]["delta"] / T3["BN-norm"]["test"]["ort"])
put("TXT.rel_gain_vs_TC.test.pct", 100 * -T4["test"]["H05-TC"]["delta"] / T3["Tent-continual"]["test"]["ort"])
put("TXT.H05_minus_sample_oracle.test", T3["H05"]["test"]["ort"] - T3["Ornek-oracle"]["test"]["ort"])
for k_ in ("ece.h", "ece.t", "ece.n", "anl.pay", "sec.gauss", "sec.bright", "sec.snow_pix_min", "sec.snow_pix_max",
           "anl.jpeg.h", "anl.jpeg.n", "anl.contrast.h", "anl.contrast.n", "sp.rho"):
    put(f"TXT.{k_}", VAL[k_])
put("TXT.anl.gt1pp_corruptions", sorted(VAL["anl.fark_gt1_bozulma"]))
put("TXT.anl.lt-1pp_corruptions", sorted(VAL["anl.fark_lt-1_bozulma"]))
se = SP8["bozulma_sabit_etkili"]
put("TXT.sel_later_higher.count", se["gec_konumda_oran_yuksek_bozulma"]); put("TXT.sel_later_higher.n", se["n"])
put("TXT.sel_later_higher.sign_p", se["isaret_p"])
for sp in ("val", "test"):
    put(f"TXT.contrib.{sp}.k0_2", VAL[f"katki.{sp}.k02"]); put(f"TXT.contrib.{sp}.k3_14", VAL[f"katki.{sp}.k314"])
    put(f"TXT.contrib.{sp}.k3_14_neg_seeds", VAL[f"katki.{sp}.k314_neg"])
put("TXT.contrib.val.k3_14.seed3", VAL["katki.val.k314_s3"])
for k_ in ("noise_min", "noise_max"):
    put(f"TXT.fig1.TC-BN.{k_}", VAL[f"boz.test.TN.{k_}"])
for c in CORRUPTIONS:
    put(f"TXT.fig1.test.TC-BN.{c}", VAL[f"boz.test.TN.{c}"]); put(f"TXT.fig1.test.H05-BN.{c}", VAL[f"boz.test.HN.{c}"])
put("TXT.shapiro.test.H05-TC.p", T4["test"]["H05-TC"]["shapiro_p"])
# random-effect (seed x corruption) bootstrap CIs
for key in ("H05-BN", "H05-TC", "H05-KON", "TC-BN"):
    b = EK6[key]["test"]["bozulma_duzeyi"]["bootstrap_GA95"]
    put(f"TXT.boot_sxc.test.{key}.lo", b["capraz_seed_x_bozulma"][0]); put(f"TXT.boot_sxc.test.{key}.hi", b["capraz_seed_x_bozulma"][1])
    put(f"TXT.boot_s.test.{key}.lo", b["yalniz_seed"][0]); put(f"TXT.boot_s.test.{key}.hi", b["yalniz_seed"][1])
# reset protocol (rule applied between BN-norm and Tent-reset; val, n=7)
r = T4["val"]["H05reset-TR [onkayitsiz]"]
put("TXT.reset_rule.val.mean", VAL["H05reset.val.ort"]); put("TXT.reset_rule.val.std", VAL["H05reset.val.std"])
put("TXT.reset_rule_minus_TR.val", r["delta"]); put("TXT.reset_rule_beats_TR.seeds", r["k_neg"])
eN, eTR = err("N", "val", S3).mean(0), err("TR", "val", S3).mean(0)
put("TXT.reset.TR_beats_BN.corruptions_s1_3", int((eTR < eN).sum()))
put("TXT.reset.corruption_level_headroom_val_s1_3", float(eTR.mean() - np.minimum(eTR, eN).mean()))
eN7, eTR7 = err("N", "val", S7).mean(0), err("TR", "val", S7).mean(0)
put("TXT.reset.TR_beats_BN.corruptions_s1_7", int((eTR7 < eN7).sum()))
# float16 sensitivity (from the H05 offline analysis output)
f16 = H05R["resmi"]["tablo"]
put("TXT.f16.flip_delta_mean_abs", abs(f16["f16_flip_delta"]["ort"])); put("TXT.f16.upper_bound_mean", f16["f16_ust_sinir_abs"]["ort"])

# ============================================================================ Table S7 (supp): tab:ek-tamamlayici
rows_s7, mcn_detail = [], []
for key, label in [("H05-BN", "H05 − BN"), ("H05-TC", "H05 − TC"), ("H05-KON", "H05 − position"), ("TC-BN", "TC − BN")]:
    od, bd = EK6[key]["test"]["ornek_duzeyi"], EK6[key]["test"]["bozulma_duzeyi"]
    seeds = od["seed"]
    psig = {int(s): v["McNemar_kesin_p"] for s, v in seeds.items()}
    favors_first = {int(s): v["kazan"] > v["kayip"] for s, v in seeds.items()}
    put(f"S7.{key}.delta", T4["test"][key if key != "TC-BN" else "TC-BN [onkayitsiz]"]["delta"])
    put(f"S7.{key}.mcnemar_max_p", od["max_McNemar_p_seedler"])
    put(f"S7.{key}.mcnemar_p_by_seed", [psig[s] for s in S7])
    put(f"S7.{key}.favors_first_by_seed", [favors_first[s] for s in S7])
    put(f"S7.{key}.n_seeds_p_lt_0.01", sum(psig[s] < 0.01 for s in S7))
    put(f"S7.{key}.opposite_seeds", [s for s in S7 if not favors_first[s]])
    put(f"S7.{key}.OR_MH", od["tum_105_tabaka"]["OR_MH"])
    put(f"S7.{key}.k_neg_of_15", bd["k_neg"]); put(f"S7.{key}.wilcoxon_p_corr", bd["wilcoxon_kesin_p"])
    b = bd["bootstrap_GA95"]
    sig = [s for s in S7 if psig[s] < 0.01]
    opp = [s for s in S7 if not favors_first[s]]
    if len(sig) == len(S7):
        mcn = f"7/7 seeds; largest p={pfmt(max(psig.values()))}" + "".join(f"; seed {s} in the opposite direction" for s in opp)
    else:
        mcn = (f"{len(sig)}/7 seeds p<0.01"
               + "".join(f" (seed {s} in the opposite direction, p={pfmt(psig[s])})" for s in sig if s in opp)
               + "".join(f"; seed {s} p={pfmt(psig[s])}{' (opposite direction)' if s in opp else ''}" for s in S7 if s not in sig))
    mcn_detail.append(f"{label}: " + "; ".join(f"s{s} p={pfmt(psig[s])}{'' if favors_first[s] else ' (opposite)'}" for s in S7))
    rows_s7.append([label, f2(NUM[f"S7.{key}.delta"]), mcn,
                    f2(od["tum_105_tabaka"]["OR_MH"]), f"{bd['k_neg']}/15; {pfmt(bd['wilcoxon_kesin_p'])}",
                    f"[{f2(b['capraz_seed_x_bozulma'][0])}, {f2(b['capraz_seed_x_bozulma'][1])}]",
                    f"[{f2(b['yalniz_seed'][0])}, {f2(b['yalniz_seed'][1])}]"])
TABLES["tableS7_complementary"] = md_table(
    "Table S7 (supp, tab:ek-tamamlayici) -- non-pre-registered complementary analyses (test, 7 seeds, 15 corruptions)",
    ["Comparison", "Δ", "McNemar, per seed", "OR_MH", "k/15; p_W", "CI s×c", "CI s"], rows_s7,
    ["Image-level p values treat samples as independent (anti-conservative; descriptive only). B = 20,000.",
     "McNemar (exact) p by seed -- " + " | ".join(mcn_detail)])

# ============================================================================ Table S3 (supp): KT01 official vs reversed (seeds 1-3)
rows_s3 = []
for lab_, a, b in [("BN-norm", "N", "N"), ("Tent-continual", "T", "Tters"), ("H05", "H", "Hters"),
                   ("Position-only [position + order]", "KON", "KONters")]:
    cells = [lab_]
    for sp in ("val", "test"):
        for which, kk in (("official", a), ("reversed", b)):
            m, s_ = VAL[f"kt.{sp}.{kk}.ort"], VAL[f"kt.{sp}.{kk}.std"]
            put(f"S3.{lab_.split(' ')[0]}.{sp}.{which}.mean", m); put(f"S3.{lab_.split(' ')[0]}.{sp}.{which}.std", s_)
            cells.append(f"{f2(m)} ± {f2(s_)}")
    rows_s3.append(cells)
put("S3.CO.val.official.mean", VAL["kt.BOres.ort"]); put("S3.CO.val.official.std", VAL["kt.BOres.std"])
put("S3.CO.val.reversed.mean", VAL["kt.BOters.ort"]); put("S3.CO.val.reversed.std", VAL["kt.BOters.std"])
rows_s3.append(["Corruption-level oracle [labeled]", f"{f2(VAL['kt.BOres.ort'])} ± {f2(VAL['kt.BOres.std'])}",
                f"{f2(VAL['kt.BOters.ort'])} ± {f2(VAL['kt.BOters.std'])}", "--", "--"])
for nm, kres, kters in [("H05-BN", "HN", "HtN"), ("H05-KON", "HK", "HtKt")]:
    cells = [nm.replace("KON", "position-only").replace("BN", "BN-norm").replace("-", " − ", 1)]
    for sp in ("val", "test"):
        for which, kk in (("official", kres), ("reversed", kters)):
            put(f"S3.{nm}.{sp}.{which}", VAL[f"kt.{sp}.{kk}"]); put(f"S3.{nm}.{sp}.{which}.k_neg", VAL[f"kt.{sp}.{kk}.kneg"])
            cells.append(f"{f2(VAL[f'kt.{sp}.{kk}'])} ({int(VAL[f'kt.{sp}.{kk}.kneg'])}/3)")
    rows_s3.append(cells)
ci = GB["GA95_bozulma_cifti_bootstrap_2000_rng0 (makale yontemi, yeniden)"]
cic = GB["GA95_capraz_seed3_x_bozulma15_bootstrap_5000 (onkayitsiz)"]
for k_, v in [("gamma", GB["gamma"]), ("gamma.lo", ci["gamma"][0]), ("gamma.hi", ci["gamma"][1]), ("beta", GB["beta"]),
              ("beta.lo", ci["beta"][0]), ("beta.hi", ci["beta"][1]), ("alpha", GB["alpha"]), ("R2", GB["R2"]),
              ("gamma.sxc.lo", cic["gamma"][0]), ("gamma.sxc.hi", cic["gamma"][1]), ("beta.sxc.lo", cic["beta"][0]),
              ("beta.sxc.hi", cic["beta"][1]), ("gamma_FE", GB["gamma_bozulma_sabit_etkili"]),
              ("late_worse.count", GB["gec_konum_kotu"]), ("late_worse.n", GB["n_isaret"]), ("late_worse.sign_p", GB["isaret_p"]),
              ("rho_seedstd_pos", GB["rho_seedstd_kters"]), ("std_k1_3", GB["std_k1_3"]), ("std_k12_14", GB["std_k12_14"])]:
    put(f"S3.reg.{k_}", v)
put("S3.kendallW.official", KT01["iv"]["kendall_W_resmi"]); put("S3.kendallW.reversed", KT01["iv"]["kendall_W_ters"])
put("S3.TC_beats_BN.official", VAL["kt.tcwin_res"]); put("S3.TC_beats_BN.reversed", VAL["kt.tcwin_ters"])
put("TXT.kt.gauss.official", VAL["kt.gauss_res"]); put("TXT.kt.gauss.reversed", VAL["kt.gauss_ters"])
put("TXT.kt.pixel.official", VAL["kt.pix_res"]); put("TXT.kt.pixel.reversed", VAL["kt.pix_ters"])
put("TXT.kt.position_only_rev_minus_BN.val", VAL["kt.val.KtN"]); put("TXT.kt.oracle_share_rev.val", VAL["kt.pay_ters"])
rows_s3 += [["γ (position)", f"{f2(GB['gamma'])} [{f2(ci['gamma'][0])}, {f2(ci['gamma'][1])}]", "", "--", "--"],
            ["β (corruption type)", f"{f2(GB['beta'])} [{f2(ci['beta'][0])}, {f2(ci['beta'][1])}]", "", "--", "--"],
            ["α [pp]; R²", f"{f2(GB['alpha'])}; {f2(GB['R2'])}", "", "--", "--"],
            ["Kendall W", f2(KT01["iv"]["kendall_W_resmi"]), f2(KT01["iv"]["kendall_W_ters"]), "--", "--"],
            ["Tent-continual < BN-norm", f"{int(VAL['kt.tcwin_res'])}/15", f"{int(VAL['kt.tcwin_ters'])}/15", "--", "--"]]
TABLES["tableS3_kt01"] = md_table(
    "Table S3 (supp, tab:kt01) -- official vs reversed corruption order, seeds 1-3", ["Measure", "Val official",
                                                                                       "Val reversed", "Test official", "Test reversed"],
    rows_s3, ["γ [pp/position], β, α: regression of Eq. (S1) on 30 points; CI: 2,000 bootstrap replicates over corruptions "
             "(percentile)."])

# ============================================================================ Table S4 (supp): candidate label-free signals
B0 = AUC["B0.havuz"]
for k_, v in [("S1", AUC["S1.havuz"]["AUROC"]), ("S5", AUC["S5.havuz"]["AUROC"]), ("B0", B0["AUROC"]),
              ("B0.ci15.lo", B0["GA95_15_bozulma_kume"][0]), ("B0.ci15.hi", B0["GA95_15_bozulma_kume"][1]),
              ("B0.ci45.lo", B0["GA95_45_kume"][0]), ("B0.ci45.hi", B0["GA95_45_kume"][1]),
              ("Bdeep.k3_14", AUC["Bderin.k3_14"]["AUROC"]), ("S1.reversed", KT01["ii"]["havuz"])]:
    put(f"S4.auroc.{k_}", v)
bd = H03["B_tespit"]["ileri/birincil_D0_e15"]
for k_ in ("TP", "N_sinir", "TP_arasi", "N_arasi", "FP"):
    put(f"S4.boundary.{k_}", bd[k_])
put("S4.rho_Bson_S1.batch", SP8["tartisma_rho_Bson_S1"]["batch_2250"])
put("S4.rho_Bson_S1.corruption_means", SP8["tartisma_rho_Bson_S1"]["bozulma_ortalamasi_15"])
TABLES["tableS4_failed_signals"] = md_table(
    "Table S4 (supp, tab:basarisiz) -- failed and unrun hypothesis cards (val, seeds 1-3)",
    ["Card", "Measured (pre-registered gate)"],
    [["H01", f"AUROC S1 {f2(NUM['S4.auroc.S1'])} (reversed order {f2(NUM['S4.auroc.S1.reversed'])}), "
             f"S5 {f2(NUM['S4.auroc.S5'])} (gate ≥0.75)"],
     ["H02", "not run (S5 gate)"],
     ["H03-A", f"AUROC B0 {f2(B0['AUROC'])} [{f2(B0['GA95_15_bozulma_kume'][0])}, {f2(B0['GA95_15_bozulma_kume'][1])}]; "
               f"Bdeep k3–14 {f2(NUM['S4.auroc.Bdeep.k3_14'])} (gate ≥0.65)"],
     ["H03-B", f"boundary detection {bd['TP']}/{bd['N_sinir']}; between groups {bd['TP_arasi']}/{bd['N_arasi']} "
               f"(gate 21/42, 7/9); FP {bd['FP']}"],
     ["H04", "not run (H03-B gate)"],
     ["H03c", "not run (requires source data)"],
     ["H04b", "not run (H03c prerequisite)"]],
    ["Gates are pre-registered (card text; see preregistration/README.md); the type, decision and lesson columns of the "
     "paper are descriptive.",
     f"B0 CI over the 45 corruption-seed sets: [{f2(B0['GA95_45_kume'][0])}, {f2(B0['GA95_45_kume'][1])}].",
     # 0.925 is an exact tie (see README, note on rounding); the supplement's text prints it half-up as 0.93
     f"Spearman rho(Bson, S1) = {_half_up(NUM['S4.rho_Bson_S1.batch'], 2)} (batch level), "
     f"{_half_up(NUM['S4.rho_Bson_S1.corruption_means'], 2)} (15 corruption means). Boundary counts from sonuclar/H03-ozet.json."])

# ============================================================================ Table S2 (supp): replication (full 10,000 images)
def rep_err(run_dir):
    e = []
    for c in CORRUPTIONS:
        p = load_preds(run_dir, c)
        e.append(100 * (1 - (p["pred"] == lab).mean()))
    m = json.loads((Path(run_dir) / "metrics.json").read_text())
    assert abs(np.mean(e) - m["rep_mean_err"]) < 1e-9, run_dir   # preds reproduce metrics.json
    return float(np.mean(e))


K3Q = ["k3-baseline", "k3-baseline-devam", "k3-teshis"]
rows_s2 = []
for name, var, var0 in [("Source", "source", None), ("BN-norm", "norm", "norm_resmi"), ("Tent-reset", "tent", "tent_resmi"),
                        ("Tent-continual", "tent_cont", "tent_cont_resmi")]:
    runs13 = select_runs(WS, var, K3Q)
    vals = [rep_err(runs13[s]) for s in S3]
    put(f"S2.{name}.seeds", vals); put(f"S2.{name}.mean", float(np.mean(vals))); put(f"S2.{name}.std", float(np.std(vals, ddof=1)))
    s0 = None
    if var0:
        r0 = select_runs(WS, var0, K3Q)
        s0 = rep_err(r0[0]); put(f"S2.{name}.s0", s0)
    rows_s2.append([name, f"{f2(np.mean(vals))} ± {f2(np.std(vals, ddof=1))}", " / ".join(f2(v) for v in vals),
                    f2(s0) if s0 is not None else "--"])
TABLES["tableS2_replication"] = md_table(
    "Table S2 (supp, tab:replikasyon) -- replication: mean error [%] over 15 × 10,000 samples",
    ["Method", "Seeds 1-3 [%]", "s1 / s2 / s3 [%]", "Official s0 [%]"], rows_s2,
    ["Literature values and acceptance ranges are quoted in the paper (fixed before the runs)."])

# ============================================================================ Table S1 (supp): experiment log
def stage(rid, cfg):
    q, st = cfg.get("kuyruk"), cfg.get("asama")
    if st in (1, 2) and rid < "20261004-140000":
        return "K1-K3 smoke"
    if q in ("k3-baseline", "k3-baseline-devam", "k3-teshis"):
        return "K3 replication"
    if "bnlog_duman" in rid or (q or "").startswith("tur1-H03"):
        return "Round 1"
    if (q or "").startswith("tur2-KT01"):
        return "Round 2"
    if q in ("d01-h05-dogrulama", "d01b-tent-reset"):
        return "D01 + A01"
    raise ValueError(rid)


LOG = {}
for d in all_runs(WS):
    rid = Path(d).name
    cfg = json.loads((Path(d) / "config.json").read_text())
    if cfg.get("kuyruk") == "p01-c100":   # CIFAR-100-C pilot: not part of the main study's log (Supp. S13; P01.runs.*)
        continue
    st = stage(rid, cfg)
    e = LOG.setdefault(st, {"valid": 0, "full": 0, "sec": 0.0, "invalid": 0})
    if (Path(d) / "GECERSIZ.md").exists():
        e["invalid"] += 1
    if valid_run(d):
        dn = json.loads((Path(d) / ".done").read_text())
        e["valid"] += 1; e["sec"] += dn["sure_sn"]; e["full"] += int(cfg.get("asama") == 3)
rows_s1 = []
for st in ["K1-K3 smoke", "K3 replication", "Round 1", "Round 2", "D01 + A01"]:
    e = LOG[st]
    put(f"S1.{st}.runs", e["valid"]); put(f"S1.{st}.full", e["full"]); put(f"S1.{st}.gpu_h", e["sec"] / 3600)
    put(f"S1.{st}.invalid", e["invalid"])
    rows_s1.append([st, f"{e['valid']} ({e['full']})", f"{e['sec'] / 3600:.2f}", e["invalid"]])
# K5 (single test unlock) was an offline analysis of the recorded predictions: no stamped runs, no GPU time
rows_s1.append(["K5 test", "--", "--", 0])
tot = {k: sum(LOG[s][k] for s in LOG) for k in ("valid", "full", "sec", "invalid")}
put("S1.total.runs", tot["valid"]); put("S1.total.full", tot["full"]); put("S1.total.gpu_h", tot["sec"] / 3600)
put("S1.total.invalid", tot["invalid"])
rows_s1.append(["Total", f"{tot['valid']} ({tot['full']})", f"{tot['sec'] / 3600:.2f}", tot["invalid"]])
TABLES["tableS1_experiment_log"] = md_table(
    "Table S1 (supp, tab:deneykaydi) -- stamped runs and GPU time per stage",
    ["Stage", "Runs (full)", "GPU [h]", "Invalid"], rows_s1,
    ["GPU time = wall-clock time of valid runs (.done 'sure_sn'), RTX 3050 Laptop 4 GB. Invalid = run directories "
     "with a GECERSIZ.md marker (excluded from all computations). K5 (test unlock) and offline analyses used only the CPU."])

# hardware / runtime (supp S4): seeds 1-3, metrics.json
for key, var in [("BN", "norm"), ("TC", "tent_cont")]:
    rr = select_runs(WS, var, MAIN_QUEUES)
    ms = [json.loads((Path(rr[s]) / "metrics.json").read_text()) for s in S3]
    put(f"HW.{key}.stream_sec_mean_s1_3", float(np.mean([m["egitim_sure_sn"] for m in ms])))
    put(f"HW.{key}.peak_mem_gb_mean_s1_3", float(np.mean([m["tepe_bellek_gb"] for m in ms])))

# ============================================================================ Table S6 (supp): pre-registered expectations, measured
dH = err("H05", "val", S3).mean(1) - err("N", "val", S3).mean(1)
Ks = (err("H05", "val", S3) - err("N", "val", S3))[:, 3:].sum(1) / 15
put("S6.H05.delta_s1_3", dH.mean()); put("S6.H05.neg_seeds_s1_3", int((dH < 0).sum())); put("S6.H05.K_mean", Ks.mean())
put("S6.H05.K_by_seed", Ks.tolist())
put("S6.H05.delta_s1_7", T4["val"]["H05-BN"]["delta"]); put("S6.H05.delta_s4_7", T4["val"]["H05-BN(s4-7)"]["delta"])
dK = err("H05", "val", S3).mean(1) - err("KON", "val", S3).mean(1)
put("S6.H05.minus_position_s1_3", dK.mean()); put("S6.H05.minus_position_s1_3.neg", int((dK < 0).sum()))
put("S6.KT01.TC_rev.val", VAL["kt.val.Tters.ort"])
# integrity: reversed stream k0 (jpeg) vs Tent-reset jpeg, prediction agreement over all 10,000 images
agree, dval = [], []
for s in S3:
    a, b = P["Tters"][s]["jpeg_compression"], P["TR"][s]["jpeg_compression"]
    agree.append(float((a["pred"] == b["pred"]).mean()))
    dval.append(float(100 * ((a["pred"] != lab)[MASK["val"]].mean() - (b["pred"] != lab)[MASK["val"]].mean())))
put("S6.KT01.integrity_agreement", agree); put("S6.KT01.integrity_jpeg_val_diff", dval)
smoke = select_runs(WS, "KT01_tentcont_ters_duman", ["tur2-KT01"])[1]
put("S6.KT01.twice_run_jpeg_agreement",
    float((load_preds(smoke, "jpeg_compression")["pred"] == P["Tters"][1]["jpeg_compression"]["pred"]).mean()))
put("S6.KT01.position_only_rev_dn", VAL["kt.val.KtN"]); put("S6.KT01.oracle_rev_dn", KT01["iii"]["oracle_ters_dn"])
put("S6.KT01.H05_rev_delta", VAL["kt.val.HtN"]); put("S6.KT01.H05_rev_neg", VAL["kt.val.HtN.kneg"])
within = np.minimum(err("N", "val", S7), err("T", "val", S7)).mean(1)
put("S6.D01.min_H05_minus_within_seed_oracle", float((err("H05", "val", S7).mean(1) - within).min()))
# rule texts: the pre-registered expectations/rules as worded in the supplement (constants, fixed before the runs)
rows_s6 = [
    ["H05", "Expected effect: Δ (H05 − BN-norm, seeds 1–3) ∈ [−1.00, 0.30]", f2(dH.mean())],
    ["H05", "KEEP: mean Δ ≤ −0.30, 3/3 seeds Δ<0, mean K ≤ 0.10", f"{f2(dH.mean())}; {int((dH < 0).sum())}/3; K = {f2(Ks.mean())}"],
    ["H05", "'Implausibly good' threshold: Δ < −1.27 ⇒ REVIEW",
     f"seeds 1–7: {f2(T4['val']['H05-BN']['delta'])}; seeds 4–7: {f2(T4['val']['H05-BN(s4-7)']['delta'])}"],
    ["H05", "'Position-dissociated gain' label: 3/3 seeds K_s ≤ −0.10", " / ".join(f2(v) for v in Ks)],
    ["H05", "Expectation: H05 worse than the position-only control (seeds 1–3)", f"{f2(dK.mean())} ({int((dK < 0).sum())}/3 Δ<0)"],
    ["H05", "Ablation (c): two-model online smoke test (time, memory)", "not run"],
    ["KT01", "Tent-continual, reversed stream, val [%] ∈ [19.80, 21.80]", f2(VAL["kt.val.Tters.ort"])],
    ["KT01", "Integrity: prediction agreement with Tent-reset on the first corruption of the reversed stream "
             "(jpeg compression) ≥0.999", " / ".join(f"{v:.4f}" for v in agree)],
    ["KT01", "γ (position) ∈ [0.10, 0.40]", f2(GB["gamma"])],
    ["KT01", "β (corruption type) ∈ [0.50, 1.50]", f2(GB["beta"])],
    ["KT01", "Tent-continual < BN-norm in the reversed stream: 4–7 corruptions", int(VAL["kt.tcwin_ters"])],
    ["KT01", "AUROC (S1), reversed stream ∈ [0.50, 0.90]", f2(KT01["ii"]["havuz"])],
    ["KT01", "Position-only, reversed, Δ_n ∈ [−0.50, 0.00]", f2(VAL["kt.val.KtN"])],
    ["KT01", "Corruption-level oracle, reversed, Δ_n ∈ [−1.20, −0.30]", f2(KT01["iii"]["oracle_ters_dn"])],
    ["KT01", "Position-independent share (reversed) ∈ [0.00, 0.90]; if ≥0.30, the share in the official order is "
             "order-specific", f2(VAL["kt.pay_ters"])],
    ["KT01", "H1a: ρ(seed std, reversed position) ≥0.40 and both std conditions", f2(GB["rho_seedstd_kters"])],
    ["KT01", "Kendall W (reversed) ≥0.60", f2(KT01["iv"]["kendall_W_ters"])],
    ["KT01", "Additional H05 condition: mean Δ>0 in the reversed stream ⇒ REVIEW",
     f"{f2(VAL['kt.val.HtN'])} ({int(VAL['kt.val.HtN.kneg'])}/3 Δ<0)"],
    ["D01", "VALIDATED: seeds 4–7 mean Δ ≤ −0.30 and 4/4 seeds Δ<0",
     f"{f2(T4['val']['H05-BN(s4-7)']['delta'])} ({T4['val']['H05-BN(s4-7)']['k_neg']}/4)"],
    ["D01", "Red flag: in any seed, H05 < corruption-level oracle − 0.30 (seed-matched, val)",
     f"smallest difference {f2(NUM['S6.D01.min_H05_minus_within_seed_oracle'])}"],
    ["A01a", "mean (A01a − H05) ≥0.30 and ≥6/7 seeds positive",
     f"{f2(T4['val']['A01a-H05']['delta'])} ({T4['val']['A01a-H05']['k_pos']}/7)"],
    ["A01b", "maxp selector is only reported; the main method is unchanged",
     f"{f2(T4['val']['A01b-H05']['delta'])} ({T4['val']['A01b-H05']['k_neg']}/7 Δ<0, {T4['val']['A01b-H05']['n_esit_sifir']} tied)"],
]
put("S6.A01a.pos_seeds", T4["val"]["A01a-H05"]["k_pos"])
TABLES["tableS6_preregistered"] = md_table(
    "Table S6 (supp, tab:onkayit) -- pre-registered expectations and rules, measured on validation",
    ["Card", "Pre-registered expectation or rule", "Measured (val)"], rows_s6,
    [f"KT01 jpeg val-error differences reversed − reset: {', '.join(f'{v:+.2f}' for v in dval)}; jpeg block run twice "
     f"(smoke and full run, reversed s1) agrees at {NUM['S6.KT01.twice_run_jpeg_agreement']:.4f}."])

# ============================================================================ figure data (pgfplots .dat, same names as the manuscript)
FD = OUT / "figure_data"


def write_dat(name, header_comment, cols, rows, fmt=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)):
    with open(FD / f"{name}.dat", "w", encoding="utf-8") as f:
        f.write(f"# {header_comment}\n# generated by analysis/paper_artifacts.py from the recorded predictions\n")
        f.write(" ".join(cols) + "\n")
        for r in rows:
            f.write(" ".join(fmt(x) for x in r) + "\n")


# F1 / Fig. 1 (main, test) and Fig. S2 (supp, val+test): per-corruption errors, seeds 1-7
rows = []
E = {(m, sp): err(m, sp, S7).mean(0) for m in ("N", "T", "H05") for sp in ("val", "test")}
for k, c in enumerate(CORRUPTIONS):
    r = [k, SHORT[c]]
    for sp in ("val", "test"):
        n, t, h = E[("N", sp)][k], E[("T", sp)][k], E[("H05", sp)][k]
        r += [float(n), float(t), float(h), float(t - n), float(h - n)]
    rows.append(r)
write_dat("f1_bozulma_hata", "per-corruption mean error [%], seeds 1-7; d_* = method - BN-norm [pp]; k = official stream position",
          ["k", "boz", "val_norm", "val_tc", "val_h05", "val_d_tc", "val_d_h05", "test_norm", "test_tc", "test_h05",
           "test_d_tc", "test_d_h05"], rows)

# F2 / Fig. S1: seed distribution per method
ORDER = [("norm", "N", 7), ("tent_cont", "T", 6), ("A01a_rastgele", "A01a", 5), ("A01b_maxp", "A01b", 4), ("H05", "H05", 3),
         ("konum_yalniz", "KON", 2), ("tent_reset", "TR", 1)]
pts, summ = [], []
for name, m, row in ORDER:
    v, t = err(m, "val", S7).mean(1), err(m, "test", S7).mean(1)
    for i, s in enumerate(S7):
        pts.append([row, s, float(v[i]), float(t[i])])
    summ.append([row, name, float(v.mean()), float(v.std(ddof=1)), float(t.mean()), float(t.std(ddof=1))])
write_dat("f2_seed_noktalar", "per-seed mean error [%] (val 2,000, test 8,000 images per corruption)", ["row", "seed", "val", "test"], pts)
write_dat("f2_seed_ozet", "seed 1-7 mean and sample std (ddof=1)", ["row", "yontem", "val_ort", "val_std", "test_ort", "test_std"], summ)

# F3 / Fig. 2 (main): KT01 per-corruption Delta(Tent-continual - BN-norm), val, seeds 1-3, both orders
EN, ET, ETT = err("N", "val", S3), err("T", "val", S3), err("Tters", "val", S3)
dres, dters = ET - EN, ETT - EN
rows = []
for k, c in enumerate(CORRUPTIONS):
    kt = REVERSED.index(c)
    rows.append([SHORT[c], k, float(dres[:, k].mean()), float(dres[:, k].std(ddof=1)), kt,
                 float(dters[:, k].mean()), float(dters[:, k].std(ddof=1)), SHORT[REVERSED[k]]])
write_dat("f3_kt01_konum", "val Delta(tent_cont - norm) [pp], seeds 1-3 mean and std; k = stream position (official / reversed); "
          "ters_boz = corruption at position k_resmi of the reversed stream",
          ["boz", "k_resmi", "d_resmi", "sd_resmi", "k_ters", "d_ters", "sd_ters", "ters_boz"], rows)
with open(FD / "f3_kt01_bag.dat", "w", encoding="utf-8") as f:
    f.write("# lines joining the official and reversed positions of the same corruption\n"
            "# generated by analysis/paper_artifacts.py from the recorded predictions\nk d\n")
    for r in rows:
        f.write(f"{r[1]} {r[2]:.4f}\n{r[4]} {r[5]:.4f}\n\n")

# F4 / Fig. S3: H05 Tent-selection rate per corruption (val, seeds 1-3)
rate = np.array([[100 * SEL[s][k][MASK["val"]].mean() for k in range(15)] for s in S3])   # (3, 15)
overall = float(rate.mean())
tc_better = (ET.mean(0) < EN.mean(0)).astype(int)
rows = [[k, SHORT[c], float(rate[:, k].mean()), float(rate[:, k].mean() - rate[:, k].min()),
         float(rate[:, k].max() - rate[:, k].mean()), int(tc_better[k]), overall] for k, c in enumerate(CORRUPTIONS)]
write_dat("f4_secim_orani", f"H05 Tent-selection rate [%], seeds 1-3 mean; eksi/arti = distance to seed min/max; "
          f"tc_iyi=1: Tent-continual better than BN-norm on this corruption (val s1-3); overall mean {overall:.4f}",
          ["k", "boz", "secim", "eksi", "arti", "tc_iyi", "genel"], rows)
put("FIG.S3.overall_selection_rate", overall)

# ============================================================================ Fig. 1 (main, fig:hero): summary chart + caption numbers
# Chart data and TikZ: same computation as analysis/paper_pipeline_original/figures/scripts/f0_hero.py (manuscript),
# from the Table-1 seed values of stats_audit_out.json (rounded to 4 decimals there, as in the manuscript pipeline).
from scipy import stats as _st  # noqa: E402


def _ga(x):
    n = len(x); m = sum(x) / n
    if n < 2:
        return m, 0.0
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    return m, _st.t.ppf(0.975, n - 1) * sd / math.sqrt(n)


HERO = [("Source", "SRC"), ("BN-norm", "N"), ("Tent-continual", "T"), ("H05", "H05")]
with open(FD / "f0_hero_seed.dat", "w") as f:
    f.write("col seed err\n")
    for c, (ad, _) in enumerate(HERO, 1):
        for s_, v in enumerate(T3[ad]["test"]["seed"], 1):
            f.write(f"{c} {s_} {v:.4f}\n")
with open(FD / "f0_hero_ozet.dat", "w") as f:
    f.write("col n ort ga\n")
    for c, (ad, _) in enumerate(HERO, 1):
        m, h = _ga(T3[ad]["test"]["seed"])
        f.write(f"{c} {len(T3[ad]['test']['seed'])} {m:.4f} {h:.4f}\n")
        put(f"FIG1.{ad}.test.ci_halfwidth", h)

_TR, _OO = T3["Tent-reset"]["test"]["ort"], T3["Ornek-oracle"]["test"]["ort"]
_SRC, _H = T3["Source"]["test"]["ort"], T3["H05"]["test"]["ort"]
_dBN, _dTC = T3["BN-norm"]["test"]["ort"] - _H, T3["Tent-continual"]["test"]["ort"] - _H
_MK = {2: "gray!65!black, mark=o, mark size=1.6pt", 3: "gray!65!black, mark=triangle, mark size=1.9pt",
       4: "iyiRenk, mark=diamond*, mark size=2.2pt"}
_SEED, _OZ = r"\figyol/data/f0_hero_seed.dat", r"\figyol/data/f0_hero_ozet.dat"
_F6 = r"\fontsize{6.3}{7.2}\selectfont"


def _seed_ve_ga(pos):
    s = ""
    AD = {2: "BN-norm", 3: "Tent-continual", 4: "H05"}
    for sd in range(7):
        pts = [f"(axis cs:{T3[AD[c]]['test']['seed'][sd]},{pos[c] + 0.05 * (sd + 1 - 4):.3f})" for c in (2, 3, 4)]
        s += f"\\draw[gray!45, line width=0.35pt] {' -- '.join(pts)};\n"
    for c in (2, 3, 4):
        expr = str(pos[c]) + r"+0.05*(\thisrow{seed}-4)"
        jit = "y expr={" + expr + "}, x=err"
        s += (f"\\addplot[only marks, {_MK[c]}] table[{jit}, "
              f"restrict expr to domain={{\\thisrow{{col}}}}{{{c}:{c}}}] {{{_SEED}}};\n")
        tab = f"y expr={{{pos[c]}{-0.32:+}}}, x=ort, x error=ga"
        s += (f"\\addplot[{_MK[c].split(',')[0]}, mark=|, mark size=3.2pt, line width=1.2pt, "
              f"error bars/.cd, x dir=both, x explicit, error mark=|, "
              f"error bar style={{line width=1.2pt}}] table[{tab}, restrict expr to domain={{\\thisrow{{col}}}}{{{c}:{c}}}] {{{_OZ}}};\n")
    return s


_g = (r"""% üretici: figures/scripts/f0_hero.py; sayılar analiz/stats_audit_out.json (Tablo 1)
\begin{axis}[width=11.8cm, height=2.9cm, scale only axis, xmin=13.8, xmax=21.6, ymin=0.4, ymax=4.45,
  ytick={1,2,3,4}, yticklabels={\textbf{\textcolor{iyiRenk}{H05 (min-entropy)}}, Tent-continual, BN-norm, Source},
  xlabel={Test error [\%]\quad (dots: 7 seeds, thin lines: same seed; bars: mean and 95\% CI)},
  xtick={14,15,...,21}, xmajorgrids, grid style={gray!18}, tick label style={font=\footnotesize},
  label style={font=\footnotesize}, clip=false, axis line style={gray!60}]
""")
for _val, _ad in ((_OO, "sample-level oracle (uses labels)"), (_TR, "Tent-reset (knows corruption boundaries)")):
    _g += (f"\\draw[gray!60, dashed, line width=0.7pt] (axis cs:{_val},0.4) -- (axis cs:{_val},4.45);\n"
           f"\\node[font={_F6}, text=gray!55!black, align=center, anchor=south] at (axis cs:{_val},4.45) "
           f"{{{_ad}: {_val:.2f}\\\\informed reference, not a competitor}};\n")
_g += (f"\\draw[-latex, gray!65!black, line width=0.7pt] (axis cs:20.55,4) -- (axis cs:21.55,4);\n"
       f"\\node[font={_F6}, anchor=east, fill=white, inner sep=1pt] at (axis cs:20.5,4) {{no adaptation: {_SRC:.2f}\\,\\% (off scale)}};\n")
_g += _seed_ve_ga({2: 3, 3: 2, 4: 1})
_g += (f"\\node[font={_F6}, text=iyiRenk, align=left, anchor=west] at (axis cs:14.55,1.0) "
       f"{{$-${_dBN:.2f} pp vs BN-norm\\\\$-${_dTC:.2f} pp vs Tent-continual\\\\lower than both in 7/7 seeds}};\n")
_g += "\\end{axis}\n"
FT = OUT / "figure_tex"
FT.mkdir(parents=True, exist_ok=True)
(FT / "f0_grafik_A.tex").write_text(_g)                                           # byte-compared with the manuscript
(FT / "f0_grafik_A_render.tex").write_text(_g.replace(r"\figyol/data/", r"\figdata/"))  # used by figures/paper_figures.tex

# caption numbers: disagreement and categories (test split, mean over 7 seeds) and the (iii) corruptions (seed 4)
GROUPS = {"Noise": CORRUPTIONS[0:3], "Blur": CORRUPTIONS[3:7], "Weather": CORRUPTIONS[7:11], "Digital": CORRUPTIONS[11:15]}
cat_rates = []
for s in S7:
    tot = {"i": 0, "ii": 0, "iii": 0, "dis": 0, "n": 0}
    for c in CORRUPTIONS:
        a, b = P["N"][s][c], P["T"][s][c]
        dN, dT, secT, m = a["pred"] == lab, b["pred"] == lab, b["ent"] < a["ent"], MASK["test"]
        tot["i"] += int(((~dT) & dN & (~secT) & m).sum())
        tot["ii"] += int(((~dN) & dT & secT & m).sum())
        tot["iii"] += int(((dN ^ dT) & np.where(secT, ~dT, ~dN) & m).sum())
        tot["dis"] += int(((a["pred"] != b["pred"]) & m).sum())
        tot["n"] += int(m.sum())
    cat_rates.append({k: 100 * v / tot["n"] for k, v in tot.items() if k != "n"})
for k in ("dis", "i", "ii", "iii"):
    put(f"FIG1.caption.test.{k}_pct", float(np.mean([r[k] for r in cat_rates])))
e4 = {m: err(m, "test", [4])[0] for m in ("N", "T", "H05")}
put("FIG1.caption.iii_corruptions_seed4",
    [max(cs, key=lambda c: e4["H05"][CORRUPTIONS.index(c)] - min(e4["N"][CORRUPTIONS.index(c)], e4["T"][CORRUPTIONS.index(c)]))
     for cs in GROUPS.values()])

# ============================================================================ CIFAR-100-C pilot (P01): Supp. S13, Tables S8-S10
import p01_cifar100c  # noqa: E402

TABLES.update(p01_cifar100c.build(WS, put, md_table, f2))

# ============================================================================ write
(OUT / "tables" / "ALL_TABLES.md").write_text(
    "# Regenerated tables\n\nGenerated by `analysis/paper_artifacts.py` from the recorded predictions "
    "(values rounded as in the paper).\n\n" + "\n".join(TABLES.values()), encoding="utf-8")
for name, txt in TABLES.items():
    (OUT / "tables" / f"{name}.md").write_text(txt, encoding="utf-8")
(OUT / "paper_numbers.json").write_text(json.dumps(NUM, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {len(TABLES)} tables, {len(list(FD.glob('*.dat')))} figure-data files, {len(NUM)} numbers -> {OUT}")
