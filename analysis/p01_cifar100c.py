#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""p01_cifar100c.py -- CIFAR-100-C pilot (record P01; Supp. S13, Tables S8-S10) from the recorded predictions.

The pilot was pre-registered after the main protocol (preregistration/cards_original/P01-cifar100c-pilot.md; result
note P01-sonuc.md) and its test split was opened once (preregistration/test-lock.log, sonuclar/P01-test.json).
This module re-computes every pilot number of the paper from the recorded per-sample predictions; it does not use the
original analysis script (workspace/varyantlar/P01_c100/p01_analiz.py, re-run separately by
scripts/rerun_original_analyses.py). It is called by analysis/paper_artifacts.py; standalone use:
    python analysis/p01_cifar100c.py [--ws DIR]      (prints the reading rule, expectations and key numbers)

Inputs (read-only):
  <TTA_WS>/runs/*  runs of queue "p01-c100", stage 3, variants c100_source / c100_norm / c100_tent_cont / c100_tent_reset
  CIFAR-100-C labels.npy (rows 40000:50000): env TTA_LABELS_C100, default <TTA_WS>/data/CIFAR-100-C/labels.npy
      (python scripts/download_cifar100c.py --labels-only)
  split: env TTA_SPLIT_C100, default <TTA_WS>/data/splits/c100c_s5_seed0.json, else workspace/data/splits/ (SHA-256 checked)
Definitions (as in the record): per-strategy error = mean over the 15 corruptions of the top-1 error [%] on the split;
H05 reports Tent-continual iff its entropy is strictly lower than BN-norm's (common.h05_select); Delta_N = H05 - BN-norm,
Delta_T = H05 - Tent-continual (per seed); reading rule: "generalizes" if both < 0 in 3/3 seeds, "partial" if exactly one
holds in 3/3 seeds, otherwise "does not generalize". Source is one order-independent run (seed 1).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from common import CORRUPTIONS, REPO, h05_select, load_preds, valid_run, ws_root

QUEUE = "p01-c100"
VARIANTS = {"c100_source": "SRC", "c100_norm": "N", "c100_tent_cont": "T", "c100_tent_reset": "TR"}
SEEDS = (1, 2, 3)
SPLIT_SHA256 = "583c74ab281e090a62c4a6da0cb7d257286b79852bf2fd0594be0848a915cdfc"
LABELS_SHA256 = "9185b22b619b6334e3d9864aec5dcb9eb0db8710da91245c0afbe6d4e7db9431"
LAST5 = CORRUPTIONS[10:]


def _paths(ws):
    lab = Path(os.environ.get("TTA_LABELS_C100", ws / "data" / "CIFAR-100-C" / "labels.npy"))
    sp = Path(os.environ.get("TTA_SPLIT_C100", ws / "data" / "splits" / "c100c_s5_seed0.json"))
    if not sp.exists():
        sp = REPO / "workspace" / "data" / "splits" / "c100c_s5_seed0.json"
    return lab, sp


def _runs(ws):
    runs, log = {}, {"total": 0, "smoke": 0, "preflight": 0, "full": 0, "invalid": 0, "rc_nonzero": 0, "sec": 0.0}
    for d in sorted((ws / "runs").glob("2026*")):
        cfg_p = d / "config.json"
        if not cfg_p.exists():
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if cfg.get("kuyruk") != QUEUE:
            continue
        log["total"] += 1
        log[{1: "smoke", 2: "preflight", 3: "full"}[int(cfg.get("asama"))]] += 1
        log["invalid"] += int((d / "GECERSIZ.md").exists())
        if (d / ".done").exists():
            dn = json.loads((d / ".done").read_text())
            log["rc_nonzero"] += int(dn.get("rc") != 0)
            log["sec"] += dn.get("sure_sn", 0.0)
        if int(cfg.get("asama")) == 3 and cfg.get("varyant") in VARIANTS and valid_run(str(d)):
            key = (VARIANTS[cfg["varyant"]], int(cfg["seed"]))
            assert key not in runs, key
            runs[key] = d
    assert sorted(runs) == sorted([("SRC", 1)] + [(k, s) for k in ("N", "T", "TR") for s in SEEDS]), sorted(runs)
    return runs, log


def compute(ws):
    ws = Path(ws)
    lab_p, sp_p = _paths(ws)
    if not lab_p.exists():
        raise SystemExit(f"missing {lab_p}: run  python scripts/download_cifar100c.py --labels-only  (see README)")
    assert hashlib.sha256(lab_p.read_bytes()).hexdigest() == LABELS_SHA256, f"{lab_p}: unexpected SHA-256"
    assert hashlib.sha256(sp_p.read_bytes()).hexdigest() == SPLIT_SHA256, f"{sp_p}: unexpected SHA-256"
    lab = np.load(lab_p)[40000:50000].astype(np.int64)
    sp = json.loads(sp_p.read_text())
    mask = {}
    for b in ("val", "test"):
        m = np.zeros(10000, bool)
        m[sp[b]] = True
        mask[b] = m
    assert mask["val"].sum() == 2000 and mask["test"].sum() == 8000 and not (mask["val"] & mask["test"]).any()
    per_class = {b: np.bincount(lab[mask[b]], minlength=100) for b in mask}
    runs, log = _runs(ws)
    P = {key: {c: load_preds(d, c) for c in CORRUPTIONS} for key, d in runs.items()}

    out = {"runs": log, "split": {b: int(mask[b].sum()) for b in mask},
           "per_class": {b: sorted(set(per_class[b].tolist())) for b in per_class}}
    for b in ("val", "test"):
        m = mask[b]
        src = [100 * (P[("SRC", 1)][c]["pred"] != lab)[m].mean() for c in CORRUPTIONS]
        per = {}
        for s in SEEDS:
            e = {k: [] for k in ("N", "T", "TR", "H05")}
            sel, dis, n5, t5 = [], [], 0, 0
            for c in CORRUPTIONS:
                n, t, r = P[("N", s)][c], P[("T", s)][c], P[("TR", s)][c]
                assert np.array_equal(n["sira"], t["sira"]), (s, c)   # same stream: paired comparison
                h = h05_select(n["ent"], t["ent"], n["pred"], t["pred"])
                st = t["ent"] < n["ent"]
                for k, p in (("N", n["pred"]), ("T", t["pred"]), ("TR", r["pred"]), ("H05", h)):
                    e[k].append(100 * (p != lab)[m].mean())
                sel.append(100 * st[m].mean())
                dis.append(100 * (n["pred"] != t["pred"])[m].mean())
                if c in LAST5:
                    n5 += int(st[m].sum()); t5 += int(m.sum())
            per[s] = {"corr": e, "sel": sel, "mean": {k: float(np.mean(v)) for k, v in e.items()},
                      "sel_mean": float(np.mean(sel)), "dis_mean": float(np.mean(dis)), "last5": 100 * n5 / t5}
        blk = {"SRC": {"mean": float(np.mean(src)), "corr": src}}
        for k in ("N", "T", "TR", "H05"):
            v = np.array([per[s]["mean"][k] for s in SEEDS])
            blk[k] = {"seeds": v.tolist(), "mean": float(v.mean()), "std": float(v.std(ddof=1))}
        for name, ref in (("delta_N", "N"), ("delta_T", "T")):
            v = np.array([per[s]["mean"]["H05"] - per[s]["mean"][ref] for s in SEEDS])
            blk[name] = {"seeds": v.tolist(), "mean": float(v.mean()), "std": float(v.std(ddof=1)), "min": float(v.min()),
                         "max": float(v.max()), "neg": int((v < 0).sum()), "pos": int((v > 0).sum())}
        for name, kk in (("tent_sel", "sel_mean"), ("disagree", "dis_mean"), ("tent_sel_last5_pooled", "last5")):
            v = np.array([per[s][kk] for s in SEEDS])
            blk[name] = {"seeds": v.tolist(), "mean": float(v.mean())}
        blk["corr"] = {c: {k: float(np.mean([per[s]["corr"][k][i] for s in SEEDS])) for k in ("N", "T", "TR", "H05")}
                       | {"sel": float(np.mean([per[s]["sel"][i] for s in SEEDS]))} for i, c in enumerate(CORRUPTIONS)}
        out[b] = blk
    T = out["test"]
    kN, kT = T["delta_N"]["neg"] == 3, T["delta_T"]["neg"] == 3
    out["reading"] = "generalizes" if (kN and kT) else ("partial" if kN != kT else "does not generalize")
    out["expectations"] = {
        "E1": bool(33 <= T["N"]["mean"] <= 38 and T["T"]["mean"] >= 45),
        "E2": bool(T["delta_N"]["pos"] == 3 and 5 <= T["delta_N"]["mean"] <= 25),
        "E3": bool(T["delta_T"]["neg"] == 3),
        "E4": bool(all(x > 90 for x in T["tent_sel_last5_pooled"]["seeds"]))}
    out["tent_better_than_bn"] = [c for c in CORRUPTIONS if T["corr"][c]["T"] < T["corr"][c]["N"]]
    # exploratory (not in the record): corruptions on which H05 is below both single strategies
    out["exploratory_h05_below_both"] = [c for c in CORRUPTIONS if T["corr"][c]["H05"] < min(T["corr"][c]["N"], T["corr"][c]["T"])]
    out["rep"] = {k: float(np.mean([json.loads((runs[(k, s)] / "metrics.json").read_text())["rep_mean_err"]
                                    for s in ((1,) if k == "SRC" else SEEDS)])) for k in ("SRC", "N", "T", "TR")}
    out["run_ids"] = {f"{k}_s{s}": d.name for (k, s), d in sorted(runs.items())}
    return out


def _check_recorded(ws, o):
    """Compare with the recorded output of the manuscript workspace's audit (p01.* keys), when available."""
    p = Path(ws) / "recorded_analysis" / "stats_audit_out.json"
    if not p.exists():
        return None
    V = json.loads(p.read_text(encoding="utf-8")).get("degerler", {})
    names = {"SRC": "SRC", "N": "N", "T": "T", "TR": "TR", "H05": "H05", "delta_N": "delta_N", "delta_T": "delta_T",
             "tent_secim": "tent_sel", "uyusmazlik": "disagree", "tent_secim_son5_havuz": "tent_sel_last5_pooled"}
    n = 0
    for b in ("val", "test"):
        for a, k in names.items():
            key = f"p01.{b}.{a}.ort"
            if key in V:
                assert abs(round(o[b][k]["mean"], 4) - V[key]) < 1e-9, (key, o[b][k]["mean"], V[key])
                n += 1
    for k in ("SRC", "N", "T", "TR"):
        if f"p01.rep.{k}.ort" in V:
            assert abs(round(o["rep"][k], 4) - V[f"p01.rep.{k}.ort"]) < 1e-9, k
            n += 1
    return n


PRETTY = {"gaussian_noise": "Gaussian noise", "shot_noise": "Shot noise", "impulse_noise": "Impulse noise",
          "defocus_blur": "Defocus blur", "glass_blur": "Glass blur", "motion_blur": "Motion blur", "zoom_blur": "Zoom blur",
          "snow": "Snow", "frost": "Frost", "fog": "Fog", "brightness": "Brightness", "contrast": "Contrast",
          "elastic_transform": "Elastic transform", "pixelate": "Pixelate", "jpeg_compression": "JPEG compression"}


def build(ws, put, md_table, f2):
    """Compute, register P01.* numbers with put(), return the Markdown tables S8-S10."""
    o = compute(ws)
    n_rec = _check_recorded(ws, o)
    T = o["test"]
    for k in ("total", "smoke", "preflight", "full", "invalid", "rc_nonzero"):
        put(f"P01.runs.{k}", o["runs"][k])
    put("P01.split.val", o["split"]["val"]); put("P01.split.test", o["split"]["test"])
    put("P01.split.val_per_class", o["per_class"]["val"]); put("P01.split.test_per_class", o["per_class"]["test"])
    for k in ("SRC", "N", "T", "TR"):
        put(f"P01.rep.{k}", o["rep"][k])
    for b in ("val", "test"):
        put(f"P01.{b}.SRC.mean", o[b]["SRC"]["mean"])
        for k in ("N", "T", "TR", "H05", "delta_N", "delta_T"):
            for i, s in enumerate(SEEDS):
                put(f"P01.{b}.{k}.s{s}", o[b][k]["seeds"][i])
            put(f"P01.{b}.{k}.mean", o[b][k]["mean"]); put(f"P01.{b}.{k}.std", o[b][k]["std"])
        for k in ("min", "max", "neg", "pos"):
            put(f"P01.{b}.delta_N.{k}", o[b]["delta_N"][k]); put(f"P01.{b}.delta_T.{k}", o[b]["delta_T"][k])
        for k in ("tent_sel", "disagree", "tent_sel_last5_pooled"):
            for i, s in enumerate(SEEDS):
                put(f"P01.{b}.{k}.s{s}", o[b][k]["seeds"][i])
            put(f"P01.{b}.{k}.mean", o[b][k]["mean"])
    put("P01.test.tent_sel_last5_pooled.min", min(T["tent_sel_last5_pooled"]["seeds"]))
    put("P01.test.tent_sel_last5_pooled.max", max(T["tent_sel_last5_pooled"]["seeds"]))
    for c in CORRUPTIONS:
        for k in ("N", "T", "TR", "H05", "sel"):
            put(f"P01.test.corr.{c}.{k}", T["corr"][c][k])
    put("P01.reading", o["reading"])
    for k, v in o["expectations"].items():
        put(f"P01.expectation.{k}", v)
    put("P01.tent_better_than_bn", o["tent_better_than_bn"])
    put("P01.exploratory.h05_below_both", o["exploratory_h05_below_both"])

    def row(name, k, std=True):
        v = T[k]
        return [name] + [f2(x) for x in v["seeds"]] + [f"{f2(v['mean'])} ({f2(v['std'])})" if std else f2(v["mean"])]

    def sgn(x):
        return ("+" if x > 0 else "") + f2(x)
    rows8 = [["Source"] + [f2(T["SRC"]["mean"])] * 4, row("BN-norm", "N"), row("Tent-continual", "T"),
             row("Tent-reset (informed)", "TR"), row("H05", "H05")]
    for name, k in (("Δ_N", "delta_N"), ("Δ_T", "delta_T")):
        v = T[k]
        rows8.append([name] + [sgn(x) for x in v["seeds"]] + [f"{sgn(v['mean'])} ({f2(v['std'])})"])
    rows8.append(row("H05 selects Tent [%]", "tent_sel", std=False))
    rows8.append(row("Disagreement [%]", "disagree", std=False))
    tables = {"tableS8_c100_pilot": md_table(
        "Table S8 (supp, tab:c100) -- CIFAR-100-C pilot: mean test error over 15 corruptions [%] (8,000 images each)",
        ["", "Seed 1", "Seed 2", "Seed 3", "Mean (std)"], rows8,
        [f"Δ_N = H05 − BN-norm, Δ_T = H05 − Tent-continual [pp]. Reading rule (pre-registered): {o['reading']}. "
         f"Source is one order-independent run. "
         f"Full-stream replication (10,000 images): Source {f2(o['rep']['SRC'])}, BN-norm {f2(o['rep']['N'])}, "
         f"Tent-continual {f2(o['rep']['T'])}, Tent-reset {f2(o['rep']['TR'])}."])}
    rows9 = [[k, PRETTY[c], f2(T["corr"][c]["N"]), f2(T["corr"][c]["T"]), f2(T["corr"][c]["H05"]), f"{T['corr'][c]['sel']:.1f}"]
             for k, c in enumerate(CORRUPTIONS)]
    tables["tableS9_c100_per_corruption"] = md_table(
        "Table S9 (supp, tab:c100boz) -- CIFAR-100-C pilot: per-corruption test error [%] and H05 Tent-selection rate (seeds 1-3)",
        ["k", "Corruption", "BN-norm", "Tent-continual", "H05", "Selects Tent [%]"], rows9,
        [f"Exploratory (not pre-registered): H05 below both single strategies on {', '.join(o['exploratory_h05_below_both'])}."])
    E = o["expectations"]
    def met(b):
        return "met" if b else "not met"
    rows10 = [["E1", "BN-norm ∈ [33, 38]; Tent-continual ≥ 45 (replication check)",
               f"{f2(T['N']['mean'])}; {f2(T['T']['mean'])}", met(E["E1"])],
              ["E2", "Δ_N > 0 in 3/3 seeds, mean in [+5, +25] pp", f"{T['delta_N']['pos']}/3; {sgn(T['delta_N']['mean'])}",
               met(E["E2"])],
              ["E3", "Δ_T < 0 in 3/3 seeds", f"{T['delta_T']['neg']}/3; {sgn(T['delta_T']['mean'])}", met(E["E3"])],
              ["E4", "Tent selection rate > 90% in the last five corruptions (pooled)",
               ", ".join(f2(x) for x in T["tent_sel_last5_pooled"]["seeds"]), met(E["E4"])]]
    tables["tableS10_c100_preregistered"] = md_table(
        "Table S10 (supp, tab:c100onkayit) -- CIFAR-100-C pilot: pre-registered expectations and test measurements",
        ["", "Expectation", "Measured (test)", "Status"], rows10,
        [f"Runs of queue {QUEUE}: {o['runs']['total']} ({o['runs']['smoke']} smoke, {o['runs']['preflight']} pre-flight, "
         f"{o['runs']['full']} full), invalid {o['runs']['invalid']}, non-zero exit {o['runs']['rc_nonzero']}, "
         f"{o['runs']['sec'] / 3600:.2f} GPU-h."
         + (f" Cross-check with the recorded audit output: {n_rec} values identical." if n_rec else "")])
    return tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ws", default=None)
    a = ap.parse_args()
    ws = ws_root(a.ws)
    o = compute(ws)
    T = o["test"]
    print(json.dumps({"reading": o["reading"], "expectations": o["expectations"], "recorded_cross_check": _check_recorded(ws, o),
                      "test_mean": {k: round(T[k]["mean"], 2) for k in ("SRC", "N", "T", "TR", "H05", "delta_N", "delta_T")},
                      "rep": {k: round(v, 2) for k, v in o["rep"].items()}, "runs": o["runs"]}, indent=1))
