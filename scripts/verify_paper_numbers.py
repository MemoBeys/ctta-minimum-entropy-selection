#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify_paper_numbers.py -- compare the quick-reproduction outputs with the numbers printed in the paper.

Checks
  1. every entry of expected_numbers.json (typed by hand from the manuscript and the supplement) against
     outputs/paper_numbers.json (written by analysis/paper_artifacts.py). A number passes when the printed value is a
     correct rounding of the computed value at the printed precision: |computed - printed| <= 0.5 * 10^-d (+1e-9 for
     exact ties), with d the number of printed decimals (for p values in scientific notation, of the mantissa).
     Integers and lists must match exactly; corruption-name lists are compared as sets.
  2. every figure-data file in paper_reference/figure_data/ (the files the manuscript's pgfplots figures read) against
     the regenerated file in outputs/figure_data/: same header, same labels, numbers within 5e-5 (4-decimal files).
  3. every generated TikZ file in paper_reference/figure_tex/ (the Fig. 1 chart of the manuscript, written by the
     manuscript's f0_hero.py) against outputs/figure_tex/: byte-identical.

Exit status 0 only if everything matches; 1 otherwise (each mismatch is printed).
Usage: python scripts/verify_paper_numbers.py [--outputs DIR] [--expected FILE]
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--outputs", default=str(REPO / "outputs"))
ap.add_argument("--expected", default=str(REPO / "expected_numbers.json"))
A = ap.parse_args()

OUT = Path(A.outputs)
EXP = json.loads(Path(A.expected).read_text(encoding="utf-8"))
NUM = json.loads((OUT / "paper_numbers.json").read_text(encoding="utf-8"))


def lookup(key):
    if key.endswith("]"):
        base, idx = key[:-1].split("[")
        return NUM[base][int(idx)]
    return NUM[key]


def half_unit(printed):
    s = printed.lower()
    if "e" in s:
        mant, ex = s.split("e")
        d = len(mant.split(".")[1]) if "." in mant else 0
        return 0.5 * 10 ** (int(ex) - d)
    d = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10 ** (-d)


fails, n_ok = [], 0
for ent in EXP["numbers"]:
    key, printed, where = ent["id"], ent["printed"], ent["where"]
    try:
        got = lookup(key)
    except (KeyError, IndexError, ValueError):
        fails.append(f"MISSING  {key}  (paper: {printed}; {where})")
        continue
    if isinstance(printed, list):
        ok = (sorted(got) == sorted(printed)) if all(isinstance(x, str) for x in printed) else (list(got) == printed)
    elif "." not in printed and "e" not in printed.lower():
        ok = isinstance(got, (int, float)) and float(got) == float(int(printed))
    else:
        ok = isinstance(got, (int, float)) and math.isfinite(got) and abs(float(got) - float(printed)) <= half_unit(printed) + 1e-9
    if ok:
        n_ok += 1
    else:
        fails.append(f"MISMATCH {key}: computed {got!r}, paper prints {printed} ({where})")


def read_dat(p):
    rows = [ln.split() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return rows[0], rows[1:]


ref_dir = REPO / EXP.get("figure_data_reference_dir", "paper_reference/figure_data")
n_files = 0
for ref in sorted(ref_dir.glob("*.dat")):
    new = OUT / "figure_data" / ref.name
    if not new.exists():
        fails.append(f"MISSING  figure data {ref.name}")
        continue
    h1, r1 = read_dat(ref)
    h2, r2 = read_dat(new)
    if h1 != h2 or len(r1) != len(r2):
        fails.append(f"MISMATCH figure data {ref.name}: header/rows differ ({h1} vs {h2}; {len(r1)} vs {len(r2)} rows)")
        continue
    bad = 0
    for a, b in zip(r1, r2):
        for x, y in zip(a, b):
            try:
                if abs(float(x) - float(y)) > 5e-5 + 1e-9:
                    bad += 1
            except ValueError:
                bad += int(x != y)
    if bad:
        fails.append(f"MISMATCH figure data {ref.name}: {bad} cells differ")
    else:
        n_files += 1

tex_dir = REPO / EXP.get("figure_tex_reference_dir", "paper_reference/figure_tex")
n_tex, refs_tex = 0, sorted(tex_dir.glob("*.tex")) if tex_dir.exists() else []
for ref in refs_tex:
    new = OUT / "figure_tex" / ref.name
    if not new.exists():
        fails.append(f"MISSING  figure TikZ {ref.name}")
    elif new.read_bytes() != ref.read_bytes():
        fails.append(f"MISMATCH figure TikZ {ref.name}: not byte-identical")
    else:
        n_tex += 1

print(f"numbers: {n_ok}/{len(EXP['numbers'])} match the paper at printed precision")
print(f"figure-data files: {n_files}/{len(list(ref_dir.glob('*.dat')))} match the manuscript's pgfplots data")
print(f"figure TikZ files: {n_tex}/{len(refs_tex)} byte-identical to the manuscript's")
for f in fails:
    print("  " + f)
if fails:
    print(f"FAILED: {len(fails)} problem(s)")
    sys.exit(1)
print("ALL CHECKS PASSED")
