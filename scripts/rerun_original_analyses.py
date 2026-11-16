#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""rerun_original_analyses.py -- re-run the ORIGINAL offline analysis scripts (verbatim copies in workspace/) on the
recorded runs and compare their outputs with the archived result files (sonuclar/*.json|csv). No GPU.

The original scripts locate their workspace from their own file location, so this tool builds a scratch workspace:
  <work>/scripts, <work>/varyantlar   copies of <repo>/workspace/{scripts,varyantlar} (byte-identical)
  <work>/runs                          symlink to <TTA_WS>/runs (read only; the scripts never write there)
  <work>/data/CIFAR-10-C/labels.npy    symlink to the labels file; <work>/data/splits copied from the repository
  <work>/data/CIFAR-100-C/labels.npy   symlink to the CIFAR-100-C labels (pilot P01; env TTA_LABELS_C100)
  <work>/hipotezler                    copy of <repo>/preregistration/cards_original (sec_offline.py hashes H05.md)
  <work>/sonuclar, <work>/gunluk       empty; the scripts write their results (and the test-lock log) here
and runs, in the original order:
  H01  varyantlar/H01_sinyal/sinyal_olc.py              -> H01-sinyal.csv, H01-ozet.json
  H05  varyantlar/H05_ornek_minent/sec_offline.py       -> H05-sonuc.json, H05-sonuc.csv
  H03  varyantlar/H03_bnkayma/analiz.py --hizalama-yok  -> H03-sinyal.csv, H03-ozet.json, H03-olaylar.csv
       (--hizalama-yok skips only an image-level re-computation of the layer-0 shift that needs the CIFAR-10-C images
        and the model checkpoint; that section of H03-ozet.json is therefore not compared)
  KT01 varyantlar/KT01_ters/analiz.py                   -> KT01-ozet.json, KT01-kirilim.csv, H05-sonuc-ters.json
  D01  varyantlar/D01_dogrulama/analiz.py val            -> D01-val.json
  K5   varyantlar/D01_dogrulama/analiz.py test --kilit-ac -> K5-test.json  (the single test evaluation, re-executed)
  R01  varyantlar/R01_hakem/analiz.py                   -> R01-hakem-val.json
  K3.5 scripts/hata_kirilim.py                          -> hata-kirilim.csv
  P01  varyantlar/P01_c100/p01_analiz.py kapi           -> P01-kapi.json  (CIFAR-100-C pilot: replication gate)
  P01t varyantlar/P01_c100/p01_analiz.py test --kilit-ac -> P01-test.json, P01-test.csv (the pilot's single test
       evaluation, re-executed; the script SHA-256 is the one recorded in preregistration/test-lock.log)
Comparison: numbers within 1e-9 (relative 1e-9 for large values); script SHA-256 fields must match (the copies in
workspace/ are byte-identical to the scripts that wrote the archive). Timestamps, durations and
absolute paths (reduced to run-directory names) are ignored. Exit status 1 on any difference.

Usage: python scripts/rerun_original_analyses.py [--ws DIR] [--work DIR] [--keep]
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ws", default=os.environ.get("TTA_WS", str(REPO / "workspace")),
                help="workspace with runs/, sonuclar/ (archived results) and data/CIFAR-10-C/labels.npy")
ap.add_argument("--work", default=None, help="scratch directory (default: a new temporary directory)")
ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
A = ap.parse_args()

WS = Path(A.ws).expanduser().resolve()
LABELS = Path(os.environ.get("TTA_LABELS", WS / "data" / "CIFAR-10-C" / "labels.npy"))
LABELS100 = Path(os.environ.get("TTA_LABELS_C100", WS / "data" / "CIFAR-100-C" / "labels.npy"))
for p in (WS / "runs", WS / "sonuclar", LABELS, LABELS100):
    if not p.exists():
        sys.exit(f"missing {p} (extract the recorded-outputs archive and fetch the labels first; see README)")
WORK = Path(A.work).resolve() if A.work else Path(tempfile.mkdtemp(prefix="ctta_rerun_"))
if WORK.exists() and any(WORK.iterdir()):
    sys.exit(f"{WORK} is not empty")
WORK.mkdir(parents=True, exist_ok=True)
shutil.copytree(REPO / "workspace" / "scripts", WORK / "scripts")
shutil.copytree(REPO / "workspace" / "varyantlar", WORK / "varyantlar")
(WORK / "data" / "CIFAR-10-C").mkdir(parents=True)
(WORK / "data" / "CIFAR-10-C" / "labels.npy").symlink_to(LABELS)
(WORK / "data" / "CIFAR-100-C").mkdir(parents=True)
(WORK / "data" / "CIFAR-100-C" / "labels.npy").symlink_to(LABELS100)
shutil.copytree(REPO / "workspace" / "data" / "splits", WORK / "data" / "splits")
# sec_offline.py records the SHA-256 of the H05 card it implements -> provide the verbatim cards
shutil.copytree(REPO / "preregistration" / "cards_original", WORK / "hipotezler")
(WORK / "runs").symlink_to(WS / "runs", target_is_directory=True)
(WORK / "sonuclar").mkdir()
(WORK / "gunluk").mkdir(exist_ok=True)

STEPS = [("H01", ["varyantlar/H01_sinyal/sinyal_olc.py"]),
         ("H05", ["varyantlar/H05_ornek_minent/sec_offline.py"]),
         ("H03", ["varyantlar/H03_bnkayma/analiz.py", "--hizalama-yok"]),
         ("KT01", ["varyantlar/KT01_ters/analiz.py"]),
         ("D01", ["varyantlar/D01_dogrulama/analiz.py", "val"]),
         ("K5", ["varyantlar/D01_dogrulama/analiz.py", "test", "--kilit-ac"]),
         ("R01", ["varyantlar/R01_hakem/analiz.py"]),
         ("K3.5", ["scripts/hata_kirilim.py"]),
         ("P01", ["varyantlar/P01_c100/p01_analiz.py", "kapi"]),
         ("P01t", ["varyantlar/P01_c100/p01_analiz.py", "test", "--kilit-ac"])]
for name, cmd in STEPS:
    print(f"[rerun] {name}: python {' '.join(cmd)}", flush=True)
    r = subprocess.run([sys.executable, "-W", "ignore", *cmd], cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (WORK / f"log_{name}.txt").write_text(r.stdout, encoding="utf-8")
    if r.returncode != 0:
        print(r.stdout[-3000:])
        sys.exit(f"[rerun] step {name} failed (rc={r.returncode}); log in {WORK}")

IGNORE_KEYS = {"zaman", "sure", "sure_sn", "sure_bellek", "gecen_sn", "hizalama_denetimi",
               "python", "numpy", "scipy", "platform", "makine", "cwd",
               "sinyal_maliyet_us_per_batch"}  # wall-clock timing of the signal computation (H01)


def norm_str(s):
    # absolute run paths -> run-directory name; other absolute paths -> basename
    if "/" in s and ("runs/" in s or s.startswith("/") or s.startswith("<")):
        return s.rstrip("/").split("/")[-1]
    return s


def cmp(a, b, path, diffs):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE_KEYS:
                continue
            if k not in a or k not in b:
                diffs.append(f"{path}.{k}: present only in {'archive' if k in a else 'rerun'}")
                continue
            cmp(a[k], b[k], f"{path}.{k}", diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            cmp(x, y, f"{path}[{i}]", diffs)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            diffs.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (a == b or (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))):
            diffs.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, str) and isinstance(b, str):
        if norm_str(a) != norm_str(b):
            diffs.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")


def load_csv(p):
    with open(p, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    out = []
    for r in rows:
        rr = []
        for x in r:
            try:
                rr.append(float(x))
            except ValueError:
                rr.append(norm_str(x))
        out.append(rr)
    return out


FILES = ["H01-sinyal.csv", "H01-ozet.json", "H05-sonuc.json", "H05-sonuc.csv", "H03-sinyal.csv", "H03-ozet.json",
         "H03-olaylar.csv", "KT01-ozet.json", "KT01-kirilim.csv", "H05-sonuc-ters.json", "D01-val.json", "K5-test.json",
         "R01-hakem-val.json", "hata-kirilim.csv", "P01-kapi.json", "P01-test.json", "P01-test.csv"]
total = 0
for fn in FILES:
    arch, new = WS / "sonuclar" / fn, WORK / "sonuclar" / fn
    diffs = []
    if not new.exists():
        diffs.append("not produced")
    elif fn.endswith(".json"):
        cmp(json.loads(arch.read_text(encoding="utf-8")), json.loads(new.read_text(encoding="utf-8")), fn, diffs)
    else:
        cmp(load_csv(arch), load_csv(new), fn, diffs)
    total += len(diffs)
    print(f"[compare] {fn}: {'identical (numbers within 1e-9)' if not diffs else f'{len(diffs)} difference(s)'}")
    for d in diffs[:20]:
        print("    " + d)
if not A.keep and not A.work:
    shutil.rmtree(WORK)
else:
    print(f"[rerun] scratch workspace kept at {WORK}")
if total:
    print(f"FAILED: {total} difference(s)")
    sys.exit(1)
print("ALL ORIGINAL ANALYSIS OUTPUTS REPRODUCED")
