#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_recorded_outputs_archive.py -- (maintainers only) assemble the Zenodo archive of recorded run outputs.

This documents exactly how the archive was produced and sanitized. It is NOT needed to reproduce the paper.

Copied from the experiment workspace (--src-ws):
  runs/<run_id>/  preds_*.npy, bnstat_*.npy, bnstat_meta.json, metrics.json, test_kilitli.json, progress.json, .done,
                  GECERSIZ.md (invalid-run marker, verbatim), config.json (sanitized), stdout.log (sanitized)
                  -- every run directory, valid or invalid; process files (.heartbeat, .pid) are omitted
  runs/kuyruklar/ queue launch/finish records (*.baslat.json sanitized, *.KUYRUK.done)
  sonuclar/       all *.json and *.csv result files (sanitized where they contain paths); notes (*.md, *.diff) omitted
Optional extra files:
  evidence/evidence.json                (--evidence) evidence ledger used for the manuscript tables/figures (sanitized)
  recorded_analysis/stats_audit_out.json (--audit)   recorded output of analysis/stats_audit.py (sanitized)

Sanitization (text files only; binary .npy files and metrics.json/test_kilitli.json/.done/progress.json are copied
byte-for-byte and the script asserts they contain no absolute path):
  * the absolute path of the experiment workspace  -> "<WS_D>"
  * the absolute path of the manuscript workspace  -> "<WS_M>"   (--ws-m)
  * the user's home directory                      -> "<HOME>"
  * the host name recorded by the queue runner     -> "<HOST>"
Every substitution is logged per file (count, original SHA-256, sanitized SHA-256) in SANITIZATION.json, and the
script fails if any of the original strings survives. Tar headers carry no user/group names (uid/gid 0, names empty).

Usage:
  python scripts/maintainer/build_recorded_outputs_archive.py --src-ws PATH --ws-m PATH --evidence PATH --audit PATH \
      --out-dir PATH [--name ctta-h05-recorded-outputs-v1]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src-ws", required=True)
ap.add_argument("--ws-m", required=True, help="manuscript workspace (only its absolute path is redacted)")
ap.add_argument("--evidence", default=None)
ap.add_argument("--audit", default=None)
ap.add_argument("--readme", default=None, help="README_zenodo.md to place at the archive root")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--name", default="ctta-h05-recorded-outputs-v1")
A = ap.parse_args()

SRC = Path(A.src_ws).resolve()
OUTD = Path(A.out_dir).resolve()
STAGE = OUTD / A.name
if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)

HOSTS = set()
for cfg in SRC.glob("runs/*/config.json"):
    h = json.loads(cfg.read_text(encoding="utf-8")).get("makine")
    if h:
        HOSTS.add(h)
for b in SRC.glob("runs/kuyruklar/*.baslat.json"):
    h = json.loads(b.read_text(encoding="utf-8")).get("makine")
    if h:
        HOSTS.add(h)
SUBS = [(str(SRC), "<WS_D>"), (str(Path(A.ws_m).resolve()), "<WS_M>"), (str(Path.home()), "<HOME>")]
SUBS += [(h, "<HOST>") for h in sorted(HOSTS, key=len, reverse=True)]
FORBIDDEN = [s for s, _ in SUBS] + [Path.home().name]
LOG = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copy_verbatim(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    if dst.suffix != ".npy":
        txt = dst.read_bytes().decode("utf-8", errors="ignore")
        bad = [f for f in FORBIDDEN if f in txt]
        assert not bad, f"{src} must be copied verbatim but contains {len(bad)} private string(s)"


def copy_sanitized(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    txt = Path(src).read_text(encoding="utf-8")
    counts = {}
    for old, new in SUBS:
        n = txt.count(old)
        if n:
            txt = txt.replace(old, new)
            counts[new] = counts.get(new, 0) + n
    for f in FORBIDDEN:
        assert f not in txt, f"private string survived in {src}"
    dst.write_text(txt, encoding="utf-8")
    st = os.stat(src)
    os.utime(dst, (st.st_atime, st.st_mtime))
    rel = str(dst.relative_to(STAGE))
    if counts:
        LOG[rel] = {"substitutions": counts, "original_sha256": sha(src), "sanitized_sha256": sha(dst)}


VERBATIM_RUN = re.compile(r"^(preds_.*\.npy|bnstat_.*\.npy|bnstat_meta\.json|metrics\.json|test_kilitli\.json|"
                          r"progress\.json|\.done|GECERSIZ\.md)$")
SANITIZE_RUN = {"config.json", "stdout.log"}
skipped = set()
for d in sorted(SRC.glob("runs/2026*")):
    for f in sorted(d.iterdir()):
        dst = STAGE / "runs" / d.name / f.name
        if VERBATIM_RUN.match(f.name):
            copy_verbatim(f, dst)
        elif f.name in SANITIZE_RUN:
            copy_sanitized(f, dst)
        else:
            skipped.add(f.name)
for f in sorted((SRC / "runs" / "kuyruklar").iterdir()):
    copy_sanitized(f, STAGE / "runs" / "kuyruklar" / f.name)
for f in sorted((SRC / "sonuclar").iterdir()):
    if f.suffix in (".json", ".csv"):
        copy_sanitized(f, STAGE / "sonuclar" / f.name)
    else:
        skipped.add(f"sonuclar/*{f.suffix}")
if A.evidence:
    copy_sanitized(A.evidence, STAGE / "evidence" / "evidence.json")
if A.audit:
    copy_sanitized(A.audit, STAGE / "recorded_analysis" / "stats_audit_out.json")
if A.readme:
    shutil.copy2(A.readme, STAGE / "README_zenodo.md")

(STAGE / "SANITIZATION.json").write_text(json.dumps(
    {"rule": "literal string substitution; numbers and all other bytes unchanged",
     "placeholders": {"<WS_D>": "absolute path of the experiment workspace", "<WS_M>": "absolute path of the manuscript "
                      "workspace", "<HOME>": "home directory", "<HOST>": "machine host name"},
     "omitted_file_types": sorted(skipped), "files": LOG}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

files = sorted(p for p in STAGE.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
with open(STAGE / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
    for p in files:
        fh.write(f"{sha(p)}  {p.relative_to(STAGE)}\n")


def scrub(ti):
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    return ti


tgz = OUTD / f"{A.name}.tar.gz"
with tarfile.open(tgz, "w:gz", format=tarfile.PAX_FORMAT) as tf:
    for p in [STAGE] + sorted(STAGE.rglob("*")):
        tf.add(p, arcname=str(p.relative_to(OUTD)), recursive=False, filter=scrub)
(OUTD / f"{A.name}.tar.gz.sha256").write_text(f"{sha(tgz)}  {tgz.name}\n", encoding="utf-8")
print(f"{len(files) + 1} files staged in {STAGE}; archive {tgz} ({tgz.stat().st_size / 2**20:.1f} MiB)")
print(f"sanitized files: {len(LOG)}; omitted file types: {sorted(skipped)}")
