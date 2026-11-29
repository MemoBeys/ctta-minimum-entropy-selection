#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fetch_recorded_outputs.py -- download (or take a local copy of) the Zenodo archive of recorded run outputs,
extract it safely and verify every file against its MANIFEST.sha256.

Archive: ctta-h05-recorded-outputs-v1.tar.gz, Zenodo DOI 10.5281/zenodo.24655128 (downloaded by default).
After extraction <dest> contains runs/, sonuclar/, recorded_analysis/, README_zenodo.md, SANITIZATION.json and
MANIFEST.sha256 (the archive's top-level folder is stripped).

Usage
  python scripts/fetch_recorded_outputs.py --archive PATH/ctta-h05-recorded-outputs-v1.tar.gz [--dest DIR]
  python scripts/fetch_recorded_outputs.py --url https://zenodo.org/records/<id>/files/ctta-h05-recorded-outputs-v1.tar.gz
  python scripts/fetch_recorded_outputs.py --verify-only [--dest DIR]
<dest> defaults to $TTA_WS (TTA_WS defaults to <repo>/workspace).
If a file <archive>.sha256 is present (or --sha256 is given) the archive itself is checked first.
"""
import argparse
import hashlib
import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NAME = "ctta-h05-recorded-outputs-v1"
ZENODO_URL = "https://zenodo.org/records/24655128/files/ctta-h05-recorded-outputs-v1.tar.gz?download=1"   # Zenodo record 10.5281/zenodo.24655128


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify_manifest(dest):
    man = dest / "MANIFEST.sha256"
    if not man.exists():
        sys.exit(f"{man} not found")
    n, bad = 0, []
    for line in man.read_text(encoding="utf-8").splitlines():
        h, rel = line.split("  ", 1)
        p = dest / rel
        n += 1
        if not p.exists() or sha256(p) != h:
            bad.append(rel)
    print(f"MANIFEST: {n - len(bad)}/{n} files OK")
    for b in bad[:20]:
        print("  FAILED", b)
    return not bad


def safe_extract(tgz, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        members = []
        for m in tf.getmembers():
            parts = Path(m.name).parts
            if m.name.startswith("/") or ".." in parts or not (m.isfile() or m.isdir()):
                sys.exit(f"refusing unsafe archive member {m.name!r}")
            if not parts or parts[0] != NAME:
                sys.exit(f"unexpected archive layout ({m.name!r})")
            if len(parts) == 1:
                continue
            m.name = str(Path(*parts[1:]))
            members.append(m)
        clash = [m.name for m in members if m.isfile() and (dest / m.name).exists()]
        if clash:
            sys.exit(f"{dest} already contains files from the archive (e.g. {clash[0]}); use an empty destination")
        tf.extractall(dest, members=members)
    print(f"extracted {sum(m.isfile() for m in members)} files into {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", help="local copy of the .tar.gz")
    ap.add_argument("--url", help="download URL of the .tar.gz (default: the Zenodo record, once published)")
    ap.add_argument("--sha256", help="expected SHA-256 of the .tar.gz")
    ap.add_argument("--dest", default=os.environ.get("TTA_WS", str(REPO / "workspace")))
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest).expanduser().resolve()
    if a.verify_only:
        sys.exit(0 if verify_manifest(dest) else 1)
    if a.archive:
        tgz = Path(a.archive).expanduser().resolve()
    else:
        url = a.url or ZENODO_URL
        if url.startswith("<"):
            sys.exit("the Zenodo record is not published yet: download the archive manually and use --archive")
        tgz = Path(tempfile.mkdtemp(prefix="ctta_dl_")) / f"{NAME}.tar.gz"
        print(f"downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "ctta-h05-repro/1.0 (python-urllib)"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tgz, "wb") as f:
            for b in iter(lambda: r.read(1 << 22), b""):
                f.write(b)
    expected = a.sha256
    side = Path(str(tgz) + ".sha256")
    if not expected and side.exists():
        expected = side.read_text().split()[0]
    if expected:
        got = sha256(tgz)
        if got != expected:
            sys.exit(f"archive SHA-256 mismatch: {got} (expected {expected})")
        print(f"archive SHA-256 OK ({got})")
    safe_extract(tgz, dest)
    if not verify_manifest(dest):
        sys.exit(1)


if __name__ == "__main__":
    main()
