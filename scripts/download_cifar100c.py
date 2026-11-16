#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""download_cifar100c.py -- fetch CIFAR-100-C (CIFAR-100-C pilot, record P01) from its official Zenodo record and verify it.

Source: Hendrycks & Dietterich, "CIFAR-100-C", Zenodo record 3555552, DOI 10.5281/zenodo.3555552 (CC BY 4.0).
Reference checksums: workspace/data/CIFAR-100-C.sha256 (SHA-256 of the 20 extracted .npy files, recorded when the data
were first downloaded for the pilot; workspace/data/c100c_manifest.json) and the MD5 published on Zenodo for
CIFAR-100-C.tar. Same interface as scripts/download_cifar10c.py.

Modes
  (default)       download CIFAR-100-C.tar (2.92 GB, resumable), check size + MD5, extract CIFAR-100-C/*.npy into
                  <dest>/CIFAR-100-C/, verify every file by SHA-256. Needed for the full (GPU) reproduction.
  --labels-only   fetch ONLY CIFAR-100-C/labels.npy (50,128 bytes) with an HTTP range request into the tar on Zenodo and
                  verify its SHA-256. This is all the quick (CPU) reproduction of the pilot needs.
  --verify-only   download nothing; verify the SHA-256 of the files already in <dest>/CIFAR-100-C/ (missing files are
                  reported; exit status 1 if any present file mismatches or, with --require-all, any file is missing).

<dest> defaults to $TTA_WS/data (TTA_WS defaults to <repo>/workspace).
Usage: python scripts/download_cifar100c.py [--labels-only | --verify-only [--require-all]] [--dest DIR]
"""
import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content"
TAR_SIZE = 2918473216
TAR_MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"
# byte range of the member CIFAR-100-C/labels.npy inside CIFAR-100-C.tar (offset of its data block, size)
LABELS_OFFSET, LABELS_SIZE = 307202560, 50128
UA = {"User-Agent": "ctta-h05-repro/1.0 (python-urllib; CIFAR-100-C fetch)"}


def ref_hashes():
    out = {}
    for line in (REPO / "workspace" / "data" / "CIFAR-100-C.sha256").read_text().splitlines():
        h, name = line.split()
        out[name] = h
    return out


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify(dirp, require_all=False):
    ref = ref_hashes()
    bad, missing = [], []
    for name, h in sorted(ref.items()):
        p = dirp / name
        if not p.exists():
            missing.append(name)
            continue
        got = sha256(p)
        print(f"{'OK      ' if got == h else 'MISMATCH'} {name}")
        if got != h:
            bad.append(name)
    if missing:
        print(f"missing ({len(missing)}): {', '.join(missing)}")
    ok = not bad and (not require_all or not missing)
    print(f"verified {len(ref) - len(missing) - len(bad)}/{len(ref)} files; mismatches: {len(bad)}")
    return ok


def labels_only(dirp):
    req = urllib.request.Request(URL, headers={**UA, "Range": f"bytes={LABELS_OFFSET}-{LABELS_OFFSET + LABELS_SIZE - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            sys.exit(f"server did not honour the range request (HTTP {r.status}); use the full download instead")
        data = r.read()
    h = hashlib.sha256(data).hexdigest()
    if len(data) != LABELS_SIZE or h != ref_hashes()["labels.npy"]:
        sys.exit(f"labels.npy checksum mismatch ({len(data)} bytes, sha256 {h})")
    dirp.mkdir(parents=True, exist_ok=True)
    (dirp / "labels.npy").write_bytes(data)
    print(f"labels.npy OK ({LABELS_SIZE} bytes, sha256 {h}) -> {dirp / 'labels.npy'}")


def full(dest):
    tar = dest / "CIFAR-100-C.tar"
    dest.mkdir(parents=True, exist_ok=True)
    have = tar.stat().st_size if tar.exists() else 0
    if have < TAR_SIZE:
        req = urllib.request.Request(URL, headers={**UA, **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(req, timeout=300) as r, open(tar, "ab" if have else "wb") as f:
            if have and r.status != 206:
                sys.exit("server refused to resume; delete the partial CIFAR-100-C.tar and retry")
            done = have
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
                done += len(b)
                print(f"\r{done / 2**30:.2f} / {TAR_SIZE / 2**30:.2f} GiB", end="", flush=True)
        print()
    if tar.stat().st_size != TAR_SIZE:
        sys.exit(f"unexpected size {tar.stat().st_size} (expected {TAR_SIZE})")
    md5 = hashlib.md5()
    with open(tar, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            md5.update(b)
    if md5.hexdigest() != TAR_MD5:
        sys.exit(f"MD5 mismatch: {md5.hexdigest()} (expected {TAR_MD5})")
    print("CIFAR-100-C.tar size and MD5 OK; extracting")
    with tarfile.open(tar) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.startswith("CIFAR-100-C/")
                   and m.name.endswith(".npy") and ".." not in m.name and not m.name.startswith("/")]
        tf.extractall(dest, members=members)
    if not verify(dest / "CIFAR-100-C", require_all=True):
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ws = Path(os.environ.get("TTA_WS", REPO / "workspace"))
    ap.add_argument("--dest", default=str(ws / "data"), help="data directory (CIFAR-100-C/ is created inside)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--labels-only", action="store_true")
    g.add_argument("--verify-only", action="store_true")
    ap.add_argument("--require-all", action="store_true", help="with --verify-only: fail if any file is missing")
    a = ap.parse_args()
    dest = Path(a.dest).expanduser().resolve()
    if a.verify_only:
        sys.exit(0 if verify(dest / "CIFAR-100-C", a.require_all) else 1)
    if a.labels_only:
        labels_only(dest / "CIFAR-100-C")
    else:
        full(dest)


if __name__ == "__main__":
    main()
