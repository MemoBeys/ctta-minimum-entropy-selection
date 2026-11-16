#!/usr/bin/env bash
# setup_tent.sh -- install the third-party pieces needed for the GPU runs (not needed for the quick reproduction).
#
#  1. Official Tent code (Wang et al., ICLR 2021), https://github.com/DequanWang/tent, pinned to commit
#     e9e926a668d85244c66a6d5c006efbd2b82e83e8, cloned to workspace/rakip/tent. The Tent code is NOT modified:
#     every wrapper (gradient checkpointing, per-sample logging, seeded within-corruption order, continual protocol,
#     reversed order, BN-shift logging) lives in workspace/scripts/rakip_kos.py (see workspace/README.md).
#     The script checks the commit and that the working tree is clean.
#  2. RobustBench "Standard" WRN-28-10 checkpoint (CIFAR-10, corruptions threat model) to
#     workspace/rakip/models/cifar10/corruptions/Standard.pt, verified by SHA-256. RobustBench@37bdaf4's own Google
#     Drive downloader saved an HTML warning page instead of the 278 MB file, so the same Drive id is fetched directly;
#     robustbench.load_model() then finds the file and skips its own download.
#  3. CIFAR-100-C pilot only (config 12_P01_cifar100c_pilot): the RobustBench Hendrycks2020AugMix_ResNeXt checkpoint
#     (CIFAR-100, corruptions) at workspace/rakip/models/cifar100/corruptions/Hendrycks2020AugMix_ResNeXt.pt. In the
#     study it was fetched by robustbench.load_model() on first use; its SHA-256 (ce86bde2…3d78, 27,737,682 bytes) is
#     recorded in every pilot metrics.json and checked here when the file is present.
#
# Usage: bash scripts/setup_tent.sh            (run from anywhere; needs git and curl)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WSDIR="$ROOT/workspace"
TENT_COMMIT=e9e926a668d85244c66a6d5c006efbd2b82e83e8
CKPT_SHA256=6ed1c75dad63e8ebdbef365020dd1a7eee5e79cf8a1438bd3bdc3b9c7aab3d44
GDRIVE_ID=1t98aEuzeTL8P7Kpd5DIrCoCL21BNZUhC

mkdir -p "$WSDIR/rakip"
if [ ! -d "$WSDIR/rakip/tent/.git" ]; then
  git clone https://github.com/DequanWang/tent "$WSDIR/rakip/tent"
fi
git -C "$WSDIR/rakip/tent" checkout --quiet "$TENT_COMMIT"
test "$(git -C "$WSDIR/rakip/tent" rev-parse HEAD)" = "$TENT_COMMIT"
test -z "$(git -C "$WSDIR/rakip/tent" status --porcelain)" || { echo "workspace/rakip/tent has local changes" >&2; exit 1; }
echo "Tent @ $TENT_COMMIT: OK (unmodified)"

CK="$WSDIR/rakip/models/cifar10/corruptions/Standard.pt"
mkdir -p "$(dirname "$CK")"
if [ ! -f "$CK" ]; then
  curl -L --fail -o "$CK" "https://drive.usercontent.google.com/download?id=${GDRIVE_ID}&export=download&confirm=t"
fi
echo "${CKPT_SHA256}  $CK" | sha256sum -c -

CK100="$WSDIR/rakip/models/cifar100/corruptions/Hendrycks2020AugMix_ResNeXt.pt"
CKPT100_SHA256=ce86bde2485fbc74ae90186bcb73d294af6c6fe587205b700eb1b4a20e783d78
if [ -f "$CK100" ]; then
  echo "${CKPT100_SHA256}  $CK100" | sha256sum -c -
else
  echo "CIFAR-100-C pilot model not present (downloaded by robustbench.load_model() on the first pilot run; expected SHA-256 ${CKPT100_SHA256})"
fi
