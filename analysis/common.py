# -*- coding: utf-8 -*-
"""Shared helpers for the public reproduction scripts (paper_artifacts.py, selectors.py).

Path resolution (all overridable):
  TTA_WS      workspace root that holds runs/ and sonuclar/ (the extracted Zenodo archive);
              default <repo>/workspace
  TTA_LABELS  CIFAR-10-C labels.npy; default <TTA_WS>/data/CIFAR-10-C/labels.npy
  TTA_SPLIT   val/test split; default <TTA_WS>/data/splits/c10c_s5_seed0.json, falling back to the
              versioned copy <repo>/workspace/data/splits/c10c_s5_seed0.json

Run selection is identical to the original analysis scripts (workspace/varyantlar/D01_dogrulama/analiz.py and
analysis/stats_audit.py): a run is used when it has a .done stamp with rc == 0, no GECERSIZ.md ("invalid") marker,
and its config.json names the expected variant ("varyant") and queue ("kuyruk").
"""
import glob
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Official CIFAR-10-C order of the Tent configuration (stream positions k = 0..14).
CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
               "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
               "jpeg_compression"]
REVERSED = CORRUPTIONS[::-1]
SHORT = {"gaussian_noise": "gauss", "shot_noise": "shot", "impulse_noise": "impul", "defocus_blur": "defoc",
         "glass_blur": "glass", "motion_blur": "motn", "zoom_blur": "zoom", "snow": "snow", "frost": "frost",
         "fog": "fog", "brightness": "brit", "contrast": "contr", "elastic_transform": "elast",
         "pixelate": "pixel", "jpeg_compression": "jpeg"}
# Queues whose runs form the main 7-seed comparison (same list as the original scripts).
MAIN_QUEUES = ["k3-baseline", "k3-baseline-devam", "d01-h05-dogrulama", "d01b-tent-reset"]


def ws_root(cli=None):
    return Path(cli or os.environ.get("TTA_WS", REPO / "workspace")).expanduser().resolve()


def labels_path(ws):
    return Path(os.environ.get("TTA_LABELS", ws / "data" / "CIFAR-10-C" / "labels.npy"))


def split_path(ws):
    p = Path(os.environ.get("TTA_SPLIT", ws / "data" / "splits" / "c10c_s5_seed0.json"))
    return p if p.exists() else REPO / "workspace" / "data" / "splits" / "c10c_s5_seed0.json"


def load_labels(ws):
    """Severity-5 labels (rows 40000:50000 of CIFAR-10-C labels.npy)."""
    return np.load(labels_path(ws))[40000:50000].astype(np.int64)


def load_masks(ws):
    sp = json.loads(split_path(ws).read_text())
    masks = {}
    for k in ("val", "test"):
        m = np.zeros(10000, bool)
        m[sp[k]] = True
        masks[k] = m
    assert masks["val"].sum() == 2000 and masks["test"].sum() == 8000 and not (masks["val"] & masks["test"]).any()
    return masks


def valid_run(d):
    if not os.path.exists(d + "/.done") or os.path.exists(d + "/GECERSIZ.md"):
        return False
    return json.load(open(d + "/.done")).get("rc") == 0


def select_runs(ws, variant, queues):
    """{seed: run_dir} for valid runs of `variant` launched from one of `queues`."""
    out = {}
    for d in sorted(glob.glob(str(ws / "runs" / "2026*"))):
        if not valid_run(d):
            continue
        c = json.load(open(d + "/config.json"))
        if c.get("varyant") == variant and c.get("kuyruk") in queues:
            out[int(c["seed"])] = d
    return out


def all_runs(ws):
    return sorted(glob.glob(str(ws / "runs" / "2026*")))


def load_preds(run_dir, corruption):
    """Structured array in ORIGINAL image order: pred (u1), maxp (f2), ent (f2), sira (u2 = stream position)."""
    return np.load(Path(run_dir) / f"preds_{corruption}.npy")


# ----------------------------------------------------------------------------------------------- selectors
def h05_select(ent_n, ent_t, pred_n, pred_t):
    """H05 (pre-registered, fixed): report Tent-continual iff its entropy is STRICTLY lower, otherwise BN-norm
    (ties go to BN-norm). Uses only the two strategies' outputs for the same sample."""
    return np.where(ent_t < ent_n, pred_t, pred_n)


def a01b_select(maxp_n, maxp_t, pred_n, pred_t):
    """A01b ablation: maximum-softmax-probability comparison (ties go to BN-norm)."""
    return np.where(maxp_t > maxp_n, pred_t, pred_n)


def a01a_select(ent_n, ent_t, pred_n, pred_t, seed, k):
    """A01a control: rate-matched random selection. The per-(seed, corruption) rate is H05's Tent selection rate
    over all 10,000 images; one Bernoulli draw per sample from default_rng([seed, k, 2026]) (k = official index)."""
    rate = (ent_t < ent_n).mean()
    take_t = np.random.default_rng([seed, k, 2026]).random(len(pred_n)) < rate
    return np.where(take_t, pred_t, pred_n)


def position_only_select(pred_n, pred_t, corruption, order=CORRUPTIONS, n_first=3):
    """Position-only control (uses stream position/boundaries): Tent-continual for the first three corruptions of
    the stream, BN-norm afterwards."""
    return pred_t if corruption in order[:n_first] else pred_n
