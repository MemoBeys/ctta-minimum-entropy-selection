"""P01 veri hazırlama: CIFAR-100-C bütünlük (MD5), güvenli açma, .npy SHA-256, şiddet-5 split (seed=0), manifest.

Yöntem scripts/veri_hazirla.py ile aynıdır (default_rng(0); her sınıf için o sınıfın şiddet-5 indeksleri permütasyon,
ilk K -> val, kalan -> test; sıralı). CIFAR-100: 100 sınıf × 100 örnek → K = 20 (val 2000 / test 8000).

Çalıştırma (WS kökünden):  env/.venv/bin/python -I scripts/veri_hazirla_c100.py --tar data/indirme_c100c/CIFAR-100-C.tar
Çıktılar: data/CIFAR-100-C/, data/CIFAR-100-C.sha256, data/splits/c100c_s5_seed0.json, data/c100c_manifest.json
Test indekslerine yalnız sayım için dokunulur (sınıf başına 80 assert'i).
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
from datetime import datetime

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(WS, "data")
HEDEF = os.path.join(DATA, "CIFAR-100-C")
SPLIT = os.path.join(DATA, "splits", "c100c_s5_seed0.json")
MANIFEST = os.path.join(DATA, "c100c_manifest.json")
MD5_RESMI = "11f0ed0f1191edbf9fa23466ae6021d3"
MAIN15 = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
          "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
N_PER_SEV = 10000
SEED = 0
NSINIF = 100
VAL_PER_CLASS = 20


def ozet(yol, alg):
    h = hashlib.new(alg)
    with open(yol, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--tar", required=True); a = p.parse_args()
    tar = os.path.abspath(a.tar)
    res = {"zaman": datetime.now().astimezone().isoformat(timespec="seconds"),
           "kaynak": "Zenodo 10.5281/zenodo.3555552, https://zenodo.org/records/3555552/files/CIFAR-100-C.tar",
           "tar": os.path.relpath(tar, WS), "tar_boyut": os.path.getsize(tar)}
    md5 = ozet(tar, "md5")
    res["tar_md5"] = md5; res["tar_md5_resmi"] = MD5_RESMI; res["tar_md5_eslesti"] = md5 == MD5_RESMI
    assert md5 == MD5_RESMI, f"MD5 uyuşmuyor: {md5}"
    res["tar_sha256"] = ozet(tar, "sha256")

    # güvenli açma: yalnız CIFAR-100-C/<ad>.npy düz dosyaları, yol kaçışı yok
    with tarfile.open(tar) as tf:
        uyeler = tf.getmembers()
        for u in uyeler:
            ad = os.path.normpath(u.name)
            assert not ad.startswith("..") and not os.path.isabs(ad), u.name
            assert ad in ("CIFAR-100-C", "CIFAR-100-C/README.txt") or (ad.startswith("CIFAR-100-C/") and ad.endswith(".npy")), u.name
            assert u.isdir() or u.isfile(), u.name
        if not os.path.isdir(HEDEF):
            tf.extractall(DATA, members=uyeler, filter="data")
        res["tar_uyeler"] = sorted(u.name for u in uyeler if u.isfile())

    satirlar, npy = [], {}
    for f in sorted(os.listdir(HEDEF)):
        yol = os.path.join(HEDEF, f)
        s = ozet(yol, "sha256"); satirlar.append(f"{s}  CIFAR-100-C/{f}")
        if not f.endswith(".npy"):  # resmî README.txt (521 bayt): yalnız SHA-256
            continue
        arr = np.load(yol, mmap_mode="r")
        npy[f] = {"sha256": s, "shape": list(arr.shape), "dtype": str(arr.dtype)}
    with open(os.path.join(DATA, "CIFAR-100-C.sha256"), "w") as fh:
        fh.write("\n".join(satirlar) + "\n")
    res["npy"] = npy
    for c in MAIN15:
        assert npy[f"{c}.npy"]["shape"] == [50000, 32, 32, 3] and npy[f"{c}.npy"]["dtype"] == "uint8", c

    lab = np.load(os.path.join(HEDEF, "labels.npy"))
    assert lab.shape == (50000,)
    y5 = lab[40000:50000].astype(np.int64)
    res["labels_siddet_ayni"] = all(bool((lab[(s - 1) * N_PER_SEV:s * N_PER_SEV] == y5).all()) for s in range(1, 6))
    assert np.bincount(y5, minlength=NSINIF).tolist() == [100] * NSINIF

    rng = np.random.default_rng(SEED)
    val_idx = []
    for c in range(NSINIF):
        idx_c = np.flatnonzero(y5 == c)
        perm = rng.permutation(idx_c)
        val_idx.append(perm[:VAL_PER_CLASS])
    val_idx = np.sort(np.concatenate(val_idx))
    test_idx = np.setdiff1d(np.arange(N_PER_SEV), val_idx)
    assert val_idx.size == 2000 and test_idx.size == 8000
    assert np.bincount(y5[val_idx], minlength=NSINIF).tolist() == [20] * NSINIF
    assert np.bincount(y5[test_idx], minlength=NSINIF).tolist() == [80] * NSINIF
    assert np.intersect1d(val_idx, test_idx).size == 0
    split = {
        "dataset": "CIFAR-100-C", "severity": 5,
        "index_space": "şiddet-5 dilimi içi 0..9999 (= CIFAR-100 test indeksi); mutlak .npy satırı = 40000 + i",
        "method": "numpy.random.default_rng(0); her sınıf için o sınıfın indeksleri permütasyon, ilk 20 -> val; kalan -> test; indeksler sıralı (scripts/veri_hazirla.py yöntemi)",
        "seed": SEED, "ratio": "val 0.2 / test 0.8 (sınıf başına 20/80)", "shared_across_corruptions": True,
        "decision": "P01 ön-kayıt kartı (ff3ad36)",
        "n_val": int(val_idx.size), "n_test": int(test_idx.size),
        "val": val_idx.tolist(), "test": test_idx.tolist(),
    }
    os.makedirs(os.path.dirname(SPLIT), exist_ok=True)
    if os.path.exists(SPLIT):
        old = json.load(open(SPLIT))
        assert old["val"] == split["val"] and old["test"] == split["test"], "mevcut split farklı!"
    else:
        with open(SPLIT, "w") as f:
            json.dump(split, f)
    res["split"] = {"file": "data/splits/c100c_s5_seed0.json", "sha256": ozet(SPLIT, "sha256"),
                    "n_val": 2000, "n_test": 8000, "val_sinif_basina": 20, "test_sinif_basina": 80}
    with open(MANIFEST, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("npy", "tar_uyeler")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
