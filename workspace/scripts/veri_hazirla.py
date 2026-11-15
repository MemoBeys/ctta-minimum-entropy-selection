"""K2 veri hazırlama: CIFAR-10-C bütünlük, şiddet dilimleri, split (seed=0), sızıntı denetimi.

Çalıştırma (WS kökünden):  env/.venv/bin/python scripts/veri_hazirla.py
Çıktılar: data/splits/c10c_s5_seed0.json, data/veri_hazirla_ciktisi.json
Bellek: her bozulma np.load(mmap_mode='r') ile; aynı anda en çok bir bozulmanın 10k dilimi RAM'de.
Test indekslerine yalnız istatistik (sınıf sayısı, hash çakışması) için dokunulur.
"""
import hashlib
import json
import os
import pickle
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C10C = os.path.join(WS, "data", "CIFAR-10-C")
C10 = os.path.join(WS, "data", "cifar10", "cifar-10-batches-py")
SPLIT_DIR = os.path.join(WS, "data", "splits")
OUT = os.path.join(WS, "data", "veri_hazirla_ciktisi.json")

MAIN15 = [  # Hendrycks & Dietterich 2019 sırası (noise, blur, weather, digital)
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
EXTRA4 = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
GROUPS = {"noise": MAIN15[0:3], "blur": MAIN15[3:7], "weather": MAIN15[7:11], "digital": MAIN15[11:15]}
N_PER_SEV = 10000
SEED = 0
VAL_PER_CLASS = 200  # 200 x 10 = 2000 val ; kalan 800 x 10 = 8000 test


def unpickle(p):
    with open(p, "rb") as f:
        return pickle.load(f, encoding="bytes")


def img_hashes(arr):
    """arr: (N,32,32,3) uint8 -> sha1 hex listesi (tam-bayt eşleşme)."""
    a = np.ascontiguousarray(arr)
    return [hashlib.sha1(a[i].tobytes()).hexdigest() for i in range(a.shape[0])]


def main():
    res = {"seed": SEED}

    # ---- temiz CIFAR-10 ----
    tb = unpickle(os.path.join(C10, "test_batch"))
    te_x = tb[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # HWC, torchvision ile aynı
    te_y = np.array(tb[b"labels"], dtype=np.int64)
    tr_x, tr_y = [], []
    for k in range(1, 6):
        b = unpickle(os.path.join(C10, f"data_batch_{k}"))
        tr_x.append(b[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        tr_y += list(b[b"labels"])
    tr_x = np.concatenate(tr_x)
    res["cifar10"] = {
        "train_shape": list(tr_x.shape), "test_shape": list(te_x.shape),
        "test_class_counts": np.bincount(te_y, minlength=10).tolist(),
        "train_class_counts": np.bincount(np.array(tr_y), minlength=10).tolist(),
    }
    tr_h = set(img_hashes(tr_x))
    te_h = img_hashes(te_x)
    res["cifar10"]["train_unique_hashes"] = len(tr_h)
    res["cifar10"]["test_unique_hashes"] = len(set(te_h))
    res["cifar10"]["train_test_exact_overlap"] = int(sum(h in tr_h for h in te_h))
    del tr_x

    # ---- labels.npy ----
    lab = np.load(os.path.join(C10C, "labels.npy"))
    res["labels"] = {"shape": list(lab.shape), "dtype": str(lab.dtype)}
    sev_lab = {}
    for s in range(1, 6):
        sl = lab[(s - 1) * N_PER_SEV: s * N_PER_SEV].astype(np.int64)
        sev_lab[s] = {
            "class_counts": np.bincount(sl, minlength=10).tolist(),
            "equal_to_cifar10_test_labels_same_order": int((sl == te_y).sum()),
        }
    res["labels"]["per_severity"] = sev_lab
    y5 = lab[40000:50000].astype(np.int64)

    # ---- split (seed=0, sınıf-dengeli, tüm bozulmalarda ortak indeks) ----
    rng = np.random.default_rng(SEED)
    val_idx = []
    for c in range(10):
        idx_c = np.flatnonzero(y5 == c)
        perm = rng.permutation(idx_c)
        val_idx.append(perm[:VAL_PER_CLASS])
    val_idx = np.sort(np.concatenate(val_idx))
    test_idx = np.setdiff1d(np.arange(N_PER_SEV), val_idx)
    split = {
        "dataset": "CIFAR-10-C", "severity": 5,
        "index_space": "şiddet-5 dilimi içi 0..9999 (= CIFAR-10 test indeksi); mutlak .npy satırı = 40000 + i",
        "method": "numpy.random.default_rng(0); her sınıf için o sınıfın indeksleri permütasyon, ilk 200 -> val; kalan -> test; indeksler sıralı",
        "seed": SEED, "ratio": "val 0.2 / test 0.8 (sınıf başına 200/800)",
        "shared_across_corruptions": True,
        "note": "Aynı indeks kümesi 15 bozulmanın tamamında (ve ekstra 4'te) kullanılır; böylece bir temel görüntü bir bozulmada val, başka bir bozulmada test olamaz.",
        "decision": "kullanıcı kararı (2026-10-04)",
        "n_val": int(val_idx.size), "n_test": int(test_idx.size),
        "val": val_idx.tolist(), "test": test_idx.tolist(),
    }
    os.makedirs(SPLIT_DIR, exist_ok=True)
    sp = os.path.join(SPLIT_DIR, "c10c_s5_seed0.json")
    if os.path.exists(sp):  # split sabit: varsa yeniden üretme, eşitliği doğrula
        old = json.load(open(sp))
        assert old["val"] == split["val"] and old["test"] == split["test"], "mevcut split farklı!"
    else:
        with open(sp, "w") as f:
            json.dump(split, f)
    res["split"] = {
        "file": "data/splits/c10c_s5_seed0.json",
        "sha256": hashlib.sha256(open(sp, "rb").read()).hexdigest(),
        "n_val": int(val_idx.size), "n_test": int(test_idx.size),
        "val_test_overlap": int(np.intersect1d(val_idx, test_idx).size),
        "union_size": int(np.union1d(val_idx, test_idx).size),
        "val_class_counts": np.bincount(y5[val_idx], minlength=10).tolist(),
        "test_class_counts": np.bincount(y5[test_idx], minlength=10).tolist(),
    }

    # ---- her bozulma: şekil, dtype, dilimler, temel-görüntü eşleşmesi, train hash çakışması ----
    rng2 = np.random.default_rng(123)
    shift = rng2.permutation(N_PER_SEV)
    te_f = te_x.reshape(N_PER_SEV, -1).astype(np.float32)
    te_f -= te_f.mean(1, keepdims=True)
    te_f /= (np.linalg.norm(te_f, axis=1, keepdims=True) + 1e-8)
    cor = {}
    for name in MAIN15 + EXTRA4:
        arr = np.load(os.path.join(C10C, f"{name}.npy"), mmap_mode="r")
        d = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        d["n_severity_slices"] = arr.shape[0] // N_PER_SEV
        train_hits = 0
        test_exact = 0
        te_set = set(te_h)
        for s in range(1, 6):
            sl = np.asarray(arr[(s - 1) * N_PER_SEV: s * N_PER_SEV])
            hs = img_hashes(sl)
            train_hits += sum(h in tr_h for h in hs)
            test_exact += sum(h in te_set for h in hs)
            if s == 5:
                x = sl.reshape(N_PER_SEV, -1).astype(np.float32)
                x -= x.mean(1, keepdims=True)
                x /= (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
                r_match = (x * te_f).sum(1)            # i <-> temiz test i
                r_rand = (x * te_f[shift]).sum(1)      # i <-> rastgele temiz test görüntüsü
                d["sev5_pearson_matched_mean"] = round(float(r_match.mean()), 4)
                d["sev5_pearson_random_mean"] = round(float(r_rand.mean()), 4)
                d["sev5_frac_matched_gt_random"] = round(float((r_match > r_rand).mean()), 4)
                d["sev5_mean_pixel"] = round(float(sl.mean()), 3)
                del x
            del sl
        d["exact_hash_overlap_with_cifar10_train_all_sev"] = int(train_hits)
        d["exact_hash_equal_to_some_clean_test_all_sev"] = int(test_exact)
        cor[name] = d
        print(name, d, flush=True)
    res["corruptions"] = cor
    res["main15"] = MAIN15
    res["extra4"] = EXTRA4
    res["groups"] = GROUPS
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "corruptions"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
