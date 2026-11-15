# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Only lines tagged 'public-repo' were changed (paths).
# Original SHA-256: 73d74d38b32277e653dd7631036923cd9217773d21b4e3e311919018bb2a5897
"""Niteliksel örnek çekimi — kural: analiz/gorsel_secim_kurali.md (commit 3f3a3b6, çekimden önce).
Yalnız kayıtlı tahminler + CIFAR-10-C görüntüleri; yeni koşum yok. Çıktı: figures/data/f0_ornekler.json,
figures/data/f0_kategori_oran.json ve figures/img/f0_*.png (32×32 → 128×128 en-yakın-komşu büyütme).
Kullanım: python3 figures/scripts/f0_ornek_cek.py [--ws-deney <yol>]
"""
import argparse, json, os, sys  # public-repo
from pathlib import Path
import numpy as np

WS_M = Path(os.environ.get("TTA_PAPER_WS", Path(__file__).resolve().parents[2]))  # public-repo
ap = argparse.ArgumentParser()
ap.add_argument("--ws-deney", default=os.environ.get("TTA_WS", str(Path(__file__).resolve().parents[4] / "workspace")))  # public-repo
A = ap.parse_args()
D = Path(A.ws_deney)

BOZ = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
       "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
       "jpeg_compression"]
GRUP = {"Noise": BOZ[0:3], "Blur": BOZ[3:7], "Weather": BOZ[7:11], "Digital": BOZ[11:15]}
SINIF = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
KOS = json.loads((WS_M / "analiz" / "stats_audit_out.json").read_text())["kosumlar"]
SEED, TOHUM, K_B = "4", 20261115, 2

split = json.loads((D / "data" / "splits" / "c10c_s5_seed0.json").read_text())
TEST = np.zeros(10000, bool); TEST[np.asarray(split["test"])] = True
ETK = np.load(D / "data" / "CIFAR-10-C" / "labels.npy")[40000:50000]


def yukle(seed):
    """Bozulma başına kayıt (satır k = dilim içi görüntü indeksi; sira[k] = akış konumu):
    N/T pred+ent, akış konumu, y, test maskesi, H05 seçimi."""
    out = {}
    for b in BOZ:
        n = np.load(D / "runs" / KOS["N"][seed] / f"preds_{b}.npy")
        t = np.load(D / "runs" / KOS["T"][seed] / f"preds_{b}.npy")
        assert np.array_equal(n["sira"], t["sira"]), b          # aynı akış hizası
        secT = t["ent"] < n["ent"]                              # H05: kesin eşitsizlik → Tent
        out[b] = dict(konum=n["sira"].astype(int), y=ETK, pN=n["pred"].astype(int), pT=t["pred"].astype(int),
                      eN=n["ent"].astype(float), eT=t["ent"].astype(float), secT=secT, test=TEST)
    return out


def kategoriler(r):
    dN, dT = r["pN"] == r["y"], r["pT"] == r["y"]
    return {"i": (~dT) & dN & (~r["secT"]), "ii": (~dN) & dT & r["secT"],
            "iii": (dN ^ dT) & np.where(r["secT"], ~dT, ~dN)}


# --- 1) Kategori oranları (test; 7 seed) — caption için
oran = {}
for sd in sorted(KOS["N"]):
    R = yukle(sd); tot = {"i": 0, "ii": 0, "iii": 0, "anlasmazlik": 0, "n": 0}
    for b in BOZ:
        r = R[b]; m = r["test"]; K = kategoriler(r)
        for k in ("i", "ii", "iii"): tot[k] += int((K[k] & m).sum())
        tot["anlasmazlik"] += int(((r["pN"] != r["pT"]) & m).sum()); tot["n"] += int(m.sum())
    oran[sd] = {k: 100 * v / tot["n"] for k, v in tot.items() if k != "n"} | {"n": tot["n"]}
ort = {k: float(np.mean([oran[s][k] for s in oran])) for k in ("i", "ii", "iii", "anlasmazlik")}

# --- Bütünlük: yeniden kurulan test hataları stats_audit_out.json (Tablo 1) ile aynı olmalı
T3 = json.loads((WS_M / "analiz" / "stats_audit_out.json").read_text())["tablo3"]
for sd in sorted(KOS["N"]):
    R_ = yukle(sd)
    for ad, f in (("BN-norm", lambda r: r["pN"]), ("Tent-continual", lambda r: r["pT"]),
                  ("H05", lambda r: np.where(r["secT"], r["pT"], r["pN"]))):
        e = np.mean([100 * (f(R_[b]) != R_[b]["y"])[R_[b]["test"]].mean() for b in BOZ])
        assert abs(e - T3[ad]["test"]["seed"][int(sd) - 1]) <= 5e-5, (sd, ad, e)  # JSON 4 ondalığa yuvarlı
print("bütünlük: 7 seed × {BN-norm, Tent-continual, H05} test hataları stats_audit ile aynı")

# --- 2) Seed 4 çekimi (kural sırası)
R = yukle(SEED)
err = {b: {m: 100 * float((R[b][p][R[b]["test"]] != R[b]["y"][R[b]["test"]]).mean())
           for m, p in (("N", "pN"), ("T", "pT"))} for b in BOZ}
for b in BOZ:
    r = R[b]; h = np.where(r["secT"], r["pT"], r["pN"])
    err[b]["H05"] = 100 * float((h[r["test"]] != r["y"][r["test"]]).mean())
iii_boz = {g: max(bs, key=lambda b: err[b]["H05"] - min(err[b]["N"], err[b]["T"])) for g, bs in GRUP.items()}

rng = np.random.default_rng(TOHUM)
cek, img_dir = [], WS_M / "figures" / "img"
img_dir.mkdir(parents=True, exist_ok=True)
for g, bs in GRUP.items():
    for kat in ("i", "ii", "iii"):
        havuz = []
        for b in (bs if kat != "iii" else [iii_boz[g]]):
            r = R[b]; m = kategoriler(r)[kat] & r["test"]
            havuz += [(BOZ.index(b), int(r["konum"][k]), int(k), b) for k in np.flatnonzero(m)]
        havuz.sort()
        if not havuz:
            cek.append({"grup": g, "kat": kat, "yok": True}); continue
        perm = rng.permutation(len(havuz))
        for sira_no, j in enumerate(perm[:K_B]):
            bi, poz, k, b = havuz[j]; r = R[b]
            x = np.load(D / "data" / "CIFAR-10-C" / f"{b}.npy", mmap_mode="r")[40000 + k]
            ad = f"f0_{g.lower()}_{kat}_{sira_no + 1}.png"
            try:
                from PIL import Image
                Image.fromarray(np.asarray(x)).resize((128, 128), Image.NEAREST).save(img_dir / ad)
            except ImportError:
                import matplotlib.pyplot as plt
                plt.imsave(img_dir / ad, np.kron(np.asarray(x), np.ones((4, 4, 1), np.uint8)))
            cek.append({"grup": g, "kat": kat, "no": sira_no + 1, "bozulma": b, "akis_konumu_bozulma": bi,
                        "akis_konumu_ornek": poz, "goruntu_indeksi": k, "havuz_boyu": len(havuz),
                        "y": SINIF[r["y"][k]], "bn": SINIF[r["pN"][k]], "bn_ent": round(r["eN"][k], 3),
                        "tent": SINIF[r["pT"][k]], "tent_ent": round(r["eT"][k], 3),
                        "h05_secim": "Tent" if r["secT"][k] else "BN",
                        "h05_dogru": bool((r["pT"][k] if r["secT"][k] else r["pN"][k]) == r["y"][k]), "png": ad})

(WS_M / "figures" / "data" / "f0_ornekler.json").write_text(json.dumps(
    {"kural": "analiz/gorsel_secim_kurali.md", "seed": SEED, "tohum": TOHUM, "iii_bozulma": iii_boz,
     "seed4_test_hata": err, "ornekler": cek}, indent=1, ensure_ascii=False))
(WS_M / "figures" / "data" / "f0_kategori_oran.json").write_text(json.dumps(
    {"birim": "% test örneği (15 bozulma × 8000)", "seed": oran, "ort_7seed": ort}, indent=1))
print("iii bozulmaları:", iii_boz)
print("oran ort (7 seed, %):", {k: round(v, 2) for k, v in ort.items()}, "| seed 4:",
      {k: round(v, 2) for k, v in oran[SEED].items() if k != "n"})
for c in cek:
    print(c if c.get("yok") else f'{c["grup"]:8} {c["kat"]:3} #{c["no"]} {c["bozulma"]:18} y={c["y"]:10} '
          f'BN={c["bn"]:10}({c["bn_ent"]:.3f}) T={c["tent"]:10}({c["tent_ent"]:.3f}) H05→{c["h05_secim"]:4} '
          f'{"✓" if c["h05_dogru"] else "✗"} havuz={c["havuz_boyu"]}')
