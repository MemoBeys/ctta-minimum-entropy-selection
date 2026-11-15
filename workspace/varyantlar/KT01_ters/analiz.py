#!/usr/bin/env python
"""KT01 (ters bozulma sırası) analizi + H05 ters ek koşulu. Salt-okur; yalnız split['val'].
Kart: hipotezler/KT01.md (okuma kuralları ön-kayıtlı). Çıktı: sonuclar/KT01-ozet.json, KT01-kirilim.csv,
sonuclar/H05-sonuc-ters.json."""
import json, csv, os
import numpy as np
from scipy.stats import rankdata, spearmanr
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = lambda *p: os.path.join(WS, *p)
C = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
     "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
TERS = C[::-1]
RUN = {"norm": ["20261004-135241_norm_s1", "20261004-143648_norm_s2", "20261004-162923_norm_s3"],
       "tent": ["20261004-135900_tent_s1", "20261004-144313_tent_s2", "20261004-163448_tent_s3"],
       "tc": ["20261004-141440_tent_cont_s1", "20261004-161047_tent_cont_s2", "20261004-164759_tent_cont_s3"],
       "tcters": ["20261005-231814_KT01_tentcont_ters_s1", "20261005-233123_KT01_tentcont_ters_s2",
                  "20261005-234426_KT01_tentcont_ters_s3"]}
lab = np.load(R("data/CIFAR-10-C/labels.npy"))[40000:50000]
sp = json.load(open(R("data/splits/c10c_s5_seed0.json")))
vm = np.zeros(10000, bool); vm[sp["val"]] = True   # YALNIZ val
for k, ids in RUN.items():
    for r in ids:
        assert os.path.exists(R("runs", r, ".done")) and not os.path.exists(R("runs", r, "GECERSIZ.md")), r
for r in RUN["tcters"]:
    assert json.load(open(R("runs", r, "metrics.json")))["bozulma_sirasi"] == "ters", r
P = {k: [{c: np.load(R("runs", r, f"preds_{c}.npy")) for c in C} for r in ids] for k, ids in RUN.items()}
def err(p): return 100 * (1 - (p == lab)[vm].mean())
E = {k: np.array([[err(P[k][s][c]["pred"]) for c in C] for s in range(3)]) for k in P}  # [seed, resmi idx]
out = {}
# --- bütünlük
bt = {"jpeg_ortusme": [], "jpeg_val_fark": [], "sira_esit": 0}
for s in range(3):
    a, b = P["tcters"][s]["jpeg_compression"], P["tent"][s]["jpeg_compression"]
    bt["jpeg_ortusme"].append(float((a["pred"] == b["pred"]).mean()))
    bt["jpeg_val_fark"].append(float(err(a["pred"]) - err(b["pred"])))
    bt["sira_esit"] += sum(int((P["tcters"][s][c]["sira"] == P["tc"][s][c]["sira"]).all()) for c in C)
bt["GECERSIZ"] = bool(min(bt["jpeg_ortusme"]) < 0.999 or max(abs(x) for x in bt["jpeg_val_fark"]) > 0.1)
out["butunluk"] = bt
# --- (i)
dters = E["tcters"] - E["norm"]; dres = E["tc"] - E["norm"]; dreset = E["tent"] - E["norm"]
out["i"] = {"val_ters_seed": E["tcters"].mean(1).tolist(), "val_ters_ort": float(E["tcters"].mean()),
            "val_ters_std": float(E["tcters"].mean(1).std(ddof=1)),
            "tent_kazanir_ters_seedort": [c for i, c in enumerate(C) if dters.mean(0)[i] < 0],
            "tent_kazanir_resmi_seedort": [c for i, c in enumerate(C) if dres.mean(0)[i] < 0],
            "delta_ters_bozulma": dict(zip(C, dters.mean(0).round(3).tolist()))}
kres = np.arange(15); kters = np.array([TERS.index(c) for c in C])
def fit(idx):
    y = np.r_[dres.mean(0)[idx], dters.mean(0)[idx]]; x1 = np.r_[dreset.mean(0)[idx], dreset.mean(0)[idx]]
    x2 = np.r_[kres[idx], kters[idx]]; X = np.c_[np.ones_like(y), x1, x2]
    return np.linalg.lstsq(X, y, rcond=None)[0]
coef = fit(np.arange(15)); rng = np.random.default_rng(0)
bs = np.array([fit(rng.integers(0, 15, 15)) for _ in range(2000)])
ci = np.percentile(bs, [2.5, 97.5], axis=0)
out["i"]["regresyon"] = {"alpha": coef[0], "beta": coef[1], "gamma": coef[2],
                         "beta_ci": ci[:, 1].tolist(), "gamma_ci": ci[:, 2].tolist()}
gv = not (ci[0, 2] <= 0 <= ci[1, 2]); bv = not (ci[0, 1] <= 0 <= ci[1, 1])
out["i"]["hukum"] = ("karışık" if gv and bv else "konum etkisi baskın" if gv else "tür etkisi baskın" if bv else "ikisi de belirsiz")
out["i"]["konum_etkisi_VAR"] = gv; out["i"]["tur_etkisi_VAR"] = bv
# --- (ii) AUROC_T2(S1) ters: S1 = batch ort ent[norm]
def auc(sc, y):
    r = rankdata(sc); p = y.sum(); n = len(y) - p
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n)) if p and n else float("nan")
S, Y, KT, SD = [], [], [], []
for s in range(3):
    for i, c in enumerate(C):
        a = P["norm"][s][c]; bi = a["sira"] // 200
        for j in range(50):
            S.append(float(a["ent"][bi == j].astype(np.float64).mean())); Y.append(int(dters[s, i] < 0)); KT.append(kters[i]); SD.append(s)
S, Y, KT, SD = map(np.array, (S, Y, KT, SD))
a2 = {"havuz": auc(S, Y), "k3_14_ters": auc(S[KT >= 3], Y[KT >= 3]), "seed": [auc(S[SD == s], Y[SD == s]) for s in range(3)]}
a2["hukum"] = "bozulma özelliği" if a2["havuz"] >= 0.70 else ("konum vekili" if a2["havuz"] < 0.60 else "belirsiz")
out["ii"] = a2
# --- (iii) konum-yalnız_ters ve oracle_ters
ilk3 = np.isin(np.arange(15), [C.index(c) for c in TERS[:3]])
pos = np.where(ilk3, E["tcters"], E["norm"]).mean(1)
sec = dters.mean(0) < 0; orc = np.where(sec, E["tcters"], E["norm"]).mean(1)
n_ = E["norm"].mean(1)
out["iii"] = {"konum_yalniz_ters_seed": pos.tolist(), "konum_yalniz_ters_dn": float((pos - n_).mean()),
              "oracle_ters_seed": orc.tolist(), "oracle_ters_dn": float((orc - n_).mean()),
              "konumdan_bagimsiz_pay_ters": float((pos - orc).mean())}
dn = out["iii"]["konum_yalniz_ters_dn"]
out["iii"]["hukum_konum"] = ("erken-konum kazancı sıradan bağımsız" if dn <= -0.7 else
                             "tür × konum (resmî kazanç gürültünün başta olmasına bağlı)" if dn >= -0.4 else "belirsiz")
out["iii"]["pay_sıraya_özgü"] = out["iii"]["konumdan_bagimsiz_pay_ters"] >= 0.3
# --- (iv) H1a
std_t = E["tcters"].std(0, ddof=1); std_r = E["tc"].std(0, ddof=1)
rho_k = spearmanr(std_t, kters)[0]; rho_rr = spearmanr(std_t, std_r)[0]
k13 = std_t[[C.index(c) for c in TERS[1:4]]].mean(); k1214 = std_t[[C.index(c) for c in TERS[12:15]]].mean()
def kendall_w(M):  # M [seed, bozulma] → seed sıralamalarının bozulmalar arası tutarlılığı
    rk = np.array([rankdata(M[:, i]) for i in range(M.shape[1])]); m, n = 3, M.shape[1]
    Rj = rk.sum(0); return float(12 * ((Rj - Rj.mean()) ** 2).sum() / (n ** 2 * (m ** 3 - m)))
iv = {"rho_std_kters": rho_k, "rho_std_ters_resmi": rho_rr, "std_ters_k1_3": float(k13), "std_ters_k12_14": float(k1214),
      "kendall_W_ters": kendall_w(E["tcters"]), "kendall_W_resmi": kendall_w(E["tc"]),
      "std_ters_bozulma": dict(zip(C, std_t.round(3).tolist())), "std_resmi_bozulma": dict(zip(C, std_r.round(3).tolist()))}
iv["hukum"] = ("H1a desteklendi (varyans konuma bağlı)" if rho_k >= 0.4 and k13 <= 0.7 and k1214 >= 0.8 else
               "varyans bozulmaya özgü" if rho_rr >= 0.6 and rho_k < 0.2 else "karışık")
out["iv"] = iv
# --- H05 ters
h = []
for s in range(3):
    e = []
    for c in C:
        a, b = P["norm"][s][c], P["tcters"][s][c]
        e.append(err(np.where(b["ent"] < a["ent"], b["pred"], a["pred"])))
    h.append(e)
h = np.array(h); dh = h.mean(1) - n_
kk = np.where(ilk3, 1, 0)
out["H05_ters"] = {"val_seed": h.mean(1).tolist(), "delta_seed": dh.tolist(), "delta_ort": float(dh.mean()),
                   "k0_2_katki": ((h - E["norm"])[:, ilk3].sum(1) / 15).tolist(),
                   "k3_14_katki": ((h - E["norm"])[:, ~ilk3].sum(1) / 15).tolist(),
                   "fark_konum_yalniz_ters": (h.mean(1) - pos).tolist()}
out["H05_ters"]["karar"] = "TUT → İNCELE (konum-bağımlı)" if dh.mean() > 0 else "TUT korunur (ters akışta da Δ<0)"
json.dump(out, open(R("sonuclar/KT01-ozet.json"), "w"), ensure_ascii=False, indent=1, default=float)
json.dump(out["H05_ters"], open(R("sonuclar/H05-sonuc-ters.json"), "w"), ensure_ascii=False, indent=1, default=float)
with open(R("sonuclar/KT01-kirilim.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "bozulma", "k_resmi", "k_ters", "val_norm", "val_tent_reset", "val_tc_resmi", "val_tc_ters", "val_H05_ters"])
    for s in range(3):
        for i, c in enumerate(C):
            w.writerow([s + 1, c, i, kters[i], *(round(float(x), 4) for x in (E["norm"][s, i], E["tent"][s, i], E["tc"][s, i], E["tcters"][s, i], h[s, i]))])
print(json.dumps({k: v for k, v in out.items()}, ensure_ascii=False, indent=1, default=lambda x: round(float(x), 3))[:6000])
