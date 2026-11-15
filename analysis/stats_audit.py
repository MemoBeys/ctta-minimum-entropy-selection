#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
stats_audit.py -- independent re-computation of every reported statistic from the recorded per-sample predictions.

[English header added for the public repository.] This is the post-hoc statistics audit used for the paper
(original file: analiz/stats_audit.py of the manuscript workspace, sha256 63dfef91ad991b7ff2364968094dcd2a4d461ea1f7a575521da171836a1cd428).
The ONLY changes relative to the original are in this header and in the path block below:
  * the hard-coded absolute workspace path was replaced by a configurable root (--ws / env TTA_WS,
    default <repo>/workspace);
  * the labels file and the split file can be given explicitly (env TTA_LABELS / TTA_SPLIT);
  * the output path is configurable (--out / env TTA_AUDIT_OUT, default <repo>/outputs/stats_audit_out.json);
  * the (Turkish) manuscript draft used for line-number anchors is optional (env TTA_TEX); without it the
    "satir" (line) fields of the text comparison are null.
Everything else (computations, seeds, bootstrap sizes) is unchanged. Comments and identifiers are in Turkish.

Section 7 of this script compares the computed values with numbers that were hard-coded from the Turkish draft at
audit time. Two of those draft values (Table "istatistik", val A01b: 7/7 and p_W=0.016) were later corrected in the
submitted manuscript to 6/7 (one exact tie) and p_W=0.031, exactly as this audit found. The run therefore reports
"uyusmayan 2" (2 mismatches against the OLD draft); this is expected. The authoritative comparison against the
submitted English manuscript is scripts/verify_paper_numbers.py.

Inputs (read-only): <WS>/runs/*/{preds_<c>.npy, metrics.json, test_kilitli.json, config.json, .done, GECERSIZ.md},
<WS>/sonuclar/{K5-test.json, H01-sinyal.csv, H03-sinyal.csv}, CIFAR-10-C labels.npy (only labels[40000:50000]) and
the val/test split. No GPU, no new selection/search/tuning.
Usage:  python analysis/stats_audit.py [--ws DIR] [--out FILE]
Dependencies: numpy, scipy (>=1.11); tested with numpy 2.2.6, scipy 1.15.3.

--- Original docstring (Turkish) ---
stats_audit.py — surekli-tta-router makalesinin (paper/main.tex) bağımsız istatistik denetimi.

SALT-OKUR. Girdiler deney çalışma alanından (D) okunur: runs/*/preds_<bozulma>.npy (örnek başına pred/maxp/ent/sira),
metrics.json, test_kilitli.json, data/splits/c10c_s5_seed0.json, data/CIFAR-10-C/labels.npy, sonuclar/*.json|csv.
GPU yok. Yeni seçim/arama/ayar yok: test etiketleri yalnız K5'te zaten açılmış, KAYITLI test tahminleri üzerinde
yeniden hesap için kullanılır. Bu betikte main.tex'te olmayan her test ÖN-KAYITSIZ / KEŞİFSELDİR.
"""
import csv
import datetime
import glob
import hashlib
import itertools
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

R = Path(__file__).resolve().parents[1]
import argparse  # noqa: E402  (public-repo path block)
_ap = argparse.ArgumentParser(description="Independent statistics audit (see module docstring).")
_ap.add_argument("--ws", default=os.environ.get("TTA_WS", str(R / "workspace")),
                 help="workspace root containing runs/ and sonuclar/ (env TTA_WS; default <repo>/workspace)")
_ap.add_argument("--out", default=os.environ.get("TTA_AUDIT_OUT", str(R / "outputs" / "stats_audit_out.json")),
                 help="output JSON (env TTA_AUDIT_OUT; default <repo>/outputs/stats_audit_out.json)")
_A = _ap.parse_args()
D = Path(_A.ws).expanduser().resolve()
LABELS = Path(os.environ.get("TTA_LABELS", str(D / "data" / "CIFAR-10-C" / "labels.npy")))
SPLIT = Path(os.environ.get("TTA_SPLIT", str(D / "data" / "splits" / "c10c_s5_seed0.json")))
if not SPLIT.exists():  # fall back to the versioned copy in the repository
    SPLIT = R / "workspace" / "data" / "splits" / "c10c_s5_seed0.json"
TEX = Path(os.environ["TTA_TEX"]) if os.environ.get("TTA_TEX") else None
OUT = Path(_A.out).expanduser().resolve()
OUT.parent.mkdir(parents=True, exist_ok=True)
C = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
     "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
NC = 15
SEEDS = [1, 2, 3, 4, 5, 6, 7]
B_BOOT = 20000
RNG0 = 20261110
SPL = ("val", "test")


def rng(k=0):
    return np.random.default_rng([RNG0, k])


# =====================================================================================================
# 0) Veri: etiketler, bölme, koşum seçimi (D01/K5 analiziyle aynı kural) ve bütünlük
# =====================================================================================================
lab = np.load(LABELS)[40000:50000].astype(np.int64)
sp = json.load(open(SPLIT))
MASK = {}
for k in SPL:
    m = np.zeros(10000, bool); m[sp[k]] = True; MASK[k] = m
assert MASK["val"].sum() == 2000 and MASK["test"].sum() == 8000 and not (MASK["val"] & MASK["test"]).any()


def runs(varyant, kuyruklar):
    out = {}
    for d in sorted(glob.glob(str(D / "runs" / "2026*"))):
        if not os.path.exists(d + "/.done") or os.path.exists(d + "/GECERSIZ.md"):
            continue
        c = json.load(open(d + "/config.json"))
        if c.get("varyant") == varyant and c.get("kuyruk") in kuyruklar and json.load(open(d + "/.done")).get("rc") == 0:
            out[int(c["seed"])] = d
    return out


KQ = ["k3-baseline", "k3-baseline-devam", "d01-h05-dogrulama", "d01b-tent-reset"]
RUNS = {"N": runs("norm", KQ), "T": runs("tent_cont", KQ), "TR": runs("tent", KQ), "SRC": runs("source", KQ),
        "Tters": runs("KT01_tentcont_ters", ["tur2-KT01"])}
K5 = json.load(open(D / "sonuclar/K5-test.json"))
for a, b in [("N", "norm"), ("T", "tent_cont"), ("TR", "tent_reset"), ("SRC", "source")]:
    assert {int(s): Path(p).name for s, p in K5["kosumlar"][b].items()} == {s: Path(p).name for s, p in RUNS[a].items()}, a
assert {int(s): Path(p).name for s, p in K5["ters_akis"]["kosumlar"].items()} == {s: Path(p).name for s, p in RUNS["Tters"].items()}
assert sorted(RUNS["N"]) == SEEDS and sorted(RUNS["T"]) == SEEDS and sorted(RUNS["TR"]) == SEEDS

P = {key: {s: {c: np.load(f"{d}/preds_{c}.npy") for c in C} for s, d in RUNS[key].items()} for key in RUNS}

# bütünlük: preds → metrics.json (val) ve test_kilitli.json (test)
butunluk = {"max_val_fark": 0.0, "max_test_fark": 0.0, "kontrol": 0, "sira_hizasi_N_T": True}
for key, dd in RUNS.items():
    for s, d in dd.items():
        met = json.load(open(d + "/metrics.json"))
        tk = json.load(open(d + "/test_kilitli.json")) if os.path.exists(d + "/test_kilitli.json") else {}
        for c in C:
            p = P[key][s][c]["pred"].astype(np.int64)
            ve = 100 * (p != lab)[MASK["val"]].mean()
            butunluk["max_val_fark"] = max(butunluk["max_val_fark"], abs(ve - met[f"val_err_{c}"]))
            if f"test_err_{c}" in tk:
                te = 100 * (p != lab)[MASK["test"]].mean()
                butunluk["max_test_fark"] = max(butunluk["max_test_fark"], abs(te - tk[f"test_err_{c}"]))
            butunluk["kontrol"] += 1
for s in SEEDS:
    for c in C:
        if not np.array_equal(P["N"][s][c]["sira"], P["T"][s][c]["sira"]):
            butunluk["sira_hizasi_N_T"] = False
assert butunluk["max_val_fark"] < 1e-6 and butunluk["max_test_fark"] < 1e-6

# =====================================================================================================
# 1) Örnek başına doğruluk dizileri: yöntem → {seed: (15, 10000) bool}
# =====================================================================================================
TERS = C[::-1]
K_TERS = np.array([TERS.index(c) for c in C])
CORR = {m: {} for m in ["N", "T", "TR", "SRC", "H05", "A01a", "A01b", "KON", "OO", "H05reset", "Tters", "H05ters",
                        "KONters"]}
SECIM = {"resmi": {}, "ters": {}}   # Tent-seçim göstergesi (15, 10000)
for s in SEEDS:
    cn, ct, ctr, ch, ca, cb, ck, co, chr_ = [], [], [], [], [], [], [], [], []
    secs = []
    for k, c in enumerate(C):
        a, b, r = P["N"][s][c], P["T"][s][c], P["TR"][s][c]
        yn, yt, ytr = a["pred"] == lab, b["pred"] == lab, r["pred"] == lab
        sec = b["ent"] < a["ent"]
        h = np.where(sec, b["pred"], a["pred"])
        rs = np.random.default_rng([s, k, 2026]).random(10000) < sec.mean()  # A01a: D01 betiğiyle birebir
        cn.append(yn); ct.append(yt); ctr.append(ytr); ch.append(h == lab)
        ca.append(np.where(rs, b["pred"], a["pred"]) == lab)
        cb.append(np.where(b["maxp"] > a["maxp"], b["pred"], a["pred"]) == lab)
        ck.append(yt if k < 3 else yn)
        co.append(yn | yt)
        chr_.append(np.where(r["ent"] < a["ent"], r["pred"], a["pred"]) == lab)
        secs.append(sec)
    for m, v in zip(["N", "T", "TR", "H05", "A01a", "A01b", "KON", "OO", "H05reset"], [cn, ct, ctr, ch, ca, cb, ck, co, chr_]):
        CORR[m][s] = np.array(v)
    SECIM["resmi"][s] = np.array(secs)
for s in RUNS["SRC"]:
    CORR["SRC"][s] = np.array([P["SRC"][s][c]["pred"] == lab for c in C])
for s in RUNS["Tters"]:
    ct, ch, ck, secs = [], [], [], []
    for k, c in enumerate(C):
        a, b = P["N"][s][c], P["Tters"][s][c]
        sec = b["ent"] < a["ent"]
        yt = b["pred"] == lab
        ct.append(yt); ch.append(np.where(sec, b["pred"], a["pred"]) == lab)
        ck.append(yt if c in TERS[:3] else a["pred"] == lab)
        secs.append(sec)
    CORR["Tters"][s] = np.array(ct); CORR["H05ters"][s] = np.array(ch); CORR["KONters"][s] = np.array(ck)
    SECIM["ters"][s] = np.array(secs)


def E(m, split, seeds=None):
    """(n_seed, 15) bozulma hatası [%]."""
    seeds = seeds or sorted(CORR[m])
    return np.array([100 * (1 - CORR[m][s][:, MASK[split]].mean(1)) for s in seeds])


def ES(m, split, seeds=None):
    return E(m, split, seeds).mean(1)


# =====================================================================================================
# 2) İstatistik yardımcıları
# =====================================================================================================
def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m); run = 0.0
    for r_, i in enumerate(o):
        run = max(run, min(1.0, (m - r_) * ps[i])); adj[i] = run
    return adj


def perm_exact(d):
    n = len(d); sg = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    mm = (sg * d).mean(1)
    return float(np.mean(np.abs(mm) >= abs(d.mean()) - 1e-12)), int(2 ** n)


def boot(d, stat, g, B=B_BOOT):
    n = len(d); X = d[g.integers(0, n, (B, n))]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = stat(X)
    ok = np.isfinite(v); v = v[ok]
    th = float(stat(d[None, :])[0])
    pct = np.percentile(v, [2.5, 97.5])
    # BCa (Efron 1987); jackknife ivmesi
    try:
        prop = (v < th).mean() + 0.5 * (v == th).mean()
        z0 = stats.norm.ppf(prop)
        jk = np.array([stat(np.delete(d, i)[None, :])[0] for i in range(n)])
        jm = jk.mean(); den = 6 * (((jm - jk) ** 2).sum()) ** 1.5
        a = ((jm - jk) ** 3).sum() / den if den > 0 else 0.0
        zs = stats.norm.ppf([0.025, 0.975])
        adj = stats.norm.cdf(z0 + (z0 + zs) / (1 - a * (z0 + zs)))
        bca = np.percentile(v, 100 * adj) if np.all(np.isfinite(adj)) else [float("nan")] * 2
    except Exception:  # noqa: BLE001
        bca = [float("nan")] * 2
    return {"tahmin": th, "yuzdelik": [float(x) for x in pct], "BCa": [float(x) for x in bca],
            "gecersiz_yeniden_ornek": int((~ok).sum()), "B": B,
            "ayri_yeniden_ornek_sayisi_ust_siniri": int(math.comb(2 * n - 1, n))}


def mean_stat(X):
    return X.mean(1)


def dz_stat(X):
    sd = X.std(1, ddof=1)
    return np.where(sd > 0, X.mean(1) / np.where(sd > 0, sd, 1), np.nan)


def paired(x, y, g):
    # Hatalar tamsayı sayımlardan gelir (1 yanlış = 1/300 puan val, 1/1200 puan test): kayan nokta artığını sil,
    # böylece tam eşitlik (Δ=0) eşitlik olarak görülür.
    d = np.round(np.asarray(x) - np.asarray(y), 9); n = len(d)
    m, sd = d.mean(), d.std(ddof=1); se = sd / math.sqrt(n); tq = stats.t.ppf(0.975, n - 1)
    pt = float(stats.ttest_1samp(d, 0).pvalue)
    dnz = d[d != 0]  # Wilcoxon (zero_method="wilcox"): sıfır farklar atılır
    pw_ex = float(stats.wilcoxon(dnz, method="exact").pvalue)
    pw_ap = float(stats.wilcoxon(dnz, method="approx", correction=False).pvalue)
    pw_apc = float(stats.wilcoxon(dnz, method="approx", correction=True).pvalue)
    pw_scipy_ham = float(stats.wilcoxon(np.asarray(x) - np.asarray(y)).pvalue)  # makale betiğinin çağrısı (yuvarlamasız)
    pp, nperm = perm_exact(d)
    kneg = int((d < 0).sum()); kpos = int((d > 0).sum())
    psign = float(stats.binomtest(min(kneg, kpos), kneg + kpos, 0.5).pvalue) if kneg + kpos else 1.0
    sw = stats.shapiro(d) if n >= 3 else None
    dz = m / sd; J = 1 - 3 / (4 * (n - 1) - 1)
    return {"n": n, "delta_seed": [round(float(v), 4) for v in d], "delta": float(m), "sd": float(sd),
            "GA95_t": [float(m - tq * se), float(m + tq * se)], "k_neg": kneg, "k_pos": kpos,
            "n_esit_sifir": int((d == 0).sum()), "p_W_scipy_varsayilan_yuvarlamasiz": pw_scipy_ham,
            "p_t": pt, "p_W_kesin": pw_ex, "p_W_normal_yaklasim": pw_ap, "p_W_normal_yaklasim_sureklilik": pw_apc,
            "p_W_taban_tum_ayni_isaret": 2.0 / 2 ** len(dnz), "p_perm_isaret_cevirme_kesin": pp, "perm_sayisi": nperm,
            "p_isaret_testi": psign,
            "shapiro_W": float(sw.statistic) if sw else None, "shapiro_p": float(sw.pvalue) if sw else None,
            "cohen_dz": float(dz), "hedges_gz": float(dz * J),
            "boot_delta": boot(d, mean_stat, g), "boot_dz": boot(d, dz_stat, g)}


def auroc(sk, y):
    sk = np.asarray(sk, float); y = np.asarray(y, int); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(sk)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def kume_boot_auc(sk, y, kume, B, g):
    uk = np.unique(kume); idx = {k: np.flatnonzero(kume == k) for k in uk}; out = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in g.choice(uk, len(uk), replace=True)])
        a = auroc(sk[ii], y[ii])
        if not math.isnan(a):
            out.append(a)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))], len(out)


def r4(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), 4)


OUTJ = {"_meta": {"betik": str(Path(__file__).resolve()), "betik_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "D": str(D), "R": str(R), "zaman": datetime.datetime.now().isoformat(timespec="seconds"),
                  "numpy": np.__version__, "scipy": scipy.__version__, "B_boot": B_BOOT, "rng_tohum": RNG0,
                  "not": "Main.tex'te olmayan her test ön-kayıtsız/keşifseldir. Test etiketi yalnız kayıtlı K5 tahminleri üzerinde."},
        "butunluk": butunluk, "kosumlar": {k: {s: Path(p).name for s, p in v.items()} for k, v in RUNS.items()}}
V = {}   # metin karşılaştırması için düz değerler

# =====================================================================================================
# 3) Tablo 3 (tab:ana) yeniden üretimi
# =====================================================================================================
t3 = {}
for m, ad in [("SRC", "Source"), ("N", "BN-norm"), ("T", "Tent-continual"), ("H05", "H05"), ("TR", "Tent-reset"),
              ("KON", "Konum-yalniz"), ("OO", "Ornek-oracle")]:
    row = {}
    for sp_ in SPL:
        x = ES(m, sp_)
        row[sp_] = {"n": len(x), "ort": float(x.mean()), "std": float(x.std(ddof=1)), "seed": [r4(v) for v in x]}
        V[f"t3.{m}.{sp_}.ort"] = x.mean(); V[f"t3.{m}.{sp_}.std"] = x.std(ddof=1)
    t3[ad] = row
bo = np.minimum(E("N", "val"), E("T", "val")).mean(1)
t3["Bozulma-oracle seed-ici (val)"] = {"val": {"n": 7, "ort": float(bo.mean()), "std": float(bo.std(ddof=1))}}
V["t3.BO.val.ort"] = bo.mean(); V["t3.BO.val.std"] = bo.std(ddof=1)
# Tablo 3 renk dayanağı: BN-norm'a karşı eşleştirilmiş t (Source n=3: seed 1-3 ile)
renk = {}
for m in ["SRC", "T", "H05"]:
    for sp_ in SPL:
        ss = sorted(CORR[m])
        renk[f"{m}.{sp_}"] = float(stats.ttest_rel(ES(m, sp_, ss), ES("N", sp_, ss)).pvalue)
t3["_renk_p_t_vs_BN"] = renk
OUTJ["tablo3"] = t3

# =====================================================================================================
# 4) Tablo 4 (tab:istatistik) + ek kıyaslar
# =====================================================================================================
KIYAS = [("H05-BN", "H05", "N", SEEDS), ("H05-BN(s4-7)", "H05", "N", [4, 5, 6, 7]), ("H05-TC", "H05", "T", SEEDS),
         ("H05-KON", "H05", "KON", SEEDS), ("A01a-H05", "A01a", "H05", SEEDS), ("A01b-H05", "A01b", "H05", SEEDS)]
EK = [("TC-BN [onkayitsiz]", "T", "N", SEEDS), ("TR-H05 [onkayitsiz]", "TR", "H05", SEEDS)]
t4 = {}
g = rng(1)
for sp_ in SPL:
    t4[sp_] = {}
    for ad, a, b, ss in KIYAS + EK:
        t4[sp_][ad] = paired(ES(a, sp_, ss), ES(b, sp_, ss), g)
# Reset protokolünde H05 kuralı (R01-B2; ön-kayıtsız; yalnız val)
x = ES("H05reset", "val"); t4["val"]["H05reset-TR [onkayitsiz]"] = paired(x, ES("TR", "val"), g)
V["H05reset.val.ort"] = x.mean(); V["H05reset.val.std"] = x.std(ddof=1)

# Holm aileleri
names6 = [k[0] for k in KIYAS]; names5 = [n for n in names6 if n != "H05-BN(s4-7)"]
names3 = ["H05-BN", "H05-TC", "H05-KON"]


def holm_fam(names_by_split, pkey="p_t"):
    keys = [(sp_, n) for sp_, ns in names_by_split for n in ns]
    adj = holm([t4[sp_][n][pkey] for sp_, n in keys])
    return {f"{sp_}|{n}": float(a) for (sp_, n), a in zip(keys, adj)}


holm_out = {
    "A_yazili_bolme_basina_6 (p_t)": {**holm_fam([("val", names6)]), **holm_fam([("test", names6)])},
    "B_onerilen_bolme_basina_5_altkume_haric (p_t)": {**holm_fam([("val", names5)]), **holm_fam([("test", names5)])},
    "C_iki_bolme_tek_aile_12 (p_t)": holm_fam([("val", names6), ("test", names6)]),
    "D_iki_bolme_tek_aile_10_altkume_haric (p_t)": holm_fam([("val", names5), ("test", names5)]),
    "E_D01_onkayitli_ikincil_3_bolme_basina (p_t)": {**holm_fam([("val", names3)]), **holm_fam([("test", names3)])},
    "F_test_5 + onkayitsiz TC-BN, TR-H05 (7; p_t)": holm_fam([("test", names5 + ["TC-BN [onkayitsiz]", "TR-H05 [onkayitsiz]"])]),
    "A_yazili_bolme_basina_6 (p_W kesin)": {**holm_fam([("val", names6)], "p_W_kesin"), **holm_fam([("test", names6)], "p_W_kesin")},
    "B_bolme_basina_5 (p_perm kesin)": {**holm_fam([("val", names5)], "p_perm_isaret_cevirme_kesin"),
                                        **holm_fam([("test", names5)], "p_perm_isaret_cevirme_kesin")},
}
# alt küme ile 7-seed kıyasının bağımlılığı: ortak 4 seed; korelasyon (H0 altında, eşit varyans) = sqrt(4/7)
holm_out["_altkume_bagimlilik"] = {"ortak_seed": 4, "t_istatistikleri_H0_korelasyonu_yaklasik": math.sqrt(4 / 7),
                                   "not": "Seed 4-7 satırı aynı H0'ı (H05=BN) 7-seed satırının alt kümesinde sınar; ayrı hipotez değil."}
OUTJ["tablo4"] = t4
OUTJ["holm"] = holm_out
for sp_ in SPL:
    for ad in t4[sp_]:
        r_ = t4[sp_][ad]
        for kk in ["delta", "sd", "p_t", "p_W_kesin", "k_neg", "k_pos"]:
            V[f"t4.{sp_}.{ad}.{kk}"] = r_[kk]
        V[f"t4.{sp_}.{ad}.lo"], V[f"t4.{sp_}.{ad}.hi"] = r_["GA95_t"]

# =====================================================================================================
# 5) Örnek / bozulma düzeyi tamamlayıcı analizler (ön-kayıtsız; test, kayıtlı tahminler)
# =====================================================================================================
def ornek_duzeyi(a, b, split):
    """a, b yöntem adları; kazan = a doğru & b yanlış; kayip = a yanlış & b doğru (a'nın lehine kazan)."""
    res = {"seed": {}, "tum_105_tabaka": None}
    KZ, KY = [], []
    for s in SEEDS:
        A = CORR[a][s][:, MASK[split]]; Bm = CORR[b][s][:, MASK[split]]
        kz = (A & ~Bm).sum(1); ky = (~A & Bm).sum(1); KZ.append(kz); KY.append(ky)
        n = int(kz.sum() + ky.sum())
        p_ex = float(stats.binomtest(int(min(kz.sum(), ky.sum())), n, 0.5).pvalue)
        chi_mh = float((kz.sum() - ky.sum()) ** 2 / n)          # eşleştirilmiş MH (bozulma tabakalı) = McNemar (düzeltmesiz)
        het = stats.chi2_contingency(np.c_[kz, ky])            # tabakalar arası homojenlik (15x2)
        res["seed"][s] = {"kazan": int(kz.sum()), "kayip": int(ky.sum()), "delta_puan": float(100 * (ky.sum() - kz.sum()) / A.size),
                          "McNemar_kesin_p": p_ex, "CMH_eslestirilmis_chi2": chi_mh,
                          "CMH_p": float(stats.chi2.sf(chi_mh, 1)), "OR_MH_kazan_kayip": float(kz.sum() / ky.sum()),
                          "tabaka_homojenlik_chi2": float(het.statistic), "tabaka_homojenlik_p": float(het.pvalue),
                          "a_kotu_bozulma_sayisi": int((ky > kz).sum())}
    KZ, KY = np.array(KZ), np.array(KY)
    chi = float((KZ.sum() - KY.sum()) ** 2 / (KZ.sum() + KY.sum()))
    res["tum_105_tabaka"] = {"kazan": int(KZ.sum()), "kayip": int(KY.sum()), "CMH_chi2": chi, "CMH_p": float(stats.chi2.sf(chi, 1)),
                             "OR_MH": float(KZ.sum() / KY.sum()),
                             "UYARI": "7 seed aynı 8000 test görüntüsünü paylaşır; tabakalar bağımsız değildir, p anti-konservatiftir (yalnız betimsel)."}
    res["bozulma_basina_7seed_kazan_kayip"] = {c: [int(KZ[:, i].sum()), int(KY[:, i].sum())] for i, c in enumerate(C)}
    res["max_McNemar_p_seedler"] = max(v["McNemar_kesin_p"] for v in res["seed"].values())
    return res


def bozulma_duzeyi(a, b, split):
    Dm = E(a, split) - E(b, split)          # (7, 15)
    dc = Dm.mean(0)
    kneg = int((dc < 0).sum())
    out = {"d_bozulma_7seed_ort": dict(zip(C, [r4(v) for v in dc])), "k_neg": kneg, "n": NC,
           "wilcoxon_kesin_p": float(stats.wilcoxon(dc, method="exact").pvalue),
           "isaret_p": float(stats.binomtest(kneg, NC, 0.5).pvalue),
           "t_p": float(stats.ttest_1samp(dc, 0).pvalue), "ort": float(dc.mean()), "sd_bozulmalar": float(dc.std(ddof=1)),
           "GA95_t_bozulma": [float(dc.mean() + q * dc.std(ddof=1) / math.sqrt(NC)) for q in stats.t.ppf([0.025, 0.975], NC - 1)]}
    # varyans bileşenleri (iki yönlü, tekrarsız): seed, bozulma, artık
    S_, Cn = Dm.shape; gm = Dm.mean()
    ms_s = Cn * ((Dm.mean(1) - gm) ** 2).sum() / (S_ - 1); ms_c = S_ * ((Dm.mean(0) - gm) ** 2).sum() / (Cn - 1)
    res_ = Dm - Dm.mean(1, keepdims=True) - Dm.mean(0, keepdims=True) + gm
    ms_e = (res_ ** 2).sum() / ((S_ - 1) * (Cn - 1))
    vs, vc, ve = max(0, (ms_s - ms_e) / Cn), max(0, (ms_c - ms_e) / S_), ms_e
    out["varyans_bilesenleri"] = {"seed": vs, "bozulma": vc, "artik_seedxbozulma": ve,
                                  "SE_yalniz_seed": math.sqrt(ms_s / (S_ * Cn)),
                                  "SE_capraz_seed_bozulma": math.sqrt(vs / S_ + vc / Cn + ve / (S_ * Cn))}
    # bootstrap: yalnız seed (bozulmalar sabit), yalnız bozulma, çapraz (seed x bozulma), hiyerarşik (bozulma → seed)
    gg = rng(7); B = B_BOOT
    Ws = np.stack([np.bincount(r_, minlength=S_) for r_ in gg.integers(0, S_, (B, S_))])
    Wc = np.stack([np.bincount(r_, minlength=Cn) for r_ in gg.integers(0, Cn, (B, Cn))])
    v_seed = Ws @ Dm.mean(1) / S_
    v_boz = Wc @ Dm.mean(0) / Cn
    v_cap = np.einsum("bs,sc,bc->b", Ws, Dm, Wc) / (S_ * Cn)
    ci = gg.integers(0, Cn, (B, Cn)); si = gg.integers(0, S_, (B, Cn, S_))
    v_hi = Dm[si, ci[:, :, None]].mean((1, 2))
    pc = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    out["bootstrap_GA95"] = {"yalniz_seed": pc(v_seed), "yalniz_bozulma": pc(v_boz), "capraz_seed_x_bozulma": pc(v_cap),
                             "hiyerarsik_bozulma_sonra_seed": pc(v_hi), "B": B}
    return out


ek6 = {}
for ad, a, b in [("H05-BN", "H05", "N"), ("H05-TC", "H05", "T"), ("H05-KON", "H05", "KON"), ("TC-BN", "T", "N")]:
    ek6[ad] = {sp_: {"ornek_duzeyi": ornek_duzeyi(a, b, sp_), "bozulma_duzeyi": bozulma_duzeyi(a, b, sp_)} for sp_ in SPL}
OUTJ["madde6_tamamlayici"] = ek6
OUTJ["madde6_BN_norm_seed_std"] = {sp_: float(ES("N", sp_).std(ddof=1)) for sp_ in SPL}

# =====================================================================================================
# 6) Metin sayıları: bozulma kırılımı (4.4), seçim oranı, anlaşmazlık, ECE, KT01 tablosu, γ/β
# =====================================================================================================
# 4.4: test, 7-seed ortalaması bozulma farkları
dTN = (E("T", "test") - E("N", "test")).mean(0); dHN = (E("H05", "test") - E("N", "test")).mean(0)
for i, c in enumerate(C):
    V[f"boz.test.TN.{c}"] = dTN[i]; V[f"boz.test.HN.{c}"] = dHN[i]
V["boz.test.TN.noise_min"] = -dTN[:3].max(); V["boz.test.TN.noise_max"] = -dTN[:3].min()

# seçim oranı, anlaşmazlık bölgesi, ECE (val, seed 1-3)
K3 = [1, 2, 3]


def ece(conf, dogru, nbin=15):
    kenar = np.linspace(0, 1, nbin + 1); e = 0.0
    for i in range(nbin):
        m = (conf > kenar[i]) & (conf <= kenar[i + 1]) if i else (conf >= 0) & (conf <= kenar[1])
        if m.any():
            e += m.mean() * abs(dogru[m].mean() - conf[m].mean())
    return 100.0 * e


vm = MASK["val"]
oran = np.array([[100 * SECIM["resmi"][s][k][vm].mean() for k in range(NC)] for s in K3])   # (3,15)
oran_ters = np.array([[100 * SECIM["ters"][s][k][vm].mean() for k in range(NC)] for s in K3])
anl_h, anl_n, anl_pay, ece_h, ece_n, ece_t = [], [], [], [], [], []
for s in K3:
    rh, rn, rp, eh_, en_, et_ = [], [], [], [], [], []
    for k, c in enumerate(C):
        a, b = P["N"][s][c], P["T"][s][c]
        pn, pt = a["pred"][vm], b["pred"][vm]; y = lab[vm]; sec = SECIM["resmi"][s][k][vm]
        ph = np.where(sec, pt, pn); anl = pn != pt
        rh.append(100 * (ph == y)[anl].mean()); rn.append(100 * (pn == y)[anl].mean()); rp.append(100 * anl.mean())
        mpn, mpt = a["maxp"][vm].astype(np.float64), b["maxp"][vm].astype(np.float64)
        eh_.append(ece(np.where(sec, mpt, mpn), ph == y)); en_.append(ece(mpn, pn == y)); et_.append(ece(mpt, pt == y))
    anl_h.append(rh); anl_n.append(rn); anl_pay.append(rp); ece_h.append(eh_); ece_n.append(en_); ece_t.append(et_)
anl_h, anl_n = np.array(anl_h).mean(0), np.array(anl_n).mean(0)
V["sec.gauss"] = oran.mean(0)[0]; V["sec.bright"] = oran.mean(0)[10]
V["sec.snow_pix_min"] = oran.mean(0)[7:14].min(); V["sec.snow_pix_max"] = oran.mean(0)[7:14].max()
V["anl.jpeg.h"], V["anl.jpeg.n"] = anl_h[14], anl_n[14]; V["anl.contrast.h"], V["anl.contrast.n"] = anl_h[11], anl_n[11]
V["anl.pay"] = np.mean(anl_pay); V["ece.h"], V["ece.n"], V["ece.t"] = np.mean(ece_h), np.mean(ece_n), np.mean(ece_t)
V["anl.fark_gt1_bozulma"] = [C[i] for i in range(NC) if anl_h[i] - anl_n[i] > 1]
V["anl.fark_lt-1_bozulma"] = [C[i] for i in range(NC) if anl_h[i] - anl_n[i] < -1]

# Madde 8a: Spearman (seçim oranı ~ konum)
om = oran.mean(0); k_ = np.arange(NC)
sp_res = stats.spearmanr(om, k_)
gperm = rng(11); NPERM = 200000
rk_o = stats.rankdata(om)
perm_r = np.array([stats.pearsonr(rk_o, gperm.permutation(NC)).statistic for _ in range(20000)])
sp8 = {"n_nokta": NC, "birim": "15 bozulma; her nokta seed 1-3 val Tent-seçim oranı ortalaması",
       "rho": float(sp_res.statistic), "p_scipy_t_yaklasim": float(sp_res.pvalue),
       "p_permutasyon_MC_20000": float((np.abs(perm_r) >= abs(sp_res.statistic) - 1e-12).mean()),
       "rho_k3_14": float(stats.spearmanr(om[3:], k_[3:]).statistic), "p_k3_14": float(stats.spearmanr(om[3:], k_[3:]).pvalue),
       "rho_seed": [float(stats.spearmanr(oran[i], k_).statistic) for i in range(3)]}
omt = oran_ters.mean(0)
sp8["ters_akis"] = {"rho_oran_k_ters": float(stats.spearmanr(omt, K_TERS).statistic),
                    "p": float(stats.spearmanr(omt, K_TERS).pvalue),
                    "oran_ters_bozulma": dict(zip(C, [r4(v) for v in omt]))}
d_or = omt - om; d_k = K_TERS - k_; nz = d_k != 0
sp8["bozulma_sabit_etkili"] = {"egim_puan_per_konum": float((d_or[nz] * d_k[nz]).sum() / (d_k[nz] ** 2).sum()),
                               "gec_konumda_oran_yuksek_bozulma": int(((d_or * d_k)[nz] > 0).sum()), "n": int(nz.sum()),
                               "isaret_p": float(stats.binomtest(int(((d_or * d_k)[nz] > 0).sum()), int(nz.sum()), 0.5).pvalue),
                               "spearman_d_oran_d_k": float(stats.spearmanr(d_or[nz], d_k[nz]).statistic),
                               "spearman_p": float(stats.spearmanr(d_or[nz], d_k[nz]).pvalue)}
V["sp.rho"], V["sp.p"] = sp8["rho"], sp8["p_scipy_t_yaklasim"]

# Madde 8b: AUROC küme bootstrap'i (45 seed×bozulma vs 15 bozulma)
def oku_csv(p):
    with open(p) as f:
        rd = list(csv.DictReader(f))
    return {k: np.array([r_[k] for r_ in rd]) for k in rd[0]}


auc8 = {}
for dosya, sinyaller in [("H01-sinyal.csv", ["S1", "S5"]), ("H03-sinyal.csv", ["B0", "Bderin"])]:
    T_ = oku_csv(D / "sonuclar" / dosya)
    sd_ = T_["seed"].astype(int); kk = T_["k"].astype(int); y = T_["T2"].astype(int)
    t2_tutarli = sum(len(set(y[kk == i])) == 1 for i in range(NC))
    for s_ in sinyaller:
        sk = T_[s_].astype(float)
        for alt, m in [("havuz", np.ones(len(y), bool)), ("k3_14", kk >= 3)]:
            a = auroc(sk[m], y[m])
            ci45, _ = kume_boot_auc(sk[m], y[m], (sd_ * 100 + kk)[m], 2000, rng(21))
            ci15, _ = kume_boot_auc(sk[m], y[m], kk[m], 2000, rng(22))
            auc8[f"{s_}.{alt}"] = {"AUROC": a, "GA95_45_kume": ci45, "GA95_15_bozulma_kume": ci15,
                                   "n_batch": int(m.sum()), "n_kume45": int(len(np.unique((sd_ * 100 + kk)[m])))}
            V[f"auc.{s_}.{alt}"] = a
    auc8[f"_{dosya}_T2_seedler_arasi_ayni_bozulma_sayisi"] = int(t2_tutarli)
# Tartışma ρ=0.87: çıkışa yakın kayma (Bson) ~ BN-norm entropisi (S1) — birim kontrolü
T3_ = oku_csv(D / "sonuclar" / "H03-sinyal.csv")
bson, s1h, kk3 = T3_["Bson"].astype(float), T3_["S1_ent_norm_h03"].astype(float), T3_["k"].astype(int)
sp8["tartisma_rho_Bson_S1"] = {"batch_2250": float(stats.spearmanr(bson, s1h).statistic),
                               "bozulma_ortalamasi_15": float(stats.spearmanr([bson[kk3 == i].mean() for i in range(NC)],
                                                                              [s1h[kk3 == i].mean() for i in range(NC)]).statistic),
                               "not": "2250 batch bağımsız değil (45 seed×bozulma kümesi); p raporlanmamalı ya da küme düzeyinde verilmeli."}
V["rho.bson.s1"] = sp8["tartisma_rho_Bson_S1"]["batch_2250"]
OUTJ["madde8_spearman_secim_orani"] = sp8
OUTJ["madde8_auroc"] = auc8
OUTJ_AUC_B0 = auc8["B0.havuz"]["GA95_45_kume"]

# Madde 8c: γ/β regresyonu (val, seed 1-3)
EN, ETR, ET, ETT = E("N", "val", K3), E("TR", "val", K3), E("T", "val", K3), E("Tters", "val", K3)
kres = np.arange(NC)


def fit(EN_, ETR_, ET_, ETT_, idx):
    dres, dters, drs = (ET_ - EN_).mean(0), (ETT_ - EN_).mean(0), (ETR_ - EN_).mean(0)
    y = np.r_[dres[idx], dters[idx]]; x1 = np.r_[drs[idx], drs[idx]]; x2 = np.r_[kres[idx], K_TERS[idx]]
    X = np.c_[np.ones_like(y), x1, x2]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, X, y


coef, X, yv = fit(EN, ETR, ET, ETT, np.arange(NC))
resid = yv - X @ coef; r2 = 1 - (resid ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
g0 = np.random.default_rng(0)
bs = np.array([fit(EN, ETR, ET, ETT, g0.integers(0, NC, NC))[0] for _ in range(2000)])
ci_rep = np.percentile(bs, [2.5, 97.5], axis=0)
# naif OLS SE (30 nokta bağımsız varsayımı) — yanlış referans
s2 = (resid ** 2).sum() / (len(yv) - 3); cov = s2 * np.linalg.inv(X.T @ X); se = np.sqrt(np.diag(cov))
tq = stats.t.ppf(0.975, len(yv) - 3)
# çapraz bootstrap: seed (3) + bozulma (15)
gc = rng(31); bsc = []
for _ in range(5000):
    ss = gc.integers(0, 3, 3); idx = gc.integers(0, NC, NC)
    bsc.append(fit(EN[ss], ETR[ss], ET[ss], ETT[ss], idx)[0])
bsc = np.array(bsc); ci_c = np.percentile(bsc, [2.5, 97.5], axis=0)
per_seed = [fit(EN[[i]], ETR[[i]], ET[[i]], ETT[[i]], np.arange(NC))[0].tolist() for i in range(3)]
dres, dters = (ET - EN).mean(0), (ETT - EN).mean(0)
dk = K_TERS - kres; nz = dk != 0
g_fe = float(((dters - dres)[nz] * dk[nz]).sum() / (dk[nz] ** 2).sum())
kotu = int((((dters - dres) * np.sign(dk))[nz] > 0).sum())
std_t = ETT.std(0, ddof=1)
gb = {"alpha": coef[0], "beta": coef[1], "gamma": coef[2], "R2": r2,
      "GA95_bozulma_cifti_bootstrap_2000_rng0 (makale yontemi, yeniden)": {"beta": ci_rep[:, 1].tolist(), "gamma": ci_rep[:, 2].tolist()},
      "GA95_naif_OLS_30_bagimsiz_nokta (YANLIS referans)": {"beta": [coef[1] - tq * se[1], coef[1] + tq * se[1]],
                                                             "gamma": [coef[2] - tq * se[2], coef[2] + tq * se[2]]},
      "GA95_capraz_seed3_x_bozulma15_bootstrap_5000 (onkayitsiz)": {"beta": ci_c[:, 1].tolist(), "gamma": ci_c[:, 2].tolist()},
      "seed_basina_alpha_beta_gamma": per_seed,
      "gamma_bozulma_sabit_etkili": g_fe, "gec_konum_kotu": kotu, "n_isaret": int(nz.sum()),
      "isaret_p": float(stats.binomtest(kotu, int(nz.sum()), 0.5).pvalue),
      "rho_seedstd_kters": float(stats.spearmanr(std_t, K_TERS).statistic),
      "rho_seedstd_kters_p": float(stats.spearmanr(std_t, K_TERS).pvalue),
      "std_k1_3": float(std_t[[C.index(c) for c in TERS[1:4]]].mean()),
      "std_k12_14": float(std_t[[C.index(c) for c in TERS[12:15]]].mean())}
OUTJ["madde8_gamma_beta"] = gb
V.update({"gb.gamma": coef[2], "gb.beta": coef[1], "gb.alpha": coef[0], "gb.R2": r2, "gb.beta_lo": ci_rep[0, 1],
          "gb.beta_hi": ci_rep[1, 1], "gb.gamma_lo": ci_rep[0, 2], "gb.gamma_hi": ci_rep[1, 2], "gb.fe": g_fe,
          "gb.kotu": kotu, "gb.signp": gb["isaret_p"], "gb.rho": gb["rho_seedstd_kters"], "gb.std13": gb["std_k1_3"],
          "gb.std1214": gb["std_k12_14"], "kt.gauss_res": dres[0], "kt.gauss_ters": dters[0], "kt.pix_res": dres[13],
          "kt.pix_ters": dters[13]})

# KT01 tablosu (seed 1-3)
for sp_ in SPL:
    for m, ad in [("N", "N"), ("T", "T"), ("Tters", "Tters"), ("H05", "H"), ("H05ters", "Hters"), ("KON", "KON"),
                  ("KONters", "KONters")]:
        x = ES(m, sp_, K3); V[f"kt.{sp_}.{ad}.ort"], V[f"kt.{sp_}.{ad}.std"] = x.mean(), x.std(ddof=1)
    for a, b, ad in [("H05", "N", "HN"), ("H05ters", "N", "HtN"), ("H05", "KON", "HK"), ("H05ters", "KONters", "HtKt"),
                     ("KONters", "N", "KtN")]:
        d = ES(a, sp_, K3) - ES(b, sp_, K3); V[f"kt.{sp_}.{ad}"] = d.mean(); V[f"kt.{sp_}.{ad}.kneg"] = int((d < 0).sum())
tc_kaz_res = E("T", "val", K3).mean(0) < E("N", "val", K3).mean(0)
tc_kaz_ter = E("Tters", "val", K3).mean(0) < E("N", "val", K3).mean(0)
bor = np.where(tc_kaz_res, E("T", "val", K3), E("N", "val", K3)).mean(1)
bot = np.where(tc_kaz_ter, E("Tters", "val", K3), E("N", "val", K3)).mean(1)
V["kt.BOres.ort"], V["kt.BOres.std"], V["kt.BOters.ort"], V["kt.BOters.std"] = bor.mean(), bor.std(ddof=1), bot.mean(), bot.std(ddof=1)
V["kt.pay_ters"] = (ES("KONters", "val", K3) - bot).mean()
V["kt.tcwin_res"], V["kt.tcwin_ters"] = int(tc_kaz_res.sum()), int(tc_kaz_ter.sum())

# k0-2 / k3-14 katkıları (7 seed)
for sp_ in SPL:
    dd = E("H05", sp_) - E("N", sp_)
    V[f"katki.{sp_}.k02"] = (dd[:, :3].sum(1) / 15).mean(); V[f"katki.{sp_}.k314"] = (dd[:, 3:].sum(1) / 15).mean()
    V[f"katki.{sp_}.k314_neg"] = int(((dd[:, 3:].sum(1) / 15) < 0).sum())
    V[f"katki.{sp_}.k314_s3"] = dd[2, 3:].sum() / 15

# =====================================================================================================
# 7) Metin ↔ hesap karşılaştırması (satır numaraları main.tex'ten çapa ile bulunur)
# =====================================================================================================
TEXL = TEX.read_text(encoding="utf-8").splitlines() if TEX is not None and TEX.exists() else []


def satir(capa):
    hits = [i + 1 for i, l in enumerate(TEXL) if capa in l]
    return hits[0] if hits else None


t4v, t4t = "t4.val.", "t4.test."
CL = [  # (çapa, açıklama, metin değeri, hesaplanan anahtar ya da değer, tolerans)
    # Tablo 3
    ("Source (adaptasyonsuz) &", "T3 Source val", 44.31, "t3.SRC.val.ort", .005), ("Source (adaptasyonsuz) &", "T3 Source test", 43.32, "t3.SRC.test.ort", .005),
    ("BN-norm (referans) &", "T3 BN val", 20.65, "t3.N.val.ort", .005), ("BN-norm (referans) &", "T3 BN val std", 0.06, "t3.N.val.std", .005),
    ("BN-norm (referans) &", "T3 BN test", 20.39, "t3.N.test.ort", .005), ("BN-norm (referans) &", "T3 BN test std", 0.02, "t3.N.test.std", .005),
    ("Tent-continual & 7 &", "T3 TC val", 20.36, "t3.T.val.ort", .005), ("Tent-continual & 7 &", "T3 TC val std", 0.95, "t3.T.val.std", .005),
    ("Tent-continual & 7 &", "T3 TC test", 19.71, "t3.T.test.ort", .005), ("Tent-continual & 7 &", "T3 TC test std", 0.73, "t3.T.test.std", .005),
    ("H05 min-entropi seçici (önerilen) &", "T3 H05 val", 19.33, "t3.H05.val.ort", .005), ("H05 min-entropi seçici (önerilen) &", "T3 H05 val std", 0.63, "t3.H05.val.std", .005),
    ("H05 min-entropi seçici (önerilen) &", "T3 H05 test", 18.86, "t3.H05.test.ort", .005), ("H05 min-entropi seçici (önerilen) &", "T3 H05 test std", 0.48, "t3.H05.test.std", .005),
    ("Tent-reset [bozulma sınırı oracle]", "T3 TR val", 18.78, "t3.TR.val.ort", .005), ("Tent-reset [bozulma sınırı oracle]", "T3 TR val std", 0.06, "t3.TR.val.std", .005),
    ("Tent-reset [bozulma sınırı oracle]", "T3 TR test", 18.52, "t3.TR.test.ort", .005), ("Tent-reset [bozulma sınırı oracle]", "T3 TR test std", 0.07, "t3.TR.test.std", .005),
    ("Bozulma-oracle [seed-içi, etiketli]", "T3 BO val", 19.17, "t3.BO.val.ort", .005), ("Bozulma-oracle [seed-içi, etiketli]", "T3 BO val std", 0.31, "t3.BO.val.std", .005),
    ("Konum-yalnız [konum + sıra bilgisi] & 7", "T3 KON val", 19.55, "t3.KON.val.ort", .005), ("Konum-yalnız [konum + sıra bilgisi] & 7", "T3 KON val std", 0.15, "t3.KON.val.std", .005),
    ("Konum-yalnız [konum + sıra bilgisi] & 7", "T3 KON test", 19.29, "t3.KON.test.ort", .005), ("Konum-yalnız [konum + sıra bilgisi] & 7", "T3 KON test std", 0.09, "t3.KON.test.std", .005),
    ("Örnek-oracle [etiketli alt sınır]", "T3 OO val", 14.47, "t3.OO.val.ort", .005), ("Örnek-oracle [etiketli alt sınır]", "T3 OO val std", 0.28, "t3.OO.val.std", .005),
    ("Örnek-oracle [etiketli alt sınır]", "T3 OO test", 14.35, "t3.OO.test.ort", .005), ("Örnek-oracle [etiketli alt sınır]", "T3 OO test std", 0.15, "t3.OO.test.std", .005),
]
T4ROWS = {  # (çapa val, çapa test) — tablodaki satır metinleri
    "H05-BN": ("H05 $-$ BN-norm & 7 & \\iyi{$-$1.32", "H05 $-$ BN-norm & 7 & \\iyi{$-$1.53"),
    "H05-BN(s4-7)": ("H05 $-$ BN-norm (seed 4--7) & 4 & \\iyi{$-$1.53", "H05 $-$ BN-norm (seed 4--7) & 4 & \\iyi{$-$1.68"),
    "H05-TC": ("H05 $-$ Tent-continual & 7 & \\iyi{$-$1.03", "H05 $-$ Tent-continual & 7 & \\iyi{$-$0.85"),
    "H05-KON": ("H05 $-$ konum-yalnız & 7 & $-$0.22", "H05 $-$ konum-yalnız & 7 & \\iyi{$-$0.44"),
    "A01a-H05": ("A01a rastgele $-$ H05 & 7 & \\kotu{1.15", "A01a rastgele $-$ H05 & 7 & \\kotu{1.02"),
    "A01b-H05": ("A01b maxp $-$ H05 & 7 & \\iyi{$-$0.07$\\pm$0.04} & [$-$0.10", "A01b maxp $-$ H05 & 7 & \\iyi{$-$0.07$\\pm$0.04} & [$-$0.11"),
}
T4TXT = {  # metin değerleri: (Δ, sd, lo, hi, kneg, p_t, p_W) val / test
    "val": {"H05-BN": (-1.32, .62, -1.89, -.74, 7, "0.0013", "0.016"), "H05-BN(s4-7)": (-1.53, .57, -2.43, -.62, 4, "0.013", "0.12"),
            "H05-TC": (-1.03, .33, -1.34, -.73, 7, "1.7e-4", "0.016"), "H05-KON": (-.22, .51, -.69, .25, 5, "0.30", "0.38"),
            "A01a-H05": (1.15, .23, .93, 1.36, 0, "1.3e-5", "0.016"), "A01b-H05": (-.07, .04, -.10, -.03, 7, "0.0031", "0.016")},
    "test": {"H05-BN": (-1.53, .47, -1.96, -1.10, 7, "1.3e-4", "0.016"), "H05-BN(s4-7)": (-1.68, .40, -2.32, -1.05, 4, "0.0035", "0.12"),
             "H05-TC": (-.85, .28, -1.11, -.59, 7, "2.0e-4", "0.016"), "H05-KON": (-.44, .40, -.81, -.06, 6, "0.029", "0.047"),
             "A01a-H05": (1.02, .20, .84, 1.21, 0, "1.0e-5", "0.016"), "A01b-H05": (-.07, .04, -.11, -.03, 7, "0.0068", "0.016")},
}


def ptol(sv):
    """Metinde gösterilen biçimden (dize) yarım-birim toleransı."""
    sv = str(sv)
    if "e" in sv:
        m, e = sv.split("e"); dec = len(m.split(".")[1]) if "." in m else 0
        return 0.5 * 10 ** (int(e) - dec)
    return 0.5 * 10 ** (-(len(sv.split(".")[1]) if "." in sv else 0))


for sp_ in SPL:
    for ad, tv in T4TXT[sp_].items():
        capa = T4ROWS[ad][0 if sp_ == "val" else 1]
        kk = f"t4.{sp_}.{ad}."
        for nm, txtv, key in zip(["Δ", "sd", "GA alt", "GA üst", "k_neg", "p_t", "p_W"], tv,
                                 ["delta", "sd", "lo", "hi", "k_neg", "p_t", "p_W_kesin"]):
            tol = ptol(txtv) if nm.startswith("p") else (0.5 if nm == "k_neg" else .005)
            CL.append((capa, f"T4 {sp_} {ad} {nm}", float(txtv), kk + key, tol))
# not: n=4 için p_W metinde "0.12"; kesin değer 0.125 (yuvarlama sınırında) — ayrıca raporlanır
TXT = [
    ("Yedi seed'de test hatası", "Özet: H05 test", 18.86, "t3.H05.test.ort", .005),
    ("Yedi seed'de test hatası", "Özet: H05−BN test", 1.53, -V["t4.test.H05-BN.delta"], .005),
    ("Yedi seed'de test hatası", "Özet: H05−TC test", 0.85, -V["t4.test.H05-TC.delta"], .005),
    ("Yedi seed'de test hatası", "Özet: max p_t (≤2e-4)", 2e-4, max(V["t4.test.H05-BN.p_t"], V["t4.test.H05-TC.p_t"]), 0.5e-4),
    ("Yedi seed'de test hatası", "Özet: yeni seed farkı", 1.68, -V["t4.test.H05-BN(s4-7).delta"], .005),
    ("Aynı oranda rastgele seçim hatayı", "Özet: A01a test", 1.02, V["t4.test.A01a-H05.delta"], .005),
    ("Sınırı bilen Tent-reset (18.52)", "Özet: TR test", 18.52, "t3.TR.test.ort", .005),
    ("kural sürekli CIFAR-10-C test kümesinde BN-norm'u 1.53", "Katkı: 1.53", 1.53, -V["t4.test.H05-BN.delta"], .005),
    ("kural sürekli CIFAR-10-C test kümesinde BN-norm'u 1.53", "Katkı: 0.85", 0.85, -V["t4.test.H05-TC.delta"], .005),
    ("konum başına 0.37 puan", "Katkı: γ", 0.37, "gb.gamma", .005),
    ("Sürekli akışta H05 test kümesinde", "5.2: rel. BN %", 7.5, 100 * -V["t4.test.H05-BN.delta"] / V["t3.N.test.ort"], .05),
    ("Sürekli akışta H05 test kümesinde", "5.2: rel. TC %", 4.3, 100 * -V["t4.test.H05-TC.delta"] / V["t3.T.test.ort"], .05),
    ("Sürekli akışta H05 test kümesinde", "5.2: p_t H05−BN", 1.3e-4, "t4.test.H05-BN.p_t", .05e-4),
    ("Sürekli akışta H05 test kümesinde", "5.2: p_t H05−TC", 2.0e-4, "t4.test.H05-TC.p_t", .05e-4),
    ("İki tek strateji arasında tutarlı", "5.2: TC−BN val", 0.29, -V["t4.val.TC-BN [onkayitsiz].delta"], .005),
    ("İki tek strateji arasında tutarlı", "5.2: TC−BN val p_t", 0.45, "t4.val.TC-BN [onkayitsiz].p_t", .005),
    ("İki tek strateji arasında tutarlı", "5.2: TC−BN val k_neg", 5, "t4.val.TC-BN [onkayitsiz].k_neg", .5),
    ("İki tek strateji arasında tutarlı", "5.2: TC−BN test", 0.69, -V["t4.test.TC-BN [onkayitsiz].delta"], .005),
    ("İki tek strateji arasında tutarlı", "5.2: TC−BN test p_t", 0.045, "t4.test.TC-BN [onkayitsiz].p_t", .0005),
    ("İki tek strateji arasında tutarlı", "5.2: TC−BN test p_W", 0.047, "t4.test.TC-BN [onkayitsiz].p_W_kesin", .0005),
    ("İki tek strateji arasında tutarlı", "5.2: TC−BN test k_neg", 6, "t4.test.TC-BN [onkayitsiz].k_neg", .5),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: TR−H05 val", 0.55, -V["t4.val.TR-H05 [onkayitsiz].delta"], .005),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: TR−H05 val p_t", 0.047, "t4.val.TR-H05 [onkayitsiz].p_t", .0005),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: TR−H05 test", 0.33, -V["t4.test.TR-H05 [onkayitsiz].delta"], .005),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: TR−H05 test p_t", 0.10, "t4.test.TR-H05 [onkayitsiz].p_t", .005),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: TR önde seed (test)", 6, "t4.test.TR-H05 [onkayitsiz].k_neg", .5),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: H05reset val", 19.25, "H05reset.val.ort", .005),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: H05reset val std", 0.04, "H05reset.val.std", .005),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: H05reset−TR", 0.47, "t4.val.H05reset-TR [onkayitsiz].delta", .005),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: H05reset TR'yi geçen seed", 0, "t4.val.H05reset-TR [onkayitsiz].k_neg", .5),
    ("Sınırda sıfırlanan Tent-reset H05'ten", "5.2: örnek-oracle aralığı test", 4.51, V["t3.H05.test.ort"] - V["t3.OO.test.ort"], .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: gürültü min", 3.31, "boz.test.TN.noise_min", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: gürültü max", 7.01, "boz.test.TN.noise_max", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: impulse H05", 6.24, -V["boz.test.HN.impulse_noise"], .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: glass H05", -3.97, "boz.test.HN.glass_blur", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: frost H05", -1.34, "boz.test.HN.frost", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: jpeg H05", -3.11, "boz.test.HN.jpeg_compression", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: motion TC", 1.60, "boz.test.TN.motion_blur", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: motion H05", -0.05, "boz.test.HN.motion_blur", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: fog H05", 0.43, "boz.test.HN.fog", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: brightness H05", 1.21, "boz.test.HN.brightness", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: contrast H05", 0.80, "boz.test.HN.contrast", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: fog TC", 2.06, "boz.test.TN.fog", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: brightness TC", 2.73, "boz.test.TN.brightness", .005),
    ("gürültü grubunda Tent-continual BN-norm'dan 3.31", "4.4: contrast TC", 2.75, "boz.test.TN.contrast", .005),
    ("Seçim oranı (Denklem", "4.4: seçim gaussian", 73.9, "sec.gauss", .05), ("Seçim oranı (Denklem", "4.4: seçim brightness", 91.5, "sec.bright", .05),
    ("Seçim oranı (Denklem", "4.4: Spearman ρ", 0.75, "sp.rho", .005), ("Seçim oranı (Denklem", "4.4: Spearman p", 0.0014, "sp.p", .00005),
    ("Seçim oranı (Denklem", "4.4: snow–pixelate min", 87.6, "sec.snow_pix_min", .05), ("Seçim oranı (Denklem", "4.4: snow–pixelate max", 91.5, "sec.snow_pix_max", .05),
    ("Seçim oranı (Denklem", "4.4: jpeg anl H05", 43.5, "anl.jpeg.h", .05), ("Seçim oranı (Denklem", "4.4: jpeg anl BN", 36.2, "anl.jpeg.n", .05),
    ("Seçim oranı (Denklem", "4.4: contrast anl H05", 39.8, "anl.contrast.h", .05), ("Seçim oranı (Denklem", "4.4: contrast anl BN", 53.5, "anl.contrast.n", .05),
    ("Seçim oranı (Denklem", "4.4: ECE H05", 17.95, "ece.h", .005), ("Seçim oranı (Denklem", "4.4: ECE TC", 17.69, "ece.t", .005),
    ("Seçim oranı (Denklem", "4.4: ECE BN", 13.87, "ece.n", .005), ("Seçim oranı (Denklem", "4.4: anlaşmazlık %", 16.1, "anl.pay", .05),
    ("aynı bozulmayı iki konumda gösterir", "5.3: gaussian k=0", -2.52, "kt.gauss_res", .005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: gaussian ters", 1.45, "kt.gauss_ters", .005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: pixelate k=13", 1.92, "kt.pix_res", .005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: pixelate ters", -3.35, "kt.pix_ters", .005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: β alt uç", 1.37, "gb.beta_lo", .005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: FE γ", 0.369, "gb.fe", .0005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: geç konum kötü (n=14)", 12, "gb.kotu", .5),
    ("aynı bozulmayı iki konumda gösterir", "5.3: işaret p", 0.013, "gb.signp", .0005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: std k1–3", 0.32, "gb.std13", .005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: std k12–14", 2.56, "gb.std1214", .005),
    ("aynı bozulmayı iki konumda gösterir", "5.3: ρ std-konum", 0.86, "gb.rho", .005),
    ("$\\gamma$ (konum) & \\multicolumn", "T5 γ", 0.37, "gb.gamma", .005), ("$\\gamma$ (konum) & \\multicolumn", "T5 γ alt", 0.25, "gb.gamma_lo", .005),
    ("$\\gamma$ (konum) & \\multicolumn", "T5 γ üst", 0.49, "gb.gamma_hi", .005),
    ("$\\beta$ (bozulma türü) & \\multicolumn", "T5 β", 1.83, "gb.beta", .005), ("$\\beta$ (bozulma türü) & \\multicolumn", "T5 β üst", 2.27, "gb.beta_hi", .005),
    ("$\\alpha$ [puan]; $R^2$", "T5 α", 0.93, "gb.alpha", .005), ("$\\alpha$ [puan]; $R^2$", "T5 R²", 0.80, "gb.R2", .005),
    ("Tent-continual $<$ BN-norm & 5/15", "T5 TC<BN resmî", 5, "kt.tcwin_res", .5), ("Tent-continual $<$ BN-norm & 5/15", "T5 TC<BN ters", 6, "kt.tcwin_ters", .5),
]
KT = [("BN-norm & 20.68", "N", "val", "N", "N", 20.68, .03, 20.68, .03), ("BN-norm & 20.68", "N", "test", "N", "N", 20.40, .02, 20.40, .02),
      ("Tent-continual & 20.86", "T", "val", "T", "Tters", 20.86, 1.15, 20.60, .67), ("Tent-continual & 20.86", "T", "test", "T", "Tters", 20.05, .97, 19.86, .59),
      ("H05 & 19.65", "H", "val", "H", "Hters", 19.65, .71, 19.43, .61), ("H05 & 19.65", "H", "test", "H", "Hters", 19.07, .58, 19.00, .43),
      ("Konum-yalnız [konum + sıra] & 19.67", "K", "val", "KON", "KONters", 19.67, .16, 20.10, .07),
      ("Konum-yalnız [konum + sıra] & 19.67", "K", "test", "KON", "KONters", 19.34, .14, 19.83, .01)]
for capa, _, sp_, a_res, a_ters, v1, s1, v2, s2_ in KT:
    TXT += [(capa, f"T5 {a_res} {sp_} resmî", v1, f"kt.{sp_}.{a_res}.ort", .005), (capa, f"T5 {a_res} {sp_} resmî std", s1, f"kt.{sp_}.{a_res}.std", .005),
            (capa, f"T5 {a_ters} {sp_} ters", v2, f"kt.{sp_}.{a_ters}.ort", .005), (capa, f"T5 {a_ters} {sp_} ters std", s2_, f"kt.{sp_}.{a_ters}.std", .005)]
TXT += [("Bozulma-oracle [etiketli] & 19.42", "T5 BO resmî", 19.42, "kt.BOres.ort", .005), ("Bozulma-oracle [etiketli] & 19.42", "T5 BO resmî std", .34, "kt.BOres.std", .005),
        ("Bozulma-oracle [etiketli] & 19.42", "T5 BO ters", 19.77, "kt.BOters.ort", .005), ("Bozulma-oracle [etiketli] & 19.42", "T5 BO ters std", .14, "kt.BOters.std", .005)]
for sp_, vals in [("val", (-1.04, 3, -1.25, 3, -.03, 2, -.67, 3)), ("test", (-1.34, 3, -1.40, 3, -.27, 2, -.83, 3))]:
    TXT += [("H05 $-$ BN-norm & \\iyi{$-$1.04", f"T5 H05−BN {sp_} resmî", vals[0], f"kt.{sp_}.HN", .005),
            ("H05 $-$ BN-norm & \\iyi{$-$1.04", f"T5 H05−BN {sp_} resmî k", vals[1], f"kt.{sp_}.HN.kneg", .5),
            ("H05 $-$ BN-norm & \\iyi{$-$1.04", f"T5 H05−BN {sp_} ters", vals[2], f"kt.{sp_}.HtN", .005),
            ("H05 $-$ BN-norm & \\iyi{$-$1.04", f"T5 H05−BN {sp_} ters k", vals[3], f"kt.{sp_}.HtN.kneg", .5),
            ("H05 $-$ konum-yalnız & $-$0.03", f"T5 H05−KON {sp_} resmî", vals[4], f"kt.{sp_}.HK", .005),
            ("H05 $-$ konum-yalnız & $-$0.03", f"T5 H05−KON {sp_} resmî k", vals[5], f"kt.{sp_}.HK.kneg", .5),
            ("H05 $-$ konum-yalnız & $-$0.03", f"T5 H05−KON {sp_} ters", vals[6], f"kt.{sp_}.HtKt", .005),
            ("H05 $-$ konum-yalnız & $-$0.03", f"T5 H05−KON {sp_} ters k", vals[7], f"kt.{sp_}.HtKt.kneg", .5)]
TXT += [("H05 ters sırada da BN-norm'u geçer", "5.3: konum-yalnız ters − BN val", -0.58, "kt.val.KtN", .005),
        ("H05 ters sırada da BN-norm'u geçer", "5.3: pay (oracle vs konum ters)", 0.33, "kt.pay_ters", .005),
        ("H05 ters sırada da BN-norm'u geçer", "5.3: k0–2 test", -0.91, "katki.test.k02", .005),
        ("H05 ters sırada da BN-norm'u geçer", "5.3: k3–14 test", -0.62, "katki.test.k314", .005),
        ("H05 ters sırada da BN-norm'u geçer", "5.3: k0–2 val", -0.90, "katki.val.k02", .005),
        ("H05 ters sırada da BN-norm'u geçer", "5.3: k3–14 val", -0.41, "katki.val.k314", .005),
        ("H05 ters sırada da BN-norm'u geçer", "5.3: geç katkı negatif val", 5, "katki.val.k314_neg", .5),
        ("H05 ters sırada da BN-norm'u geçer", "5.3: geç katkı negatif test", 6, "katki.test.k314_neg", .5),
        ("H05 ters sırada da BN-norm'u geçer", "5.3: seed3 val geç katkı", 0.51, "katki.val.k314_s3", .005),
        ("Oranı koruyup örnekleri rastgele seçen A01a", "5.5: A01a val", 1.15, "t4.val.A01a-H05.delta", .005),
        ("Oranı koruyup örnekleri rastgele seçen A01a", "5.5: A01a test", 1.02, "t4.test.A01a-H05.delta", .005),
        ("Oranı koruyup örnekleri rastgele seçen A01a", "5.5: A01b test p_t", 0.0068, "t4.test.A01b-H05.p_t", .00005),
        ("Oranı koruyup örnekleri rastgele seçen A01a", "5.5: D01 val", 1.53, -V["t4.val.H05-BN(s4-7).delta"], .005),
        ("Oranı koruyup örnekleri rastgele seçen A01a", "5.5: D01 test", 1.68, -V["t4.test.H05-BN(s4-7).delta"], .005),
        ("H01 & ölçüm & AUROC S1", "T6 AUROC S1", 0.94, "auc.S1.havuz", .005), ("H01 & ölçüm & AUROC S1", "T6 AUROC S5", 0.57, "auc.S5.havuz", .005),
        ("H03-A & ölçüm & AUROC B0", "T6 AUROC B0", 0.28, "auc.B0.havuz", .005),
        ("H03-A & ölçüm & AUROC B0", "T6 AUROC Bderin k3–14", 0.57, "auc.Bderin.k3_14", .005),
        ("çıkışa yakın kayma ise BN-norm entropisiyle", "Tartışma ρ(Bson,S1)", 0.87, "rho.bson.s1", .005),
        ("H03-A & ölçüm & AUROC B0", "T6 AUROC B0 GA alt (45 küme)", 0.14, OUTJ_AUC_B0[0], .01),
        ("H03-A & ölçüm & AUROC B0", "T6 AUROC B0 GA üst (45 küme)", 0.44, OUTJ_AUC_B0[1], .01)]
CL += TXT

kars = []
for capa, ad, txtv, key, tol in CL:
    hv = V[key] if isinstance(key, str) else key
    hv = float(hv)
    # metinde büyüklük olarak verilen değerler için işaret serbest değil: doğrudan karşılaştırılır
    ok = abs(hv - txtv) <= tol + 1e-9
    kars.append({"satir": satir(capa), "kalem": ad, "metin": txtv, "hesap": hv, "tolerans": tol, "uyumlu": bool(ok)})
OUTJ["metin_karsilastirma"] = {"toplam": len(kars), "uyusmayan": [k for k in kars if not k["uyumlu"]], "tumu": kars}
OUTJ["degerler"] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in V.items()}


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


OUT.write_text(json.dumps(OUTJ, ensure_ascii=False, indent=1, default=_js), encoding="utf-8")
print(f"yazıldı: {OUT}")
print(f"metin karşılaştırması: {len(kars)} kalem, uyuşmayan {len(OUTJ['metin_karsilastirma']['uyusmayan'])}")
for k in OUTJ["metin_karsilastirma"]["uyusmayan"]:
    print("  UYUŞMAZ", k)
