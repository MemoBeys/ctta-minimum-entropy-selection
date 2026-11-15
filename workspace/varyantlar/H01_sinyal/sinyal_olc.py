#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
sinyal_olc.py — H01: batch düzeyi entropi/güven sinyali continual'da "tent_cont mı, norm mu?" ayrımını taşıyor mu?

SALT-OKUR. Yalnız K3 koşumlarının kaydedilmiş preds_<b>.npy ve metrics.json dosyalarını okur. GPU yok.
Rakip koduna / rakip_kos.py'ye dokunmaz. Model, akış, protokol değişmez.

TEST KİLİDİ: yalnız split["val"] indeksleri değerlendirmeye girer. split["test"] anahtarına erişilmez,
test_kilitli.json açılmaz. Etiketler (labels.npy) yalnız VAL indekslerinde ve yalnız değerlendirmede
(hedef T1/T2, batch-oracle, val hatası) kullanılır.

ETİKETSİZLİK: sinyaller() yalnız iki stratejinin bu batch'teki 200 satırının (pred, maxp, ent) alanlarını alır.
Etiket, bozulma adı, bozulma sınırı, akış konumu (sira) ona verilmez; fazladan alan içeren girdi reddedilir.
Bu, betik başındaki birim testlerle (imza, alan reddi, satır-permütasyon değişmezliği) doğrulanır.

Kullanım:
  env/.venv/bin/python varyantlar/H01_sinyal/sinyal_olc.py            # varsayılan K3 koşumları
  env/.venv/bin/python varyantlar/H01_sinyal/sinyal_olc.py --bootstrap 2000 --rng 0
Çıktı: sonuclar/H01-sinyal.csv (batch başına uzun tablo), sonuclar/H01-ozet.json (özet + karar).
"""
import argparse
import csv
import hashlib
import inspect
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
BOZ = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
       "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
       "jpeg_compression"]  # resmî continual akış sırası (k = 0..14)
GRUPLAR = {"noise": BOZ[0:3], "blur": BOZ[3:7], "weather": BOZ[7:11], "digital": BOZ[11:15]}
GRUP_OF = {b: g for g, bs in GRUPLAR.items() for b in bs}
BS = 200
NB = 10000 // BS  # bozulma başına 50 batch
NSINIF = 10

KOSUMLAR = {  # seed -> (norm run_id, tent_cont run_id); aynı seed = aynı bozulma-içi akış sırası
    1: ("20261004-135241_norm_s1", "20261004-141440_tent_cont_s1"),
    2: ("20261004-143648_norm_s2", "20261004-161047_tent_cont_s2"),
    3: ("20261004-162923_norm_s3", "20261004-164759_tent_cont_s3"),
}
YASAK = {"20261004-145906_tent_cont_s2"}  # geçersiz (GECERSIZ.md)

# ---- ön-kayıtlı sinyaller ve yönleri (kart H01; DEĞİŞTİRİLMEZ) ----
SINYALLER = ["S1", "S2", "S3", "S4", "S5", "S6"]
YON = {"S1": +1, "S2": -1, "S3": +1, "S4": +1, "S5": +1, "S6": None}  # +1: yüksek → Tent; -1: düşük → Tent
BIRINCIL = ["S1", "S5"]
IZINLI_ALAN = ("pred", "maxp", "ent")

# ---- ön-kayıtlı karar eşikleri (kart H01) ----
VAR_HAVUZ, VAR_K314, VAR_SEED = 0.75, 0.65, 0.70
KB_T1, KB_K314 = 0.90, 1.0


# =====================================================================================
# Sinyal hesabı — etiket, bozulma adı, sınır, konum ALMAZ.
# =====================================================================================
def _sadelestir(bp):
    names = bp.dtype.names
    assert names is not None and set(names) <= set(IZINLI_ALAN), f"izinsiz alan: {names}"
    assert len(bp) > 0
    return {k: np.asarray(bp[k]) for k in IZINLI_ALAN}


def marj_entropi(pred):
    """Batch'in sert-etiket sınıf histogramının entropisi (nat)."""
    cnt = np.bincount(np.asarray(pred, dtype=np.int64), minlength=NSINIF).astype(np.float64)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log(p)).sum())


def sinyaller(batch_preds_norm, batch_preds_tc) -> dict:
    """Girdi: aynı batch'in (aynı görüntüler) iki stratejideki satırları; yalnız (pred, maxp, ent)."""
    n = _sadelestir(batch_preds_norm)
    t = _sadelestir(batch_preds_tc)
    assert len(n["pred"]) == len(t["pred"])
    s1 = float(n["ent"].astype(np.float64).mean())
    s2 = float(n["maxp"].astype(np.float64).mean())
    s3 = float(t["ent"].astype(np.float64).mean())
    return {
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "S4": s1 - s3,
        "S5": marj_entropi(t["pred"]) - marj_entropi(n["pred"]),
        "S6": float((n["pred"] != t["pred"]).mean()),
    }


def _birim_testler():
    sig = inspect.signature(sinyaller)
    assert list(sig.parameters) == ["batch_preds_norm", "batch_preds_tc"], sig
    rng = np.random.default_rng(123)
    dt = np.dtype([("pred", "u1"), ("maxp", "<f2"), ("ent", "<f2")])
    a = np.zeros(BS, dt); b = np.zeros(BS, dt)
    for x in (a, b):
        x["pred"] = rng.integers(0, 10, BS); x["maxp"] = rng.random(BS); x["ent"] = rng.random(BS)
    s = sinyaller(a, b)
    perm = rng.permutation(BS)
    s_p = sinyaller(a[perm], b[perm])  # satır sırası (konum) bilgisi kullanılmıyor
    assert all(abs(s[k] - s_p[k]) < 1e-9 for k in s), (s, s_p)
    for fazla in ("sira", "y", "label", "bozulma"):
        dt2 = np.dtype(dt.descr + [(fazla, "<i4")])
        c = np.zeros(BS, dt2)
        try:
            sinyaller(c, c)
        except AssertionError:
            continue
        raise RuntimeError(f"izinsiz alan '{fazla}' reddedilmedi")
    # marjinal entropi: düzgün → ln10, tek sınıf → 0
    assert abs(marj_entropi(np.arange(200) % 10) - math.log(10)) < 1e-12
    assert marj_entropi(np.zeros(200, int)) == 0.0
    return True


# =====================================================================================
# Değerlendirme yardımcıları (etiketli; yalnız val)
# =====================================================================================
def auroc(skor, y):
    skor = np.asarray(skor, float); y = np.asarray(y, int)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(skor)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def kume_bootstrap(skor, y, kume, nboot, rng):
    skor = np.asarray(skor, float); y = np.asarray(y, int)
    uk = np.unique(kume)
    idx = {k: np.flatnonzero(kume == k) for k in uk}
    out = []
    for _ in range(nboot):
        sec = rng.choice(uk, size=len(uk), replace=True)
        ii = np.concatenate([idx[k] for k in sec])
        a = auroc(skor[ii], y[ii])
        if not math.isnan(a):
            out.append(a)
    out = np.asarray(out)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))], int(len(out))


def sifir_ortusme(skor, y):
    skor = np.asarray(skor, float); y = np.asarray(y, int)
    if y.sum() == 0 or (1 - y).sum() == 0:
        return False
    return bool(skor[y == 1].min() > skor[y == 0].max())


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--csv", default=str(WS / "sonuclar" / "H01-sinyal.csv"))
    ap.add_argument("--json", default=str(WS / "sonuclar" / "H01-ozet.json"))
    a = ap.parse_args()
    t0 = time.time()

    assert _birim_testler()

    # ---- etiketler ve val maskesi (yalnız val) ----
    y_all = np.load(WS / "data" / "CIFAR-10-C" / "labels.npy")[40000:50000].astype(np.int64)
    split = json.loads((WS / "data" / "splits" / "c10c_s5_seed0.json").read_text(encoding="utf-8"))
    val = np.asarray(split["val"], dtype=np.int64)
    del split  # test anahtarına erişilmez
    assert len(val) == 2000 and len(np.unique(val)) == 2000 and val.min() >= 0 and val.max() < 10000
    valmask = np.zeros(10000, bool); valmask[val] = True
    yv_full = np.full(10000, -1, np.int64); yv_full[val] = y_all[val]  # val dışı etiket -1 (kullanılmaz)
    del y_all

    # ---- koşumları yükle + bütünlük ----
    butunluk = []
    satirlar = []  # batch başına kayıt
    sure_ns = []
    for sd, (rid_n, rid_t) in KOSUMLAR.items():
        assert rid_n not in YASAK and rid_t not in YASAK
        R = {}
        for ym, rid in (("norm", rid_n), ("tent_cont", rid_t)):
            rd = WS / "runs" / rid
            met = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
            assert int(met["seed"]) == sd, (rid, met["seed"])
            assert met["protokol"] == ("continual" if ym == "tent_cont" else "reset"), (rid, met["protokol"])
            assert not any(k.lower().startswith("test") for k in met), rid
            recs = {}
            errs = []
            for b in BOZ:
                rec = np.load(rd / f"preds_{b}.npy")
                assert rec.shape == (10000,) and np.array_equal(np.sort(rec["sira"].astype(np.int64)), np.arange(10000)), (rid, b)
                ve = 100.0 * float((rec["pred"][val].astype(np.int64) != yv_full[val]).mean())
                d = abs(ve - met[f"val_err_{b}"])
                assert d < 1e-6, (rid, b, ve, met[f"val_err_{b}"])
                butunluk.append({"run_id": rid, "bozulma": b, "val_err_preds": ve, "val_err_metrics": met[f"val_err_{b}"], "fark": d})
                errs.append(ve)
                recs[b] = rec
            vm = float(np.mean(errs))
            assert abs(vm - met["val_mean_err"]) < 1e-6, (rid, vm, met["val_mean_err"])
            butunluk.append({"run_id": rid, "bozulma": "MEAN", "val_err_preds": vm, "val_err_metrics": met["val_mean_err"], "fark": abs(vm - met["val_mean_err"])})
            R[ym] = recs

        for k, b in enumerate(BOZ):
            rn, rt = R["norm"][b], R["tent_cont"][b]
            # eşleştirme: aynı seed'de iki koşum aynı akış sırasını görür
            assert np.array_equal(rn["sira"], rt["sira"]), (sd, b, "sira hizalaması bozuk")
            sira = rn["sira"].astype(np.int64)
            bidx = sira // BS
            vn = 100.0 * float((rn["pred"][val].astype(np.int64) != yv_full[val]).mean())
            vt = 100.0 * float((rt["pred"][val].astype(np.int64) != yv_full[val]).mean())
            T2 = int(vt < vn)
            sel_n = rn[list(IZINLI_ALAN)]  # yalnız etiketsiz alanlar; sira atılır
            sel_t = rt[list(IZINLI_ALAN)]
            # orijinal indeks → akış konumu sırası (batch içi satırları konuma göre dizmek için)
            order = np.argsort(sira, kind="stable")
            for bb in range(NB):
                ii = order[bb * BS:(bb + 1) * BS]  # bu batch'in orijinal indeksleri, akış sırasında
                assert np.all(bidx[ii] == bb) and len(ii) == BS
                tt = time.perf_counter_ns()
                S = sinyaller(sel_n[ii], sel_t[ii])
                sure_ns.append(time.perf_counter_ns() - tt)
                S100 = sinyaller(sel_n[ii[:100]], sel_t[ii[:100]])  # bs=100: batch'in ilk 100 örneği
                vi = ii[valmask[ii]]
                yv = yv_full[vi]
                wn = int((rn["pred"][vi].astype(np.int64) != yv).sum())
                wt = int((rt["pred"][vi].astype(np.int64) != yv).sum())
                vi100 = ii[:100][valmask[ii[:100]]]
                wn100 = int((rn["pred"][vi100].astype(np.int64) != yv_full[vi100]).sum())
                wt100 = int((rt["pred"][vi100].astype(np.int64) != yv_full[vi100]).sum())
                T1 = 1 if wt < wn else (0 if wt > wn else -1)  # -1 = eşitlik (atılır)
                T1_100 = 1 if wt100 < wn100 else (0 if wt100 > wn100 else -1)
                satirlar.append(dict(seed=sd, k=k, bozulma=b, grup=GRUP_OF[b], batch=bb, akis_batch=k * NB + bb,
                                     n_val=int(len(vi)), yanlis_norm=wn, yanlis_tc=wt,
                                     err_norm_b=100.0 * wn / len(vi), err_tc_b=100.0 * wt / len(vi),
                                     val_err_norm_boz=vn, val_err_tc_boz=vt, T2=T2, T1=T1,
                                     n_val_100=int(len(vi100)), T1_100=T1_100,
                                     **S, **{f"{kk}_100": v for kk, v in S100.items()}))

    N = len(satirlar)
    assert N == 3 * 15 * NB
    col = lambda c: np.asarray([r[c] for r in satirlar])  # noqa: E731
    seed = col("seed"); k = col("k"); T2 = col("T2"); T1 = col("T1"); T1_100 = col("T1_100")
    bozid = k; kume = seed * 100 + k  # 45 (seed × bozulma) kümesi
    bidx = col("batch")
    assert col("n_val").sum() == 3 * 15 * 2000
    rng = np.random.default_rng(a.rng)

    def yonlu(s, suf=""):
        v = col(s + suf).astype(float)
        return v * (YON[s] if YON[s] is not None else 1)

    alt = {"havuz": np.ones(N, bool), "k3_14": k >= 3, "k0_2": k <= 2}
    sonuc = {}
    for s in SINYALLER:
        sk = yonlu(s)
        d = {}
        for an, m in alt.items():
            A = auroc(sk[m], T2[m])
            ci, nb = kume_bootstrap(sk[m], T2[m], kume[m], a.bootstrap, rng) if not math.isnan(A) else ([None, None], 0)
            d[f"AUROC_T2_{an}"] = r4(A); d[f"AUROC_T2_{an}_CI95"] = [r4(x) for x in ci]; d[f"AUROC_T2_{an}_nboot"] = nb
            d[f"n_poz_kume_{an}"] = int(len(np.unique(kume[m & (T2 == 1)])))
            d[f"n_kume_{an}"] = int(len(np.unique(kume[m])))
        for sd in KOSUMLAR:
            m = seed == sd
            d[f"AUROC_T2_s{sd}"] = r4(auroc(sk[m], T2[m]))
            m2 = m & (k >= 3)
            d[f"AUROC_T2_k3_14_s{sd}"] = r4(auroc(sk[m2], T2[m2]))
            d[f"sifir_ortusme_k3_14_s{sd}"] = sifir_ortusme(sk[m2], T2[m2])
        m1 = T1 >= 0
        d["AUROC_T1_havuz"] = r4(auroc(sk[m1], T1[m1])); d["n_T1"] = int(m1.sum()); d["n_T1_esitlik_atilan"] = int((~m1).sum())
        ci, _ = kume_bootstrap(sk[m1], T1[m1], kume[m1], a.bootstrap, rng)
        d["AUROC_T1_havuz_CI95"] = [r4(x) for x in ci]
        m1k = m1 & (k >= 3)
        d["AUROC_T1_k3_14"] = r4(auroc(sk[m1k], T1[m1k]))
        # bozulma içi Spearman(yönlü sinyal, Δerr_b = err_norm_b − err_tc_b), 3 seed birleşik, 15 bozulmanın medyanı
        dlt = col("err_norm_b") - col("err_tc_b")
        rho_b = []
        rho_konum = []
        for kk in range(15):
            m = k == kk
            rho_b.append(float(stats.spearmanr(sk[m], dlt[m]).statistic))
            rho_konum.append(float(stats.spearmanr(col(s)[m].astype(float), bidx[m]).statistic))
        d["spearman_bozulma_ici_delta_err_medyan"] = r4(np.median(rho_b))
        d["spearman_bozulma_ici_delta_err_medyan_k3_14"] = r4(np.median(rho_b[3:]))
        d["spearman_bozulma_ici_delta_err"] = {BOZ[i]: r4(x) for i, x in enumerate(rho_b)}
        d["spearman_konum_bozulma_ici_medyan"] = r4(np.median(rho_konum))
        d["spearman_konum_bozulma_ici_max_abs"] = r4(np.max(np.abs(rho_konum)))
        d["spearman_konum_bozulma_ici"] = {BOZ[i]: r4(x) for i, x in enumerate(rho_konum)}
        # bs=100 çeşitlemesi (ilk 100 örnek)
        sk100 = yonlu(s, "_100")
        d["bs100_AUROC_T2_havuz"] = r4(auroc(sk100, T2))
        d["bs100_AUROC_T2_k3_14"] = r4(auroc(sk100[k >= 3], T2[k >= 3]))
        for sd in KOSUMLAR:
            d[f"bs100_AUROC_T2_s{sd}"] = r4(auroc(sk100[seed == sd], T2[seed == sd]))
        m1b = T1_100 >= 0
        d["bs100_AUROC_T1_havuz"] = r4(auroc(sk100[m1b], T1_100[m1b]))
        if YON[s] is None:
            d["abs_AUROC_minus_0.5_havuz"] = r4(abs(d["AUROC_T2_havuz"] - 0.5))
            d["abs_AUROC_minus_0.5_k3_14"] = r4(abs(d["AUROC_T2_k3_14"] - 0.5))
        else:
            seed_ok = all(d[f"AUROC_T2_s{sd}"] >= VAR_SEED for sd in KOSUMLAR)
            d["VAR"] = bool(d["AUROC_T2_havuz"] >= VAR_HAVUZ and d["AUROC_T2_k3_14"] >= VAR_K314 and seed_ok)
            d["VAR_kosullar"] = {"havuz>=0.75": d["AUROC_T2_havuz"] >= VAR_HAVUZ,
                                 "k3_14>=0.65": d["AUROC_T2_k3_14"] >= VAR_K314,
                                 "3/3 seed>=0.70": seed_ok}
            d["bs100_VAR_bilgi"] = bool(d["bs100_AUROC_T2_havuz"] >= VAR_HAVUZ and d["bs100_AUROC_T2_k3_14"] >= VAR_K314
                                        and all(d[f"bs100_AUROC_T2_s{sd}"] >= VAR_SEED for sd in KOSUMLAR))
        sonuc[s] = d

    # ---- sinyaller arası korelasyon ----
    M = np.vstack([col(s).astype(float) for s in SINYALLER])
    kor_sp = stats.spearmanr(M.T).statistic
    kor_pe = np.corrcoef(M)
    korelasyon = {"spearman": {SINYALLER[i]: {SINYALLER[j]: r4(kor_sp[i, j]) for j in range(6)} for i in range(6)},
                  "pearson": {SINYALLER[i]: {SINYALLER[j]: r4(kor_pe[i, j]) for j in range(6)} for i in range(6)}}

    # ---- val hataları: norm, tent_cont, batch-oracle (iyimser), konum-yalnız kontrol, bozulma-oracle (gösterge) ----
    wn = col("yanlis_norm"); wt = col("yanlis_tc")
    vh = {}
    vn_boz = {}; vt_boz = {}
    for sd in KOSUMLAR:
        m = seed == sd
        vn_boz[sd] = np.array([100.0 * wn[m & (k == kk)].sum() / 2000 for kk in range(15)])
        vt_boz[sd] = np.array([100.0 * wt[m & (k == kk)].sum() / 2000 for kk in range(15)])
    tc_kazanir_ort = (np.mean([vt_boz[s] for s in KOSUMLAR], 0) < np.mean([vn_boz[s] for s in KOSUMLAR], 0))
    for sd in KOSUMLAR:
        m = seed == sd
        bor = np.array([100.0 * np.minimum(wn, wt)[m & (k == kk)].sum() / 2000 for kk in range(15)])
        kon = np.array([vt_boz[sd][kk] if kk <= 2 else vn_boz[sd][kk] for kk in range(15)])
        boz_or = np.where(tc_kazanir_ort, vt_boz[sd], vn_boz[sd])
        vh[f"s{sd}"] = {
            "norm": vn_boz[sd].mean(), "tent_cont": vt_boz[sd].mean(),
            "batch_oracle_iyimser": bor.mean(), "konum_yalniz_kontrol": kon.mean(),
            "bozulma_oracle_gosterge": boz_or.mean(),
            "norm_k3_14_toplam_katki": vn_boz[sd][3:].sum() / 15, "batch_oracle_k3_14_toplam_katki": bor[3:].sum() / 15,
            "konum_yalniz_k3_14_toplam_katki": kon[3:].sum() / 15,
        }
        assert abs(vh[f"s{sd}"]["norm"] - json.loads((WS / "runs" / KOSUMLAR[sd][0] / "metrics.json").read_text())["val_mean_err"]) < 1e-6
        assert abs(vh[f"s{sd}"]["tent_cont"] - json.loads((WS / "runs" / KOSUMLAR[sd][1] / "metrics.json").read_text())["val_mean_err"]) < 1e-6
    vh_ozet = {}
    for key in ["norm", "tent_cont", "batch_oracle_iyimser", "konum_yalniz_kontrol", "bozulma_oracle_gosterge"]:
        x = np.array([vh[f"s{sd}"][key] for sd in KOSUMLAR])
        dx = x - np.array([vh[f"s{sd}"]["norm"] for sd in KOSUMLAR])
        vh_ozet[key] = {"ort": r4(x.mean()), "std": r4(x.std(ddof=1)), "seed": [r4(v) for v in x],
                        "delta_norm_ort": r4(dx.mean()), "delta_norm_seed": [r4(v) for v in dx]}
    for sd in KOSUMLAR:
        vh[f"s{sd}"] = {kk: r4(v) for kk, v in vh[f"s{sd}"].items()}

    # T2 haritası (seed × bozulma)
    t2_harita = {f"s{sd}": {BOZ[kk]: int(T2[(seed == sd) & (k == kk)][0]) for kk in range(15)} for sd in KOSUMLAR}

    # ---- kırmızı bayrak ----
    kb = []
    for s in SINYALLER:
        if sonuc[s]["AUROC_T1_havuz"] is not None and sonuc[s]["AUROC_T1_havuz"] > KB_T1:
            kb.append(f"{s}: AUROC_T1 {sonuc[s]['AUROC_T1_havuz']} > 0.90")
        if sonuc[s]["AUROC_T2_k3_14"] is not None and sonuc[s]["AUROC_T2_k3_14"] >= KB_K314 and \
                all(sonuc[s][f"sifir_ortusme_k3_14_s{sd}"] for sd in KOSUMLAR):
            kb.append(f"{s}: k3-14 AUROC_T2 = 1.000 ve 3/3 seed sıfır örtüşme")

    # ---- mekanik karar (kart H01 öldürme kuralı) ----
    var = {s: sonuc[s]["VAR"] for s in ["S1", "S2", "S3", "S4", "S5"]}
    if kb:
        karar = "İNCELE (kırmızı bayrak)"
    elif var["S5"]:
        karar = "S5 VAR → H02 kapısı AÇIK" + ("; S1 VAR" if var["S1"] else "; S1 VAR değil")
    elif not any(var.values()):
        karar = "ENTROPİ HATTI ÖLDÜR (S1–S5 hiçbiri VAR değil); H02 ÖLDÜR (H01 kapısı)"
    elif var["S1"]:
        karar = "İNCELE (S1 VAR, S5 VAR değil); H02 ÖLDÜR (H01 kapısı); eşik ayarı YOK (kullanıcı kararı c)"
    else:
        karar = "S5 VAR değil → H02 ÖLDÜR (H01 kapısı); birincil S1 de VAR değil; VAR olan ikincil: " + \
                ",".join(s for s, v in var.items() if v)

    ozet = {
        "kart": "H01", "betik": str(Path(__file__).relative_to(WS)), "betik_sha256": sha256(__file__),
        "kosumlar": {f"s{sd}": {"norm": v[0], "tent_cont": v[1]} for sd, v in KOSUMLAR.items()},
        "yasak_kosum": sorted(YASAK),
        "girdi": {"labels": "data/CIFAR-10-C/labels.npy[40000:50000] (yalnız val indeksleri)",
                  "split": "data/splits/c10c_s5_seed0.json['val'] (test anahtarına erişilmedi)",
                  "test_kilitli_json_acildi": False},
        "birim_test": "geçti (imza, izinsiz alan reddi, satır-permütasyon değişmezliği, marj entropi)",
        "butunluk": {"kontrol_sayisi": len(butunluk), "max_fark": max(x["fark"] for x in butunluk), "esik": 1e-6,
                     "sira_hizalamasi_norm_tc": "3 seed × 15 bozulmada birebir eşit"},
        "tanimlar": {
            "batch": "sira // 200 (bozulma başına 50 batch, akış batch'i = 50k + batch)",
            "T2": "o seed'de o bozulmada val_err(tent_cont) < val_err(norm) → 1 (eşitlik → 0), batch'e atanır",
            "T1": "batch'in val örneklerinde (≈40) yanlış_tc < yanlış_norm → 1, > → 0, eşitlik atılır",
            "yon": {s: ("yüksek → Tent" if v == 1 else "düşük → Tent" if v == -1 else "yönsüz (keşif)") for s, v in YON.items()},
            "spearman_delta_err": "bozulma içinde (3 seed × 50 batch birleşik) Spearman(yönlü sinyal, err_norm_b − err_tc_b); 15 bozulmanın medyanı",
            "spearman_konum": "bozulma içinde (3 seed birleşik) Spearman(ham sinyal, bozulma-içi batch indeksi 0..49)",
            "bootstrap": f"45 (seed × bozulma) küme üzerinden küme bootstrap, {a.bootstrap} tekrar, yüzdelik %95, rng={a.rng}",
            "bs100": "her 200'lük batch'in akış sırasındaki ilk 100 örneği (bilgi amaçlı)",
            "batch_oracle": "her batch'te val yanlış sayısı az olan strateji (etiketli, İYİMSER, yalnız üst sınır)",
            "konum_yalniz_kontrol": "akışın ilk 150 batch'i (k0–2) tent_cont, sonrası norm (oracle konum bilgisi, yalnız kıyas)",
            "bozulma_oracle_gosterge": "bozulma başına 3-seed ort. val'e göre {norm, tent_cont} seçimi (iyimser, gösterge)",
        },
        "T2_harita": t2_harita,
        "T2_pozitif_sayisi": {f"s{sd}": int(sum(t2_harita[f's{sd}'].values())) for sd in KOSUMLAR},
        "sinyaller": sonuc,
        "sinyal_korelasyon": korelasyon,
        "val_hata": {"seed": vh, "ozet": vh_ozet},
        "sinyal_maliyet_us_per_batch": {"medyan": r4(np.median(sure_ns) / 1e3), "ort": r4(np.mean(sure_ns) / 1e3),
                                        "not": "CPU, sinyaller() çağrısı (6 sinyal, 200 satır), numpy; preds yüklü"},
        "kirmizi_bayrak": kb,
        "VAR": var,
        "karar_mekanik": karar,
        "sure_sn": round(time.time() - t0, 1),
    }
    Path(a.json).write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(a.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        for r in satirlar:
            w.writerow({kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in r.items()})

    # ---- stdout ----
    print(f"birim test OK; bütünlük {len(butunluk)} kontrol, max fark {ozet['butunluk']['max_fark']:.2e}")
    print("T2 pozitif:", ozet["T2_pozitif_sayisi"], {f"s{sd}": [BOZ[i][:6] for i in range(15) if t2_harita[f's{sd}'][BOZ[i]]] for sd in KOSUMLAR})
    print("\n| sinyal | havuz [CI] | k3-14 [CI] | s1 | s2 | s3 | k3-14 s1/s2/s3 | T1 | ρΔerr med | ρkonum med/max | bs100 havuz/k3-14 | VAR |")
    for s in SINYALLER:
        d = sonuc[s]
        print(f"| {s} | {d['AUROC_T2_havuz']} {d['AUROC_T2_havuz_CI95']} | {d['AUROC_T2_k3_14']} {d['AUROC_T2_k3_14_CI95']} | "
              f"{d['AUROC_T2_s1']} | {d['AUROC_T2_s2']} | {d['AUROC_T2_s3']} | "
              f"{d['AUROC_T2_k3_14_s1']}/{d['AUROC_T2_k3_14_s2']}/{d['AUROC_T2_k3_14_s3']} | {d['AUROC_T1_havuz']} | "
              f"{d['spearman_bozulma_ici_delta_err_medyan']} | {d['spearman_konum_bozulma_ici_medyan']}/{d['spearman_konum_bozulma_ici_max_abs']} | "
              f"{d['bs100_AUROC_T2_havuz']}/{d['bs100_AUROC_T2_k3_14']} | {d.get('VAR', '—')} |")
    print("\nval hata:", json.dumps(vh_ozet, ensure_ascii=False))
    print("maliyet µs/batch:", ozet["sinyal_maliyet_us_per_batch"])
    print("kırmızı bayrak:", kb)
    print("KARAR:", karar)
    print("sha256:", ozet["betik_sha256"], "süre", ozet["sure_sn"], "sn")


if __name__ == "__main__":
    main()
