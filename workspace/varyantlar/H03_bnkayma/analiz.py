#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analiz.py — H03 offline analizi: BN-istatistik kayması (katman 0 / derin / son) router sinyali mi,
etiketsiz bozulma-sınırı tespiti ne kadar doğru?

SALT-OKUR. Yalnız kaydedilmiş koşum dosyalarını (bnstat_*.npy, preds_*.npy, metrics.json, config.json),
CIFAR-10-C görüntülerini (hizalama denetimi, yalnız görüntü) ve kaynak checkpoint'in conv1 + ilk BN
istatistiklerini okur. GPU yok, hiçbir koşum dosyasına yazmaz.

TEST KİLİDİ: yalnız split["val"] kullanılır; split["test"] anahtarına erişilmez; test_kilitli.json açılmaz.
Etiketler (labels.npy) yalnız VAL indekslerinde ve yalnız değerlendirmede (T1/T2 hedefi) kullanılır.

ETİKETSİZLİK / ORACLE-DIŞILIK:
  - bn_sinyaller() yalnız bir batch'in 25 katmanlık bnstat satırını alır (etiket/ad/sınır/konum yok).
  - Dedektör (varyantlar/ortak/zskor.olaylar) yalnız D_0 serisini alır. Oracle sınırlar (50k) ve bozulma
    adları YALNIZ olay–sınır eşleştirmesinde (değerlendirme) kullanılır.
  - Dedektör parametreleri (lag 10, eşik 15, etki 0.1) sabit; eşik 10/20 yalnız duyarlılık raporu.

Kullanım:
  env/.venv/bin/python varyantlar/H03_bnkayma/analiz.py [--bootstrap 2000 --rng 0] [--hizalama-yok]
Çıktı: sonuclar/H03-sinyal.csv (batch satırları), sonuclar/H03-ozet.json, sonuclar/H03-olaylar.csv
"""
import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "varyantlar" / "ortak"))
import zskor  # noqa: E402

_spec = importlib.util.spec_from_file_location("sinyal_olc", WS / "varyantlar" / "H01_sinyal" / "sinyal_olc.py")
H01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H01)
auroc, kume_bootstrap, sifir_ortusme, r4, sha256 = H01.auroc, H01.kume_bootstrap, H01.sifir_ortusme, H01.r4, H01.sha256

BOZ = H01.BOZ  # resmî continual sıra (k = 0..14)
GRUP_OF = H01.GRUP_OF
BS, NB, NL = 200, 50, 25
T = 15 * NB  # 750 batch / akış

H03 = {1: "20261005-221902_H03_norm_bnlog_s1", 2: "20261005-222441_H03_norm_bnlog_s2",
       3: "20261005-223018_H03_norm_bnlog_s3"}
K3_NORM = {1: "20261004-135241_norm_s1", 2: "20261004-143648_norm_s2", 3: "20261004-162923_norm_s3"}
K3_TC = {1: "20261004-141440_tent_cont_s1", 2: "20261004-161047_tent_cont_s2", 3: "20261004-164759_tent_cont_s3"}
DUMAN = "20261005-190702_H03_norm_bnlog_duman_s1"  # yalnız bütünlük (seed 1, ilk:2)
DUMAN_ESKI = "20261004-221110_bnlog_duman_norm_ilk2_s1"  # provenance dumanı (seed 1, ilk:2)
STRAT_DUMAN = {"20261004-221200_bnlog_duman_tentcont_ilk3_s0": (0, 3, 10000),  # tent continual, seed 0
               "20261004-221056_bnlog_duman_tent_1k_s0": (0, 1, 1000)}  # tent reset, 1k
YASAK = {"20261005-190923_H03_norm_bnlog_s1", "20261005-192623_H03_norm_bnlog_s1",
         "20261005-194126_H03_norm_bnlog_s2", "20261004-145906_tent_cont_s2"}

# ---- ön-kayıtlı sinyaller (kart H03; DEĞİŞTİRİLMEZ) ----
SINYALLER = ["B0", "Bderin", "Bson"]
YON = {"B0": +1, "Bderin": +1, "Bson": +1}  # yüksek kayma → Tent (kart: B0 açıkça; derin/son: mekanizma satırı)
SON_KATMAN = list(range(16, 25))  # block3.* (16–23) + bn1 (24)
VAR_HAVUZ, VAR_K314, VAR_SEED = 0.75, 0.65, 0.70
# ---- H04 kapısı (kart H03-B) ----
KAPI_ARASI, KAPI_TOPLAM, KAPI_FP, KAPI_GECIKME = 7, 21, 15.0, 3.0
TP_PENCERE = 2  # TP: olay ∈ [50k, 50k+2]
# ---- konum kontrolü (kart H03 (i)) ----
KONUM_YUZDE, KONUM_RHO = 2.0, 0.2
BN_EPS = 1e-5


def bn_sinyaller(bnstat_satiri) -> dict:
    """Bir batch'in 25 BN katmanı kayması (D_0..D_24) → ön-kayıtlı sinyaller. Etiket/ad/sınır/konum ALMAZ."""
    d = np.asarray(bnstat_satiri, dtype=np.float64)
    assert d.shape == (NL,) and np.all(np.isfinite(d)) and np.all(d > 0), d.shape
    return {"B0": math.log(d[0]), "Bderin": math.log(d[1:].mean()), "Bson": math.log(d[SON_KATMAN].mean())}


def _birim_testler():
    assert zskor._birim_testler()
    assert list(inspect.signature(bn_sinyaller).parameters) == ["bnstat_satiri"]
    for kotu in (np.ones(24), np.ones((2, 25)), np.full(25, np.nan)):
        try:
            bn_sinyaller(kotu)
        except AssertionError:
            continue
        raise RuntimeError("bn_sinyaller hatalı girdiyi reddetmedi")
    s = bn_sinyaller(np.arange(1, 26, dtype=float))
    assert abs(s["B0"] - 0.0) < 1e-12 and abs(s["Bson"] - math.log(np.mean(np.arange(17, 26)))) < 1e-12
    assert list(inspect.signature(zskor.olaylar).parameters)[0] == "seri"
    return True


def akis_sirasi(seed, k, n=10000):  # rakip_kos.akis_sirasi ile birebir (denetimde preds 'sira' ile doğrulanır)
    if seed == 0:
        return np.arange(n)
    return np.random.default_rng([seed, k]).permutation(n)


def oku_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# =====================================================================================
# Tespit değerlendirmesi (oracle sınırlar YALNIZ burada)
# =====================================================================================
def sinirlar(sira_listesi):
    out = []
    for j in range(1, len(sira_listesi)):
        a, b = sira_listesi[j - 1], sira_listesi[j]
        out.append({"j": j, "konum": NB * j, "cift": f"{a}→{b}",
                    "tur": "arasi" if GRUP_OF[a] != GRUP_OF[b] else "ici"})
    return out


def degerlendir(olay, snr):
    """olay: list[int]; snr: sinirlar(). Her sınır en çok bir TP alır (penceredeki ilk olay); kalanlar FP."""
    eslesen = {}
    kullanildi = set()
    for s in snr:
        aday = [e for e in olay if s["konum"] <= e <= s["konum"] + TP_PENCERE and e not in kullanildi]
        if aday:
            eslesen[s["j"]] = aday[0]
            kullanildi.add(aday[0])
    fp = [e for e in olay if e not in kullanildi]
    return eslesen, fp


def ozet_tespit(sonuclar_seed, snr):
    """sonuclar_seed: {seed: (olay, eslesen, fp)} → toplu metrikler."""
    n_arasi = sum(1 for s in snr if s["tur"] == "arasi")
    n_ici = len(snr) - n_arasi
    tp = tpa = tpi = nolay = nfp = 0
    gec = []
    seed_d = {}
    for sd, (olay, es, fp) in sonuclar_seed.items():
        a = sum(1 for s in snr if s["j"] in es and s["tur"] == "arasi")
        i = sum(1 for s in snr if s["j"] in es and s["tur"] == "ici")
        g = [es[j] - NB * j for j in es]
        seed_d[f"s{sd}"] = {"TP": len(es), "TP_arasi": a, "TP_ici": i, "olay": len(olay), "FP": len(fp),
                            "recall": r4(len(es) / len(snr)), "precision": r4(len(es) / len(olay)) if olay else None,
                            "gecikmeler": sorted(g), "tespit_edilen_sinirlar": sorted(es)}
        tp += len(es); tpa += a; tpi += i; nolay += len(olay); nfp += len(fp); gec += g
    ns = len(sonuclar_seed)
    rec = tp / (len(snr) * ns)
    prec = tp / nolay if nolay else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if nolay and (prec + rec) > 0 else 0.0
    return {"TP": tp, "N_sinir": len(snr) * ns, "recall": r4(rec),
            "TP_arasi": tpa, "N_arasi": n_arasi * ns, "recall_arasi": r4(tpa / (n_arasi * ns)),
            "TP_ici": tpi, "N_ici": n_ici * ns, "recall_ici": r4(tpi / (n_ici * ns)),
            "olay": nolay, "FP": nfp, "precision": r4(prec), "F1": r4(f1),
            "FP_akis_basi_ort": r4(nfp / ns), "FP_bozulma_basi_ort": r4(nfp / ns / 15),
            "gecikme_medyan": r4(float(np.median(gec))) if gec else None,
            "gecikme_ort": r4(float(np.mean(gec))) if gec else None,
            "gecikme_dagilim": {str(v): int(sum(1 for x in gec if x == v)) for v in sorted(set(gec))},
            "seed": seed_d}


# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--hizalama-yok", action="store_true", help="CPU D_0 yeniden hesap denetimini atla")
    ap.add_argument("--csv", default=str(WS / "sonuclar" / "H03-sinyal.csv"))
    ap.add_argument("--json", default=str(WS / "sonuclar" / "H03-ozet.json"))
    ap.add_argument("--olay-csv", default=str(WS / "sonuclar" / "H03-olaylar.csv"))
    a = ap.parse_args()
    t0 = time.time()
    assert _birim_testler()
    for d in (H03, K3_NORM, K3_TC):
        assert not (set(d.values()) & YASAK)

    # ---- etiketler + val maskesi (yalnız val) ----
    y_all = np.load(WS / "data" / "CIFAR-10-C" / "labels.npy")[40000:50000].astype(np.int64)
    split = oku_json(WS / "data" / "splits" / "c10c_s5_seed0.json")
    val = np.asarray(split["val"], dtype=np.int64)
    del split  # test anahtarına erişilmez
    assert len(val) == 2000 and len(np.unique(val)) == 2000
    valmask = np.zeros(10000, bool); valmask[val] = True
    yv_full = np.full(10000, -1, np.int64); yv_full[val] = y_all[val]
    del y_all

    def val_err(pred):
        return 100.0 * float((pred[val].astype(np.int64) != yv_full[val]).mean())

    butunluk = {"preds_metrics": [], "h03_vs_k3": {}, "bnstat": {}, "config": {}}

    # ---- koşumlar ----
    BN = {}; PR = {}; PK = {}; PT = {}
    for sd in H03:
        rd = WS / "runs" / H03[sd]
        cfg = oku_json(rd / "config.json")
        assert cfg["hipotez"] == "H03" and int(cfg["seed"]) == sd and cfg["ebeveyn"] == K3_NORM[sd], cfg
        assert "--bn-log" in cfg["komut"] and "norm" in cfg["komut"] and (rd / ".done").exists()
        butunluk["config"][f"s{sd}"] = {"kuyruk": cfg["kuyruk"], "asama": cfg["asama"], "ebeveyn": cfg["ebeveyn"],
                                        "baslangic": cfg["baslangic"]}
        meta = oku_json(rd / "bnstat_meta.json")
        assert len(meta["katmanlar"]) == NL and meta["katmanlar"][0] == "block1.layer.0.bn1" and meta["katmanlar"][-1] == "bn1"
        assert meta["katmanlar"][16] == "block3.layer.0.bn1"
        met = oku_json(rd / "metrics.json")
        assert met["yontem"] == "norm" and met["protokol"] == "reset" and int(met["seed"]) == sd
        assert not any(k.lower().startswith("test") for k in met)
        BN[sd] = {}; PR[sd] = {}; PK[sd] = {}; PT[sd] = {}
        for k, b in enumerate(BOZ):
            x = np.load(rd / f"bnstat_{b}.npy")
            assert x.shape == (NB, NL) and x.dtype == np.float32 and np.all(np.isfinite(x)) and np.all(x > 0), (sd, b)
            BN[sd][b] = x.astype(np.float64)
            p = np.load(rd / f"preds_{b}.npy"); PR[sd][b] = p
            pk = np.load(WS / "runs" / K3_NORM[sd] / f"preds_{b}.npy"); PK[sd][b] = pk
            pt = np.load(WS / "runs" / K3_TC[sd] / f"preds_{b}.npy"); PT[sd][b] = pt
            # sıra: H03 = K3 norm = K3 tent_cont = akis_sirasi(seed, k)
            perm = akis_sirasi(sd, k)
            assert np.array_equal(p["sira"].astype(np.int64)[perm], np.arange(10000)), (sd, b, "akış sırası")
            assert np.array_equal(p["sira"], pk["sira"]) and np.array_equal(p["sira"], pt["sira"]), (sd, b)
            ve = val_err(p["pred"])
            assert abs(ve - met[f"val_err_{b}"]) < 1e-6
            butunluk["preds_metrics"].append(abs(ve - met[f"val_err_{b}"]))
        butunluk["bnstat"][f"s{sd}"] = "15 × (50, 25) float32, sonlu, > 0"
        # H03 vs K3 eşi: tahmin düzeyi
        fark = {b: int((PR[sd][b]["pred"] != PK[sd][b]["pred"]).sum()) for b in BOZ}
        maxp = max(float(np.abs(PR[sd][b]["maxp"].astype(np.float64) - PK[sd][b]["maxp"].astype(np.float64)).max()) for b in BOZ)
        metk = oku_json(WS / "runs" / K3_NORM[sd] / "metrics.json")
        nfark = sum(fark.values())
        butunluk["h03_vs_k3"][f"s{sd}"] = {
            "k3_es": K3_NORM[sd], "farkli_tahmin": nfark, "n": 150000, "oran": nfark / 150000,
            "bozulma_basi_max": max(fark.values()), "farkli_bozulmalar": {b: v for b, v in fark.items() if v},
            "val_farkli_tahmin": int(sum(int((PR[sd][b]["pred"][val] != PK[sd][b]["pred"][val]).sum()) for b in BOZ)),
            "maxp_max_abs_fark": maxp,
            "val_mean_err_h03": met["val_mean_err"], "val_mean_err_k3": metk["val_mean_err"],
            "val_mean_err_fark": met["val_mean_err"] - metk["val_mean_err"],
            "egitim_sure_sn_h03": met["egitim_sure_sn"], "egitim_sure_sn_k3": metk["egitim_sure_sn"],
            "ek_sure_yuzde": 100.0 * (met["egitim_sure_sn"] / metk["egitim_sure_sn"] - 1),
            "toplam_sure_sn_h03": met["toplam_sure_sn"], "toplam_sure_sn_k3": metk["toplam_sure_sn"],
            "ek_toplam_sure_yuzde": 100.0 * (met["toplam_sure_sn"] / metk["toplam_sure_sn"] - 1),
            "tepe_bellek_gb_h03": met["tepe_bellek_gb"], "tepe_bellek_gb_k3": metk["tepe_bellek_gb"],
            "rezerve_gb_h03": met.get("tepe_bellek_rezerve_gb"), "rezerve_gb_k3": metk.get("tepe_bellek_rezerve_gb"),
        }

    # ---- duman (yalnız bütünlük): aynı seed, aynı ilk iki bozulma → bnstat / preds aynı olmalı ----
    dum = {}
    for rid in (DUMAN, DUMAN_ESKI):
        dd = {}
        for b in BOZ[:2]:
            x = np.load(WS / "runs" / rid / f"bnstat_{b}.npy").astype(np.float64)
            p = np.load(WS / "runs" / rid / f"preds_{b}.npy") if (WS / "runs" / rid / f"preds_{b}.npy").exists() else None
            dd[b] = {"bnstat_shape": list(x.shape),
                     "D0_max_goreli_fark": float(np.max(np.abs(x[:, 0] - BN[1][b][:, 0]) / BN[1][b][:, 0])),
                     "tum_katman_max_goreli_fark": float(np.max(np.abs(x - BN[1][b]) / BN[1][b])),
                     "farkli_tahmin_vs_H03_s1": None if p is None else int((p["pred"] != PR[1][b]["pred"]).sum())}
        dum[rid] = dd

    # ---- T2 / T1 (H01 tanımı; K3 norm + K3 tent_cont, yalnız val) ----
    satirlar = []
    seriler = {}  # seed -> dict(D0, B0, Bderin, Bson) [750]
    for sd in H03:
        D0s, B0s, Bds, Bss = [], [], [], []
        for k, b in enumerate(BOZ):
            vn = val_err(PK[sd][b]["pred"]); vt = val_err(PT[sd][b]["pred"]); vh = val_err(PR[sd][b]["pred"])
            T2 = int(vt < vn)
            T2_h03 = int(vt < vh)
            sira = PR[sd][b]["sira"].astype(np.int64)
            order = np.argsort(sira, kind="stable")
            for bb in range(NB):
                ii = order[bb * BS:(bb + 1) * BS]
                assert np.all(sira[ii] // BS == bb)
                S = bn_sinyaller(BN[sd][b][bb])
                vi = ii[valmask[ii]]; yv = yv_full[vi]
                wn = int((PK[sd][b]["pred"][vi].astype(np.int64) != yv).sum())
                wt = int((PT[sd][b]["pred"][vi].astype(np.int64) != yv).sum())
                T1 = 1 if wt < wn else (0 if wt > wn else -1)
                s1_h03 = float(PR[sd][b]["ent"][ii].astype(np.float64).mean())
                satirlar.append(dict(seed=sd, k=k, bozulma=b, grup=GRUP_OF[b], batch=bb, akis_batch=k * NB + bb,
                                     D0=float(BN[sd][b][bb, 0]), D_derin_ort=float(BN[sd][b][bb, 1:].mean()),
                                     D_son_ort=float(BN[sd][b][bb, SON_KATMAN].mean()), **S,
                                     S1_ent_norm_h03=s1_h03, n_val=int(len(vi)), yanlis_norm=wn, yanlis_tc=wt,
                                     val_err_norm_boz=vn, val_err_tc_boz=vt, val_err_h03_boz=vh,
                                     T2=T2, T2_h03norm=T2_h03, T1=T1))
                D0s.append(BN[sd][b][bb, 0]); B0s.append(S["B0"]); Bds.append(S["Bderin"]); Bss.append(S["Bson"])
        seriler[sd] = {"D0": np.array(D0s), "B0": np.array(B0s), "Bderin": np.array(Bds), "Bson": np.array(Bss)}
    N = len(satirlar); assert N == 3 * T
    col = lambda c: np.asarray([r[c] for r in satirlar])  # noqa: E731
    seed = col("seed"); k = col("k"); T2 = col("T2"); T1 = col("T1"); bidx = col("batch")
    kume = seed * 100 + k

    # H01 ile tutarlılık (T2, T1, S1)
    h01 = list(csv.DictReader(open(WS / "sonuclar" / "H01-sinyal.csv", encoding="utf-8")))
    assert len(h01) == N
    h01_T2 = np.array([int(r["T2"]) for r in h01]); h01_T1 = np.array([int(r["T1"]) for r in h01])
    h01_S1 = np.array([float(r["S1"]) for r in h01])
    assert np.array_equal(h01_T2, T2) and np.array_equal(h01_T1, T1), "T1/T2 H01 ile uyuşmuyor"
    assert np.array_equal(np.array([int(r["seed"]) * 10000 + int(r["akis_batch"]) for r in h01]), seed * 10000 + col("akis_batch"))
    h01oz = oku_json(WS / "sonuclar" / "H01-ozet.json")
    s1_h03 = col("S1_ent_norm_h03")
    butunluk["H01_tutarlilik"] = {
        "T2_T1_birebir": True, "T2_harita_H01_ozet": h01oz["T2_harita"] == {f"s{sd}": {BOZ[kk]: int(T2[(seed == sd) & (k == kk)][0]) for kk in range(15)} for sd in H03},
        "S1_h03_vs_S1_K3_max_abs": float(np.max(np.abs(s1_h03 - h01_S1))),
        "S1_h03_vs_S1_K3_pearson": float(np.corrcoef(s1_h03, h01_S1)[0, 1]),
        "T2_h03norm_ile_degisen_kume": int(sum(1 for sd in H03 for kk in range(15)
                                               if col("T2_h03norm")[(seed == sd) & (k == kk)][0] != T2[(seed == sd) & (k == kk)][0])),
    }

    # =================================================================================
    # (A) Sinyal varlığı
    # =================================================================================
    rng = np.random.default_rng(a.rng)
    alt = {"havuz": np.ones(N, bool), "k3_14": k >= 3, "k0_2": k <= 2}
    A = {}
    for s in SINYALLER + ["S1_ent_norm_h03"]:
        sk = col(s).astype(float) * (YON.get(s, 1))
        d = {}
        for an, m in alt.items():
            v = auroc(sk[m], T2[m])
            ci, nb = kume_bootstrap(sk[m], T2[m], kume[m], a.bootstrap, rng) if not math.isnan(v) else ([None, None], 0)
            d[f"AUROC_T2_{an}"] = r4(v); d[f"AUROC_T2_{an}_CI95"] = [r4(x) for x in ci]
            d[f"n_poz_kume_{an}"] = int(len(np.unique(kume[m & (T2 == 1)]))); d[f"n_kume_{an}"] = int(len(np.unique(kume[m])))
        for sd in H03:
            m = seed == sd
            d[f"AUROC_T2_s{sd}"] = r4(auroc(sk[m], T2[m]))
            m2 = m & (k >= 3)
            d[f"AUROC_T2_k3_14_s{sd}"] = r4(auroc(sk[m2], T2[m2]))
            d[f"sifir_ortusme_k3_14_s{sd}"] = sifir_ortusme(sk[m2], T2[m2])
        m1 = T1 >= 0
        d["AUROC_T1_havuz"] = r4(auroc(sk[m1], T1[m1])); d["n_T1"] = int(m1.sum())
        ci, _ = kume_bootstrap(sk[m1], T1[m1], kume[m1], a.bootstrap, rng)
        d["AUROC_T1_havuz_CI95"] = [r4(x) for x in ci]
        d["AUROC_T1_k3_14"] = r4(auroc(sk[m1 & (k >= 3)], T1[m1 & (k >= 3)]))
        # bozulma düzeyi (seed başına 15 küme ortalaması) AUROC — gösterge
        km = np.array([sk[kume == c].mean() for c in np.unique(kume)]); kt = np.array([T2[kume == c][0] for c in np.unique(kume)])
        d["AUROC_T2_kume_ortalamasi_45"] = r4(auroc(km, kt))
        if s in SINYALLER:
            seed_ok = all(d[f"AUROC_T2_s{sd}"] >= VAR_SEED for sd in H03)
            d["VAR"] = bool(d["AUROC_T2_havuz"] >= VAR_HAVUZ and d["AUROC_T2_k3_14"] >= VAR_K314 and seed_ok)
            d["VAR_kosullar"] = {"havuz>=0.75": d["AUROC_T2_havuz"] >= VAR_HAVUZ, "k3_14>=0.65": d["AUROC_T2_k3_14"] >= VAR_K314,
                                 "3/3 seed>=0.70": seed_ok}
        A[s] = d

    # bozulma düzeyinde sinyal ortalamaları ve T2 (okuma kolaylığı)
    boz_tablo = {}
    for kk, b in enumerate(BOZ):
        m = k == kk
        boz_tablo[b] = {"D0_ort": r4(col("D0")[m].mean()), "D_derin_ort": r4(col("D_derin_ort")[m].mean()),
                        "D_son_ort": r4(col("D_son_ort")[m].mean()), "S1_ort": r4(s1_h03[m].mean()),
                        "T2_seed": [int(T2[m & (seed == sd)][0]) for sd in H03]}

    # ---- korelasyon: BN sinyalleri vs S1 (ent[norm]) ----
    kor = {}
    for s in SINYALLER:
        v = col(s).astype(float)
        ici = []
        for kk in range(15):
            m = k == kk
            ici.append(float(stats.spearmanr(v[m], s1_h03[m]).statistic))
        bm = np.array([v[k == kk].mean() for kk in range(15)]); sm = np.array([s1_h03[k == kk].mean() for kk in range(15)])
        kor[s] = {"spearman_batch_2250": r4(stats.spearmanr(v, s1_h03).statistic),
                  "pearson_batch_2250": r4(np.corrcoef(v, s1_h03)[0, 1]),
                  "spearman_bozulma_ici_medyan": r4(np.median(ici)),
                  "spearman_bozulma_ici": {BOZ[i]: r4(x) for i, x in enumerate(ici)},
                  "spearman_bozulma_ortalamalari_15": r4(stats.spearmanr(bm, sm).statistic)}
    kor["B0_Bderin_spearman"] = r4(stats.spearmanr(col("B0"), col("Bderin")).statistic)
    kor["B0_Bson_spearman"] = r4(stats.spearmanr(col("B0"), col("Bson")).statistic)
    kor["Bderin_Bson_spearman"] = r4(stats.spearmanr(col("Bderin"), col("Bson")).statistic)

    # =================================================================================
    # (B) Sınır tespiti
    # =================================================================================
    ileri = list(BOZ); ters = list(BOZ[::-1])
    SNR = {"ileri": sinirlar(ileri), "ters": sinirlar(ters)}
    assert [s["j"] for s in SNR["ileri"] if s["tur"] == "arasi"] == [3, 7, 11]

    def seri_al(sd, ad, akis):
        x = seriler[sd][ad]
        if akis == "ileri":
            return x
        blok = x.reshape(15, NB)
        return blok[::-1].reshape(-1)  # bozulma blokları ters, blok içi sıra aynı (D_0 durumsuz)

    DEDEKTORLER = {  # ad: (seri, eşik) — birincil tek; diğerleri yalnız rapor
        "birincil_D0_e15": ("D0", 15.0),
        "ikincil_logD0_e15": ("B0", 15.0),
        "ikincil_Bson_e15": ("Bson", 15.0),
        "duyarlilik_D0_e10": ("D0", 10.0),
        "duyarlilik_D0_e20": ("D0", 20.0),
    }
    tespit = {}
    olay_satir = []
    zler = {}
    for akis in ("ileri", "ters"):
        snr = SNR[akis]; sira_l = ileri if akis == "ileri" else ters
        for dn, (sad, esik) in DEDEKTORLER.items():
            ss = {}
            for sd in H03:
                x = seri_al(sd, sad, akis)
                z, sig = zskor.zskor_izle(x, esik=esik)
                ol = zskor.olaylar(x, esik=esik)
                es, fp = degerlendir(ol, snr)
                ss[sd] = (ol, es, fp)
                if dn == "birincil_D0_e15":
                    zler[(akis, sd)] = z
                ters_es = {v: j for j, v in es.items()}
                for e in ol:
                    kosu = 0
                    while e + kosu < len(sig) and sig[e + kosu] == 1:
                        kosu += 1
                    j = ters_es.get(e)
                    olay_satir.append({"akis": akis, "dedektor": dn, "seed": sd, "olay_batch": e, "blok": e // NB,
                                       "bozulma": sira_l[e // NB], "blok_ici_batch": e % NB, "z": round(float(z[e]), 3),
                                       "kosu_uzunlugu": kosu, "sonuc": "TP" if j is not None else "FP",
                                       "sinir_j": j if j is not None else "", "sinir_cifti": snr[j - 1]["cift"] if j else "",
                                       "sinir_turu": snr[j - 1]["tur"] if j else "", "gecikme": (e - NB * j) if j else ""})
            tespit[f"{akis}/{dn}"] = ozet_tespit(ss, snr)
            # sınır başına tespit sayısı (n/3)
            tespit[f"{akis}/{dn}"]["sinir_basina"] = {s["cift"]: {"tur": s["tur"], "tespit_n3": sum(1 for sd in H03 if s["j"] in ss[sd][1])}
                                                      for s in snr}

    P = tespit["ileri/birincil_D0_e15"]
    kapi_kosul = {
        "recall_arasi>=7/9": P["TP_arasi"] >= KAPI_ARASI,
        "recall_toplam>=21/42": P["TP"] >= KAPI_TOPLAM,
        "FP_akis_basi<=15": P["FP_akis_basi_ort"] <= KAPI_FP,
        "gecikme_medyan<=3": P["gecikme_medyan"] is not None and P["gecikme_medyan"] <= KAPI_GECIKME,
    }
    kapi = all(kapi_kosul.values())

    # ---- D_0 basamak tablosu (sınır öncesi / sonrası 10 batch), ileri ve ters ----
    basamak = {}
    for akis in ("ileri", "ters"):
        tab = []
        for s in SNR[akis]:
            j = s["j"]; per = []
            for sd in H03:
                x = seri_al(sd, "D0", akis)
                on = x[NB * j - 10:NB * j]; son = x[NB * j:NB * j + 10]
                z = zler[(akis, sd)]
                per.append({"on_ort": on.mean(), "son_ort": son.mean(), "oran": son.mean() / on.mean(),
                            "log_oran": math.log(son.mean() / on.mean()),
                            "z_adim_on_std": (son.mean() - on.mean()) / on.std(),
                            "z_sinirda": float(z[NB * j]) if np.isfinite(z[NB * j]) else None,
                            "tespit": j in degerlendir(zskor.olaylar(x), SNR[akis])[0]})
            tab.append({"j": j, "cift": s["cift"], "tur": s["tur"],
                        "D0_on": r4(np.mean([p["on_ort"] for p in per])), "D0_son": r4(np.mean([p["son_ort"] for p in per])),
                        "oran": r4(np.mean([p["oran"] for p in per])), "log_oran": r4(np.mean([p["log_oran"] for p in per])),
                        "z_adim_on_std_ort": r4(np.mean([p["z_adim_on_std"] for p in per])),
                        "z_sinirda_seed": [r4(p["z_sinirda"]) for p in per],
                        "z_sinirda_min": r4(min(abs(p["z_sinirda"]) for p in per if p["z_sinirda"] is not None)),
                        "tespit_n3": sum(p["tespit"] for p in per),
                        "gorunmez_n3_0": sum(p["tespit"] for p in per) == 0})
        basamak[akis] = tab

    # =================================================================================
    # Konum kontrolleri
    # =================================================================================
    konum = {"i_seedler_arasi_D0_ort": {}, "i_spearman_D0_batch": {}, "i_spearman_D0_batch_seed": {}}
    for kk, b in enumerate(BOZ):
        ort = np.array([BN[sd][b][:, 0].mean() for sd in H03])
        konum["i_seedler_arasi_D0_ort"][b] = {"seed_ort": [r4(v) for v in ort],
                                               "aralik_yuzde": r4(100 * (ort.max() - ort.min()) / ort.mean())}
        m = k == kk
        konum["i_spearman_D0_batch"][b] = r4(stats.spearmanr(col("D0")[m], bidx[m]).statistic)
        konum["i_spearman_D0_batch_seed"][b] = [r4(stats.spearmanr(BN[sd][b][:, 0], np.arange(NB)).statistic) for sd in H03]
    yuzde = [v["aralik_yuzde"] for v in konum["i_seedler_arasi_D0_ort"].values()]
    rho = [abs(v) for v in konum["i_spearman_D0_batch"].values()]
    rho_seed = [abs(x) for v in konum["i_spearman_D0_batch_seed"].values() for x in v]
    konum["i_max_aralik_yuzde"] = r4(max(yuzde)); konum["i_max_abs_rho_havuz"] = r4(max(rho))
    konum["i_medyan_abs_rho_havuz"] = r4(np.median(rho))
    konum["i_seed_basi_abs_rho_max"] = r4(max(rho_seed)); konum["i_seed_basi_abs_rho_ge_0.2_sayisi"] = int(sum(x >= KONUM_RHO for x in rho_seed))
    konum["i_ok_yuzde"] = bool(max(yuzde) < KONUM_YUZDE)
    konum["i_ok_rho"] = bool(max(rho) < KONUM_RHO)
    konum["i_ok"] = konum["i_ok_yuzde"] and konum["i_ok_rho"]
    # derin/son sinyaller için de (bilgi)
    for s in ("Bderin", "Bson"):
        konum[f"spearman_{s}_batch_havuz_max_abs"] = r4(max(abs(stats.spearmanr(col(s)[k == kk], bidx[k == kk]).statistic) for kk in range(15)))
    konum["ii_k3_14"] = {s: {"AUROC_T2_k3_14": A[s]["AUROC_T2_k3_14"], "CI95": A[s]["AUROC_T2_k3_14_CI95"],
                             "seed": [A[s][f"AUROC_T2_k3_14_s{sd}"] for sd in H03]} for s in SINYALLER}
    konum["iii_K_TERS_birincil"] = {kk: tespit["ters/birincil_D0_e15"][kk] for kk in
                                    ("TP", "recall", "TP_arasi", "N_arasi", "recall_arasi", "TP_ici", "recall_ici",
                                     "FP_akis_basi_ort", "precision", "F1", "gecikme_medyan")}
    # bozulma içi D_0 değişkenliği (kırmızı bayrak (ii) için)
    cv = [BN[sd][b][:, 0].std() / BN[sd][b][:, 0].mean() for sd in H03 for b in BOZ]
    konum["bozulma_ici_D0_CV_medyan"] = r4(np.median(cv)); konum["bozulma_ici_D0_CV_min"] = r4(min(cv))

    # =================================================================================
    # Hizalama / strateji-bağımsızlık denetimi: D_0'ı görüntü + kaynak conv1'den CPU'da yeniden hesapla
    # =================================================================================
    hiz = {"yapildi": False}
    if not a.hizalama_yok:
        import torch
        torch.set_num_threads(max(1, torch.get_num_threads()))
        ck = torch.load(WS / "rakip" / "models" / "cifar10" / "corruptions" / "Standard.pt", map_location="cpu",
                        weights_only=False)["state_dict"]
        W = ck["conv1.weight"].float()
        mu_s = ck["block1.layer.0.bn1.running_mean"].double(); s2_s = ck["block1.layer.0.bn1.running_var"].double() + BN_EPS

        def d0_hesap(x_u8, perm, nbatch):
            out = []
            with torch.no_grad():
                for c in range(nbatch):
                    xb = torch.from_numpy(np.ascontiguousarray(x_u8[perm[c * BS:(c + 1) * BS]])).permute(0, 3, 1, 2).float() / 255
                    f = torch.nn.functional.conv2d(xb, W, padding=1).double()
                    mu = f.mean(dim=(0, 2, 3)); s2 = f.var(dim=(0, 2, 3), unbiased=False) + BN_EPS
                    d = 0.5 * (s2 / s2_s + s2_s / s2) - 1.0 + 0.5 * (mu - mu_s) ** 2 * (1.0 / s2_s + 1.0 / s2)
                    out.append(float(d.mean()))
            return np.array(out)

        res = {}; karisik = {}
        for kk, b in enumerate(BOZ):
            xall = np.load(WS / "data" / "CIFAR-10-C" / f"{b}.npy", mmap_mode="r")[40000:50000]
            xall = np.asarray(xall)
            for sd in H03:
                cpu = d0_hesap(xall, akis_sirasi(sd, kk), NB)
                res[(sd, b)] = float(np.max(np.abs(cpu - BN[sd][b][:, 0]) / BN[sd][b][:, 0]))
                if sd == 1:  # yanlış hizalama karşılaştırması: başka seed'in sırası
                    karisik[b] = float(np.median(np.abs(d0_hesap(xall, akis_sirasi(2, kk), NB) - BN[1][b][:, 0]) / BN[1][b][:, 0]))
            for rid, (sd0, nboz, n) in STRAT_DUMAN.items():
                if kk < nboz:
                    lg = np.load(WS / "runs" / rid / f"bnstat_{b}.npy").astype(np.float64)
                    cpu = d0_hesap(xall, akis_sirasi(sd0, kk, n), lg.shape[0])
                    res[(rid, b)] = float(np.max(np.abs(cpu - lg[:, 0]) / lg[:, 0]))
        h03_max = max(v for (s_, b), v in res.items() if s_ in H03)
        strat = {rid: max(v for (s_, b), v in res.items() if s_ == rid) for rid in STRAT_DUMAN}
        hiz = {"yapildi": True,
               "tanim": "D_0 = kaynak conv1(x) üzerinde kanal başı batch μ/σ² vs kaynak block1.layer.0.bn1 running "
                        "istatistiği (bn_kayma_tanimi), CPU float64; batch = akis_sirasi(seed, k) sırasındaki 200'lük dilim",
               "H03_max_goreli_fark": h03_max,
               "H03_bozulma_basi_max": {f"s{sd}": {b: r4(res[(sd, b)] * 1e4) for b in BOZ} for sd in H03},
               "H03_bozulma_basi_birim": "göreli fark × 1e4",
               "yanlis_hizalama_referansi_medyan_goreli_fark (s1 değerleri, s2 sırası)": {b: r4(v) for b, v in karisik.items()},
               "strateji_bagimsizlik_tent_dumanlari_max_goreli_fark": strat,
               "not": "GPU'da conv TF32/cuDNN; CPU float32 conv → küçük göreli fark beklenir"}

    # =================================================================================
    # Kırmızı bayraklar ve karar
    # =================================================================================
    kb = []
    if A["B0"]["AUROC_T2_k3_14"] is not None and A["B0"]["AUROC_T2_k3_14"] >= 1.0:
        kb.append(f"(i) AUROC_T2(B0) k3–14 = {A['B0']['AUROC_T2_k3_14']}")
    if P["TP"] == P["N_sinir"] and P["FP"] == 0 and P["gecikme_medyan"] == 0 and konum["bozulma_ici_D0_CV_min"] < 1e-3:
        kb.append("(ii) 42/42 sıfır gecikme sıfır FP ve bozulma içi D_0 varyansı ≈ 0")
    for sd in H03:
        if butunluk["h03_vs_k3"][f"s{sd}"]["oran"] > 1e-4:
            kb.append(f"(iii) s{sd}: tahminler K3 eşinden %{100 * butunluk['h03_vs_k3'][f's{sd}']['oran']:.4f} farklı (> %0.01) → koşum geçersiz")
    hiz_sorun = hiz.get("yapildi") and (hiz["H03_max_goreli_fark"] > 1e-2)
    if hiz_sorun:
        kb.append(f"hizalama: CPU D_0 ile kayıt arasında göreli fark {hiz['H03_max_goreli_fark']:.3g} > 1e-2")

    var = {s: A[s]["VAR"] for s in SINYALLER}
    if var["B0"] or var["Bderin"]:
        karar_A = "VAR (" + ", ".join(s for s in ("B0", "Bderin") if var[s]) + ")"
    else:
        karar_A = "YOK: B0 ve Bderin VAR değil → BN-kayma tabanlı SEÇİCİ alt hattı ÖLDÜR"
    karar_B = "GEÇTİ → H04 açılabilir" if kapi else \
        "GEÇMEDİ → H04 koşturulmadan ÖLDÜR (gerekçe H03-B: " + ", ".join(kk for kk, v in kapi_kosul.items() if not v) + ")"
    incele = []
    if kb:
        incele.append("kırmızı bayrak")
    if not konum["i_ok"]:
        incele.append("konum kontrolü (i) ihlali")
    karar = f"(A) {karar_A}; (B) H04 kapısı {karar_B}"
    if incele:
        karar = "İNCELE (" + ", ".join(incele) + ") — " + karar

    ozet = {
        "kart": "H03", "betik": str(Path(__file__).relative_to(WS)), "betik_sha256": sha256(__file__),
        "zskor": str((WS / "varyantlar" / "ortak" / "zskor.py").relative_to(WS)),
        "zskor_sha256": sha256(WS / "varyantlar" / "ortak" / "zskor.py"),
        "kosumlar": {"H03": H03, "K3_norm_es": K3_NORM, "T2_tent_cont": K3_TC, "duman_butunluk": [DUMAN, DUMAN_ESKI],
                     "strateji_dumanlari": list(STRAT_DUMAN)},
        "yasak_kosum": sorted(YASAK),
        "girdi": {"labels": "labels.npy[40000:50000] yalnız val indeksleri (T1/T2)",
                  "split": "c10c_s5_seed0.json['val'] (test anahtarına erişilmedi)", "test_kilitli_json_acildi": False},
        "birim_test": "geçti (zskor: basamak, önek-nedensellik, ısınma, imza; bn_sinyaller: imza, hatalı girdi reddi)",
        "tanimlar": {
            "B0": "log D_0 (block1.layer.0.bn1 girdisi = conv1(x))", "Bderin": "log ort(D_1..D_24)",
            "Bson": "log ort(D_16..D_24) = block3.* + bn1", "yon": "yüksek → Tent (üçü)",
            "T2": "H01 ile aynı: seed başına bozulmada val_err(tent_cont K3) < val_err(norm K3) → 1, batch'e atanır",
            "T1": "H01 ile aynı: batch val örneklerinde yanlış_tc < yanlış_norm → 1, > → 0, eşitlik atılır",
            "bootstrap": f"45 (seed×bozulma) küme bootstrap, {a.bootstrap} tekrar, yüzdelik %95, rng={a.rng}",
            "dedektor": "zskor.olaylar(D_0 ham seri, lag 10, eşik 15, etki 0.1); 750 batch; ilk 10 ısınma; durum sıfırlanmaz",
            "TP": "olay ∈ [50k, 50k+2]; sınır başına en çok 1 TP (penceredeki ilk olay); diğer bütün olaylar FP",
            "gecikme": "TP olay batch'i − 50k", "sinir_turu": "arasi: k3, k7, k11 (grup değişimi); ici: diğer 11",
            "K_TERS": "aynı D_0 serisinin bozulma blokları ters sırada (blok içi sıra aynı); sınırlar yeniden tanımlanır",
            "basamak": "sınır öncesi 10 / sonrası 10 batch D_0 ortalaması; z_adim = (son−ön)/std(ön); z_sinirda = dedektörün 50k'daki z'si",
        },
        "butunluk": {**butunluk, "preds_metrics": {"kontrol": len(butunluk["preds_metrics"]), "max_fark": max(butunluk["preds_metrics"])},
                     "duman": dum},
        "A_sinyal_varligi": A,
        "VAR": var,
        "bozulma_tablosu": boz_tablo,
        "korelasyon_S1": kor,
        "B_tespit": tespit,
        "H04_kapisi": {"kosullar": kapi_kosul, "GECTI": kapi,
                       "degerler": {"TP_arasi": f"{P['TP_arasi']}/{P['N_arasi']}", "TP_toplam": f"{P['TP']}/{P['N_sinir']}",
                                    "FP_akis_basi_ort": P["FP_akis_basi_ort"], "gecikme_medyan": P["gecikme_medyan"]}},
        "basamak_tablosu": basamak,
        "konum_kontrolu": konum,
        "hizalama_denetimi": hiz,
        "sure_bellek": {
            "ek_egitim_sure_yuzde_seed": [r4(butunluk["h03_vs_k3"][f"s{sd}"]["ek_sure_yuzde"]) for sd in H03],
            "ek_egitim_sure_yuzde_ort": r4(np.mean([butunluk["h03_vs_k3"][f"s{sd}"]["ek_sure_yuzde"] for sd in H03])),
            "ek_toplam_sure_yuzde_ort": r4(np.mean([butunluk["h03_vs_k3"][f"s{sd}"]["ek_toplam_sure_yuzde"] for sd in H03])),
            "egitim_sure_sn_h03": [butunluk["h03_vs_k3"][f"s{sd}"]["egitim_sure_sn_h03"] for sd in H03],
            "egitim_sure_sn_k3": [butunluk["h03_vs_k3"][f"s{sd}"]["egitim_sure_sn_k3"] for sd in H03],
            "tepe_bellek_gb_h03_k3": [butunluk["h03_vs_k3"]["s1"]["tepe_bellek_gb_h03"], butunluk["h03_vs_k3"]["s1"]["tepe_bellek_gb_k3"]],
            "rezerve_gb_h03_k3": [butunluk["h03_vs_k3"]["s1"]["rezerve_gb_h03"], butunluk["h03_vs_k3"]["s1"]["rezerve_gb_k3"]]},
        "kirmizi_bayrak": kb,
        "karar_A": karar_A, "karar_B": karar_B, "karar_mekanik": karar,
        "sure_sn": None,
    }
    ozet["sure_sn"] = round(time.time() - t0, 1)

    def temiz(o):
        if isinstance(o, dict):
            return {str(kk): temiz(v) for kk, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [temiz(v) for v in o]
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        return o

    Path(a.json).write_text(json.dumps(temiz(ozet), ensure_ascii=False, indent=1), encoding="utf-8")
    with open(a.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satirlar[0].keys()) + ["z_birincil", "sinyal_birincil"])
        w.writeheader()
        for i, r in enumerate(satirlar):
            z = zler[("ileri", r["seed"])][r["akis_batch"]]
            sig = 1 if np.isfinite(z) and abs(z) > zskor.ESIK else 0
            w.writerow({**{kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in r.items()},
                        "z_birincil": round(float(z), 4) if np.isfinite(z) else "", "sinyal_birincil": sig})
    with open(a.olay_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(olay_satir[0].keys()))
        w.writeheader()
        for r in olay_satir:
            w.writerow(r)

    # ---- stdout ----
    print("birim test OK; bütünlük:", json.dumps(temiz({kk: {x: v[x] for x in ("farkli_tahmin", "oran", "val_mean_err_fark", "ek_sure_yuzde")}
                                                         for kk, v in butunluk["h03_vs_k3"].items()}), ensure_ascii=False))
    print("H01 tutarlılık:", temiz(butunluk["H01_tutarlilik"]))
    print("duman:", json.dumps(temiz(dum), ensure_ascii=False))
    print("\n| sinyal | havuz [CI] | k3-14 [CI] | s1/s2/s3 | k3-14 s1/s2/s3 | T1 [CI] | 45-küme | VAR |")
    for s in SINYALLER + ["S1_ent_norm_h03"]:
        d = A[s]
        print(f"| {s} | {d['AUROC_T2_havuz']} {d['AUROC_T2_havuz_CI95']} | {d['AUROC_T2_k3_14']} {d['AUROC_T2_k3_14_CI95']} | "
              f"{d['AUROC_T2_s1']}/{d['AUROC_T2_s2']}/{d['AUROC_T2_s3']} | {d['AUROC_T2_k3_14_s1']}/{d['AUROC_T2_k3_14_s2']}/{d['AUROC_T2_k3_14_s3']} | "
              f"{d['AUROC_T1_havuz']} {d['AUROC_T1_havuz_CI95']} | {d['AUROC_T2_kume_ortalamasi_45']} | {d.get('VAR', '—')} |")
    print("korelasyon S1:", json.dumps(temiz({s: {x: kor[s][x] for x in ("spearman_batch_2250", "spearman_bozulma_ici_medyan", "spearman_bozulma_ortalamalari_15")} for s in SINYALLER}), ensure_ascii=False))
    for kk, v in tespit.items():
        print(f"{kk}: TP {v['TP']}/{v['N_sinir']} arası {v['TP_arasi']}/{v['N_arasi']} içi {v['TP_ici']}/{v['N_ici']} "
              f"olay {v['olay']} FP {v['FP']} (akış {v['FP_akis_basi_ort']}) P {v['precision']} F1 {v['F1']} gecikme med {v['gecikme_medyan']}")
    print("H04 kapısı:", kapi_kosul, "→", kapi)
    for akis in ("ileri", "ters"):
        print(f"\nbasamak ({akis}):")
        for r in basamak[akis]:
            print(f"  {r['j']:2d} {r['cift']:40s} {r['tur']:5s} D0 {r['D0_on']:.4f}→{r['D0_son']:.4f} oran {r['oran']:.3f} "
                  f"z_adim {r['z_adim_on_std_ort']:7.2f} z@sınır {r['z_sinirda_seed']} tespit {r['tespit_n3']}/3")
    print("\nkonum:", json.dumps(temiz({kk: v for kk, v in konum.items() if not isinstance(v, dict) or kk.startswith("iii")}), ensure_ascii=False))
    print("hizalama:", json.dumps(temiz({kk: v for kk, v in hiz.items() if kk not in ("H03_bozulma_basi_max",)}), ensure_ascii=False))
    print("süre/bellek:", json.dumps(temiz(ozet["sure_bellek"]), ensure_ascii=False))
    print("kırmızı bayrak:", kb)
    print("KARAR:", karar)
    print("sha256:", ozet["betik_sha256"], "zskor", ozet["zskor_sha256"], "süre", ozet["sure_sn"], "sn")


if __name__ == "__main__":
    main()
