#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
sec_offline.py — H05: örnek düzeyi parametresiz min-entropi çıktı seçicisi (norm ↔ tent_cont), offline.

SALT-OKUR. K3 koşumlarının kaydedilmiş preds_<b>.npy ve metrics.json dosyalarını okur. GPU yok.
Rakip koduna / rakip_kos.py'ye dokunmaz. Seçici yalnız hangi tahminin raporlanacağını belirler; Tent yörüngesi
seçimden bağımsızdır, bu yüzden mevcut tent_cont preds'i gerçek koşumdaki yörüngenin aynısıdır (kart H05).

KURAL (kart H05, ön-kayıtlı, sabit): her örnekte ent_tc < ent_norm (KESİN) ise tent_cont'un pred'i, aksi hâlde
(eşitlik dahil) norm'un pred'i. ent; maxp değil. Eşik, pencere, etiket, konum, bozulma adı/sınırı yok.

TEST KİLİDİ: yalnız split["val"] indeksleri değerlendirilir ve router yalnız val satırlarına uygulanır
(test indeksleri hesaplanmaz). split["test"] anahtarına erişilmez; test_kilitli.json açılmaz. Etiketler
(labels.npy[40000:50000]) yalnız val indekslerinde ve yalnız değerlendirmede kullanılır.
İstisna (yalnız a1 ikincil satırı, H01 ile aynı): batch düzeyi a1 kararı, gerçek çevrimiçi kullanımdaki gibi
batch'in 200 satırının ETİKETSİZ ent ortalamasını kullanır; değerlendirme yine yalnız val.

ETİKETSİZLİK: sec(ent_norm, ent_tc, pred_norm, pred_tc) yalnız aynı örneğin iki modeldeki ent ve pred değerini
alır. Birim testler: imza, izinsiz anahtar kelime/alan reddi, 2-B girdi reddi, satır-permütasyon eşdeğişkenliği,
satır bağımsızlığı (başka satırı değiştirmek bir satırın kararını değiştirmez = geleceği görmez), eşitlik → norm,
fonksiyon gövdesinin başvurduğu adların beyaz listesi (etiket/bozulma/konum değişkenine erişim yok).

Kullanım:
  env/.venv/bin/python varyantlar/H05_ornek_minent/sec_offline.py
  env/.venv/bin/python varyantlar/H05_ornek_minent/sec_offline.py --ters s1=<KT01 run_id>,s2=<...>,s3=<...>
     (KT01 bittikten sonra; çıktılar varsayılan olarak H05-sonuc-ters.{json,csv}, ana kayıt üzerine yazılmaz)
Çıktı: sonuclar/H05-sonuc.json, sonuclar/H05-sonuc.csv (seed × akış × bozulma satırları),
       varyantlar/H05_ornek_minent/metrics_s{1,2,3}.json (rakip_kos anahtar biçimi, test anahtarı yok).
"""
import argparse
import csv
import hashlib
import inspect
import json
import math
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
BOZ = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
       "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
       "jpeg_compression"]  # resmî continual akış sırası (resmî indeks i = 0..14)
GRUPLAR = {"noise": BOZ[0:3], "blur": BOZ[3:7], "weather": BOZ[7:11], "digital": BOZ[11:15]}
GRUP_OF = {b: g for g, bs in GRUPLAR.items() for b in bs}
BS = 200
NB = 10000 // BS
NSINIF = 10
NVAL = 2000
SEEDLER = (1, 2, 3)

KOSUMLAR = {  # seed -> (norm run_id, tent_cont run_id); kart H05 "Ebeveyn varyant"
    1: ("20261004-135241_norm_s1", "20261004-141440_tent_cont_s1"),
    2: ("20261004-143648_norm_s2", "20261004-161047_tent_cont_s2"),
    3: ("20261004-162923_norm_s3", "20261004-164759_tent_cont_s3"),
}
YASAK = {"20261004-145906_tent_cont_s2"}  # kartta yasak (GECERSIZ.md)

# ---- ön-kayıtlı karar eşikleri (kart H05 "Öldürme / TUT kuralı"; DEĞİŞTİRİLMEZ) ----
OLDUR_ORT = Fraction("-0.15")    # ort Δ > −0.15 → ÖLDÜR
OLDUR_POZ_SEED = 2               # ≥2/3 seed Δ_s > 0 → ÖLDÜR
TUT_ORT = Fraction("-0.30")      # ort Δ ≤ −0.30
TUT_K = Fraction("0.10")         # ort K ≤ +0.10
AYRISMIS_K = Fraction("-0.10")   # "konumdan ayrışmış kazanç": 3/3 seed K_s ≤ −0.10
KB_ORT = Fraction("-1.27")       # ort Δ < −1.27 → KIRMIZI BAYRAK / İNCELE
KONUM_YALNIZ_ONKAYIT = 19.67     # kartta yazılı kıyas değeri (H01-ozet: 19.6733)
YAKIN_ESIT = 1e-3                # (f) float16 duyarlılığı: |ent_tc − ent_norm| < 1e-3
# Birim: bir seed'de 15 × 2000 = 30.000 val örneği → 1 yanlış = 100/30000 = 1/300 puan.
PUAN_PAYDA_SEED = 300


# =====================================================================================
# KARAR FONKSİYONU — etiket, bozulma adı, sınır, konum (sira) ALMAZ.
# =====================================================================================
def sec(ent_norm, ent_tc, pred_norm, pred_tc):
    """Örnek başına: ent_tc < ent_norm (kesin) → pred_tc; aksi hâlde (eşitlik dahil) pred_norm."""
    en = np.asarray(ent_norm)
    et = np.asarray(ent_tc)
    pn = np.asarray(pred_norm)
    pt = np.asarray(pred_tc)
    for x in (en, et, pn, pt):
        assert x.dtype.names is None, "yapılı dizi (ek alan) reddedildi"
        assert x.ndim == 1, "yalnız 1-B örnek vektörü kabul edilir"
    assert en.shape == et.shape == pn.shape == pt.shape
    return np.where(et < en, pt, pn)


SEC_IZINLI_ADLAR = {"np", "asarray", "dtype", "names", "ndim", "shape", "where"}


def _birim_testler():
    # (1) imza
    sig = inspect.signature(sec)
    assert list(sig.parameters) == ["ent_norm", "ent_tc", "pred_norm", "pred_tc"], sig
    assert all(p.kind == p.POSITIONAL_OR_KEYWORD and p.default is p.empty for p in sig.parameters.values())
    # (2) gövde yalnız beyaz listedeki adlara başvurur (etiket/bozulma/konum global'ine erişim yok)
    adlar = set(sec.__code__.co_names)
    assert adlar <= SEC_IZINLI_ADLAR, f"sec() izinsiz ada başvuruyor: {adlar - SEC_IZINLI_ADLAR}"
    assert sec.__code__.co_freevars == () and sec.__defaults__ is None
    rng = np.random.default_rng(5)
    n = 500
    en = rng.random(n).astype(np.float16); et = rng.random(n).astype(np.float16)
    pn = rng.integers(0, 10, n).astype(np.uint8); pt = rng.integers(0, 10, n).astype(np.uint8)
    out = sec(en, et, pn, pt)
    assert np.array_equal(out, np.where(et < en, pt, pn))
    # (3) izinsiz anahtar kelime → TypeError
    for fazla in ("y", "label", "bozulma", "sira", "sinir", "konum"):
        try:
            sec(en, et, pn, pt, **{fazla: np.zeros(n)})
        except TypeError:
            continue
        raise RuntimeError(f"izinsiz argüman '{fazla}' reddedilmedi")
    # (4) izinsiz alanlı yapılı dizi → reddedilir
    for fazla in ("sira", "y", "label", "bozulma"):
        dt = np.dtype([("ent", "<f2"), (fazla, "<i4")])
        c = np.zeros(n, dt)
        try:
            sec(c, c, pn, pt)
        except AssertionError:
            continue
        raise RuntimeError(f"yapılı girdi ('{fazla}' alanı) reddedilmedi")
    # (5) 2-B girdi (ör. konum sütunu eklenmiş) reddedilir
    try:
        sec(np.stack([en, en]), np.stack([et, et]), np.stack([pn, pn]), np.stack([pt, pt]))
    except AssertionError:
        pass
    else:
        raise RuntimeError("2-B girdi reddedilmedi")
    # (6) satır-permütasyon eşdeğişkenliği: sec(x[perm]) == sec(x)[perm]
    for _ in range(5):
        perm = rng.permutation(n)
        assert np.array_equal(sec(en[perm], et[perm], pn[perm], pt[perm]), out[perm])
    # (7) satır bağımsızlığı (geleceği görmez): i'den sonraki satırları değiştirmek i'nin çıktısını değiştirmez
    i = 100
    en2, et2, pn2, pt2 = en.copy(), et.copy(), pn.copy(), pt.copy()
    en2[i + 1:] = rng.random(n - i - 1); et2[i + 1:] = rng.random(n - i - 1)
    pn2[i + 1:] = rng.integers(0, 10, n - i - 1); pt2[i + 1:] = rng.integers(0, 10, n - i - 1)
    assert np.array_equal(sec(en2, et2, pn2, pt2)[:i + 1], out[:i + 1])
    # (8) eşitlik → norm; kesin küçük → tc; büyük → norm; NaN → norm
    e = np.array([0.5, 0.4, 0.6, np.nan], np.float16)
    r = sec(np.array([0.5, 0.5, 0.5, 0.5], np.float16), e, np.array([1, 1, 1, 1]), np.array([2, 2, 2, 2]))
    assert r.tolist() == [1, 2, 1, 1], r
    return True


# =====================================================================================
# Değerlendirme yardımcıları (etiketli; yalnız val)
# =====================================================================================
def ece(conf, dogru, nbin=15):
    """scripts/hata_kirilim.py ile aynı tanım (15 eşit genişlikte bin, maxp)."""
    kenar = np.linspace(0, 1, nbin + 1)
    e = 0.0
    for i in range(nbin):
        m = (conf > kenar[i]) & (conf <= kenar[i + 1]) if i else (conf >= 0) & (conf <= kenar[1])
        if m.any():
            e += m.mean() * abs(dogru[m].mean() - conf[m].mean())
    return 100.0 * e


def mcnemar_p(a_dogru, b_dogru):
    b = int((a_dogru & ~b_dogru).sum()); c = int((~a_dogru & b_dogru).sum())
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kosum_yukle(runs_kok, rid, sd, protokol, valmask, yv_full, val, butunluk, bozulma_sirasi=None):
    """preds → metrics bütünlüğü (H01 ile aynı, < 1e-6) + damga + GEÇERSİZ denetimi."""
    assert rid not in YASAK, rid
    rd = Path(runs_kok) / rid
    assert not (rd / "GECERSIZ.md").exists(), f"{rid} GEÇERSİZ"
    done = json.loads((rd / ".done").read_text(encoding="utf-8"))
    assert int(done["rc"]) == 0 and done.get("metrics_var", True), (rid, done.get("rc"))
    met = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    assert int(met["seed"]) == sd, (rid, met["seed"])
    assert met["protokol"] == protokol, (rid, met["protokol"])
    assert not any(k.lower().startswith("test") for k in met), rid
    if bozulma_sirasi is not None:
        assert met.get("bozulma_sirasi") == bozulma_sirasi, (rid, met.get("bozulma_sirasi"))
    recs, errs = {}, []
    for b in BOZ:
        rec = np.load(rd / f"preds_{b}.npy")
        assert rec.shape == (10000,) and np.array_equal(np.sort(rec["sira"].astype(np.int64)), np.arange(10000)), (rid, b)
        assert np.all(np.isfinite(rec["ent"][val].astype(np.float32))), (rid, b, "ent sonlu değil")
        ve = 100.0 * float((rec["pred"][val].astype(np.int64) != yv_full[val]).mean())
        d = abs(ve - met[f"val_err_{b}"])
        assert d < 1e-6, (rid, b, ve, met[f"val_err_{b}"])
        butunluk.append({"run_id": rid, "bozulma": b, "fark": d})
        errs.append(ve)
        recs[b] = rec
    vm = float(np.mean(errs))
    assert abs(vm - met["val_mean_err"]) < 1e-6, (rid, vm, met["val_mean_err"])
    butunluk.append({"run_id": rid, "bozulma": "MEAN", "fark": abs(vm - met["val_mean_err"])})
    return recs, met


# =====================================================================================
def akis_degerlendir(akis, R_norm, R_tc, val, valmask, yv_full):
    """Bir akış (resmi/ters) için seed × bozulma satırları. k = o akıştaki konum."""
    satirlar = []
    batch_satir = []  # (seed, akis_batch, k, n_val_b, tent_secilen_val_b)
    sonda = {}  # (sd, b) -> dict of per-sample arrays (val) for pooled stats
    for sd in SEEDLER:
        for i, b in enumerate(BOZ):
            k = i if akis == "resmi" else 14 - i
            rn, rt = R_norm[sd][b], R_tc[sd][b]
            assert np.array_equal(rn["sira"], rt["sira"]), (akis, sd, b, "sira hizalaması bozuk")
            y = yv_full[val]
            pn = rn["pred"][val].astype(np.int64); pt = rt["pred"][val].astype(np.int64)
            en = rn["ent"][val]; et = rt["ent"][val]  # ent: norm → norm koşumundan, tc → tent_cont koşumundan
            mpn = rn["maxp"][val].astype(np.float64); mpt = rt["maxp"][val].astype(np.float64)
            # --- KARAR (etiketsiz) ---
            ph = sec(en, et, pn, pt)
            s_tc = et < en  # sec ile aynı kural, seçim göstergesi
            assert np.array_equal(ph, np.where(s_tc, pt, pn))
            # --- değerlendirme (etiketli, yalnız val) ---
            dn = pn == y; dt_ = pt == y; dh = ph == y
            w_n = int((~dn).sum()); w_t = int((~dt_).sum()); w_h = int((~dh).sum())
            w_oo = int((~dn & ~dt_).sum())  # örnek-oracle: ikisi de yanlış
            anl = pn != pt
            # a1: batch düzeyi (200 satırın etiketsiz ent ortalaması), eşitlikte norm
            sira = rn["sira"].astype(np.int64)
            bidx = sira // BS
            ort_n = np.bincount(bidx, weights=rn["ent"].astype(np.float64), minlength=NB) / BS
            ort_t = np.bincount(bidx, weights=rt["ent"].astype(np.float64), minlength=NB) / BS
            a1_tc_b = ort_t < ort_n
            vb = bidx[val]
            pa1 = np.where(a1_tc_b[vb], pt, pn)
            w_a1 = int((pa1 != y).sum())
            # batch-oracle (iyimser): batch başına val yanlışı az olan (eşitlikte norm)
            wnb = np.bincount(vb, weights=(~dn).astype(float), minlength=NB)
            wtb = np.bincount(vb, weights=(~dt_).astype(float), minlength=NB)
            w_bo = int(np.minimum(wnb, wtb).sum())
            # (f) float16 duyarlılığı
            yakin = anl & (np.abs(et.astype(np.float32) - en.astype(np.float32)) < YAKIN_ESIT)
            ph_flip = np.where(yakin, np.where(s_tc, pn, pt), ph)
            w_flip = int((ph_flip != y).sum())
            tek_dogru_yakin = int((yakin & (dn ^ dt_)).sum())
            # (d) ECE15 ve tepe sınıf payı
            conf_h = np.where(s_tc, mpt, mpn)
            cnt = np.bincount(ph, minlength=NSINIF)
            # batch başına Tent-seçim (val satırları) — konum Spearman'ı için
            nvb = np.bincount(vb, minlength=NB); tsb = np.bincount(vb, weights=s_tc.astype(float), minlength=NB)
            for bb in range(NB):
                batch_satir.append((sd, k * NB + bb, k, bb, int(nvb[bb]), float(tsb[bb])))
            n_anl = int(anl.sum())
            satirlar.append(dict(
                akis=akis, seed=sd, k=k, bozulma=b, grup=GRUP_OF[b], n_val=int(len(val)),
                yanlis_norm=w_n, yanlis_tc=w_t, yanlis_h05=w_h, yanlis_a1=w_a1, yanlis_ornek_oracle=w_oo,
                yanlis_batch_oracle=w_bo,
                val_norm=100.0 * w_n / NVAL, val_tc=100.0 * w_t / NVAL, val_h05=100.0 * w_h / NVAL,
                val_a1=100.0 * w_a1 / NVAL, val_ornek_oracle=100.0 * w_oo / NVAL, val_batch_oracle=100.0 * w_bo / NVAL,
                d_h05_norm=100.0 * (w_h - w_n) / NVAL, d_h05_tc=100.0 * (w_h - w_t) / NVAL,
                tent_secim_yuzde=100.0 * float(s_tc.mean()),
                a1_tent_batch_sayisi=int(a1_tc_b.sum()),
                anlasmazlik_yuzde=100.0 * n_anl / NVAL, n_anlasmazlik=n_anl,
                anl_dogru_h05_yuzde=(100.0 * float(dh[anl].mean())) if n_anl else float("nan"),
                anl_dogru_norm_yuzde=(100.0 * float(dn[anl].mean())) if n_anl else float("nan"),
                anl_dogru_tc_yuzde=(100.0 * float(dt_[anl].mean())) if n_anl else float("nan"),
                anl_tent_secim_yuzde=(100.0 * float(s_tc[anl].mean())) if n_anl else float("nan"),
                yakin_esit_anl_yuzde=(100.0 * float(yakin.sum()) / n_anl) if n_anl else float("nan"),
                n_yakin_esit_anl=int(yakin.sum()), yakin_tek_dogru=tek_dogru_yakin, yanlis_h05_flip=w_flip,
                ece15_h05=ece(conf_h, dh), ece15_norm=ece(mpn, dn), ece15_tc=ece(mpt, dt_),
                tepe_payi_h05=100.0 * cnt.max() / NVAL, tepe_sinif_h05=int(cnt.argmax()),
                mcnemar_p_h05_norm=mcnemar_p(dh, dn),
            ))
            sonda[(sd, b)] = dict(dh=dh, dn=dn)
    return satirlar, batch_satir, sonda


def akis_ozet(akis, satirlar, batch_satir, sonda, vh_h01=None):
    """Seed başına val, Δ, K, k0–2, kontroller, karar sayıları (tam sayılarla)."""
    S = [r for r in satirlar if r["akis"] == akis]
    by = {(r["seed"], r["k"]): r for r in S}
    seed_ozet = {}
    for sd in SEEDLER:
        rr = [by[(sd, k)] for k in range(15)]
        W = {key: sum(r[key] for r in rr) for key in ["yanlis_norm", "yanlis_tc", "yanlis_h05", "yanlis_a1",
                                                     "yanlis_ornek_oracle", "yanlis_batch_oracle", "yanlis_h05_flip"]}
        D = W["yanlis_h05"] - W["yanlis_norm"]
        Kc = sum(by[(sd, k)]["yanlis_h05"] - by[(sd, k)]["yanlis_norm"] for k in range(3, 15))
        K02 = sum(by[(sd, k)]["yanlis_h05"] - by[(sd, k)]["yanlis_norm"] for k in range(0, 3))
        assert D == Kc + K02
        kon = sum((by[(sd, k)]["yanlis_tc"] if k <= 2 else by[(sd, k)]["yanlis_norm"]) for k in range(15))
        dh = np.concatenate([sonda[(sd, b)]["dh"] for b in BOZ]); dn = np.concatenate([sonda[(sd, b)]["dn"] for b in BOZ])
        seed_ozet[sd] = dict(
            D_say=D, K_say=Kc, K02_say=K02,
            val_norm=W["yanlis_norm"] / PUAN_PAYDA_SEED, val_tc=W["yanlis_tc"] / PUAN_PAYDA_SEED,
            val_h05=W["yanlis_h05"] / PUAN_PAYDA_SEED, val_a1=W["yanlis_a1"] / PUAN_PAYDA_SEED,
            val_ornek_oracle=W["yanlis_ornek_oracle"] / PUAN_PAYDA_SEED,
            val_batch_oracle=W["yanlis_batch_oracle"] / PUAN_PAYDA_SEED,
            val_konum_yalniz=kon / PUAN_PAYDA_SEED,
            delta_norm=D / PUAN_PAYDA_SEED, delta_tc=(W["yanlis_h05"] - W["yanlis_tc"]) / PUAN_PAYDA_SEED,
            K=Kc / PUAN_PAYDA_SEED, katki_k0_2=K02 / PUAN_PAYDA_SEED,
            h05_eksi_konum_yalniz=(W["yanlis_h05"] - kon) / PUAN_PAYDA_SEED,
            a1_delta_norm=(W["yanlis_a1"] - W["yanlis_norm"]) / PUAN_PAYDA_SEED,
            f16_flip_delta=(W["yanlis_h05_flip"] - W["yanlis_h05"]) / PUAN_PAYDA_SEED,
            f16_ust_sinir_abs=sum(r["yakin_tek_dogru"] for r in rr) / PUAN_PAYDA_SEED,
            f16_yakin_esit_anl_yuzde=100.0 * sum(r["n_yakin_esit_anl"] for r in rr) / max(1, sum(r["n_anlasmazlik"] for r in rr)),
            tent_secim_yuzde=float(np.mean([r["tent_secim_yuzde"] for r in rr])),
            anlasmazlik_yuzde=float(np.mean([r["anlasmazlik_yuzde"] for r in rr])),
            ece15_h05_bozulma_ort=float(np.mean([r["ece15_h05"] for r in rr])),
            ece15_norm_bozulma_ort=float(np.mean([r["ece15_norm"] for r in rr])),
            ece15_tc_bozulma_ort=float(np.mean([r["ece15_tc"] for r in rr])),
            tepe_payi_h05_k0_6=float(np.mean([by[(sd, k)]["tepe_payi_h05"] for k in range(7)])),
            tepe_payi_h05_k7_14=float(np.mean([by[(sd, k)]["tepe_payi_h05"] for k in range(7, 15)])),
            tepe_payi_h05_max=float(max(r["tepe_payi_h05"] for r in rr)),
            mcnemar_p_seed_havuz=mcnemar_p(dh, dn),
            mcnemar_anlamli_bozulma=int(sum(r["mcnemar_p_h05_norm"] < 0.05 for r in rr)),
            h05_bit_bit_norm=bool(W["yanlis_h05"] == W["yanlis_norm"] and all(r["tent_secim_yuzde"] == 0 for r in rr)),
            h05_bozulma_alt_ornek_oracle=[r["bozulma"] for r in rr if r["yanlis_h05"] < r["yanlis_ornek_oracle"]],
        )
    # bozulma-oracle (gösterge): bozulma başına 3-seed ort val'e göre {norm, tc}
    tc_kaz = {b: sum(r["yanlis_tc"] for r in S if r["bozulma"] == b) < sum(r["yanlis_norm"] for r in S if r["bozulma"] == b) for b in BOZ}
    for sd in SEEDLER:
        bo = sum((r["yanlis_tc"] if tc_kaz[r["bozulma"]] else r["yanlis_norm"]) for r in S if r["seed"] == sd)
        seed_ozet[sd]["val_bozulma_oracle"] = bo / PUAN_PAYDA_SEED
    D_top = sum(seed_ozet[s]["D_say"] for s in SEEDLER)
    K_top = sum(seed_ozet[s]["K_say"] for s in SEEDLER)
    ortD = Fraction(D_top, 3 * PUAN_PAYDA_SEED); ortK = Fraction(K_top, 3 * PUAN_PAYDA_SEED)
    poz = sum(seed_ozet[s]["D_say"] > 0 for s in SEEDLER)
    neg = sum(seed_ozet[s]["D_say"] < 0 for s in SEEDLER)
    oldur = (ortD > OLDUR_ORT) or (poz >= OLDUR_POZ_SEED)
    tut = (ortD <= TUT_ORT) and (neg == 3) and (ortK <= TUT_K)
    kural = "ÖLDÜR" if oldur else ("TUT" if tut else "İNCELE")
    ayrismis = all(Fraction(seed_ozet[s]["K_say"], PUAN_PAYDA_SEED) <= AYRISMIS_K for s in SEEDLER)
    # kırmızı bayrak
    kb = []
    if ortD < KB_ORT:
        kb.append(f"ort Δ {float(ortD):.4f} < −1.27 (görülmemiş kadar iyi)")
    for s in SEEDLER:
        if seed_ozet[s]["val_h05"] < seed_ozet[s]["val_ornek_oracle"]:
            kb.append(f"s{s}: router val {seed_ozet[s]['val_h05']:.4f} < örnek-oracle {seed_ozet[s]['val_ornek_oracle']:.4f} (İMKÂNSIZ)")
        if seed_ozet[s]["h05_bozulma_alt_ornek_oracle"]:
            kb.append(f"s{s}: bozulma düzeyinde örnek-oracle altı: {seed_ozet[s]['h05_bozulma_alt_ornek_oracle']}")
    uyari = []
    for s in SEEDLER:
        if seed_ozet[s]["h05_bit_bit_norm"]:
            uyari.append(f"s{s}: H05 norm ile bit-bit aynı (seçici devreye girmemiş)")
        if seed_ozet[s]["tent_secim_yuzde"] in (0.0, 100.0):
            uyari.append(f"s{s}: Tent-seçim oranı dejenere ({seed_ozet[s]['tent_secim_yuzde']}%)")
    # (iv) Tent-seçim oranı ile akış konumu Spearman
    BS_ = np.array([(s, ab, k, bb, n, t) for (s, ab, k, bb, n, t) in batch_satir], dtype=float)
    oran_b = BS_[:, 5] / BS_[:, 4]
    rho_batch_havuz = float(stats.spearmanr(oran_b, BS_[:, 1]).statistic)
    rho_batch_seed = {f"s{s}": r4(stats.spearmanr(oran_b[BS_[:, 0] == s], BS_[BS_[:, 0] == s, 1]).statistic) for s in SEEDLER}
    oran_k = np.array([np.mean([by[(s, k)]["tent_secim_yuzde"] for s in SEEDLER]) for k in range(15)])
    rho_boz = stats.spearmanr(oran_k, np.arange(15))
    rho_ici = []
    for k in range(15):
        m = BS_[:, 2] == k
        rho_ici.append(float(stats.spearmanr(oran_b[m], BS_[m, 3]).statistic))
    rho_boz_k3 = stats.spearmanr(oran_k[3:], np.arange(3, 15))
    konum_spearman = {
        "not": "Kart (iv) granülerliği belirtmiyor; üçü de raporlanır. Oran yalnız val satırlarında.",
        "bozulma_duzeyi_15_nokta_seed_ort": {"rho": r4(rho_boz.statistic), "p": r4(rho_boz.pvalue)},
        "bozulma_duzeyi_k3_14": {"rho": r4(rho_boz_k3.statistic), "p": r4(rho_boz_k3.pvalue)},
        "batch_duzeyi_750x3_havuz": r4(rho_batch_havuz), "batch_duzeyi_seed": rho_batch_seed,
        "bozulma_ici_medyan": r4(np.median(rho_ici)),
        "bozulma_ici": {BOZ[i] if akis == "resmi" else BOZ[14 - i]: r4(x) for i, x in enumerate(rho_ici)},
        "onkayitli_beklenti_rho_pozitif": {"bozulma_duzeyi": bool(rho_boz.statistic > 0), "batch_havuz": bool(rho_batch_havuz > 0)},
    }
    # seçim oranları bozulma başına (seed ort + seed)
    secim = {}
    for b in BOZ:
        rr = [r for r in S if r["bozulma"] == b]
        secim[b] = {"k": rr[0]["k"], "grup": GRUP_OF[b],
                    "tent_secim_yuzde_ort": r4(np.mean([r["tent_secim_yuzde"] for r in rr])),
                    "tent_secim_yuzde_seed": [r4(r["tent_secim_yuzde"]) for r in sorted(rr, key=lambda z: z["seed"])],
                    "anlasmazlik_yuzde_ort": r4(np.mean([r["anlasmazlik_yuzde"] for r in rr])),
                    "anl_tent_secim_yuzde_ort": r4(np.mean([r["anl_tent_secim_yuzde"] for r in rr])),
                    "anl_dogru_h05_norm_tc_ort": [r4(np.mean([r[c] for r in rr])) for c in ("anl_dogru_h05_yuzde", "anl_dogru_norm_yuzde", "anl_dogru_tc_yuzde")],
                    "val_norm_tc_h05_ort": [r4(np.mean([r[c] for r in rr])) for c in ("val_norm", "val_tc", "val_h05")],
                    "d_h05_norm_ort": r4(np.mean([r["d_h05_norm"] for r in rr])),
                    "tc_kazanir_bozulma_ort": bool(tc_kaz[b])}
    grup_secim = {g: r4(np.mean([r["tent_secim_yuzde"] for r in S if r["grup"] == g])) for g in GRUPLAR}

    def agg(key):
        x = np.array([seed_ozet[s][key] for s in SEEDLER])
        return {"ort": r4(x.mean()), "std": r4(x.std(ddof=1)), "seed": [r4(v) for v in x]}

    vals_h = np.array([seed_ozet[s]["val_h05"] for s in SEEDLER]); vals_n = np.array([seed_ozet[s]["val_norm"] for s in SEEDLER])
    ozet = {
        "seed": {f"s{s}": {k_: (r4(v) if isinstance(v, float) else v) for k_, v in seed_ozet[s].items()} for s in SEEDLER},
        "tablo": {key: agg(key) for key in ["val_norm", "val_tc", "val_h05", "delta_norm", "delta_tc", "katki_k0_2", "K",
                                             "val_konum_yalniz", "h05_eksi_konum_yalniz", "val_bozulma_oracle",
                                             "val_batch_oracle", "val_ornek_oracle", "val_a1", "a1_delta_norm",
                                             "tent_secim_yuzde", "anlasmazlik_yuzde", "ece15_h05_bozulma_ort",
                                             "ece15_norm_bozulma_ort", "ece15_tc_bozulma_ort", "tepe_payi_h05_k0_6",
                                             "tepe_payi_h05_k7_14", "f16_flip_delta", "f16_ust_sinir_abs",
                                             "f16_yakin_esit_anl_yuzde"]},
        "leaderboard_esi": {"varyant": "H05_ornek_minent", "n": 3, "ort": r4(vals_h.mean()), "std": r4(vals_h.std(ddof=1)),
                            "min": r4(vals_h.min()), "max": r4(vals_h.max()), "delta_vs_norm": r4(vals_h.mean() - vals_n.mean()),
                            "p_eslestirilmis_ttest": r4(float(stats.ttest_rel(vals_h, vals_n).pvalue))},
        "karar_sayilari": {"ort_delta": r4(float(ortD)), "ort_delta_kesir": str(ortD), "ort_K": r4(float(ortK)),
                           "ort_K_kesir": str(ortK), "seed_delta_pozitif": int(poz), "seed_delta_negatif": int(neg),
                           "OLDUR_kosulu": {"ort_delta>-0.15": bool(ortD > OLDUR_ORT), ">=2/3 seed Δ>0": bool(poz >= 2)},
                           "TUT_kosulu": {"ort_delta<=-0.30": bool(ortD <= TUT_ORT), "3/3 seed Δ<0": bool(neg == 3),
                                          "ort_K<=+0.10": bool(ortK <= TUT_K)},
                           "kural_sonucu": kural},
        "konumdan_ayrismis_kazanc_etiketi": bool(ayrismis),
        "konum_yalniz_kiyas": {"onkayit_deger": KONUM_YALNIZ_ONKAYIT,
                               "h05_kotu_mu_(val>19.67)": bool(vals_h.mean() > KONUM_YALNIZ_ONKAYIT),
                               "seed_h05_eksi_konum_yalniz": [r4(seed_ozet[s]["h05_eksi_konum_yalniz"]) for s in SEEDLER]},
        "konum_spearman": konum_spearman,
        "secim_orani_bozulma": secim, "secim_orani_grup": grup_secim,
        "kirmizi_bayrak": kb, "uyari": uyari,
    }
    if vh_h01 is not None:  # H01 kontrol değerleriyle tutarlılık (yalnız resmî akış)
        tut_h01 = {}
        for ky, hk in [("val_konum_yalniz", "konum_yalniz_kontrol"), ("val_bozulma_oracle", "bozulma_oracle_gosterge"),
                       ("val_batch_oracle", "batch_oracle_iyimser"), ("val_norm", "norm"), ("val_tc", "tent_cont")]:
            a_ = [seed_ozet[s][ky] for s in SEEDLER]; b_ = vh_h01[hk]["seed"]
            fark = max(abs(x - y_) for x, y_ in zip(a_, b_))
            assert fark < 6e-5, (ky, a_, b_)
            tut_h01[ky] = r4(fark)
        ozet["h01_tutarlilik_max_fark"] = tut_h01
    return ozet, kural, kb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ters", default=None,
                    help="KT01 tent_cont-ters koşumları: 's1=<run_id>,s2=<run_id>,s3=<run_id>'. Verilmezse ters satırı yok.")
    ap.add_argument("--ters-kok", default=str(WS / "runs"), help="ters koşumlarının kök dizini (varsayılan WS/runs)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--metrics-yaz", action="store_true", default=None,
                    help="varyantlar/H05_ornek_minent/metrics_s*.json yaz (varsayılan: ters yoksa evet)")
    a = ap.parse_args()
    t0 = time.time()
    ters_var = a.ters is not None
    a.json = a.json or str(WS / "sonuclar" / ("H05-sonuc-ters.json" if ters_var else "H05-sonuc.json"))
    a.csv = a.csv or str(WS / "sonuclar" / ("H05-sonuc-ters.csv" if ters_var else "H05-sonuc.csv"))
    metrics_yaz = (not ters_var) if a.metrics_yaz is None else a.metrics_yaz

    assert _birim_testler()

    # ---- etiketler ve val maskesi (yalnız val) ----
    y_all = np.load(WS / "data" / "CIFAR-10-C" / "labels.npy")[40000:50000].astype(np.int64)
    split = json.loads((WS / "data" / "splits" / "c10c_s5_seed0.json").read_text(encoding="utf-8"))
    val = np.sort(np.asarray(split["val"], dtype=np.int64))
    del split  # test anahtarına erişilmez
    assert len(val) == NVAL and len(np.unique(val)) == NVAL and val.min() >= 0 and val.max() < 10000
    valmask = np.zeros(10000, bool); valmask[val] = True
    yv_full = np.full(10000, -1, np.int64); yv_full[val] = y_all[val]
    del y_all

    butunluk = []
    R_norm, R_tc, MET = {}, {}, {}
    for sd, (rid_n, rid_t) in KOSUMLAR.items():
        R_norm[sd], MET[rid_n] = kosum_yukle(WS / "runs", rid_n, sd, "reset", valmask, yv_full, val, butunluk)
        R_tc[sd], MET[rid_t] = kosum_yukle(WS / "runs", rid_t, sd, "continual", valmask, yv_full, val, butunluk)
    assert len(butunluk) == 96

    satirlar, batch_satir, sonda = akis_degerlendir("resmi", R_norm, R_tc, val, valmask, yv_full)

    # H01 çapraz denetimi: a1 batch kararları H01-sinyal.csv'deki S4 > 0 ile aynı olmalı
    s4 = {}
    with open(WS / "sonuclar" / "H01-sinyal.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            s4[(int(r["seed"]), int(r["k"]), int(r["batch"]))] = float(r["S4"])
    uyusmaz = 0; belirsiz = 0
    for sd in SEEDLER:
        for i, b in enumerate(BOZ):
            rn, rt = R_norm[sd][b], R_tc[sd][b]
            bidx = rn["sira"].astype(np.int64) // BS
            on = np.bincount(bidx, weights=rn["ent"].astype(np.float64), minlength=NB) / BS
            ot = np.bincount(bidx, weights=rt["ent"].astype(np.float64), minlength=NB) / BS
            for bb in range(NB):
                v = s4[(sd, i, bb)]
                if abs(v) <= 1e-6:
                    belirsiz += 1
                    continue
                uyusmaz += int((ot[bb] < on[bb]) != (v > 0))
    assert uyusmaz == 0, f"a1 kararları H01 S4 ile {uyusmaz} batch'te uyuşmuyor"

    vh_h01 = json.loads((WS / "sonuclar" / "H01-ozet.json").read_text(encoding="utf-8"))["val_hata"]["ozet"]
    ozet_resmi, kural_resmi, kb_resmi = akis_ozet("resmi", satirlar, batch_satir, sonda, vh_h01=vh_h01)

    # ---- KT01 ters akışı (yalnız --ters verilirse) ----
    ozet_ters, kural_ters, ters_kosum = None, None, None
    if ters_var:
        ters_kosum = {}
        for parca in a.ters.split(","):
            s_, rid = parca.split("=")
            ters_kosum[int(s_.strip().lstrip("s"))] = rid.strip()
        assert sorted(ters_kosum) == list(SEEDLER), ters_kosum
        R_tct = {}
        for sd, rid in ters_kosum.items():
            R_tct[sd], MET[rid] = kosum_yukle(a.ters_kok, rid, sd, "continual", valmask, yv_full, val, butunluk,
                                              bozulma_sirasi="ters")
            assert MET[rid]["yontem"] == "tent", rid
            for b in BOZ:  # KT01 (b): ters koşumun sira'sı resmî tent_cont ile birebir (aynı batch'ler)
                assert np.array_equal(R_tct[sd][b]["sira"], R_tc[sd][b]["sira"]), (rid, b)
        sat_t, bat_t, son_t = akis_degerlendir("ters", R_norm, R_tct, val, valmask, yv_full)
        satirlar += sat_t
        ozet_ters, kural_ters, _ = akis_ozet("ters", satirlar, bat_t, son_t)

    # ---- mekanik karar ----
    if kb_resmi:
        karar = "İNCELE (kırmızı bayrak)"
    else:
        karar = kural_resmi
    kt01_not = "KT01 ters akışı henüz uygulanmadı (--ters verilmedi); TUT ise KT01 ek koşulu bekleniyor."
    if ters_var:
        od_t = ozet_ters["karar_sayilari"]["ort_delta_kesir"]
        if karar == "TUT" and Fraction(od_t) > 0:
            karar = "İNCELE (konum-bağımlı: KT01 ters akışında ort Δ > 0)"
        kt01_not = f"KT01 ters akışı uygulandı: ort Δ_ters = {float(Fraction(od_t)):.4f}; ters akışta donmuş kural = {kural_ters}."
    elif karar == "TUT":
        karar = "TUT (KT01 ek koşulu bekleniyor)"

    ozet = {
        "kart": "H05", "varyant": "H05_ornek_minent",
        "betik": str(Path(__file__).relative_to(WS)), "betik_sha256": sha256(__file__),
        "kart_dosyasi_sha256": sha256(WS / "hipotezler" / "H05.md"),
        "kosumlar": {f"s{sd}": {"norm": v[0], "tent_cont": v[1]} for sd, v in KOSUMLAR.items()},
        "kosumlar_ters": ({f"s{k}": v for k, v in ters_kosum.items()} if ters_var else None),
        "yasak_kosum": sorted(YASAK),
        "girdi": {"labels": "data/CIFAR-10-C/labels.npy[40000:50000] (yalnız val indeksleri)",
                  "split": "data/splits/c10c_s5_seed0.json['val'] (test anahtarına erişilmedi)",
                  "test_kilitli_json_acildi": False, "router_uygulanan_satirlar": "yalnız val (2.000 / bozulma)"},
        "birim_test": "geçti (imza; ad beyaz listesi; izinsiz kwarg/alan/2-B reddi; permütasyon eşdeğişkenliği; "
                      "satır bağımsızlığı; eşitlik/NaN → norm)",
        "butunluk": {"kontrol_sayisi": len(butunluk), "max_fark": max(x["fark"] for x in butunluk), "esik": 1e-6,
                     "sira_hizalamasi": "norm–tent_cont 3 seed × 15 bozulmada birebir",
                     "a1_vs_H01_S4": {"uyusmaz": uyusmaz, "|S4|<=1e-6 atlanan": belirsiz}},
        "tanimlar": {
            "sec": "örnek başına ent_tc < ent_norm (kesin, float16 saklanan değerler) → pred_tc; aksi (eşitlik/NaN) → pred_norm",
            "delta_s": "val_H05_s − val_norm_s (aynı seed, eşleştirilmiş)",
            "K_s": "Σ_{k=3..14}(val_H05_b − val_norm_b)/15; katki_k0_2 = Σ_{k=0..2}(...)/15; Δ_s = katki_k0_2 + K_s",
            "konum_yalniz": "akışın ilk 3 bozulması (150 batch) tent_cont, sonrası norm (oracle konum; yalnız kıyas)",
            "bozulma_oracle": "bozulma başına 3-seed ort val'e göre {norm, tent_cont} (gösterge)",
            "batch_oracle": "batch başına val yanlışı az olan (iyimser, etiketli; eşitlikte norm)",
            "ornek_oracle": "iki modelin de yanlış olduğu val oranı (etiketli; HER örnek düzeyi seçicinin alt sınırı)",
            "a1": "batch'in 200 satırının ort ent'i: ort ent_tc < ort ent_norm → batch tent_cont (eşitlikte norm); yalnız ikincil satır",
            "f16": "anlaşmazlık örneklerinde |ent_tc − ent_norm| < 1e-3 oranı; bu örneklerde karar ters çevrilince val değişimi "
                   "(f16_flip_delta) ve mutlak üst sınır (yalnız biri doğru olan yakın-eşit örnek sayısı / 300)",
            "karar_aritmetigi": "tam sayı yanlış sayılarıyla (Fraction): 1 yanlış = 1/300 puan/seed",
        },
        "resmi": ozet_resmi,
        "ters": ozet_ters,
        "kural_sonucu_resmi": kural_resmi,
        "kural_sonucu_ters_bilgi": kural_ters,
        "kt01_ek_kosul": kt01_not,
        "karar_mekanik": karar,
        "dagitim_maliyeti_turetilmis": {
            "not": "ölçülmedi (kart: raporlanır, ölçülmez). İki model birlikte; batch başına +1 no_grad norm ileri geçişi.",
            "egitim_sure_sn_norm_seed": [MET[KOSUMLAR[s][0]]["egitim_sure_sn"] for s in SEEDLER],
            "egitim_sure_sn_tc_seed": [MET[KOSUMLAR[s][1]]["egitim_sure_sn"] for s in SEEDLER],
        },
        "sure_sn": round(time.time() - t0, 1),
    }
    Path(a.json).write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(a.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        for r in satirlar:
            w.writerow({kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in r.items()})

    if metrics_yaz:  # rakip_kos anahtar biçimi; test anahtarı yok
        for sd in SEEDLER:
            rr = {r["bozulma"]: r for r in satirlar if r["akis"] == "resmi" and r["seed"] == sd}
            m = {"val_mean_err": float(np.mean([rr[b]["val_h05"] for b in BOZ]))}
            m.update({f"val_err_{b}": rr[b]["val_h05"] for b in BOZ})
            m.update({"egitim_sure_sn": None, "param_sayisi": None, "cihaz": "cpu (offline seçici; preds'ten)",
                      "protokol": "continual", "yontem": "H05_ornek_minent(norm|tent_cont)", "seed": sd,
                      "n_bozulma": 15, "n_ornek_val": NVAL, "batch": BS, "siddet": 5,
                      "kaynak_kosumlar": {"norm": KOSUMLAR[sd][0], "tent_cont": KOSUMLAR[sd][1]},
                      "betik_sha256": ozet["betik_sha256"],
                      "alt_grup": {f"val_{g}": float(np.mean([rr[b]["val_h05"] for b in bs])) for g, bs in GRUPLAR.items()},
                      "tent_secim_yuzde": ozet_resmi["seed"][f"s{sd}"]["tent_secim_yuzde"],
                      "ece15_bozulma_ort": ozet_resmi["seed"][f"s{sd}"]["ece15_h05_bozulma_ort"]})
            assert abs(m["val_mean_err"] - ozet_resmi["seed"][f"s{sd}"]["val_h05"]) < 1e-3
            assert not any(k.lower().startswith("test") for k in m)
            (Path(__file__).parent / f"metrics_s{sd}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- stdout ----
    T = ozet_resmi["tablo"]
    print(f"birim test OK; bütünlük {len(butunluk)} kontrol, max fark {ozet['butunluk']['max_fark']:.2e}; "
          f"a1 vs H01 S4 uyuşmaz {uyusmaz} (atlanan {belirsiz}); H01 tutarlılık {ozet_resmi['h01_tutarlilik_max_fark']}")
    print("| satır | ort ± std | s1 | s2 | s3 |")
    for key in ["val_norm", "val_tc", "val_h05", "delta_norm", "delta_tc", "katki_k0_2", "K", "val_konum_yalniz",
                "h05_eksi_konum_yalniz", "val_bozulma_oracle", "val_batch_oracle", "val_ornek_oracle", "val_a1",
                "a1_delta_norm", "tent_secim_yuzde", "anlasmazlik_yuzde", "ece15_h05_bozulma_ort", "ece15_norm_bozulma_ort",
                "ece15_tc_bozulma_ort", "tepe_payi_h05_k0_6", "tepe_payi_h05_k7_14", "f16_yakin_esit_anl_yuzde",
                "f16_flip_delta", "f16_ust_sinir_abs"]:
        print(f"| {key} | {T[key]['ort']} ± {T[key]['std']} | " + " | ".join(str(v) for v in T[key]["seed"]) + " |")
    print("karar sayıları:", json.dumps(ozet_resmi["karar_sayilari"], ensure_ascii=False))
    print("leaderboard eşi:", ozet_resmi["leaderboard_esi"])
    print("konum spearman:", json.dumps({k: v for k, v in ozet_resmi["konum_spearman"].items() if k != "bozulma_ici"}, ensure_ascii=False))
    print("seçim oranı grup:", ozet_resmi["secim_orani_grup"])
    for b, d in ozet_resmi["secim_orani_bozulma"].items():
        print(f"  k{d['k']:>2} {b:18s} Tent% {d['tent_secim_yuzde_ort']:>6} {d['tent_secim_yuzde_seed']} anl% {d['anlasmazlik_yuzde_ort']}"
              f" anl-Tent% {d['anl_tent_secim_yuzde_ort']} anl-doğru h/n/t {d['anl_dogru_h05_norm_tc_ort']} val n/t/h {d['val_norm_tc_h05_ort']} Δ {d['d_h05_norm_ort']}")
    print("McNemar seed havuz p:", [ozet_resmi["seed"][f"s{s}"]["mcnemar_p_seed_havuz"] for s in SEEDLER],
          "anlamlı bozulma:", [ozet_resmi["seed"][f"s{s}"]["mcnemar_anlamli_bozulma"] for s in SEEDLER])
    print("konumdan ayrışmış kazanç etiketi:", ozet_resmi["konumdan_ayrismis_kazanc_etiketi"])
    print("kırmızı bayrak:", kb_resmi, "uyarı:", ozet_resmi["uyari"])
    if ters_var:
        print("TERS:", json.dumps(ozet_ters["karar_sayilari"], ensure_ascii=False), ozet_ters["tablo"]["val_h05"])
    print("KARAR:", karar, "|", kt01_not)
    print("sha256:", ozet["betik_sha256"], "süre", ozet["sure_sn"], "sn")


if __name__ == "__main__":
    main()
