#!/usr/bin/env python
# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Only lines tagged 'public-repo' were changed (paths).
# Original SHA-256: 4e4371399a75dfce9b98e3d55c36de7607a696870aa86b347be6bf2aacdf3d59
"""
build_evidence.py — Kanıt defteri üreticisi (makale-uret Faz 2).

Girdi: yalnız deney workspace'inin (WS_D) gerçek çıktı dosyaları (salt-okur).
Çıktı: <WS_M>/evidence/evidence.json (evidence-contract.md şeması).

Kurallar:
  * TEST değerleri YALNIZ sonuclar/K5-test.json'dan okunur. Hiçbir test_kilitli.json açılmaz.
  * VAL değerleri sonuclar/D01-val.kapanis.json'dan; kapanış kopyasında olmayan iki alan
    (tent_reset seed 4–7, ters_akis) aynı betiğin sonraki çıktısı sonuclar/D01-val.json'dan
    okunur (ortak alanların bit düzeyinde aynı olduğu bu betikte assert edilir).
  * Türetilmiş kayıtlar `turetme` + `kaynak_idler` taşır.
  * Var olan bir evidence.json'daki "durum": "terk" işaretleri korunur.

Kullanım:  <WS_D>/env/.venv/bin/python build_evidence.py
"""
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

WS_D = Path(os.environ.get("TTA_WS", Path(__file__).resolve().parents[4] / "workspace"))  # public-repo
WS_M = Path(os.environ.get("TTA_PAPER_WS", Path(__file__).resolve().parents[2]))  # public-repo
OUT = WS_M / "evidence" / "evidence.json"

BOZ = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
       "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
       "elastic_transform", "pixelate", "jpeg_compression"]
GRUP = {b: g for g, bs in {"noise": BOZ[0:3], "blur": BOZ[3:7], "weather": BOZ[7:11],
                           "digital": BOZ[11:15]}.items() for b in bs}
YONTEM_AD = {
    "norm": "BN-norm",
    "tent_cont": "Tent-continual",
    "H05": "H05 min-entropi seçici (önerilen)",
    "konum_yalniz": "Konum-yalnız kontrol (konum oracle)",
    "A01a_rastgele": "A01a oran-eşleştirilmiş rastgele (ablasyon)",
    "A01b_maxp": "A01b maxp seçici (ablasyon)",
    "ornek_oracle": "Örnek-oracle (etiketli alt sınır)",
    "tent_reset": "Tent-reset (bozulma sınırı oracle)",
    "source": "Source (adaptasyonsuz)",
    "H05_k0_2": "H05 (k0–2 katkısı)",
    "H05_k3_14": "H05 (k3–14 katkısı)",
    "tent_cont_ters": "Tent-continual (ters akış)",
    "H05_ters": "H05 (ters akış)",
    "konum_yalniz_ters": "Konum-yalnız kontrol (ters akış)",
}
VS = {"val": "CIFAR-10-C s5 val (15×2.000)", "test": "CIFAR-10-C s5 test (15×8.000)",
      "rep": "CIFAR-10-C s5 tam (15×10.000)"}

K = []          # kayıtlar
IDX = {}


def rel(p):
    return "WS_D/" + str(Path(p).relative_to(WS_D)) if str(p).startswith(str(WS_D)) else str(p)


def add(id_, metrik, yontem, deger, kaynak_dosya, kaynak_konum, *, bolum=None, birim="%",
        veri_seti=None, seed=None, kaynak="yazilim", atif=None, durum="gecerli", **ek):
    assert id_ not in IDX, id_
    if isinstance(deger, (np.floating, np.integer)):
        deger = deger.item()
    r = {"id": id_, "metrik": metrik, "yontem": yontem,
         "veri_seti": veri_seti or (VS.get(bolum) if bolum else None),
         "bolum": bolum, "seed": seed, "deger": deger, "birim": birim, "kaynak": kaynak,
         "kaynak_dosya": rel(kaynak_dosya) if kaynak == "yazilim" else kaynak_dosya,
         "kaynak_konum": kaynak_konum, "atif": atif, "durum": durum}
    r.update({k: v for k, v in ek.items() if v is not None})
    K.append(r)
    IDX[id_] = r
    return r


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


S = WS_D / "sonuclar"
F_VALK = S / "D01-val.kapanis.json"
F_VAL = S / "D01-val.json"
F_TEST = S / "K5-test.json"
valk, valn, test = jload(F_VALK), jload(F_VAL), jload(F_TEST)
assert test["mod"] == "test" and valk["mod"] == "val" and valn["mod"] == "val"
# kapanış kopyası ile sonraki val çıktısının ortak alanları özdeş olmalı
for s, d in valk["seed_sonuc"].items():
    for m, v in d.items():
        assert valn["seed_sonuc"][s][m] == v, (s, m)
for key in ["H05_vs_norm_yeni", "H05_vs_norm_tum", "H05_vs_tent_cont_tum", "H05_vs_konum_yalniz_tum",
            "A01a_vs_H05_tum", "A01b_vs_H05_tum", "bozulma_ort", "D01_karar", "A01a_hukum"]:
    assert valk[key] == valn[key], key

# ---------------------------------------------------------------- 0. meta
deney_meta = {
    "donanim": "NVIDIA GeForce RTX 3050 Laptop GPU 4 GB (kullanılabilir 3.68 GB), RAM 7 GB; torch 2.5.1+cu124",
    "tarih": "2026-10-04 – 2026-10-07 (test kilidi tek açılış 2026-10-07T20:47:18)",
    "tekrar_sayisi": 7,
    "kosul": ("CIFAR-10-C şiddet 5, 15 bozulma, WRN-28-10 RobustBench Standard, Tent@e9e926a, bs 200, "
              "FP32 + gradient checkpointing (Tent); continual akış resmî sıra (gaussian→…→jpeg); "
              "seed = bozulma-içi örnek permütasyonu (1–7), seed 0 = resmî sabit sıra; "
              "val 2.000 / test 8.000 örnek her bozulmada (sınıf-dengeli bölme, seed 0)"),
    "std_tanimi": "örneklem std (ddof=1)",
    "yuvarlama": "tablolarda 2 ondalık; p-değerleri 2 anlamlı basamak",
    "uretici": "evidence/scripts/build_evidence.py",
    "ws_d": str(WS_D),
}

# ---------------------------------------------------------------- 1. K3 replikasyon (taşınır)
k3 = jload(S / "k3-provenance.json")
ATIF_NORM = {
    "K3-020": ["wang_2021_tent", "wang_2021_tentkod", "wang_2022_cotta"],
    "K3-021": ["wang_2021_tentkod", "wang_2022_cotta"],
    "K3-022": ["wang_2021_tentkod", "wang_2022_cotta"],
    "K3-023": ["wang_2022_cotta"],
}
for r in k3["kayitlar"]:
    r = dict(r)
    if r.get("kaynak") == "yazilim":
        r["kaynak_dosya"] = "WS_D/" + r["kaynak_dosya"]
        if "kaynak_konum" not in r:
            r["kaynak_konum"] = "K3-kapanis.md tablo (ort/std türetmesi)"
    else:
        r["kaynak_dosya"] = "WS_D/" + r["kaynak_dosya"]
        r["kaynak_konum"] = "§2.1 ortalama hata tablosu"
        r["atif_anahtarlari"] = ATIF_NORM[r["id"]]
    r.setdefault("bolum", "rep" if r.get("metrik", "").startswith("rep") else None)
    r["provenance_dosyasi"] = "WS_D/sonuclar/k3-provenance.json"
    K.append(r)
    IDX[r["id"]] = r
IDX["K3-024"]["paradigma"] = "altyapi-kesinti (sistem kilitlenmesi)"

# replikasyon kapısı kabul aralıkları (koşumdan önce yazılmış; replikasyon-*.md)
import re
for v in ["source", "norm", "tent", "tent_cont"]:
    f = S / f"replikasyon-{v}.md"
    txt = f.read_text(encoding="utf-8")
    m = re.search(r"Tolerans \(mutlak\) \| ±([0-9.]+) → kabul aralığı \[([0-9.]+), ([0-9.]+)\]", txt)
    assert m, v
    satir = [i + 1 for i, l in enumerate(txt.splitlines()) if l.startswith("| Tolerans")][0]
    for kk, val in (("tol", float(m.group(1))), ("alt", float(m.group(2))), ("ust", float(m.group(3)))):
        add(f"REP-{v}-{kk}", f"replikasyon kabul aralığı {kk}", v, val, f, f"satır {satir}", bolum="rep", birim="%")

# ek literatür çıpaları (bağlam; tabloya yan yana konmaz, yalnız T1 dipnotunda)
LIT = WS_D / "notlar" / "literatur-cipa.md"
for id_, y, d, atif, konum, tur in [
    ("LIT-001", "Source (adaptasyonsuz)", 43.53, "cordier_2022_ttawpca", "§2.1, Cordier vd. Tablo 1 (BS 200)", None),
    ("LIT-002", "BN-norm (reset)", 20.44, "cordier_2022_ttawpca", "§2.1, Cordier vd. Tablo 1 (BS 200)", None),
    ("LIT-003", "Source (adaptasyonsuz)", 43.51, "majumdar_2026_helps", "§2.1, Majumdar & Saha Tablo 1 şiddet 5", "100 − 56.49 doğruluk"),
    ("LIT-004", "BN-norm (reset)", 20.44, "majumdar_2026_helps", "§2.1, Majumdar & Saha Tablo 1 şiddet 5", "100 − 79.56 doğruluk"),
    ("LIT-005", "Tent (reset)", 18.58, "majumdar_2026_helps", "§2.1, Majumdar & Saha Tablo 1 şiddet 5", "100 − 81.42 doğruluk"),
    ("LIT-006", "CoTTA (continual)", 16.2, "wang_2022_cotta", "§3 (a) tolerans gerekçesi, CoTTA Tablo 2 '16.2 (0.1)'", None),
]:
    add(id_, "rep_mean_err", y, d, "WS_D/notlar/literatur-cipa.md", konum,
        kaynak="literatur", atif=atif, veri_seti="CIFAR-10-C sev5", bolum="rep", turetme=tur)
add("LIT-007", "min(BN, Tent-continual) bozulma başına ort (gösterge)", "bozulma-oracle (literatür)", 18.91,
    "WS_D/notlar/literatur-cipa.md", "§5.1 continual protokol", kaynak="literatur", atif="wang_2022_cotta",
    veri_seti="CIFAR-10-C sev5", bolum="rep", turetme="CoTTA Tablo 2 BN ve TENT-continual satırlarının hücre bazında minimumunun ortalaması (literatur-cipa.md'de türetilmiş)")
add("LIT-008", "CoTTA − Tent-continual farkı", "CoTTA vs Tent-continual", 4.5,
    "WS_D/sonuclar/karar.md", "Karar §Pratik: 'CoTTA'nın Tent-continual'a göre kazancı 4.5 puan'", kaynak="literatur",
    atif="wang_2022_cotta", veri_seti="CIFAR-10-C sev5", bolum="rep", birim="puan",
    turetme="20.7 (K3-023) − 16.2 (LIT-006)", kaynak_idler=["K3-023", "LIT-006"])

# ---------------------------------------------------------------- 2. val/test seed sonuçları
METODLAR = ["norm", "tent_cont", "H05", "konum_yalniz", "A01a_rastgele", "A01b_maxp", "ornek_oracle",
            "tent_reset", "source", "H05_k0_2", "H05_k3_14"]
KOSUM_ANAHTAR = {"norm": "norm", "tent_cont": "tent_cont", "tent_reset": "tent_reset", "source": "source"}
P = {"val": "VAL", "test": "TST"}


def seed_kayitlari(bolum, src_main, f_main, src_ek=None, f_ek=None):
    pre = P[bolum]
    ids = {m: [] for m in METODLAR}
    for s in sorted(src_main["seed_sonuc"], key=int):
        for m in METODLAR:
            d, f = src_main["seed_sonuc"][s], f_main
            if m not in d and src_ek is not None and m in src_ek["seed_sonuc"][s]:
                d, f = src_ek["seed_sonuc"][s], f_ek
            if m not in d:
                continue
            run = None
            km = KOSUM_ANAHTAR.get(m)
            kos = (src_ek or src_main)["kosumlar"] if src_ek is not None else src_main["kosumlar"]
            if km and km in kos and s in kos[km]:
                run = os.path.basename(kos[km][s])
            metrik = ("val_mean_err" if bolum == "val" else "test_mean_err")
            if m.startswith("H05_k"):
                metrik = f"{bolum}_H05_minus_norm_katki_{m[4:]}"
            id_ = f"{pre}-SEED-{m}-S{s}"
            add(id_, metrik, YONTEM_AD[m], d[m], f, f"seed_sonuc.\"{s}\".{m}", bolum=bolum, seed=int(s),
                run_id=run, birim="puan" if m.startswith("H05_k") else "%")
            ids[m].append(id_)
    return ids


seed_ids = {"val": seed_kayitlari("val", valk, F_VALK, valn, F_VAL),
            "test": seed_kayitlari("test", test, F_TEST)}
IDX["VAL-SEED-tent_reset-S4"]["not"] = "D01-val.kapanis.json'da yok; aynı betiğin sonraki çıktısı D01-val.json'dan (d01b-tent-reset kuyruğu)"

# ortalama ± std (türetilmiş)
for bolum in ("val", "test"):
    pre = P[bolum]
    for m, ids in seed_ids[bolum].items():
        x = np.array([IDX[i]["deger"] for i in ids])
        uy = None
        if bolum == "val" and m == "tent_reset":
            uy = ("karar.md ana tablosu val Tent-reset için '18.79 ± 0.07' yazıyor; bu seed 1–3 değeridir "
                  "(hata-analizi.md §1). n=7 (seed 1–7) değeri 18.78 ± 0.06'dır. Tabloda n=7 değeri kullanıldı.")
        if m == "source":
            uy = "Source permütasyondan bağımsızdır (deterministik); yalnız seed 1–3 koşuldu (n=3)."
        add(f"{pre}-ORT-{m}", f"{bolum}_mean_err_ort", YONTEM_AD[m], float(x.mean()),
            IDX[ids[0]]["kaynak_dosya"], "seed_sonuc.*." + m, bolum=bolum, seed=f"{len(x)} seed",
            n=len(x), turetme="aritmetik ortalama", kaynak_idler=ids, uyari=uy,
            birim="puan" if m.startswith("H05_k") else "%")
        add(f"{pre}-STD-{m}", f"{bolum}_mean_err_std", YONTEM_AD[m], float(x.std(ddof=1)),
            IDX[ids[0]]["kaynak_dosya"], "seed_sonuc.*." + m, bolum=bolum, seed=f"{len(x)} seed",
            n=len(x), turetme="örneklem std (ddof=1)", kaynak_idler=ids,
            birim="puan" if m.startswith("H05_k") else "%")

# ---------------------------------------------------------------- 3. istatistik blokları
STAT_BLOK = {
    "H05_vs_norm_tum": ("H05", "norm", "H05 − BN-norm (seed 1–7)"),
    "H05_vs_norm_yeni": ("H05", "norm", "H05 − BN-norm (yalnız yeni seed 4–7; D01 birincil)"),
    "H05_vs_tent_cont_tum": ("H05", "tent_cont", "H05 − Tent-continual (seed 1–7)"),
    "H05_vs_konum_yalniz_tum": ("H05", "konum_yalniz", "H05 − konum-yalnız kontrol (seed 1–7)"),
    "A01a_vs_H05_tum": ("A01a_rastgele", "H05", "A01a − H05 (oran-eşleştirilmiş rastgele ablasyonu)"),
    "A01b_vs_H05_tum": ("A01b_maxp", "H05", "A01b − H05 (maxp ablasyonu)"),
}
for bolum, src, f in (("val", valk, F_VALK), ("test", test, F_TEST)):
    pre = P[bolum]
    for blk, (a, b, ad) in STAT_BLOK.items():
        d = src[blk]
        base = f"{pre}-STAT-{blk}"
        add(base + "-delta", f"{bolum}_delta_ort", ad, d["delta_ort"], f, f"{blk}.delta_ort", bolum=bolum,
            n=d["n"], birim="puan", seed="1–7" if d["n"] == 7 else "4–7")
        add(base + "-dstd", f"{bolum}_delta_std", ad, d["delta_std"], f, f"{blk}.delta_std", bolum=bolum,
            n=d["n"], birim="puan")
        add(base + "-neg", f"{bolum}_delta_negatif_seed_sayisi", ad, d["negatif"], f, f"{blk}.negatif",
            bolum=bolum, n=d["n"], birim="seed")
        add(base + "-tp", f"{bolum}_eslestirilmis_t_p", ad, d["t_p"], f, f"{blk}.t_p", bolum=bolum,
            n=d["n"], birim="")
        add(base + "-wp", f"{bolum}_wilcoxon_p", ad, d["wilcoxon_p"], f, f"{blk}.wilcoxon_p", bolum=bolum,
            n=d["n"], birim="")
        for i, ds in enumerate(d["delta_seed"]):
            sd = (i + 1) if d["n"] == 7 else (i + 4)
            add(f"{base}-dS{sd}", f"{bolum}_delta_seed", ad, ds, f, f"{blk}.delta_seed[{i}]", bolum=bolum,
                seed=sd, birim="puan")
    add(f"{pre}-tent_cont_std_tum", f"{bolum}_tent_cont_seed_std", "Tent-continual", src["tent_cont_std_tum"],
        f, "tent_cont_std_tum", bolum=bolum, n=7)
    add(f"{pre}-A01a_hukum", "A01a_hukum", "A01a", src["A01a_hukum"], f, "A01a_hukum", bolum=bolum, birim="")
add("VAL-D01_karar", "D01_karar", "H05 (D01 doğrulama, seed 4–7)", valk["D01_karar"], F_VALK, "D01_karar",
    bolum="val", birim="")

# türetilmiş ek eşleştirilmiş testler (dosyalarda blok yok) — scipy.stats, ddof=1
TUR_TEST = [("tent_cont", "norm", "Tent-continual − BN-norm (seed 1–7)", "tc_vs_norm"),
            ("H05", "tent_reset", "H05 − Tent-reset (seed 1–7)", "H05_vs_tent_reset"),
            ("source", "norm", "Source − BN-norm (seed 1–3)", "source_vs_norm")]
for bolum in ("val", "test"):
    pre = P[bolum]
    for a, b, ad, kod in TUR_TEST:
        ia, ib = seed_ids[bolum][a], seed_ids[bolum][b]
        n = min(len(ia), len(ib))
        xa = np.array([IDX[i]["deger"] for i in ia[:n]])
        xb = np.array([IDX[i]["deger"] for i in ib[:n]])
        dd = xa - xb
        tp = float(stats.ttest_rel(xa, xb).pvalue)
        try:
            wp = float(stats.wilcoxon(xa, xb).pvalue) if n >= 4 else None
        except ValueError:
            wp = None
        kid = ia[:n] + ib[:n]
        uy = None
        if kod == "tc_vs_norm":
            uy = ("BEKLENTİ/ÇERÇEVE İHLALİ: brief/karar 'en iyi tek strateji = BN-norm' der; n=7'de "
                  "Tent-continual ortalaması BN-norm'dan düşüktür (val Δ<0, anlamsız; test Δ<0, t p<0.05). "
                  "BN-norm'un 'en iyi tek strateji' etiketi seed 1–3 val'e dayanır (hata-analizi §1c).")
        common = dict(bolum=bolum, n=n, kaynak_idler=kid, uyari=uy,
                      turetme="seed-eşleştirilmiş fark; scipy.stats.ttest_rel / wilcoxon (iki yönlü)")
        f = IDX[ia[0]]["kaynak_dosya"]
        add(f"{pre}-DER-{kod}-delta", f"{bolum}_delta_ort", ad, float(dd.mean()), f, "seed_sonuc.*", birim="puan", **common)
        add(f"{pre}-DER-{kod}-dstd", f"{bolum}_delta_std", ad, float(dd.std(ddof=1)), f, "seed_sonuc.*", birim="puan", **common)
        add(f"{pre}-DER-{kod}-neg", f"{bolum}_delta_negatif_seed_sayisi", ad, int((dd < 0).sum()), f, "seed_sonuc.*", birim="seed", **common)
        add(f"{pre}-DER-{kod}-tp", f"{bolum}_eslestirilmis_t_p", ad, tp, f, "seed_sonuc.*", birim="", **common)
        if wp is not None:
            add(f"{pre}-DER-{kod}-wp", f"{bolum}_wilcoxon_p", ad, wp, f, "seed_sonuc.*", birim="", **common)

# ---------------------------------------------------------------- 4. bozulma başına (n=7 seed ort)
for bolum, src, f in (("val", valk, F_VALK), ("test", test, F_TEST)):
    pre = P[bolum]
    for k, b in enumerate(BOZ):
        for j, m in enumerate(["norm", "tent_cont", "H05"]):
            add(f"{pre}-BZ-{m}-{b}", f"{bolum}_err_bozulma_seedort", YONTEM_AD[m], src["bozulma_ort"][b][j], f,
                f"bozulma_ort.{b}[{j}]  (sıra: norm, tent_cont, H05)", bolum=bolum, seed="1–7 ort",
                bozulma=b, akis_konumu=k, grup=GRUP[b])

# bozulma başına fark (yöntem − BN-norm), türetilmiş (F1 verisi)
for pre, bolum in (("VAL", "val"), ("TST", "test")):
    for k, b in enumerate(BOZ):
        n_id = f"{pre}-BZ-norm-{b}"
        for m in ("tent_cont", "H05"):
            m_id = f"{pre}-BZ-{m}-{b}"
            add(f"{pre}-BZD-{m}-{b}", f"{bolum}_err_bozulma_fark_norm", f"{YONTEM_AD[m]} − BN-norm",
                IDX[m_id]["deger"] - IDX[n_id]["deger"], IDX[m_id]["kaynak_dosya"], IDX[m_id]["kaynak_konum"] + " − norm",
                bolum=bolum, seed="1–7 ort", bozulma=b, akis_konumu=k, grup=GRUP[b], birim="puan",
                turetme="yöntem − BN-norm (bozulma başına seed ortalamaları)", kaynak_idler=[m_id, n_id])

# ---------------------------------------------------------------- 5. ters akış (seed 1–3)
for bolum, src, f in (("val", valn, F_VAL), ("test", test, F_TEST)):
    pre = P[bolum]
    ta = src["ters_akis"]["seed_sonuc"]
    for m in ["norm", "tent_cont_ters", "H05_ters", "konum_yalniz_ters"]:
        ids = []
        for s in sorted(ta, key=int):
            id_ = f"{pre}-TERS-{m}-S{s}"
            run = os.path.basename(src["ters_akis"]["kosumlar"][s]) if m == "tent_cont_ters" else None
            add(id_, f"{bolum}_mean_err", YONTEM_AD[m] + (" (ters akış kıyası)" if m == "norm" else ""), ta[s][m], f,
                f"ters_akis.seed_sonuc.\"{s}\".{m}", bolum=bolum, seed=int(s), run_id=run, akis="ters")
            ids.append(id_)
        x = np.array([IDX[i]["deger"] for i in ids])
        add(f"{pre}-TERS-ORT-{m}", f"{bolum}_mean_err_ort", YONTEM_AD[m], float(x.mean()), f, "ters_akis.seed_sonuc.*." + m,
            bolum=bolum, n=3, turetme="aritmetik ortalama", kaynak_idler=ids, akis="ters")
        add(f"{pre}-TERS-STD-{m}", f"{bolum}_mean_err_std", YONTEM_AD[m], float(x.std(ddof=1)), f,
            "ters_akis.seed_sonuc.*." + m, bolum=bolum, n=3, turetme="örneklem std (ddof=1)", kaynak_idler=ids, akis="ters")
    # resmî sıra, aynı 3 seed (KT01 kıyası için)
    for m in ["norm", "tent_cont", "H05", "konum_yalniz"]:
        ids = seed_ids[bolum][m][:3]
        x = np.array([IDX[i]["deger"] for i in ids])
        add(f"{pre}-RESMI3-ORT-{m}", f"{bolum}_mean_err_ort", YONTEM_AD[m], float(x.mean()), IDX[ids[0]]["kaynak_dosya"],
            "seed_sonuc.{1,2,3}." + m, bolum=bolum, n=3, turetme="seed 1–3 aritmetik ortalaması", kaynak_idler=ids, akis="resmi")
        add(f"{pre}-RESMI3-STD-{m}", f"{bolum}_mean_err_std", YONTEM_AD[m], float(x.std(ddof=1)), IDX[ids[0]]["kaynak_dosya"],
            "seed_sonuc.{1,2,3}." + m, bolum=bolum, n=3, turetme="örneklem std (ddof=1)", kaynak_idler=ids, akis="resmi")
    for a, b, kod in [("H05_ters", "norm", "H05t_vs_norm"), ("H05_ters", "konum_yalniz_ters", "H05t_vs_konum"),
                      ("tent_cont_ters", "norm", "tct_vs_norm")]:
        ia = [f"{pre}-TERS-{a}-S{s}" for s in (1, 2, 3)]
        ib = [f"{pre}-TERS-{b}-S{s}" for s in (1, 2, 3)]
        dd = np.array([IDX[x]["deger"] - IDX[y]["deger"] for x, y in zip(ia, ib)])
        add(f"{pre}-TERS-DER-{kod}-delta", f"{bolum}_delta_ort", f"{YONTEM_AD[a]} − {YONTEM_AD[b]}", float(dd.mean()),
            f, "ters_akis.seed_sonuc.*", bolum=bolum, n=3, birim="puan", akis="ters",
            turetme="seed-eşleştirilmiş fark ortalaması", kaynak_idler=ia + ib)
        add(f"{pre}-TERS-DER-{kod}-neg", f"{bolum}_delta_negatif_seed_sayisi", f"{YONTEM_AD[a]} − {YONTEM_AD[b]}",
            int((dd < 0).sum()), f, "ters_akis.seed_sonuc.*", bolum=bolum, n=3, birim="seed", akis="ters",
            turetme="Δ<0 seed sayısı", kaynak_idler=ia + ib)
    for a, b, kod in [("H05", "norm", "H05r_vs_norm"), ("H05", "konum_yalniz", "H05r_vs_konum")]:
        ia, ib = seed_ids[bolum][a][:3], seed_ids[bolum][b][:3]
        dd = np.array([IDX[x]["deger"] - IDX[y]["deger"] for x, y in zip(ia, ib)])
        add(f"{pre}-RESMI3-DER-{kod}-delta", f"{bolum}_delta_ort", f"{YONTEM_AD[a]} − {YONTEM_AD[b]} (seed 1–3)",
            float(dd.mean()), IDX[ia[0]]["kaynak_dosya"], "seed_sonuc.{1,2,3}", bolum=bolum, n=3, birim="puan",
            akis="resmi", turetme="seed-eşleştirilmiş fark ortalaması", kaynak_idler=ia + ib)
        add(f"{pre}-RESMI3-DER-{kod}-neg", f"{bolum}_delta_negatif_seed_sayisi", f"{YONTEM_AD[a]} − {YONTEM_AD[b]} (seed 1–3)",
            int((dd < 0).sum()), IDX[ia[0]]["kaynak_dosya"], "seed_sonuc.{1,2,3}", bolum=bolum, n=3, birim="seed",
            akis="resmi", turetme="Δ<0 seed sayısı", kaynak_idler=ia + ib)

# ---------------------------------------------------------------- 6. KT01
F_KT = S / "KT01-ozet.json"
kt = jload(F_KT)
for i, v in enumerate(kt["butunluk"]["jpeg_ortusme"]):
    add(f"KT01-butunluk-jpeg_ortusme-S{i+1}", "KT01 ters k0 jpeg ↔ tent-reset jpeg tahmin örtüşmesi",
        "Tent-continual (ters)", v, F_KT, f"butunluk.jpeg_ortusme[{i}]", bolum="val", seed=i + 1, birim="oran",
        uyari=("Ön-kayıtlı eşik ≥0.999; 2/3 seed altında (BEKLENTİ İHLALİ). Teşhis: cuDNN belirlenimsizliği "
               "(aynı ayarla iki koşum 0.9985). Şef koşumları GEÇERLİ saydı (KT01-sonuc.md). Makalede beyan edilir.")
        if v < 0.999 else None)
for i, v in enumerate(kt["butunluk"]["jpeg_val_fark"]):
    add(f"KT01-butunluk-jpeg_val_fark-S{i+1}", "KT01 jpeg val farkı (ters k0 − tent-reset)", "Tent-continual (ters)",
        v, F_KT, f"butunluk.jpeg_val_fark[{i}]", bolum="val", seed=i + 1, birim="puan")
add("KT01-butunluk-sira_esit", "KT01 sira hizası", "Tent-continual (ters)", kt["butunluk"]["sira_esit"], F_KT,
    "butunluk.sira_esit", bolum="val", birim="/45")
add("KT01-butunluk-GECERSIZ_bayragi", "KT01 bütünlük bayrağı (analiz betiği)", "KT01", kt["butunluk"]["GECERSIZ"],
    F_KT, "butunluk.GECERSIZ", bolum="val", birim="",
    uyari="JSON bayrağı true; şef teşhisle koşumları GEÇERLİ saydı (WS_D/hipotezler/KT01-sonuc.md). Çelişki makalede beyan edilir.")
ki = kt["i"]
for i, v in enumerate(ki["val_ters_seed"]):
    add(f"KT01-val_tc_ters-S{i+1}", "val_mean_err", "Tent-continual (ters akış)", v, F_KT, f"i.val_ters_seed[{i}]",
        bolum="val", seed=i + 1)
add("KT01-val_tc_ters-ort", "val_mean_err_ort", "Tent-continual (ters akış)", ki["val_ters_ort"], F_KT, "i.val_ters_ort", bolum="val", n=3)
add("KT01-val_tc_ters-std", "val_mean_err_std", "Tent-continual (ters akış)", ki["val_ters_std"], F_KT, "i.val_ters_std", bolum="val", n=3)
add("KT01-tent_kazanir_ters_sayisi", "Tent-continual'ın norm'u geçtiği bozulma sayısı (seed ort)", "Tent-continual (ters)",
    len(ki["tent_kazanir_ters_seedort"]), F_KT, "i.tent_kazanir_ters_seedort (liste uzunluğu)", bolum="val", birim="/15",
    liste=ki["tent_kazanir_ters_seedort"])
add("KT01-tent_kazanir_resmi_sayisi", "Tent-continual'ın norm'u geçtiği bozulma sayısı (seed ort)", "Tent-continual (resmî)",
    len(ki["tent_kazanir_resmi_seedort"]), F_KT, "i.tent_kazanir_resmi_seedort (liste uzunluğu)", bolum="val", birim="/15",
    liste=ki["tent_kazanir_resmi_seedort"])
for b in BOZ:
    add(f"KT01-delta_ters-{b}", "val Δ(tent_cont_ters − norm) bozulma başına, seed 1–3 ort", "Tent-continual (ters)",
        ki["delta_ters_bozulma"][b], F_KT, f"i.delta_ters_bozulma.{b}", bolum="val", bozulma=b,
        akis_konumu=14 - BOZ.index(b), birim="puan")
rg = ki["regresyon"]
add("KT01-alpha", "KT01 regresyon α (sabit)", "KT01 ayrıştırma (30 nokta)", rg["alpha"], F_KT, "i.regresyon.alpha", bolum="val", birim="puan")
add("KT01-beta", "KT01 regresyon β (tür: tent_reset − norm katsayısı)", "KT01 ayrıştırma (30 nokta)", rg["beta"], F_KT, "i.regresyon.beta", bolum="val", birim="")
add("KT01-beta_ci_alt", "β %95 GA alt", "KT01", rg["beta_ci"][0], F_KT, "i.regresyon.beta_ci[0]", bolum="val", birim="")
add("KT01-beta_ci_ust", "β %95 GA üst", "KT01", rg["beta_ci"][1], F_KT, "i.regresyon.beta_ci[1]", bolum="val", birim="")
add("KT01-gamma", "KT01 regresyon γ (akış konumu katsayısı)", "KT01 ayrıştırma (30 nokta)", rg["gamma"], F_KT, "i.regresyon.gamma", bolum="val", birim="puan/konum")
add("KT01-gamma_ci_alt", "γ %95 GA alt", "KT01", rg["gamma_ci"][0], F_KT, "i.regresyon.gamma_ci[0]", bolum="val", birim="puan/konum")
add("KT01-gamma_ci_ust", "γ %95 GA üst", "KT01", rg["gamma_ci"][1], F_KT, "i.regresyon.gamma_ci[1]", bolum="val", birim="puan/konum")
add("KT01-hukum", "KT01 (i) hüküm", "KT01", ki["hukum"], F_KT, "i.hukum", bolum="val", birim="")
kii = kt["ii"]
add("KT01-AUROC_S1_ters_havuz", "AUROC_T2(S1) ters akış, havuz", "S1 = ort ent[norm]", kii["havuz"], F_KT, "ii.havuz", bolum="val", birim="")
add("KT01-AUROC_S1_ters_k3_14", "AUROC_T2(S1) ters akış, k3–14", "S1", kii["k3_14_ters"], F_KT, "ii.k3_14_ters", bolum="val", birim="")
for i, v in enumerate(kii["seed"]):
    add(f"KT01-AUROC_S1_ters-S{i+1}", "AUROC_T2(S1) ters akış, seed", "S1", v, F_KT, f"ii.seed[{i}]", bolum="val", seed=i + 1, birim="")
add("KT01-AUROC_hukum", "KT01 (ii) hüküm", "S1", kii["hukum"], F_KT, "ii.hukum", bolum="val", birim="")
kiii = kt["iii"]
for i, v in enumerate(kiii["konum_yalniz_ters_seed"]):
    add(f"KT01-konum_yalniz_ters-S{i+1}", "val_mean_err", "Konum-yalnız kontrol (ters akış)", v, F_KT,
        f"iii.konum_yalniz_ters_seed[{i}]", bolum="val", seed=i + 1)
for i, v in enumerate(kiii["oracle_ters_seed"]):
    add(f"KT01-oracle_ters-S{i+1}", "val_mean_err", "Bozulma-oracle (ters akış, gösterge)", v, F_KT,
        f"iii.oracle_ters_seed[{i}]", bolum="val", seed=i + 1)
add("KT01-konum_yalniz_ters_dn", "konum-yalnız_ters − norm", "Konum-yalnız kontrol (ters)", kiii["konum_yalniz_ters_dn"], F_KT, "iii.konum_yalniz_ters_dn", bolum="val", birim="puan")
add("KT01-oracle_ters_dn", "bozulma-oracle_ters − norm", "Bozulma-oracle (ters)", kiii["oracle_ters_dn"], F_KT, "iii.oracle_ters_dn", bolum="val", birim="puan")
add("KT01-konumdan_bagimsiz_pay_ters", "konumdan bağımsız oracle payı (ters)", "Bozulma-oracle (ters)", kiii["konumdan_bagimsiz_pay_ters"], F_KT, "iii.konumdan_bagimsiz_pay_ters", bolum="val", birim="puan")
kiv = kt["iv"]
add("KT01-rho_std_kters", "Spearman ρ(seed std, ters konum)", "Tent-continual (ters)", kiv["rho_std_kters"], F_KT, "iv.rho_std_kters", bolum="val", birim="")
add("KT01-rho_std_ters_resmi", "Spearman ρ(std_ters, std_resmi) bozulma başına", "Tent-continual", kiv["rho_std_ters_resmi"], F_KT, "iv.rho_std_ters_resmi", bolum="val", birim="")
add("KT01-std_ters_k1_3", "seed std ort, ters k1–3", "Tent-continual (ters)", kiv["std_ters_k1_3"], F_KT, "iv.std_ters_k1_3", bolum="val", birim="puan")
add("KT01-std_ters_k12_14", "seed std ort, ters k12–14", "Tent-continual (ters)", kiv["std_ters_k12_14"], F_KT, "iv.std_ters_k12_14", bolum="val", birim="puan")
add("KT01-kendall_W_ters", "Kendall W (seed sıralama tutarlılığı)", "Tent-continual (ters)", kiv["kendall_W_ters"], F_KT, "iv.kendall_W_ters", bolum="val", birim="")
add("KT01-kendall_W_resmi", "Kendall W (seed sıralama tutarlılığı)", "Tent-continual (resmî)", kiv["kendall_W_resmi"], F_KT, "iv.kendall_W_resmi", bolum="val", birim="")
add("KT01-varyans_hukum", "KT01 (iv) hüküm", "KT01", kiv["hukum"], F_KT, "iv.hukum", bolum="val", birim="")
for b in BOZ:
    add(f"KT01-std_ters-{b}", "seed std, bozulma başına (ters)", "Tent-continual (ters)", kiv["std_ters_bozulma"][b], F_KT,
        f"iv.std_ters_bozulma.{b}", bolum="val", bozulma=b, akis_konumu=14 - BOZ.index(b), birim="puan")
    add(f"KT01-std_resmi-{b}", "seed std, bozulma başına (resmî)", "Tent-continual (resmî)", kiv["std_resmi_bozulma"][b], F_KT,
        f"iv.std_resmi_bozulma.{b}", bolum="val", bozulma=b, akis_konumu=BOZ.index(b), birim="puan")
kh = kt["H05_ters"]
for i in range(3):
    add(f"KT01-H05_ters_k0_2-S{i+1}", "H05_ters − norm, k0–2 katkısı", "H05 (ters akış)", kh["k0_2_katki"][i], F_KT, f"H05_ters.k0_2_katki[{i}]", bolum="val", seed=i + 1, birim="puan")
    add(f"KT01-H05_ters_k3_14-S{i+1}", "H05_ters − norm, k3–14 katkısı", "H05 (ters akış)", kh["k3_14_katki"][i], F_KT, f"H05_ters.k3_14_katki[{i}]", bolum="val", seed=i + 1, birim="puan")
    add(f"KT01-H05_ters_eksi_konum-S{i+1}", "H05_ters − konum-yalnız_ters", "H05 (ters akış)", kh["fark_konum_yalniz_ters"][i], F_KT, f"H05_ters.fark_konum_yalniz_ters[{i}]", bolum="val", seed=i + 1, birim="puan")
add("KT01-H05_ters_delta_ort", "H05_ters − norm ort", "H05 (ters akış)", kh["delta_ort"], F_KT, "H05_ters.delta_ort", bolum="val", n=3, birim="puan")
add("KT01-H05_ters_karar", "H05 ters akış mekanik karar", "H05", kh["karar"], F_KT, "H05_ters.karar", bolum="val", birim="")

# KT01-kirilim.csv: resmî ve ters Δ(tc − norm), seed ort ve seed std (F3 verisi)
F_KTC = S / "KT01-kirilim.csv"
with open(F_KTC, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for b in BOZ:
    rr = [r for r in rows if r["bozulma"] == b]
    satir = [rows.index(r) + 2 for r in rr]   # başlık = satır 1
    for ad, col, kk in (("resmi", "val_tc_resmi", "k_resmi"), ("ters", "val_tc_ters", "k_ters")):
        d = np.array([float(r[col]) - float(r["val_norm"]) for r in rr])
        konum = int(rr[0][kk])
        common = dict(bolum="val", bozulma=b, akis_konumu=konum, birim="puan", n=3,
                      turetme=f"{col} − val_norm, seed 1–3", akis=ad)
        add(f"KT01C-delta_{ad}-{b}", f"val Δ(tent_cont − norm), {ad} sıra, seed ort", "Tent-continual", float(d.mean()), F_KTC,
            f"satır {satir} sütun {col}, val_norm", **common)
        add(f"KT01C-delta_{ad}_std-{b}", f"val Δ(tent_cont − norm), {ad} sıra, seed std", "Tent-continual", float(d.std(ddof=1)), F_KTC,
            f"satır {satir} sütun {col}, val_norm", **common)
    assert abs(IDX[f"KT01C-delta_ters-{b}"]["deger"] - ki["delta_ters_bozulma"][b]) < 1e-3, b

# ---------------------------------------------------------------- 7. H01 (S1–S5), H03 (B0, Bderin, Bson, dedektör)
F_H01 = S / "H01-ozet.json"
h01 = jload(F_H01)
for sname in ["S1", "S2", "S3", "S4", "S5"]:
    sg = h01["sinyaller"][sname]
    add(f"H01-{sname}-AUROC_havuz", "AUROC_T2 havuz (45 küme, resmî akış)", f"sinyal {sname}", sg["AUROC_T2_havuz"], F_H01,
        f"sinyaller.{sname}.AUROC_T2_havuz", bolum="val", birim="")
    add(f"H01-{sname}-AUROC_havuz_ci_alt", "AUROC_T2 havuz %95 GA alt", f"sinyal {sname}", sg["AUROC_T2_havuz_CI95"][0], F_H01,
        f"sinyaller.{sname}.AUROC_T2_havuz_CI95[0]", bolum="val", birim="")
    add(f"H01-{sname}-AUROC_havuz_ci_ust", "AUROC_T2 havuz %95 GA üst", f"sinyal {sname}", sg["AUROC_T2_havuz_CI95"][1], F_H01,
        f"sinyaller.{sname}.AUROC_T2_havuz_CI95[1]", bolum="val", birim="")
    add(f"H01-{sname}-AUROC_k3_14", "AUROC_T2 k3–14", f"sinyal {sname}", sg["AUROC_T2_k3_14"], F_H01,
        f"sinyaller.{sname}.AUROC_T2_k3_14", bolum="val", birim="")
    for s in (1, 2, 3):
        add(f"H01-{sname}-AUROC-S{s}", "AUROC_T2 seed", f"sinyal {sname}", sg[f"AUROC_T2_s{s}"], F_H01,
            f"sinyaller.{sname}.AUROC_T2_s{s}", bolum="val", seed=s, birim="")
    add(f"H01-{sname}-VAR", "sinyal VAR (ön-kayıtlı: havuz≥0.75, k3–14≥0.65, 3/3 seed≥0.70)", f"sinyal {sname}", sg["VAR"], F_H01,
        f"sinyaller.{sname}.VAR", bolum="val", birim="")
import re as _re
for kk, val in h01["sinyaller"]["S1"]["VAR_kosullar"].items():
    m = _re.match(r"(.+?)>=([0-9.]+)", kk)
    add(f"KAPI-H01-{m.group(1).replace('/', '_').replace(' ', '')}", f"H01/H03 sinyal VAR kapısı ({kk})", "ön-kayıtlı eşik",
        float(m.group(2)), F_H01, f"sinyaller.S1.VAR_kosullar (anahtar '{kk}')", bolum="val", birim="")
add("H01-karar", "H01 mekanik karar", "H01/H02", h01["karar_mekanik"], F_H01, "karar_mekanik", bolum="val", birim="")
for m, kk in [("batch_oracle_iyimser", "batch-oracle (iyimser, etiketli)"),
              ("konum_yalniz_kontrol", "konum-yalnız kontrol"), ("bozulma_oracle_gosterge", "bozulma-oracle (gösterge)")]:
    oz = h01["val_hata"]["ozet"][m]
    add(f"H01-val-{m}-ort", "val_mean_err_ort (seed 1–3)", kk, oz["ort"], F_H01, f"val_hata.ozet.{m}.ort", bolum="val", n=3)
    add(f"H01-val-{m}-std", "val_mean_err_std (seed 1–3)", kk, oz["std"], F_H01, f"val_hata.ozet.{m}.std", bolum="val", n=3)

F_H03 = S / "H03-ozet.json"
h03 = jload(F_H03)
for sname in ["B0", "Bderin", "Bson"]:
    sg = h03["A_sinyal_varligi"][sname]
    add(f"H03-{sname}-AUROC_havuz", "AUROC_T2 havuz", f"BN-kayma sinyali {sname}", sg["AUROC_T2_havuz"], F_H03,
        f"A_sinyal_varligi.{sname}.AUROC_T2_havuz", bolum="val", birim="")
    add(f"H03-{sname}-AUROC_havuz_ci_alt", "AUROC_T2 havuz %95 GA alt", f"BN-kayma sinyali {sname}", sg["AUROC_T2_havuz_CI95"][0], F_H03,
        f"A_sinyal_varligi.{sname}.AUROC_T2_havuz_CI95[0]", bolum="val", birim="")
    add(f"H03-{sname}-AUROC_havuz_ci_ust", "AUROC_T2 havuz %95 GA üst", f"BN-kayma sinyali {sname}", sg["AUROC_T2_havuz_CI95"][1], F_H03,
        f"A_sinyal_varligi.{sname}.AUROC_T2_havuz_CI95[1]", bolum="val", birim="")
    add(f"H03-{sname}-AUROC_k3_14", "AUROC_T2 k3–14", f"BN-kayma sinyali {sname}", sg["AUROC_T2_k3_14"], F_H03,
        f"A_sinyal_varligi.{sname}.AUROC_T2_k3_14", bolum="val", birim="")
    add(f"H03-{sname}-VAR", "sinyal VAR", f"BN-kayma sinyali {sname}", h03["VAR"][sname], F_H03, f"VAR.{sname}", bolum="val", birim="")
add("H03-Bson-rho_S1", "Spearman ρ(Bson, S1) batch 2250", "Bson", h03["korelasyon_S1"]["Bson"]["spearman_batch_2250"], F_H03,
    "korelasyon_S1.Bson.spearman_batch_2250", bolum="val", birim="")
bt = h03["B_tespit"]["ileri/birincil_D0_e15"]
for kk, ad, b_ in [("TP", "tespit edilen sınır (TP)", "sınır"), ("N_sinir", "toplam sınır", "sınır"),
                   ("recall", "recall", "oran"), ("TP_arasi", "gruplar arası TP", "sınır"),
                   ("N_arasi", "gruplar arası sınır", "sınır"), ("FP", "yanlış pozitif", "olay"),
                   ("precision", "precision", "oran"), ("gecikme_medyan", "gecikme medyan", "batch")]:
    add(f"H03-dedektor-{kk}", f"kayma dedektörü {ad} (3 seed)", "katman-0 z-skor dedektörü (lag 10, eşik 15, etki 0.1)",
        bt[kk], F_H03, f"B_tespit.\"ileri/birincil_D0_e15\".{kk}", bolum="val", birim=b_)
for kk in h03["H04_kapisi"]["kosullar"]:
    m = _re.match(r"(recall_arasi|recall_toplam)>=([0-9]+)/([0-9]+)", kk)
    if m:
        add(f"KAPI-H04-{m.group(1)}", f"H04 kapısı ({kk})", "ön-kayıtlı eşik", f"{m.group(2)}/{m.group(3)}", F_H03,
            f"H04_kapisi.kosullar (anahtar '{kk}')", bolum="val", birim="sınır", pay=int(m.group(2)), payda=int(m.group(3)))
add("H03-H04_kapisi", "H04 kapısı (recall_arasi≥7/9, recall≥21/42)", "H03-B", h03["H04_kapisi"]["GECTI"], F_H03,
    "H04_kapisi.GECTI", bolum="val", birim="")
add("H03-karar_A", "H03 (A) karar", "H03", h03["karar_A"], F_H03, "karar_A", bolum="val", birim="")
add("H03-karar_B", "H03 (B) karar", "H03", h03["karar_B"], F_H03, "karar_B", bolum="val", birim="")
for i, (r, ad) in enumerate([("20261005-190923_H03_norm_bnlog_s1", "ikinci sistem kilitlenmesi, 8/15'te kesildi"),
                             ("20261005-192623_H03_norm_bnlog_s1", "bataryada 15 W güç sınırı, rc=98 (zaman sınırı)"),
                             ("20261005-194126_H03_norm_bnlog_s2", "bataryada; şef durdurdu")]):
    add(f"RUN-GECERSIZ-{i+2}", "gecersiz_kosum", "BN-norm --bn-log (H03)", None, WS_D / "runs" / r / "GECERSIZ.md",
        "dosya", run_id=r, birim="", durum="terk", paradigma="altyapi-kesinti (batarya)", not_=ad)

# ---------------------------------------------------------------- 8. H05 (seed 1–3 val; seçim oranları)
F_H05 = S / "H05-sonuc.json"
h05 = jload(F_H05)
tb = h05["resmi"]["tablo"]
for kk, v in tb.items():
    add(f"H05-{kk}-ort", f"{kk} ort (seed 1–3)", "H05 / kontrol satırları (val, n=3)", v["ort"], F_H05, f"resmi.tablo.{kk}.ort",
        bolum="val", n=3, birim="%" if kk.startswith(("val_", "ece", "tent_secim", "anlasma", "tepe", "f16_yakin")) else "puan")
    add(f"H05-{kk}-std", f"{kk} std (seed 1–3)", "H05 / kontrol satırları (val, n=3)", v["std"], F_H05, f"resmi.tablo.{kk}.std",
        bolum="val", n=3, birim="%" if kk.startswith(("val_", "ece", "tent_secim", "anlasma", "tepe", "f16_yakin")) else "puan")
add("H05-ttest_p_n3", "H05 − norm eşleştirilmiş t p (n=3, Tur 2)", "H05", h05["resmi"]["leaderboard_esi"]["p_eslestirilmis_ttest"],
    F_H05, "resmi.leaderboard_esi.p_eslestirilmis_ttest", bolum="val", n=3, birim="")
ks = h05["resmi"]["konum_spearman"]
add("H05-rho_secim_konum_bozulma", "Spearman ρ(Tent-seçim oranı, akış konumu), 15 bozulma", "H05", ks["bozulma_duzeyi_15_nokta_seed_ort"]["rho"],
    F_H05, "resmi.konum_spearman.bozulma_duzeyi_15_nokta_seed_ort.rho", bolum="val", birim="")
add("H05-rho_secim_konum_bozulma_p", "p", "H05", ks["bozulma_duzeyi_15_nokta_seed_ort"]["p"], F_H05,
    "resmi.konum_spearman.bozulma_duzeyi_15_nokta_seed_ort.p", bolum="val", birim="")
add("H05-rho_secim_konum_batch", "Spearman ρ(Tent-seçim, konum), batch 750×3", "H05", ks["batch_duzeyi_750x3_havuz"], F_H05,
    "resmi.konum_spearman.batch_duzeyi_750x3_havuz", bolum="val", birim="")
add("H05-rho_secim_konum_bozulma_ici_medyan", "bozulma içi ρ medyanı", "H05", ks["bozulma_ici_medyan"], F_H05,
    "resmi.konum_spearman.bozulma_ici_medyan", bolum="val", birim="")
for b in BOZ:
    so = h05["resmi"]["secim_orani_bozulma"][b]
    add(f"H05-secim-{b}-ort", "Tent-seçim oranı (seed 1–3 ort)", "H05", so["tent_secim_yuzde_ort"], F_H05,
        f"resmi.secim_orani_bozulma.{b}.tent_secim_yuzde_ort", bolum="val", bozulma=b, akis_konumu=so["k"], grup=so["grup"], n=3)
    for i, v in enumerate(so["tent_secim_yuzde_seed"]):
        add(f"H05-secim-{b}-S{i+1}", "Tent-seçim oranı (seed)", "H05", v, F_H05,
            f"resmi.secim_orani_bozulma.{b}.tent_secim_yuzde_seed[{i}]", bolum="val", bozulma=b, akis_konumu=so["k"], seed=i + 1)
    add(f"H05-anlasmazlik-{b}-ort", "anlaşmazlık oranı (seed 1–3 ort)", "H05", so["anlasmazlik_yuzde_ort"], F_H05,
        f"resmi.secim_orani_bozulma.{b}.anlasmazlik_yuzde_ort", bolum="val", bozulma=b, akis_konumu=so["k"], n=3)
    add(f"H05-tc_kazanir-{b}", "tent_cont bu bozulmada norm'dan iyi mi (seed 1–3 ort)", "Tent-continual", so["tc_kazanir_bozulma_ort"],
        F_H05, f"resmi.secim_orani_bozulma.{b}.tc_kazanir_bozulma_ort", bolum="val", bozulma=b, birim="")
    add(f"H05-d_h05_norm-{b}", "Δ(H05 − norm) bozulma başına (seed 1–3 ort)", "H05", so["d_h05_norm_ort"], F_H05,
        f"resmi.secim_orani_bozulma.{b}.d_h05_norm_ort", bolum="val", bozulma=b, akis_konumu=so["k"], birim="puan")
for g, v in h05["resmi"]["secim_orani_grup"].items():
    add(f"H05-secim_grup-{g}", "Tent-seçim oranı grup ort (seed 1–3)", "H05", v, F_H05, f"resmi.secim_orani_grup.{g}", bolum="val")
dm = h05["dagitim_maliyeti_turetilmis"]
for i in range(3):
    add(f"H05-sure_norm-S{i+1}", "egitim_sure_sn (norm koşumu)", "BN-norm", dm["egitim_sure_sn_norm_seed"][i], F_H05,
        f"dagitim_maliyeti_turetilmis.egitim_sure_sn_norm_seed[{i}]", seed=i + 1, birim="s")
    add(f"H05-sure_tc-S{i+1}", "egitim_sure_sn (tent_cont koşumu)", "Tent-continual", dm["egitim_sure_sn_tc_seed"][i], F_H05,
        f"dagitim_maliyeti_turetilmis.egitim_sure_sn_tc_seed[{i}]", seed=i + 1, birim="s")

# H05-sonuc-ters.json (KT01 ile aynı sayılar; ayrı kaynak olarak)
F_H05T = S / "H05-sonuc-ters.json"
h5t = jload(F_H05T)
for i, v in enumerate(h5t["val_seed"]):
    add(f"H05T-val-S{i+1}", "val_mean_err", "H05 (ters akış)", v, F_H05T, f"val_seed[{i}]", bolum="val", seed=i + 1)
    assert abs(v - IDX[f"VAL-TERS-H05_ters-S{i+1}"]["deger"]) < 1e-9

# ---------------------------------------------------------------- 9. hata-analizi.md (K3.5, val seed 1–3)
F_HA = S / "hata-analizi.md"
for id_, ad, v, satir, birim in [
    ("HA-router_payi_reset", "router payı, reset senaryosu (tek − oracle)", 0.00, 92, "puan"),
    ("HA-router_payi_reset_std", "router payı std, reset", 0.00, 92, "puan"),
    ("HA-router_payi_cont", "router payı, continual (gösterge)", 1.27, 93, "puan"),
    ("HA-router_payi_cont_std", "router payı std, continual", 0.31, 93, "puan"),
    ("HA-oracle_cont", "bozulma-oracle val, continual (gösterge)", 19.42, 93, "%"),
    ("HA-oracle_cont_std", "bozulma-oracle val std", 0.34, 93, "%"),
    ("HA-router_payi_cont_reset", "router payı, continual + sınırda Tent reset (gösterge)", 0.39, 94, "puan"),
    ("HA-router_payi_cont_reset_std", "std", 0.17, 94, "puan"),
    ("HA-pay_gurultu", "continual payının gürültü grubundan gelen kısmı (türetilmiş 5.05×3/15)", 1.01, 97, "puan"),
    ("HA-tc_kazanir_sayisi", "continual'da tent_cont'un en iyi olduğu bozulma sayısı", 5, 76, "/15"),
    ("HA-tent_reset_kazanir_sayisi", "reset'te Tent'in en iyi olduğu bozulma sayısı", 15, 67, "/15"),
    ("HA-rho_tc_tent_k", "Spearman ρ(tent_cont − tent, akış indeksi)", 0.68, 140, ""),
    ("HA-sure_source", "egitim_sure_sn ort (s1–3)", 343.2, 403, "s"),
    ("HA-sure_norm", "egitim_sure_sn ort (s1–3)", 352.5, 404, "s"),
    ("HA-sure_tent", "egitim_sure_sn ort (s1–3)", 882.6, 405, "s"),
    ("HA-sure_tc", "egitim_sure_sn ort (s1–3)", 829.4, 406, "s"),
    ("HA-bellek_norm", "tepe_bellek_gb", 2.718, 404, "GB"),
    ("HA-bellek_tent", "tepe_bellek_gb", 3.263, 405, "GB"),
    ("HA-ece_tc", "ECE15 tent_cont (s1–3)", 17.63, 424, "%"),
    ("HA-ece_tent", "ECE15 tent reset (s1–3)", 13.30, 424, "%"),
]:
    add(id_, ad, "K3.5 hata analizi", v, F_HA, f"satır {satir}", bolum="val", birim=birim, n=3)

# ---------------------------------------------------------------- 10. koşum envanteri / deney kaydı
RUNS = sorted(glob.glob(str(WS_D / "runs" / "2026*")))
FAZ = []
for d in RUNS:
    rid = os.path.basename(d)
    cfg = jload(Path(d) / "config.json") if (Path(d) / "config.json").exists() else {}
    dn = jload(Path(d) / ".done") if (Path(d) / ".done").exists() else None
    ges = (Path(d) / "GECERSIZ.md").exists()
    ku, asama = cfg.get("kuyruk"), cfg.get("asama")
    if asama in (1, 2) and rid < "20261004-140000":
        faz = "K1-K3 duman/on-ucus"
    elif ku in ("k3-baseline", "k3-baseline-devam", "k3-teshis"):
        faz = "K3 replikasyon"
    elif "bnlog_duman" in rid or (ku or "").startswith("tur1-H03"):
        faz = "Tur 1 (H03)"
    elif (ku or "").startswith("tur2-KT01"):
        faz = "Tur 2 (KT01)"
    elif ku in ("d01-h05-dogrulama", "d01b-tent-reset"):
        faz = "D01 dogrulama"
    else:
        faz = "diger"
    FAZ.append(dict(run=rid, faz=faz, kuyruk=ku, asama=asama, rc=dn.get("rc") if dn else None,
                    sure=dn.get("sure_sn") if dn else None, gecersiz=ges))
assert not [f for f in FAZ if f["faz"] == "diger"], [f for f in FAZ if f["faz"] == "diger"]
for faz, kod in [("K1-K3 duman/on-ucus", "DUMAN"), ("K3 replikasyon", "K3"), ("Tur 1 (H03)", "TUR1"),
                 ("Tur 2 (KT01)", "TUR2"), ("D01 dogrulama", "D01")]:
    fs = [f for f in FAZ if f["faz"] == faz]
    gec = [f for f in fs if f["rc"] == 0 and not f["gecersiz"]]
    tam = [f for f in gec if f["asama"] == 3]
    add(f"LOG-{kod}-kosum_gecerli", "damgalı rc=0 koşum sayısı", faz, len(gec), WS_D / "runs", "runs/*/.done (rc), config.json (kuyruk, asama)",
        birim="koşum", runlar=[f["run"] for f in gec], turetme="sayım")
    add(f"LOG-{kod}-kosum_tam", "aşama-3 (tam) geçerli koşum sayısı", faz, len(tam), WS_D / "runs", "runs/*/config.json asama=3",
        birim="koşum", turetme="sayım")
    add(f"LOG-{kod}-gpu_saat", "GPU saat (geçerli koşumlar, .done sure_sn toplamı / 3600)", faz,
        sum(f["sure"] for f in gec) / 3600, WS_D / "runs", "runs/*/.done sure_sn", birim="saat", turetme="toplam/3600")
    add(f"LOG-{kod}-gecersiz", "geçersiz koşum sayısı (GECERSIZ.md)", faz, len([f for f in fs if f["gecersiz"]]),
        WS_D / "runs", "runs/*/GECERSIZ.md", birim="koşum", turetme="sayım")
gec_all = [f for f in FAZ if f["rc"] == 0 and not f["gecersiz"]]
add("LOG-toplam-kosum_dizin", "run dizini sayısı", "tümü", len(FAZ), WS_D / "runs", "runs/2026*", birim="koşum", turetme="sayım")
add("LOG-toplam-kosum_gecerli", "damgalı rc=0 koşum sayısı", "tümü", len(gec_all), WS_D / "runs", "runs/*/.done", birim="koşum", turetme="sayım")
add("LOG-toplam-gpu_saat", "GPU saat (geçerli koşumlar)", "tümü", sum(f["sure"] for f in gec_all) / 3600, WS_D / "runs",
    "runs/*/.done sure_sn", birim="saat", turetme="toplam/3600")
add("LOG-toplam-gecersiz", "geçersiz koşum sayısı (GECERSIZ.md)", "tümü", len([f for f in FAZ if f["gecersiz"]]), WS_D / "runs",
    "runs/*/GECERSIZ.md", birim="koşum", turetme="sayım",
    uyari="karar.md Sınırlılık 7 '6 geçersiz koşum' der; diskte GECERSIZ.md taşıyan 4 run dizini var (deney-gunlugu.md arıza tablosu da 4 koşum listeler). Makalede 4 kullanılmalı ya da şef 6'nın kaynağını göstermeli.")
F_LOG = WS_D / "gunluk" / "deney-gunlugu.md"
add("LOG-gunluk-butce_toplam", "bütçe sayacı toplam GPU/CPU saati (günlük)", "tümü", 6.89, F_LOG, "Bütçe sayacı, satır 31", birim="saat",
    not_="damgalı 6.33 sa + geçersiz 0.56 sa (günlük beyanı); damgalı 6.33 = rc=0 (LOG-toplam-gpu_saat) + rc=98 koşumunun 900 s'si")
add("LOG-gunluk-butce_ust", "GPU bütçe üst sınırı", "tümü", 20, F_LOG, "Bütçe sayacı", birim="saat")
add("LOG-gunluk-tur_sayisi", "hipotez turu sayısı", "tümü", 2, F_LOG, "Bütçe sayacı, satır 32", birim="tur")
add("LOG-gunluk-tur_ust", "tur üst sınırı", "tümü", 6, F_LOG, "Bütçe sayacı, satır 32", birim="tur")
add("LOG-test_kilidi_acilis", "test kilidi açılış sayısı", "K5", 1, S / "karar.md", "başlık paragrafı ('Test kilidi BİR KEZ açıldı')", birim="kez")
add("LOG-kesinti_sayisi", "batarya kaynaklı sistem kesintisi", "altyapı", 3, F_LOG, "Arıza tablosu (04.10 ~15:07, 05.10 ~19:19, 05.10 19:45–22:17)", birim="kez")

# ---------------------------------------------------------------- 11. protokol sabitleri (manifest)
MAN = WS_M / "notes" / "software_manifest.md"
for id_, ad, v, kon, b in [
    ("PROT-n_val", "val örnek / bozulma", 2000, "§Veri Setleri 'Bölme'", "örnek"),
    ("PROT-n_test", "test örnek / bozulma", 8000, "§Veri Setleri 'Bölme'", "örnek"),
    ("PROT-n_bozulma", "bozulma sayısı", 15, "§Veri Setleri", "bozulma"),
    ("PROT-batch", "batch boyutu", 200, "§Mevcut Karşılaştırma Yöntemleri", "örnek"),
    ("PROT-n_param", "WRN-28-10 parametre sayısı", 36479194, "§Protokol 'Model'", "parametre"),
    ("PROT-gpu_bellek", "GPU bellek", 4, "§Donanım", "GB"),
]:
    add(id_, ad, "protokol", v, MAN, kon, birim=b, kaynak_dosya_not="Faz 1 manifest (WS_D dosyalarından derlenmiş)")
for r in K:
    if "not_" in r:
        r["not"] = r.pop("not_")

# ---------------------------------------------------------------- yaz (terk işaretlerini koru)
if OUT.exists():
    eski = {r["id"]: r for r in jload(OUT).get("kayitlar", [])}
    for r in K:
        e = eski.get(r["id"])
        if e and e.get("durum") == "terk" and r.get("durum") != "terk":
            r["durum"] = "terk"
            if "paradigma" in e:
                r["paradigma"] = e["paradigma"]

ozet = {"kayit_sayisi": len(K),
        "gecerli": sum(r.get("durum") == "gecerli" for r in K),
        "terk": sum(r.get("durum") == "terk" for r in K),
        "literatur": sum(r.get("kaynak") == "literatur" for r in K),
        "uyarili": [r["id"] for r in K if r.get("uyari")]}
OUT.write_text(json.dumps({"deney_meta": deney_meta, "ozet": ozet, "kayitlar": K}, ensure_ascii=False, indent=1),
               encoding="utf-8")
print(json.dumps(ozet, ensure_ascii=False, indent=1))
