#!/usr/bin/env python
# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Only lines tagged 'public-repo' were changed (paths).
# Original SHA-256: 8ee21d1f34d1bab8486aa9ef61cdfe71519fc68858516b1b51bb30dd1aa74082
"""
ek_kayitlar_tur1.py — Hakem tur 1 tablo/figür revizyonu için EK kanıt kayıtları (kanit-cikarici, 2026-10-08).

evidence/evidence.json'a kayıtları id bazında EKLER/GÜNCELLER (idempotent). Var olan hiçbir kaydın değeri
değiştirilmez; yalnız aşağıdaki id'ler yazılır. SIRA: build_evidence.py yeniden koşulursa (evidence.json'u baştan
yazar) şef R01-* kayıtları ve bu betik ondan SONRA yeniden uygulanmalıdır.

Eklenenler:
  * R01-B9-oracle_seed_ici-S1..S7, -ort, -std     (Tablo 2 n=7 bozulma-oracle satırı; hakem B9a)
        kaynak: WS_D/sonuclar/R01-hakem-val.json  B9.<s>.oracle_seed_ici  (TEST SONRASI, yalnız val, ön-kayıtsız)
  * KT01-oracle_ters-ort, -std                    (Tablo 4 bozulma-oracle satırı, ters akış; hakem B5)
  * {VAL,TST}-STAT-<kıyas>-ga_alt / -ga_ust       (Tablo 3 %95 GA, t tabanlı; hakem M5)
  * {VAL,TST}-STAT-<kıyas>-tp_holm                (Holm, tablo 3'ün 6 kıyaslık ailesi, bölüm başına; hakem M5)
  * KT01-R2                                       (KT01 regresyonu R^2, KT01-kirilim.csv'den yeniden kurulur; M11)
  * KAPI-H05-*, KAPI-KT01-*, KAPI-D01-*           (ön-kayıtlı beklenti/kural eşikleri; Tablo 7, hakem B10)
"""
import csv
import json
import os  # public-repo
from pathlib import Path

import numpy as np
from scipy import stats

WS_D = Path(os.environ.get("TTA_WS", Path(__file__).resolve().parents[4] / "workspace"))  # public-repo
WS_D_REL = "deney_workspace/2b-3-not-all-corruptions-are-equal-corruption-aware-s"
WS_M = Path(os.environ.get("TTA_PAPER_WS", Path(__file__).resolve().parents[2]))  # public-repo
EVP = WS_M / "evidence" / "evidence.json"
EV = json.loads(EVP.read_text(encoding="utf-8"))
I = {r["id"]: r for r in EV["kayitlar"]}
YENI = []
TS_UYARI = "TEST SONRASI eklenen yalnız-val analiz (hakem tur 1); ön-kayıtlı değil"


def v(i):
    return I[i]["deger"]


def add(id_, metrik, yontem, deger, kaynak_dosya, kaynak_konum, **kw):
    r = {"id": id_, "metrik": metrik, "yontem": yontem, "veri_seti": kw.pop("veri_seti", "CIFAR-10-C s5 val (15×2.000)"),
         "deger": deger, "birim": kw.pop("birim", "%"), "kaynak": "yazilim", "kaynak_dosya": kaynak_dosya,
         "kaynak_konum": kaynak_konum, "atif": None, "durum": "gecerli"}
    r.update({k: x for k, x in kw.items() if x is not None})
    YENI.append(r)


# ------------------------------------------------------------------ B9a: n=7 seed-içi bozulma-oracle (val)
R01 = json.loads((WS_D / "sonuclar" / "R01-hakem-val.json").read_text(encoding="utf-8"))
orc = []
for s in range(1, 8):
    b9 = R01["B9"][str(s)]
    assert abs(b9["H05"] - v(f"VAL-SEED-H05-S{s}")) < 1e-9, s  # aynı H05 değeri — hizalama denetimi
    orc.append(b9["oracle_seed_ici"])
    add(f"R01-B9-oracle_seed_ici-S{s}", "val_mean_err", "Bozulma-oracle, seed-içi (etiketli, iyimser)", b9["oracle_seed_ici"],
        f"{WS_D_REL}/sonuclar/R01-hakem-val.json", f"B9.{s}.oracle_seed_ici", bolum="val", seed=s, uyari=TS_UYARI)
sids = [f"R01-B9-oracle_seed_ici-S{s}" for s in range(1, 8)]
add("R01-B9-oracle_seed_ici-ort", "val_mean_err_ort", "Bozulma-oracle, seed-içi (etiketli, iyimser)", float(np.mean(orc)),
    f"{WS_D_REL}/sonuclar/R01-hakem-val.json", "B9.{1..7}.oracle_seed_ici", bolum="val", n=7,
    turetme="seed 1–7 ortalaması; seed-içi oracle = bozulma başına min(norm, tent_cont) aynı seed'in val etiketleriyle",
    kaynak_idler=sids, uyari=TS_UYARI)
add("R01-B9-oracle_seed_ici-std", "val_mean_err_std", "Bozulma-oracle, seed-içi (etiketli, iyimser)", float(np.std(orc, ddof=1)),
    f"{WS_D_REL}/sonuclar/R01-hakem-val.json", "B9.{1..7}.oracle_seed_ici", bolum="val", n=7,
    turetme="örneklem std (ddof=1)", kaynak_idler=sids, uyari=TS_UYARI)
# seed 1–3 tutarlılık: hata-analizi 'seed-içi (iyimser) oracle' 19.36 ± 0.34
assert abs(np.mean(orc[:3]) - 19.36) < 0.005, np.mean(orc[:3])

# ------------------------------------------------------------------ B5: ters akış bozulma-oracle ort/std (seed 1–3)
ot = [v(f"KT01-oracle_ters-S{s}") for s in (1, 2, 3)]
ok = [f"KT01-oracle_ters-S{s}" for s in (1, 2, 3)]
add("KT01-oracle_ters-ort", "val_mean_err_ort", "Bozulma-oracle (ters akış, gösterge)", float(np.mean(ot)),
    "WS_D/sonuclar/KT01-ozet.json", "iii.oracle_ters_seed", bolum="val", n=3, turetme="seed 1–3 ortalaması",
    kaynak_idler=ok)
add("KT01-oracle_ters-std", "val_mean_err_std", "Bozulma-oracle (ters akış, gösterge)", float(np.std(ot, ddof=1)),
    "WS_D/sonuclar/KT01-ozet.json", "iii.oracle_ters_seed", bolum="val", n=3, turetme="örneklem std (ddof=1)",
    kaynak_idler=ok)
# ters oracle − norm, KT01-ozet'teki Δn ile tutarlı mı
assert abs(np.mean(ot) - v("VAL-TERS-ORT-norm") - v("KT01-oracle_ters_dn")) < 1e-6

# ------------------------------------------------------------------ M5: Tablo 3 %95 GA (t) + Holm
KIYAS = ["H05_vs_norm_tum", "H05_vs_norm_yeni", "H05_vs_tent_cont_tum", "H05_vs_konum_yalniz_tum",
         "A01a_vs_H05_tum", "A01b_vs_H05_tum"]
for pre, bol in (("VAL", "val"), ("TST", "test")):
    ps = []
    for k in KIYAS:
        b = f"{pre}-STAT-{k}"
        dids = [f"{b}-dS{s}" for s in range(1, 8) if f"{b}-dS{s}" in I]
        d = np.array([v(i) for i in dids])
        n = len(d)
        assert n == I[b + "-delta"]["n"] and abs(d.mean() - v(b + "-delta")) < 1e-9 and abs(d.std(ddof=1) - v(b + "-dstd")) < 1e-9
        tq = stats.t.ppf(0.975, n - 1)
        yar = tq * d.std(ddof=1) / np.sqrt(n)
        vs = I[b + "-delta"]["veri_seti"]
        for uc, val in (("ga_alt", d.mean() - yar), ("ga_ust", d.mean() + yar)):
            add(f"{b}-{uc}", f"{bol}_delta_%95GA_{'alt' if uc == 'ga_alt' else 'ust'}", I[b + "-delta"]["yontem"], float(val),
                I[b + "-delta"]["kaynak_dosya"], I[b + "-delta"]["kaynak_konum"], veri_seti=vs, bolum=bol, n=n, birim="puan",
                turetme=f"ort ∓ t_(0.975, n−1)·sd/√n (t={tq:.4f}); seed-eşleştirilmiş farklar", kaynak_idler=dids)
        ps.append(v(b + "-tp"))
    # Holm (step-down), aile = tablo 3'ün bu bölümdeki 6 kıyası
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    for k, a in zip(KIYAS, adj):
        b = f"{pre}-STAT-{k}"
        add(f"{b}-tp_holm", f"{bol}_eslestirilmis_t_p_holm", I[b + "-delta"]["yontem"], float(a),
            I[b + "-tp"]["kaynak_dosya"], I[b + "-tp"]["kaynak_konum"], veri_seti=I[b + "-delta"]["veri_seti"], bolum=bol,
            n=I[b + "-delta"]["n"], birim="", turetme="Holm step-down, aile: tablo 3'ün aynı bölümdeki 6 kıyası",
            kaynak_idler=[f"{pre}-STAT-{x}-tp" for x in KIYAS])
        # Holm sonrası anlamlılık değişmiyor mu (tablo renkleri için)
        assert (v(b + "-tp") < 0.05) == (a < 0.05), (b, v(b + "-tp"), a)

# ------------------------------------------------------------------ M11: KT01 regresyonu R^2 (yeniden kurulum)
rows = list(csv.DictReader(open(WS_D / "sonuclar" / "KT01-kirilim.csv", encoding="utf-8")))
BOZ = []
for r in rows:
    if r["bozulma"] not in BOZ:
        BOZ.append(r["bozulma"])
def sm(col, b):
    return np.mean([float(r[col]) for r in rows if r["bozulma"] == b])
dres = np.array([sm("val_tc_resmi", b) - sm("val_norm", b) for b in BOZ])
dter = np.array([sm("val_tc_ters", b) - sm("val_norm", b) for b in BOZ])
drst = np.array([sm("val_tent_reset", b) - sm("val_norm", b) for b in BOZ])
kres = np.array([int(next(r["k_resmi"] for r in rows if r["bozulma"] == b)) for b in BOZ])
kter = np.array([int(next(r["k_ters"] for r in rows if r["bozulma"] == b)) for b in BOZ])
y = np.r_[dres, dter]
X = np.c_[np.ones(30), np.r_[drst, drst], np.r_[kres, kter]]
coef = np.linalg.lstsq(X, y, rcond=None)[0]
for c, k in zip(coef, ("KT01-alpha", "KT01-beta", "KT01-gamma")):
    assert abs(c - v(k)) < 1e-9, (k, c, v(k))  # yeniden kurulum KT01-ozet.json ile birebir
res = y - X @ coef
r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))
add("KT01-R2", "KT01 regresyonu R^2 (30 nokta, val seed-ort)", "KT01", float(r2), f"{WS_D_REL}/sonuclar/KT01-kirilim.csv",
    "seed-ortalamalı Δ_resmi, Δ_ters, Δ_reset; k_resmi, k_ters (varyantlar/KT01_ters/analiz.py fit() ile aynı tasarım)",
    birim="", turetme="R^2 = 1 − SS_res/SS_tot; katsayılar KT01-alpha/beta/gamma ile ≤1e-9 aynı (assert)",
    kaynak_idler=["KT01-alpha", "KT01-beta", "KT01-gamma"],
    uyari="Kayıt tur 1 revizyonunda eklendi (hakem M11); değer ön-kayıtlı analizde raporlanmamıştı")

# ------------------------------------------------------------------ B10: ön-kayıtlı eşikler (kart metinlerinden)
H05 = f"{WS_D_REL}/hipotezler/H05.md"
KT = f"{WS_D_REL}/hipotezler/KT01.md"
D01 = f"{WS_D_REL}/hipotezler/D01-H05-dogrulama.md"
KAPI = [
    ("KAPI-H05-beklenti_alt", "H05 ön-kayıtlı beklenen etki, alt (Δ_norm)", "H05", -1.0, H05, "satır 18 'Beklenen etki'", "puan"),
    ("KAPI-H05-beklenti_ust", "H05 ön-kayıtlı beklenen etki, üst (Δ_norm)", "H05", 0.3, H05, "satır 18 'Beklenen etki'", "puan"),
    ("KAPI-H05-TUT_delta", "H05 TUT kuralı: ort Δ ≤", "H05", -0.30, H05, "satır 21 'Öldürme / TUT kuralı'", "puan"),
    ("KAPI-H05-TUT_K", "H05 TUT kuralı: ort K ≤", "H05", 0.10, H05, "satır 21 'Öldürme / TUT kuralı'", "puan"),
    ("KAPI-H05-ayrisma_K", "H05 'konumdan ayrışmış kazanç' etiketi: 3/3 seed'de K_s ≤", "H05", -0.10, H05,
     "satır 23 'Konum kontrolü' (iii)", "puan"),
    ("KAPI-KT01-tc_ters_alt", "KT01 beklenti: tent_cont-ters val, alt", "KT01", 19.8, KT, "satır 24 'Ön-kayıtlı beklentiler'", "%"),
    ("KAPI-KT01-tc_ters_ust", "KT01 beklenti: tent_cont-ters val, üst", "KT01", 21.8, KT, "satır 24", "%"),
    ("KAPI-KT01-gamma_alt", "KT01 beklenti: γ alt", "KT01", 0.10, KT, "satır 24 (i)", "puan/konum"),
    ("KAPI-KT01-gamma_ust", "KT01 beklenti: γ üst", "KT01", 0.40, KT, "satır 24 (i)", "puan/konum"),
    ("KAPI-KT01-beta_alt", "KT01 beklenti: β alt", "KT01", 0.5, KT, "satır 24 (i)", ""),
    ("KAPI-KT01-beta_ust", "KT01 beklenti: β üst", "KT01", 1.5, KT, "satır 24 (i)", ""),
    ("KAPI-KT01-tent_kazanir_alt", "KT01 beklenti: ters akışta Tent-kazanır bozulma sayısı, alt", "KT01", 4, KT, "satır 24 (i)", "bozulma"),
    ("KAPI-KT01-tent_kazanir_ust", "KT01 beklenti: ters akışta Tent-kazanır bozulma sayısı, üst", "KT01", 7, KT, "satır 24 (i)", "bozulma"),
    ("KAPI-KT01-auroc_alt", "KT01 beklenti: AUROC_T2(S1)_ters, alt", "KT01", 0.50, KT, "satır 24 (ii)", ""),
    ("KAPI-KT01-auroc_ust", "KT01 beklenti: AUROC_T2(S1)_ters, üst", "KT01", 0.90, KT, "satır 24 (ii)", ""),
    ("KAPI-KT01-konum_dn_alt", "KT01 beklenti: konum-yalnız_ters Δn, alt", "KT01", -0.5, KT, "satır 24 (iii)", "puan"),
    ("KAPI-KT01-konum_dn_ust", "KT01 beklenti: konum-yalnız_ters Δn, üst", "KT01", 0.0, KT, "satır 24 (iii)", "puan"),
    ("KAPI-KT01-oracle_dn_alt", "KT01 beklenti: bozulma-oracle_ters Δn, alt", "KT01", -1.2, KT, "satır 24 (iii)", "puan"),
    ("KAPI-KT01-oracle_dn_ust", "KT01 beklenti: bozulma-oracle_ters Δn, üst", "KT01", -0.3, KT, "satır 24 (iii)", "puan"),
    ("KAPI-KT01-pay_alt", "KT01 beklenti: konumdan bağımsız pay_ters, alt", "KT01", 0.0, KT, "satır 24 (iii)", "puan"),
    ("KAPI-KT01-pay_ust", "KT01 beklenti: konumdan bağımsız pay_ters, üst", "KT01", 0.9, KT, "satır 24 (iii)", "puan"),
    ("KAPI-KT01-rho_std_k", "KT01 beklenti (H1a): ρ(std, k_ters) ≥", "KT01", 0.4, KT, "satır 24 (iv)", ""),
    ("KAPI-KT01-W_ters", "KT01 beklenti: Kendall W_ters ≥", "KT01", 0.6, KT, "satır 24 (iv)", ""),
    ("KAPI-KT01-konum_kural_ust", "KT01 okuma kuralı (iii): konum-yalnız_ters Δn ≤ … → sıradan bağımsız", "KT01", -0.7, KT,
     "satır 25 (iii)", "puan"),
    ("KAPI-KT01-konum_kural_alt", "KT01 okuma kuralı (iii): konum-yalnız_ters Δn ≥ … → tür × konum", "KT01", -0.4, KT,
     "satır 25 (iii)", "puan"),
    ("KAPI-KT01-pay_kural", "KT01 okuma kuralı (iii): pay_ters ≥ … → '≤ 0.25' sıraya özgü", "KT01", 0.3, KT, "satır 25 (iii)", "puan"),
    ("KAPI-D01-dogrulandi", "D01 DOĞRULANDI kuralı: seed 4–7 ort Δ ≤", "D01", -0.30, D01, "satır 9", "puan"),
    ("KAPI-D01-kirmizi_bayrak", "D01 kırmızı bayrak: H05 < bozulma-oracle − …", "D01", 0.3, D01, "satır 14", "puan"),
]
for id_, metrik, ym, deger, dosya, konum, birim in KAPI:
    add(id_, metrik, ym, deger, dosya, konum, veri_seti="—", birim=birim)

# ------------------------------------------------------------------ yaz (upsert)
yid = {r["id"] for r in YENI}
K = [r for r in EV["kayitlar"] if r["id"] not in yid] + YENI
EV["kayitlar"] = K
EV["ozet"]["kayit_sayisi"] = len(K)
EV["ozet"]["gecerli"] = sum(r.get("durum") == "gecerli" for r in K)
EVP.write_text(json.dumps(EV, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"upsert {len(YENI)} kayıt; toplam {len(K)}")
print("R01-B9-oracle_seed_ici-ort", round(np.mean(orc), 4), "std", round(np.std(orc, ddof=1), 4))
print("KT01-oracle_ters-ort", round(np.mean(ot), 4), "std", round(np.std(ot, ddof=1), 4))
print("KT01-R2", round(r2, 4))
