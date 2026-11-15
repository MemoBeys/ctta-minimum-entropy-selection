#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
hata_kirilim.py — K3.5 hata analizi (yalnız CPU, yalnız kaydedilmiş preds_*.npy).

TEST KİLİDİ: yalnız split["val"] (2.000) indeksleri kullanılır. split["test"] hiçbir yerde
okunmaz/kullanılmaz; test_kilitli.json açılmaz. 10k "rep" değeri yalnız metrics.json'dan
bütünlük denetimi için okunur (yazılmaz).

Kullanım (varsayılan = K3 koşumları):
  env/.venv/bin/python scripts/hata_kirilim.py
  env/.venv/bin/python scripts/hata_kirilim.py \
      --kosum source,reset,1,20261004-134644_source_s1 --kosum ... \
      --havuz-reset source,norm,tent --havuz-cont source,norm,tent_cont \
      --csv sonuclar/hata-kirilim.csv
--kosum biçimi: yontem,protokol,seed,run_id (tekrarlanır). seed 0 = resmî sabit sıra (özet
istatistiğe girmez, ayrı raporlanır); --ozet-seedler ile seçilir (varsayılan 1,2,3).
Stateless yöntemler (source, norm) continual havuzunda reset koşumlarından alınır
(--durumsuz). K5'te kazanan varyant için aynı betik yeni --kosum satırlarıyla koşar.

Çıktı: uzun format CSV (yontem, protokol, seed, bozulma, grup, metrik, deger, n) + stdout'a
markdown tablolar.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[1]
BOZ = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
       "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
       "jpeg_compression"]  # resmî (continual akış) sırası
KISA = dict(zip(BOZ, ["gauss", "shot", "impul", "defoc", "glass", "motn", "zoom", "snow", "frost",
                      "fog", "brit", "contr", "elast", "pixel", "jpeg"]))
GRUPLAR = {"noise": BOZ[0:3], "blur": BOZ[3:7], "weather": BOZ[7:11], "digital": BOZ[11:15]}
GRUP_OF = {b: g for g, bs in GRUPLAR.items() for b in bs}
SINIF = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
NBIN = 10

VARSAYILAN = [
    ("source", "reset", 1, "20261004-134644_source_s1"),
    ("source", "reset", 2, "20261004-143023_source_s2"),
    ("source", "reset", 3, "20261004-162401_source_s3"),
    ("norm", "reset", 1, "20261004-135241_norm_s1"),
    ("norm", "reset", 2, "20261004-143648_norm_s2"),
    ("norm", "reset", 3, "20261004-162923_norm_s3"),
    ("tent", "reset", 1, "20261004-135900_tent_s1"),
    ("tent", "reset", 2, "20261004-144313_tent_s2"),
    ("tent", "reset", 3, "20261004-163448_tent_s3"),
    ("tent_cont", "continual", 1, "20261004-141440_tent_cont_s1"),
    ("tent_cont", "continual", 2, "20261004-161047_tent_cont_s2"),
    ("tent_cont", "continual", 3, "20261004-164759_tent_cont_s3"),
    ("tent", "reset", 0, "20261004-170105_tent_resmi_s0"),
    ("norm", "reset", 0, "20261004-171409_norm_resmi_s0"),
    ("tent_cont", "continual", 0, "20261004-171934_tent_cont_resmi_s0"),
]
YASAK = {"20261004-145906_tent_cont_s2"}  # geçersiz (GECERSIZ.md)

ROWS = []


def yaz(yontem, protokol, seed, bozulma, grup, metrik, deger, n):
    ROWS.append([yontem, protokol, seed, bozulma, grup, metrik,
                 (round(float(deger), 6) if deger is not None and not isinstance(deger, str) else deger), n])


def ece(conf, dogru, nbin=15):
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


def ms(x):
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1)) if len(x) > 1 else float("nan"))


def f(x, d=2):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kosum", action="append", default=None, help="yontem,protokol,seed,run_id")
    ap.add_argument("--ozet-seedler", default="1,2,3")
    ap.add_argument("--havuz-reset", default="source,norm,tent")
    ap.add_argument("--havuz-cont", default="source,norm,tent_cont")
    ap.add_argument("--durumsuz", default="source,norm", help="continual'da reset koşumundan alınan yöntemler")
    ap.add_argument("--csv", default=str(WS / "sonuclar" / "hata-kirilim.csv"))
    a = ap.parse_args()

    kosumlar = VARSAYILAN if not a.kosum else [
        (k.split(",")[0], k.split(",")[1], int(k.split(",")[2]), k.split(",")[3]) for k in a.kosum]
    for k in kosumlar:
        assert k[3] not in YASAK, f"geçersiz koşum kullanılamaz: {k[3]}"
    oseed = [int(s) for s in a.ozet_seedler.split(",")]

    y_all = np.load(WS / "data" / "CIFAR-10-C" / "labels.npy")[40000:50000].astype(np.int64)
    split = json.loads((WS / "data" / "splits" / "c10c_s5_seed0.json").read_text(encoding="utf-8"))
    val = np.asarray(split["val"], dtype=np.int64)  # YALNIZ val; test anahtarı kullanılmaz
    del split
    assert len(val) == 2000 and len(np.unique(val)) == 2000
    y = y_all[val]

    # ---------------- koşum başına yükleme ----------------
    D = {}  # (yontem, seed) -> dict
    for ym, pr, sd, rid in kosumlar:
        rd = WS / "runs" / rid
        met = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        assert met["protokol"] == pr and int(met["seed"]) == sd, (rid, met["protokol"], met["seed"])
        assert not any(k.lower().startswith("test") for k in met)
        r = {"rid": rid, "pr": pr, "met": met, "pred": {}, "dogru": {}, "ent": {}, "maxp": {}, "sira": {}}
        for b in BOZ:
            rec = np.load(rd / f"preds_{b}.npy")
            assert rec.shape == (10000,) and np.array_equal(np.sort(rec["sira"]), np.arange(10000)), (rid, b)
            p = rec["pred"][val].astype(np.int64)
            r["pred"][b] = p
            r["dogru"][b] = p == y
            r["ent"][b] = rec["ent"][val].astype(np.float64)
            r["maxp"][b] = rec["maxp"][val].astype(np.float64)
            r["sira"][b] = rec["sira"][val].astype(np.int64)
            ve = 100 * (1 - r["dogru"][b].mean())
            assert abs(ve - met[f"val_err_{b}"]) < 1e-6, (rid, b, ve, met[f"val_err_{b}"])
        D[(ym, sd)] = r

    yontemler = list(dict.fromkeys(k[0] for k in kosumlar))
    prot = {k[0]: k[1] for k in kosumlar}

    def E(ym, sd, b):
        return 100 * (1 - D[(ym, sd)]["dogru"][b].mean())

    # ---------------- koşum başına kırılımlar → CSV ----------------
    for (ym, sd), r in D.items():
        pr = r["pr"]
        alld, allc = [], []
        cm_tot = np.zeros((10, 10), int)
        binok = np.zeros(NBIN); binn = np.zeros(NBIN); binent = np.zeros(NBIN)
        for b in BOZ:
            g = GRUP_OF[b]; d = r["dogru"][b]; n = len(d)
            yaz(ym, pr, sd, b, g, "val_err", 100 * (1 - d.mean()), n)
            yaz(ym, pr, sd, b, g, "ent_ort", r["ent"][b].mean(), n)
            yaz(ym, pr, sd, b, g, "maxp_ort", r["maxp"][b].mean(), n)
            yaz(ym, pr, sd, b, g, "ece15", ece(r["maxp"][b], d), n)
            yaz(ym, pr, sd, b, g, "ent_ort_dogru", r["ent"][b][d].mean(), int(d.sum()))
            yaz(ym, pr, sd, b, g, "ent_ort_yanlis", r["ent"][b][~d].mean(), int((~d).sum()))
            cnt = np.bincount(r["pred"][b], minlength=10)
            yaz(ym, pr, sd, b, g, "pred_tepe_sinif_payi", 100 * cnt.max() / n, n)
            yaz(ym, pr, sd, b, g, "pred_tepe_sinif", int(cnt.argmax()), n)
            for c in range(10):
                m = y == c
                yaz(ym, pr, sd, b, g, f"sinif_err_{c}", 100 * (1 - d[m].mean()), int(m.sum()))
            cm = np.zeros((10, 10), int); np.add.at(cm, (y, r["pred"][b]), 1); cm_tot += cm
            bins = np.minimum(r["sira"][b] * NBIN // 10000, NBIN - 1)
            for k in range(NBIN):
                m = bins == k
                yaz(ym, pr, sd, b, g, f"konum_bin{k}_err", 100 * (1 - d[m].mean()), int(m.sum()))
                binok[k] += d[m].sum(); binn[k] += m.sum(); binent[k] += r["ent"][b][m].sum()
            alld.append(d); allc.append(r["maxp"][b])
        alld = np.concatenate(alld); allc = np.concatenate(allc)
        yaz(ym, pr, sd, "hepsi", "hepsi", "val_err", 100 * (1 - alld.mean()), len(alld))
        yaz(ym, pr, sd, "hepsi", "hepsi", "ece15_havuz", ece(allc, alld), len(alld))
        yaz(ym, pr, sd, "hepsi", "hepsi", "ece15_bozulma_ort",
            np.mean([ece(r["maxp"][b], r["dogru"][b]) for b in BOZ]), len(alld))
        for g, bs in GRUPLAR.items():
            yaz(ym, pr, sd, "grup", g, "val_err", np.mean([E(ym, sd, b) for b in bs]), 2000 * len(bs))
        for k in range(NBIN):
            yaz(ym, pr, sd, "hepsi", "hepsi", f"konum_bin{k}_err", 100 * (1 - binok[k] / binn[k]), int(binn[k]))
            yaz(ym, pr, sd, "hepsi", "hepsi", f"konum_bin{k}_ent", binent[k] / binn[k], int(binn[k]))
        for c in range(10):
            yaz(ym, pr, sd, "hepsi", "hepsi", f"sinif_err_{c}",
                100 * (1 - cm_tot[c, c] / cm_tot[c].sum()), int(cm_tot[c].sum()))
        r["cm"] = cm_tot
        for kk in ["egitim_sure_sn", "toplam_sure_sn", "tepe_bellek_gb", "tepe_bellek_rezerve_gb"]:
            yaz(ym, pr, sd, "hepsi", "hepsi", kk, r["met"][kk], None)

    out = []
    P = lambda *s: out.append(" ".join(str(x) for x in s))  # noqa: E731

    def seedler(ym):
        return [s for s in oseed if (ym, s) in D]

    # ---------------- 1. harita: ort±std ----------------
    P("## 1. Bozulma × yöntem val hata haritası (seed", a.ozet_seedler, "ort ± std, %)\n")
    P("| bozulma | grup | " + " | ".join(yontemler) + " |")
    P("|---|---|" + "---|" * len(yontemler))
    for b in BOZ:
        hs = []
        for ym in yontemler:
            m, s = ms([E(ym, sd, b) for sd in seedler(ym)])
            yaz(ym, prot[ym], "ort", b, GRUP_OF[b], "val_err", m, 2000)
            yaz(ym, prot[ym], "std", b, GRUP_OF[b], "val_err", s, 2000)
            hs.append(f"{f(m)} ± {f(s)}")
        P(f"| {KISA[b]} | {GRUP_OF[b]} | " + " | ".join(hs) + " |")
    hs = []
    for ym in yontemler:
        tot = [np.mean([E(ym, sd, b) for b in BOZ]) for sd in seedler(ym)]
        m, s = ms(tot)
        yaz(ym, prot[ym], "ort", "hepsi", "hepsi", "val_err", m, 30000)
        yaz(ym, prot[ym], "std", "hepsi", "hepsi", "val_err", s, 30000)
        hs.append(f"**{f(m)} ± {f(s)}**")
    P("| **ort.** | | " + " | ".join(hs) + " |")
    P("\nGrup ortalamaları (seed ort ± std):\n")
    P("| grup | " + " | ".join(yontemler) + " |"); P("|---|" + "---|" * len(yontemler))
    for g, bs in GRUPLAR.items():
        hs = []
        for ym in yontemler:
            m, s = ms([np.mean([E(ym, sd, b) for b in bs]) for sd in seedler(ym)])
            yaz(ym, prot[ym], "ort", "grup", g, "val_err", m, 2000 * len(bs))
            yaz(ym, prot[ym], "std", "grup", g, "val_err", s, 2000 * len(bs))
            hs.append(f"{f(m)} ± {f(s)}")
        P(f"| {g} | " + " | ".join(hs) + " |")

    # ---------------- kazanan haritası + oracle ----------------
    def kazanan(havuz, etiket):
        havuz = [h for h in havuz if h in yontemler]
        ss = sorted(set.intersection(*[set(seedler(h)) for h in havuz]))
        P(f"\n### Kazanan haritası — {etiket} (havuz: {', '.join(havuz)}; eşleştirilmiş seed {ss})\n")
        P("| bozulma | en iyi | 2. | Δ(2.−1.) ort ± sd | işaret k/n | |Δ|/sd | McNemar p<.05 seed | karar |")
        P("|---|---|---|---|---|---|---|---|")
        secim = {}
        for b in BOZ:
            ort = {h: np.mean([E(h, s, b) for s in ss]) for h in havuz}
            sira = sorted(havuz, key=lambda h: ort[h])
            h1, h2 = sira[0], sira[1]
            dl = [E(h2, s, b) - E(h1, s, b) for s in ss]
            m, sdv = ms(dl)
            k = sum(x > 0 for x in dl)
            mc = sum(mcnemar_p(D[(h1, s)]["dogru"][b], D[(h2, s)]["dogru"][b]) < 0.05 for s in ss)
            oran = m / sdv if sdv > 0 else float("inf")
            karar = "ANLAMLI" if (k == len(ss) and oran > 2) else "belirsiz"
            secim[b] = h1
            yaz(f"kazanan:{etiket}", "-", "ort", b, GRUP_OF[b], f"en_iyi={h1};ikinci={h2}", m, len(ss))
            yaz(f"kazanan:{etiket}", "-", "std", b, GRUP_OF[b], "marj_sd", sdv, len(ss))
            yaz(f"kazanan:{etiket}", "-", "-", b, GRUP_OF[b], "mcnemar_anlamli_seed", mc, len(ss))
            P(f"| {KISA[b]} | {h1} | {h2} | {f(m)} ± {f(sdv)} | {k}/{len(ss)} | {f(oran,1)} | {mc}/{len(ss)} | {karar} |")
        say = defaultdict(int)
        for b in BOZ:
            say[secim[b]] += 1
        P("\nSeçim sayısı:", dict(say))
        # grup kazananları
        P("\n| grup | " + " | ".join(havuz) + " | kazanan |"); P("|---|" + "---|" * (len(havuz) + 1))
        for g, bs in GRUPLAR.items():
            gm = {h: np.mean([E(h, s, b) for s in ss for b in bs]) for h in havuz}
            P(f"| {g} | " + " | ".join(f(gm[h]) for h in havuz) + f" | {min(gm, key=gm.get)} |")
        # oracle
        tek = {h: [np.mean([E(h, s, b) for b in BOZ]) for s in ss] for h in havuz}
        enit = min(tek, key=lambda h: np.mean(tek[h]))
        orc = [np.mean([E(secim[b], s, b) for b in BOZ]) for s in ss]
        orc_seed = [np.mean([min(E(h, s, b) for h in havuz) for b in BOZ]) for s in ss]
        pay = [t - o for t, o in zip(tek[enit], orc)]
        P(f"\n**Oracle ({etiket})** bozulma başına seed-ort'a göre seçilen strateji: "
          f"{f(ms(orc)[0])} ± {f(ms(orc)[1])} | en iyi tek strateji ({enit}): "
          f"{f(ms(tek[enit])[0])} ± {f(ms(tek[enit])[1])} | router payı (tek − oracle, eşleştirilmiş): "
          f"{f(ms(pay)[0])} ± {f(ms(pay)[1])} puan | seed-içi (iyimser) oracle: {f(ms(orc_seed)[0])} ± {f(ms(orc_seed)[1])}")
        for nm, v in [("oracle_val_err", orc), ("tek_en_iyi_val_err", tek[enit]), ("router_payi", pay),
                      ("oracle_seed_ici_val_err", orc_seed)]:
            yaz(f"oracle:{etiket}", "-", "ort", "hepsi", "hepsi", nm, ms(v)[0], len(ss))
            yaz(f"oracle:{etiket}", "-", "std", "hepsi", "hepsi", nm, ms(v)[1], len(ss))
        # grup bazında pay
        for g, bs in GRUPLAR.items():
            gp = [np.mean([E(enit, s, b) - E(secim[b], s, b) for b in bs]) for s in ss]
            yaz(f"oracle:{etiket}", "-", "ort", "grup", g, "router_payi", ms(gp)[0], len(ss))
            P(f"- grup {g}: tek({enit}) − oracle = {f(ms(gp)[0])} ± {f(ms(gp)[1])}")
        return secim, enit

    P("\n## 1b. Kazanan haritası ve oracle")
    kazanan(a.havuz_reset.split(","), "reset")
    hc = a.havuz_cont.split(",")
    kazanan(hc, "continual")
    if "tent" in yontemler and "tent" not in hc:
        kazanan(hc + ["tent"], "continual+tent_reset")

    # ---------------- 2. continual − reset ----------------
    if "tent_cont" in yontemler and "tent" in yontemler:
        ss = sorted(set(seedler("tent")) & set(seedler("tent_cont")))
        P("\n## 2. tent_cont − tent (reset), val, eşleştirilmiş seed", ss, "\n")
        P("| k | bozulma | Δ ort ± sd | seed değerleri | kümülatif ort Δ (0..k) | s0 Δ |")
        P("|---|---|---|---|---|---|")
        dk = []
        for i, b in enumerate(BOZ):
            dl = [E("tent_cont", s, b) - E("tent", s, b) for s in ss]
            dk.append(np.mean(dl))
            m, sdv = ms(dl)
            s0 = (E("tent_cont", 0, b) - E("tent", 0, b)) if ("tent_cont", 0) in D and ("tent", 0) in D else None
            yaz("fark:tent_cont-tent", "-", "ort", b, GRUP_OF[b], "val_err_fark", m, len(ss))
            yaz("fark:tent_cont-tent", "-", "std", b, GRUP_OF[b], "val_err_fark", sdv, len(ss))
            if s0 is not None:
                yaz("fark:tent_cont-tent", "-", 0, b, GRUP_OF[b], "val_err_fark", s0, 1)
            P(f"| {i} | {KISA[b]} | {f(m)} ± {f(sdv)} | {' / '.join(f(x) for x in dl)} | {f(np.mean(dk))} | {f(s0)} |")
        rho, p = stats.spearmanr(np.arange(15), dk)
        P(f"\nΔ ile akış indeksi (k) Spearman ρ = {f(rho)} (p = {f(p,3)}, n=15)")
        yaz("fark:tent_cont-tent", "-", "ort", "hepsi", "hepsi", "spearman_delta_vs_k", rho, 15)
        # ilk bozulmada özdeşlik (continual = reset ilk bozulmada)
        for s in ss + ([0] if ("tent_cont", 0) in D and ("tent", 0) in D else []):
            b = BOZ[0]
            ayni = (D[("tent_cont", s)]["pred"][b] == D[("tent", s)]["pred"][b]).mean() * 100
            P(f"- seed {s}: {b} (akışta 1., model taze) tent_cont vs tent tahmin örtüşmesi = {f(ayni)}% (val)")
            yaz("fark:tent_cont-tent", "-", s, b, GRUP_OF[b], "tahmin_ortusme_yuzde", ayni, 2000)

    # ---------------- 3. sıra duyarlılığı ----------------
    P("\n## 3. Sıra duyarlılığı (bozulma-İÇİ örnek permütasyonu) — kanıt tabloları")
    yv = [y_ for y_ in ["norm", "tent", "tent_cont", "source"] if y_ in yontemler]
    P("\n### 3a. Seed'ler arası std (bozulma bazında, val) ve seed çiftleri tahmin uyuşmazlığı (%)\n")
    P("| k | bozulma | " + " | ".join(f"std {y_}" for y_ in yv) + " | " + " | ".join(f"uyuşmazlık {y_}" for y_ in yv) + " |")
    P("|---|---|" + "---|" * (2 * len(yv)))
    stdk = {y_: [] for y_ in yv}; disk = {y_: [] for y_ in yv}
    for i, b in enumerate(BOZ):
        r1, r2 = [], []
        for y_ in yv:
            ss = seedler(y_)
            sdv = ms([E(y_, s, b) for s in ss])[1]
            dis = np.mean([(D[(y_, s1)]["pred"][b] != D[(y_, s2)]["pred"][b]).mean() * 100
                           for s1, s2 in combinations(ss, 2)])
            stdk[y_].append(sdv); disk[y_].append(dis)
            yaz(y_, prot[y_], "-", b, GRUP_OF[b], "seed_ciftleri_uyusmazlik_yuzde", dis, 2000)
            r1.append(f(sdv)); r2.append(f(dis))
        P(f"| {i} | {KISA[b]} | " + " | ".join(r1) + " | " + " | ".join(r2) + " |")
    P("")
    for y_ in yv:
        st = np.array(stdk[y_]); di = np.array(disk[y_])
        rs = stats.spearmanr(np.arange(15), st)[0] if st.std() > 0 else float("nan")
        rd_ = stats.spearmanr(np.arange(15), di)[0] if di.std() > 0 else float("nan")
        P(f"- {y_}: ort std ilk yarı (k0–6) = {f(st[:7].mean())}, ikinci yarı (k7–14) = {f(st[7:].mean())}; "
          f"ρ(std,k) = {f(rs)}; ort uyuşmazlık ilk/ikinci = {f(di[:7].mean())}/{f(di[7:].mean())}; ρ(uyuşmazlık,k) = {f(rd_)}")
        yaz(y_, prot[y_], "-", "hepsi", "hepsi", "seed_std_ilk_yari", st[:7].mean(), 7)
        yaz(y_, prot[y_], "-", "hepsi", "hepsi", "seed_std_ikinci_yari", st[7:].mean(), 8)
        yaz(y_, prot[y_], "-", "hepsi", "hepsi", "spearman_std_vs_k", rs, 15)
        yaz(y_, prot[y_], "-", "hepsi", "hepsi", "spearman_uyusmazlik_vs_k", rd_, 15)
    # toplam varyansın ne kadarı nerede: tent_cont için seed sapmalarının bozulmaya dağılımı
    if "tent_cont" in yontemler:
        ss = seedler("tent_cont")
        P("\n### 3b. tent_cont: seed sapması (seed − seed ort, puan), bozulma bazında\n")
        P("| k | bozulma | " + " | ".join(f"s{s}" for s in ss) + " | s0 − ort(s1–3) | s0 konumu |")
        P("|---|---|" + "---|" * (len(ss) + 2))
        dev = np.array([[E("tent_cont", s, b) - np.mean([E("tent_cont", t, b) for t in ss]) for b in BOZ] for s in ss])
        for i, b in enumerate(BOZ):
            s0 = None; kon = "—"
            if ("tent_cont", 0) in D:
                vals = [E("tent_cont", s, b) for s in ss]
                s0v = E("tent_cont", 0, b); s0 = s0v - np.mean(vals)
                kon = "aralık içi" if min(vals) <= s0v <= max(vals) else ("altında" if s0v < min(vals) else "üstünde")
            P(f"| {i} | {KISA[b]} | " + " | ".join(f(x) for x in dev[:, i]) + f" | {f(s0)} | {kon} |")
        cum = np.cumsum(dev, axis=1) / np.arange(1, 16)
        P("\nKümülatif ort sapma (k=0..14) son değer:", {f"s{s}": f(cum[j, -1]) for j, s in enumerate(ss)})
        # seed sıralamasının bozulmalar arası tutarlılığı (Kendall W)
        rk = np.array([stats.rankdata(dev[:, i]) for i in range(15)])  # 15 x nseed
        R = rk.sum(0); m_, n_ = 15, len(ss)
        W = 12 * ((R - R.mean()) ** 2).sum() / (m_ ** 2 * (n_ ** 3 - n_))
        chi = m_ * (n_ - 1) * W; pW = 1 - stats.chi2.cdf(chi, n_ - 1)
        P(f"Kendall W (seed sıralamasının 15 bozulmada tutarlılığı) = {f(W,3)}, χ² p = {f(pW,3)}")
        yaz("tent_cont", "continual", "-", "hepsi", "hepsi", "kendall_W_seed_sirasi", W, 15)
        yaz("tent_cont", "continual", "-", "hepsi", "hepsi", "kendall_W_p", pW, 15)
        for y_ in ["tent", "norm"]:
            if y_ in yontemler:
                d2 = np.array([[E(y_, s, b) - np.mean([E(y_, t, b) for t in seedler(y_)]) for b in BOZ] for s in seedler(y_)])
                rk2 = np.array([stats.rankdata(d2[:, i]) for i in range(15)]); R2 = rk2.sum(0)
                W2 = 12 * ((R2 - R2.mean()) ** 2).sum() / (m_ ** 2 * (n_ ** 3 - n_))
                P(f"Kendall W ({y_}, kontrol) = {f(W2,3)}, χ² p = {f(1 - stats.chi2.cdf(m_ * (n_ - 1) * W2, n_ - 1),3)}")
                yaz(y_, prot[y_], "-", "hepsi", "hepsi", "kendall_W_seed_sirasi", W2, 15)
        # ortalama düzeyinde s0 konumu
        P("\n### 3c. Resmî sıra (s0) ortalamasının permütasyon dağılımına göre konumu (val_mean_err)\n")
        for y_ in ["norm", "tent", "tent_cont"]:
            if y_ in yontemler and (y_, 0) in D:
                v = [np.mean([E(y_, s, b) for b in BOZ]) for s in seedler(y_)]
                s0 = np.mean([E(y_, 0, b) for b in BOZ])
                m, sdv = ms(v)
                P(f"- {y_}: s1–3 = {' / '.join(f(x) for x in v)} (ort {f(m)} ± {f(sdv)}); s0 = {f(s0)}; "
                  f"z = {f((s0 - m) / sdv if sdv > 0 else float('nan'))}")
                yaz(y_, prot[y_], 0, "hepsi", "hepsi", "val_err", s0, 30000)
        # çöküş imzası: tepe sınıf payı, entropi
        P("\n### 3d. Çöküş imzası adayları (val): tahminlerde en sık sınıfın payı (%) ve ort entropi\n")
        sl = ss + ([0] if ("tent_cont", 0) in D else [])
        P("| k | bozulma | " + " | ".join(f"tepe% tc s{s}" for s in sl) + " | tepe% tent ort | " +
          " | ".join(f"ent tc s{s}" for s in sl) + " | ent tent ort | err tc s" + "/s".join(str(s) for s in sl) + " |")
        P("|---|---|" + "---|" * (2 * len(sl) + 3))
        for i, b in enumerate(BOZ):
            tp = [np.bincount(D[("tent_cont", s)]["pred"][b], minlength=10).max() / 20 for s in sl]
            tt = np.mean([np.bincount(D[("tent", s)]["pred"][b], minlength=10).max() / 20 for s in seedler("tent")])
            en = [D[("tent_cont", s)]["ent"][b].mean() for s in sl]
            et = np.mean([D[("tent", s)]["ent"][b].mean() for s in seedler("tent")])
            P(f"| {i} | {KISA[b]} | " + " | ".join(f(x, 1) for x in tp) + f" | {f(tt,1)} | " +
              " | ".join(f(x, 3) for x in en) + f" | {f(et,3)} | " + "/".join(f(E("tent_cont", s, b), 1) for s in sl) + " |")

    # 3e. bozulma içi konum bin'leri
        # özet: tepe sınıf payının akışla seyri ve seed sapmasıyla ilişkisi
        P("")
        for y_ in ["tent", "tent_cont", "norm"]:
            if y_ not in yontemler:
                continue
            tp = np.array([[np.bincount(D[(y_, s)]["pred"][b], minlength=10).max() / 20 for b in BOZ] for s in seedler(y_)])
            tc = [[SINIF[np.bincount(D[(y_, s)]["pred"][b], minlength=10).argmax()] for b in BOZ] for s in seedler(y_)]
            rho = stats.spearmanr(np.arange(15), tp.mean(0))[0]
            from collections import Counter
            cc = Counter(c for row in tc for c in row[7:])
            P(f"- {y_}: tepe sınıf payı ort k0–6 = {f(tp[:, :7].mean(),1)}%, k7–14 = {f(tp[:, 7:].mean(),1)}% "
              f"(dengeli val: 10%); ρ(tepe payı, k) = {f(rho)}; k7–14'te tepe sınıf sayımı: {dict(cc)}")
            yaz(y_, prot[y_], "ort", "hepsi", "hepsi", "spearman_tepe_payi_vs_k", rho, 15)
            yaz(y_, prot[y_], "ort", "hepsi", "hepsi", "tepe_payi_k7_14", tp[:, 7:].mean(), None)
        ss = seedler("tent_cont")
        tp = np.array([[np.bincount(D[("tent_cont", s)]["pred"][b], minlength=10).max() / 20 for b in BOZ] for s in ss])
        er = np.array([[E("tent_cont", s, b) for b in BOZ] for s in ss])
        dtp = (tp - tp.mean(0)).ravel(); der = (er - er.mean(0)).ravel()
        r_, p_ = stats.spearmanr(dtp, der)
        P(f"- tent_cont seed sapmaları: Spearman(tepe payı sapması, hata sapması) = {f(r_)} (p = {f(p_,3)}, n={len(dtp)}); "
          f"seed başına ort tepe payı k7–14: " + ", ".join(f"s{s}={f(tp[j, 7:].mean(),1)}%" for j, s in enumerate(ss)))
        yaz("tent_cont", "continual", "-", "hepsi", "hepsi", "spearman_tepe_sapma_vs_hata_sapma", r_, len(dtp))
        en = np.array([[D[("tent_cont", s)]["ent"][b].mean() for b in BOZ] for s in ss])
        r2, p2 = stats.spearmanr((en - en.mean(0)).ravel(), der)
        P(f"- tent_cont seed sapmaları: Spearman(ort entropi sapması, hata sapması) = {f(r2)} (p = {f(p2,3)})")
        yaz("tent_cont", "continual", "-", "hepsi", "hepsi", "spearman_ent_sapma_vs_hata_sapma", r2, len(dtp))

    P(f"\n### 3e. Bozulma içi akış konumu ({NBIN} bin × ~200 val örneği × 15 bozulma), hata % (seed ort)\n")
    P("| yöntem | " + " | ".join(f"b{k}" for k in range(NBIN)) + " | eğim (puan/bin) ort ± sd | eğim>0 seed | b0−b9 |")
    P("|---|" + "---|" * (NBIN + 3))
    binv = {}
    for y_ in yontemler:
        per = []
        for s in seedler(y_):
            row = []
            for k in range(NBIN):
                ok = n = 0
                for b in BOZ:
                    m = np.minimum(D[(y_, s)]["sira"][b] * NBIN // 10000, NBIN - 1) == k
                    ok += D[(y_, s)]["dogru"][b][m].sum(); n += m.sum()
                row.append(100 * (1 - ok / n))
            per.append(row)
        per = np.array(per); binv[y_] = per
        sl_ = [np.polyfit(np.arange(NBIN), r_, 1)[0] for r_ in per]
        mm = per.mean(0)
        for k in range(NBIN):
            yaz(y_, prot[y_], "ort", "hepsi", "hepsi", f"konum_bin{k}_err", mm[k], None)
        yaz(y_, prot[y_], "ort", "hepsi", "hepsi", "konum_egim_puan_per_bin", ms(sl_)[0], len(sl_))
        yaz(y_, prot[y_], "std", "hepsi", "hepsi", "konum_egim_puan_per_bin", ms(sl_)[1], len(sl_))
        P(f"| {y_} | " + " | ".join(f(x, 1) for x in mm) + f" | {f(ms(sl_)[0],3)} ± {f(ms(sl_)[1],3)} | "
          f"{sum(x > 0 for x in sl_)}/{len(sl_)} | {f(mm[0]-mm[-1])} |")
    if "tent_cont" in binv and "tent" in binv:
        dd = binv["tent_cont"] - binv["tent"]
        sl_ = [np.polyfit(np.arange(NBIN), r_, 1)[0] for r_ in dd]
        P(f"| tent_cont−tent | " + " | ".join(f(x, 2) for x in dd.mean(0)) +
          f" | {f(ms(sl_)[0],3)} ± {f(ms(sl_)[1],3)} | {sum(x > 0 for x in sl_)}/{len(sl_)} | {f(dd.mean(0)[0]-dd.mean(0)[-1])} |")
        for k in range(NBIN):
            yaz("fark:tent_cont-tent", "-", "ort", "hepsi", "hepsi", f"konum_bin{k}_err_fark", dd.mean(0)[k], None)
        yaz("fark:tent_cont-tent", "-", "ort", "hepsi", "hepsi", "konum_egim_puan_per_bin", ms(sl_)[0], len(sl_))
        # bozulma bazında tent_cont−tent ilk vs son 2 bin
        P("\ntent_cont − tent, bozulma bazında ilk 2 bin (b0–1) vs son 2 bin (b8–9) farkı (seed ort, puan):\n")
        P("| k | bozulma | Δ b0–1 | Δ b8–9 | tc eğim (puan/bin) |"); P("|---|---|---|---|---|")
        for i, b in enumerate(BOZ):
            def be(y_, s, lo, hi):
                bn = np.minimum(D[(y_, s)]["sira"][b] * NBIN // 10000, NBIN - 1)
                m = (bn >= lo) & (bn <= hi)
                return 100 * (1 - D[(y_, s)]["dogru"][b][m].mean())
            ss = seedler("tent_cont")
            d01 = np.mean([be("tent_cont", s, 0, 1) - be("tent", s, 0, 1) for s in ss])
            d89 = np.mean([be("tent_cont", s, 8, 9) - be("tent", s, 8, 9) for s in ss])
            eg = np.mean([np.polyfit(np.arange(NBIN), [be("tent_cont", s, k, k) for k in range(NBIN)], 1)[0] for s in ss])
            yaz("fark:tent_cont-tent", "-", "ort", b, GRUP_OF[b], "fark_bin0_1", d01, None)
            yaz("fark:tent_cont-tent", "-", "ort", b, GRUP_OF[b], "fark_bin8_9", d89, None)
            yaz("tent_cont", "continual", "ort", b, GRUP_OF[b], "konum_egim_puan_per_bin", eg, len(ss))
            P(f"| {i} | {KISA[b]} | {f(d01)} | {f(d89)} | {f(eg,3)} |")

    # ---------------- 4. denetimsiz sinyaller ----------------
    P("\n## 4. Denetimsiz sinyaller (bozulma düzeyi, n=15, seed ort)\n")
    def vek(y_, ad):
        return np.array([np.mean([D[(y_, s)][ad][b].mean() for s in seedler(y_)]) for b in BOZ])
    errv = {y_: np.array([np.mean([E(y_, s, b) for s in seedler(y_)]) for b in BOZ]) for y_ in yontemler}
    P("| yöntem | ent ort (15 boz. ort) | maxp ort | Spearman(ent, err) | Pearson(ent, err) | Spearman(maxp, err) | Pearson(maxp, err) |")
    P("|---|---|---|---|---|---|---|")
    for y_ in yontemler:
        ev, mv = vek(y_, "ent"), vek(y_, "maxp")
        s1, p1 = stats.spearmanr(ev, errv[y_]); q1, pq1 = stats.pearsonr(ev, errv[y_])
        s2, p2 = stats.spearmanr(mv, errv[y_]); q2, pq2 = stats.pearsonr(mv, errv[y_])
        for b, e_, m_ in zip(BOZ, ev, mv):
            yaz(y_, prot[y_], "ort", b, GRUP_OF[b], "ent_ort", e_, 2000)
            yaz(y_, prot[y_], "ort", b, GRUP_OF[b], "maxp_ort", m_, 2000)
        yaz(y_, prot[y_], "ort", "hepsi", "hepsi", "spearman_ent_err", s1, 15)
        yaz(y_, prot[y_], "ort", "hepsi", "hepsi", "spearman_maxp_err", s2, 15)
        P(f"| {y_} | {f(ev.mean(),3)} | {f(mv.mean(),3)} | {f(s1)} (p={f(p1,3)}) | {f(q1)} (p={f(pq1,3)}) | "
          f"{f(s2)} (p={f(p2,3)}) | {f(q2)} (p={f(pq2,3)}) |")
    P("\nKazanan farkını öngörme (Δ = norm − tent_x; Δ>0 → Tent kazanır):\n")
    P("| hedef Δ | sinyal | Spearman ρ (p) | Pearson r (p) |"); P("|---|---|---|---|")
    hedefler = []
    if "norm" in yontemler and "tent" in yontemler:
        hedefler.append(("norm−tent (reset)", errv["norm"] - errv["tent"]))
    if "norm" in yontemler and "tent_cont" in yontemler:
        hedefler.append(("norm−tent_cont (continual)", errv["norm"] - errv["tent_cont"]))
    sinyaller = []
    for y_ in ["source", "norm", "tent", "tent_cont"]:
        if y_ in yontemler:
            sinyaller.append((f"ent[{y_}]", vek(y_, "ent")))
            sinyaller.append((f"maxp[{y_}]", vek(y_, "maxp")))
    if "norm" in yontemler and "source" in yontemler:
        sinyaller.append(("ent[source]−ent[norm]", vek("source", "ent") - vek("norm", "ent")))
    for hn, hv in hedefler:
        for sn, sv in sinyaller:
            s1, p1 = stats.spearmanr(sv, hv); q1, pq1 = stats.pearsonr(sv, hv)
            yaz(f"sinyal:{hn}", "-", "ort", "hepsi", "hepsi", f"spearman[{sn}]", s1, 15)
            yaz(f"sinyal:{hn}", "-", "ort", "hepsi", "hepsi", f"spearman_p[{sn}]", p1, 15)
            P(f"| {hn} | {sn} | {f(s1)} ({f(p1,3)}) | {f(q1)} ({f(pq1,3)}) |")
    # işaret ayrımı: sinyal, "Tent mi BN mi kazanır" işaretini ayırıyor mu? (n=15, örneklem içi)
    P("\nİşaret ayrımı (Δ>0 = Tent kazanır): AUROC ve örneklem-içi en iyi tek eşik doğruluğu (n=15; İYİMSER, eşik aynı veride seçildi)\n")
    P("| hedef | sinyal | Tent kazanan bozulma sayısı | AUROC | en iyi eşik doğruluğu |"); P("|---|---|---|---|---|")
    for hn, hv in hedefler:
        lab = hv > 0
        if lab.all() or (~lab).all():
            P(f"| {hn} | (tümü aynı işaret: {int(lab.sum())}/15) | {int(lab.sum())} | — | — |")
            continue
        for sn, sv in sinyaller:
            if not sn.startswith("ent"):
                continue
            rk_ = stats.rankdata(sv); n1 = lab.sum(); n0 = (~lab).sum()
            au = (rk_[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
            acc = max(max(((sv > t) == lab).mean(), ((sv <= t) == lab).mean()) for t in np.unique(sv))
            yaz(f"sinyal:{hn}", "-", "ort", "hepsi", "hepsi", f"isaret_auroc[{sn}]", au, 15)
            yaz(f"sinyal:{hn}", "-", "ort", "hepsi", "hepsi", f"isaret_esik_dogruluk_iyimser[{sn}]", 100 * acc, 15)
            P(f"| {hn} | {sn} | {int(n1)} | {f(au,3)} | {f(100*acc,1)}% |")

    P("\nÖrnek düzeyi: doğru vs yanlış tahminlerde ort entropi (val, seed ort, 15 bozulma havuz)\n")
    P("| yöntem | ent doğru | ent yanlış | AUROC(−ent → doğru) | ECE15 havuz ort ± std | ECE15 bozulma-ort ort ± std |")
    P("|---|---|---|---|---|---|")
    for y_ in yontemler:
        ed, ey, au, ec1, ec2 = [], [], [], [], []
        for s in seedler(y_):
            dd_ = np.concatenate([D[(y_, s)]["dogru"][b] for b in BOZ])
            en_ = np.concatenate([D[(y_, s)]["ent"][b] for b in BOZ])
            mp_ = np.concatenate([D[(y_, s)]["maxp"][b] for b in BOZ])
            ed.append(en_[dd_].mean()); ey.append(en_[~dd_].mean())
            rk_ = stats.rankdata(-en_); n1 = dd_.sum(); n0 = (~dd_).sum()
            au.append((rk_[dd_].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
            ec1.append(ece(mp_, dd_)); ec2.append(np.mean([ece(D[(y_, s)]["maxp"][b], D[(y_, s)]["dogru"][b]) for b in BOZ]))
        for nm, v in [("ece15_havuz", ec1), ("ece15_bozulma_ort", ec2), ("auroc_negent_dogru", au)]:
            yaz(y_, prot[y_], "ort", "hepsi", "hepsi", nm, ms(v)[0], len(v))
            yaz(y_, prot[y_], "std", "hepsi", "hepsi", nm, ms(v)[1], len(v))
        P(f"| {y_} | {f(np.mean(ed),3)} | {f(np.mean(ey),3)} | {f(np.mean(au),3)} | {f(ms(ec1)[0])} ± {f(ms(ec1)[1])} | "
          f"{f(ms(ec2)[0])} ± {f(ms(ec2)[1])} |")
    P("\nGrup bazında ECE15 (seed ort, bozulma-ort):\n")
    P("| yöntem | " + " | ".join(GRUPLAR) + " |"); P("|---|" + "---|" * 4)
    for y_ in yontemler:
        r_ = []
        for g, bs in GRUPLAR.items():
            v = np.mean([ece(D[(y_, s)]["maxp"][b], D[(y_, s)]["dogru"][b]) for s in seedler(y_) for b in bs])
            yaz(y_, prot[y_], "ort", "grup", g, "ece15", v, None); r_.append(f(v))
        P(f"| {y_} | " + " | ".join(r_) + " |")

    # ---------------- 5. sınıf / karışıklık ----------------
    P("\n## 5. Sınıf bazında hata (val, 15 bozulma havuz, seed ort, %)\n")
    P("| yöntem | " + " | ".join(SINIF) + " |"); P("|---|" + "---|" * 10)
    for y_ in yontemler:
        cm = sum(D[(y_, s)]["cm"] for s in seedler(y_))
        se = 100 * (1 - np.diag(cm) / cm.sum(1))
        for c in range(10):
            yaz(y_, prot[y_], "ort", "hepsi", "hepsi", f"sinif_err_{c}", se[c], int(cm[c].sum()))
        P(f"| {y_} | " + " | ".join(f(x, 1) for x in se) + " |")
    P("\nEn sık 5 karışıklık (gerçek→tahmin; tüm hataların %'si; seed havuz):\n")
    for y_ in yontemler:
        cm = sum(D[(y_, s)]["cm"] for s in seedler(y_)).astype(float)
        off = cm.copy(); np.fill_diagonal(off, 0); tot = off.sum()
        idx = np.dstack(np.unravel_index(np.argsort(-off.ravel()), off.shape))[0][:5]
        P(f"- {y_}: " + "; ".join(f"{SINIF[i]}→{SINIF[j]} {100*off[i,j]/tot:.1f}%" for i, j in idx))
        for i, j in idx:
            yaz(y_, prot[y_], "havuz", "hepsi", "hepsi", f"karisiklik_{SINIF[i]}>{SINIF[j]}_hata_payi", 100 * off[i, j] / tot, int(tot))
    P("\nGrup bazında en kötü sınıf ve en sık karışıklık (seed havuz):\n")
    P("| yöntem | grup | en kötü sınıf (hata %) | en iyi sınıf (hata %) | en sık karışıklık (hata payı %) |")
    P("|---|---|---|---|---|")
    for y_ in yontemler:
        for g, bs in GRUPLAR.items():
            cm = np.zeros((10, 10))
            for s in seedler(y_):
                for b in bs:
                    np.add.at(cm, (y, D[(y_, s)]["pred"][b]), 1)
            se = 100 * (1 - np.diag(cm) / cm.sum(1))
            off = cm.copy(); np.fill_diagonal(off, 0)
            i, j = np.unravel_index(off.argmax(), off.shape)
            for c in range(10):
                yaz(y_, prot[y_], "ort", "grup", g, f"sinif_err_{c}", se[c], int(cm[c].sum()))
            P(f"| {y_} | {g} | {SINIF[se.argmax()]} ({f(se.max(),1)}) | {SINIF[se.argmin()]} ({f(se.min(),1)}) | "
              f"{SINIF[i]}→{SINIF[j]} ({f(100*off[i,j]/off.sum(),1)}) |")

    # ---------------- 6. süre / bellek ----------------
    P("\n## 6. Süre / bellek (metrics.json; 15 bozulma × 10k akış; RTX 3050 Laptop 4 GB)\n")
    P("| yöntem | egitim_sure_sn ort ± std | sn / 10k görüntü | tepe_bellek_gb | s0 egitim_sure_sn |")
    P("|---|---|---|---|---|")
    for y_ in yontemler:
        t = [D[(y_, s)]["met"]["egitim_sure_sn"] for s in seedler(y_)]
        mb = [D[(y_, s)]["met"]["tepe_bellek_gb"] for s in seedler(y_)]
        s0 = D[(y_, 0)]["met"]["egitim_sure_sn"] if (y_, 0) in D else None
        yaz(y_, prot[y_], "ort", "hepsi", "hepsi", "egitim_sure_sn", ms(t)[0], len(t))
        yaz(y_, prot[y_], "std", "hepsi", "hepsi", "egitim_sure_sn", ms(t)[1], len(t))
        yaz(y_, prot[y_], "ort", "hepsi", "hepsi", "tepe_bellek_gb", ms(mb)[0], len(mb))
        P(f"| {y_} | {f(ms(t)[0],1)} ± {f(ms(t)[1],1)} | {f(ms(t)[0]/15,1)} | {f(ms(mb)[0],3)} (maks {f(max(mb),3)}) | {f(s0,1)} |")

    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["yontem", "protokol", "seed", "bozulma", "grup", "metrik", "deger", "n"])
        w.writerows(ROWS)
    print("\n".join(out))
    print(f"\n[hata_kirilim] {len(ROWS)} satır → {a.csv}")


if __name__ == "__main__":
    main()
