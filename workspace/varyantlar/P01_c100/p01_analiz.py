#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
p01_analiz.py — P01 (CIFAR-100-C pilot): sağlama kapısı (E1, test açılmadan) ve TEK test açılışı.
Ön-kayıt: makale_workspace/surekli-tta-router/onkayit/P01-cifar100c-pilot.md (KESİN, ff3ad36). Bu betik kartı
mekanik olarak uygular; kartta olmayan bir ayar, seçim ya da eşik içermez. Betik koşumlardan ÖNCE yazıldı.

Kullanım (WS kökünden):
  env/.venv/bin/python varyantlar/P01_c100/p01_analiz.py kapi
        → yalnız metrics.json (rep/val) okunur; test_kilitli.json ve split['test'] OKUNMAZ.
          E1 kapısı (kartın E1'inin test-öncesi işletimi; kuyruk/p01-c100.beklenti.json'da önceden yazıldı):
          3 seed ortalaması BN-norm ∈ [33, 38] VE Tent-continual ≥ 45; hem rep_mean_err (tam 10.000'lik akış,
          CoTTA ile kıyaslanabilir) hem val_mean_err için. Ayrıca 10 tam koşumun hepsi rc=0 olmalı.
          Çıktı: sonuclar/P01-kapi.json. Çıkış kodu 0 = geçti, 2 = kapı ihlali (test AÇILMAZ).
  env/.venv/bin/python varyantlar/P01_c100/p01_analiz.py test --kilit-ac
        → kapıyı yeniden sınar; geçerse test kilidini BİR KEZ açar (sonuclar/P01-test.json varsa reddeder),
          gunluk/test-kilidi.log'a zaman damgası + betik SHA-256 yazar, sonuçları sonuclar/P01-test.{json,csv}'ye yazar.

Tanımlar (sabit):
  hata(strateji, seed, bölme) = 15 bozulmanın her birinde bölme indekslerindeki top-1 hatanın (%) ortalaması.
  Source: tek koşum (s1); eval modunda örnek başına deterministik ve akış sırasından bağımsızdır → her seed için aynı değer.
  H05: sec_offline.sec(ent_norm, ent_tc, pred_norm, pred_tc) (değiştirilmeden import edilir), aynı seed'in BN-norm ve
       Tent-continual kayıtlı preds_<b>.npy dosyalarına örnek başına uygulanır.
  Δ_N(s) = e_H05(s) − e_BN(s);  Δ_T(s) = e_H05(s) − e_TC(s)   (test bölmesi; birincil)
  Okuma kuralı: genelleşir = 3/3 seed Δ_N<0 ve 3/3 seed Δ_T<0; kısmi = 3/3 seed'de bu iki koşuldan yalnız biri;
       genelleşmez = diğer.
  E1: 3 seed ortalaması BN-norm test ∈ [33,38] ve Tent-continual test ≥ 45.
  E2: 3/3 seed Δ_N > 0 ve ortalama Δ_N ∈ [+5, +25].
  E3: 3/3 seed Δ_T < 0.
  E4: her seed'de H05'in Tent'i seçme oranı akışın son 5 bozulmasında (resmî sıradaki 11.–15.: brightness,
      contrast, elastic_transform, pixelate, jpeg_compression), test bölmesinde HAVUZLANMIŞ olarak > %90
      (birincil işletim). Ek bilgi: son 5 bozulmanın her birinde ayrı ayrı > %90 mı.
  Uyuşmazlık oranı: pred_norm ≠ pred_tc olan örneklerin oranı.
"""
import csv
import glob
import hashlib
import json
import os
import sys
from datetime import datetime

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = lambda *p: os.path.join(WS, *p)  # noqa: E731
sys.path.insert(0, R("varyantlar", "H05_ornek_minent"))
from sec_offline import sec  # noqa: E402  (H05 kuralı, değiştirilmeden)

C = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
     "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
SON5 = C[10:15]
SEEDLER = (1, 2, 3)
KUYRUK = "p01-c100"
VARYANT = {"source": "c100_source", "norm": "c100_norm", "tent_cont": "c100_tent_cont", "tent_reset": "c100_tent_reset"}
BN_ARALIK = (33.0, 38.0)
TC_ALT = 45.0
E2_ARALIK = (5.0, 25.0)
E4_ESIK = 90.0


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def kosumlar():
    out = {k: {} for k in VARYANT}
    ters = {v: k for k, v in VARYANT.items()}
    for d in sorted(glob.glob(R("runs", "2026*"))):
        if not os.path.exists(d + "/.done") or os.path.exists(d + "/GECERSIZ.md"):
            continue
        c = json.load(open(d + "/config.json"))
        if c.get("kuyruk") != KUYRUK or int(c.get("asama", 3)) != 3 or c.get("varyant") not in ters:
            continue
        dn = json.load(open(d + "/.done"))
        k = ters[c["varyant"]]
        s = int(c["seed"])
        assert s not in out[k], f"aynı (strateji, seed) için birden fazla tam koşum: {k} s{s}"
        out[k][s] = {"dir": d, "rc": dn.get("rc")}
    return out


def kapi():
    K = kosumlar()
    beklenen = {"source": (1,), "norm": SEEDLER, "tent_cont": SEEDLER, "tent_reset": SEEDLER}
    eksik = [f"{k}/s{s}" for k, ss in beklenen.items() for s in ss if s not in K[k] or K[k][s]["rc"] != 0]
    r = {"zaman": datetime.now().astimezone().isoformat(timespec="seconds"), "eksik_veya_rc_hatali": eksik,
         "kosumlar": {k: {s: os.path.basename(v["dir"]) for s, v in ss.items()} for k, ss in K.items()}}
    if eksik:
        r["gecti"] = False
        return r
    m = {k: {s: json.load(open(K[k][s]["dir"] + "/metrics.json")) for s in K[k]} for k in K}
    for k in m:
        for s, mm in m[k].items():
            assert not any(x.lower().startswith("test") for x in mm), "metrics.json'da test anahtarı"
            assert mm["n_bozulma"] == 15 and mm["n_ornek"] == 10000 and mm["batch"] == 200
    tablo = {}
    for k in m:
        for olc in ("rep_mean_err", "val_mean_err"):
            v = [m[k][s][olc] for s in sorted(m[k])]
            tablo.setdefault(k, {})[olc] = {"seed": {s: m[k][s][olc] for s in sorted(m[k])}, "ort": float(np.mean(v))}
    kosul = {}
    for olc in ("rep_mean_err", "val_mean_err"):
        bn, tc = tablo["norm"][olc]["ort"], tablo["tent_cont"][olc]["ort"]
        kosul[f"BN_{olc}_in_[33,38]"] = BN_ARALIK[0] <= bn <= BN_ARALIK[1]
        kosul[f"TC_{olc}_>=45"] = tc >= TC_ALT
    r.update({"tablo": tablo, "kosullar": kosul, "gecti": all(kosul.values()),
              "protokol": {k: {s: {x: m[k][s][x] for x in ("protokol", "yontem", "ckpt_seg", "n_reset", "model_sha256",
                                                           "tepe_bellek_gb", "egitim_sure_sn", "toplam_sure_sn")}
                               for s in m[k]} for k in m}})
    return r


def main():
    mod = sys.argv[1]
    assert mod in ("kapi", "test")
    k = kapi()
    json.dump(k, open(R("sonuclar", "P01-kapi.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({x: k[x] for x in ("gecti", "eksik_veya_rc_hatali", "kosullar") if x in k}, ensure_ascii=False, indent=1))
    if mod == "kapi" or not k["gecti"]:
        return 0 if k["gecti"] else 2

    # ───────────── TEK TEST AÇILIŞI ─────────────
    out_json = R("sonuclar", "P01-test.json")
    assert "--kilit-ac" in sys.argv and not os.path.exists(out_json), "P01 test kilidi yalnız bir kez açılır"
    betik = os.path.abspath(__file__)
    bsha = sha256(betik)
    zaman = datetime.now().astimezone().isoformat(timespec="seconds")
    with open(R("gunluk", "test-kilidi.log"), "a") as f:
        f.write(f"{zaman} P01 TEST KİLİDİ AÇILIYOR — varyantlar/P01_c100/p01_analiz.py sha256 {bsha}\n")

    K = kosumlar()
    sp = json.load(open(R("data", "splits", "c100c_s5_seed0.json")))
    mask = {}
    for b in ("val", "test"):
        mask[b] = np.zeros(10000, bool); mask[b][sp[b]] = True
    lab = np.load(R("data", "CIFAR-100-C", "labels.npy"))[40000:50000].astype(np.int64)

    def ld(k, s, c):
        return np.load(f"{K[k][s]['dir']}/preds_{c}.npy")

    def err(pred, b):
        return 100.0 * (1.0 - (pred.astype(np.int64) == lab)[mask[b]].mean())

    # bütünlük: preds'ten yeniden hesap vs metrics.json / test_kilitli.json
    butunluk = {"rep": 0.0, "val": 0.0, "test": 0.0}
    for kk in K:
        for s in K[kk]:
            mm = json.load(open(K[kk][s]["dir"] + "/metrics.json"))
            tk = json.load(open(K[kk][s]["dir"] + "/test_kilitli.json"))
            for c in C:
                p = ld(kk, s, c)
                assert (p["sira"] < 10000).all() and np.array_equal(np.sort(p["sira"]), np.arange(10000))
                d_rep = abs(100.0 * (1.0 - (p["pred"].astype(np.int64) == lab).mean()) - mm[f"rep_err_{c}"])
                butunluk["rep"] = max(butunluk["rep"], d_rep)
                butunluk["val"] = max(butunluk["val"], abs(err(p["pred"], "val") - mm[f"val_err_{c}"]))
                butunluk["test"] = max(butunluk["test"], abs(err(p["pred"], "test") - tk[f"test_err_{c}"]))
            ort_d = abs(np.mean([err(ld(kk, s, c)["pred"], "test") for c in C]) - tk["test_mean_err"])
            butunluk["test"] = max(butunluk["test"], ort_d)

    sonuc = {"zaman": zaman, "betik": "varyantlar/P01_c100/p01_analiz.py", "betik_sha256": bsha,
             "onkayit": "makale_workspace/surekli-tta-router/onkayit/P01-cifar100c-pilot.md @ ff3ad36",
             "kosumlar": {kk: {s: os.path.basename(v["dir"]) for s, v in ss.items()} for kk, ss in K.items()},
             "split_sha256": sha256(R("data", "splits", "c100c_s5_seed0.json")),
             "butunluk_max_abs_fark_pp": butunluk, "bolme": {}}
    for b in ("test", "val"):
        S = {}
        src_boz = {c: err(ld("source", 1, c)["pred"], b) for c in C}
        for s in SEEDLER:
            bz = {}
            for c in C:
                n, t, r = ld("norm", s, c), ld("tent_cont", s, c), ld("tent_reset", s, c)
                h = sec(n["ent"], t["ent"], n["pred"], t["pred"])
                secT = (t["ent"] < n["ent"])  # sec() ile aynı koşul (yalnız oran raporu için)
                assert np.array_equal(h, np.where(secT, t["pred"], n["pred"]))
                bz[c] = {"source": src_boz[c], "bn_norm": err(n["pred"], b), "tent_cont": err(t["pred"], b),
                         "tent_reset": err(r["pred"], b), "h05": err(h, b),
                         "h05_tent_secim_orani": 100.0 * secT[mask[b]].mean(),
                         "uyusmazlik_orani": 100.0 * (n["pred"] != t["pred"])[mask[b]].mean(),
                         "_n_secT": int(secT[mask[b]].sum()), "_n": int(mask[b].sum())}
            ort = {x: float(np.mean([bz[c][x] for c in C])) for x in
                   ("source", "bn_norm", "tent_cont", "tent_reset", "h05", "h05_tent_secim_orani", "uyusmazlik_orani")}
            ort["delta_N"] = ort["h05"] - ort["bn_norm"]
            ort["delta_T"] = ort["h05"] - ort["tent_cont"]
            son5_havuz = 100.0 * sum(bz[c]["_n_secT"] for c in SON5) / sum(bz[c]["_n"] for c in SON5)
            ort["h05_tent_secim_son5_havuz"] = son5_havuz
            ort["h05_tent_secim_son5_her_biri_gt90"] = all(bz[c]["h05_tent_secim_orani"] > E4_ESIK for c in SON5)
            S[s] = {"ortalama": ort, "bozulma": {c: {x: v for x, v in d.items() if not x.startswith("_")} for c, d in bz.items()}}
        dN = np.array([S[s]["ortalama"]["delta_N"] for s in SEEDLER])
        dT = np.array([S[s]["ortalama"]["delta_T"] for s in SEEDLER])
        ozet = {}
        for x in ("source", "bn_norm", "tent_cont", "tent_reset", "h05", "delta_N", "delta_T",
                  "h05_tent_secim_orani", "h05_tent_secim_son5_havuz", "uyusmazlik_orani"):
            v = np.array([S[s]["ortalama"][x] for s in SEEDLER])
            ozet[x] = {"ort": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                       "std": float(v.std(ddof=1)), "seed": v.tolist()}
        ozet["isaret"] = {"delta_N_negatif": int((dN < 0).sum()), "delta_N_pozitif": int((dN > 0).sum()),
                          "delta_T_negatif": int((dT < 0).sum()), "delta_T_pozitif": int((dT > 0).sum())}
        boz_ort = {c: {x: float(np.mean([S[s]["bozulma"][c][x] for s in SEEDLER])) for x in S[1]["bozulma"][c]} for c in C}
        for c in C:
            boz_ort[c]["delta_N"] = boz_ort[c]["h05"] - boz_ort[c]["bn_norm"]
            boz_ort[c]["delta_T"] = boz_ort[c]["h05"] - boz_ort[c]["tent_cont"]
        sonuc["bolme"][b] = {"seed": S, "ozet": ozet, "bozulma_seed_ort": boz_ort}

    # ── kartın okuma kuralı ve E1–E4 (yalnız TEST bölmesi; val ek bilgi) ──
    T = sonuc["bolme"]["test"]
    dN = T["ozet"]["delta_N"]["seed"]; dT = T["ozet"]["delta_T"]["seed"]
    kN = all(x < 0 for x in dN); kT = all(x < 0 for x in dT)
    okuma = "genelleşir" if (kN and kT) else ("kısmi" if (kN != kT) else "genelleşmez")
    bn_ort, tc_ort = T["ozet"]["bn_norm"]["ort"], T["ozet"]["tent_cont"]["ort"]
    E = {"E1": {"tuttu": bool(BN_ARALIK[0] <= bn_ort <= BN_ARALIK[1] and tc_ort >= TC_ALT),
                "bn_norm_ort": bn_ort, "tent_cont_ort": tc_ort},
         "E2": {"tuttu": bool(all(x > 0 for x in dN) and E2_ARALIK[0] <= float(np.mean(dN)) <= E2_ARALIK[1]),
                "pozitif_seed": int(sum(x > 0 for x in dN)), "ort": float(np.mean(dN))},
         "E3": {"tuttu": bool(all(x < 0 for x in dT)), "negatif_seed": int(sum(x < 0 for x in dT)), "ort": float(np.mean(dT))},
         "E4": {"tuttu": bool(all(T["seed"][s]["ortalama"]["h05_tent_secim_son5_havuz"] > E4_ESIK for s in SEEDLER)),
                "son5_havuz_seed": [T["seed"][s]["ortalama"]["h05_tent_secim_son5_havuz"] for s in SEEDLER],
                "ek_her_biri_gt90_seed": [T["seed"][s]["ortalama"]["h05_tent_secim_son5_her_biri_gt90"] for s in SEEDLER],
                "son5": SON5}}
    sonuc["okuma_kurali"] = {"sonuc": okuma, "3/3_delta_N_negatif": kN, "3/3_delta_T_negatif": kT,
                             "delta_N_seed": dN, "delta_T_seed": dT}
    sonuc["beklentiler"] = E
    json.dump(sonuc, open(out_json, "w"), ensure_ascii=False, indent=1, default=float)
    with open(R("sonuclar", "P01-test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bolme", "seed", "source", "bn_norm", "tent_cont", "tent_reset", "h05", "delta_N", "delta_T",
                    "h05_tent_secim_orani", "h05_tent_secim_son5_havuz", "uyusmazlik_orani"])
        for b in ("test", "val"):
            for s in SEEDLER:
                o = sonuc["bolme"][b]["seed"][s]["ortalama"]
                w.writerow([b, s] + [f"{o[x]:.4f}" for x in ("source", "bn_norm", "tent_cont", "tent_reset", "h05", "delta_N",
                                                            "delta_T", "h05_tent_secim_orani", "h05_tent_secim_son5_havuz",
                                                            "uyusmazlik_orani")])
    with open(R("gunluk", "test-kilidi.log"), "a") as f:
        f.write(f"{sha256(out_json)}  sonuclar/P01-test.json\n")
    print(json.dumps({"okuma_kurali": sonuc["okuma_kurali"], "beklentiler": E, "butunluk": butunluk},
                     ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
