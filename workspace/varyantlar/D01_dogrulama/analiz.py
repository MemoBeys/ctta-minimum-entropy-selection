#!/usr/bin/env python
"""D01 (H05 final doğrulaması) + K5 değerlendirme. Ön-kayıt: hipotezler/D01-H05-dogrulama.md.
Kullanım:  analiz.py val          → yalnız split['val'] (D01 kararı; test etiketi okunmaz)
           analiz.py test --kilit-ac  → K5: test kilidi BİR KEZ açılır; sonuçlar sonuclar/K5-test.json'a yazılır.
Router (H05): örnek başına norm ile tent_cont'tan entropisi düşük olanın tahmini (eşitlikte norm). Parametresiz."""
import json, os, sys, glob, datetime
import numpy as np
from scipy.stats import ttest_rel, wilcoxon
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = lambda *p: os.path.join(WS, *p)
C = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
     "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
mod = sys.argv[1]
assert mod in ("val", "test")
if mod == "test":
    assert "--kilit-ac" in sys.argv and not os.path.exists(R("sonuclar/K5-test.json")), "test kilidi yalnız bir kez açılır"
sp = json.load(open(R("data/splits/c10c_s5_seed0.json")))
mask = np.zeros(10000, bool); mask[sp[mod]] = True
lab = np.load(R("data/CIFAR-10-C/labels.npy"))[40000:50000]
def runs(varyant, kuyruklar):
    out = {}
    for d in sorted(glob.glob(R("runs", "2026*"))):
        if not os.path.exists(d + "/.done") or os.path.exists(d + "/GECERSIZ.md"): continue
        c = json.load(open(d + "/config.json"))
        if c.get("varyant") == varyant and c.get("kuyruk") in kuyruklar and json.load(open(d + "/.done")).get("rc") == 0:
            out[int(c["seed"])] = d
    return out
KQ = ["k3-baseline", "k3-baseline-devam", "d01-h05-dogrulama", "d01b-tent-reset"]
N, T = runs("norm", KQ), runs("tent_cont", KQ)
TR, SR = runs("tent", KQ), runs("source", KQ)
seeds = sorted(set(N) & set(T))
def err(p): return 100 * (1 - (p == lab)[mask].mean())
def ld(d, c): return np.load(f"{d}/preds_{c}.npy")
res = {}
for s in seeds:
    en, et, eh, ep, ea, eb, eo = [], [], [], [], [], [], []
    for k, c in enumerate(C):
        a, b = ld(N[s], c), ld(T[s], c)
        h = np.where(b["ent"] < a["ent"], b["pred"], a["pred"])
        en.append(err(a["pred"])); et.append(err(b["pred"])); eh.append(err(h))
        sec = b["ent"] < a["ent"]; p_sb = sec.mean()                       # A01a: oran-eşleştirilmiş rastgele
        rs = np.random.default_rng([s, k, 2026]).random(10000) < p_sb
        ea.append(err(np.where(rs, b["pred"], a["pred"])))
        eb.append(err(np.where(b["maxp"] > a["maxp"], b["pred"], a["pred"])))  # A01b: maxp
        eo.append(100 * (1 - ((a["pred"] == lab) | (b["pred"] == lab))[mask].mean()))  # örnek-oracle (etiketli alt sınır)
        ep.append(err(b["pred"]) if k < 3 else err(a["pred"]))  # konum-yalnız kontrol (ilk 3 bozulma tent_cont)
    r = {"norm": np.mean(en), "tent_cont": np.mean(et), "H05": np.mean(eh), "konum_yalniz": np.mean(ep),
         "A01a_rastgele": np.mean(ea), "A01b_maxp": np.mean(eb), "ornek_oracle": np.mean(eo),
         "H05_k0_2": (np.sum(eh[:3]) - np.sum(en[:3])) / 15, "H05_k3_14": (np.sum(eh[3:]) - np.sum(en[3:])) / 15,
         "bozulma": {c: [en[i], et[i], eh[i]] for i, c in enumerate(C)}}
    if s in TR: r["tent_reset"] = np.mean([err(ld(TR[s], c)["pred"]) for c in C])
    if s in SR: r["source"] = np.mean([err(ld(SR[s], c)["pred"]) for c in C])
    res[s] = r
def ozet(keys, a, b):
    x = np.array([res[s][a] for s in keys]); y = np.array([res[s][b] for s in keys]); d = x - y
    o = {"n": len(keys), "ort_a": x.mean(), "ort_b": y.mean(), "delta_ort": d.mean(), "delta_std": d.std(ddof=1) if len(d) > 1 else None,
         "delta_seed": d.tolist(), "negatif": int((d < 0).sum())}
    if len(d) >= 3:
        o["t_p"] = float(ttest_rel(x, y).pvalue)
        try: o["wilcoxon_p"] = float(wilcoxon(d).pvalue)
        except ValueError: o["wilcoxon_p"] = None
    return o
yeni = [s for s in seeds if s >= 4]
out = {"mod": mod, "zaman": datetime.datetime.now().isoformat(timespec="seconds"), "seeds": seeds,
       "kosumlar": {"norm": N, "tent_cont": T, "tent_reset": TR, "source": SR},
       "seed_sonuc": {s: {k: v for k, v in res[s].items() if k != "bozulma"} for s in seeds},
       "H05_vs_norm_yeni": ozet(yeni, "H05", "norm") if yeni else None,
       "H05_vs_norm_tum": ozet(seeds, "H05", "norm"), "H05_vs_tent_cont_tum": ozet(seeds, "H05", "tent_cont"),
       "H05_vs_konum_yalniz_tum": ozet(seeds, "H05", "konum_yalniz"),
       "A01a_vs_H05_tum": ozet(seeds, "A01a_rastgele", "H05"), "A01b_vs_H05_tum": ozet(seeds, "A01b_maxp", "H05"),
       "tent_cont_std_tum": float(np.std([res[s]["tent_cont"] for s in seeds], ddof=1)),
       "bozulma_ort": {c: np.mean([res[s]["bozulma"][c] for s in seeds], axis=0).tolist() for c in C}}
if mod == "val" and yeni:
    y = out["H05_vs_norm_yeni"]
    out["D01_karar"] = ("DOĞRULANDI" if y["delta_ort"] <= -0.30 and y["negatif"] == len(yeni) else
                        "DOĞRULANMADI" if y["delta_ort"] > -0.15 or (len(yeni) - y["negatif"]) >= 2 else "KISMEN")

# --- KT01 ters akış (seed 1–3): tent_cont-ters, H05-ters, konum-yalnız-ters (aynı tek açılışta)
TERS = C[::-1]; KTR = runs("KT01_tentcont_ters", ["tur2-KT01"])
ters = {}
for s in sorted(set(KTR) & set(N)):
    et, eh, ep, en = [], [], [], []
    for c in C:
        a, b = ld(N[s], c), ld(KTR[s], c)
        en.append(err(a["pred"])); et.append(err(b["pred"]))
        eh.append(err(np.where(b["ent"] < a["ent"], b["pred"], a["pred"])))
        ep.append(err(b["pred"]) if c in TERS[:3] else err(a["pred"]))
    ters[s] = {"norm": np.mean(en), "tent_cont_ters": np.mean(et), "H05_ters": np.mean(eh), "konum_yalniz_ters": np.mean(ep)}
out["ters_akis"] = {"kosumlar": KTR, "seed_sonuc": ters}
a = out["A01a_vs_H05_tum"]
out["A01a_hukum"] = "entropi sıralaması gerekli" if a["delta_ort"] >= 0.30 and a["negatif"] <= len(seeds) - 6 + 0 and (len(seeds) - a["negatif"]) >= min(6, len(seeds)) else "kazanç seçim oranından geliyor (ya da belirsiz)"
fn = R("sonuclar", "D01-val.json" if mod == "val" else "K5-test.json")
json.dump(out, open(fn, "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: out[k] for k in out if k not in ("kosumlar", "bozulma_ort")}, ensure_ascii=False, indent=1, default=lambda v: round(float(v), 3)))
