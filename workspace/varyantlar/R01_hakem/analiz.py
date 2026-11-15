"""R01 — hakem tur 1 sonrası EK ANALİZ (test kilidi açıldıktan SONRA; YALNIZ VAL; test etiketi okunmaz).
B2: H05 kuralı reset protokolünde (BN-norm ↔ Tent-reset), seed 1–7.  B9: seed-eşli bozulma-oracle (seed 1–7) ve H05'in ona uzaklığı.
M2: RDumb periyodu T=1000 adım; akış 15×10000/200 = 750 adım → hiç tetiklenmez (aritmetik)."""
import json, os, glob, numpy as np
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = lambda *p: os.path.join(WS, *p)
C = ["gaussian_noise","shot_noise","impulse_noise","defocus_blur","glass_blur","motion_blur","zoom_blur","snow","frost","fog","brightness","contrast","elastic_transform","pixelate","jpeg_compression"]
sp = json.load(open(R("data/splits/c10c_s5_seed0.json"))); vm = np.zeros(10000, bool); vm[sp["val"]] = True
lab = np.load(R("data/CIFAR-10-C/labels.npy"))[40000:50000]
def runs(v, kq):
    o = {}
    for d in sorted(glob.glob(R("runs","2026*"))):
        if not os.path.exists(d+"/.done") or os.path.exists(d+"/GECERSIZ.md"): continue
        c = json.load(open(d+"/config.json"))
        if c.get("varyant")==v and c.get("kuyruk") in kq: o[int(c["seed"])] = d
    return o
KQ = ["k3-baseline","k3-baseline-devam","d01-h05-dogrulama","d01b-tent-reset"]
N, T, TR = runs("norm",KQ), runs("tent_cont",KQ), runs("tent",KQ)
err = lambda p: 100*(1-(p==lab)[vm].mean()); ld = lambda d,c: np.load(f"{d}/preds_{c}.npy")
out = {"not": "test kilidi açıldıktan sonra eklenen, yalnız-val analiz (hakem tur 1)", "B2": {}, "B9": {}}
for s in sorted(set(N)&set(TR)):
    en=[];er=[];eh=[]
    for c in C:
        a,b = ld(N[s],c), ld(TR[s],c)
        en.append(err(a["pred"])); er.append(err(b["pred"])); eh.append(err(np.where(b["ent"]<a["ent"],b["pred"],a["pred"])))
    out["B2"][s] = {"norm":np.mean(en),"tent_reset":np.mean(er),"H05_reset":np.mean(eh)}
for s in sorted(set(N)&set(T)):
    en=[];et=[];eh=[]
    for c in C:
        a,b = ld(N[s],c), ld(T[s],c)
        en.append(err(a["pred"])); et.append(err(b["pred"])); eh.append(err(np.where(b["ent"]<a["ent"],b["pred"],a["pred"])))
    orc = np.minimum(en,et).mean()  # seed-içi bozulma-oracle (iyimser: seçim aynı seed'in etiketleriyle)
    out["B9"][s] = {"H05":np.mean(eh),"oracle_seed_ici":float(orc),"H05_eksi_oracle":float(np.mean(eh)-orc)}
d = {k:[v[k] for v in out["B2"].values()] for k in ["norm","tent_reset","H05_reset"]}
out["B2_ozet"] = {k:(float(np.mean(x)),float(np.std(x,ddof=1))) for k,x in d.items()}
out["B2_ozet"]["H05_reset_eksi_tent_reset"] = float(np.mean(np.array(d["H05_reset"])-np.array(d["tent_reset"])))
out["B2_ozet"]["H05_reset_daha_iyi_seed"] = int((np.array(d["H05_reset"])<np.array(d["tent_reset"])).sum())
out["B9_ozet"] = {"min_H05_eksi_oracle": min(v["H05_eksi_oracle"] for v in out["B9"].values()),
                  "kirmizi_bayrak(H05 < oracle-0.3)": any(v["H05_eksi_oracle"] < -0.3 for v in out["B9"].values())}
out["M2"] = {"akis_adim": 15*10000//200, "rdumb_T": 1000, "reset_tetiklenir": 15*10000//200 >= 1000}
json.dump(out, open(R("sonuclar/R01-hakem-val.json"),"w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k:out[k] for k in ["B2_ozet","B9_ozet","M2"]}, ensure_ascii=False, indent=1, default=float))
for s,v in out["B9"].items(): print(s, {k:round(x,2) for k,x in v.items()})
