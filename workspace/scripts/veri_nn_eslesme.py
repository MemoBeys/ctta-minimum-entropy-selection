"""Şiddet-5 bozulmuş görüntü i'nin temiz CIFAR-10 test kümesindeki en yakın komşusu (Pearson) i mi?
Ayrıca saturate'in temiz test ile tam-eşleşmelerinin şiddet kırılımı. Çalıştırma: env/.venv/bin/python scripts/veri_nn_eslesme.py"""
import hashlib, json, os, pickle
import numpy as np, torch
WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C10C = os.path.join(WS, "data", "CIFAR-10-C")
tb = pickle.load(open(os.path.join(WS, "data/cifar10/cifar-10-batches-py/test_batch"), "rb"), encoding="bytes")
te = tb[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
dev = "cuda" if torch.cuda.is_available() else "cpu"
def z(a):
    t = torch.from_numpy(np.ascontiguousarray(a).reshape(len(a), -1)).float().to(dev)
    t = t - t.mean(1, keepdim=True); return t / (t.norm(dim=1, keepdim=True) + 1e-8)
T = z(te)
names = json.load(open(os.path.join(WS, "data/veri_hazirla_ciktisi.json")))
out = {}
for n in names["main15"] + names["extra4"]:
    x = np.load(os.path.join(C10C, n + ".npy"), mmap_mode="r")
    X = z(np.asarray(x[40000:50000]))
    hit = 0
    for i in range(0, 10000, 1000):
        hit += int((( X[i:i+1000] @ T.T).argmax(1).cpu().numpy() == np.arange(i, i+1000)).sum())
    out[n] = {"sev5_nn_top1_is_same_index": hit}
    print(n, hit, flush=True)
teh = {hashlib.sha1(te[i].tobytes()).hexdigest(): i for i in range(10000)}
x = np.load(os.path.join(C10C, "saturate.npy"), mmap_mode="r")
sat = {}
for s in range(1, 6):
    sl = np.asarray(x[(s-1)*10000:s*10000])
    m = [(i, teh.get(hashlib.sha1(sl[i].tobytes()).hexdigest())) for i in range(10000)]
    m = [(i, j) for i, j in m if j is not None]
    sat[s] = {"n_exact_equal_clean": len(m), "same_index": sum(i == j for i, j in m)}
out["saturate_exact_equal_clean_by_severity"] = sat
print(sat)
json.dump(out, open(os.path.join(WS, "data/veri_nn_eslesme_ciktisi.json"), "w"), indent=1)
