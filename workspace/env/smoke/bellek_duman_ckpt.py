"""FP32 + gradient checkpointing: protokolü (FP32) koruyarak 4 GB'a sığar mı? Ayrıca
checkpoint'li ve checkpoint'siz FP32 çıktılarının özdeş olduğunu küçük batch'te doğrular."""
import torch, json, sys, time, importlib.util
from torch.utils.checkpoint import checkpoint_sequential
spec = importlib.util.spec_from_file_location("bd", "env/smoke/bellek_duman.py")
src = open("env/smoke/bellek_duman.py").read().split("print(\"cihaz:")[0]
ns = {}; exec(src, ns); WRN, tent_hazirla = ns["WRN"], ns["tent_hazirla"]
import torch.nn.functional as F

def ileri(m, x, seg):
    h = m.conv(x)
    h = checkpoint_sequential(m.blocks, seg, h, use_reentrant=False) if seg else m.blocks(h)
    h = F.relu(m.bn(h)); return m.fc(F.adaptive_avg_pool2d(h, 1).flatten(1))

def adim(m, opt, x, seg):
    out = ileri(m, x, seg); ent = -(out.softmax(1) * out.log_softmax(1)).sum(1).mean()
    opt.zero_grad(); ent.backward(); opt.step(); return out

# 1) Özdeşlik: batch 16, aynı başlangıç, checkpoint'li vs checkpoint'siz, 3 Tent adımı
torch.manual_seed(0); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
base = WRN().cuda(); sd = {k: v.clone() for k, v in base.state_dict().items()}
x = torch.randn(16, 3, 32, 32, device="cuda"); cikti = {}
for seg in (0, 4):
    m = WRN().cuda(); m.load_state_dict(sd); p = tent_hazirla(m)
    opt = torch.optim.Adam(p, lr=1e-3)
    for _ in range(3): o = adim(m, opt, x, seg)
    cikti[seg] = o.detach()
fark = (cikti[0] - cikti[4]).abs().max().item()
print("özdeşlik testi (batch 16, 3 adım) max|fark| =", fark)

# 2) Bellek: batch 200, FP32 + checkpoint
sonuc = {"ozdeslik_max_fark": fark}
for seg in (4, 8):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = WRN().cuda(); p = tent_hazirla(m); opt = torch.optim.Adam(p, lr=1e-3)
    xb = torch.randn(200, 3, 32, 32, device="cuda")
    try:
        t0 = time.time()
        for _ in range(3): adim(m, opt, xb, seg)
        torch.cuda.synchronize()
        r = {"tepe_GB": round(torch.cuda.max_memory_allocated() / 2**30, 3), "adim_sn": round((time.time() - t0) / 3, 3)}
    except torch.cuda.OutOfMemoryError: r = {"OOM": True}
    print(f"batch 200 FP32 checkpoint seg={seg}:", r); sonuc[f"seg{seg}"] = r
    del m, opt, xb
json.dump(sonuc, open(sys.argv[1], "w"), indent=1)
