"""K1 bellek duman testi: Tent yükü (WRN-28-10, BN-only grad, batch 200) 4 GB'a sığıyor mu?
Mimari robustbench Standard (WRN-28-10) ile aynı; ağırlık rastgele (bellek için fark etmez)."""
import torch, torch.nn as nn, torch.nn.functional as F, time, json, sys

class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.bn1, s.c1 = nn.BatchNorm2d(i), nn.Conv2d(i, o, 3, st, 1, bias=False)
        s.bn2, s.c2 = nn.BatchNorm2d(o), nn.Conv2d(o, o, 3, 1, 1, bias=False)
        s.sc = None if (i == o and st == 1) else nn.Conv2d(i, o, 1, st, 0, bias=False)
    def forward(s, x):
        o = F.relu(s.bn1(x)); y = s.c1(o); y = s.c2(F.relu(s.bn2(y)))
        return y + (x if s.sc is None else s.sc(o))

class WRN(nn.Module):
    def __init__(s, d=28, k=10, n_cls=10):
        super().__init__(); n = (d - 4) // 6; w = [16, 16*k, 32*k, 64*k]
        s.conv = nn.Conv2d(3, w[0], 3, 1, 1, bias=False); L = []
        for g, st in zip(range(3), [1, 2, 2]):
            L += [Block(w[g] if j == 0 else w[g+1], w[g+1], st if j == 0 else 1) for j in range(n)]
        s.blocks = nn.Sequential(*L); s.bn = nn.BatchNorm2d(w[3]); s.fc = nn.Linear(w[3], n_cls)
    def forward(s, x):
        x = F.relu(s.bn(s.blocks(s.conv(x))))
        return s.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))

def tent_hazirla(m):
    m.train(); m.requires_grad_(False)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.requires_grad_(True); mod.track_running_stats = False
            mod.running_mean = mod.running_var = None
    return [p for p in m.parameters() if p.requires_grad]

def olc(bs, amp):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = WRN().cuda(); params = tent_hazirla(m)
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999))
    x = torch.randn(bs, 3, 32, 32, device="cuda")
    t0 = time.time()
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = m(x); ent = -(out.softmax(1) * out.log_softmax(1)).sum(1).mean()
        opt.zero_grad(); ent.backward(); opt.step()
    torch.cuda.synchronize()
    r = {"batch": bs, "amp": amp, "tepe_GB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
         "adim_sn": round((time.time() - t0) / 3, 3)}
    del m, opt, x; return r

print("cihaz:", torch.cuda.get_device_name(0), "| toplam GB:",
      round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
sonuc = []
for amp in (False, True):
    try: r = olc(200, amp)
    except torch.cuda.OutOfMemoryError as e: r = {"batch": 200, "amp": amp, "OOM": True}
    print(r); sonuc.append(r)
json.dump(sonuc, open(sys.argv[1], "w"), indent=1)
