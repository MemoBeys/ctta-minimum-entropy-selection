#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rakip_ozdeslik_c100.py — P01: rakip_kos_c100.py'deki ResNeXt gradient-checkpointing sarmalayıcısının Tent
çıktısını DEĞİŞTİRMEDİĞİNİ gerçek RobustBench Hendrycks2020AugMix_ResNeXt ağırlıklarıyla ölçer.
scripts/rakip_ozdeslik.py (WRN) ile aynı tasarım.

Test 1 (ileri eşdeğerlik): eval modunda orijinal forward ile sarmalanmış forward aynı logits'i veriyor mu?
Test 2 (Tent özdeşliği): aynı başlangıç durumu, aynı gerçek CIFAR-100-C gaussian_noise-5 batch'leri;
        resmî cifar10c.setup_tent ile checkpoint'siz vs checkpoint'li (seg, use_reentrant=False) K Tent adımı;
        her adımın çıktısı ve son BN affine parametreleri karşılaştırılır. Küçük batch (checkpoint'siz sığsın).
        İki ayarda: cudnn.deterministic=True/benchmark=False ve koşum ayarı (benchmark=True).
Kullanım: python scripts/rakip_ozdeslik_c100.py --out <json> [--batch 32] [--adim 5] [--seg 3]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rakip_kos_c100 as rk  # noqa: E402


def tent_kos(batchler, seg, cfg):
    base = rk.taban_model(cfg).cuda()
    if seg:
        rk.ckpt_forward_kur_resnext(base, seg)
    model = rk.cifar10c.setup_tent(base)
    model.reset()
    torch.cuda.reset_peak_memory_stats()
    cikti = []
    with torch.no_grad():
        for xb in batchler:
            cikti.append(model(xb).detach().clone())
    bn = torch.cat([p.detach().flatten() for p in rk.tent.collect_params(model.model)[0]])
    tepe = torch.cuda.max_memory_allocated() / 2**30
    del model, base
    torch.cuda.empty_cache()
    return cikti, bn, tepe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--adim", type=int, default=5); p.add_argument("--seg", type=int, default=3)
    a = p.parse_args()
    assert torch.cuda.is_available(), "CUDA YOK"
    cfg = rk.resmi_cfg_c100("tent")
    sonuc = {"cihaz": torch.cuda.get_device_name(0), "batch": a.batch, "adim": a.adim, "seg": a.seg,
             "model": rk.ARCH, "veri": "CIFAR-100-C gaussian_noise şiddet 5, resmî sıra, ilk batch*adim görüntü"}

    x, _ = rk.load_cifar100c(10000, 5, cfg.DATA_DIR, False, ["gaussian_noise"])
    xb = x[:a.batch].cuda()
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    m = rk.taban_model(cfg).cuda().eval()
    with torch.no_grad():
        o1 = m(xb)
        rk.ckpt_forward_kur_resnext(m, a.seg)
        o2 = m(xb)
    sonuc["ileri_esdegerlik_max_fark"] = float((o1 - o2).abs().max())
    del m; torch.cuda.empty_cache()

    batchler = [x[i * a.batch:(i + 1) * a.batch].cuda() for i in range(a.adim)]
    for ad, det in (("deterministik", True), ("kosum_ayari_benchmark", False)):
        torch.backends.cudnn.deterministic = det; torch.backends.cudnn.benchmark = not det
        t0 = time.time()
        c0, bn0, tepe0 = tent_kos(batchler, 0, cfg)
        cs, bns, tepes = tent_kos(batchler, a.seg, cfg)
        r = {"cikti_max_fark_adim": [float((u - v).abs().max()) for u, v in zip(c0, cs)],
             "bn_param_max_fark": float((bn0 - bns).abs().max()),
             "tahmin_ayni_oran": float(torch.cat([(u.argmax(1) == v.argmax(1)).float() for u, v in zip(c0, cs)]).mean()),
             "tepe_gb_ckptsiz": round(tepe0, 3), f"tepe_gb_ckpt{a.seg}": round(tepes, 3),
             "sure_sn": round(time.time() - t0, 1)}
        ilk = rk.taban_model(cfg)
        bn_ilk = torch.cat([p.detach().flatten() for p in rk.tent.collect_params(ilk)[0]]).cuda()
        r["bn_param_degisim_max"] = float((bns - bn_ilk).abs().max())
        sonuc[ad] = r
        print(ad, json.dumps(r), flush=True)
    print("ileri eşdeğerlik max|fark| =", sonuc["ileri_esdegerlik_max_fark"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
