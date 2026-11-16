#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rakip_kos_c100.py — P01 (CIFAR-100-C pilot) için Tent METRİK KÖPRÜSÜ.

Ön-kayıt: makale_workspace/surekli-tta-router/onkayit/P01-cifar100c-pilot.md (KESİN, ff3ad36).
scripts/rakip_kos.py'nin (CIFAR-10-C) CIFAR-100-C eşleniğidir; rakip_kos.py DEĞİŞTİRİLMEDİ, yalnız
import edilir (akis_sirasi = aynı permütasyon fonksiyonu, atomik_json, GRUPLAR, commit pinleri).
Resmî Tent koduna (rakip/tent@e9e926a) DOKUNMAZ: conf / cifar10c.setup_{source,norm,tent} / tent / norm aynen.

CIFAR-10 köprüsünden farklar (yalnız bunlar):
  - Veri: robustbench.data.load_cifar100c (WS/data/CIFAR-100-C), şiddet 5, 10.000 görüntü.
  - Model: RobustBench Hendrycks2020AugMix_ResNeXt (cifar100, corruptions); cfg override
    MODEL.ARCH / CORRUPTION.DATASET (CoTTA cfgs/cifar100/tent.yaml ile aynı ayar).
    Hiperparametreler resmî cfgs/<yontem>.yaml'dan, assert edilir (Adam, 1e-3, 0.9, wd 0, 1 adım, batch 200).
  - Gradient checkpointing sarmalayıcısı ResNeXt için (yalnız tent; --ckpt-seg; 0 = kapalı):
    Hendrycks2020AugMixResNeXtNet.forward'un birebir eşdeğeri; 9 ResNeXtBottleneck checkpoint_sequential
    (use_reentrant=False) ile. Özdeşlik: scripts/rakip_ozdeslik_c100.py.
  - Split: data/splits/c100c_s5_seed0.json (val 2000 / test 8000, sınıf başına 20/80).
  - --bn-log ve --bozulma-sirasi yok (kartta yok).

Çıktılar ({RUN_DIR} = --out'un klasörü), rakip_kos.py ile aynı şema:
  metrics.json      rep_mean_err, val_mean_err, rep_err_<b>, val_err_<b>, süre, cihaz, tepe bellek, ... TEST anahtarı YOK.
  test_kilitli.json test indekslerinin hatası (P01 test açılışına kadar okunmaz).
  preds_<b>.npy     yapılandırılmış dizi, ORİJİNAL indeks sırasında (10.000): pred u1 (0..99), maxp f2, ent f2, sira u2.
  progress.json     {"adim","loss","bozulma","val_mean_err_kismi","gecen_sn"}.
"""
import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint_sequential

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rakip_kos as rk  # noqa: E402  (değiştirilmez; resmî modülleri sys.path'e o ekler)
from rakip_kos import conf, cifar10c, tent, atomik_json, akis_sirasi, GRUPLAR, TENT_COMMIT, RB_COMMIT  # noqa: E402
from robustbench.data import load_cifar100c  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402

WS = rk.WS
TENT_DIR = rk.TENT_DIR
MODEL_DIR = rk.MODEL_DIR
DATA_DIR = rk.DATA_DIR
SPLIT = WS / "data" / "splits" / "c100c_s5_seed0.json"
ARCH = "Hendrycks2020AugMix_ResNeXt"
DATASET = "cifar100"
NSINIF = 100
MODEL_SHA256 = "ce86bde2485fbc74ae90186bcb73d294af6c6fe587205b700eb1b4a20e783d78"


def resmi_cfg_c100(yontem: str):
    """conf.py varsayılanları + cfgs/<yontem>.yaml (resmî); yol, şiddet, batch, model ve veri seti override."""
    cfg = conf.cfg
    cfg.defrost()
    conf.reset_cfg()
    conf.merge_from_file(str(TENT_DIR / "cfgs" / f"{yontem}.yaml"))
    cfg.merge_from_list(["CORRUPTION.SEVERITY", [5], "TEST.BATCH_SIZE", 200,
                         "DATA_DIR", str(DATA_DIR), "CKPT_DIR", str(MODEL_DIR),
                         "MODEL.ARCH", ARCH, "CORRUPTION.DATASET", DATASET])
    cfg.freeze()
    assert cfg.MODEL.ADAPTATION == yontem and cfg.MODEL.ARCH == ARCH and cfg.CORRUPTION.DATASET == DATASET
    assert cfg.TEST.BATCH_SIZE == 200 and list(cfg.CORRUPTION.SEVERITY) == [5]
    assert cfg.CORRUPTION.NUM_EX == 10000 and cfg.MODEL.EPISODIC is False
    if yontem == "tent":
        assert (cfg.OPTIM.METHOD, cfg.OPTIM.LR, cfg.OPTIM.BETA, cfg.OPTIM.WD, cfg.OPTIM.STEPS) == \
            ("Adam", 1e-3, 0.9, 0.0, 1), "tent.yaml hiperparametreleri beklenenden farklı"
    return cfg


def ckpt_forward_kur_resnext(base_model, seg: int):
    """Hendrycks2020AugMixResNeXtNet.forward (+ CifarResNeXt.forward) birebir eşdeğeri; 9 bottleneck
    checkpoint_sequential ile. Sequential kapanışta tutulur (alt-modül EKLENMEZ → state_dict değişmez)."""
    assert type(base_model).__name__ == "Hendrycks2020AugMixResNeXtNet", type(base_model)
    bloklar = torch.nn.Sequential(*base_model.stage_1, *base_model.stage_2, *base_model.stage_3)
    assert len(bloklar) == 9

    def forward(self, x):
        x = (x - self.mu) / self.sigma
        x = self.conv_1_3x3(x)
        x = torch.nn.functional.relu(self.bn_1(x), inplace=True)
        x = checkpoint_sequential(bloklar, seg, x, use_reentrant=False)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    base_model.forward = types.MethodType(forward, base_model)
    return base_model


def taban_model(cfg):
    return load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions)


def model_kur(yontem: str, ckpt_seg: int):
    cfg = conf.cfg
    base_model = taban_model(cfg).cuda()
    if yontem == "source":
        return cifar10c.setup_source(base_model), base_model
    if yontem == "norm":
        return cifar10c.setup_norm(base_model), base_model
    if ckpt_seg > 0:
        ckpt_forward_kur_resnext(base_model, ckpt_seg)
    return cifar10c.setup_tent(base_model), base_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yontem", choices=["source", "norm", "tent"], required=True)
    p.add_argument("--protokol", choices=["reset", "continual"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True, help="{RUN_DIR}/metrics.json")
    p.add_argument("--bozulmalar", default="hepsi", help="'hepsi' (resmî sıra) | 'ilk:K' | virgüllü liste")
    p.add_argument("--n-ornek", type=int, default=None, help="akışın ilk N görüntüsü (duman)")
    p.add_argument("--ckpt-seg", type=int, default=0, help="tent için checkpoint segment sayısı (0 = kapalı)")
    a = p.parse_args()

    assert torch.cuda.is_available(), "CUDA YOK — GPU işi CPU'da koşturulmaz"
    dev = torch.device("cuda:0")
    cihaz = f"cuda:0 / {torch.cuda.get_device_name(0)}"
    print(f"[rakip_kos_c100] cihaz: {cihaz} | torch {torch.__version__} cuda {torch.version.cuda} "
          f"cudnn {torch.backends.cudnn.version()}", flush=True)
    mp = MODEL_DIR / DATASET / "corruptions" / f"{ARCH}.pt"
    msha = hashlib.sha256(mp.read_bytes()).hexdigest()
    assert msha == MODEL_SHA256, f"model sha256 farklı: {msha}"

    cfg = resmi_cfg_c100(a.yontem)
    np.random.seed(cfg.RNG_SEED); torch.manual_seed(cfg.RNG_SEED)
    import random; random.seed(cfg.RNG_SEED)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK

    resmi_liste = list(cfg.CORRUPTION.TYPE)
    assert len(resmi_liste) == 15
    if a.bozulmalar == "hepsi":
        bozulmalar = resmi_liste
    elif a.bozulmalar.startswith("ilk:"):
        bozulmalar = resmi_liste[:int(a.bozulmalar[4:])]
    else:
        bozulmalar = [b.strip() for b in a.bozulmalar.split(",") if b.strip()]
        assert all(b in resmi_liste for b in bozulmalar), bozulmalar
        bozulmalar = [b for b in resmi_liste if b in bozulmalar]
    n_ornek = a.n_ornek or cfg.CORRUPTION.NUM_EX
    bs = cfg.TEST.BATCH_SIZE
    ckpt_seg = a.ckpt_seg if a.yontem == "tent" else 0

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    val_mask = np.zeros(10000, bool); val_mask[split["val"]] = True
    test_mask = np.zeros(10000, bool); test_mask[split["test"]] = True
    assert val_mask.sum() == 2000 and test_mask.sum() == 8000 and not (val_mask & test_mask).any()

    out = Path(a.out); rd = out.parent; rd.mkdir(parents=True, exist_ok=True)
    prog = rd / "progress.json"

    t_basla = time.time()
    torch.cuda.reset_peak_memory_stats()
    model, base_model = model_kur(a.yontem, ckpt_seg)
    n_param = int(sum(p_.numel() for p_ in base_model.parameters()))
    print(f"[rakip_kos_c100] model={ARCH} ({n_param} param, sha256 {msha[:12]}) yontem={a.yontem} "
          f"protokol={a.protokol} seed={a.seed} bs={bs} n={n_ornek} ckpt_seg={ckpt_seg} bozulmalar={len(bozulmalar)} | "
          f"cfg.OPTIM={dict(cfg.OPTIM)} EPISODIC={cfg.MODEL.EPISODIC} CUDNN.BENCHMARK={cfg.CUDNN.BENCHMARK}", flush=True)

    rep, val, test, sure = {}, {}, {}, {}
    adim, egitim_sure = 0, 0.0
    n_reset = 0
    for bi, bz in enumerate(bozulmalar):
        if a.protokol == "reset" or bi == 0:
            if hasattr(model, "reset"):
                model.reset(); n_reset += 1
        x_all, y_all = load_cifar100c(cfg.CORRUPTION.NUM_EX, 5, cfg.DATA_DIR, False, [bz])
        assert len(x_all) == 10000
        sira = akis_sirasi(a.seed, resmi_liste.index(bz), len(x_all))[:n_ornek]
        idx = torch.from_numpy(np.ascontiguousarray(sira))
        x, y = x_all[idx].to(dev), y_all[idx].to(dev)
        n = x.shape[0]
        pred = np.empty(n, np.uint8); maxp = np.empty(n, np.float32); ent = np.empty(n, np.float32)
        t0 = time.time()
        with torch.no_grad():
            for c in range(int(np.ceil(n / bs))):
                xb = x[c * bs:(c + 1) * bs]
                o = model(xb)
                assert o.shape[1] == NSINIF
                pr = o.softmax(1)
                pred[c * bs:c * bs + len(xb)] = o.max(1)[1].cpu().numpy()
                maxp[c * bs:c * bs + len(xb)] = pr.max(1)[0].float().cpu().numpy()
                e = tent.softmax_entropy(o.detach()).float()
                ent[c * bs:c * bs + len(xb)] = e.cpu().numpy()
                adim += 1
                if adim % 10 == 0:
                    pk = {"adim": adim, "loss": float(e.mean()), "bozulma": bi,
                          "gecen_sn": round(time.time() - t_basla, 1)}
                    if val:
                        pk["val_mean_err_kismi"] = float(np.mean(list(val.values())))
                    atomik_json(prog, pk)
        torch.cuda.synchronize()
        sure[bz] = time.time() - t0; egitim_sure += sure[bz]
        y_np = y.cpu().numpy()
        dogru = (pred == y_np)
        orj = np.asarray(sira)
        ok_orj = np.zeros(10000, bool); gor = np.zeros(10000, bool)
        ok_orj[orj] = dogru; gor[orj] = True
        rep[bz] = 100.0 * (1.0 - dogru.mean())
        vm, tm = gor & val_mask, gor & test_mask
        val[bz] = 100.0 * (1.0 - ok_orj[vm].mean())
        test[bz] = 100.0 * (1.0 - ok_orj[tm].mean())
        rec = np.zeros(10000, dtype=[("pred", "u1"), ("maxp", "f2"), ("ent", "f2"), ("sira", "u2")])
        rec["pred"][orj] = pred; rec["maxp"][orj] = maxp.astype(np.float16)
        rec["ent"][orj] = ent.astype(np.float16); rec["sira"][orj] = np.arange(n, dtype=np.uint16)
        if n < 10000:
            rec["sira"][~gor] = np.iinfo(np.uint16).max
        np.save(rd / f"preds_{bz}.npy", rec)
        print(f"error % [{bz}5]: {rep[bz]:.2f}% (val {val[bz]:.2f}%, n={n}, {sure[bz]:.1f}s)", flush=True)
        pk = {"adim": adim, "loss": float(np.mean(ent)), "bozulma": bi + 1,
              "val_mean_err_kismi": float(np.mean(list(val.values()))), "gecen_sn": round(time.time() - t_basla, 1)}
        atomik_json(prog, pk)
        del x, y, x_all, y_all

    tepe = torch.cuda.max_memory_allocated() / 2**30
    tepe_rez = torch.cuda.max_memory_reserved() / 2**30
    m = {"rep_mean_err": float(np.mean(list(rep.values()))),
         "val_mean_err": float(np.mean(list(val.values())))}
    for bz in bozulmalar:
        m[f"rep_err_{bz}"] = float(rep[bz])
    for bz in bozulmalar:
        m[f"val_err_{bz}"] = float(val[bz])
    m.update({"egitim_sure_sn": round(egitim_sure, 2), "toplam_sure_sn": round(time.time() - t_basla, 2),
              "cihaz": cihaz, "tepe_bellek_gb": round(tepe, 3), "tepe_bellek_rezerve_gb": round(tepe_rez, 3),
              "protokol": a.protokol, "yontem": a.yontem, "seed": a.seed, "n_reset": n_reset,
              "n_bozulma": len(bozulmalar), "n_ornek": n_ornek, "batch": bs, "ckpt_seg": ckpt_seg,
              "siddet": 5, "veri": "CIFAR-100-C", "model": ARCH, "model_sha256": msha, "param_sayisi": n_param,
              "tent_commit": TENT_COMMIT, "robustbench_commit": RB_COMMIT,
              "split": str(SPLIT.relative_to(WS)), "alt_grup": {}})
    for g, uyeler in GRUPLAR.items():
        uyeler = [b for b in uyeler if b in val]
        if uyeler:
            m["alt_grup"][f"val_{g}"] = float(np.mean([val[b] for b in uyeler]))
    assert not any(k.lower().startswith("test") for k in m), "metrics.json'a test anahtarı giremez"
    atomik_json(out, m)
    t = {"_uyari": "KİLİTLİ — P01 test açılışına kadar okunmaz. metrics.json'a taşınmaz.",
         "n_test_bozulma_basi": int(test_mask.sum()) if n_ornek == 10000 else None,
         "test_mean_err": float(np.mean(list(test.values())))}
    t.update({f"test_err_{bz}": float(test[bz]) for bz in bozulmalar})
    atomik_json(rd / "test_kilitli.json", t)
    print(f"[rakip_kos_c100] rep_mean_err={m['rep_mean_err']:.3f} val_mean_err={m['val_mean_err']:.3f} "
          f"egitim_sure_sn={m['egitim_sure_sn']} tepe_bellek_gb={m['tepe_bellek_gb']} → {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
