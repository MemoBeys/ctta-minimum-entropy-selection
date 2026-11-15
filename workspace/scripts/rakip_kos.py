#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rakip_kos.py — Tent (DequanWang/tent@e9e926a) için METRİK KÖPRÜSÜ (K3).

Rakip koduna DOKUNMAZ (R2): rakip/tent/{conf,tent,norm,cifar10c}.py import edilir;
cifar10c.py'nin evaluate() döngüsü burada yeniden üretilir (aynı yükleyici
robustbench.data.load_cifar10c, aynı setup_source/setup_norm/setup_tent, aynı batch dilimleme
= robustbench.utils.clean_accuracy). Eklenenler yalnız ölçüm/raporlama ve aşağıdaki iki
belgelenmiş sarmalayıcıdır:
  1) FP32 + gradient checkpointing (yalnız tent): base_model.forward örnek düzeyinde
     sarmalanır (checkpoint_sequential, seg=8, use_reentrant=False). Sayısal özdeşlik
     scripts/rakip_ozdeslik.py ile ölçüldü (rakip/KURULUM.md).
  2) Seed: --seed 0 = resmî sabit sıra (shuffle=False); --seed s>=1 = her bozulma İÇİNDE
     np.random.default_rng([s, bozulma_resmi_indeksi]) permütasyonu (yönteme bağlı değil →
     aynı seed tüm yöntemlerde aynı akış = eşleştirilmiş kıyas).

Protokol: --protokol reset (resmî: her bozulmadan önce model.reset()) | continual (reset yok,
resmî bozulma sırası gaussian_noise → … → jpeg_compression).

Çıktılar ({RUN_DIR} = --out'un klasörü):
  metrics.json      rep_mean_err (tam akış, %), val_mean_err (yalnız split 'val' indeksleri, %),
                    rep_err_<b>, val_err_<b>, egitim_sure_sn, cihaz, tepe_bellek_gb, protokol,
                    yontem, seed, ... — TEST anahtarı YOK.
  test_kilitli.json test indekslerinin hatası (K5'e kadar okunmaz).
  preds_<b>.npy     yapılandırılmış dizi, ORİJİNAL indeks sırasında (10.000 satır):
                    pred(uint8), maxp(float16), ent(float16), sira(uint16 = akıştaki konum).
  progress.json     {"adim","loss","bozulma","val_mean_err_kismi"} (kosum.py --kural için).
  --bn-log ile (K4 hazırlığı, 2026-10-04; YALNIZ GÖZLEMSEL, varsayılan KAPALI):
  bnstat_<b>.npy    float32 [n_batch, n_bn_katman]: batch başına, her BatchNorm2d katmanının GİRİŞİ için
                    kaynak (adaptasyon öncesi) running istatistiklerine göre simetrik KL (tanım:
                    bn_kayma_tanimi() ve bnstat_meta.json). forward-pre-hook yalnız okur, girdiyi
                    değiştirmez; model/optimizer/hiperparametre/akış/değerlendirme aynıdır.
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential

WS = Path(__file__).resolve().parents[1]
TENT_DIR = WS / "rakip" / "tent"
MODEL_DIR = WS / "rakip" / "models"
DATA_DIR = WS / "data"
SPLIT = WS / "data" / "splits" / "c10c_s5_seed0.json"
TENT_COMMIT = "e9e926a668d85244c66a6d5c006efbd2b82e83e8"
RB_COMMIT = "37bdaf46628bf66658e40bf88a46fe9bd48b8e98"
GRUPLAR = {"noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
           "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
           "weather": ["snow", "frost", "fog", "brightness"],
           "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"]}

sys.path.insert(0, str(TENT_DIR))
import conf  # noqa: E402  (resmî yacs varsayılanları)
import cifar10c  # noqa: E402  (resmî setup_source / setup_norm / setup_tent / setup_optimizer)
import tent  # noqa: E402
from robustbench.data import load_cifar10c  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402


def atomik_json(yol: Path, veri: dict):
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def resmi_cfg(yontem: str):
    """conf.py varsayılanları + cfgs/<yontem>.yaml (resmî); yalnız yol ve şiddet override."""
    cfg = conf.cfg
    cfg.defrost()
    conf.reset_cfg()
    conf.merge_from_file(str(TENT_DIR / "cfgs" / f"{yontem}.yaml"))
    # conf.py varsayılanı TEST.BATCH_SIZE=128; cfgs/*.yaml 200 yazar (README sayıları 200 ile).
    cfg.merge_from_list(["CORRUPTION.SEVERITY", [5], "TEST.BATCH_SIZE", 200,
                         "DATA_DIR", str(DATA_DIR), "CKPT_DIR", str(MODEL_DIR)])
    cfg.freeze()
    assert cfg.MODEL.ADAPTATION == yontem and cfg.MODEL.ARCH == "Standard"
    assert cfg.TEST.BATCH_SIZE == 200 and list(cfg.CORRUPTION.SEVERITY) == [5]
    assert cfg.CORRUPTION.NUM_EX == 10000 and cfg.MODEL.EPISODIC is False
    if yontem == "tent":
        assert (cfg.OPTIM.METHOD, cfg.OPTIM.LR, cfg.OPTIM.BETA, cfg.OPTIM.WD, cfg.OPTIM.STEPS) == \
            ("Adam", 1e-3, 0.9, 0.0, 1), "tent.yaml hiperparametreleri beklenenden farklı"
    return cfg


def ckpt_forward_kur(base_model, seg: int):
    """robustbench WideResNet.forward'un birebir eşdeğeri; 12 BasicBlock checkpoint_sequential ile.
    Sequential bir kapanışta tutulur (modele alt-modül olarak EKLENMEZ → state_dict değişmez)."""
    assert not hasattr(base_model, "sub_block1"), "Standard WRN'de sub_block1 yok varsayımı"
    bloklar = torch.nn.Sequential(*base_model.block1.layer, *base_model.block2.layer,
                                  *base_model.block3.layer)

    def forward(self, x):
        out = self.conv1(x)
        out = checkpoint_sequential(bloklar, seg, out, use_reentrant=False)
        out = self.relu(self.bn1(out))
        out = F.avg_pool2d(out, 8)
        out = out.view(-1, self.nChannels)
        return self.fc(out)

    base_model.forward = types.MethodType(forward, base_model)
    return base_model


def model_kur(yontem: str, ckpt_seg: int):
    cfg = conf.cfg
    base_model = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET,
                            ThreatModel.corruptions).cuda()
    # GÖZLEMSEL: kaynak running istatistiklerinin kopyası (tent.configure_model bunları None yapar).
    # Modele yazılmaz; yalnız --bn-log kayma ölçümünde referans olarak okunur.
    KAYNAK_BN.clear()
    for nm, m in base_model.named_modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            KAYNAK_BN[nm] = (m.running_mean.detach().clone(), m.running_var.detach().clone())
    if yontem == "source":
        return cifar10c.setup_source(base_model), base_model
    if yontem == "norm":
        return cifar10c.setup_norm(base_model), base_model
    if ckpt_seg > 0:
        ckpt_forward_kur(base_model, ckpt_seg)
    return cifar10c.setup_tent(base_model), base_model


KAYNAK_BN = {}  # katman adı -> (kaynak running_mean, running_var), adaptasyon öncesi kopya
BN_EPS = 1e-5


def bn_kayma_tanimi():
    return ("Katman l, batch b: BN girdisinin kanal başına batch ortalaması mu_b ve yanlı varyansı s2_b "
            "(N,H,W üzerinden); kaynak modelin adaptasyon öncesi running_mean mu_s / running_var s2_s. "
            "D_l = ort_c[ 0.5*(s2_b/s2_s + s2_s/s2_b) - 1 + 0.5*(mu_b-mu_s)^2*(1/s2_s + 1/s2_b) ] "
            "(kanal başına Gauss'lar arası simetrik KL; varyanslara +1e-5). Katman 0 girdisi = conv1(x): "
            "conv ağırlıkları hiçbir yöntemde adapte edilmez → katman 0 stratejiden bağımsızdır; derin "
            "katmanlar adapte edilen BN affine parametrelerine (Tent) bağlıdır. Etiket kullanılmaz.")


class BnKayit:
    """forward-pre-hook ile BN girdilerinin kaynak istatistiğe göre kaymasını ölçer (yalnız okur)."""

    def __init__(self, model):
        self.adlar, self.batch, self.aktif, self.kayit = [], {}, False, []
        self.h = []
        for nm, m in model.named_modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                self.adlar.append(nm)
                self.h.append(m.register_forward_pre_hook(self._hook(nm)))

    def _hook(self, nm):
        def f(mod, inp):
            # gradient checkpointing geri yayılımda segmenti yeniden hesaplar → yalnız ilk çağrı kaydedilir
            if not self.aktif or nm in self.batch:
                return None
            with torch.no_grad():
                x = inp[0].detach()
                mu = x.mean(dim=(0, 2, 3)); s2 = x.var(dim=(0, 2, 3), unbiased=False) + BN_EPS
                mu_s, s2_s = KAYNAK_BN[nm]; s2_s = s2_s + BN_EPS
                d = 0.5 * (s2 / s2_s + s2_s / s2) - 1.0 + 0.5 * (mu - mu_s) ** 2 * (1.0 / s2_s + 1.0 / s2)
                self.batch[nm] = float(d.mean())
            return None  # girdiyi DEĞİŞTİRMEZ
        return f

    def basla(self):
        self.batch = {}; self.aktif = True

    def bitir(self):
        self.aktif = False
        self.kayit.append([self.batch.get(n, float("nan")) for n in self.adlar])

    def al(self):
        a = np.asarray(self.kayit, np.float32); self.kayit = []; return a


def akis_sirasi(seed: int, bozulma_idx: int, n: int = 10000):
    if seed == 0:
        return np.arange(n)
    return np.random.default_rng([seed, bozulma_idx]).permutation(n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yontem", choices=["source", "norm", "tent"], required=True)
    p.add_argument("--protokol", choices=["reset", "continual"], default="reset")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True, help="{RUN_DIR}/metrics.json")
    p.add_argument("--bozulmalar", default="hepsi",
                   help="virgüllü liste veya 'hepsi' (resmî sıra) ya da 'ilk:K' (resmî sıradaki ilk K)")
    p.add_argument("--n-ornek", type=int, default=None, help="akışın ilk N görüntüsü (duman); varsayılan cfg NUM_EX=10000")
    p.add_argument("--ckpt-seg", type=int, default=8, help="tent için checkpoint segment sayısı (0 = kapalı)")
    p.add_argument("--bozulma-sirasi", choices=["resmi", "ters"], default="resmi",
                   help="KT01 kontrolü: akıştaki BOZULMA sırası (varsayılan resmî). Bozulma-içi örnek "
                        "permütasyonu resmî indeksten türetildiği için değişmez; yöntem/hiperparametre değişmez.")
    p.add_argument("--bn-log", action="store_true",
                   help="GÖZLEMSEL: batch başına BN-girdi kayması (bnstat_<b>.npy); yöntem davranışı değişmez")
    a = p.parse_args()

    # Cihaz: sessiz CPU düşüşü YOK
    assert torch.cuda.is_available(), "CUDA YOK — GPU işi CPU'da koşturulmaz (hesaplama-kaynagi.md)"
    dev = torch.device("cuda:0")
    cihaz = f"cuda:0 / {torch.cuda.get_device_name(0)}"
    print(f"[rakip_kos] cihaz: {cihaz} | torch {torch.__version__} cuda {torch.version.cuda} "
          f"cudnn {torch.backends.cudnn.version()}", flush=True)

    cfg = resmi_cfg(a.yontem)
    # conf.load_cfg_fom_args'ın yaptığı tohum/cudnn ayarı (argv ayrıştırmadan)
    np.random.seed(cfg.RNG_SEED); torch.manual_seed(cfg.RNG_SEED)
    import random; random.seed(cfg.RNG_SEED)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK

    resmi_liste = list(cfg.CORRUPTION.TYPE)
    if a.bozulmalar == "hepsi":
        bozulmalar = resmi_liste
    elif a.bozulmalar.startswith("ilk:"):
        bozulmalar = resmi_liste[:int(a.bozulmalar[4:])]
    else:
        bozulmalar = [b.strip() for b in a.bozulmalar.split(",") if b.strip()]
        assert all(b in resmi_liste for b in bozulmalar), bozulmalar
        bozulmalar = [b for b in resmi_liste if b in bozulmalar]  # resmî sıra korunur
    if a.bozulma_sirasi == "ters":
        bozulmalar = list(reversed(bozulmalar))  # continual'da reset yalnız ilk (ters sıradaki) bozulmadan önce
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
    bnk = BnKayit(base_model) if a.bn_log else None
    if bnk:
        atomik_json(rd / "bnstat_meta.json", {"tanim": bn_kayma_tanimi(), "katmanlar": bnk.adlar,
                                              "satir": "akıştaki batch sırası (batch c = sira c*bs..)",
                                              "batch": bs, "yontem": a.yontem, "protokol": a.protokol})
    print(f"[rakip_kos] yontem={a.yontem} protokol={a.protokol} seed={a.seed} bs={bs} n={n_ornek} "
          f"ckpt_seg={ckpt_seg} bozulmalar={len(bozulmalar)} | cfg.OPTIM={dict(cfg.OPTIM)} "
          f"EPISODIC={cfg.MODEL.EPISODIC} CUDNN.BENCHMARK={cfg.CUDNN.BENCHMARK}", flush=True)

    rep, val, test, sure = {}, {}, {}, {}
    adim, egitim_sure = 0, 0.0
    for bi, bz in enumerate(bozulmalar):
        if a.protokol == "reset" or bi == 0:
            # resmî: her (şiddet × bozulma) öncesi reset; continual: yalnız başlangıç durumu (taze model)
            if hasattr(model, "reset"):
                model.reset()
        x_all, y_all = load_cifar10c(cfg.CORRUPTION.NUM_EX, 5, cfg.DATA_DIR, False, [bz])
        sira = akis_sirasi(a.seed, resmi_liste.index(bz), len(x_all))[:n_ornek]
        idx = torch.from_numpy(np.ascontiguousarray(sira))
        x, y = x_all[idx].to(dev), y_all[idx].to(dev)
        n = x.shape[0]
        pred = np.empty(n, np.uint8); maxp = np.empty(n, np.float32); ent = np.empty(n, np.float32)
        t0 = time.time()
        with torch.no_grad():  # clean_accuracy ile aynı bağlam; Tent kendi içinde enable_grad
            for c in range(int(np.ceil(n / bs))):
                xb = x[c * bs:(c + 1) * bs]
                if bnk: bnk.basla()
                o = model(xb)
                if bnk: bnk.bitir()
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
        # orijinal indeks uzayına geri yerleştir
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
            rec["sira"][~gor] = np.iinfo(np.uint16).max  # akışta yok
        np.save(rd / f"preds_{bz}.npy", rec)
        if bnk:
            np.save(rd / f"bnstat_{bz}.npy", bnk.al())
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
              "protokol": a.protokol, "yontem": a.yontem, "seed": a.seed, "bozulma_sirasi": a.bozulma_sirasi,
              "n_bozulma": len(bozulmalar), "n_ornek": n_ornek, "batch": bs, "ckpt_seg": ckpt_seg,
              "siddet": 5, "tent_commit": TENT_COMMIT, "robustbench_commit": RB_COMMIT,
              "alt_grup": {}})
    for g, uyeler in GRUPLAR.items():
        uyeler = [b for b in uyeler if b in val]
        if uyeler:
            m["alt_grup"][f"val_{g}"] = float(np.mean([val[b] for b in uyeler]))
    assert not any(k.lower().startswith("test") for k in m), "metrics.json'a test anahtarı giremez"
    atomik_json(out, m)
    t = {"_uyari": "KİLİTLİ — K5'e kadar okunmaz (konu.md val/test kararı). metrics.json'a taşınmaz.",
         "n_test_bozulma_basi": int(test_mask.sum()) if n_ornek == 10000 else None,
         "test_mean_err": float(np.mean(list(test.values())))}
    t.update({f"test_err_{bz}": float(test[bz]) for bz in bozulmalar})
    atomik_json(rd / "test_kilitli.json", t)
    print(f"[rakip_kos] rep_mean_err={m['rep_mean_err']:.3f} val_mean_err={m['val_mean_err']:.3f} "
          f"egitim_sure_sn={m['egitim_sure_sn']} tepe_bellek_gb={m['tepe_bellek_gb']} → {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
