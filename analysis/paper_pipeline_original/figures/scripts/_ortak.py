# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Only lines tagged 'public-repo' were changed (paths).
# Original SHA-256: b2b38c9f6407d9f15a7970a33b4d6af4c362cb2e17aab250f3521463c4a9cfdd
"""Figür üreticileri için ortak yardımcılar: yalnız evidence/evidence.json okunur."""
import json
import os  # public-repo
from pathlib import Path

WS_M = Path(os.environ.get("TTA_PAPER_WS", Path(__file__).resolve().parents[2]))  # public-repo
EV = json.loads((WS_M / "evidence" / "evidence.json").read_text(encoding="utf-8"))
I = {r["id"]: r for r in EV["kayitlar"]}
DATA = WS_M / "figures" / "data"
DATA.mkdir(parents=True, exist_ok=True)

BOZ = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
       "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
       "jpeg_compression"]
KISA = {"gaussian_noise": "gauss", "shot_noise": "shot", "impulse_noise": "impul", "defocus_blur": "defoc",
        "glass_blur": "glass", "motion_blur": "motn", "zoom_blur": "zoom", "snow": "snow", "frost": "frost",
        "fog": "fog", "brightness": "brit", "contrast": "contr", "elastic_transform": "elast",
        "pixelate": "pixel", "jpeg_compression": "jpeg"}


def v(i):
    r = I[i]
    assert r.get("durum") != "terk", i
    return r["deger"]


def yaz(ad, baslik_ids, sutunlar, satirlar, aciklama, uretici=None):
    """pgfplots okunur boşluk ayrımlı tablo; '#' satırları yorum (kanıt id'leri)."""
    p = DATA / f"{ad}.dat"
    with open(p, "w", encoding="utf-8") as f:
        f.write(f"# {aciklama}\n# uretici: figures/scripts/{uretici or ad}.py  kaynak: evidence/evidence.json\n")
        for k in range(0, len(baslik_ids), 6):
            f.write("# ev: " + ", ".join(baslik_ids[k:k + 6]) + "\n")
        f.write(" ".join(sutunlar) + "\n")
        for s in satirlar:
            f.write(" ".join(str(x) if not isinstance(x, float) else f"{x:.4f}" for x in s) + "\n")
    print("yazıldı", p)
