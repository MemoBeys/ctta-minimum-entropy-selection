# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Unchanged except this header.
# Original SHA-256: 5e5fd31dc4083ab187f98cb23c5a3ba7ab0a1d72d9070d60b30d85956cdb9ea1
"""F1: bozulma başına hata, BN-norm'a göre fark (Tent-continual − BN-norm, H05 − BN-norm), val ve test,
seed 1–7 ortalaması, resmî akış konumu ekseni. Mutlak değerler de dosyada tutulur (kanıt izi)."""
from _ortak import BOZ, KISA, v, yaz

ids, rows = [], []
for k, b in enumerate(BOZ):
    r = [k, KISA[b]]
    for pre in ("VAL", "TST"):
        n, t, h = (v(f"{pre}-BZ-{m}-{b}") for m in ("norm", "tent_cont", "H05"))
        dt, dh = v(f"{pre}-BZD-tent_cont-{b}"), v(f"{pre}-BZD-H05-{b}")
        r += [n, t, h, dt, dh]
        ids += [f"{pre}-BZ-{m}-{b}" for m in ("norm", "tent_cont", "H05")] + [f"{pre}-BZD-tent_cont-{b}", f"{pre}-BZD-H05-{b}"]
    rows.append(r)
yaz("f1_bozulma_hata", ids,
    ["k", "boz", "val_norm", "val_tc", "val_h05", "val_d_tc", "val_d_h05",
     "test_norm", "test_tc", "test_h05", "test_d_tc", "test_d_h05"], rows,
    "bozulma basina ortalama hata [%], seed 1-7 ortalamasi; d_* = yontem - BN-norm [puan] (turetilmis); k = resmi akis konumu")
