# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Unchanged except this header.
# Original SHA-256: 8e03ce50324542d562e589c3c1e0062bd15c55deb44d0cc961d743095add1f69
"""F4: H05'in Tent seçim oranı bozulma başına (val, seed 1–3), akış konumu ekseni; sınıf: Tent-continual o bozulmada BN-norm'dan iyi mi."""
from _ortak import BOZ, KISA, v, yaz

ids, rows = [], []
for k, b in enumerate(BOZ):
    o = f"H05-secim-{b}-ort"
    ss = [f"H05-secim-{b}-S{s}" for s in (1, 2, 3)]
    w = f"H05-tc_kazanir-{b}"
    vals = [v(i) for i in ss]
    m = v(o)
    rows.append([k, KISA[b], m, m - min(vals), max(vals) - m, int(bool(v(w))), v("H05-tent_secim_yuzde-ort")])
    ids += [o, w] + ss
ids.append("H05-tent_secim_yuzde-ort")
rows_meta = v("H05-tent_secim_yuzde-ort")
yaz("f4_secim_orani", ids, ["k", "boz", "secim", "eksi", "arti", "tc_iyi", "genel"], rows,
    f"H05 Tent-secim orani [%], seed 1-3 ort; eksi/arti = seed min/max'a uzaklik; tc_iyi=1: Tent-continual bu bozulmada BN-norm'dan iyi (val s1-3); genel ort {rows_meta:.4f}")
