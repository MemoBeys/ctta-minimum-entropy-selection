# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Unchanged except this header.
# Original SHA-256: 34b55805486ee92cf3dc653f68acf3717fd8d3844a696fa9b4f4454b5bdcc7b7
"""F2: seed dağılımı nokta-aralık (val ve test, n=7). Satır: yöntem; nokta: seed; çubuk: ort ± std."""
from _ortak import v, yaz

# satır numarası yukarıdan aşağı: büyük = üstte
SIRA = [("norm", 7), ("tent_cont", 6), ("A01a_rastgele", 5), ("A01b_maxp", 4), ("H05", 3),
        ("konum_yalniz", 2), ("tent_reset", 1)]
ids, seeds, ort = [], [], []
for m, row in SIRA:
    for s in range(1, 8):
        a, b = f"VAL-SEED-{m}-S{s}", f"TST-SEED-{m}-S{s}"
        seeds.append([row, s, v(a), v(b)])
        ids += [a, b]
    o = [f"VAL-ORT-{m}", f"VAL-STD-{m}", f"TST-ORT-{m}", f"TST-STD-{m}"]
    ort.append([row, m] + [v(i) for i in o])
    ids += o
yaz("f2_seed_noktalar", ids[:], ["row", "seed", "val", "test"], seeds,
    "seed başına ortalama hata [%] (val 2.000, test 8.000 örnek/bozulma)", uretici="f2_seed_dagilim")
yaz("f2_seed_ozet", [i for i in ids if "-ORT-" in i or "-STD-" in i], ["row", "yontem", "val_ort", "val_std", "test_ort", "test_std"], ort,
    "seed 1-7 ortalaması ve örneklem std (ddof=1)", uretici="f2_seed_dagilim")
