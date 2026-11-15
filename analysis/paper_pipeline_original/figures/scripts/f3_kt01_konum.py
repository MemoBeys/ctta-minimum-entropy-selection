# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Unchanged except this header.
# Original SHA-256: 14b20fc9488abc00b9ed59c13b3311e2848c779c9377cb6b8d49159208ad129a
"""F3: KT01, Δ(Tent-continual − BN-norm) bozulma başına, resmî ve ters sırada akış konumuna göre (val, seed 1–3).

Çıktılar:
  f3_kt01_konum.dat : satır = resmî konum k; bozulma başına iki sıradaki konum, Δ ort ve seed std;
                      ters_boz = ters akışta k konumundaki bozulma (üst eksen etiketi).
  f3_kt01_bag.dat   : aynı bozulmanın (k_resmi, Δ_resmi) → (k_ters, Δ_ters) bağlayıcı çizgileri (boş satırla ayrılmış).
"""
from _ortak import BOZ, KISA, I, v, yaz, DATA

ids, rows = [], []
for b in BOZ:
    ir, irs = f"KT01C-delta_resmi-{b}", f"KT01C-delta_resmi_std-{b}"
    it, its = f"KT01C-delta_ters-{b}", f"KT01C-delta_ters_std-{b}"
    rows.append([KISA[b], I[ir]["akis_konumu"], v(ir), v(irs), I[it]["akis_konumu"], v(it), v(its)])
    ids += [ir, irs, it, its]
ters_at = {r[4]: r[0] for r in rows}
rows = [r + [ters_at[r[1]]] for r in rows]
yaz("f3_kt01_konum", ids, ["boz", "k_resmi", "d_resmi", "sd_resmi", "k_ters", "d_ters", "sd_ters", "ters_boz"], rows,
    "val Delta(tent_cont - norm) [puan], seed 1-3 ort ve std; k = akis konumu (resmi / ters); ters_boz = ters akista k_resmi konumundaki bozulma")
p = DATA / "f3_kt01_bag.dat"
with open(p, "w", encoding="utf-8") as f:
    f.write("# ayni bozulmanin resmi ve ters konumdaki noktalarini birlestiren cizgiler; uretici figures/scripts/f3_kt01_konum.py\n")
    f.write("# ev: KT01C-delta_resmi-*, KT01C-delta_ters-* (f3_kt01_konum.dat ile ayni kayitlar)\n")
    f.write("k d\n")
    for r in rows:
        f.write(f"{r[1]} {r[2]:.4f}\n{r[4]} {r[5]:.4f}\n\n")
print("yazıldı", p)
