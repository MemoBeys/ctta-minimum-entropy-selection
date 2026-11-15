# H03_bnkayma: BN-kayma sinyali + etiketsiz sınır tespiti (offline, salt-okur, GPU'suz)

**Ebeveynden farkı:** Ebeveyn `norm` koşumu (aynı seed 1–3) `--bn-log` ile yeniden koşuldu (salt-okur hook);
bu dizin yalnız o koşumların `bnstat_*.npy` serilerini offline analiz eder. Model/akış/protokol değişmez.

**Koşma:**
```
cd WS && env/.venv/bin/python varyantlar/H03_bnkayma/analiz.py [--bootstrap 2000 --rng 0] [--hizalama-yok]
```
Girdiler: `runs/20261005-221902_H03_norm_bnlog_s1`, `..222441.._s2`, `..223018.._s3` (bnstat + preds),
K3 norm eşleri (bütünlük), K3 tent_cont s1–s3 (T2 hedefi; H01 ile birebir), dumanlar (bütünlük).
Çıktılar: `sonuclar/H03-sinyal.csv` (2.250 batch satırı), `sonuclar/H03-ozet.json`, `sonuclar/H03-olaylar.csv`.
CPU'da ≈45 sn (hizalama denetimi dahil; `--hizalama-yok` ile ≈5 sn).

**Dedektör:** `varyantlar/ortak/zskor.py` (`olaylar(seri)`; lag 10, eşik 15, etki 0.1; nedensel; H04 bunu
içe aktarır). Girdi yalnız D_0 serisi; oracle sınırlar yalnız değerlendirmede.

**Kilitler:** yalnız `split["val"]`; `test_kilitli.json` açılmaz; `bn_sinyaller()` yalnız 25'lik bnstat satırı alır.
Yasak (GEÇERSİZ) koşumlar betikte listelidir ve kullanılmaz.
