# H01_sinyal: batch düzeyi sinyal-varlık ölçümü (salt-okur, GPU'suz)

**Ebeveynden farkı:** Model, akış ve koşum değişmez. Mevcut K3 `preds_*.npy` dosyalarından (norm s1–3, tent_cont s1–3)
batch düzeyinde (sira // 200) S1–S6 sinyalleri ile "tent_cont mı, norm mu?" hedefinin ilişkisi ölçülür.

**Koşma:**
```
cd WS && env/.venv/bin/python varyantlar/H01_sinyal/sinyal_olc.py [--bootstrap 2000 --rng 0]
```
Çıktılar `sonuclar/H01-sinyal.csv` (2.250 batch satırı) ve `sonuclar/H01-ozet.json`. CPU'da yaklaşık 5 sn sürer.

**Kilitler:** Yalnız `split["val"]` kullanılır. `test_kilitli.json` açılmaz. `sinyaller(batch_preds_norm, batch_preds_tc)`
yalnız `pred/maxp/ent` alanlarını kabul eder. Bu alanların dışında bir alan gelirse girdiyi reddeder. Bu davranış
betik başındaki birim testle doğrulanır. Betik ayrıca preds'ten yeniden hesaplanan val hatasının `metrics.json` ile
farkının 1e-6'dan küçük olduğunu assert eder.
