# H05_ornek_minent: örnek düzeyi min-entropi çıktı seçicisi (offline, GPU'suz)

**Ebeveynden farkı:** Her val örneğinde `norm`un tahmini yerine, tent_cont'un o örnekteki entropisi norm'unkinden
kesin olarak düşükse (`ent_tc < ent_norm`) tent_cont'un tahmini raporlanır. Eşitlikte norm seçilir. Tent yörüngesi
değişmez, bu yüzden K3 `preds_*.npy` dosyalarından offline hesap birebir geçerlidir (kart H05).

**Koşma:**
```
cd WS && env/.venv/bin/python varyantlar/H05_ornek_minent/sec_offline.py
# KT01 bittikten sonra (ters akış satırı; ana kayıt üzerine yazılmaz → H05-sonuc-ters.{json,csv}):
cd WS && env/.venv/bin/python varyantlar/H05_ornek_minent/sec_offline.py \
    --ters s1=<KT01 tent_cont-ters s1 run_id>,s2=<...>,s3=<...>
```
CPU'da yaklaşık 1 sn sürer. Çıktılar:
- `sonuclar/H05-sonuc.json`
- `sonuclar/H05-sonuc.csv`: seed × akış × bozulma, 45 satır
- `varyantlar/H05_ornek_minent/metrics_s{1,2,3}.json`: rakip_kos anahtar biçiminde, test anahtarı yok

**Kilitler:**
- Yalnız `split["val"]` kullanılır. Router yalnız val satırlarına uygulanır. `test_kilitli.json` açılmaz.
- `sec(ent_norm, ent_tc, pred_norm, pred_tc)` etiket, bozulma adı, sınır ya da konum almaz. Betik başındaki
  birim testler şunları doğrular:
  - imza ve ad beyaz listesi
  - izinsiz kwarg, alan ya da 2-B girdinin reddi
  - permütasyon eşdeğişkenliği ve satır bağımsızlığı
  - eşitlik ve NaN durumunda norm'un seçilmesi
- Bütünlük denetimleri (preds → metrics, < 1e-6):
  - 96 kontrol
  - `sira` hizası
  - `.done` rc=0
  - `GECERSIZ.md` yokluğu
  - a1 kararlarının H01 S4 > 0 ile uyuşması
  - H01 kontrol değerleriyle (konum-yalnız, bozulma-oracle, batch-oracle) uyum
- `--ters` yolu `bozulma_sirasi == "ters"` olmasını ve `sira`'nın resmî tent_cont ile birebir aynı olmasını
  zorunlu kılar.
