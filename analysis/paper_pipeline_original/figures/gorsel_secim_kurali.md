# Niteliksel görsel örnekler: seçim kuralı (çekimden ÖNCE yazıldı)

*2026-11-15, Faz 1/Faz 3. Bu dosya, hiçbir görüntü yüklenmeden ve çekim yapılmadan önce commit'lendi.
Kural sonradan değiştirilirse eski ve yeni sürüm git geçmişinde kalır ve değişiklik caption'da belirtilir.*

**Amaç:** Hero chart'ın (seçenek A) görüntü şeridi ve ayrı niteliksel şekil (seçenek B / Faz 3) için temsilî örnekler.
Bunlar istatistik değildir. Kategorilerin akıştaki gerçek oranları ayrıca raporlanır.

## Veri (yalnız kayıtlı çıktılar; yeni koşum yok)
- **Seed: 4.** Kural sabitlendikten sonra koşulan ilk taze seed. Bu seçim veriye bakmadan, önceden yapıldı.
- **Koşumlar:** `20261007-183958_norm_s4` (BN-norm) ve `20261007-184525_tent_cont_s4` (Tent-continual), resmî akış sırası.
  `preds_<bozulma>.npy` alanları: `pred`, `ent`, `sira`. **Satır k = dilim içi görüntü indeksi; `sira[k]` = o görüntünün
  akış konumu** (düzeltme 2026-11-15; bkz. aşağıdaki "Düzeltme kaydı").
- **Bölme: yalnız test.** Kaynak: `data/splits/c10c_s5_seed0.json["test"]`. Test kilidi K5'te açılmıştı; bu, kayıtlı test
  tahminlerinin betimsel kullanımıdır.
- **Görüntü ve etiket:** `data/CIFAR-10-C/<bozulma>.npy[40000 + k]` ve `labels.npy[40000 + k]` (şiddet 5). Doğrulama: bu
  eşlemeyle seed 4 test hataları BN-norm 20.384, Tent-continual 19.944, H05 19.201; `stats_audit_out.json` ile aynı.
- **H05 kararı:** `ent_T < ent_N` (kesin) ise Tent-continual'ın tahmini, aksi hâlde BN-norm'un tahmini. Bu, ön-kayıtlı kuralın
  aynısıdır (`varyantlar/H05_ornek_minent/sec_offline.py::sec`).

## Gruplar (makaledeki sırayla)
Noise = {gaussian, shot, impulse}; Blur = {defocus, glass, motion, zoom}; Weather = {snow, frost, fog, brightness};
Digital = {contrast, elastic, pixelate, jpeg}.

## Kategoriler (örnek düzeyi; y = gerçek etiket)
- **(i)** pred_T ≠ y, pred_N = y ve H05 BN-norm'u seçiyor. Sonuç: H05 doğru.
- **(ii)** pred_N ≠ y, pred_T = y ve H05 Tent-continual'ı seçiyor. Sonuç: H05 doğru.
- **(iii) Başarısızlık:** stratejilerden tam biri doğru ve H05 yanlış olanı seçiyor. Yani düşük entropi yanlış modeli gösteriyor.

## Havuzlar
- **(i) ve (ii):** grubun bütün bozulmalarının test örnekleri.
- **(iii):** her grupta yalnız tek bir bozulma kullanılır. Bu bozulma, H05'in seed-4 test hatasının iki stratejiden iyi olanınkini
  en çok aştığı bozulmadır: Δ_c = err_H05,c − min(err_N,c, err_T,c) en büyük olan c.
  - Bu bozulma görüntülere bakılmadan, yalnız bu hata sayılarından belirlenir.
  - Amaç, H05'in kaybettiği bozulmalardan başarısızlık örneği göstermek (kullanıcı talimatı: "özellikle fog, brightness,
    contrast gibi").

## Çekim
- `numpy.random.default_rng(20261115)`. Döngü sırası: gruplar (Noise, Blur, Weather, Digital) × kategoriler (i, ii, iii).
- Her hücre için havuzun tamamı tek seferde permüte edilir. Havuz, (bozulma akış sırası, akış konumu) sırasına göre dizilmiştir.
- **Seçenek A şeridi:** her hücrenin ilk örneği, toplam 12 görüntü.
- **Seçenek B / Faz 3 şekli:** her hücrenin ilk 2 örneği, toplam 24 görüntü. İlk örnekler A'dakilerle aynıdır.
- Çekilen örnek değiştirilmez, elenmez ve yeniden çekilmez. Bir hücrenin havuzu boşsa hücre "yok" diye boş bırakılır.

## Her görüntünün altında
Gerçek etiket; BN-norm tahmini ve entropisi; Tent-continual tahmini ve entropisi; H05 kararı. Karar hem renkle hem simgeyle
gösterilir: doğruysa ✓ ve mavi, yanlışsa ✗ ve kırmızı-turuncu. Böylece yalnız renge dayanmaz.

## Düzeltme kaydı
- 2026-11-15, `3f3a3b6` sonrası. İlk çekim (`f0_ornek_cek.py`, ilk sürüm) `sira` alanını görüntü indeksi diye okudu.
  Etiketler ve görüntüler bu yüzden yanlış hizalandı ve yeniden kurulan hatalar ≈ %90 çıktı.
- O çekim **geçersiz sayıldı ve atıldı.** Görüntülerine bakılmadı; yalnız yanlış etiketli metin çıktısı görüldü.
- Kural (seed, bölme, kategoriler, havuzlar, tohum, çekim sırası) **değişmedi.** Yalnız veri alanının tanımı düzeltildi
  ve çekim düzeltilmiş eşlemeyle bir kez daha yapıldı.

## Caption'da yazılacaklar
- Seed 4, test bölmesi, sabit tohum 20261115 ile kategori başına tekdüze rastgele çekim; (iii) için bozulma seçim ölçütü.
- "Temsilî örnekler, istatistik değil."
- Her kategorinin akıştaki gerçek oranı (seed 4 test ve 7 seed ortalaması).
