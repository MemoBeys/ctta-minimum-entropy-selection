# P01 — CIFAR-100-C pilot (ön-kayıt kartı) — DURUM: KESİN (kullanıcı onayı 2026-11-15)

*Kesin hâl: git geçmişinde başlığı "P01 ön-kayıt kartı (KESİN)" olan commit. Bu commit, CIFAR-100-C indirilmeden ve herhangi bir
P01 koşumu başlamadan önce yapıldı. Kart bundan sonra değiştirilmez; sonuç ayrı bir `P01-sonuc.md` dosyasına yazılır.*

**Statü:** Ana makalenin ön-kayıtlı protokolünden (H01–H05, D01, A01, KT01; test kilidi K5) **sonra**, hakem sürecinden **önce**
eklenen bir pilot. Ana makalenin hiçbir sonucunu ve kararını değiştirmez. Keşifseldir (n=3).

## Soru
Ana çalışmadaki örnek düzeyi min-entropi kuralı (H05: `ent_T < ent_N` kesin ise Tent-continual, aksi hâlde BN-norm) CIFAR-100-C'ye
ve farklı bir BN modeline taşındığında iki tek stratejiye göre aynı yönde kazanç verir mi?

## Kurulum (sabit)
- **Veri:** CIFAR-100-C, şiddet 5, 15 bozulma, resmî sıra, sürekli (reset yok). Kaynak: Zenodo 10.5281/zenodo.3555552,
  MD5 `11f0ed0f1191edbf9fa23466ae6021d3`.
- **Bölme:** seed 0, sınıf-dengeli val 2000 / test 8000 (sınıf başına 20/80). Aynı indeksler 15 bozulmanın hepsinde kullanılır.
- **Model:** RobustBench `Hendrycks2020AugMix_ResNeXt` (cifar100, corruptions).
- **Tent:** resmî kod e9e926a; Adam, lr 1e-3, β 0.9, wd 0, adım başına 1 güncelleme, batch 200, yalnız BN afin parametreleri.
  Sonucu değiştirmeyen gradient checkpointing'e izin verilir; özdeşlik testiyle doğrulanır. Batch küçültme, gradyan biriktirme ve
  AMP yasak.
- **Seed:** 1, 2, 3 (bozulma içi örnek permütasyonu; `default_rng([seed, bozulma_idx])`).
- **Stratejiler:**
  - Source (1 koşum),
  - BN-norm,
  - Tent-continual,
  - Tent-reset (bilgili referans, rakip değil),
  - H05 (çevrimdışı, `sec_offline.py::sec`, değişmeden).
- **Test kilidi:** test bölmesi üç seed'in hepsi tamamlandıktan sonra bir kez açılır. Ayar, seçim ve eşik yoktur.

## Birincil nicelikler
Test bölmesi, 15 bozulmanın ortalama top-1 hatası (%). Her seed s için:
- Δ_N(s) = e_H05(s) − e_BN-norm(s)
- Δ_T(s) = e_H05(s) − e_Tent-continual(s)

## Beklentiler (koşumdan önce yazıldı)
Dayanak: CoTTA (Wang vd., CVPR 2022), Tablo 4, aynı model ve aynı Tent ayarı.
- BN Stats Adapt %35.4.
- TENT-continual %60.9. Tent yalnız gaussian (37.2'ye karşı 42.1) ve shot (35.8'e karşı 40.7) bozulmalarında BN'den iyi; jpeg'de %90.4.
- Ana çalışmada H05'in Tent'i seçme oranı akış konumuyla artmıştı: %73.9'dan %91.5'e (val, seed 1–3).

| # | Beklenti | Gerekçe |
|---|---|---|
| E1 | BN-norm test hatası ∈ [33, 38]; Tent-continual ≥ 45 | CoTTA Tablo 4 replikasyonu; tutmazsa yorumdan önce protokol denetimi (kırmızı bayrak) |
| E2 | **Δ_N > 0, 3/3 seed** (H05, BN-norm'dan kötü); ortalama büyüklük +5 ile +25 pp arası | Çöken Tent düşük entropiyle yanlış tahmin üretir; min-entropi kuralı akışın sonunda onu seçer |
| E3 | **Δ_T < 0, 3/3 seed** (H05, Tent-continual'dan iyi) | BN-norm'un daha düşük entropili olduğu örneklerde kurtarma olur |
| E4 | H05'in Tent'i seçme oranı akışın son 5 bozulmasında > %90 | Çöküşte Tent entropisi sıfıra yaklaşır |

## Okuma kuralı (sabit)
- **"Genelleşir":** 3/3 seed'de Δ_N < 0 **ve** Δ_T < 0.
- **"Kısmi":** 3/3 seed'de bu iki koşuldan yalnız biri.
- **"Genelleşmez":** diğer bütün durumlar.
- n=3 olduğu için hiçbir p değeri doğrulayıcı sayılmaz. Raporlanan: seed ortalaması, seed aralığı, işaret sayısı, bozulma
  başına farklar ve Tent'i seçme oranı.

## Raporlama taahhüdü
Sonuç ne olursa olsun, olumsuz dahil:
- ek materyalde yeni bir bölüm,
- ana metinde 1–2 cümle,
- Sınırlılıklar'da bir paragraf.

Bu kartta olmayan her analiz "ön-kayıtsız / keşifsel" olarak etiketlenir.

## Sapma kaydı
Koşum sırasında zorunlu bir sapma olursa (örneğin bellek nedeniyle donanım değişikliği), sapma, gerekçesi ve etkisi
`P01-sonuc.md` dosyasına yazılır ve makalede beyan edilir.
