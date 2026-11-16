# P01 — CIFAR-100-C pilot: SONUÇ

*Kart: `onkayit/P01-cifar100c-pilot.md` (ff3ad36, 2026-11-15 16:53; değiştirilmedi). Bu dosya koşumlardan ve test kilidinin
tek açılışından sonra yazıldı. Bütün sayılar `analiz/p01/P01-test.json` (SHA-256 `28e6ae21…f814`) içinden alındı ve
`analiz/p01/p01_bagimsiz.py` ile ham `preds_*.npy` dosyalarından, analiz betiği ve `sec_offline` kullanılmadan, ayrıca
yeniden hesaplandı. İki hesap her değerde aynı çıktı.*

## Okuma kuralı sonucu: **KISMİ**
- Δ_T < 0: 3/3 seed (H05, Tent-continual'dan iyi).
- Δ_N < 0: 0/3 seed (H05, 3 seed'in hepsinde BN-norm'dan kötü).
- Kartın kuralına göre bu "kısmi"dir: 3/3 seed'de iki koşuldan yalnız biri sağlandı. Ana çalışmanın H05 kuralı bu kurulumda
  iki tek stratejiyi birden geçmiyor; yalnız çöken Tent-continual'ı geçiyor.

## Birincil nicelikler (test bölmesi, 8000 örnek × 15 bozulma, ortalama top-1 hata, %)

| Strateji | s1 | s2 | s3 | Ortalama | Std (ddof=1) |
|---|---|---|---|---|---|
| Source (1 koşum) | 46.64 | 46.64 | 46.64 | 46.64 | — |
| BN-norm | 35.57 | 35.61 | 35.54 | 35.57 | 0.04 |
| Tent-continual | 63.69 | 62.36 | 62.71 | 62.92 | 0.69 |
| Tent-reset (bilgili referans) | 31.62 | 31.59 | 31.44 | 31.55 | 0.10 |
| H05 (çevrimdışı) | 57.46 | 56.54 | 56.96 | 56.99 | 0.46 |
| **Δ_N = H05 − BN-norm** | +21.89 | +20.93 | +21.42 | **+21.41** | 0.48 |
| **Δ_T = H05 − Tent-continual** | −6.23 | −5.82 | −5.76 | **−5.93** | 0.26 |

Seed aralıkları: Δ_N [+20.93, +21.89], Δ_T [−6.23, −5.76]. n = 3; p değeri raporlanmaz (kart).

## Beklentiler (koşumdan önce yazıldı)

| # | Beklenti | Sonuç | Tuttu mu |
|---|---|---|---|
| E1 | BN-norm ∈ [33, 38]; Tent-continual ≥ 45 | 35.57; 62.92 | **Evet** |
| E2 | Δ_N > 0, 3/3 seed; ortalama +5 ile +25 pp | 3/3 pozitif; +21.41 | **Evet** |
| E3 | Δ_T < 0, 3/3 seed | 3/3 negatif; −5.93 | **Evet** |
| E4 | Son 5 bozulmada Tent seçim oranı > %90 | havuzlanmış %86.57 / %86.28 / %86.37 | **Hayır** |

E4 notu: E4, analiz betiğinde koşumdan önce "son 5 bozulmanın havuzlanmış oranı" olarak işletildi. Bozulma başına okunduğunda da
tutmuyor: son 5 bozulmanın yalnız jpeg_compression'ında oran > %90 (3 seed ortalaması %92.5). Yön tuttu (oran akış boyunca
artıyor), eşik tutmadı. Tent-continual'ın jpeg'deki hatası %93.81 olmasına rağmen H05 örneklerin ≈ %7.5'inde BN-norm'u seçmeye
devam ediyor; bu örneklerde Tent'in entropisi BN-norm'unkinin altına inmiyor.

## Bozulma başına (test, 3 seed ortalaması; resmî akış sırası)

| Bozulma | BN-norm | Tent-cont. | H05 | H05 Tent seçimi (%) |
|---|---|---|---|---|
| gaussian_noise | 42.25 | 37.65 | 37.56 | 79.3 |
| shot_noise | 40.60 | 36.31 | 35.57 | 83.4 |
| impulse_noise | 43.34 | 41.75 | 39.97 | 85.5 |
| defocus_blur | 27.74 | 37.37 | 32.90 | 71.1 |
| glass_blur | 41.95 | 51.89 | 47.85 | 79.8 |
| motion_blur | 29.81 | 49.53 | 42.15 | 71.3 |
| zoom_blur | 28.08 | 50.80 | 43.27 | 73.6 |
| snow | 35.29 | 61.88 | 54.52 | 77.7 |
| frost | 35.13 | 67.64 | 59.87 | 79.6 |
| fog | 41.88 | 74.23 | 68.32 | 85.8 |
| brightness | 26.71 | 74.29 | 63.08 | 77.6 |
| contrast | 30.18 | 86.23 | 77.64 | 85.8 |
| elastic_transform | 35.89 | 89.53 | 81.73 | 88.1 |
| pixelate | 33.29 | 90.90 | 82.30 | 88.1 |
| jpeg_compression | 41.46 | 93.81 | 88.07 | 92.5 |

H05'in Tent seçim oranı (15 bozulma, test): %81.28 (seed 81.32 / 81.18 / 81.35). BN-norm ile Tent-continual tahminlerinin
uyuşmazlık oranı: %59.68.

**Ön-kayıtsız / keşifsel gözlem (kartta yok):** H05 ilk üç bozulmada (gürültü grubu; Tent'in BN-norm'dan iyi olduğu tek grup)
iki tek stratejinin ikisinden de düşük hata veriyor (ör. impulse 39.97, BN-norm 43.34 ve Tent 41.75'e karşı). Dördüncü bozulmadan
sonra Tent-continual BN-norm'un gerisine düşüyor ve H05 iki stratejinin arasında kalıyor. Bu gözlem tek bir akış sırasından gelir
ve sınanmadı.

Doğrulama bölmesi (ek bilgi, test ile aynı yön): Δ_N +21.27 [+20.67, +21.81], Δ_T −5.99 [−6.08, −5.86].

## Replikasyon (E1 kapısı; test açılmadan, tam 10.000'lik akış)
- Source 46.44, BN-norm 35.42, Tent-continual 62.75. Karşılığı CoTTA Tablo 4'te 46.4, 35.4 ve 60.9.
- Ön-uçuşta Source gaussian 72.98 ve shot 67.99; CoTTA Tablo 4'te 73.0 ve 68.0.
- Kapı koşulları hem rep hem val için geçti (`analiz/p01/P01-kapi.json`).
- 3. aşama beklenti kuralları: kırmızı ya da sarı yok (`analiz/p01/beklenti-p01-c100-asama3.md`).

## Koşumlar ve bütünlük
- 17/17 koşum rc=0 (1 duman, 6 ön-uçuş, 10 tam); geçersiz koşum yok. Toplam 3696.5 s (≈ 62 dk), RTX 3050 Laptop 4 GB, AC güç bekçisi.
- Tam koşumlar: `20261115-221854_c100_source_s1`, `…222116/222353/222625_c100_norm_s{1,2,3}`,
  `…222901/223643/224426_c100_tent_cont_s{1,2,3}`, `…225208/225950/230738_c100_tent_reset_s{1,2,3}`.
- Tepe bellek: Tent 2.838 GB (checkpointing, 9 segment), BN-norm 1.75 GB, Source 1.725 GB. Batch 200 korundu. AMP ve gradyan biriktirme kullanılmadı.
- Checkpointing özdeşlik testi (gerçek CIFAR-100-C, batch 32, 5 adım, 9 segment): çıktı ve BN parametre farkı 0.0, tahminler %100 aynı
  (`rakip/duman/ozdeslik_c100_ckpt9_b32.json`, SHA-256 `6ec9994f…843e`).
- Test kilidi 2026-11-15 23:15:57'de bir kez açıldı (`gunluk/test-kilidi.log`; betik SHA-256 `5985df7e…aef7`).
- Bütünlük: `preds_*.npy`'den yeniden hesaplanan rep/val/test hataları ile kayıtlı metrikler arasındaki en büyük fark 0.0 pp.

## Veri kaynağı ve uygulama notları (sapma değil)
- `CIFAR-100-C.tar`, kartta adı geçen kaynaktan (Zenodo 10.5281/zenodo.3555552) alındı. Zenodo bu ağın programatik isteklerine 403
  döndürdüğü için dosyayı kullanıcı tarayıcıyla indirdi. MD5 `11f0ed0f1191edbf9fa23466ae6021d3` kartla aynı; SHA-256 `30ee6543…4b33`.
- Tar dosyasında resmî bir `README.txt` (521 bayt) bulunuyor. Güvenli açma listesine yalnız bu dosya eklendi; veri ve bölme
  değişmedi. Bölme SHA-256'sı `583c74ab…cdfc`.
- E1, test açılmadan önce rep ve val üzerinde sınandı; kartta yazılan test hatasıyla da tutuyor. Bu işletim koşumlardan önce
  `p01-c100.beklenti.json` dosyasına yazılmıştı.

Kartın Sapma kaydı bölümüne göre beyan edilecek bir protokol sapması yok.
