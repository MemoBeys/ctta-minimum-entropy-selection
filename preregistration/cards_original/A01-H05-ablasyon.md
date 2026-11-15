# A01 — H05 ablasyonları, ÖN-KAYIT
*2026-10-07 18:50, şef. D01 ve test sonuçlarından ÖNCE yazıldı. CPU, offline; mevcut preds. Gerekçe: Faz 1 boşluk
analizi G1/G2. H05'in tek bileşeni "örnek başına daha düşük entropili stratejiyi seç" kuralıdır. Ablasyonlar bu kuralın
neye dayandığını ayırır.*

- **A01a — oran-eşleştirilmiş rastgele seçici (bilgi kontrolü):** Her (seed, bozulma) için H05'in Tent seçme oranı
  p_sb ile örnek başına Bernoulli(p_sb) seçim yapılır, rng `default_rng([s, k, 2026])`. Seçilen oran aynıdır ama
  entropi bilgisi yoktur. Not: bu kol p_sb'yi H05'ten aldığı için tamamen etiketsiz bir router değildir, yalnız
  kontroldür.
  - Beklenti: H05 < A01a.
  - Hüküm kuralı: n=7 seed'de ort(A01a − H05) ≥ 0.30 ve ≥6/7 seed'de pozitif → "entropi sıralaması gerekli";
    aksi hâlde "kazanç seçim oranından geliyor".
- **A01b — maxp tabanlı seçim:** Örnek başına maxp'i yüksek olan strateji seçilir (eşitlikte norm). Parametresiz.
  Yalnız rapor edilir; H05 yerine "daha iyisi" seçilmez.
- **A01c — sabit-sıra kontrolleri (zaten tanımlı, yeniden raporlanır):** konum-yalnız kontrol, bozulma-oracle
  (gösterge), örnek-oracle (etiketli alt sınır).
- **Değerlendirme:** val (D01 sonrası) ve test. Test, K5'te D01 analiziyle aynı tek açılışta hesaplanır; ayrı bir
  açılış yapılmaz.
