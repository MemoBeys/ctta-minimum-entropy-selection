# D01 — H05 final doğrulaması (ek seed 4–7), ÖN-KAYIT
*2026-10-07, şef. Gerekçe: kullanıcı kararı (2) "K4 umut verici çıkarsa final doğrulamada ek seed'ler"; H05 TUT ama
n=3 eşleştirilmiş t-testi p=0.117 ve resmî sıradaki konum-yalnız kontrolden farkı −0.03. Bu dosya koşumdan ÖNCE yazıldı.*

- **Koşumlar:** norm (reset) ve tent_cont (continual, resmî sıra), seed 4, 5, 6, 7. Bunlar yeni bozulma-içi permütasyonlar.
  Kod, protokol ve hiperparametreler K3 ile aynı. H05 bu koşumlar üzerinde offline uygulanır (`sec_offline` ile aynı kural).
  Router değişmez, hiçbir parametre ayarlanmaz.
- **Birincil (bağımsız örneklem, n=4: seed 4–7):** Δ_s = val(H05) − val(norm).
  - **DOĞRULANDI:** ort Δ ≤ −0.30 ve 4/4 seed'de Δ_s < 0.
  - **DOĞRULANMADI:** ort Δ > −0.15 ya da ≥2/4 seed'de Δ_s > 0.
  - Arada kalan sonuç: KISMEN.
- **İkincil (n=7, seed 1–7):** eşleştirilmiş t-testi ve Wilcoxon işaretli sıra testi (H05 vs norm, H05 vs tent_cont,
  H05 vs konum-yalnız kontrol). Ayrıca k0–2 / k3–14 katkıları ve tent_cont seed varyansı (H1a ek veri).
- **Kırmızı bayrak:** herhangi bir seed'de H05 < bozulma-oracle − 0.3 ya da Δ_s < −2.5.
- **Test kilidi:** Bu adımda AÇILMAZ (yalnız val). K5'te bir kez açılır.
