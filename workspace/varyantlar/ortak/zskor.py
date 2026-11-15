# -*- coding: utf-8 -*-
"""
zskor.py — H03 kartının ön-kayıtlı birincil dedektörü (H04 de bunu içe aktarır).

Düzleştirilmiş çevrimiçi z-skor (smoothed z-score), Niloy vd. WACV 2024 parametreleri:
  lag = 10 (kayan pencere), esik = 15 std, etki (influence) = 0.1.
Bu parametreler VERİYLE AYARLANMAZ (kart H03). Yalnız duyarlılık raporu için esik değiştirilebilir;
H04 varsayılanları kullanır.

Algoritma (nedensel; t anındaki karar yalnız x_0..x_t'ye bağlıdır):
  filt[0:lag] = x[0:lag]; ort[lag-1] = mean(filt[0:lag]); std[lag-1] = std(filt[0:lag]) (ddof=0)
  t = lag..T-1 için:
    z_t = (x_t - ort[t-1]) / std[t-1]
    |z_t| > esik  → sinyal_t = 1, filt[t] = etki*x_t + (1-etki)*filt[t-1]
    aksi          → sinyal_t = 0, filt[t] = x_t
    ort[t] = mean(filt[t-lag+1:t+1]); std[t] = std(filt[t-lag+1:t+1])
  İlk `lag` örnek ısınmadır (sinyal 0). Durum akış boyunca sürer, sıfırlanmaz.
Olay: sinyalin 0→1 geçişi (|z| > esik olan ardışık koşunun ilk adımı); yeni olay için koşu en az bir adım
kapanmış olmalıdır.

GİRDİ: yalnız tek boyutlu sayısal seri. Etiket, bozulma adı, sınır indeksi ALMAZ.
"""
import numpy as np

LAG = 10
ESIK = 15.0
ETKI = 0.1


def zskor_izle(seri, lag=LAG, esik=ESIK, etki=ETKI):
    """(z, sinyal) döndürür. z[:lag] = nan, sinyal[:lag] = 0."""
    x = np.asarray(seri, dtype=np.float64)
    assert x.ndim == 1 and np.all(np.isfinite(x)), "seri 1-B ve sonlu olmalı"
    T = len(x)
    z = np.full(T, np.nan)
    sinyal = np.zeros(T, dtype=np.int8)
    if T <= lag:
        return z, sinyal
    filt = x.copy()
    ort = np.mean(filt[:lag])
    std = np.std(filt[:lag])
    for t in range(lag, T):
        fark = x[t] - ort
        if std > 0:
            z[t] = fark / std
        else:
            z[t] = 0.0 if fark == 0 else np.sign(fark) * np.inf
        if abs(z[t]) > esik:
            sinyal[t] = 1
            filt[t] = etki * x[t] + (1.0 - etki) * filt[t - 1]
        else:
            filt[t] = x[t]
        pencere = filt[t - lag + 1:t + 1]
        ort = np.mean(pencere)
        std = np.std(pencere)
    return z, sinyal


def olaylar(seri, lag=LAG, esik=ESIK, etki=ETKI):
    """Olay indeksleri: sinyalin 0→1 geçtiği adımlar (list[int])."""
    _, s = zskor_izle(seri, lag=lag, esik=esik, etki=etki)
    onceki = np.concatenate([[0], s[:-1]])
    return [int(i) for i in np.flatnonzero((s == 1) & (onceki == 0))]


def _birim_testler():
    rng = np.random.default_rng(0)
    # 1) basamak tespiti
    x = np.concatenate([1.0 + 0.01 * rng.standard_normal(100), 2.0 + 0.01 * rng.standard_normal(100)])
    e = olaylar(x)
    assert 100 in e, e
    # 2) nedensellik: önek değişmezliği (t'ye kadarki olaylar geleceği görmez)
    x = np.exp(rng.standard_normal(300) * 0.3 + np.repeat(rng.standard_normal(6), 50))
    tam = olaylar(x)
    for t in (20, 77, 150, 299):
        assert olaylar(x[:t + 1]) == [i for i in tam if i <= t], t
    # 3) ısınma: ilk lag adımda olay yok
    x = np.concatenate([np.zeros(5), np.ones(20) * 100.0])
    assert all(i >= LAG for i in olaylar(x + 1e-3 * rng.standard_normal(25)))
    # 4) imza: yalnız seri + sabit parametreler
    import inspect
    assert list(inspect.signature(olaylar).parameters) == ["seri", "lag", "esik", "etki"]
    return True
