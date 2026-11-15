#!/usr/bin/env python
# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Only lines tagged 'public-repo' were changed (paths).
# Original SHA-256: a74b10b294bda37b20bb53d6337e86e2f2d682d444f1e87602f5cc87eb4dbdbf
"""
build_tables.py — evidence/evidence.json'dan makale tablolarını üretir (evidence/tables/*.tex).

* Hücreler yalnız kanıt kayıtlarından gelir; her satırın kanıt id'leri `% ev:` yorumunda.
* Düzen figure-style.md §A4: Springer sn-jnl tek sütun → `table` + `\\textwidth` gövde
  (`tabular*` + \\extracolsep{\\fill} ya da `tabularx`), `\\small`, caption üstte, booktabs,
  alt çizgi Springer `\\botrule`.
* Pre-attentive kodlama (kural 7, S8) KODLA atanır: her renkli sütunun yönü (`yon`) burada
  tanımlıdır; `\\iyi{}` / `\\kotu{}` makroları main.tex preamble'ında (bas-editor) tanımlanır.
* Yuvarlama: 2 ondalık; p-değerleri 2 anlamlı basamak (p<0.001 → bilimsel gösterim).

Kullanım:  python build_tables.py
"""
import json
import math
import os  # public-repo
from pathlib import Path

WS_M = Path(os.environ.get("TTA_PAPER_WS", Path(__file__).resolve().parents[2]))  # public-repo
EV = json.loads((WS_M / "evidence" / "evidence.json").read_text(encoding="utf-8"))
I = {r["id"]: r for r in EV["kayitlar"]}
OUTD = WS_M / "evidence" / "tables"
OUTD.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05


def v(i):
    r = I[i]
    assert r.get("durum") != "terk", f"terk kaydı tabloya giremez: {i}"
    return r["deger"]


def num(x, nd=2):
    s = f"{x:.{nd}f}"
    if s.startswith("-"):
        if float(s) == 0:
            s = s[1:]
        else:
            return "$-$" + s[1:]
    return s


def pm(m, s):
    return f"{num(m)}~$\\pm$~{num(s)}"


def pfmt(p):
    if p is None:
        return "--"
    if p < 1e-3:
        e = int(math.floor(math.log10(p)))
        mant = p / 10 ** e
        return f"${mant:.1f}\\times10^{{{e}}}$"
    return f"{p:#.2g}"


def kodla(metin, deger, ref, yon, anlamli=True):
    """yon: 'dusuk' (düşük = iyi) | 'yuksek'. Referansa göre iyi → \\iyi, kötü → \\kotu.
    anlamli=False ise nötr bırakılır (kural 7: yalnız anlamlı farklar renklenir)."""
    if not anlamli or deger == ref:
        return metin
    iyi = deger < ref if yon == "dusuk" else deger > ref
    return f"\\iyi{{{metin}}}" if iyi else f"\\kotu{{{metin}}}"


def tablo(ad, caption, label, spec, govde, dipnot=None, x=False, tabcolsep=None, yan=False):
    # yan=True: sayfa yüksekliğini aşan uzun tablo → sidewaystable[p], genişlik \\textheight (Faz 6 bas-editor kararı)
    env = "tabularx" if x else "tabular*"
    gen = "\\textheight" if yan else "\\textwidth"
    bas = (f"\\begin{{{env}}}{{{gen}}}{{{spec}}}" if x else
           f"\\begin{{tabular*}}{{{gen}}}{{@{{\\extracolsep{{\\fill}}}}{spec}}}")
    ortam = "sidewaystable" if yan else "table"
    satirlar = [f"\\begin{{{ortam}}}" + ("[p]" if yan else "[!htbp]"), "\\centering\\small", f"\\caption{{{caption}}}\\label{{{label}}}"]
    if tabcolsep:  # dar sütun aralığı (çok sütunlu tablolar; \\resizebox yerine, figure-style §A4)
        satirlar.append(f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}")
    satirlar += [bas] + govde + [f"\\end{{{env}}}"]
    if dipnot:
        satirlar.append(f"\\footnotetext{{{dipnot}}}")
    satirlar.append(f"\\end{{{ortam}}}")
    (OUTD / f"{ad}.tex").write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    kel = len(caption.split())
    assert kel <= 25, (ad, kel)
    return kel


KELIME = {}

# =============================================================== T1 replikasyon
SAT = [  # (ad, k3 seed ids, ort id, std id, s0 id, lit id, rep anahtarı)
    ("Source", ["K3-001", "K3-002", "K3-003"], "K3-004", None, "K3-020", "source"),
    ("BN-norm", ["K3-005", "K3-006", "K3-007"], "K3-008", "K3-018", "K3-021", "norm"),
    ("Tent-reset", ["K3-009", "K3-010", "K3-011"], "K3-012", "K3-017", "K3-022", "tent"),
    ("Tent-continual", ["K3-013", "K3-014", "K3-015"], "K3-016", "K3-019", "K3-023", "tent_cont"),
]
g = ["\\toprule",
     "Yöntem & Seed 1--3 [\\%] & s1 / s2 / s3 [\\%] & Resmî s0 [\\%] & Literatür [\\%] \\\\",
     "\\midrule"]
for ad, sids, ortid, s0id, litid, rk in SAT:
    alt, ust = v(f"REP-{rk}-alt"), v(f"REP-{rk}-ust")
    ort = v(ortid)
    ic = alt <= round(ort, 2) <= ust
    hucre = pm(ort, I[ortid]["std"])
    # yön: kabul aralığı dışı = kötü (iki yönlü); içi = nötr
    hucre = hucre if ic else f"\\kotu{{{hucre}}}"
    seeds = " / ".join(num(v(i)) for i in sids)
    if s0id:
        s0 = num(v(s0id))
        s0 = s0 if alt <= round(v(s0id), 2) <= ust else f"\\kotu{{{s0}}}"
    else:
        s0 = "--"
    cite = ",".join(I[litid]["atif_anahtarlari"])
    lit = f"{v(litid):.1f}~\\cite{{{cite}}}"
    g.append(f"% ev: {', '.join(sids)}, {ortid}, {s0id or '-'}, {litid}, REP-{rk}-alt, REP-{rk}-ust")
    g.append(f"{ad} & {hucre} & {seeds} & {s0} & {lit} \\\\")
g.append("\\botrule")
KELIME["t1"] = tablo(
    "t1_replikasyon",
    "Replikasyon: 15$\\times$10.000 örnek ortalama hatası [\\%], seed 1--3 ve resmî sıra (s0). "
    "Renk: \\kotu{kırmızı eğik} = literatür kabul aralığı dışında.",
    "tab:replikasyon", "lcccc", g,
    dipnot=("Literatür sütunu aynı resmî kod ve modelle raporlanan değerlerdir (literatürden alınmıştır). "
            "Kabul aralıkları koşumlardan önce sabitlendi. Resmî s0 sütunu yöntem başına tek tanı koşumudur ($n=1$). "
            "Source deterministik olduğundan resmî sıra koşulmadı. "
            "Tent-continual literatür değeri tek kaynaklıdır ve resmî sabit sıradadır."))

# =============================================================== T2 ana sonuç
def anlamli_vs_norm(bolum, m):
    pre = "VAL" if bolum == "val" else "TST"
    if m == "H05":
        return v(f"{pre}-STAT-H05_vs_norm_tum-tp") < ALPHA, f"{pre}-STAT-H05_vs_norm_tum-tp"
    kod = {"tent_cont": "tc_vs_norm", "source": "source_vs_norm"}[m]
    return v(f"{pre}-DER-{kod}-tp") < ALPHA, f"{pre}-DER-{kod}-tp"


g = ["\\toprule",
     "Yöntem & $n$ & Val [\\%] & Test [\\%] \\\\",
     "\\midrule",
     "\\multicolumn{4}{@{}l}{\\textit{Tek strateji ve önerilen yöntem}} \\\\"]
ADLAR = {"source": "Source (adaptasyonsuz)", "norm": "BN-norm (referans)", "tent_cont": "Tent-continual",
         "H05": "H05 min-entropi seçici (önerilen)",
         "tent_reset": "Tent-reset [bozulma sınırı oracle]", "konum_yalniz": "Konum-yalnız [konum + sıra bilgisi]",
         "bozulma_oracle": "Bozulma-oracle [seed-içi, etiketli]",
         "ornek_oracle": "Örnek-oracle [etiketli alt sınır]"}
# Ön-kayıtlı olmayan (test açıldıktan sonra türetilen) BN-norm kıyasları: renk betimseldir, † ile işaretlenir (hakem M5)
ONKAYITSIZ = {"tent_cont", "source"}
for m in ["source", "norm", "tent_cont", "H05"]:
    hucre, ev = [], []
    for bolum, pre in (("val", "VAL"), ("test", "TST")):
        o, s = v(f"{pre}-ORT-{m}"), v(f"{pre}-STD-{m}")
        h = pm(o, s)
        ev += [f"{pre}-ORT-{m}", f"{pre}-STD-{m}"]
        if m != "norm":
            sig, pid = anlamli_vs_norm(bolum, m)
            h2 = kodla(h, round(o, 2), round(v(f"{pre}-ORT-norm"), 2), "dusuk", sig)
            if h2 != h and m in ONKAYITSIZ:
                h2 += "$^{\\dagger}$"
            h = h2
            ev.append(pid)
        hucre.append(h)
    g.append(f"% ev: {', '.join(ev)}")
    g.append(f"{ADLAR[m]} & {I[f'TST-ORT-{m}']['n']} & {hucre[0]} & {hucre[1]} \\\\")
g += ["\\midrule", "\\multicolumn{4}{@{}l}{\\textit{Oracle bilgili kontroller (karşılaştırma değil)}} \\\\"]
for m in ["tent_reset", "bozulma_oracle", "konum_yalniz", "ornek_oracle"]:
    if m == "bozulma_oracle":  # hakem B9a: n=7, yalnız val (test sonrası, ön-kayıtsız analiz)
        b = "R01-B9-oracle_seed_ici"
        g.append(f"% ev: {b}-ort, {b}-std (test hücresi: hesaplanmadı)")
        g.append(f"{ADLAR[m]} & {I[b + '-ort']['n']} & {pm(v(b + '-ort'), v(b + '-std'))} & -- \\\\")
        continue
    ev = [f"{p}-{k}-{m}" for p in ("VAL", "TST") for k in ("ORT", "STD")]
    g.append(f"% ev: {', '.join(ev)}")
    g.append(f"{ADLAR[m]} & {I[f'TST-ORT-{m}']['n']} & {pm(v(f'VAL-ORT-{m}'), v(f'VAL-STD-{m}'))} & "
             f"{pm(v(f'TST-ORT-{m}'), v(f'TST-STD-{m}'))} \\\\")
g.append("\\botrule")
KELIME["t2"] = tablo(
    "t2_ana_sonuc",
    "Sürekli akışta ortalama hata [\\%], seed ort.~$\\pm$~std. Renk: \\iyi{mavi kalın}/\\kotu{kırmızı eğik} = "
    "BN-norm'dan anlamlı iyi/kötü (eşleştirilmiş $t$, $p<0.05$).",
    "tab:ana", "lccc", g,
    dipnot=("$^{\\dagger}$Ön-kayıtsız, betimsel karşılaştırma (çoklu karşılaştırma düzeltmesi yok). "
            "Oracle satırları etiket, bozulma sınırı ya da akış konumu bilgisi kullanır; tavan göstergesidir, "
            "renklenmez. Bozulma-oracle bozulma başına iki stratejiden iyisini aynı seed'in etiketleriyle seçer; "
            "test açıldıktan sonra yalnız val'de hesaplandı. "
            "Source permütasyondan bağımsızdır, yalnız seed 1--3 koşuldu. Val 2.000, test 8.000 örnek/bozulma."))

# =============================================================== T3 istatistik + ablasyon
KIYAS = [("H05_vs_norm_tum", "H05 $-$ BN-norm"),
         ("H05_vs_norm_yeni", "H05 $-$ BN-norm (seed 4--7)"),
         ("H05_vs_tent_cont_tum", "H05 $-$ Tent-continual"),
         ("H05_vs_konum_yalniz_tum", "H05 $-$ konum-yalnız"),
         ("A01a_vs_H05_tum", "A01a rastgele $-$ H05"),
         ("A01b_vs_H05_tum", "A01b maxp $-$ H05")]
g = ["\\toprule",
     "Kıyas [puan] & $n$ & $\\Delta\\pm$sd & \\%95 GA & $\\Delta<0$ & $p_t$ & $p_W$ \\\\"]
holm_degismez = True
for bolum, pre, bas in (("val", "VAL", "Val (2.000/bozulma)"), ("test", "TST", "Test (8.000/bozulma)")):
    g += ["\\midrule", f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{bas}}}}} \\\\"]
    for blk, ad in KIYAS:
        b = f"{pre}-STAT-{blk}"
        d, sd, neg, tp, wp = v(b + "-delta"), v(b + "-dstd"), v(b + "-neg"), v(b + "-tp"), v(b + "-wp")
        n = I[b + "-delta"]["n"]
        h = kodla(f"{num(d)}$\\pm${num(sd)}", d, 0.0, "dusuk", tp < ALPHA)
        holm_degismez &= (tp < ALPHA) == (v(b + "-tp_holm") < ALPHA)
        ga = f"[{num(v(b + '-ga_alt'))}, {num(v(b + '-ga_ust'))}]"
        g.append(f"% ev: {b}-delta, {b}-dstd, {b}-ga_alt, {b}-ga_ust, {b}-neg, {b}-tp, {b}-wp, {b}-tp_holm")
        g.append(f"{ad} & {n} & {h} & {ga} & {neg}/{n} & {pfmt(tp)} & {pfmt(wp)} \\\\")
g.append("\\botrule")
assert holm_degismez, "Holm düzeltmesi renkleri değiştiriyor: dipnotu güncelle"
KELIME["t3"] = tablo(
    "t3_istatistik_ablasyon",
    "Seed-eşleştirilmiş farklar (birinci $-$ ikinci terim) ve testler. Renk ($p_t<0.05$): \\iyi{mavi kalın} = birinci "
    "terim lehine, \\kotu{kırmızı eğik} = ikinci terim lehine.",
    "tab:istatistik", "lcccccc", g, tabcolsep="3pt",
    dipnot=("$p_t$: eşleştirilmiş $t$-testi; $p_W$: Wilcoxon işaretli sıra testi (iki yönlü); GA: $t$ tabanlı \\%95 güven "
            "aralığı. Holm düzeltmesi (bölüm başına altı kıyas) renkleri değiştirmez. $n=4$ için olası en küçük "
            "$p_W$ 0.12'dir. Val seed 1--3 keşif, seed 4--7 ön-kayıtlı bağımsız doğrulamanın yeni seed'leridir. "
            "A01a, H05'in bozulma başına Tent-seçim oranını kullanan rastgele kontroldür."))

# =============================================================== T4 KT01
# Hakem B6: n=3'te anlamlılık testi yok → sıraya dayalı en iyi/en kötü renklendirmesi KALDIRILDI.
# Renk yalnız ön-kayıtlı karar kuralı hükümlerinde (val):
#   resmî  : H05 TUT kuralı (H05.md satır 21): ort Δ ≤ KAPI-H05-TUT_delta ve 3/3 seed Δ<0 ve ort K ≤ KAPI-H05-TUT_K
#   ters   : KT01 ek koşulu (H05.md satır 21): ters akışta ort Δ > 0 ise TUT → İNCELE; aksi hâlde TUT korunur
# Kural sağlandı → \iyi, sağlanmadı → \kotu. Test sütunlarına ön-kayıtlı kural uygulanmadığından renk yok.
# Ön-kayıtlı BEKLENTİ aralığı dışındaki ölçümler (β, W_ters) renk değil ‡ işareti alır (ayrıntı Tablo tab:onkayit).
KOL = [("VAL", "RESMI3"), ("VAL", "TERS"), ("TST", "RESMI3"), ("TST", "TERS")]
MET = [("BN-norm", {"RESMI3": "norm", "TERS": "norm"}),
       ("Tent-continual", {"RESMI3": "tent_cont", "TERS": "tent_cont_ters"}),
       ("H05", {"RESMI3": "H05", "TERS": "H05_ters"})]
ORC = [("Konum-yalnız [konum + sıra]", {"RESMI3": "konum_yalniz", "TERS": "konum_yalniz_ters"})]


def hucre_ids(pre, ak, m):
    oid = f"{pre}-{ak}-ORT-{m}" if ak == "RESMI3" else f"{pre}-TERS-ORT-{m}"
    return oid, oid.replace("-ORT-", "-STD-")


g = ["\\toprule",
     " & \\multicolumn{2}{c}{Val} & \\multicolumn{2}{c}{Test} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
     "Ölçüm & Resmî & Ters & Resmî & Ters \\\\",
     "\\midrule",
     "\\multicolumn{5}{@{}l}{\\textit{Ortalama hata [\\%], seed 1--3}} \\\\"]


def yontem_satiri(ad, mm):
    hucre, ev = [], []
    for pre, ak in KOL:
        oid, sid = hucre_ids(pre, ak, mm[ak])
        hucre.append(f"{num(v(oid))}$\\pm${num(v(sid))}")
        ev += [oid, sid]
    g.append(f"% ev: {', '.join(ev)}")
    g.append(f"{ad} & {' & '.join(hucre)} \\\\")


for ad, mm in MET:
    yontem_satiri(ad, mm)
g += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Oracle bilgili kontroller, seed 1--3 (karşılaştırma değil)}} \\\\"]
for ad, mm in ORC:
    yontem_satiri(ad, mm)
# hakem B5: bozulma-oracle (bozulma başına seed-ort val'e göre {BN-norm, Tent-continual}); yalnız val hesaplandı
g.append("% ev: HA-oracle_cont, HA-oracle_cont_std, KT01-oracle_ters-ort, KT01-oracle_ters-std (test: hesaplanmadı)")
g.append(f"Bozulma-oracle [etiketli] & {num(v('HA-oracle_cont'))}$\\pm${num(v('HA-oracle_cont_std'))} & "
         f"{num(v('KT01-oracle_ters-ort'))}$\\pm${num(v('KT01-oracle_ters-std'))} & -- & -- \\\\")
g += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Seed-eşleştirilmiş fark [puan] ($\\Delta<0$ seed sayısı)}} \\\\"]

tut_resmi = (v("VAL-RESMI3-DER-H05r_vs_norm-delta") <= v("KAPI-H05-TUT_delta")
             and v("VAL-RESMI3-DER-H05r_vs_norm-neg") == 3 and v("H05-K-ort") <= v("KAPI-H05-TUT_K"))
tut_ters = v("VAL-TERS-DER-H05t_vs_norm-delta") <= 0
assert tut_ters == v("KT01-H05_ters_karar").startswith("TUT korunur")
KURAL = {("VAL", "RESMI3"): tut_resmi, ("VAL", "TERS"): tut_ters}
for ad, kr, kt, kurallı in [("H05 $-$ BN-norm", "H05r_vs_norm", "H05t_vs_norm", True),
                            ("H05 $-$ konum-yalnız", "H05r_vs_konum", "H05t_vs_konum", False)]:
    hucre, ev = [], []
    for pre, ak in KOL:
        b = f"{pre}-RESMI3-DER-{kr}" if ak == "RESMI3" else f"{pre}-TERS-DER-{kt}"
        h = f"{num(v(b + '-delta'))} ({v(b + '-neg')}/3)"
        if kurallı and (pre, ak) in KURAL:
            h = f"\\iyi{{{h}}}" if KURAL[(pre, ak)] else f"\\kotu{{{h}}}"
        hucre.append(h)
        ev += [b + "-delta", b + "-neg"]
    if kurallı:
        ev += ["KAPI-H05-TUT_delta", "KAPI-H05-TUT_K", "H05-K-ort", "KT01-H05_ters_karar"]
    g.append(f"% ev: {', '.join(ev)}")
    g.append(f"{ad} & {' & '.join(hucre)} \\\\")
g += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Ayrıştırma ve birikim (val, iki sıranın 30 noktası)}} \\\\"]


def beklenti_disi(deger, alt=None, ust=None):
    return (alt is not None and deger < alt) or (ust is not None and deger > ust)


ISARET = "$^{\\ddagger}$"
gam = f"{num(v('KT01-gamma'))} [{num(v('KT01-gamma_ci_alt'))}, {num(v('KT01-gamma_ci_ust'))}]"
if beklenti_disi(v("KT01-gamma"), v("KAPI-KT01-gamma_alt"), v("KAPI-KT01-gamma_ust")):
    gam += ISARET
bet = f"{num(v('KT01-beta'))} [{num(v('KT01-beta_ci_alt'))}, {num(v('KT01-beta_ci_ust'))}]"
if beklenti_disi(v("KT01-beta"), v("KAPI-KT01-beta_alt"), v("KAPI-KT01-beta_ust")):
    bet += ISARET
g.append("% ev: KT01-gamma, KT01-gamma_ci_alt, KT01-gamma_ci_ust, KAPI-KT01-gamma_alt, KAPI-KT01-gamma_ust")
g.append(f"$\\gamma$ (konum) & \\multicolumn{{2}}{{c}}{{{gam}}} & -- & -- \\\\")
g.append("% ev: KT01-beta, KT01-beta_ci_alt, KT01-beta_ci_ust, KAPI-KT01-beta_alt, KAPI-KT01-beta_ust")
g.append(f"$\\beta$ (bozulma türü) & \\multicolumn{{2}}{{c}}{{{bet}}} & -- & -- \\\\")
g.append("% ev: KT01-alpha, KT01-R2")
g.append(f"$\\alpha$ [puan]; $R^2$ & \\multicolumn{{2}}{{c}}{{{num(v('KT01-alpha'))}; {num(v('KT01-R2'))}}} & -- & -- \\\\")
# AUROC(S1) satırı T5/H01 hücresine taşındı (aynı ölçüm iki tabloda yaşamasın; birikim-denetcisi Faz 4.2)
wt = num(v("KT01-kendall_W_ters")) + (ISARET if v("KT01-kendall_W_ters") < v("KAPI-KT01-W_ters") else "")
g.append("% ev: KT01-kendall_W_resmi, KT01-kendall_W_ters, KAPI-KT01-W_ters")
g.append(f"Kendall $W$ & {num(v('KT01-kendall_W_resmi'))} & {wt} & -- & -- \\\\")
g.append("% ev: KT01-tent_kazanir_resmi_sayisi, KT01-tent_kazanir_ters_sayisi")
g.append(f"Tent-continual $<$ BN-norm & {v('KT01-tent_kazanir_resmi_sayisi')}/15 & "
         f"{v('KT01-tent_kazanir_ters_sayisi')}/15 & -- & -- \\\\")
g.append("\\botrule")
bs = f"{v('KT01-bootstrap_tekrar'):,}".replace(",", ".")
KELIME["t4"] = tablo(
    "t4_kt01_sira",
    "KT01: resmî ve ters bozulma sırası, seed 1--3 ($n=3$, anlamlılık testi yok). Renk yalnız ön-kayıtlı karar "
    "kuralı: \\iyi{mavi kalın} = H05 koşulu sağlandı.",
    "tab:kt01", "lcccc", g, tabcolsep="4pt",
    dipnot=("Parantez içi: $\\Delta<0$ olan seed sayısı. Son satır: Tent-continual'ın BN-norm'dan iyi olduğu bozulma sayısı; Kendall $W$: seed sıralamalarının uyumu. Renkli hücreler H05'in ön-kayıtlı TUT kuralını (resmî) ve "
            "ters akış ek koşulunu (ters) val'de uygular; diğer farklar renksizdir. "
            "$^{\\ddagger}$Ön-kayıtlı beklenti aralığı dışında (Tablo~\\ref{tab:onkayit}). "
            "$\\gamma$, $\\beta$, $\\alpha$: Tent-continual $-$ BN-norm bozulma hatası farkının akış konumu ve "
            "Tent-reset $-$ BN-norm farkı üzerine regresyonu ($\\gamma$ birimi puan/konum); köşeli parantez: 15 bozulma üzerinde "
            f"{bs} bootstrap tekrarı, yüzdelik \\%95 GA. Bozulma-oracle yalnız val'de hesaplandı. "
            "BN-norm durumsuz olduğundan iki sırada aynıdır."))

# =============================================================== T5 başarısız denemeler
def ci(pre):
    return f"{num(v(pre + '_ci_alt'))}, {num(v(pre + '_ci_ust'))}"


# ön-kayıtlı kapıya göre: eşik üstü = geçti (\\iyi), altı = geçemedi (\\kotu); yön 'yuksek'
TH, TK = v("KAPI-H01-havuz"), v("KAPI-H01-k3_14")
S1 = kodla(num(v("H01-S1-AUROC_havuz")), v("H01-S1-AUROC_havuz"), TH, "yuksek")
S5 = kodla(num(v("H01-S5-AUROC_havuz")), v("H01-S5-AUROC_havuz"), TH, "yuksek")
B0 = kodla(f"{num(v('H03-B0-AUROC_havuz'))} [{ci('H03-B0-AUROC_havuz')}]", v("H03-B0-AUROC_havuz"), TH, "yuksek")
BD = kodla(num(v("H03-Bderin-AUROC_k3_14")), v("H03-Bderin-AUROC_k3_14"), TK, "yuksek")
DT = kodla(f"{v('H03-dedektor-TP')}/{v('H03-dedektor-N_sinir')}; gruplar arası "
           f"{v('H03-dedektor-TP_arasi')}/{v('H03-dedektor-N_arasi')}",
           v("H03-dedektor-TP"), I["KAPI-H04-recall_toplam"]["pay"], "yuksek")
OLD = "\\kotu{ÖLDÜR}"
g = ["\\toprule",
     "Kart & Tür & Ölçülen (ön-kayıtlı kapı) & Karar & Öğrenilen \\\\",
     "\\midrule",
     "% ev: H01-S1-AUROC_havuz, KT01-AUROC_S1_ters_havuz, H01-S5-AUROC_havuz, KAPI-H01-havuz, H01-S1-VAR, H01-S5-VAR, H01-karar",
     f"H01 & ölçüm & AUROC S1 {S1} (ters sıra {num(v('KT01-AUROC_S1_ters_havuz'))}), S5 {S5} (kapı $\\geq${num(TH)}) & İNCELE, kapandı & "
     "BN entropisi bozulma türünü ayırır, bozulma içini ayırmaz; eşik ayarı kapsam dışı \\\\",
     "% ev: H01-S5-VAR, H01-karar",
     f"H02 & seçici & koşulmadı (S5 kapısı) & {OLD} & Marjinal düzgünlüğü kaybeden stratejiyi göstermiyor \\\\",
     "% ev: H03-B0-AUROC_havuz, H03-B0-AUROC_havuz_ci_alt, H03-B0-AUROC_havuz_ci_ust, H03-Bderin-AUROC_k3_14, KAPI-H01-havuz, KAPI-H01-k3_14, H03-karar_A",
     f"H03-A & ölçüm & AUROC B0 {B0}; Bderin k3--14 {BD} (kapı $\\geq${num(TK)}) & \\kotu{{YOK}} & "
     "Katman-0 kayması ters yönlü; derin kayma akış ortasında zayıf \\\\",
     "% ev: H03-dedektor-TP, H03-dedektor-N_sinir, H03-dedektor-TP_arasi, H03-dedektor-N_arasi, H03-dedektor-FP, KAPI-H04-recall_toplam, KAPI-H04-recall_arasi, H03-karar_B",
     f"H03-B & ölçüm & sınır tespiti {DT} (kapı {v('KAPI-H04-recall_toplam')}, {v('KAPI-H04-recall_arasi')}); YP {v('H03-dedektor-FP')} & \\kotu{{GEÇMEDİ}} & "
     "Niloy vd.'nin~\\cite{niloy_2024_restoration} z-skor kuralı, yazarların parametreleriyle katman-0 kaynak-KL serisine uyarlandığında "
     "sınırların çoğunu kaçırıyor \\\\",
     "% ev: H03-H04_kapisi",
     f"H04 & seçici & koşulmadı (H03-B kapısı) & {OLD} & Kayma tespitli reset için güvenilir sınır sinyali yok \\\\",
     "% ev: (H03c-sonuc.md; sayı yok)",
     "H03c & ölçüm & koşulmadı (kaynak verisi gerekir) & kapsam dışı & Source-free ayar korundu \\\\",
     "% ev: (H04b-sonuc.md; sayı yok)",
     f"H04b & seçici & koşulmadı (H03c ön koşulu) & {OLD} & -- \\\\",
     "\\botrule"]
X = ">{\\raggedright\\arraybackslash}X"
KELIME["t5"] = tablo(
    "t5_basarisiz_denemeler",
    "Başarısız ve koşulmayan hipotez kartları (val, seed 1--3). Renk: \\iyi{mavi kalın}/\\kotu{kırmızı eğik} = "
    "ön-kayıtlı kapıyı geçen/geçemeyen ölçüm.",
    "tab:basarisiz", f"@{{}}l l {X} l {X}@{{}}", g, x=True,
    dipnot=("AUROC: batch sinyalinin ``Tent-continual bu bozulmada BN-norm'dan iyi'' hedefini ayırma gücü (45 küme, "
            "bootstrap; ters sıra için güven aralığı hesaplanmadı). YP: yanlış pozitif. Kartlar koşumdan önce yazıldı; kapılar kart metnindedir."))

# =============================================================== T6 deney kaydı
SATIR6 = [("K1--K3 duman", "kurulum ve kapı dumanları", "DUMAN", "kapılar geçti", None),
          ("K3 replikasyon", "Source, BN-norm, Tent-reset, Tent-continual", "K3", "3 yeşil, 1 sarı", None),
          ("Tur 1", "H01, H02 (offline); H03; H04", "TUR1", "4 kart kapandı", "kotu"),
          ("Tur 2", "H05 (offline), KT01; H03c, H04b koşulmadı", "TUR2", "H05 tutuldu", "iyi"),
          ("D01 + A01", "seed 4--7 doğrulaması; A01 (offline)", "D01", "doğrulandı", "iyi")]
g = ["\\toprule",
     "Aşama & Kart / iş & Koşum (tam) & GPU [sa] & Geçersiz & Sonuç \\\\",
     "\\midrule"]
for ad, kart, kod, sonuc, renk in SATIR6:
    b = f"LOG-{kod}"
    gec = v(b + "-gecersiz")
    gech = str(gec) if gec == 0 else f"\\kotu{{{gec}}}"
    son = sonuc if renk is None else f"\\{renk}{{{sonuc}}}"
    g.append(f"% ev: {b}-kosum_gecerli, {b}-kosum_tam, {b}-gpu_saat, {b}-gecersiz")
    g.append(f"{ad} & {kart} & {v(b + '-kosum_gecerli')} ({v(b + '-kosum_tam')}) & {num(v(b + '-gpu_saat'))} & "
             f"{gech} & {son} \\\\")
g.append("% ev: LOG-test_kilidi_acilis")
g.append(f"K5 test & tek açılış ({v('LOG-test_kilidi_acilis')} kez), offline & -- & -- & 0 & \\iyi{{Çıkış A}} \\\\")
tam_top = sum(v(f"LOG-{k}-kosum_tam") for _, _, k, _, _ in SATIR6)
g += ["\\midrule",
      "% ev: LOG-toplam-kosum_gecerli, LOG-toplam-gpu_saat, LOG-toplam-gecersiz, LOG-*-kosum_tam",
      f"Toplam & & {v('LOG-toplam-kosum_gecerli')} ({tam_top}) & {num(v('LOG-toplam-gpu_saat'))} & "
      f"\\kotu{{{v('LOG-toplam-gecersiz')}}} & \\\\",
      "\\botrule"]
KELIME["t6"] = tablo(
    "t6_deney_kaydi",
    "Deney kaydı: aşama başına damgalı koşumlar ve GPU süresi. Renk: \\iyi{mavi kalın}/\\kotu{kırmızı eğik} = "
    "olumlu/olumsuz karar ya da geçersiz koşum.",
    "tab:deneykaydi", f"@{{}}l {X} c c c l@{{}}", g, x=True,
    dipnot=(f"GPU süresi geçerli koşumların duvar saatidir (RTX 3050 Laptop, 4 GB). Günlük bütçe sayacı geçersizler dahil "
            f"{num(v('LOG-gunluk-butce_toplam'))}/{v('LOG-gunluk-butce_ust')} GPU-saat, {v('LOG-gunluk-tur_sayisi')}/"
            f"{v('LOG-gunluk-tur_ust')} tur. Offline analizler (H01, H05, A01, K5) yalnız CPU kullandı."))

# =============================================================== T7 ön-kayıt ↔ ölçüm (Ek; hakem B10)
# Satırlar ön-kayıtlı kart metinlerinden (KAPI-* kayıtları, kaynak_konum = kart satırı) ve val ölçümlerinden kurulur.
# Durum KODLA atanır: kural sağlandı → \iyi; kural sağlanmadı ya da beklenti/plan dışı → \kotu; beklenti içinde → düz.
def mnum(x, nd=2):
    """math mode içinde kullanılacak sayı ($...$ içinde '-' eksi işaretidir)."""
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def aralik(a, b):
    return f"[{num(v(a))}, {num(v(b))}]"


def icinde(x, a, b):
    return v(a) <= x <= v(b)


IC, DIS = "içinde", "\\kotu{dışında}"
R7 = []  # (kart, kural metni, ölçülen metni, durum metni, ev id listesi)
d3 = v("VAL-RESMI3-DER-H05r_vs_norm-delta")
R7.append(("H05", f"Beklenen etki: $\\Delta$ (H05 $-$ BN-norm, seed 1--3) $\\in$ {aralik('KAPI-H05-beklenti_alt', 'KAPI-H05-beklenti_ust')}",
           num(d3), IC if icinde(d3, "KAPI-H05-beklenti_alt", "KAPI-H05-beklenti_ust") else "\\kotu{dışında (daha iyi)}",
           ["KAPI-H05-beklenti_alt", "KAPI-H05-beklenti_ust", "VAL-RESMI3-DER-H05r_vs_norm-delta"]))
tut = d3 <= v("KAPI-H05-TUT_delta") and v("VAL-RESMI3-DER-H05r_vs_norm-neg") == 3 and v("H05-K-ort") <= v("KAPI-H05-TUT_K")
R7.append(("H05", f"TUT: ort $\\Delta\\le{mnum(v('KAPI-H05-TUT_delta'))}$, 3/3 seed $\\Delta<0$, ort $K\\le{mnum(v('KAPI-H05-TUT_K'))}$",
           f"{num(d3)}; {v('VAL-RESMI3-DER-H05r_vs_norm-neg')}/3; $K$ = {num(v('H05-K-ort'))}",
           "\\iyi{TUT}" if tut else "\\kotu{TUT değil}",
           ["KAPI-H05-TUT_delta", "KAPI-H05-TUT_K", "VAL-RESMI3-DER-H05r_vs_norm-neg", "H05-K-ort"]))
d7, d47 = v("VAL-STAT-H05_vs_norm_tum-delta"), v("VAL-STAT-H05_vs_norm_yeni-delta")
asildi = min(d7, d47) < v("PROT-H05_onkayit_tavan")
R7.append(("H05", f"``Görülmemiş iyi'' eşiği: $\\Delta<{mnum(v('PROT-H05_onkayit_tavan'))}$ $\\Rightarrow$ İNCELE",
           f"seed 1--7: {num(d7)}; seed 4--7: {num(d47)}", "\\kotu{eşik aşıldı}" if asildi else "aşılmadı",
           ["PROT-H05_onkayit_tavan", "VAL-STAT-H05_vs_norm_tum-delta", "VAL-STAT-H05_vs_norm_yeni-delta"]))
ks = [v(f"VAL-SEED-H05_k3_14-S{s}") for s in (1, 2, 3)]
ayr = all(k <= v("KAPI-H05-ayrisma_K") for k in ks)
R7.append(("H05", f"``Konumdan ayrışmış kazanç'' etiketi: 3/3 seed $K_s\\le{mnum(v('KAPI-H05-ayrisma_K'))}$",
           " / ".join(num(k) for k in ks), "verildi" if ayr else "\\kotu{etiket verilmez}",
           ["KAPI-H05-ayrisma_K"] + [f"VAL-SEED-H05_k3_14-S{s}" for s in (1, 2, 3)]))
dk = v("VAL-RESMI3-DER-H05r_vs_konum-delta")
R7.append(("H05", "Beklenti: H05, konum-yalnız kontrolden kötü (seed 1--3)",
           f"{num(dk)} ({v('VAL-RESMI3-DER-H05r_vs_konum-neg')}/3 $\\Delta<0$)",
           "tuttu" if dk > 0 else "\\kotu{tutmadı}", ["VAL-RESMI3-DER-H05r_vs_konum-delta", "VAL-RESMI3-DER-H05r_vs_konum-neg"]))
R7.append(("H05", "Ablasyon (c): iki modelli çevrimiçi duman (süre, bellek)", "koşulmadı", "\\kotu{plandan sapma}", []))
x = v("KT01-val_tc_ters-ort")
R7.append(("KT01", f"Tent-continual ters akış val [\\%] $\\in$ {aralik('KAPI-KT01-tc_ters_alt', 'KAPI-KT01-tc_ters_ust')}",
           num(x), IC if icinde(x, "KAPI-KT01-tc_ters_alt", "KAPI-KT01-tc_ters_ust") else DIS,
           ["KAPI-KT01-tc_ters_alt", "KAPI-KT01-tc_ters_ust", "KT01-val_tc_ters-ort"]))
ort = [v(f"KT01-butunluk-jpeg_ortusme-S{s}") for s in (1, 2, 3)]
saglandi = min(ort) >= v("KT01-butunluk_esik")
assert saglandi == (not v("KT01-butunluk-GECERSIZ_bayragi"))
R7.append(("KT01", f"Bütünlük: ters akışın ilk bozulmasında (jpeg compression) Tent-reset'le tahmin örtüşmesi $\\ge{v('KT01-butunluk_esik')}$",
           " / ".join(f"{o:.4f}" for o in ort),
           "sağlandı" if saglandi else "\\kotu{sağlanmadı}; geçerli sayıldı (Bölüm~\\ref{sec:sinirliliklar})",
           ["KT01-butunluk_esik"] + [f"KT01-butunluk-jpeg_ortusme-S{s}" for s in (1, 2, 3)] + ["KT01-butunluk-GECERSIZ_bayragi"]))
for ad, kid, a, b in [("$\\gamma$ (konum)", "KT01-gamma", "KAPI-KT01-gamma_alt", "KAPI-KT01-gamma_ust"),
                      ("$\\beta$ (bozulma türü)", "KT01-beta", "KAPI-KT01-beta_alt", "KAPI-KT01-beta_ust")]:
    R7.append(("KT01", f"{ad} $\\in$ {aralik(a, b)}", num(v(kid)), IC if icinde(v(kid), a, b) else DIS, [a, b, kid]))
x = v("KT01-tent_kazanir_ters_sayisi")
R7.append(("KT01", f"Ters akışta Tent-continual $<$ BN-norm: {v('KAPI-KT01-tent_kazanir_alt')}--{v('KAPI-KT01-tent_kazanir_ust')} bozulma",
           f"{x}", IC if icinde(x, "KAPI-KT01-tent_kazanir_alt", "KAPI-KT01-tent_kazanir_ust") else DIS,
           ["KAPI-KT01-tent_kazanir_alt", "KAPI-KT01-tent_kazanir_ust", "KT01-tent_kazanir_ters_sayisi"]))
x = v("KT01-AUROC_S1_ters_havuz")
R7.append(("KT01", f"AUROC (S1), ters akış $\\in$ {aralik('KAPI-KT01-auroc_alt', 'KAPI-KT01-auroc_ust')}",
           num(x), IC if icinde(x, "KAPI-KT01-auroc_alt", "KAPI-KT01-auroc_ust") else DIS,
           ["KAPI-KT01-auroc_alt", "KAPI-KT01-auroc_ust", "KT01-AUROC_S1_ters_havuz"]))
x = v("KT01-konum_yalniz_ters_dn")
hk = ("sıradan bağımsız" if x <= v("KAPI-KT01-konum_kural_ust") else
      "tür $\\times$ konum" if x >= v("KAPI-KT01-konum_kural_alt") else "belirsiz")
R7.append(("KT01", f"Konum-yalnız ters $\\Delta_n$ $\\in$ {aralik('KAPI-KT01-konum_dn_alt', 'KAPI-KT01-konum_dn_ust')}",
           num(x), (IC if icinde(x, "KAPI-KT01-konum_dn_alt", "KAPI-KT01-konum_dn_ust") else DIS) + f"; kural (iii): {hk}",
           ["KAPI-KT01-konum_dn_alt", "KAPI-KT01-konum_dn_ust", "KAPI-KT01-konum_kural_ust", "KAPI-KT01-konum_kural_alt",
            "KT01-konum_yalniz_ters_dn"]))
x = v("KT01-oracle_ters_dn")
R7.append(("KT01", f"Bozulma-oracle ters $\\Delta_n$ $\\in$ {aralik('KAPI-KT01-oracle_dn_alt', 'KAPI-KT01-oracle_dn_ust')}",
           num(x), IC if icinde(x, "KAPI-KT01-oracle_dn_alt", "KAPI-KT01-oracle_dn_ust") else DIS,
           ["KAPI-KT01-oracle_dn_alt", "KAPI-KT01-oracle_dn_ust", "KT01-oracle_ters_dn"]))
x = v("KT01-konumdan_bagimsiz_pay_ters")
R7.append(("KT01", f"Konumdan bağımsız pay (ters) $\\in$ {aralik('KAPI-KT01-pay_alt', 'KAPI-KT01-pay_ust')}; "
                   f"$\\ge{mnum(v('KAPI-KT01-pay_kural'))}$ ise resmî sıradaki pay sıraya özgü",
           num(x), (IC if icinde(x, "KAPI-KT01-pay_alt", "KAPI-KT01-pay_ust") else DIS) +
           ("; sıraya özgü" if x >= v("KAPI-KT01-pay_kural") else ""),
           ["KAPI-KT01-pay_alt", "KAPI-KT01-pay_ust", "KAPI-KT01-pay_kural", "KT01-konumdan_bagimsiz_pay_ters"]))
x = v("KT01-rho_std_kters")
h1a = v("KT01-varyans_hukum").startswith("H1a desteklendi")
R7.append(("KT01", f"H1a: $\\rho$(seed std, ters konum) $\\ge{mnum(v('KAPI-KT01-rho_std_k'))}$ ve iki std koşulu",
           num(x), "\\iyi{H1a desteklendi}" if h1a else "\\kotu{H1a desteklenmedi}",
           ["KAPI-KT01-rho_std_k", "KT01-rho_std_kters", "KT01-varyans_hukum"]))
x = v("KT01-kendall_W_ters")
R7.append(("KT01", f"Kendall $W$ (ters) $\\ge{mnum(v('KAPI-KT01-W_ters'))}$", num(x), IC if x >= v("KAPI-KT01-W_ters") else DIS,
           ["KAPI-KT01-W_ters", "KT01-kendall_W_ters"]))
x = v("VAL-TERS-DER-H05t_vs_norm-delta")
R7.append(("KT01", "H05 ek koşulu: ters akışta ort $\\Delta>0$ $\\Rightarrow$ İNCELE",
           f"{num(x)} ({v('VAL-TERS-DER-H05t_vs_norm-neg')}/3 $\\Delta<0$)", "\\iyi{TUT korunur}" if x <= 0 else "\\kotu{İNCELE}",
           ["VAL-TERS-DER-H05t_vs_norm-delta", "VAL-TERS-DER-H05t_vs_norm-neg", "KT01-H05_ters_karar"]))
nn = v("VAL-STAT-H05_vs_norm_yeni-neg")
dog = d47 <= v("KAPI-D01-dogrulandi") and nn == 4
assert dog == (v("VAL-D01_karar") == "DOĞRULANDI")
R7.append(("D01", f"DOĞRULANDI: seed 4--7 ort $\\Delta\\le{mnum(v('KAPI-D01-dogrulandi'))}$ ve 4/4 seed $\\Delta<0$",
           f"{num(d47)} ({nn}/4)", "\\iyi{DOĞRULANDI}" if dog else "\\kotu{doğrulanmadı}",
           ["KAPI-D01-dogrulandi", "VAL-STAT-H05_vs_norm_yeni-delta", "VAL-STAT-H05_vs_norm_yeni-neg", "VAL-D01_karar"]))
mn = v("R01-B9-min_H05_eksi_oracle")
R7.append(("D01", f"Kırmızı bayrak: bir seed'de H05 $<$ bozulma-oracle $-$ {num(v('KAPI-D01-kirmizi_bayrak'))}$^{{\\ast}}$",
           f"en küçük fark {num(mn)}", "\\iyi{bayrak yok}" if mn >= -v("KAPI-D01-kirmizi_bayrak") else "\\kotu{bayrak}",
           ["KAPI-D01-kirmizi_bayrak", "R01-B9-min_H05_eksi_oracle"]))
b = "VAL-STAT-A01a_vs_H05_tum"
poz = sum(v(f"{b}-dS{s}") > 0 for s in range(1, 8))
a01 = v(b + "-delta") >= v("KAPI-A01a-marj") and poz >= v("KAPI-A01a-seed")
assert a01 == (v("VAL-A01a_hukum") == "entropi sıralaması gerekli")
R7.append(("A01a", f"ort (A01a $-$ H05) $\\ge{mnum(v('KAPI-A01a-marj'))}$ ve $\\ge${v('KAPI-A01a-seed')}/7 seed pozitif",
           f"{num(v(b + '-delta'))} ({poz}/7)", "\\iyi{entropi sıralaması gerekli}" if a01 else "\\kotu{oran yeterli}",
           ["KAPI-A01a-marj", "KAPI-A01a-seed", b + "-delta"] + [f"{b}-dS{s}" for s in range(1, 8)] + ["VAL-A01a_hukum"]))
b = "VAL-STAT-A01b_vs_H05_tum"
R7.append(("A01b", "maxp seçici yalnız raporlanır; ana yöntem değişmez", f"{num(v(b + '-delta'))} ({v(b + '-neg')}/7 $\\Delta<0$)",
           "raporlandı", [b + "-delta", b + "-neg"]))
g = ["\\toprule", "Kart & Ön-kayıtlı beklenti ya da kural & Ölçülen (val) & Durum \\\\", "\\midrule"]
onceki = None
for kart, kural, olc, dur, ev in R7:
    if onceki is not None and kart[:3] != onceki[:3]:
        g.append("\\midrule")
    onceki = kart
    g.append(f"% ev: {', '.join(ev) if ev else '(H05.md satır 25; ölçüm yok)'}")
    g.append(f"{kart} & {kural} & {olc} & {dur} \\\\")
g.append("\\botrule")
KELIME["t7"] = tablo(
    "t7_onkayit_olcum",
    "Ön-kayıtlı beklentiler ve karar kuralları ile val ölçümleri. Renk: \\iyi{mavi kalın} = kural sağlandı; "
    "\\kotu{kırmızı eğik} = kural sağlanmadı ya da beklentiden/plandan sapma.",
    "tab:onkayit", f"@{{}}l {X} >{{\\raggedright\\arraybackslash}}p{{0.17\\textheight}} >{{\\raggedright\\arraybackslash}}p{{0.17\\textheight}}@{{}}",
    g, x=True, yan=True,
    dipnot=("H05 ve KT01 kartları seed 1--3 keşif koşumlarından sonra, D01 ve A01 kartları test açılmadan önce yazıldı. "
            "$\\Delta$: H05 $-$ BN-norm [puan]; $K_s$: akış konumu 3--14 bozulmalarının $\\Delta$ katkısı; "
            "$\\Delta_n$: BN-norm'a göre fark. $^{\\ast}$Seed-eşli bozulma-oracle ile, test açıldıktan sonra yalnız val'de denetlendi."))

print(json.dumps(KELIME, ensure_ascii=False))
