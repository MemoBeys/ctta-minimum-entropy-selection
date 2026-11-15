# -*- coding: utf-8 -*-
# [public repository] Original manuscript-pipeline script (Turkish identifiers). Only lines tagged 'public-repo' were changed (paths).
# Original SHA-256: 278194360349556fc75704ce52d0d76be8d508ac345541dee305a78481551c21
"""Hero chart verisi + önizleme TikZ'i (Faz 1).
Sayılar: yalnız analiz/stats_audit_out.json (Tablo 1 kaynağı). Örnekler: figures/data/f0_ornekler.json (f0_ornek_cek.py).
Çıktı: figures/data/f0_hero_seed.dat, f0_hero_ozet.dat, f0_hero_ref.dat; figures/f0_serit.tex (A şeridi), f0_grid.tex (B paneli).
GA: seed düzeyinde t-tabanlı %95 (n=7; Source n=3, std≈0, deterministik).
"""
import json, math, os  # public-repo
from pathlib import Path
from scipy import stats

WS_M = Path(os.environ.get("TTA_PAPER_WS", Path(__file__).resolve().parents[2]))  # public-repo
J = json.loads((WS_M / "analiz" / "stats_audit_out.json").read_text())["tablo3"]
DATA = WS_M / "figures" / "data"
YONT = [("Source", "SRC"), ("BN-norm", "N"), ("Tent-continual", "T"), ("H05", "H05")]


def ga(x):
    n = len(x); m = sum(x) / n
    if n < 2: return m, 0.0
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    return m, stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)


with open(DATA / "f0_hero_seed.dat", "w") as f:
    f.write("col seed err\n")
    for c, (ad, _) in enumerate(YONT, 1):
        for s, v in enumerate(J[ad]["test"]["seed"], 1):
            f.write(f"{c} {s} {v:.4f}\n")
with open(DATA / "f0_hero_ozet.dat", "w") as f:
    f.write("col n ort ga\n")
    for c, (ad, _) in enumerate(YONT, 1):
        m, h = ga(J[ad]["test"]["seed"])
        assert abs(m - J[ad]["test"]["ort"]) < 1e-3, ad
        f.write(f"{c} {len(J[ad]['test']['seed'])} {m:.4f} {h:.4f}\n")
with open(DATA / "f0_hero_ref.dat", "w") as f:
    f.write("ad ort\n")
    f.write(f"tent_reset {J['Tent-reset']['test']['ort']:.4f}\nornek_oracle {J['Ornek-oracle']['test']['ort']:.4f}\n")
print("veri yazıldı:", {ad: round(J[ad]['test']['ort'], 2) for ad, _ in YONT},
      "TR", round(J['Tent-reset']['test']['ort'], 2), "OO", round(J['Ornek-oracle']['test']['ort'], 2))

# --- Görüntü düğümleri
O = json.loads((DATA / "f0_ornekler.json").read_text())["ornekler"]
KIS = {"airplane": "plane", "automobile": "car"}
BKIS = {"gaussian_noise": "gauss.", "shot_noise": "shot", "impulse_noise": "impulse", "defocus_blur": "defocus",
        "glass_blur": "glass", "motion_blur": "motion", "zoom_blur": "zoom", "snow": "snow", "frost": "frost",
        "fog": "fog", "brightness": "bright.", "contrast": "contrast", "elastic_transform": "elastic",
        "pixelate": "pixel.", "jpeg_compression": "jpeg"}
KAT = {"i": "(i)", "ii": "(ii)", "iii": "(iii)"}


def k(x): return KIS.get(x, x)


BN_S, T_S = r"$\circ$", r"$\triangle$"          # grafikteki işaretlerle aynı (BN-norm ○, Tent-continual △)
FNT = r"\fontsize{5.0}{5.7}\selectfont"


def hucre(o, x, y, w, kat_yaz=False):
    """Bir örnek: görüntü + metin. H05'in seçtiği satır kalın ve ✓ (mavi) / ✗ (kırmızı) ile işaretli."""
    if o.get("yok"):
        return f"\\node[font=\\tiny] at ({x},{y - w / 2}) {{n/a}};\n"
    isr = r"\textcolor{iyiRenk}{\ding{51}}" if o["h05_dogru"] else r"\textcolor{kotuRenk}{\ding{55}}"
    bn = f"{BN_S}\\,{k(o['bn'])} {o['bn_ent']:.2f}".replace(" 0.", " .").replace(" 1.", " 1.")
    tt = f"{T_S}\\,{k(o['tent'])} {o['tent_ent']:.2f}".replace(" 0.", " .")
    renk = "iyiRenk" if o["h05_dogru"] else "kotuRenk"          # H05'in seçtiği satır: renk + simge (kalın değil; genişlik)
    if o["h05_secim"] == "BN": bn = f"\\textcolor{{{renk}}}{{{bn}}}" + isr
    else: tt = f"\\textcolor{{{renk}}}{{{tt}}}" + isr
    ust = f"\\textit{{{BKIS[o['bozulma']]}}}" + (f" {KAT[o['kat']]}" if kat_yaz else "")
    return (f"\\node[inner sep=0, anchor=north] (im) at ({x},{y}) "
            f"{{\\includegraphics[width={w}cm]{{\\figyol/img/{o['png']}}}}};\n"
            f"\\node[anchor=north, font={FNT}, align=center, inner sep=0.8pt] at (im.south) "
            f"{{{ust}\\\\\\textsc{{{k(o['y'])}}}\\\\{bn}\\\\{tt}}};\n")


GR = ["Noise", "Blur", "Weather", "Digital"]
# ---- A şeridi: 12 görüntü (grup × kategori, ilk örnekler), akış sırasında; metin genişliği 16.0 cm
ilk = [o for o in O if o.get("no", 1) == 1]
w, dx, gap = 1.0, 1.29, 0.09
s = "% üretici: figures/scripts/f0_hero.py — veri figures/data/f0_ornekler.json (kural analiz/gorsel_secim_kurali.md)\n"
X = lambda j: j * dx + (j // 3) * gap
for j, o in enumerate(ilk):
    s += hucre(o, X(j), 0, w, kat_yaz=True)
for g, ad in enumerate(GR):
    x0, x1 = X(3 * g) - w / 2, X(3 * g + 2) + w / 2
    s += (f"\\draw[gray!60, line width=0.5pt] ({x0},0.13) -- ({x0},0.22) -- ({x1},0.22) -- ({x1},0.13);\n"
          f"\\node[font=\\scriptsize, fill=white, inner sep=1pt] at ({(x0 + x1) / 2},0.22) {{{ad}}};\n")
(WS_M / "figures" / "f0_serit.tex").write_text(s)

# ---- B paneli: 4 satır (grup) × 6 sütun (kategori × 2)
s = "% üretici: figures/scripts/f0_hero.py — veri figures/data/f0_ornekler.json (kural analiz/gorsel_secim_kurali.md)\n"
w, dx, dy, gap = 1.22, 1.62, 2.42, 0.42
XB = lambda kk, n: (kk * 2 + n - 1) * dx + kk * gap
for g, ad in enumerate(GR):
    s += f"\\node[rotate=90, font=\\scriptsize] at (-0.95,{-g * dy - w / 2}) {{{ad}}};\n"
    for kk, kat in enumerate(("i", "ii", "iii")):
        for n in (1, 2):
            o = next(o for o in O if o["grup"] == ad and o["kat"] == kat and (o.get("no") == n or o.get("yok")))
            s += hucre(o, XB(kk, n), -g * dy, w)
bas = [r"\textbf{(i)} Tent-continual wrong, BN-norm right; H05 keeps BN-norm",
       r"\textbf{(ii)} BN-norm wrong, Tent-continual right; H05 takes Tent-continual",
       r"\textbf{(iii)} failure: the lower entropy points to the wrong strategy"]
for kk, b in enumerate(bas):
    s += f"\\node[font=\\fontsize{{6.5}}{{7.5}}\\selectfont, align=center, text width=3.3cm, anchor=south] at ({(XB(kk, 1) + XB(kk, 2)) / 2},0.08) {{{b}}};\n"
(WS_M / "figures" / "f0_grid.tex").write_text(s)
print("TikZ yazıldı: figures/f0_serit.tex, figures/f0_grid.tex")

# ---- Grafik (sayılar JSON'dan; elle sayı yok)
TR, OO = J["Tent-reset"]["test"]["ort"], J["Ornek-oracle"]["test"]["ort"]
SRC, H = J["Source"]["test"]["ort"], J["H05"]["test"]["ort"]
dBN, dTC = J["BN-norm"]["test"]["ort"] - H, J["Tent-continual"]["test"]["ort"] - H
MK = {2: "gray!65!black, mark=o, mark size=1.6pt", 3: "gray!65!black, mark=triangle, mark size=1.9pt",
      4: "iyiRenk, mark=diamond*, mark size=2.2pt"}
SEED = r"\figyol/data/f0_hero_seed.dat"; OZ = r"\figyol/data/f0_hero_ozet.dat"
F6 = r"\fontsize{6.3}{7.2}\selectfont"


def seed_ve_ga(pos, yatay):
    s = ""
    ex = (lambda e: f"y expr={{{e}}}, x=err") if yatay else (lambda e: f"x expr={{{e}}}, y=err")
    # eşli seed çizgileri: BN → TC → H05 (aynı seed; noktalarla aynı titreşim)
    AD = {2: "BN-norm", 3: "Tent-continual", 4: "H05"}
    for sd in range(7):
        pts = []
        for c in (2, 3, 4):
            u = pos[c] + 0.05 * (sd + 1 - 4); v = J[AD[c]]["test"]["seed"][sd]
            pts.append(f"(axis cs:{v},{u:.3f})" if yatay else f"(axis cs:{u:.3f},{v})")
        s += f"\\draw[gray!45, line width=0.35pt] {' -- '.join(pts)};\n"
    for c in (2, 3, 4):
        jit = ex(str(pos[c]) + r"+0.05*(\thisrow{seed}-4)")
        s += (f"\\addplot[only marks, {MK[c]}] table[{jit}, "
              f"restrict expr to domain={{\\thisrow{{col}}}}{{{c}:{c}}}] {{{SEED}}};\n")
        o = -0.32 if yatay else 0.32
        d = "x" if yatay else "y"
        tab = (f"y expr={{{pos[c]}{o:+}}}, x=ort, x error=ga" if yatay else f"x expr={{{pos[c]}{o:+}}}, y=ort, y error=ga")
        s += (f"\\addplot[{MK[c].split(',')[0]}, mark={'|' if yatay else '-'}, mark size=3.2pt, line width=1.2pt, "
              f"error bars/.cd, {d} dir=both, {d} explicit, error mark={'|' if yatay else '-'}, "
              f"error bar style={{line width=1.2pt}}] table[{tab}, restrict expr to domain={{\\thisrow{{col}}}}{{{c}:{c}}}] {{{OZ}}};\n")
    return s


def grafik_A():
    pos = {2: 3, 3: 2, 4: 1}
    s = (r"""% üretici: figures/scripts/f0_hero.py; sayılar analiz/stats_audit_out.json (Tablo 1)
\begin{axis}[width=11.8cm, height=2.9cm, scale only axis, xmin=13.8, xmax=21.6, ymin=0.4, ymax=4.45,
  ytick={1,2,3,4}, yticklabels={\textbf{\textcolor{iyiRenk}{H05 (min-entropy)}}, Tent-continual, BN-norm, Source},
  xlabel={Test error [\%]\quad (dots: 7 seeds, thin lines: same seed; bars: mean and 95\% CI)},
  xtick={14,15,...,21}, xmajorgrids, grid style={gray!18}, tick label style={font=\footnotesize},
  label style={font=\footnotesize}, clip=false, axis line style={gray!60}]
""")
    for val, ad in ((OO, "sample-level oracle (uses labels)"), (TR, "Tent-reset (knows corruption boundaries)")):
        s += (f"\\draw[gray!60, dashed, line width=0.7pt] (axis cs:{val},0.4) -- (axis cs:{val},4.45);\n"
              f"\\node[font={F6}, text=gray!55!black, align=center, anchor=south] at (axis cs:{val},4.45) "
              f"{{{ad}: {val:.2f}\\\\informed reference, not a competitor}};\n")
    s += (f"\\draw[-latex, gray!65!black, line width=0.7pt] (axis cs:20.55,4) -- (axis cs:21.55,4);\n"
          f"\\node[font={F6}, anchor=east, fill=white, inner sep=1pt] at (axis cs:20.5,4) {{no adaptation: {SRC:.2f}\\,\\% (off scale)}};\n")
    s += seed_ve_ga(pos, True)
    s += (f"\\node[font={F6}, text=iyiRenk, align=left, anchor=west] at (axis cs:14.55,1.0) "
          f"{{$-${dBN:.2f} pp vs BN-norm\\\\$-${dTC:.2f} pp vs Tent-continual\\\\lower than both in 7/7 seeds}};\n")
    return s + "\\end{axis}\n"


def grafik_B():
    pos = {2: 1, 3: 2, 4: 3}
    s = (r"""% üretici: figures/scripts/f0_hero.py; sayılar analiz/stats_audit_out.json (Tablo 1)
\begin{axis}[width=5.6cm, height=5.6cm, scale only axis, xmin=0.45, xmax=3.6, ymin=13.8, ymax=22.3,
  xtick={1,2,3}, xticklabels={BN-norm, Tent-cont., \textbf{\textcolor{iyiRenk}{H05}}},
  ylabel={Test error [\%]}, ytick={14,15,...,21}, ymajorgrids, grid style={gray!18},
  tick label style={font=\footnotesize}, label style={font=\footnotesize}, clip=false, axis line style={gray!60}]
""")
    for val, ad, an in ((OO, "sample-level oracle (labels)", "south west"), (TR, "Tent-reset (boundaries)", "north west")):
        s += (f"\\draw[gray!60, dashed, line width=0.7pt] (axis cs:0.45,{val}) -- (axis cs:3.6,{val});\n"
              f"\\node[font={F6}, text=gray!55!black, align=left, anchor={an}, inner sep=1.5pt] at (axis cs:0.47,{val}) "
              f"{{{ad}: {val:.2f}\\\\informed reference, not a competitor}};\n")
    s += (f"\\node[font={F6}, anchor=north east, align=right, inner sep=1.5pt] at (axis cs:3.58,22.3) "
          f"{{Source (no adaptation): {SRC:.2f}\\,\\% $\\uparrow$ off scale}};\n")
    s += seed_ve_ga(pos, False)
    s += (f"\\node[font={F6}, text=iyiRenk, align=center, anchor=north] at (axis cs:2.9,{H - 0.95:.2f}) "
          f"{{$-${dBN:.2f} pp vs BN-norm\\\\$-${dTC:.2f} pp vs Tent-cont.\\\\7/7 seeds}};\n")
    return s + "\\end{axis}\n"


(WS_M / "figures" / "f0_grafik_A.tex").write_text(grafik_A())
(WS_M / "figures" / "f0_grafik_B.tex").write_text(grafik_B())
print("grafik TikZ: figures/f0_grafik_A.tex, f0_grafik_B.tex")


# ---- Seçenek A: tam şekil gövdesi (şerit + akış oku + grafik); main_en.tex bunu \input eder
(WS_M / "figures" / "f0_hero_A.tex").write_text(
    "% üretici: figures/scripts/f0_hero.py (Seçenek A, kullanıcı onayı 2026-11-15)\n"
    "\\begin{tikzpicture}\n"
    "\\begin{scope}\\input{\\figyol/f0_serit.tex}\\end{scope}\n"
    "\\draw[-latex, gray!70, line width=0.6pt] (-0.5,0.62) -- (14.95,0.62) node[midway, above, font=\\scriptsize, "
    "text=gray!60!black] {continual stream (official order; one model, no resets) $\\longrightarrow$};\n"
    "\\begin{scope}[yshift=-6.0cm, xshift=2.35cm]\\input{\\figyol/f0_grafik_A.tex}\\end{scope}\n"
    "\\end{tikzpicture}\n")
print("şekil gövdesi: figures/f0_hero_A.tex")

# ---- paper/figures/ kopyası (makale derlemesi yalnız buradan okur; diğer şekillerin .dat kopyalarıyla aynı düzen)
import shutil
PF = WS_M / "paper" / "figures"
(PF / "img").mkdir(parents=True, exist_ok=True)
for ad in ("f0_hero_A.tex", "f0_serit.tex", "f0_grafik_A.tex"):
    shutil.copy2(WS_M / "figures" / ad, PF / ad)
for ad in ("f0_hero_seed.dat", "f0_hero_ozet.dat"):
    shutil.copy2(DATA / ad, PF / "data" / ad)
for o in ilk:
    if not o.get("yok"):
        shutil.copy2(WS_M / "figures" / "img" / o["png"], PF / "img" / o["png"])
print("paper/figures kopyalandı:", len(ilk), "görüntü")
