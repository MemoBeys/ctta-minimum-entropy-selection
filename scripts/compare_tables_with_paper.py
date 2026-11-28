#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""compare_tables_with_paper.py -- cell-by-cell comparison of the regenerated tables (outputs/tables/*.md) with the
LaTeX tables of the manuscript (Tables 1-2 of the main text, Tables S1-S10 of the supplement).

For every table the LaTeX tabular is located by its \\label, split into header, rows and cells (\\multicolumn is
expanded; full-width \\multicolumn rows are section headings and are skipped), and so is the Markdown table.
Rows are matched by their label (first column(s), normalized text; a label that occurs twice is matched by its
occurrence order), columns by their header text. For every matched cell the sequence of numbers is compared as
printed: same digits, same rounding, same sign (formatting differences such as $-$ vs. "−", \\,$\\pm$ vs. "±",
$5.1\\times10^{-4}$ vs. 5.1e-4, footnote marks and colour macros are normalized away). Reported as differences:
paper rows or columns missing from the regenerated table, extra regenerated rows or columns, and cells whose numbers
differ. Columns that hold descriptive text or values that are not computed from the runs (literature values,
decisions, lessons; see the README map) are listed as "not compared".

Usage
  python scripts/compare_tables_with_paper.py --main PAPER/main_en.tex --supp PAPER/supplementary.tex \
      [--tables-dir outputs/tables] [--only "Table S3"]
Exit code 0 if every table is identical, 1 otherwise.
"""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# paper table -> (tex file key, \label, regenerated md file, md heading prefix, label columns, paper columns not compared)
SPECS = [
    ("Table 1", "main", "tab:ana", "table1_main.md", "### Table 1", 1, []),
    ("Table 2", "main", "tab:istatistik", "table2_main_and_S5.md", "### Table 2", 1, []),
    ("Table S1", "supp", "tab:deneykaydi", "tableS1_experiment_log.md", "### Table S1", 1,
     ["Card / task", "Outcome"]),
    ("Table S2", "supp", "tab:replikasyon", "tableS2_replication.md", "### Table S2", 1, ["Literature [%]"]),
    ("Table S3", "supp", "tab:kt01", "tableS3_kt01.md", "### Table S3", 1, []),
    ("Table S4", "supp", "tab:basarisiz", "tableS4_failed_signals.md", "### Table S4", 1, ["Type", "Decision", "Lesson"]),
    ("Table S5", "supp", "tab:istatistik", "table2_main_and_S5.md", "### Table S5", 1, []),
    ("Table S6", "supp", "tab:onkayit", "tableS6_preregistered.md", "### Table S6", 1, ["Status"]),
    ("Table S7", "supp", "tab:ek-tamamlayici", "tableS7_complementary.md", "### Table S7", 1, []),
    ("Table S8", "supp", "tab:c100", "tableS8_c100_pilot.md", "### Table S8", 1, []),
    ("Table S9", "supp", "tab:c100boz", "tableS9_c100_per_corruption.md", "### Table S9", 2, []),
    ("Table S10", "supp", "tab:c100onkayit", "tableS10_c100_preregistered.md", "### Table S10", 1, []),
]
NOT_COMPARED_REASON = "descriptive text / literature values / decisions, not computed from the runs"


# ----------------------------------------------------------------------------------------------- LaTeX helpers
def _group_end(s, i):
    """s[i] == '{' -> index just after the matching '}'."""
    assert s[i] == "{", s[i:i + 20]
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\":
            j += 2                      # escaped character (\{, \}, \%, ...)
            continue
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise ValueError("unbalanced braces")


def _skip_groups(s, i, n):
    for _ in range(n):
        while s[i].isspace():
            i += 1
        i = _group_end(s, i)
    return i


def _unwrap(s, macros):
    """\\macro{X} -> X (balanced), for the given macro names."""
    pat = re.compile(r"\\(" + "|".join(macros) + r")\s*\{")
    while True:
        m = pat.search(s)
        if not m:
            return s
        e = _group_end(s, m.end() - 1)
        s = s[:m.start()] + s[m.end():e - 1] + s[e:]


def _drop(s, macros):
    """\\macro{X} -> '' (balanced)."""
    pat = re.compile(r"~?\\(" + "|".join(macros) + r")\s*\{")
    while True:
        m = pat.search(s)
        if not m:
            return s
        e = _group_end(s, m.end() - 1)
        s = s[:m.start()] + s[e:]


def _split_top(s, sep):
    """Split at sep (a single character or '\\\\') outside braces."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and s.startswith("\\\\", i) and sep == "\\\\" and depth == 0:
            out.append("".join(cur)); cur = []; i += 2
            continue
        if c == "\\" and i + 1 < len(s):
            cur.append(s[i:i + 2]); i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        if c == sep and depth == 0:
            out.append("".join(cur)); cur = []; i += 1
            continue
        cur.append(c); i += 1
    out.append("".join(cur))
    return out


SYMBOLS = [(r"\geq", "≥"), (r"\leq", "≤"), (r"\ge", "≥"), (r"\le", "≤"), (r"\pm", "±"), (r"\Delta", "Δ"),
           (r"\gamma", "γ"), (r"\beta", "β"), (r"\alpha", "α"), (r"\rho", "ρ"), (r"\in", "∈"), (r"\Rightarrow", "⇒"),
           (r"\times", "×"), (r"\ddagger", "‡"), (r"\dagger", "†"), (r"\ast", "*"), (r"\S", "§"), (r"\%", "%"),
           (r"\&", "&"), (r"\,", " "), (r"\ ", " "), (r"\quad", " ")]


def latex_to_text(s):
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*\$?\s*\\times\s*10\^\{?([+-]?\d+)\}?", r"\1e\2", s)   # 5.1\times10^{-4} -> 5.1e-4
    s = re.sub(r"\^\{?\\(dagger|ddagger|S|ast|star)\}?", "", s)                         # footnote marks
    s = re.sub(r"\^\{([a-z])\}", "", s)
    s = _drop(s, ["cite", "label", "textsuperscript"])
    s = _unwrap(s, ["iyi", "kotu", "textit", "textbf", "mathrm", "text", "emph", "mathit"])
    s = s.replace("$-$", "-").replace("$+$", "+")
    for a, b in SYMBOLS:
        s = re.sub(re.escape(a) + r"(?![A-Za-z])", b, s)
    s = s.replace("``", '"').replace("''", '"').replace("~", " ").replace("--", "–")
    s = re.sub(r"[${}_^]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def md_to_text(s):
    s = s.replace("**", "").replace("−", "-").replace("<br>", " ")
    return re.sub(r"\s+", " ", s).strip()


def key(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(ch for ch in s if ch.isalnum())


NUM_RE = re.compile(r"(?<![\w.])([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(e[+-]?\d+)?(?![\w])")


def numbers(text):
    """Printed numbers of a normalized cell, as strings (sign kept; thousands separators removed)."""
    t = text.replace("−", "-")
    return [m.group(1) + m.group(2).replace(",", "") + (m.group(3) or "") + (m.group(4) or "")
            for m in NUM_RE.finditer(t)]


# ----------------------------------------------------------------------------------------------- parsers
def tex_table(tex, label):
    i = tex.find(r"\label{" + label + "}")
    if i < 0:
        raise SystemExit(f"\\label{{{label}}} not found")
    m = re.compile(r"\\begin\{(tabular\*|tabularx|tabular)\}").search(tex, i)
    env = m.group(1)
    j = _skip_groups(tex, m.end(), {"tabular*": 2, "tabularx": 2, "tabular": 1}[env])
    k = tex.find(r"\end{" + env + "}", j)
    body = tex[j:k]
    body = re.sub(r"\\(toprule|bottomrule|botrule|hline)\b", "", body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    head_src, _, rest = body.partition(r"\midrule")
    rows_src = rest.replace(r"\midrule", "")

    def cells(row):
        out = []
        for c in _split_top(row, "&"):
            c = c.strip()
            mm = re.match(r"\\multicolumn\s*\{(\d+)\}", c)
            if mm:
                a = _skip_groups(c, mm.end(), 1)
                b = _skip_groups(c, a, 1)
                inner = c[c.index("{", a):b][1:-1]
                span = int(mm.group(1))
                out += [(latex_to_text(inner), span)] + [""] * (span - 1)
            else:
                out.append(latex_to_text(c))
        return out

    head_rows = [cells(r) for r in _split_top(head_src, "\\\\") if r.strip()]
    ncol = max(len(r) for r in head_rows)
    header = [""] * ncol
    for r in head_rows:
        for ci, c in enumerate(r):
            txt = c[0] if isinstance(c, tuple) else c
            if isinstance(c, tuple):   # spanning group heading: prefix every spanned column
                for cj in range(ci, ci + c[1]):
                    header[cj] = (header[cj] + " " + txt).strip()
            elif txt:
                header[ci] = (header[ci] + " " + txt).strip()
    rows = []
    for r in _split_top(rows_src, "\\\\"):
        if not r.strip():
            continue
        cs = cells(r)
        if len(cs) == 1 or (isinstance(cs[0], tuple) and cs[0][1] == ncol):
            continue                                  # section heading row
        rows.append([c[0] if isinstance(c, tuple) else c for c in cs])
    return header, rows


def md_table(path, heading):
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith(heading) and (len(l) == len(heading) or
                                                                         not l[len(heading)].isalnum())]
    if len(starts) != 1:
        raise SystemExit(f"{path.name}: {len(starts)} tables with heading '{heading}'")
    i = starts[0] + 1
    while not lines[i].startswith("|"):
        i += 1
    tab = []
    while i < len(lines) and lines[i].startswith("|"):
        tab.append([md_to_text(c) for c in lines[i].strip().strip("|").split("|")])
        i += 1
    header, rows = tab[0], tab[2:]
    rows = [r for r in rows if not (all(c == "" for c in r[1:]) and r[0])]   # section heading rows ("**val**")
    return header, rows


# ----------------------------------------------------------------------------------------------- comparison
def index_rows(rows, nlab):
    out, seen = {}, {}
    for r in rows:
        k = tuple(key(c) for c in r[:nlab])
        seen[k] = seen.get(k, 0) + 1
        out[(k, seen[k])] = r
    return out


def label_of(r, nlab):
    return " | ".join(r[:nlab])


def compare(name, ph, prows, mh, mrows, nlab, not_compared):
    diffs, notes = [], []
    pk, mk = [key(h) for h in ph], [key(h) for h in mh]
    skip = {key(h) for h in not_compared}
    for h in not_compared:
        if key(h) not in pk:
            diffs.append(f"declared not-compared column '{h}' is not in the paper table")
    colmap = []
    for pi, k in enumerate(pk):
        if pi < nlab:
            continue
        if k in skip:
            notes.append(ph[pi])
            continue
        if k not in mk:
            diffs.append(f"column '{ph[pi]}' missing in the regenerated table")
            continue
        colmap.append((pi, mk.index(k)))
    for mi, k in enumerate(mk):
        if mi >= nlab and k not in pk:
            diffs.append(f"extra column '{mh[mi]}' in the regenerated table")
    for pi in range(nlab):
        if pk[pi] != mk[pi]:
            diffs.append(f"label column header: paper '{ph[pi]}' vs regenerated '{mh[pi]}'")
    P, M = index_rows(prows, nlab), index_rows(mrows, nlab)
    ncells = 0
    for rk, pr in P.items():
        if rk not in M:
            diffs.append(f"row '{label_of(pr, nlab)}' missing in the regenerated table")
            continue
        mr = M[rk]
        for pi, mi in colmap:
            pc = pr[pi] if pi < len(pr) else ""
            mc = mr[mi] if mi < len(mr) else ""
            a, b = numbers(pc), numbers(mc)
            ncells += 1
            if a != b:
                diffs.append(f"row '{label_of(pr, nlab)}', column '{ph[pi]}': paper {a or '[no number]'} "
                             f"({pc!r}) vs regenerated {b or '[no number]'} ({mc!r})")
    for rk, mr in M.items():
        if rk not in P:
            diffs.append(f"extra row '{label_of(mr, nlab)}' in the regenerated table")
    return diffs, notes, ncells, len(P)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True, help="main-text LaTeX file (Tables 1-2)")
    ap.add_argument("--supp", required=True, help="supplement LaTeX file (Tables S1-S10)")
    ap.add_argument("--tables-dir", default=str(REPO / "outputs" / "tables"), help="regenerated Markdown tables")
    ap.add_argument("--only", default=None, help="compare only this table (e.g. 'Table S3')")
    a = ap.parse_args()
    tex = {"main": Path(a.main).read_text(encoding="utf-8"), "supp": Path(a.supp).read_text(encoding="utf-8")}
    tdir = Path(a.tables_dir)
    n_bad = n_cells = 0
    for name, src, label, md, heading, nlab, not_compared in SPECS:
        if a.only and name != a.only:
            continue
        ph, prows = tex_table(tex[src], label)
        mh, mrows = md_table(tdir / md, heading)
        diffs, notes, nc, nr = compare(name, ph, prows, mh, mrows, nlab, not_compared)
        n_cells += nc
        extra = f"; not compared: {', '.join(notes)} ({NOT_COMPARED_REASON})" if notes else ""
        if diffs:
            n_bad += 1
            print(f"{name} ({label}, {md}): {len(diffs)} difference(s) [{nr} rows, {nc} cells]{extra}")
            for d in diffs:
                print("   -", d)
        else:
            print(f"{name} ({label}, {md}): identical [{nr} rows, {nc} cells]{extra}")
    total = 1 if a.only else len(SPECS)
    print(f"tables identical: {total - n_bad}/{total} ({n_cells} cells compared)")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
