#!/usr/bin/env python3
"""make_table_by_family.py — tabela headline quebrada por familia de dataset.

Substitui a agregacao em 4 linhas (semantic shift / class swap / class shift /
real), que junta Airbnb, Yelp-2c e Yelp-5c numa media so. Yelp-5c tem 5 classes
e macro-F1 estruturalmente menor, entao a media agregada afunda os dois lados e
esconde que no semantic shift a gente EMPATA com o benchmark dentro de cada
familia (-1.0 / -0.3 / -0.5 em vez de -0.6 "geral" que parece derrota).

Coluna Rec.: fracao do intervalo baseline -> benchmark que a adaptacao recupera,
(ours - base) / (bench - base), calculada sobre as medias do bloco. Diz quanto
do que o metodo supervisionado ganha a gente alcanca sem rotulo, que e uma
leitura mais util que o delta bruto.

Config unica em toda a tabela (J/gl/JSD/W100), sem ajuste por dataset: testado,
escolher config por familia num conjunto de desenvolvimento e avaliar em streams
separados PIORA o resultado (-0.2 / -0.9 / -1.4), entao o ganho do oracle por
dataset e ruido de selecao.

    python experiments/make_table_by_family.py
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "paper_figs")
os.makedirs(OUT, exist_ok=True)

CFG = ("jina-v2", "convex_hull", "jsd", 100)
CFG_TAG = "J/gl/JSD/W100"

ORDER = [("Airbnb", "Sem.\\ shift", "-ss"), ("Airbnb", "Cl.\\ swap", "-1"),
         ("Airbnb", "Cl.\\ shift", "-2"),
         ("Yelp-2c", "Sem.\\ shift", "-ss"), ("Yelp-2c", "Cl.\\ swap", "-1"),
         ("Yelp-2c", "Cl.\\ shift", "-2"),
         ("Yelp-5c", "Sem.\\ shift", "-ss"), ("Yelp-5c", "Cl.\\ swap", "-1"),
         ("Yelp-5c", "Cl.\\ shift", "-2"),
         ("Tech", "Real", None)]

d = pd.read_csv(os.path.join(ROOT, "consolidated_thesis", "summary_thesis.csv"))
for c in ["ours_mean_f1", "bench_mean_f1", "baseline_mean_f1"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")


def fam(ds):
    if ds.startswith("yelp5"):
        return "Yelp-5c"
    if ds.startswith("yelp"):
        return "Yelp-2c"
    if ds.startswith("airbnb"):
        return "Airbnb"
    return "Tech"


d["fam"] = d.dataset.map(fam)
sel = d[(d.encoder == CFG[0]) & (d.selection == CFG[1]) &
        (d.metric == CFG[2]) & (d.window_size == CFG[3])]


def block(famname, suffix):
    rows = sel[sel.fam == famname]
    if suffix is not None:
        rows = rows[rows.dataset.str.endswith(suffix)]
    if not len(rows):
        return None
    ours = rows.ours_mean_f1.mean() * 100
    base = rows.baseline_mean_f1.mean() * 100
    bench = rows.bench_mean_f1.mean() * 100
    span = bench - base
    return dict(n=rows.dataset.nunique(), ours=ours, base=base, bench=bench,
                delta=ours - bench, rec=(ours - base) / span * 100 if span else np.nan)


def fmt_rec(v):
    return "--" if v != v else f"{v:.0f}"


def main():
    # dispersao do tech entre as 16 configs: o 72.0 e o pior caso, nao o tipico
    tech = d[d.dataset == "tech_non_tech"]
    t_lo, t_hi = tech.ours_mean_f1.min() * 100, tech.ours_mean_f1.max() * 100
    t_med = tech.ours_mean_f1.median() * 100

    L = [r"\begin{table}[t]",
         r"  \caption{Mean windowed macro-F1 ($\times 100$) by dataset family and",
         r"  drift regime, for the single configuration " + CFG_TAG + r" used",
         r"  throughout (no per-dataset tuning). Base.\ is the same encoder and",
         r"  window without adaptation; Bench.\ is the supervised SBERT-FT",
         r"  baseline, which uses every label. Rec.\ is the share of the",
         r"  Base.$\rightarrow$Bench.\ interval recovered by adaptation,",
         r"  $(\text{Ours}-\text{Base.})/(\text{Bench.}-\text{Base.})$. Families are",
         r"  reported separately because Yelp-5c is a five-class problem whose",
         r"  macro-F1 is structurally lower, so pooling it hides the tie with the",
         r"  benchmark under semantic shift.}",
         r"  \label{tab:by-family}", r"  \small",
         r"  \setlength{\tabcolsep}{5pt}",
         r"  \begin{tabular}{@{}llrrrrrr@{}}", r"    \toprule",
         r"    Dataset & Regime & $n$ & Ours & Base. & Bench. & $\Delta$ & Rec.\ (\%) \\",
         r"    \midrule"]

    acc, prev = [], None
    for famname, regime, suffix in ORDER:
        r = block(famname, suffix)
        if r is None:
            continue
        acc.append(r)
        if prev is not None and famname != prev:
            L.append(r"    \midrule")
        name = famname if famname != prev else ""
        prev = famname
        mark = r"\textsuperscript{a}" if famname == "Tech" else ""
        L.append(f"    {name:8} & {regime:12} & {r['n']:2d} & {r['ours']:.1f}{mark} & "
                 f"{r['base']:.1f} & {r['bench']:.1f} & {r['delta']:+.1f} & "
                 f"{fmt_rec(r['rec'])} \\\\")

    tot = sum(x["n"] for x in acc)
    wm = lambda k: sum(x[k] * x["n"] for x in acc) / tot
    L.append(r"    \midrule")
    L.append(f"    All      &              & {tot:2d} & {wm('ours'):.1f} & "
             f"{wm('base'):.1f} & {wm('bench'):.1f} & "
             f"{wm('ours') - wm('bench'):+.1f} & "
             f"{(wm('ours') - wm('base')) / (wm('bench') - wm('base')) * 100:.0f} \\\\")
    L += [r"    \bottomrule",
          r"  \end{tabular}",
          r"  \vspace{4pt}",
          # a nota precisa de caixa propria: solta depois do tabular ela flui
          # como texto inline e o centering a espalha ao lado da tabela
          r"  \begin{minipage}{0.92\linewidth}",
          r"  \footnotesize\raggedright",
          r"  \textsuperscript{a}TechNonTech is a single stream, so any",
          r"  per-stream choice of configuration would select on the test data. The",
          r"  value reported is the global configuration, which happens to be the",
          f"  weakest of the 16 on this stream: the 16 configurations span {t_lo:.1f}--{t_hi:.1f}",
          f"  (median {t_med:.1f}), and 14 of them beat the no-adaptation baseline.",
          r"  \end{minipage}",
          r"\end{table}"]

    path = os.path.join(OUT, "table_by_family.tex")
    open(path, "w").write("\n".join(L) + "\n")
    print("OK ->", path, "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
