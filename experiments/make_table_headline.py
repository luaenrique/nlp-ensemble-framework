#!/usr/bin/env python3
"""make_table_headline.py — tabela-resumo de macro-F1 por dataset e regime.

Colunas: n streams, nossa melhor config, nossa pior config, baseline sem
adaptacao, benchmark supervisionado, e o delta (melhor - benchmark).

Best/Worst sao as configs com maior/menor macro-F1 medio sobre todos os
streams, e sao as mesmas para todos os blocos (nao sao escolhidas por bloco).
Os valores +- sao o desvio padrao entre as seeds, agregado sobre os streams do
bloco pela raiz da media das variancias.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "paper_figs")

BEST = ("jina-v2", "convex_hull", "jsd", 100)
WORST = ("modernbert", "convex_hull_per_class", "jsd", 200)

ORDER = [("Airbnb", "Sem.\\ shift", "-ss"), ("Airbnb", "Cl.\\ swap", "-1"),
         ("Airbnb", "Cl.\\ shift", "-2"),
         ("Yelp-2c", "Sem.\\ shift", "-ss"), ("Yelp-2c", "Cl.\\ swap", "-1"),
         ("Yelp-2c", "Cl.\\ shift", "-2"),
         ("Yelp-5c", "Sem.\\ shift", "-ss"), ("Yelp-5c", "Cl.\\ swap", "-1"),
         ("Yelp-5c", "Cl.\\ shift", "-2"),
         ("Tech", "Real", None)]

d = pd.read_csv(os.path.join(ROOT, "consolidated_thesis", "summary_thesis.csv"))
for c in ["ours_mean_f1", "ours_std_f1", "bench_mean_f1", "bench_std_f1",
          "baseline_mean_f1"]:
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


def pick(rows, cfg):
    e, s, m, w = cfg
    r = rows[(rows.encoder == e) & (rows.selection == s) &
             (rows.metric == m) & (rows.window_size == w)]
    return r


def pooled_std(stds):
    stds = stds.dropna()
    return np.sqrt((stds ** 2).mean()) * 100 if len(stds) else np.nan


def block(famname, suffix):
    rows = d[d.fam == famname]
    if suffix is not None:
        rows = rows[rows.dataset.str.endswith(suffix)]
    if len(rows) == 0:
        return None
    n = rows.dataset.nunique()
    b, w = pick(rows, BEST), pick(rows, WORST)
    # O baseline varia por encoder e por window size, entao cada coluna nossa e
    # comparada com o baseline DA SUA PROPRIA configuracao (mesmo encoder,
    # mesma janela, sem adaptacao). Assim a diferenca isola o efeito de adaptar
    # em vez de misturar o efeito do encoder com o da adaptacao.
    per_stream = rows.groupby("dataset").agg(
        bench_mean_f1=("bench_mean_f1", "mean"),
        bench_std_f1=("bench_std_f1", "mean"),
    )
    return dict(
        n=n,
        best=b.ours_mean_f1.mean() * 100, best_sd=pooled_std(b.ours_std_f1),
        base_best=b.baseline_mean_f1.mean() * 100,
        worst=w.ours_mean_f1.mean() * 100,
        base_worst=w.baseline_mean_f1.mean() * 100,
        bench=per_stream.bench_mean_f1.mean() * 100,
        bench_sd=pooled_std(per_stream.bench_std_f1),
    )


def main():
    L = [r"\begin{table}[t]",
         r"  \caption{Mean windowed macro-F1 ($\times 100$) per dataset and regime.",
         r"  $n$ is the number of streams; Tech denotes TechNonTech. Best and worst",
         r"  refer to J/gl/JSD/W100 and MB/pc/JSD/W200, the configurations with the",
         r"  highest and lowest mean macro-F1 across all streams. Each Base.\ column",
         r"  is the same encoder and window without adaptation, so the pair isolates",
         r"  the effect of adapting.}",
         r"  \label{tab:headline}", r"  \small",
         r"  \setlength{\tabcolsep}{4pt}",
         r"  \begin{tabular}{@{}llrrrrrr@{}}", r"    \toprule",
         r"     &  &  & \multicolumn{2}{c}{Best (J/gl/JSD/W100)} "
         r"& \multicolumn{2}{c}{Worst (MB/pc/JSD/W200)} &  \\",
         r"    \cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"    Dataset & Regime & $n$ & Ours & Base. & Ours & Base. & Bench. \\",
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
        L.append(f"    {name:8} & {regime:12} & {r['n']:2d} & {r['best']:.1f} & "
                 f"{r['base_best']:.1f} & {r['worst']:.1f} & "
                 f"{r['base_worst']:.1f} & {r['bench']:.1f} \\\\")

    # linha "All": media ponderada pelo numero de streams de cada bloco
    tot = sum(x["n"] for x in acc)
    wm = lambda k: sum(x[k] * x["n"] for x in acc) / tot
    L.append(r"    \midrule")
    L.append(f"    All      &              & {tot:2d} & {wm('best'):.1f} & "
             f"{wm('base_best'):.1f} & {wm('worst'):.1f} & "
             f"{wm('base_worst'):.1f} & {wm('bench'):.1f} \\\\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]

    path = os.path.join(OUT, "table_headline.tex")
    open(path, "w").write("\n".join(L) + "\n")
    print("OK ->", path, "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
