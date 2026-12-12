#!/usr/bin/env python3
"""
make_table_all.py — Tabela de macro-F1 (x100) por dataset e regime, em layout de
DUAS COLUNAS (10 blocos pareados). Cada bloco: top-5 configs de ours + benchmark
+ baseline (o mais forte sem adaptacao). Melhor valor do bloco em negrito
(empates incluidos, por arredondamento a 1 casa).

Ordem dos blocos: 1..5 na coluna esquerda, 6..10 na direita, pareados (i, i+5).
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "paper_figs")
E = {"jina-v2": "J", "modernbert": "MB"}
S = {"convex_hull": "gl", "convex_hull_per_class": "pc"}

f1 = pd.read_csv(os.path.join(ROOT, "consolidated_thesis", "summary_thesis.csv"))
for c in ["ours_mean_f1", "bench_mean_f1", "baseline_mean_f1"]:
    f1[c] = pd.to_numeric(f1[c], errors="coerce")


def fam(ds):
    if ds.startswith("yelp5"):
        return "Yelp-5c"
    if ds.startswith("yelp"):
        return "Yelp-binary"
    if ds.startswith("airbnb"):
        return "Airbnb"
    return "Tech"


def reg(ds):
    if ds.endswith("-ss"):
        return "Semantic shift"
    if ds.endswith("-1"):
        return "Class swap"
    if ds.endswith("-2"):
        return "Class shift"
    return "Real"


f1["fam"], f1["reg"] = f1.dataset.map(fam), f1.dataset.map(reg)

ORDER = [("Airbnb", "Semantic shift"), ("Airbnb", "Class swap"), ("Airbnb", "Class shift"),
         ("Yelp-binary", "Semantic shift"), ("Yelp-binary", "Class swap"),
         ("Yelp-binary", "Class shift"), ("Yelp-5c", "Semantic shift"),
         ("Yelp-5c", "Class swap"), ("Yelp-5c", "Class shift"), ("Tech", "Real")]


def block(famname, regime):
    """Retorna (titulo, [(label, valor, is_best), ...]) com 7 linhas."""
    d = f1[(f1.fam == famname) & (f1.reg == regime)]
    if len(d) == 0:
        return None
    n = d.dataset.nunique()
    g = (d.groupby(["encoder", "selection", "metric", "window_size"])["ours_mean_f1"]
         .mean().sort_values(ascending=False).head(5))
    rows = [(f"{E[e]}/{S[s]}/{m.upper()}/W{int(w)}", v * 100) for (e, s, m, w), v in g.items()]
    rows.append(("Benchmark (SBERT-FT)", d.bench_mean_f1.mean() * 100))
    # O baseline varia por encoder. Pegamos o mais forte DE CADA STREAM e
    # depois a media entre streams; um .max() sobre o bloco inteiro tomaria o
    # melhor baseline de um unico stream como se valesse para todos.
    rows.append(("Baseline (no adapt.)",
                 d.groupby("dataset").baseline_mean_f1.max().mean() * 100))
    best = max(v for _, v in rows)
    title = rf"\textit{{{famname} -- {regime} ($n$={n})}}"
    return title, [(lab, v, round(v, 1) >= round(best, 1)) for lab, v in rows]


def cell(entry):
    if entry is None:
        return " & "
    lab, v, b = entry
    val = rf"\textbf{{{v:.1f}}}" if b else f"{v:.1f}"
    return f"{lab} & {val}"


def main():
    blocks = [block(f, r) for f, r in ORDER]
    L = [r"\begin{table}[t]\centering",
         r"\caption{Windowed macro-F1 ($\times$100) per dataset and regime: our top-5 "
         r"configurations, the supervised benchmark, and the no-adaptation baseline. "
         r"Best value per block in \textbf{bold} (ties included). $n$ is the number of "
         r"streams (subsets); baseline is the strongest no-adaptation encoder.}",
         r"\label{tab:all_datasets}", r"\small",
         r"\resizebox{\columnwidth}{!}{",
         r"\begin{tabular}{lc@{\hspace{2em}}c@{\hspace{2em}}lc}",
         r"\cmidrule[\heavyrulewidth]{1-2}\cmidrule[\heavyrulewidth]{4-5}",
         r"Method / configuration & Macro-F1 & & Method / configuration & Macro-F1 \\",
         r"\cmidrule[\lightrulewidth]{1-2}\cmidrule[\lightrulewidth]{4-5}"]
    for i in range(5):
        left, right = blocks[i], blocks[i + 5]
        L.append(f"% ---------- Block {i+1} ----------")
        lt = left[0] if left else ""
        rt = right[0] if right else ""
        L.append(rf"\multicolumn{{2}}{{l}}{{{lt}}} & & \multicolumn{{2}}{{l}}{{{rt}}} \\")
        for k in range(7):
            le = left[1][k] if left and k < len(left[1]) else None
            re_ = right[1][k] if right and k < len(right[1]) else None
            L.append(f"{cell(le)} & & {cell(re_)} \\\\")
        L.append(r"\cmidrule{1-2}\cmidrule{4-5}" if i < 4
                 else r"\cmidrule[\heavyrulewidth]{1-2}\cmidrule[\heavyrulewidth]{4-5}")
    L += [r"\end{tabular}", r"}", r"\end{table}"]
    path = os.path.join(OUT, "table_all_datasets.tex")
    open(path, "w").write("\n".join(L))
    print("OK ->", path)
    for f, r in ORDER:
        b = block(f, r)
        if b:
            top = b[1][0]
            bench = [x for x in b[1] if x[0].startswith("Benchmark")][0]
            print(f"  {f:12} {r:15} n={b[0].split('=')[1][:-2]:>2}  "
                  f"top={top[0]:22} {top[1]:5.1f}   bench={bench[1]:5.1f}"
                  f"{'   <-- ours >= bench' if round(top[1],1) >= round(bench[1],1) else ''}")


if __name__ == "__main__":
    main()
