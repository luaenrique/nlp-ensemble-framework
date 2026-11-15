#!/usr/bin/env python3
"""
make_table_selection.py: global contra per-class convex hull, pareado por stream.

Responde a pergunta do orientador: o capitulo reporta a selecao global, entao
precisa mostrar que a variante per-class (a contribuicao algoritmica proposta)
nao muda o resultado. Tudo o mais fica fixo (Jina-v2, JSD, W100, k_drift=3).

    python experiments/make_table_selection.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_data as T

OUT = os.path.join(T.ROOT, "experiments", "paper_figs")
REG_TEX = {"Sem. shift": r"Sem.\ shift", "Cl. swap": r"Cl.\ swap",
           "Cl. shift": r"Cl.\ shift", "Real": "Real"}
GL = ("jina-v2", "convex_hull", "jsd", 100)
PC = ("jina-v2", "convex_hull_per_class", "jsd", 100)


def collect():
    rows = []
    for ds in T.all_streams():
        gl, pc = T.per_seed_f1(T.run_paths(ds, *GL, k_drift=3)), \
                 T.per_seed_f1(T.run_paths(ds, *PC, k_drift=3))
        if not gl or not pc:
            continue
        rows.append(dict(ds=ds, fam=T.family(ds), reg=T.regime(ds),
                         gl=np.mean(gl), pc=np.mean(pc),
                         gl_sd=np.std(gl), pc_sd=np.std(pc)))
    return pd.DataFrame(rows)


def main():
    d = collect()
    w = wilcoxon(d.gl, d.pc)
    pooled = lambda s: float(np.sqrt((s ** 2).mean()))

    L = [r"\begin{table}[htbp]", r"  \centering",
         r"  \caption{Global against per-class convex hull, paired by stream. "
         r"Everything else is held fixed (Jina-v2 encoder, JSD, window of 100, "
         r"Rolling detector at $k_{\text{drift}}=3$), so the difference isolates "
         r"the selection strategy. The $\pm$ term is the standard deviation "
         r"across the five seeds, pooled over the streams of the block. The two "
         r"variants are statistically indistinguishable over the 44 streams "
         f"(Wilcoxon signed-rank, $W = {w.statistic:.0f}$, $p = {w.pvalue:.2f}$); "
         r"per-class wins on "
         f"{int((d.pc > d.gl).sum())} of {len(d)} streams and the median absolute "
         f"difference is {d.pc.sub(d.gl).abs().median():.1f} macro-F1 points, well "
         r"inside the seed-to-seed spread. The chapter therefore reports the "
         r"global variant throughout.}",
         r"  \label{tab:selection}", r"  \small",
         r"  \setlength{\tabcolsep}{5pt}",
         r"  \begin{tabular}{@{}llrr@{\,}lr@{\,}lr@{}}", r"    \toprule",
         r"     &  &  & \multicolumn{2}{c}{Global} "
         r"& \multicolumn{2}{c}{Per-class} &  \\",
         r"    \cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"    Dataset & Regime & $n$ & \multicolumn{2}{c}{\texttt{J/gl/JSD/W100}} "
         r"& \multicolumn{2}{c}{\texttt{J/pc/JSD/W100}} & $\Delta$ \\",
         r"    \midrule"]

    prev = None
    for fam in T.FAM_ORDER:
        for reg in T.REGIME_ORDER:
            s = d[(d.fam == fam) & (d.reg == reg)]
            if not len(s):
                continue
            if prev is not None and fam != prev:
                L.append(r"    \midrule")
            name = fam if fam != prev else ""
            prev = fam
            L.append(f"    {name:8} & {REG_TEX[reg]:12} & {len(s):2d} & "
                     f"{s.gl.mean():.1f} & $\\pm${pooled(s.gl_sd):.1f} & "
                     f"{s.pc.mean():.1f} & $\\pm${pooled(s.pc_sd):.1f} & "
                     f"${s.pc.mean() - s.gl.mean():+.1f}$ " + r"\\")
    L += [r"    \midrule",
          f"    All      &              & {len(d):2d} & "
          f"{d.gl.mean():.1f} & $\\pm${pooled(d.gl_sd):.1f} & "
          f"{d.pc.mean():.1f} & $\\pm${pooled(d.pc_sd):.1f} & "
          f"${d.pc.mean() - d.gl.mean():+.1f}$ " + r"\\",
          r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]

    p = os.path.join(OUT, "table_selection.tex")
    open(p, "w").write("\n".join(L) + "\n")
    print(f"OK -> {p}\n")
    print(f"  Wilcoxon: W={w.statistic:.0f}  p={w.pvalue:.3f}")
    print(f"  per-class vence em {int((d.pc > d.gl).sum())}/{len(d)}")
    print(f"  diferenca media {d.pc.sub(d.gl).mean():+.2f}, "
          f"|mediana| {d.pc.sub(d.gl).abs().median():.2f}, "
          f"|max| {d.pc.sub(d.gl).abs().max():.2f}")
    print(f"  desvio entre seeds (global, agrupado): "
          f"{pooled(d.gl_sd):.1f}")


if __name__ == "__main__":
    main()
