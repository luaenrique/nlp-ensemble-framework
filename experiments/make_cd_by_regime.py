#!/usr/bin/env python3
"""make_cd_by_regime.py — CD diagrams com seeds individualizadas, separados POR
REGIME de drift. Reusa a matriz (stream x seed) x metodo ja calculada por
make_cd_individualized.py.

Motivacao: no agregado os regimes adversariais (P(Y|X)) dominam e escondem o
resultado em P(X), que e a hipotese do trabalho. Separando:
  - semantic shift P(X): label-free compete de igual para igual
  - class swap P(Y|X):   empate, recuperacao mais lenta
  - class shift P(Y|X):  benchmark supervisionado significativamente melhor
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autorank import autorank, plot_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "paper_figs")
MATRIX = os.path.join(OUT, "cd_matrix_individualized.csv")

REGIMES = [
    ("semantic_shift", "Semantic shift ($P(X)$)", lambda ds: ds.endswith("-ss")),
    ("class_swap", "Class swap ($P(Y|X)$)", lambda ds: ds.endswith("-1")),
    ("class_shift", "Class shift ($P(Y|X)$)", lambda ds: ds.endswith("-2")),
]


def main():
    d = pd.read_csv(MATRIX, index_col=0)
    streams = [i.split("#")[0] for i in d.index]

    for tag, label, pred in REGIMES:
        sub = d[[pred(s) for s in streams]]
        res = autorank(sub, order="descending", alpha=0.05,
                       force_mode="nonparametric", verbose=False)
        rk = res.rankdf["meanrank"].sort_values()
        best_ours = next(k for k in rk.index if k.startswith("Ours"))
        gap = rk[best_ours] - rk["Benchmark"]
        tied = gap < res.cd
        print(f"{tag:16} n={len(sub):3} blocos  CD={res.cd:.3f}  "
              f"bench={rk['Benchmark']:.3f}  ours={rk[best_ours]:.3f}  "
              f"gap={gap:+.3f}  -> {'tie' if tied else 'benchmark wins'}")

        plt.rcParams.update({"font.size": 10})
        fig, ax = plt.subplots(figsize=(9, 2.6))
        plot_stats(res, ax=ax)
        ax.set_title(f"Critical Difference — {label}\n"
                     f"Friedman + Nemenyi, individualized seeds "
                     f"({len(sub)} stream$\\times$seed blocks, $\\alpha$=0.05)",
                     fontsize=8.5)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"fig_cd_regime_{tag}.{ext}"),
                        bbox_inches="tight")
        plt.close(fig)

    print("figuras salvas em", OUT)


if __name__ == "__main__":
    main()
