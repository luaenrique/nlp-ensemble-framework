#!/usr/bin/env python3
"""make_cd_final.py — CD diagrams no protocolo adotado no paper: um bloco por
(stream, seed), conforme orientacao do Prof. Barddal (seeds capturam diversidade
dos modelos, subsets capturam diversidade dos dados).

Gera duas variantes de numero de metodos, porque a escolha da "melhor config" e
criticavel isoladamente:
  k=3  -> melhor config + baseline + benchmark
  k=5  -> top-3 configs   + baseline + benchmark

e, para cada variante, o agregado e um diagrama por regime de drift.

Reusa cd_matrix_individualized.csv (linhas "<stream>#s<seed>"), produzida por
make_cd_individualized.py.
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
    ("pooled", "all regimes", lambda ds: True),
    ("semshift", "Semantic shift ($P(X)$)", lambda ds: ds.endswith("-ss")),
    ("swap", "Class swap ($P(Y|X)$)", lambda ds: ds.endswith("-1")),
    ("shift", "Class shift ($P(Y|X)$)", lambda ds: ds.endswith("-2")),
]


def run(data, outname, label):
    res = autorank(data, order="descending", alpha=0.05,
                   force_mode="nonparametric", verbose=False)
    rk = res.rankdf["meanrank"].sort_values()
    best_ours = next(k for k in rk.index if k.startswith("Ours"))
    gap = rk[best_ours] - rk["Benchmark"]
    ahead = "ours ahead" if gap < 0 else ""
    print(f"  {outname:28} n={len(data):3} k={data.shape[1]} CD={res.cd:.3f} "
          f"bench={rk['Benchmark']:.2f} ours={rk[best_ours]:.2f} gap={gap:+.3f} "
          f"-> {'TIE' if abs(gap) < res.cd else 'benchmark wins'} {ahead}")

    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 2.2 + 0.25 * data.shape[1]))
    plot_stats(res, ax=ax)
    ax.set_title(f"Critical Difference — {label}\n"
                 f"Friedman + Nemenyi, {len(data)} stream$\\times$seed blocks, "
                 f"$\\alpha$=0.05", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def panel(sub_all, streams, outname, suptitle):
    """Os 4 regimes num grid 2x2, uma imagem so."""
    plt.rcParams.update({"font.size": 9})
    k = sub_all.shape[1]
    fig, axes = plt.subplots(2, 2, figsize=(13, 2.0 + 0.55 * k))
    for ax, (rtag, label, pred) in zip(axes.ravel(), REGIMES):
        sub = sub_all[[pred(s) for s in streams]]
        res = autorank(sub, order="descending", alpha=0.05,
                       force_mode="nonparametric", verbose=False)
        plot_stats(res, ax=ax)
        ax.set_title(f"{label}  —  {len(sub)} blocks, CD={res.cd:.2f}", fontsize=9)
    fig.suptitle(suptitle, fontsize=10.5, y=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  painel -> {outname}")


def main():
    d = pd.read_csv(MATRIX, index_col=0)
    streams = [i.split("#")[0] for i in d.index]
    ours_cols = [c for c in d.columns if c.startswith("Ours")]
    ranking = d[ours_cols].mean().sort_values(ascending=False)
    print("ranking das configs (macro-F1 medio):")
    for c, v in ranking.items():
        print(f"   {c[5:]:22} {v:.2f}")

    variants = [
        ("k3", [ranking.index[0]], "best configuration vs.\\ benchmark and baseline"),
        ("k5", list(ranking.index[:3]), "top-3 configurations vs.\\ benchmark and baseline"),
    ]
    for tag, cfgs, desc in variants:
        cols = cfgs + ["Benchmark", "Baseline"]
        print(f"\n=== {tag}: {', '.join(c[5:] for c in cfgs)} + benchmark + baseline ===")
        sub_all = d[cols]
        for rtag, label, pred in REGIMES:
            sub = sub_all[[pred(s) for s in streams]]
            if len(sub) < 3:
                continue
            run(sub, f"fig_cd_{tag}_{rtag}", label)
        panel(sub_all, streams, f"fig_cd_{tag}_panel",
              f"Critical Difference (Friedman + Nemenyi, $\\alpha$=0.05): "
              f"{desc.replace(chr(92) + ' ', ' ')}")

    print("\nfiguras salvas em", OUT)


if __name__ == "__main__":
    main()
