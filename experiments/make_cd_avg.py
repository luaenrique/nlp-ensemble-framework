#!/usr/bin/env python3
"""make_cd_avg.py — CD diagrams no protocolo classico de Demsar (2006): as
seeds sao agregadas por MEDIA dentro de cada dataset, e cada dataset e um bloco
do Friedman. 44 blocos.

Contraste com make_cd_final.py, que usa (stream, seed) como bloco (174 blocos).
A diferenca de veredito entre os dois vem do numero de blocos: agregar reduz N,
o CD cresce, e o teste perde poder para distinguir. Reportar os dois.

Gera, para cada variante de numero de configs, o agregado e um painel por
regime de drift numa imagem so.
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


def stats(data):
    res = autorank(data, order="descending", alpha=0.05,
                   force_mode="nonparametric", verbose=False)
    rk = res.rankdf["meanrank"]
    ours = [c for c in data.columns if c.startswith("Ours")]
    o = min(rk[c] for c in ours)
    gap = o - rk["Benchmark"]
    return res, rk, o, gap


def one(data, outname, label):
    res, rk, o, gap = stats(data)
    print(f"  {outname:26} N={len(data):3} k={data.shape[1]} CD={res.cd:.3f} "
          f"bench={rk['Benchmark']:.3f} ours={o:.3f} gap={gap:+.3f} "
          f"-> {'TIE' if gap < res.cd else 'benchmark ahead'}")
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 2.2 + 0.25 * data.shape[1]))
    plot_stats(res, ax=ax)
    ax.set_title(f"Critical Difference — {label}\n"
                 f"Friedman + Nemenyi over {len(data)} datasets "
                 f"(seeds averaged), $\\alpha$=0.05", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def panel(agg, cols, outname, suptitle):
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(13, 2.0 + 0.55 * len(cols)))
    for ax, (rtag, label, pred) in zip(axes.ravel(), REGIMES):
        sub = agg.loc[[s for s in agg.index if pred(s)], cols]
        res, rk, o, gap = stats(sub)
        plot_stats(res, ax=ax)
        ax.set_title(f"{label}  —  {len(sub)} datasets, CD={res.cd:.2f}", fontsize=9)
    fig.suptitle(suptitle, fontsize=10.5, y=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  painel -> {outname}")


def main():
    d = pd.read_csv(MATRIX, index_col=0)
    d["stream"] = [i.split("#")[0] for i in d.index]
    agg = d.groupby("stream").mean()
    print(f"{len(d)} blocos (stream x seed) -> {len(agg)} datasets (seeds agregadas)\n")
    agg.to_csv(os.path.join(OUT, "cd_matrix_avg.csv"))

    ours = [c for c in agg.columns if c.startswith("Ours")]
    rank = agg[ours].mean().sort_values(ascending=False).index.tolist()

    for n, tag, desc in [(1, "best", "best configuration"),
                         (3, "top3", "top-3 configurations")]:
        cols = rank[:n] + ["Benchmark", "Baseline"]
        print(f"=== {desc} ===")
        for rtag, label, pred in REGIMES:
            sub = agg.loc[[s for s in agg.index if pred(s)], cols]
            if len(sub) < 3:
                continue
            one(sub, f"fig_cdavg_{tag}_{rtag}", label)
        panel(agg, cols, f"fig_cdavg_{tag}_panel",
              f"Critical Difference (Friedman + Nemenyi, $\\alpha$=0.05, seeds "
              f"averaged per dataset): {desc} vs. benchmark and baseline")
        print()

    print("figuras salvas em", OUT)


if __name__ == "__main__":
    main()
