#!/usr/bin/env python3
"""make_cd_seedavg.py — CD diagrams no protocolo de Demsar (2006): um bloco por
STREAM, com as seeds agregadas por media ANTES do teste.

Corrige make_cd_individualized.py, que usava (stream, seed) como bloco. Seeds do
mesmo stream compartilham os dados e nao sao observacoes independentes; usa-las
como blocos separados infla N, encolhe o CD (que escala com 1/sqrt(N)) e produz
significancia que nao foi ganha.

Reusa cd_matrix_individualized.csv (linhas "<stream>#s<seed>") e agrega por
stream, de modo que a unica diferenca em relacao ao individualizado seja o
agregamento -- mesmos metodos, mesmos dados, mesmas posicoes de janela.

LIMITACAO QUE PERMANECE, e que o paper deve declarar: os subsets de uma mesma
familia (airbnb-1-ss .. airbnb-5-ss) sao fatias do mesmo corpus, e yelp-binary e
yelp-5c derivam do mesmo corpus Yelp com granularidade de rotulo diferente.
Tratar cada stream como um dataset independente e a convencao da literatura de
concept drift, mas nao e independencia estrita.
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
    ("semantic_shift", "Semantic shift ($P(X)$)", lambda ds: ds.endswith("-ss")),
    ("class_swap", "Class swap ($P(Y|X)$)", lambda ds: ds.endswith("-1")),
    ("class_shift", "Class shift ($P(Y|X)$)", lambda ds: ds.endswith("-2")),
]


def run(data, tag, label):
    res = autorank(data, order="descending", alpha=0.05,
                   force_mode="nonparametric", verbose=False)
    rk = res.rankdf["meanrank"].sort_values()
    best_ours = next(k for k in rk.index if k.startswith("Ours"))
    gap = rk[best_ours] - rk["Benchmark"]
    tied = gap < res.cd
    print(f"{tag:16} N={len(data):3} streams  k={data.shape[1]}  CD={res.cd:.3f}  "
          f"bench={rk['Benchmark']:.3f}  ours={rk[best_ours]:.3f} ({best_ours[5:]})  "
          f"gap={gap:+.3f}  -> {'TIE' if tied else 'benchmark wins'}")

    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 2.8))
    plot_stats(res, ax=ax)
    ax.set_title(f"Critical Difference — {label}\n"
                 f"Friedman + Nemenyi over {len(data)} streams "
                 f"(seeds averaged per stream, $\\alpha$=0.05)", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_cd_seedavg_{tag}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    return rk, res.cd


def main():
    d = pd.read_csv(MATRIX, index_col=0)
    d["stream"] = [i.split("#")[0] for i in d.index]
    n_seeds = d.groupby("stream").size()
    agg = d.groupby("stream").mean()
    print(f"matriz individualizada: {len(d)} blocos (stream x seed)")
    print(f"apos agregar seeds:     {len(agg)} streams "
          f"({n_seeds.min()}-{n_seeds.max()} seeds por stream)\n")
    agg.to_csv(os.path.join(OUT, "cd_matrix_seedavg.csv"))

    # k=7: todas as top-5 configs + baseline + benchmark.
    print("=== k=7 (top-5 configs + baseline + benchmark) ===")
    for tag, label, pred in REGIMES:
        sub = agg[[pred(s) for s in agg.index]]
        if len(sub) < 3:
            print(f"{tag:16} pulado (apenas {len(sub)} streams)")
            continue
        run(sub, tag, label)

    # k=3: a pergunta do paper e se a NOSSA MELHOR config compete com o
    # benchmark. Comparar as 5 configs entre si gasta poder (CD cresce com k) em
    # uma pergunta que a tabela ja responde, e com N=13..15 por regime isso
    # inviabiliza qualquer deteccao. Com k=3 o CD cai o suficiente para o teste
    # distinguir de fato.
    best = agg.drop(columns=["Baseline", "Benchmark"]).mean().idxmax()
    print(f"\n=== k=3 ({best} + baseline + benchmark) ===")
    slim = agg[[best, "Benchmark", "Baseline"]]
    for tag, label, pred in REGIMES:
        sub = slim[[pred(s) for s in slim.index]]
        if len(sub) < 3:
            continue
        run(sub, f"{tag}_k3", label)

    print("\nfiguras salvas em", OUT)


if __name__ == "__main__":
    main()
