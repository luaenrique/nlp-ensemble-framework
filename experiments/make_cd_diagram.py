#!/usr/bin/env python3
"""
make_cd_diagram.py — Critical Difference diagram (Friedman + Nemenyi via autorank),
no formato do notebook do orientador. Datasets nas linhas, metodos nas colunas,
UMA nota por celula (macro-F1 media sobre seeds). Config FIXA do ours por metodo
(nada de "melhor por dataset") para o teste ser valido.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autorank import autorank, plot_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "paper_figs")
os.makedirs(OUT, exist_ok=True)

f1 = pd.read_csv(os.path.join(ROOT, "consolidated_thesis", "summary_thesis.csv"))
for c in ["ours_mean_f1", "bench_mean_f1", "baseline_mean_f1"]:
    f1[c] = pd.to_numeric(f1[c], errors="coerce")

E = {"jina-v2": "J", "modernbert": "MB"}
S = {"convex_hull": "gl", "convex_hull_per_class": "pc"}

# metodos = 8 configs de ours em W100 (config fixa) + baseline + benchmark
OURS_CFGS = [(e, s, m) for e in ["jina-v2", "modernbert"]
             for s in ["convex_hull", "convex_hull_per_class"]
             for m in ["jsd", "mmd"]]
W = 100

def build_matrix():
    rows = {}
    for ds, d in f1.groupby("dataset"):
        col = {}
        ok = True
        for e, s, m in OURS_CFGS:
            r = d[(d.encoder == e) & (d.selection == s) & (d.metric == m) & (d.window_size == W)]
            if len(r) == 0 or pd.isna(r.ours_mean_f1.iloc[0]):
                ok = False; break
            col[f"Ours {E[e]}/{S[s]}/{m.upper()}/W{W}"] = r.ours_mean_f1.iloc[0] * 100
        if not ok:
            continue
        col["Baseline"] = d.baseline_mean_f1.max() * 100
        col["Benchmark"] = d.bench_mean_f1.mean() * 100
        rows[ds] = col
    return pd.DataFrame(rows).T


def _cfg_full_label(e, s, m, w):
    return f"{E[e]}/{S[s]}/{m.upper()}/W{int(w)}"


def best_worst_configs():
    """Melhor e pior config de ours (media do ours_mean_f1 sobre datasets),
    entre TODAS as configs (encoder x selection x metric x window)."""
    g = (f1.dropna(subset=["ours_mean_f1"])
         .groupby(["encoder", "selection", "metric", "window_size"])["ours_mean_f1"]
         .mean().sort_values(ascending=False))
    return g.index[0], g.index[-1], g  # best, worst, ranking


def build_matrix_bestworst(best, worst):
    (be, bs, bm, bw) = best
    (we, ws, wm, ww) = worst
    b_lab = f"Ours best ({_cfg_full_label(be, bs, bm, bw)})"
    w_lab = f"Ours worst ({_cfg_full_label(we, ws, wm, ww)})"
    rows = {}
    for ds, d in f1.groupby("dataset"):
        rb = d[(d.encoder == be) & (d.selection == bs) & (d.metric == bm) & (d.window_size == bw)]
        rw = d[(d.encoder == we) & (d.selection == ws) & (d.metric == wm) & (d.window_size == ww)]
        if len(rb) == 0 or len(rw) == 0 or pd.isna(rb.ours_mean_f1.iloc[0]) or pd.isna(rw.ours_mean_f1.iloc[0]):
            continue
        rows[ds] = {b_lab: rb.ours_mean_f1.iloc[0] * 100,
                    w_lab: rw.ours_mean_f1.iloc[0] * 100,
                    "Baseline": d.baseline_mean_f1.max() * 100,
                    "Benchmark": d.bench_mean_f1.mean() * 100}
    return pd.DataFrame(rows).T


def run_cd(data, outname, title):
    res = autorank(data, order="descending", alpha=0.05,
                   force_mode="nonparametric", verbose=False)
    print(f"\n[{outname}] CD={res.cd:.3f}  ({data.shape[0]} datasets)")
    print(res.rankdf[["meanrank"]].round(3).to_string())
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 2.8))
    plot_stats(res, ax=ax)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    return res


def main():
    # (1) versao completa: 8 configs W100 + baseline + benchmark
    data = build_matrix()
    data.to_csv(os.path.join(OUT, "cd_matrix.csv"))
    run_cd(data, "fig_cd_diagram",
           f"Critical Difference (Friedman + Nemenyi, {data.shape[0]} streams, alpha=0.05)\n"
           f"ours configs at W100; detector kd3 (Airbnb/Tech), kd5 (Yelp)")

    # (2) versao enxuta: melhor + pior config de ours vs baseline vs benchmark
    best, worst, ranking = best_worst_configs()
    print("\n=== config ranking (media ours_mean_f1 sobre datasets) ===")
    print("BEST :", best, round(ranking.iloc[0], 4))
    print("WORST:", worst, round(ranking.iloc[-1], 4))
    dbw = build_matrix_bestworst(best, worst)
    dbw.to_csv(os.path.join(OUT, "cd_matrix_bestworst.csv"))
    run_cd(dbw, "fig_cd_diagram_bestworst",
           f"Critical Difference: best/worst config vs. baseline vs. benchmark "
           f"({dbw.shape[0]} streams)\ndetector kd3 (Airbnb/Tech), kd5 (Yelp)")
    print("\nfiguras salvas em", OUT)


if __name__ == "__main__":
    main()
