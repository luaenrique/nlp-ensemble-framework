#!/usr/bin/env python3
"""make_cd_paired_positional.py — CD individualizado com pareamento POSICIONAL.

Diferenca para make_cd_individualized.py: em vez de exigir que o numero do seed
coincida nos dois sistemas (interseccao {0,1,2,3} = 4 repeticoes), pareia a
r-esima repeticao de cada lado:

    ours   seeds ordenados: [0, 1, 2, 3, 4]
    bench  seeds ordenados: [0, 1, 2, 3, 10]
    blocos: (stream, r) para r = 0..4

Justificativa: o Friedman exige blocos pareados entre METODOS, nao que o rotulo
do seed signifique a mesma coisa nos dois code-bases (nao significa: RNGs e
ordens de inicializacao diferentes). Parear 0-com-0 ja e arbitrario; parear por
posicao e igualmente arbitrario e aproveita as 5 repeticoes de cada lado.

Streams em que o benchmark tem menos repeticoes usam min(n_ours, n_bench).
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import compare_benchmark as cb  # noqa: E402
from autorank import autorank, plot_stats  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "paper_figs")
BENCH_DIR = "/Users/luazangrande/Documents/benchmarking-approaches-fine-tuning-stream"
_BY_SEED = cb.find_benchmark_files_by_seed(BENCH_DIR)

E = {"jina-v2": "J", "modernbert": "MB"}
S = {"convex_hull": "gl", "convex_hull_per_class": "pc"}
OURS_SEEDS = [0, 1, 2, 3, 4]
W = 100
TOPN = 5

f1 = pd.read_csv(os.path.join(ROOT, "consolidated_thesis", "summary_thesis.csv"))
f1["ours_mean_f1"] = pd.to_numeric(f1["ours_mean_f1"], errors="coerce")

REGIMES = [
    ("semantic_shift", "Semantic shift ($P(X)$)", lambda ds: ds.endswith("-ss")),
    ("class_swap", "Class swap ($P(Y|X)$)", lambda ds: ds.endswith("-1")),
    ("class_shift", "Class shift ($P(Y|X)$)", lambda ds: ds.endswith("-2")),
]


def exp_for(ds):
    if ds.startswith("airbnb"):
        return os.path.join(ROOT, "experiment23_airbnb200k_kd35"), "rolling_kd3"
    if ds.startswith("yelp"):
        return os.path.join(ROOT, "experiment26_yelp_kd5"), "rolling"
    return os.path.join(ROOT, "experiment24_tech_kd35"), "rolling_kd3"


def ours_seed(ds, enc, sel, met, seed):
    exp, det = exp_for(ds)
    f = os.path.join(exp, ds, "per_window",
                     f"{enc}_{sel}_{det}_{met}_w{W}_pct100_s{seed}.csv")
    if not os.path.exists(f):
        return None, None
    d = pd.read_csv(f)
    return float(d["macro_f1"].mean()), d["window_pos"].values


def baseline_seed(ds, seed):
    exp, _ = exp_for(ds)
    best = None
    for enc in ["jina-v2", "modernbert"]:
        for w in [100, 200]:
            f = os.path.join(exp, ds, "per_window", f"{enc}_baseline_w{w}_s{seed}.csv")
            if os.path.exists(f):
                v = pd.read_csv(f)["macro_f1"].mean()
                best = v if best is None else max(best, v)
    return None if best is None else float(best)


def bench_seed(ds, seed, positions):
    if ds not in _BY_SEED or seed not in _BY_SEED[ds] or positions is None:
        return None
    d = pd.read_parquet(_BY_SEED[ds][seed], columns=["prediction", "label"])
    vals = cb.benchmark_windowed_macro_f1(d["prediction"].values, d["label"].values,
                                          positions, W)
    return float(np.nanmean(vals))


def build_matrix(topn=TOPN):
    g = (f1[f1.window_size == W]
         .groupby(["encoder", "selection", "metric"])["ours_mean_f1"]
         .mean().sort_values(ascending=False))
    top = list(g.head(topn).index)
    print("top configs:", [f"{E[e]}/{S[s]}/{m.upper()}/W{W}" for e, s, m in top])

    rows = {}
    for ds in sorted(f1.dataset.unique()):
        bseeds = sorted(_BY_SEED.get(ds, {}))
        n_rep = min(len(OURS_SEEDS), len(bseeds))
        for r in range(n_rep):
            o_seed, b_seed = OURS_SEEDS[r], bseeds[r]
            col, positions, ok = {}, None, True
            for (enc, sel, met) in top:
                sc, pos = ours_seed(ds, enc, sel, met, o_seed)
                if sc is None:
                    ok = False
                    break
                col[f"Ours {E[enc]}/{S[sel]}/{met.upper()}/W{W}"] = sc * 100
                if positions is None:
                    positions = pos
            if not ok:
                continue
            b = baseline_seed(ds, o_seed)
            bn = bench_seed(ds, b_seed, positions)
            if b is None or bn is None:
                continue
            col["Baseline"] = b * 100
            col["Benchmark"] = bn * 100
            rows[f"{ds}#r{r}"] = col

    data = pd.DataFrame(rows).T
    data.to_csv(os.path.join(OUT, "cd_matrix_paired_positional.csv"))
    print(f"blocos (stream x repeticao): {data.shape[0]}  |  metodos: {data.shape[1]}")
    return data


def run(data, tag, label, outname):
    res = autorank(data, order="descending", alpha=0.05,
                   force_mode="nonparametric", verbose=False)
    rk = res.rankdf["meanrank"].sort_values()
    best_ours = next(k for k in rk.index if k.startswith("Ours"))
    gap = rk[best_ours] - rk["Benchmark"]
    print(f"{tag:16} n={len(data):3}  CD={res.cd:.3f}  bench={rk['Benchmark']:.3f}  "
          f"ours={rk[best_ours]:.3f}  gap={gap:+.3f}  "
          f"-> {'tie' if gap < res.cd else 'benchmark wins'}")

    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 2.8))
    plot_stats(res, ax=ax)
    ax.set_title(f"Critical Difference — {label}\n"
                 f"Friedman + Nemenyi, 5 runs per system "
                 f"({len(data)} stream$\\times$run blocks, $\\alpha$=0.05)",
                 fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    data = build_matrix()
    run(data, "ALL", "all regimes", "fig_cd_paired_all")
    streams = [i.split("#")[0] for i in data.index]
    for tag, label, pred in REGIMES:
        sub = data[[pred(s) for s in streams]]
        run(sub, tag, label, f"fig_cd_paired_{tag}")
    print("figuras salvas em", OUT)


if __name__ == "__main__":
    main()
