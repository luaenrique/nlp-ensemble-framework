#!/usr/bin/env python3
"""
make_cd_individualized.py — CD diagram com SEEDS INDIVIDUALIZADAS.
Cada bloco do Friedman e um (stream, seed) em vez da media sobre seeds.
Seeds comuns entre ours {0..4} e benchmark {0,1,2,3,10} = {0,1,2,3}.
Metodos: top-N configs de ours (W100) + baseline + benchmark.
F1 por seed = media da macro-F1 janelada (trailing-500) do per_window daquele seed;
benchmark recomputado nas mesmas posicoes por seed.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import compare_benchmark as cb
from autorank import autorank, plot_stats

OUT = os.path.join(ROOT, "experiments", "paper_figs")
BENCH_DIR = "/Users/luazangrande/Documents/benchmarking-approaches-fine-tuning-stream"
_BY_SEED = cb.find_benchmark_files_by_seed(BENCH_DIR)

E = {"jina-v2": "J", "modernbert": "MB"}
S = {"convex_hull": "gl", "convex_hull_per_class": "pc"}
COMMON_SEEDS = [0, 1, 2, 3]
W = 100
TOPN = 5

f1 = pd.read_csv(os.path.join(ROOT, "consolidated_thesis", "summary_thesis.csv"))
f1["ours_mean_f1"] = pd.to_numeric(f1["ours_mean_f1"], errors="coerce")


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
    vals = cb.benchmark_windowed_macro_f1(d["prediction"].values, d["label"].values, positions, W)
    return float(np.nanmean(vals))


def main(topn=TOPN, outtag=""):
    g = (f1[f1.window_size == W].groupby(["encoder", "selection", "metric"])["ours_mean_f1"]
         .mean().sort_values(ascending=False))
    top = list(g.head(topn).index)
    print("top configs:", [f"{E[e]}/{S[s]}/{m.upper()}/W{W}" for e, s, m in top])

    rows = {}
    for ds in sorted(f1.dataset.unique()):
        for seed in COMMON_SEEDS:
            col, positions, ok = {}, None, True
            for (enc, sel, met) in top:
                sc, pos = ours_seed(ds, enc, sel, met, seed)
                if sc is None:
                    ok = False; break
                col[f"Ours {E[enc]}/{S[sel]}/{met.upper()}/W{W}"] = sc * 100
                if positions is None:
                    positions = pos
            if not ok:
                continue
            b = baseline_seed(ds, seed)
            bn = bench_seed(ds, seed, positions)
            if b is None or bn is None:
                continue
            col["Baseline"] = b * 100
            col["Benchmark"] = bn * 100
            rows[f"{ds}#s{seed}"] = col

    data = pd.DataFrame(rows).T
    print(f"blocos (stream x seed): {data.shape[0]}  |  metodos: {data.shape[1]}")
    data.to_csv(os.path.join(OUT, f"cd_matrix_individualized{outtag}.csv"))

    res = autorank(data, order="descending", alpha=0.05, force_mode="nonparametric", verbose=False)
    print(f"CD={res.cd:.3f}")
    print(res.rankdf[["meanrank"]].round(3).to_string())
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 2.8))
    plot_stats(res, ax=ax)
    ax.set_title(f"Critical Difference (Friedman + Nemenyi, individualized seeds: "
                 f"{data.shape[0]} stream$\\times$seed blocks, $\\alpha$=0.05)\n"
                 f"ours top-{topn} at W100; detector kd3 (Airbnb/Tech), kd5 (Yelp)",
                 fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_cd_individualized{outtag}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("salvo:", f"fig_cd_individualized{outtag}")


if __name__ == "__main__":
    main(topn=5, outtag="")
