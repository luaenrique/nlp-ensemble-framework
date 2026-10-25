#!/usr/bin/env python3
"""
make_traces.py: evolucao do macro-F1 ao longo do stream, por regime.

Substitui as versoes anteriores, que tinham dois defeitos:
  1. agrupavam as janelas em blocos de 5000 instancias, o que apaga justamente a
     forma da recuperacao depois de cada drift, que e o que a figura existe para
     mostrar. Aqui e resolucao por janela (1989 ou 1995 pontos).
  2. desenhavam o benchmark como linha horizontal porque o loader so procurava o
     traco em consolidated_thesis/traces (10 streams). Os tracos existem para os
     44, espalhados pelos comparison_thesis/ de cada experimento.

Cor com estilo de traco junto: a identidade nao depende so da cor, entao
continua legivel em P&B e para daltonismo.

Gera em experiments/paper_figs/ (png + pdf):
  fig_traces_airbnb    3 paineis (ss, cs, csh), media de subsets e seeds
  fig_traces_yelp2c    idem
  fig_traces_yelp5c    idem
  fig_traces_tech      stream unico

    python experiments/make_traces.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_data as T

OUT = os.path.join(T.ROOT, "experiments", "paper_figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.grid": True, "grid.color": "0.90", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.edgecolor": "0.35", "figure.dpi": 150,
    "savefig.bbox": "tight",
})

STYLE = {
    "Baseline (no adapt.)":  dict(color="#E09B2D", linestyle="--",
                                  linewidth=1.5, zorder=2),
    "Ours (J/gl/JSD/W100)":  dict(color="#2E8B57", linestyle="-",
                                  linewidth=1.7, zorder=4),
    "Benchmark (SBERT-FT)":  dict(color="#3B76C4", linestyle="-.",
                                  linewidth=1.4, zorder=3),
}
DRIFT_KW = dict(color="0.45", linestyle=":", linewidth=1.1, zorder=1)
REGS = ["Sem. shift", "Cl. swap", "Cl. shift"]
REG_LABEL = {"Sem. shift": "semantic shift", "Cl. swap": "class swap",
             "Cl. shift": "class shift"}
DRIFTS = {"Sem. shift": [50_000], "Cl. swap": [50_000],
          "Cl. shift": [50_000, 100_000, 150_000], "Real": [12_100]}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"OK -> {name}.(png|pdf)")


def _stack(series):
    """Empilha series de comprimentos possivelmente diferentes, truncando."""
    if not series:
        return None, None
    n = min(len(v) for _, v in series)
    X = series[0][0][:n]
    M = np.vstack([v[:n] for _, v in series])
    return X, M


def regime_curves(fam, reg, cfg=None, k_drift=3):
    """Media sobre subsets e seeds, em resolucao de janela."""
    cfg = cfg or T.HEADLINE
    streams = sorted(d for d in T.all_streams()
                     if T.family(d) == fam and T.regime(d) == reg)
    ours, base, bench = [], [], []
    for ds in streams:
        runs = T.load_runs(T.run_paths(ds, *cfg, k_drift=k_drift))
        if runs:
            n = min(len(d) for d in runs)
            pos = runs[0].window_pos.values[:n]
            ours.append((pos, np.vstack([d.macro_f1.values[:n]
                                         for d in runs]).mean(0) * 100))
        bruns = T.load_runs(T.baseline_paths(ds, cfg[0], cfg[3], k_drift))
        if bruns:
            n = min(len(d) for d in bruns)
            base.append((bruns[0].window_pos.values[:n],
                         np.vstack([d.macro_f1.values[:n]
                                    for d in bruns]).mean(0) * 100))
        bt = T.bench_trace(ds, *cfg)
        if bt is not None:
            bench.append((bt.window_pos.values, bt.benchmark.values * 100))
    return dict(streams=streams, ours=_stack(ours), base=_stack(base),
                bench=_stack(bench))


def fig_family(fam, name, k_drift=3, cfg=None):
    cfg = cfg or T.HEADLINE
    fig, axes = plt.subplots(len(REGS), 1, figsize=(10.0, 10.5), sharex=True)
    for ax, reg in zip(axes, REGS):
        c = regime_curves(fam, reg, cfg, k_drift)
        if c["ours"][0] is None:
            continue
        for key, pack in (("Baseline (no adapt.)", c["base"]),
                          ("Benchmark (SBERT-FT)", c["bench"]),
                          ("Ours (J/gl/JSD/W100)", c["ours"])):
            if pack is None or pack[0] is None:
                continue
            X, M = pack
            ax.plot(X, M.mean(0), label=key, **STYLE[key])
        for dp in DRIFTS[reg]:
            ax.axvline(dp, **DRIFT_KW)
        ax.set_title(f"{fam}, {REG_LABEL[reg]} "
                     f"(mean over {len(c['streams'])} subsets)")
        ax.set_ylim(0, 100)
        ax.set_ylabel("macro-F1 ($\\times$100)")
        ax.legend(loc="upper center", ncol=3, framealpha=0.92,
                  edgecolor="0.8", fontsize=9)
    axes[-1].set_xlabel("stream position (instances)")
    axes[-1].set_xlim(0, max(c["ours"][0]))
    fig.suptitle("Windowed macro-F1 over the stream, averaged over subsets "
                 f"and seeds ($k_{{drift}}={k_drift}$)", y=0.995)
    fig.tight_layout()
    save(fig, name)


def fig_tech():
    cfg = ("jina-v2", "convex_hull", "mmd", 100)    # melhor config neste stream
    fig, ax = plt.subplots(figsize=(10.0, 3.8))
    runs = T.load_runs(T.run_paths("tech_non_tech", *cfg, k_drift=3))
    n = min(len(d) for d in runs)
    pos = runs[0].window_pos.values[:n]
    M = np.vstack([d.macro_f1.values[:n] for d in runs]) * 100
    bruns = T.load_runs(T.baseline_paths("tech_non_tech", cfg[0], cfg[3], 3))
    nb = min(len(d) for d in bruns)
    ax.plot(bruns[0].window_pos.values[:nb],
            np.vstack([d.macro_f1.values[:nb] for d in bruns]).mean(0) * 100,
            label="Baseline (no adapt.)", **STYLE["Baseline (no adapt.)"])
    bt = T.bench_trace("tech_non_tech", *cfg)
    if bt is not None:
        ax.plot(bt.window_pos, bt.benchmark * 100,
                label="Benchmark (SBERT-FT)", **STYLE["Benchmark (SBERT-FT)"])
    ax.fill_between(pos, M.mean(0) - M.std(0), M.mean(0) + M.std(0),
                    color=STYLE["Ours (J/gl/JSD/W100)"]["color"], alpha=0.18, lw=0)
    ax.plot(pos, M.mean(0), label="Ours (J/gl/MMD/W100)",
            **STYLE["Ours (J/gl/JSD/W100)"])
    ax.axvline(12_100, **DRIFT_KW)
    ax.set_ylim(0, 100)
    ax.set_xlim(0, pos.max())
    ax.set_xlabel("stream position (instances)")
    ax.set_ylabel("macro-F1 ($\\times$100)")
    ax.set_title("TechNonTech (real drift), J/gl/MMD/W100, mean over 5 seeds")
    ax.legend(loc="lower left", ncol=3, framealpha=0.92, edgecolor="0.8")
    fig.tight_layout()
    save(fig, "fig_traces_tech")


if __name__ == "__main__":
    fig_family("Airbnb", "fig_traces_airbnb")
    fig_family("Yelp-2c", "fig_traces_yelp2c")
    fig_family("Yelp-5c", "fig_traces_yelp5c")
    fig_tech()
    print("\ntracos prontos")
