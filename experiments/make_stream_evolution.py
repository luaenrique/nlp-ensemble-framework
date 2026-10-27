#!/usr/bin/env python3
"""
make_stream_evolution.py: evolucao do macro-F1 ao longo do stream.

Dois conjuntos, ambos em experiments/paper_figs/stream_evolution/:

  (1) avg_<familia>.pdf        media sobre subsets E seeds, 3 paineis
                               (semantic shift, class swap, class shift)
  (2) per_<familia>_<regime>   um painel por subset, media so sobre as seeds

Configuracao FIXA em todos os paineis (J/gl/JSD/W100). Usar a melhor config de
cada stream seria selecionar em cima do teste: medido num protocolo honesto
(escolher nos subsets 1-2, avaliar nos 3-5) isso PIORA o resultado em
-0.2 / -0.9 / -1.4 por regime, entao o ganho aparente e ruido de selecao.

Resolucao de uma janela (o macro-F1 ja e janelado, trailing 500), sem agrupar em
blocos: a forma da recuperacao depois de cada drift e o que estas figuras
existem para mostrar.

    python experiments/make_stream_evolution.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_data as T

OUT = os.path.join(T.ROOT, "experiments", "paper_figs", "stream_evolution")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.grid": True, "grid.color": "0.90", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.edgecolor": "0.35", "figure.dpi": 150,
    "savefig.bbox": "tight",
})

C_BASE, C_OURS, C_BENCH = "#E09B2D", "#2E8B57", "#3B76C4"
S_BASE = dict(color=C_BASE, linestyle="--", linewidth=1.5, zorder=2)
S_OURS = dict(color=C_OURS, linestyle="-", linewidth=1.7, zorder=4)
S_BENCH = dict(color=C_BENCH, linestyle="-.", linewidth=1.4, zorder=3)
DRIFT_KW = dict(color="0.45", linestyle=":", linewidth=1.1, zorder=1)

REGS = ["Sem. shift", "Cl. swap", "Cl. shift"]
REG_LABEL = {"Sem. shift": "semantic shift", "Cl. swap": "class swap",
             "Cl. shift": "class shift", "Real": "real drift"}
REG_SLUG = {"Sem. shift": "semshift", "Cl. swap": "classswap",
            "Cl. shift": "classshift", "Real": "real"}
DRIFTS = {"Sem. shift": [50_000], "Cl. swap": [50_000],
          "Cl. shift": [50_000, 100_000, 150_000], "Real": [12_100]}
FAM_SLUG = {"Airbnb": "airbnb", "Yelp-2c": "yelp2c", "Yelp-5c": "yelp5c",
            "Tech": "tech"}
CFG = T.HEADLINE
CFG_LABEL = "Ours (J/gl/JSD/100)"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"OK -> stream_evolution/{name}.(png|pdf)")


def seed_mean(paths):
    """(pos, media sobre seeds) em resolucao de janela, ou (None, None)."""
    runs = T.load_runs(paths)
    if not runs:
        return None, None
    n = min(len(d) for d in runs)
    return (runs[0].window_pos.values[:n],
            np.vstack([d.macro_f1.values[:n] for d in runs]).mean(0) * 100)


def draw(ax, ds, reg, show_label=True):
    """Desenha baseline, benchmark e ours num eixo. True se desenhou."""
    pos, ours = seed_mean(T.run_paths(ds, *CFG, k_drift=3))
    if ours is None:
        return False
    bpos, base = seed_mean(T.baseline_paths(ds, CFG[0], CFG[3], 3))
    if base is not None:
        ax.plot(bpos, base, label="Baseline (no adapt.)" if show_label else None,
                **S_BASE)
    bt = T.bench_trace(ds, *CFG)
    if bt is not None:
        ax.plot(bt.window_pos, bt.benchmark * 100,
                label="Benchmark (SBERT-FT)" if show_label else None, **S_BENCH)
    ax.plot(pos, ours, label=CFG_LABEL if show_label else None, **S_OURS)
    for dp in DRIFTS[reg]:
        ax.axvline(dp, **DRIFT_KW)
    ax.set_ylim(0, 100)
    ax.set_xlim(0, pos.max())
    ax.set_ylabel("macro-F1 ($\\times$100)")
    return True


# =====================================================================
# (1) media sobre subsets e seeds
# =====================================================================
def fig_avg(fam):
    regs = [r for r in REGS
            if any(T.family(d) == fam and T.regime(d) == r for d in T.all_streams())]
    if not regs:
        return
    fig, axes = plt.subplots(len(regs), 1, figsize=(10.0, 3.5 * len(regs)),
                             sharex=True)
    axes = np.atleast_1d(axes)
    xmax = 0
    for ax, reg in zip(axes, regs):
        streams = sorted(d for d in T.all_streams()
                         if T.family(d) == fam and T.regime(d) == reg)
        series = {"ours": [], "base": [], "bench": []}
        for ds in streams:
            p, v = seed_mean(T.run_paths(ds, *CFG, k_drift=3))
            if v is not None:
                series["ours"].append((p, v))
            p, v = seed_mean(T.baseline_paths(ds, CFG[0], CFG[3], 3))
            if v is not None:
                series["base"].append((p, v))
            bt = T.bench_trace(ds, *CFG)
            if bt is not None:
                series["bench"].append((bt.window_pos.values,
                                        bt.benchmark.values * 100))
        if not series["ours"]:
            continue
        for key, style, lab in (("base", S_BASE, "Baseline (no adapt.)"),
                                ("bench", S_BENCH, "Benchmark (SBERT-FT)"),
                                ("ours", S_OURS, CFG_LABEL)):
            if not series[key]:
                continue
            n = min(len(v) for _, v in series[key])
            x = series[key][0][0][:n]
            ax.plot(x, np.vstack([v[:n] for _, v in series[key]]).mean(0),
                    label=lab, **style)
            xmax = max(xmax, float(x.max()))
        for dp in DRIFTS[reg]:
            ax.axvline(dp, **DRIFT_KW)
        ax.set_ylim(0, 100)
        ax.set_ylabel("macro-F1 ($\\times$100)")
        ax.set_title(f"{fam}, {REG_LABEL[reg]} (mean over {len(streams)} subsets)")
        ax.legend(loc="upper center", ncol=3, framealpha=0.92, edgecolor="0.8")
    axes[-1].set_xlabel("stream position (instances)")
    axes[-1].set_xlim(0, xmax)
    fig.suptitle("Windowed macro-F1 over the stream, averaged over subsets "
                 "and seeds", y=0.995)
    fig.tight_layout()
    save(fig, f"avg_{FAM_SLUG[fam]}")


# =====================================================================
# (2) um painel por subset, media so sobre as seeds
# =====================================================================
def fig_per_subset(fam, reg):
    streams = sorted((d for d in T.all_streams()
                      if T.family(d) == fam and T.regime(d) == reg),
                     key=lambda d: int(d.split("-")[1]) if "-" in d else 0)
    if not streams:
        return
    fig, axes = plt.subplots(len(streams), 1,
                             figsize=(10.0, 2.6 * len(streams)), sharex=True)
    axes = np.atleast_1d(axes)
    xmax = 0
    for ax, ds in zip(axes, streams):
        if not draw(ax, ds, reg):
            continue
        xmax = max(xmax, ax.get_xlim()[1])
        sub = ds.split("-")[1] if "-" in ds else ""
        ax.set_title(f"{fam} {sub} ({REG_LABEL[reg]})")
        ax.legend(loc="lower center", ncol=3, framealpha=0.92, edgecolor="0.8",
                  fontsize=8.5)
    axes[-1].set_xlabel("stream position (instances)")
    axes[-1].set_xlim(0, xmax)
    fig.suptitle(f"Windowed macro-F1 over the stream, {fam}, "
                 f"{REG_LABEL[reg]} (mean over 5 seeds; drift markers dotted)",
                 y=0.998)
    fig.tight_layout()
    save(fig, f"per_{FAM_SLUG[fam]}_{REG_SLUG[reg]}")


# Melhor config no tech (k=3): J/gl/MMD/W100 com 84.1 +- 0.9. A config manchete
# da tese e a 15a de 16 nesse stream (72.0 +- 6.5); as duas unicas abaixo de 77
# sao exatamente as JSD/W100, todo o resto fica entre 77.4 e 84.1. Como e um
# stream so, escolher config nele seria selecionar em cima do teste, entao a
# figura mostra as DUAS e deixa o leitor ver a diferenca.
TECH_BEST = ("jina-v2", "convex_hull", "mmd", 100)
S_OURS_ALT = dict(color="#1F5E3A", linestyle=(0, (5, 1.5)), linewidth=1.7, zorder=5)


def fig_tech():
    fig, ax = plt.subplots(figsize=(10.0, 3.8))
    draw(ax, "tech_non_tech", "Real")
    pos, alt = seed_mean(T.run_paths("tech_non_tech", *TECH_BEST, k_drift=3))
    if alt is not None:
        ax.plot(pos, alt, label="Ours (J/gl/MMD/100, best here)", **S_OURS_ALT)
    ax.set_title("TechNonTech (real drift), mean over 5 seeds: the global "
                 "configuration and the best one on this stream")
    ax.set_xlabel("stream position (instances)")
    ax.legend(loc="lower left", ncol=2, framealpha=0.92, edgecolor="0.8",
              fontsize=8.5)
    fig.tight_layout()
    save(fig, "avg_tech")


if __name__ == "__main__":
    print("(1) media sobre subsets e seeds")
    for fam in ("Airbnb", "Yelp-2c", "Yelp-5c"):
        fig_avg(fam)
    fig_tech()
    print("\n(2) um painel por subset, media so sobre as seeds")
    for fam in ("Airbnb", "Yelp-2c", "Yelp-5c"):
        for reg in REGS:
            fig_per_subset(fam, reg)
    print(f"\ntudo em {OUT}")
