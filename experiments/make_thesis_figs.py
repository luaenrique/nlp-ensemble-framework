#!/usr/bin/env python3
"""
make_thesis_figs.py: figuras da dissertacao, grayscale para impressao.

Gera em experiments/paper_figs/ (png + pdf):
  (tracos do stream agora em make_traces.py, em resolucao de janela e cor)
  fig_detector_kd3_kd5  efeito do limiar do detector, pareado por stream
  fig_top5_kd3_airbnb   top-5 configs vs baseline vs benchmark (grade kd3 completa)
  fig_top5_kd5_all      idem nos 44 streams (a grade de 16 configs so existe
                        completa em kd5; em kd3 o yelp tem so a config manchete)
  fig_deltas            ganho sobre o baseline e distancia ao benchmark

Impressao em P&B: identidade NUNCA sai so da cor. Linhas usam tom + estilo de
traco, caixas usam tom + hachura, e as series levam rotulo direto alem da legenda.

    python experiments/make_thesis_figs.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_data as T

OUT = os.path.join(T.ROOT, "experiments", "paper_figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.edgecolor": "0.4", "figure.dpi": 150,
    "savefig.bbox": "tight",
})

# tom + estilo de traco: legivel em P&B
LINE = {
    "Ours":      dict(color="0.15", linestyle="-",  linewidth=1.6, zorder=3),
    "Baseline":  dict(color="0.62", linestyle="--", linewidth=1.3, zorder=2),
    "Benchmark": dict(color="0.35", linestyle=":",  linewidth=1.6, zorder=4),
}
BOX = {  # tom + hachura
    "Ours":      dict(facecolor="0.55", hatch=None),
    "Baseline":  dict(facecolor="0.88", hatch="///"),
    "Benchmark": dict(facecolor="0.28", hatch=".."),
}
DRIFT_KW = dict(color="0.30", linestyle=(0, (1, 2)), linewidth=0.9, alpha=0.9, zorder=1)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"OK -> {OUT}/{name}.(png|pdf)")


def bucket(pos, vals, size=5000):
    b = {}
    for p, v in zip(pos, vals):
        b.setdefault((int(p) // size) * size, []).append(v)
    k = sorted(b)
    return np.array([x + size / 2 for x in k]), np.array([np.mean(b[x]) for x in k])


def mean_trace(paths, size=5000):
    """Media entre seeds do macro-F1 por janela, agrupado em buckets."""
    runs = T.load_runs(paths)
    if not runs:
        return None, None, None
    n = min(len(d) for d in runs)
    pos = runs[0].window_pos.values[:n]
    M = np.vstack([d.macro_f1.values[:n] for d in runs]) * 100
    x, m = bucket(pos, M.mean(axis=0), size)
    _, s = bucket(pos, M.std(axis=0), size)
    return x, m, s


# ── 1) tracos ────────────────────────────────────────────────────────────────
PANELS = [("airbnb-1-ss", "Airbnb, semantic shift"),
          ("airbnb-1-1",  "Airbnb, class swap"),
          ("airbnb-1-2",  "Airbnb, class shift"),
          ("yelp-1-ss",   "Yelp-2c, semantic shift"),
          ("yelp-1-1",    "Yelp-2c, class swap"),
          ("yelp-1-2",    "Yelp-2c, class shift")]
DRIFTS = {"ss": [50_000], "cs": [50_000], "csh": [50_000, 100_000, 150_000]}


def fig_traces():
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), sharey=False)
    note_hline = False
    for ax, (ds, title) in zip(axes.ravel(), PANELS):
        x, m, s = mean_trace(T.run_paths(ds, k_drift=3))
        xb, mb, _ = mean_trace(T.baseline_paths(ds, k_drift=3))
        ax.plot(xb, mb, label="Baseline", **LINE["Baseline"])
        ax.fill_between(x, m - s, m + s, color="0.15", alpha=0.12, lw=0, zorder=2)
        ax.plot(x, m, label="Ours", **LINE["Ours"])

        bt = T.bench_trace(ds)
        if bt is not None:
            xB, mB = bucket(bt.window_pos.values, bt.benchmark.values * 100)
            ax.plot(xB, mB, label="Benchmark", **LINE["Benchmark"])
        else:
            ax.axhline(T.bench_f1(ds), label="Benchmark (mean)", **LINE["Benchmark"])
            note_hline = True

        key = "ss" if ds.endswith("-ss") else ("cs" if ds.endswith("-1") else "csh")
        for dp in DRIFTS[key]:
            ax.axvline(dp, **DRIFT_KW)
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.set_xlim(0, max(x))
        ax.set_xticks(np.arange(0, max(x) + 1, 50_000))
        ax.set_xticklabels([f"{int(v/1000)}k" for v in np.arange(0, max(x) + 1, 50_000)])
    for ax in axes[:, 0]:
        ax.set_ylabel("Windowed macro-F1")
    for ax in axes[1, :]:
        ax.set_xlabel("Stream position")

    handles = [Line2D([], [], label=k, **LINE[k]) for k in ("Ours", "Baseline", "Benchmark")]
    handles.append(Line2D([], [], label="Drift point", **DRIFT_KW))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.045))
    sub = ("Shaded band: $\\pm$1 s.d. over 5 seeds. "
           + ("Dotted line is the benchmark's own trace where available, "
              "otherwise its run mean." if note_hline else ""))
    fig.suptitle("Adaptation under " + T.HEADLINE_TAG + ", $k_{drift}=3$", y=1.0)
    fig.text(0.5, -0.085, sub, ha="center", fontsize=7.5, color="0.35")
    fig.tight_layout()
    save(fig, "fig_traces_kd3")


# ── 2) kd3 vs kd5 ────────────────────────────────────────────────────────────
def fig_detector():
    rows = []
    for ds in T.all_streams():
        a, b = T.mean_f1(T.run_paths(ds, k_drift=3)), T.mean_f1(T.run_paths(ds, k_drift=5))
        if not (np.isnan(a) or np.isnan(b)):
            rows.append(dict(ds=ds, fam=T.family(ds), kd3=a, kd5=b))
    d = pd.DataFrame(rows)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0),
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    mk = {"Airbnb": "o", "Yelp-2c": "s", "Yelp-5c": "^", "Tech": "D"}
    lim = (0, 100)
    ax.plot(lim, lim, color="0.6", lw=1.0, ls="--", zorder=1)
    for fam in [f for f in T.FAM_ORDER if f in set(d.fam)]:
        g = d[d.fam == fam]
        ax.scatter(g.kd5, g.kd3, s=26, marker=mk[fam], facecolor="0.45",
                   edgecolor="0.1", linewidth=0.6,
                   label=f"{fam} ({len(g)})", zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("macro-F1 with $k_{drift}=5$")
    ax.set_ylabel("macro-F1 with $k_{drift}=3$")
    ax.set_title(f"Paired by stream ({len(d)} streams)")
    ax.legend(frameon=False, loc="lower right")
    ax.text(0.04, 0.95, "above the line:\n$k=3$ is better",
            transform=ax.transAxes, va="top", fontsize=7.5, color="0.3")

    d["delta"] = d.kd3 - d.kd5
    order = [f for f in T.FAM_ORDER if f in set(d.fam)]
    ax2.axhline(0, color="0.5", lw=1.0)
    bp = ax2.boxplot([d[d.fam == f].delta.values for f in order], patch_artist=True,
                     widths=0.55, medianprops=dict(color="0.1", lw=1.4),
                     flierprops=dict(marker="o", ms=3, mfc="0.5", mec="0.2"))
    for p in bp["boxes"]:
        p.set(facecolor="0.72", edgecolor="0.2", linewidth=0.8)
    for part in ("whiskers", "caps"):
        for p in bp[part]:
            p.set(color="0.3", linewidth=0.9)
    ax2.set_xticklabels(order)
    ax2.set_ylabel("macro-F1 gain of $k=3$ over $k=5$")
    ax2.set_title(f"Gain per family (wins {int((d.delta>0).sum())}/{len(d)})")
    fig.suptitle("Detector threshold is the dominant lever", y=1.0)
    fig.tight_layout()
    save(fig, "fig_detector_kd3_kd5")
    return d


# ── 3) top-5 configs ─────────────────────────────────────────────────────────
def _grid_frame(streams, k_drift):
    rows = []
    for ds in streams:
        for cfg in T.grid_configs(ds, k_drift):
            f1 = T.mean_f1(T.run_paths(ds, *cfg, k_drift=k_drift))
            if not np.isnan(f1):
                rows.append(dict(ds=ds, cfg=T.cfg_tag(*cfg), f1=f1))
    return pd.DataFrame(rows)


def fig_top5(streams, k_drift, name, subtitle):
    g = _grid_frame(streams, k_drift)
    full = g.groupby("cfg").ds.nunique()
    full = full[full == len(streams)].index
    g = g[g.cfg.isin(full)]
    top = g.groupby("cfg").f1.mean().sort_values(ascending=False).head(5).index.tolist()

    data, labels, styles = [], [], []
    for c in top:
        data.append(g[g.cfg == c].set_index("ds").f1.reindex(streams).values)
        labels.append(c); styles.append(BOX["Ours"])
    data.append(np.array([T.mean_f1(T.baseline_paths(d, k_drift=k_drift)) for d in streams]))
    labels.append("Baseline"); styles.append(BOX["Baseline"])
    data.append(np.array([T.bench_f1(d) for d in streams]))
    labels.append("Benchmark"); styles.append(BOX["Benchmark"])

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                    medianprops=dict(color="0.05", lw=1.5),
                    flierprops=dict(marker="o", ms=3, mfc="0.6", mec="0.2"))
    for box, st in zip(bp["boxes"], styles):
        box.set(edgecolor="0.15", linewidth=0.9, **st)
    for part in ("whiskers", "caps"):
        for p in bp[part]:
            p.set(color="0.3", linewidth=0.9)
    for i, v in enumerate(data):           # media como marcador, nao numero em tudo
        ax.scatter([i + 1], [np.mean(v)], marker="_", s=180, color="0.05", zorder=4)
    ax.axvline(5.5, color="0.6", lw=0.9, ls=":")
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Mean windowed macro-F1")
    ax.set_ylim(0, 100)
    ax.set_title(f"Top-5 configurations vs. baseline and benchmark ({len(streams)} streams)")
    ax.legend(handles=[Patch(label=k, edgecolor="0.15", **BOX[k])
                       for k in ("Ours", "Baseline", "Benchmark")],
              frameon=False, loc="lower left", ncol=3)
    fig.text(0.5, -0.06, subtitle + "  Dash inside each box is the mean.",
             ha="center", fontsize=7.5, color="0.35")
    fig.tight_layout()
    save(fig, name)
    return top, g


# ── 4) os dois deltas ────────────────────────────────────────────────────────
def fig_deltas():
    """Ganho sobre o baseline e distancia ao benchmark, nas mesmas unidades.

    Substitui a figura anterior, que normalizava pela razao
    (ours-base)/(bench-base): essa razao estoura 100% quando o metodo ganha do
    benchmark, fica indefinida quando base e bench quase coincidem, e assume o
    benchmark como teto, o que os proprios dados contradizem. Dois paineis em
    vez de um eixo duplo, porque as faixas sao muito diferentes.
    """
    d = pd.read_csv(os.path.join(OUT, "thesis_streams_kd3.csv"))
    d = d[d.reg != "Real"]
    order = [r for r in T.REGIME_ORDER if r in set(d.reg)]
    fams = [f for f in T.FAM_ORDER if f in set(d.fam)]
    tones = {"Airbnb": "0.70", "Yelp-2c": "0.48", "Yelp-5c": "0.26"}
    hat = {"Airbnb": "///", "Yelp-2c": None, "Yelp-5c": ".."}

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    specs = [(axes[0], lambda s: s.f1.mean() - s.base.mean(),
              r"$\Delta_{B}$: gain over own baseline",
              "What adaptation contributes"),
             (axes[1], lambda s: s.f1.mean() - s.bench.mean(),
              r"$\Delta_{S}$: distance to supervised benchmark",
              "What full supervision still buys")]
    w = 0.26
    for ax, fn, ylab, title in specs:
        for i, fam in enumerate(fams):
            xs, ys = [], []
            for j, reg in enumerate(order):
                sub = d[(d.fam == fam) & (d.reg == reg)]
                if len(sub):
                    xs.append(j + (i - 1) * w)
                    ys.append(fn(sub))
            b = ax.bar(xs, ys, width=w * 0.92, label=fam, facecolor=tones[fam],
                       edgecolor="0.15", linewidth=0.8, hatch=hat[fam])
            ax.bar_label(b, fmt="%+.1f", fontsize=7, padding=2, color="0.2")
        ax.axhline(0, color="0.2", lw=1.0)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.margins(y=0.22)
    axes[1].text(0.015, 0.06, "above 0: better than the\nsupervised benchmark",
                 transform=axes[1].transAxes, fontsize=7.5, color="0.3")
    axes[0].legend(frameon=False, ncol=3, loc="upper center")
    fig.suptitle("Adaptation contributes 26 to 55 points on every regime;\n"
                 "what remains depends on which distribution moved", y=1.06)
    fig.tight_layout()
    save(fig, "fig_deltas")


if __name__ == "__main__":
    dd = fig_detector()
    # Com o grid de 16 configuracoes completo em k=3 nas quatro familias, o
    # top-5 sai dos 44 streams no mesmo limiar dos resultados principais. A
    # versao em k=5, que existia so porque o grid em k=3 cobria apenas o
    # Airbnb, deixa de ser necessaria.
    top3, _ = fig_top5(T.all_streams(), 3, "fig_top5_kd3_all",
                       "Full 16-configuration grid at $k_{drift}=3$ on every "
                       "dataset.")
    fig_deltas()
    print("\ntop-5 kd3 (44 streams):", top3)
