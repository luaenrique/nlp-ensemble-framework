#!/usr/bin/env python3
"""
make_appendix.py: figuras e tabelas do apendice de resultados suplementares.

Tudo em rolling_kd3, excecao declarada na legenda onde a grade completa de 16
configs so existe em kd5 (no yelp o exp-28 rodou so a config manchete em kd3).
Nao precisa de GPU, so le os per_window.

Gera em experiments/paper_figs/:
  fig_cd_kd3            diferenca critica (Friedman + Nemenyi), 3 metodos
  fig_traces_yelp5_avg  yelp 5 classes, media de subsets e seeds, por regime
  fig_traces_tech_avg   TechNonTech com J/gl/MMD/W100
  fig_streams_airbnb    evolucao COMPLETA: um painel por regime, uma linha por subset
  fig_streams_yelp2c    idem
  fig_streams_yelp5c    idem
  fig_exec_time_kd3     tempo de parede por run, recalculado
  tab_streams_kd3.tex   resultado por stream (3 tabelas)
  tab_top5_datasets.tex top-5 configs por familia
  tab_grid_airbnb.tex   grade completa de 16 configs no Airbnb

    python experiments/make_appendix.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import friedmanchisquare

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

LINE = {
    "Ours":      dict(color="0.15", linestyle="-",  linewidth=1.6, zorder=3),
    "Baseline":  dict(color="0.62", linestyle="--", linewidth=1.3, zorder=2),
    "Benchmark": dict(color="0.35", linestyle=":",  linewidth=1.6, zorder=4),
}
BOX = {
    "Ours":      dict(facecolor="0.55", hatch=None),
    "Baseline":  dict(facecolor="0.88", hatch="///"),
    "Benchmark": dict(facecolor="0.28", hatch=".."),
}
DRIFT_KW = dict(color="0.30", linestyle=(0, (1, 2)), linewidth=0.9, alpha=0.9, zorder=1)
REG_TEX = {"Sem. shift": r"Sem.\ shift", "Cl. swap": r"Cl.\ swap",
           "Cl. shift": r"Cl.\ shift", "Real": "Real"}
DRIFTS = {"Sem. shift": [50_000], "Cl. swap": [50_000],
          "Cl. shift": [50_000, 100_000, 150_000], "Real": [12_100]}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"OK -> {name}.(png|pdf)")


def write(name, tex):
    open(os.path.join(OUT, name), "w").write(tex)
    print(f"OK -> {name}")


def bucket(pos, vals, size=5000):
    b = {}
    for p, v in zip(pos, vals):
        b.setdefault((int(p) // size) * size, []).append(v)
    k = sorted(b)
    return np.array([x + size / 2 for x in k]), np.array([np.mean(b[x]) for x in k])


def seed_mean_trace(paths, size=5000):
    """Media entre seeds do macro-F1 por janela, em buckets. (x, mean, sd)."""
    runs = T.load_runs(paths)
    if not runs:
        return None, None, None
    n = min(len(d) for d in runs)
    pos = runs[0].window_pos.values[:n]
    M = np.vstack([d.macro_f1.values[:n] for d in runs]) * 100
    x, m = bucket(pos, M.mean(axis=0), size)
    _, s = bucket(pos, M.std(axis=0), size)
    return x, m, s


# =====================================================================
# 1) Diagrama de diferenca critica
# =====================================================================
# q_alpha do teste de Nemenyi (studentized range / sqrt(2)), alpha = 0.05
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
       7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def _cd_panel(ax, names, ranks, n_streams, title):
    k = len(names)
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n_streams))
    lo, hi = 0.75, k + 0.25
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.75, 1.25)
    ax.axis("off")
    ax.plot([lo, hi], [0, 0], color="0.2", lw=1.2)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.08], color="0.2", lw=1.0)
        ax.text(t, 0.14, str(t), ha="center", fontsize=8, color="0.25")
    srt = sorted(range(k), key=lambda i: ranks[i])
    for pos, idx in enumerate(srt):
        r, y = ranks[idx], 0.42 + 0.22 * pos
        ax.plot([r, r], [0.02, y], color="0.3", lw=0.9)
        ax.annotate(f"{names[idx]} ({r:.2f})", xy=(r, y), xytext=(4, -3),
                    textcoords="offset points", fontsize=8, color="0.1")
    y = -0.22
    drawn = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks[srt[j + 1]] - ranks[srt[i]] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in drawn):
            drawn.append((i, j))
            ax.plot([ranks[srt[i]], ranks[srt[j]]], [y, y], color="0.1", lw=3.2,
                    solid_capstyle="round")
            y -= 0.16
    ax.plot([lo + 0.08, lo + 0.08 + cd], [1.08, 1.08], color="0.2", lw=1.6)
    ax.text(lo + 0.08 + cd / 2, 1.14, f"CD = {cd:.2f}", ha="center",
            fontsize=7.5, color="0.25")
    ax.set_title(title, fontsize=9)


def fig_cd():
    rows = []
    for ds in T.all_streams():
        o = T.mean_f1(T.run_paths(ds, k_drift=3))
        b = T.mean_f1(T.baseline_paths(ds, k_drift=3))
        s = T.bench_f1(ds)
        if not any(np.isnan(v) for v in (o, b, s)):
            rows.append(dict(ds=ds, reg=T.regime(ds), Ours=o, Baseline=b, Benchmark=s))
    d = pd.DataFrame(rows)
    names = ["Ours", "Baseline", "Benchmark"]
    subsets = [("All streams", d),
               ("Semantic shift only", d[d.reg == "Sem. shift"]),
               ("Class swap and class shift",
                d[d.reg.isin(["Cl. swap", "Cl. shift"])])]
    fig, axes = plt.subplots(len(subsets), 1, figsize=(7.0, 5.6))
    for ax, (title, sub) in zip(np.atleast_1d(axes), subsets):
        M = sub[names].values
        ranks = np.vstack([pd.Series(-row).rank().values for row in M])
        avg = ranks.mean(axis=0)
        try:
            p = friedmanchisquare(*[M[:, i] for i in range(len(names))]).pvalue
            ptxt = (f"Friedman $p = {p:.1e}$" if p < 0.01
                    else f"Friedman $p = {p:.3f}$")
        except Exception:
            ptxt = "Friedman n/a"
        _cd_panel(ax, names, avg, len(sub), f"{title} ($n = {len(sub)}$), {ptxt}")
    fig.suptitle("Critical difference, " + T.HEADLINE_TAG + " at $k_{drift}=3$",
                 y=1.02)
    fig.tight_layout()
    save(fig, "fig_cd_kd3")
    return d


# =====================================================================
# 2) Tracos medios por regime
# =====================================================================
def fig_traces_family_avg(fam, name, title, cfg=None, k_drift=3):
    cfg = cfg or T.HEADLINE
    regs = ["Sem. shift", "Cl. swap", "Cl. shift"]
    fig, axes = plt.subplots(len(regs), 1, figsize=(8.0, 7.0), sharex=True)
    for ax, reg in zip(axes, regs):
        streams = sorted(d for d in T.all_streams()
                         if T.family(d) == fam and T.regime(d) == reg)
        co, cb = [], []
        for ds in streams:
            x, m, _ = seed_mean_trace(T.run_paths(ds, *cfg, k_drift=k_drift))
            xb, mb, _ = seed_mean_trace(
                T.baseline_paths(ds, cfg[0], cfg[3], k_drift))
            if m is not None:
                co.append((x, m))
            if mb is not None:
                cb.append((xb, mb))
        if not co:
            continue
        n = min(len(m) for _, m in co)
        x = co[0][0][:n]
        O = np.vstack([m[:n] for _, m in co])
        ax.fill_between(x, O.mean(0) - O.std(0), O.mean(0) + O.std(0),
                        color="0.15", alpha=0.12, lw=0)
        ax.plot(x, O.mean(0), label="Ours", **LINE["Ours"])
        if cb:
            nb = min(len(m) for _, m in cb)
            ax.plot(cb[0][0][:nb], np.vstack([m[:nb] for _, m in cb]).mean(0),
                    label="Baseline", **LINE["Baseline"])
        ax.axhline(np.nanmean([T.bench_f1(ds) for ds in streams]),
                   label="Benchmark (mean)", **LINE["Benchmark"])
        for dp in DRIFTS[reg]:
            ax.axvline(dp, **DRIFT_KW)
        ax.set_title(f"{reg} ({len(streams)} subsets)")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Windowed macro-F1")
    axes[-1].set_xlabel("Stream position")
    ticks = np.arange(0, 200_001, 50_000)
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([f"{int(v/1000)}k" for v in ticks])
    handles = [Line2D([], [], label=k, **LINE[k])
               for k in ("Ours", "Baseline", "Benchmark")]
    handles.append(Line2D([], [], label="Drift point", **DRIFT_KW))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    save(fig, name)


def fig_traces_tech():
    cfg = ("jina-v2", "convex_hull", "mmd", 100)     # melhor config neste stream
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    x, m, s = seed_mean_trace(T.run_paths("tech_non_tech", *cfg, k_drift=3), size=500)
    xb, mb, _ = seed_mean_trace(
        T.baseline_paths("tech_non_tech", cfg[0], cfg[3], 3), size=500)
    ax.fill_between(x, m - s, m + s, color="0.15", alpha=0.12, lw=0)
    ax.plot(x, m, label="Ours", **LINE["Ours"])
    ax.plot(xb, mb, label="Baseline", **LINE["Baseline"])
    ax.axhline(T.bench_f1("tech_non_tech"), label="Benchmark (mean)",
               **LINE["Benchmark"])
    ax.axvline(12_100, **DRIFT_KW)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Stream position")
    ax.set_ylabel("Windowed macro-F1")
    ax.set_title("TechNonTech (real drift), " + T.cfg_tag(*cfg)
                 + " at $k_{drift}=3$")
    ax.legend(frameon=False, loc="lower right", ncol=3)
    fig.tight_layout()
    save(fig, "fig_traces_tech_avg")


# =====================================================================
# 3) Evolucao COMPLETA: uma linha por subset
# =====================================================================
def fig_streams_full(fam, name):
    regs = ["Sem. shift", "Cl. swap", "Cl. shift"]
    tones = ["0.05", "0.30", "0.46", "0.60", "0.74"]
    dashes = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    fig, axes = plt.subplots(len(regs), 1, figsize=(8.2, 7.2), sharex=True)
    for ax, reg in zip(axes, regs):
        streams = sorted(d for d in T.all_streams()
                         if T.family(d) == fam and T.regime(d) == reg)
        for ds in streams:
            x, m, _ = seed_mean_trace(T.run_paths(ds, k_drift=3))
            if m is None:
                continue
            # estilo indexado pelo NUMERO do subset, nao pela posicao na lista:
            # yelp-ss nao tem subset 2, entao indexar por posicao faria o mesmo
            # traco significar subsets diferentes em paineis diferentes
            sub = int(ds.split("-")[1])
            ax.plot(x, m, color=tones[(sub - 1) % len(tones)],
                    linestyle=dashes[(sub - 1) % len(dashes)], lw=1.3,
                    label=f"subset {sub}")
        if streams:
            ax.axhline(np.nanmean([T.bench_f1(d) for d in streams]),
                       color="0.35", linestyle=":", lw=1.5, zorder=1)
        for dp in DRIFTS[reg]:
            ax.axvline(dp, **DRIFT_KW)
        ax.set_title(f"{reg}  (horizontal dotted line: benchmark mean)")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Windowed macro-F1")
    axes[-1].set_xlabel("Stream position")
    # legenda unica montada da UNIAO dos subsets, nao de um painel so
    subs = sorted({int(d.split("-")[1]) for d in T.all_streams()
                   if T.family(d) == fam})
    fig.legend(handles=[Line2D([], [], color=tones[(x - 1) % len(tones)],
                               linestyle=dashes[(x - 1) % len(dashes)], lw=1.3,
                               label=f"subset {x}") for x in subs],
               loc="lower center", ncol=len(subs), frameon=False,
               bbox_to_anchor=(0.5, -0.025))
    ticks = np.arange(0, 200_001, 50_000)
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([f"{int(v/1000)}k" for v in ticks])
    fig.suptitle(f"{fam}: every subset, " + T.HEADLINE_TAG
                 + " at $k_{drift}=3$", y=1.0)
    fig.tight_layout()
    save(fig, name)


# =====================================================================
# 4) Tempo de parede
# =====================================================================
def fig_exec_time():
    rows = []
    for ds in [d for d in T.all_streams() if d.startswith("airbnb")]:
        for lbl, paths in (("Ours (adaptive)", T.run_paths(ds, k_drift=3)),
                           ("Baseline (inference only)",
                            T.baseline_paths(ds, k_drift=3))):
            for d in T.load_runs(paths):
                if "wall_time_s" in d.columns:
                    rows.append(dict(method=lbl, minutes=d.wall_time_s.sum() / 60))
    df = pd.DataFrame(rows)
    order = ["Ours (adaptive)", "Baseline (inference only)", "Benchmark (SBERT-FT)"]
    data = [df[df.method == order[0]].minutes.values,
            df[df.method == order[1]].minutes.values,
            np.array([43.8])]       # medido: 43.8 +- 3.7 min em 15 runs
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.55,
                    medianprops=dict(color="0.05", lw=1.5),
                    flierprops=dict(marker="o", ms=3, mfc="0.6", mec="0.2"))
    for box, st in zip(bp["boxes"],
                       [BOX["Ours"], BOX["Baseline"], BOX["Benchmark"]]):
        box.set(edgecolor="0.15", linewidth=0.9, **st)
    for part in ("whiskers", "caps"):
        for p in bp[part]:
            p.set(color="0.3", linewidth=0.9)
    ax.set_yticklabels(order)
    ax.set_xlabel("Wall-clock minutes per 200k-instance run")
    ax.set_title("Cost per run on the Airbnb streams, $k_{drift}=3$")
    fig.text(0.5, -0.12,
             "Benchmark shown as its measured mean (43.8 min over 15 runs). "
             "Our timer covers the stream loop; the benchmark's also includes "
             "model construction.", ha="center", fontsize=7.5, color="0.35")
    fig.tight_layout()
    save(fig, "fig_exec_time_kd3")


# =====================================================================
# 5) Tabelas
# =====================================================================
def tab_streams():
    d = pd.read_csv(os.path.join(OUT, "thesis_streams_kd3.csv"))
    out = []
    for fam, label, lab in (("Airbnb", "Airbnb", "tab:streams_airbnb"),
                            ("Yelp-2c", "two-class Yelp", "tab:streams_yelp2c"),
                            ("Yelp-5c", "five-class Yelp", "tab:streams_yelp5c")):
        s = d[d.fam == fam].copy()
        s["ord"] = s.reg.map({r: i for i, r in enumerate(T.REGIME_ORDER)})
        s = s.sort_values(["ord", "ds"])
        L = [r"\begin{table}[htbp]", r"  \centering",
             r"  \caption{Per-stream results on " + label + r" for \texttt{"
             + T.HEADLINE_TAG + r"} with $k_{\text{drift}}=3$. Ad.\ is the mean "
             r"number of adaptation events per run and Rate the fraction of "
             r"windows that triggered one. $\Delta_{\text{B}}$ and "
             r"$\Delta_{\text{S}}$ are the gain over the non-adapted baseline and "
             r"the distance to the supervised benchmark. The $\pm$ term is the "
             r"standard deviation across five seeds.}",
             r"  \label{" + lab + "}", r"  \small",
             r"  \setlength{\tabcolsep}{4.5pt}",
             r"  \begin{tabular}{@{}llrr@{\,}lrrrrrr@{}}", r"    \toprule",
             r"    Stream & Regime & $n$ & \multicolumn{2}{c}{Ours} & Base. "
             r"& Bench. & $\Delta_{\text{B}}$ & $\Delta_{\text{S}}$ & Ad. "
             r"& Rate (\%) \\", r"    \midrule"]
        prev = None
        for _, r in s.iterrows():
            if prev is not None and r.reg != prev:
                L.append(r"    \midrule")
            prev = r.reg
            nm = r"\texttt{" + r.ds.replace("_", r"\_") + "}"
            sd = "" if r.sd != r.sd else f"$\\pm${r.sd:.1f}"
            L.append(f"    {nm:26} & {REG_TEX[r.reg]:12} & {int(r.seeds)} & "
                     f"{r.f1:.1f} & {sd:9} & {r.base:.1f} & {r.bench:.1f} & "
                     f"${r.f1 - r.base:+.1f}$ & ${r.f1 - r.bench:+.1f}$ & "
                     f"{r.n_adapt:.0f} & {r.adapt_rate * 100:.1f} " + r"\\")
        L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
        out.append("\n".join(L))
    write("tab_streams_kd3.tex", "\n\n".join(out) + "\n")


def tab_top5():
    rows = []
    kd_by_fam = {}
    for ds in T.all_streams():
        kd = 3 if len(T.grid_configs(ds, 3)) == 16 else 5
        kd_by_fam[T.family(ds)] = kd
        for cfg in T.grid_configs(ds, kd):
            f1 = T.mean_f1(T.run_paths(ds, *cfg, k_drift=kd))
            if not np.isnan(f1):
                rows.append(dict(fam=T.family(ds), cfg=T.cfg_tag(*cfg), f1=f1))
    g = pd.DataFrame(rows)
    fams = [f for f in T.FAM_ORDER if f in set(g.fam)]
    piv = g.pivot_table(index="cfg", columns="fam", values="f1", aggfunc="mean")
    piv["All"] = g.groupby("cfg").f1.mean()
    piv = piv.sort_values("All", ascending=False).head(5)
    cols = [c for c in fams if c in piv.columns] + ["All"]
    note = ", ".join(f"{f}: $k={kd_by_fam[f]}$" for f in fams)
    L = [r"\begin{table}[htbp]", r"  \centering",
         r"  \caption{The five best configurations by mean macro-F1 over all "
         r"streams, broken down by dataset family. Encoder J is Jina-v2 and M is "
         r"ModernBERT; gl and pc are the global and per-class convex hull. The "
         r"full 16-configuration grid was run at $k_{\text{drift}}=3$ for Airbnb "
         r"and TechNonTech and at $k_{\text{drift}}=5$ for Yelp (" + note + r"), "
         r"so the Yelp columns are not directly comparable with the others in "
         r"absolute terms; the ranking, which is what this table reports, is "
         r"unchanged between the two thresholds.}",
         r"  \label{tab:top5_datasets}", r"  \small",
         r"  \begin{tabular}{@{}l" + "r" * len(cols) + r"@{}}", r"    \toprule",
         "    Configuration & " + " & ".join(cols) + r" \\", r"    \midrule"]
    for cfg, r in piv.iterrows():
        L.append(f"    \\texttt{{{cfg}}} & "
                 + " & ".join("--" if r[c] != r[c] else f"{r[c]:.1f}" for c in cols)
                 + r" \\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    write("tab_top5_datasets.tex", "\n".join(L) + "\n")


def tab_grid_airbnb():
    streams = [d for d in T.all_streams() if d.startswith("airbnb")]
    regs = ["Sem. shift", "Cl. swap", "Cl. shift"]
    rows = []
    for cfg in T.grid_configs(streams[0], 3):
        rec = dict(cfg=T.cfg_tag(*cfg))
        for reg in regs:
            v = [T.mean_f1(T.run_paths(d, *cfg, k_drift=3))
                 for d in streams if T.regime(d) == reg]
            rec[reg] = np.nanmean(v) if v else np.nan
        rec["All"] = np.nanmean([rec[r] for r in regs])
        rows.append(rec)
    d = pd.DataFrame(rows).sort_values("All", ascending=False)
    L = [r"\begin{table}[htbp]", r"  \centering",
         r"  \caption{Every configuration of the grid on the 15 Airbnb streams "
         r"with $k_{\text{drift}}=3$, ordered by the mean over all streams. "
         r"Encoder J is Jina-v2 and M is ModernBERT; gl and pc are the global and "
         r"per-class convex hull. Values are mean windowed macro-F1 over five "
         r"seeds and the five subsets of each regime.}",
         r"  \label{tab:grid_airbnb}", r"  \small",
         r"  \begin{tabular}{@{}lrrrr@{}}", r"    \toprule",
         r"    Configuration & " + " & ".join(REG_TEX[r] for r in regs)
         + r" & All \\", r"    \midrule"]
    for _, r in d.iterrows():
        L.append(f"    \\texttt{{{r.cfg}}} & "
                 + " & ".join(f"{r[c]:.1f}" for c in regs)
                 + f" & {r['All']:.1f} " + r"\\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    write("tab_grid_airbnb.tex", "\n".join(L) + "\n")


if __name__ == "__main__":
    fig_cd()
    fig_traces_family_avg(
        "Yelp-5c", "fig_traces_yelp5_avg",
        "Five-class Yelp, averaged over subsets and seeds, "
        + T.HEADLINE_TAG + " at $k_{drift}=3$")
    fig_traces_tech()
    for fam, nm in (("Airbnb", "fig_streams_airbnb"),
                    ("Yelp-2c", "fig_streams_yelp2c"),
                    ("Yelp-5c", "fig_streams_yelp5c")):
        fig_streams_full(fam, nm)
    fig_exec_time()
    tab_streams()
    tab_top5()
    tab_grid_airbnb()
    print("\nappendix pronto")
