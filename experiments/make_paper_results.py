#!/usr/bin/env python3
"""
make_paper_results.py — figuras + tabelas para a secao de resultados (EN).

Gera:
  1) fig_exec_time.(png|pdf)  -> boxplot de tempo de execucao por metodo
     (baseline, benchmark, ours[top-5 configs]) no airbnb 200k.
  2) fig_f1_by_dataset.(png|pdf) -> small-multiples: 1 painel por dataset,
     boxplot de macro-F1 (ours vs baseline vs benchmark).
  3) tables_f1_by_dataset.tex -> uma tabela por dataset (top-5 configs de ours
     + benchmark + baseline), media de macro-F1.

Fontes:
  - F1: consolidated_thesis/summary_thesis.csv (ja agregado por config)
  - Tempo: {exp}/{dataset}/per_window/*.csv (coluna wall_time_s), somado por run
"""
import os, glob, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "paper_figs")
os.makedirs(OUT, exist_ok=True)

BENCH_MIN_AIRBNB = 43.8   # benchmark medido: ~13.13 ms/inst * 200k = 43.8 min/run
BENCH_DIR = "/Users/luazangrande/Documents/benchmarking-approaches-fine-tuning-stream"

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
try:
    import compare_benchmark as _cb
    _BY_SEED = _cb.find_benchmark_files_by_seed(BENCH_DIR)
except Exception as _e:               # pragma: no cover
    _cb, _BY_SEED = None, {}
    print("[warn] compare_benchmark indisponivel:", _e)


def bench_seed_std(ds, W=100, step=300):
    """Desvio da macro-F1 janelada do benchmark ENTRE os seeds (mesma metrica
    do consolidated). Retorna None se <2 seeds. Centro vem do consolidated;
    aqui so extraimos a dispersao real entre seeds para a barra de erro."""
    if _cb is None or ds not in _BY_SEED or len(_BY_SEED[ds]) < 2:
        return None
    arrs = {}
    for s, p in _BY_SEED[ds].items():
        d = pd.read_parquet(p, columns=["prediction", "label"])
        arrs[s] = (d["prediction"].values, d["label"].values)
    n = min(len(a[0]) for a in arrs.values())
    positions = list(range(_cb.BURNIN_SIZE + W // 2, n - W // 2, step))
    means = [np.nanmean(_cb.benchmark_windowed_macro_f1(pr, la, positions, W))
             for pr, la in arrs.values()]
    return float(np.std(means)) if len(means) > 1 else None

ENC = {"jina-v2": "Jina", "modernbert": "ModernBERT"}
SEL = {"convex_hull": "global", "convex_hull_per_class": "per-class"}

# ---------- estilo grayscale para paper ----------
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.edgecolor": "0.4", "figure.dpi": 150,
})
# 3 tons + hatch (encoding secundario, seguro em P&B)
STYLE = {
    "Ours":      dict(facecolor="0.55", hatch=None),
    "Baseline":  dict(facecolor="0.85", hatch="///"),
    "Benchmark": dict(facecolor="0.30", hatch=".."),
}


def cfg_label(enc, sel, met, w):
    return f"{ENC[enc]} / {SEL[sel]} / {met.upper()} / W{int(w)}"


def ds_pretty(ds, drift_type, favoravel):
    base = {"airbnb": "Airbnb", "tech_non_tech": "Tech/Non-tech",
            "yelp5": "Yelp-5c", "yelp": "Yelp"}.get(ds.split("-")[0], ds.split("-")[0].title())
    m = re.match(r"[a-z_]+-(\d+)-", ds)
    sub = f" {m.group(1)}" if m else ""
    regime = {"semantic_shift_PX": "semantic shift",
              "temporal_PX": "semantic + temporal",
              "class_swap_PYX": "class swap"}.get(drift_type, drift_type)
    return f"{base}{sub} ({regime})"


def style_box(ax, bp, labels):
    for patch, lab in zip(bp["boxes"], labels):
        st = STYLE[lab]
        patch.set(facecolor=st["facecolor"], edgecolor="0.15", linewidth=1.0)
        if st["hatch"]:
            patch.set_hatch(st["hatch"])
    for med in bp["medians"]:
        med.set(color="black", linewidth=1.4)
    for w in bp["whiskers"] + bp["caps"]:
        w.set(color="0.3", linewidth=1.0)
    for fl in bp["fliers"]:
        fl.set(marker="o", markersize=2.5, markerfacecolor="0.3",
               markeredgecolor="none", alpha=0.6)


# =========================================================
# carrega F1
# =========================================================
f1 = pd.read_csv(os.path.join(ROOT, "consolidated_thesis", "summary_thesis.csv"))
for c in ["ours_mean_f1", "ours_std_f1", "bench_mean_f1", "baseline_mean_f1"]:
    f1[c] = pd.to_numeric(f1[c], errors="coerce")

# ranking GLOBAL de configs (media do ours_mean_f1 entre datasets) -> top-5 p/ tempo
f1["cfg"] = f1.apply(lambda r: cfg_label(r.encoder, r.selection, r.metric, r.window_size), axis=1)
f1["cfg_tuple"] = list(zip(f1.encoder, f1.selection, f1.metric, f1.window_size.astype(int)))
global_rank = (f1.groupby("cfg")["ours_mean_f1"].mean()
               .sort_values(ascending=False))
TOP5_GLOBAL = list(global_rank.head(5).index)
rank_tuple = (f1.groupby("cfg_tuple")["ours_mean_f1"].mean()
              .sort_values(ascending=False))
TOP5_TUPLES = list(rank_tuple.head(5).index)   # [(enc, sel, met, w), ...] melhor -> pior

# ordem dos datasets: favoravel primeiro (ss), depois adversarial
ds_order = (f1[["dataset", "drift_type", "favoravel"]].drop_duplicates()
            .sort_values(["favoravel", "dataset"], ascending=[False, True]))
DATASETS = list(ds_order.dataset)

# =========================================================
# (1) tabelas por dataset  -> LaTeX
# =========================================================
def build_tables():
    lines = []
    for _, drow in ds_order.iterrows():
        ds = drow.dataset
        d = f1[f1.dataset == ds].copy().sort_values("ours_mean_f1", ascending=False)
        top = d.head(5)
        bench = d.bench_mean_f1.mean()
        base_mean = d.baseline_mean_f1.dropna().mean()
        title = ds_pretty(ds, drow.drift_type, drow.favoravel)
        lines.append(r"\begin{table}[t]\centering")
        lines.append(rf"\caption{{Macro-F1 on {title}: top-5 configurations of our method "
                     rf"vs.\ the supervised benchmark and the no-adaptation baseline.}}")
        lines.append(rf"\label{{tab:f1_{ds.replace('-', '_')}}}")
        lines.append(r"\begin{tabular}{lc}")
        lines.append(r"\toprule")
        lines.append(r"Method / configuration & Macro-F1 \\")
        lines.append(r"\midrule")
        for _, r in top.iterrows():
            lab = cfg_label(r.encoder, r.selection, r.metric, r.window_size)
            std = f"{r.ours_std_f1:.3f}" if pd.notna(r.ours_std_f1) else "--"
            lines.append(rf"Ours: {lab} & {r.ours_mean_f1:.3f} $\pm$ {std} \\")
        lines.append(r"\midrule")
        lines.append(rf"Benchmark (SBERT-FT, supervised) & {bench:.3f} \\")
        lines.append(rf"Baseline (no adaptation) & {base_mean:.3f} \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        lines.append("")
    path = os.path.join(OUT, "tables_f1_by_dataset.tex")
    open(path, "w").write("\n".join(lines))
    return path


# =========================================================
# (2) boxplot F1 por dataset (small-multiples)
# =========================================================
def _cfg_abbr(enc, sel, met, w):
    e = "J" if enc == "jina-v2" else "MB"
    s = "gl" if sel == "convex_hull" else "pc"
    return f"{e}/{s}/{met.upper()}/{int(w)}"


def fig_f1_group(datasets, outname, title):
    """Horizontal, 1 painel por stream: top-5 configs de ours (media +/- sigma)
    + baseline + benchmark. Mesma fonte das tabelas (consolidated)."""
    datasets = [d for d in datasets if len(f1[f1.dataset == d])]
    n = len(datasets)
    if n == 0:
        return
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 2.5 * nrow),
                             squeeze=False)
    MK = {"Ours": dict(marker="o", color="0.35"),
          "Baseline": dict(marker="s", color="0.6"),
          "Benchmark": dict(marker="D", color="0.1")}
    for i, ds in enumerate(datasets):
        ax = axes[i // ncol][i % ncol]
        d = f1[f1.dataset == ds].sort_values("ours_mean_f1", ascending=False)
        top = d.head(5)
        rows = []  # (label, mean, std_or_None, kind) topo->baixo
        for _, r in top.iterrows():
            rows.append((_cfg_abbr(r.encoder, r.selection, r.metric, r.window_size),
                         r.ours_mean_f1, r.ours_std_f1, "Ours"))
        base_vals = d.baseline_mean_f1.dropna().unique()
        base_std = float(np.std(base_vals)) if len(base_vals) > 1 else None
        rows.append(("Baseline (no adapt.)", float(np.mean(base_vals)), base_std, "Baseline"))
        rows.append(("Benchmark (5 seeds)", d.bench_mean_f1.mean(), bench_seed_std(ds), "Benchmark"))
        pos = list(range(len(rows), 0, -1))
        for p, (lab, mean, std, kind) in zip(pos, rows):
            mk = MK[kind]
            if std is not None and np.isfinite(std):
                ax.errorbar(mean, p, xerr=std, fmt=mk["marker"], color=mk["color"],
                            ms=5, capsize=2.5, elinewidth=1.0, zorder=3)
            else:
                ax.plot(mean, p, mk["marker"], color=mk["color"], ms=6, zorder=3)
        ax.set_yticks(pos)
        ax.set_yticklabels([r[0] for r in rows], fontsize=7)
        drow = ds_order[ds_order.dataset == ds].iloc[0]
        ax.set_title(ds_pretty(ds, drow.drift_type, drow.favoravel), fontsize=8.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0.4, len(rows) + 0.6)
        ax.grid(axis="x")
        if i // ncol == nrow - 1 or (i + ncol) >= n:
            ax.set_xlabel("macro-F1")
    for k in range(n, nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker=MK[k]["marker"], color="w",
                  markerfacecolor=MK[k]["color"], markersize=7,
                  label={"Ours": "Ours (top-5 configs, mean $\\pm$ 1$\\sigma$)",
                         "Baseline": "Baseline (no adaptation, mean $\\pm$ 1$\\sigma$)",
                         "Benchmark": "Benchmark (SBERT-FT, mean $\\pm$ 1$\\sigma$ over 5 seeds)"}[k])
           for k in ["Ours", "Baseline", "Benchmark"]]
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.suptitle(title, fontsize=10, y=1.005)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def _family(ds):
    if ds.startswith("yelp5"):
        return "yelp5"
    if ds.startswith("yelp"):
        return "yelp"
    if ds.startswith("airbnb"):
        return "airbnb"
    return "tech"


def fig_f1_by_dataset():
    """Gera uma figura de F1 por FAMILIA (Airbnb / Yelp-binary / Yelp-5class / Tech),
    pra nao empilhar 36 paineis numa figura so."""
    fams = {
        "airbnb": ("fig_f1_airbnb", "Macro-F1 on Airbnb (top-5 configs vs. baseline vs. benchmark)"),
        "yelp":   ("fig_f1_yelp_binary", "Macro-F1 on Yelp binary (top-5 configs vs. baseline vs. benchmark)"),
        "yelp5":  ("fig_f1_yelp_5class", "Macro-F1 on Yelp 5-class (top-5 configs vs. baseline vs. benchmark)"),
        "tech":   ("fig_f1_tech", "Macro-F1 on Tech/Non-tech (top-5 configs vs. baseline vs. benchmark)"),
    }
    for fam, (outname, title) in fams.items():
        dss = [d for d in DATASETS if _family(d) == fam]
        fig_f1_group(dss, outname, title)
        print(f"[f1] {outname}: {len(dss)} streams")


# =========================================================
# (3) boxplot de tempo (airbnb 200k)
# =========================================================
def _run_minutes(csv):
    return pd.read_csv(csv, usecols=["wall_time_s"])["wall_time_s"].sum() / 60.0


def load_time_airbnb_favorable():
    """min/run no airbnb FAVORAVEL (-ss), comparacao justa (mesmo cenario):
       - ours: por config (top-5), distribuicao sobre subsets x seeds
       - baseline: Jina, no adaptation
       - benchmark: SBERT-FT, do results/ (elapsed_time), cenario 4 (ss)."""
    exp = os.path.join(ROOT, "experiment23_airbnb200k_kd35")
    bench_dir = "/Users/luazangrande/Documents/benchmarking-approaches-fine-tuning-stream"
    pat_ad = re.compile(r"^(jina-v2|modernbert)_(convex_hull_per_class|convex_hull)_"
                        r"rolling_kd3_(mmd|jsd)_w(\d+)_pct\d+_s(\d+)\.csv$")
    pat_bl = re.compile(r"^(jina-v2|modernbert)_baseline_w(\d+)_s(\d+)\.csv$")

    ours = {t: [] for t in TOP5_TUPLES}
    base = []
    for f in glob.glob(os.path.join(exp, "airbnb-*-ss", "per_window", "*.csv")):
        bn = os.path.basename(f)
        m = pat_ad.match(bn)
        if m:
            enc, sel, met, w = m.group(1), m.group(2), m.group(3), int(m.group(4))
            key = (enc, sel, met, w)
            if key in ours:
                try: ours[key].append(_run_minutes(f))
                except Exception: pass
            continue
        m = pat_bl.match(bn)
        if m and m.group(1) == "jina-v2":      # baseline no mesmo encoder das top configs
            try: base.append(_run_minutes(f))
            except Exception: pass

    # benchmark: cenario 4 (ss) = favoravel
    bench = []
    for f in glob.glob(bench_dir + "/results/*-sbert_finetuning_nn-airbnb-*-4-results*.parquet"):
        try:
            d = pd.read_parquet(f, columns=["elapsed_time"])
            bench += (d["elapsed_time"] / 60.0).tolist()
        except Exception:
            pass
    return ours, np.array(base), np.array(bench)


def fig_exec_time():
    ours, base, bench = load_time_airbnb_favorable()
    for t in TOP5_TUPLES:
        print(f"[time] {cfg_label(*t)}: {len(ours[t])} runs")
    print(f"[time] baseline runs={len(base)}  benchmark runs={len(bench)}")

    # ordem de exibicao topo->baixo: top1..top5, baseline, benchmark
    rows = []
    for t in TOP5_TUPLES:
        rows.append((cfg_label(*t), np.array(ours[t]), "Ours"))
    rows.append(("Baseline (Jina, no adapt.)", base, "Baseline"))
    rows.append(("Benchmark (SBERT-FT, superv.)", bench, "Benchmark"))
    rows = [r for r in rows if len(r[1]) > 0]

    n = len(rows)
    positions = list(range(n, 0, -1))            # primeira linha no topo
    fig, ax = plt.subplots(figsize=(6.6, 0.62 * n + 1.2))
    bp = ax.boxplot([r[1] for r in rows], positions=positions, vert=False,
                    patch_artist=True, widths=0.6, showfliers=False)
    style_box(ax, bp, [r[2] for r in rows])
    for pos, (_, arr, _) in zip(positions, rows):
        y = np.random.normal(pos, 0.06, size=len(arr))
        ax.plot(arr, y, "o", ms=2.8, color="0.15", alpha=0.45, zorder=3)
    xmax = max(r[1].max() for r in rows)
    ax.set_yticks(positions)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("wall-clock minutes per run")
    ax.set_xlim(0, xmax * 1.05)
    ax.set_title("Execution time on Airbnb (200k stream, favorable regime)", pad=8)
    # sem legenda: o nome de cada linha ja identifica (nome a esquerda)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_exec_time.{ext}"), bbox_inches="tight")
    plt.close(fig)
    ours_all = np.concatenate([ours[t] for t in TOP5_TUPLES if len(ours[t])])
    if len(ours_all) and len(bench):
        print(f"[time] ours median={np.median(ours_all):.1f} min | "
              f"benchmark median={np.median(bench):.1f} min | "
              f"speedup={np.median(bench)/np.median(ours_all):.1f}x")


def fig_pareto():
    """Scatter custo (min/run) x macro-F1 no airbnb favoravel:
    ours (16 configs), baseline (por encoder), benchmark. Mostra a fronteira."""
    exp = os.path.join(ROOT, "experiment23_airbnb200k_kd35")
    pat = re.compile(r"^(jina-v2|modernbert)_(convex_hull_per_class|convex_hull)_"
                     r"rolling_kd3_(mmd|jsd)_w(\d+)_pct\d+_s(\d+)\.csv$")
    patb = re.compile(r"^(jina-v2|modernbert)_baseline_w(\d+)_s(\d+)\.csv$")
    cost, base_cost = {}, {"jina-v2": [], "modernbert": []}
    for f in glob.glob(os.path.join(exp, "airbnb-*-ss", "per_window", "*.csv")):
        bn = os.path.basename(f)
        m = pat.match(bn)
        if m:
            key = (m.group(1), m.group(2), m.group(3), int(m.group(4)))
            cost.setdefault(key, []).append(_run_minutes(f)); continue
        m = patb.match(bn)
        if m:
            base_cost[m.group(1)].append(_run_minutes(f))

    fav = f1[f1.dataset.str.startswith("airbnb") & f1.dataset.str.endswith("-ss")]
    ours_pts = []
    for (enc, sel, met, w), cs in cost.items():
        sub = fav[(fav.encoder == enc) & (fav.selection == sel) &
                  (fav.metric == met) & (fav.window_size == w)]
        if len(sub):
            ours_pts.append((np.median(cs), sub.ours_mean_f1.mean(), enc))
    base_pts = []
    for enc, cs in base_cost.items():
        if cs:
            sub = fav[fav.encoder == enc]
            base_pts.append((np.median(cs), sub.baseline_mean_f1.mean(), ENC[enc]))
    bench_cost = []
    for f in glob.glob(BENCH_DIR + "/results/*-sbert_finetuning_nn-airbnb-*-4-results*.parquet"):
        try:
            bench_cost += (pd.read_parquet(f, columns=["elapsed_time"])["elapsed_time"] / 60).tolist()
        except Exception:
            pass
    bench_pt = (np.median(bench_cost), fav.bench_mean_f1.mean())

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    # ours: separa por encoder (marcador cheio/vazio) p/ leitura
    for enc, mk in [("jina-v2", dict(facecolor="0.4")), ("modernbert", dict(facecolor="0.7"))]:
        pts = [(x, y) for x, y, e in ours_pts if e == enc]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker="o", s=38,
                       edgecolor="0.15", linewidth=0.8, label=f"Ours ({ENC[enc]})", zorder=3, **mk)
    for x, y, l in base_pts:
        ax.scatter(x, y, marker="s", s=55, facecolor="0.85", edgecolor="0.15", zorder=3)
        ax.annotate(f"Baseline\n({l})", (x, y), textcoords="offset points",
                    xytext=(8, -4), fontsize=7, va="top")
    ax.scatter(*bench_pt, marker="D", s=80, facecolor="0.1", edgecolor="k", zorder=4)
    ax.annotate("Benchmark\n(SBERT-FT, supervised)", bench_pt, textcoords="offset points",
                xytext=(-8, 6), fontsize=7, ha="right")
    # seta do speedup ours->bench
    ours_med = np.median([x for x, _, _ in ours_pts])
    ax.annotate("", xy=(bench_pt[0], 0.30), xytext=(ours_med, 0.30),
                arrowprops=dict(arrowstyle="<->", color="0.4", lw=1.0))
    ax.text((ours_med + bench_pt[0]) / 2, 0.315, f"~{bench_pt[0]/ours_med:.0f}x cheaper",
            ha="center", fontsize=7.5, color="0.25")
    ax.set_xlabel("wall-clock minutes per run  (lower is cheaper)")
    ax.set_ylabel("macro-F1  (higher is better)")
    ax.set_title("Cost vs. accuracy on Airbnb (favorable regime)")
    ax.set_ylim(0.25, 0.75)
    ax.set_xlim(0, bench_pt[0] * 1.15)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_pareto.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"[pareto] ours_med={ours_med:.1f}min bench={bench_pt[0]:.1f}min "
          f"| ours F1~{np.mean([y for _,y,_ in ours_pts]):.3f} bench F1={bench_pt[1]:.3f}")


def _smooth(y, k=7):
    s = pd.Series(np.asarray(y, dtype=float))
    return s.rolling(k, center=True, min_periods=1).mean().to_numpy()


def _top_config(ds):
    d = f1[f1.dataset == ds].sort_values("ours_mean_f1", ascending=False)
    if len(d) == 0:
        return None
    r = d.iloc[0]
    return (r.encoder, r.selection, r.metric, int(r.window_size))


def _bench_trace(ds, pos, W):
    if _cb is None or ds not in _BY_SEED or not _BY_SEED[ds]:
        return None
    sa = {}
    for s, p in _BY_SEED[ds].items():
        dd = pd.read_parquet(p, columns=["prediction", "label"])
        sa[s] = (dd["prediction"].values, dd["label"].values)
    bmean, _, _ = _cb.benchmark_windowed_macro_f1_multiseed(sa, pos, W)
    return bmean


def fig_traces_group(datasets, outname, drift=(50000, 100000, 150000), det="rolling_kd3",
                     exp_dir="experiment23_airbnb200k_kd35"):
    """Um painel por dataset: macro-F1 janelada ao longo do stream (suavizada),
    melhor config de ours vs baseline vs benchmark, com marcas de drift.
    Titulo = nome do subset (ds_pretty)."""
    if _cb is None:
        print("[traces] compare_benchmark indisponivel, pulando"); return
    seeds = [0, 1, 2, 3, 4]
    datasets = [d for d in datasets if len(f1[f1.dataset == d])]
    n = len(datasets)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 1.9 * n + 0.4), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, ds in zip(axes, datasets):
        cfg = _top_config(ds)
        enc, sel, met, w = cfg
        pw = os.path.join(ROOT, exp_dir, ds, "per_window")
        d = _cb.load_exp20_config(pw, enc, w, sel, det, met, "100", seeds)
        drow = ds_order[ds_order.dataset == ds].iloc[0]
        name = ds_pretty(ds, drow.drift_type, drow.favoravel)
        if not d:
            ax.set_title(f"{name}  (no data)", fontsize=9); ax.set_ylim(0, 1); continue
        pos = d["positions"]
        if d.get("baseline") is not None:
            ax.plot(pos, _smooth(d["baseline"]) * 100, color="#e0a500", lw=1.3, ls="--",
                    label="Baseline (no adapt.)")
        ax.plot(pos, _smooth(d["retrain"]) * 100, color="#2ca02c", lw=1.7,
                label=f"Ours ({_cfg_abbr(enc, sel, met, w)})")
        bmean = _bench_trace(ds, pos, w)
        if bmean is not None:
            ax.plot(pos, _smooth(bmean) * 100, color="#1f77b4", lw=1.4, ls="-.",
                    label="Benchmark (SBERT-FT)")
        for dp in drift:
            if dp <= max(pos):
                ax.axvline(dp, color="0.6", ls=":", lw=1.0)
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("macro-F1 ($\\times$100)", fontsize=8)
        ax.set_ylim(0, 100)
        ax.margins(x=0.01)
        ax.legend(loc="lower right", fontsize=6.8, ncol=3, frameon=True, framealpha=0.9)
    axes[-1].set_xlabel("stream position (instances)")
    fig.suptitle("Windowed macro-F1 over the stream (smoothed; drift markers dotted)",
                 fontsize=10, y=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"[traces] {outname}: {n} paineis")


def fig_traces():
    ss = [f"airbnb-{k}-ss" for k in range(1, 6)]
    cs = [f"airbnb-{k}-1" for k in range(1, 6)]
    # posicoes de drift POR CENARIO: ss e class shift = 50k/100k/150k;
    # class swap = drift unico em 50k.
    fig_traces_group(ss, "fig_traces_airbnb_semshift", drift=(50000, 100000, 150000))
    fig_traces_group(cs, "fig_traces_airbnb_classswap", drift=(50000,))


def fig_traces_avg(outname="fig_traces_airbnb_avg", panels=None,
                   exp_dir="experiment23_airbnb200k_kd35", det="rolling_kd3",
                   enc="jina-v2", sel="convex_hull", met="jsd",
                   legend_loc="lower right"):
    """Trace agregado: media das medias dos subsets (cada subset ja e media de
    5 seeds) por regime. Config FIXA. Um painel por regime."""
    if _cb is None:
        print("[traces-avg] compare_benchmark indisponivel"); return
    W, seeds = 100, [0, 1, 2, 3, 4]
    cfg_lab = f"Ours ({_cfg_abbr(enc, sel, met, W)})"
    if panels is None:
        panels = [([f"airbnb-{k}-ss" for k in range(1, 6)],
                   "Airbnb, semantic shift (mean over 5 subsets)", (50000, 100000, 150000)),
                  ([f"airbnb-{k}-1" for k in range(1, 6)],
                   "Airbnb, class swap (mean over 5 subsets)", (50000,)),
                  ([f"airbnb-{k}-2" for k in range(1, 6)],
                   "Airbnb, class shift (mean over 5 subsets)", (50000, 100000, 150000))]

    def _avg(series_list):
        if not series_list:
            return None, None
        m = pd.concat(series_list, axis=1).mean(axis=1)  # media entre subsets, alinhada por pos
        return m.index.to_numpy(), _smooth(m.values)     # media entre subsets -> depois suaviza

    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 2.7 * len(panels)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (dss, title, drift) in zip(axes, panels):
        ours_s, base_s, bench_s = [], [], []
        for ds in dss:
            pw = os.path.join(ROOT, exp_dir, ds, "per_window")
            d = _cb.load_exp20_config(pw, enc, W, sel, det, met, "100", seeds)
            if not d:
                continue
            pos = d["positions"]
            ours_s.append(pd.Series(d["retrain"], index=pos))          # cru (media de seeds)
            if d.get("baseline") is not None:
                base_s.append(pd.Series(d["baseline"], index=pos))
            bm = _bench_trace(ds, pos, W)
            if bm is not None:
                bench_s.append(pd.Series(bm, index=pos))
        bx, by = _avg(base_s)
        ox, oy = _avg(ours_s)
        cx, cy = _avg(bench_s)
        if bx is not None:
            ax.plot(bx, by * 100, color="#e0a500", lw=1.4, ls="--", label="Baseline (no adapt.)")
        ax.plot(ox, oy * 100, color="#2ca02c", lw=1.9, label=cfg_lab)
        if cx is not None:
            ax.plot(cx, cy * 100, color="#1f77b4", lw=1.6, ls="-.", label="Benchmark (SBERT-FT)")
        for dp in drift:
            if dp <= max(ox):
                ax.axvline(dp, color="0.6", ls=":", lw=1.0)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("macro-F1 ($\\times$100)", fontsize=8)
        ax.set_ylim(0, 100)
        ax.margins(x=0.01)
        ax.legend(loc=legend_loc, fontsize=7, ncol=3, frameon=True, framealpha=0.9)
    axes[-1].set_xlabel("stream position (instances)")
    fig.suptitle("Windowed macro-F1 over the stream, averaged over subsets and seeds",
                 fontsize=9.5, y=1.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"[traces-avg] {outname} ok")


if __name__ == "__main__":
    np.random.seed(0)
    print("TOP-5 GLOBAL CONFIGS (by mean macro-F1):")
    for c in TOP5_GLOBAL:
        print(f"   {c}   {global_rank[c]:.3f}")
    print()
    tp = build_tables()
    print("tabelas ->", tp)
    fig_f1_by_dataset()
    print("fig_f1_by_dataset -> ok")
    fig_exec_time()
    fig_pareto()
    fig_traces()
    print("\nOUT:", OUT)
    for f in sorted(os.listdir(OUT)):
        print("   ", f)
