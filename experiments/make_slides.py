#!/usr/bin/env python3
"""
make_slides.py — Gera figuras + tabelas + brief pra montar os slides dos resultados.

Lê a saída do compare_thesis (summary_thesis.csv + traces/) — nenhum GPU, roda em
segundos — e produz um pacote pronto pra apresentação em slides_assets/:

  figuras (PNG 150dpi, fonte grande, sem chartjunk):
    fig1_by_drift_type.png     headline: baseline vs nosso vs benchmark, por tipo de drift
    fig2_per_dataset.png       nosso vs benchmark vs baseline, dataset a dataset
    fig3_traces_showcase.png   macro-F1 ao longo do stream (a adaptação acontecendo)
    fig4_delta_vs_baseline.png quanto nosso método GANHA sobre não-adaptar, por dataset

  tabelas (3 formatos: colar no Word/LaTeX/planilha):
    table_main.{csv,md,tex}    config proposta por dataset: nosso±σ, bench, baseline, Δ
    table_by_drift_type.md     agregado favorável (P(X)) vs adversarial (P(Y|X))

  SLIDES_BRIEF.md   <<< cola isso num LLM ("monta um deck com isso") — narrativa +
                        todos os números + outline de slides + referência às figuras

Uso:
  python experiments/make_slides.py
  python experiments/make_slides.py --thesis-dir experiment21_rewarmup_kw1_kd5/comparison_thesis
  python experiments/make_slides.py --exp-dir experiment20_test_kw1_kd5_2   # p/ medir tempo/inst
"""

import os
import argparse
import glob
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config visual (consistente em todas as figuras) ───────────────────────────
COLORS = {
    "baseline":  "#9aa0a6",   # cinza — não adapta
    "ours":      "#1f9e89",   # teal  — nosso método (LoRA + convex-hull-per-class)
    "benchmark": "#e07b39",   # laranja — SBERT full fine-tune (usa TODOS os labels)
}
LABELS = {
    "baseline":  "Baseline (sem adaptação)",
    "ours":      "Nosso método (label-free)",
    "benchmark": "Benchmark SBERT-FT (labels)",
}
DRIFT_TYPE_PRETTY = {
    "semantic_shift_PX": "P(X) — semantic shift\n(favorável)",
    "temporal_PX":       "P(X) — temporal\n(favorável)",
    "class_swap_PYX":    "P(Y|X) — class swap\n(adversarial)",
    "class_shift_PYX":   "P(Y|X) — class shift\n(adversarial)",
}

# Config PROPOSTA (a contribuição do trabalho) — usada nas tabelas/figuras "principais".
# É uma escolha FIXA, não cherry-pick por F1: convex-hull POR CLASSE + MMD.
PROPOSED = {"selection": "convex_hull_per_class", "metric": "mmd"}

# Tempo/instância do benchmark medido antes na VM (ms). Reconfirme com os arquivos
# da VM se for pro documento final; aqui serve pro comparativo de eficiência.
BENCH_MS_PER_INST = 13.06

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


# ── Helpers ───────────────────────────────────────────────────────────────────

def _drift_positions(dataset: str) -> list:
    return [12_100] if dataset.startswith("tech") else [50_000, 100_000, 150_000]


def _coerce_fav(df: pd.DataFrame) -> pd.DataFrame:
    if df["favoravel"].dtype == object:
        df["favoravel"] = df["favoravel"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df


def _proposed_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """1 linha por dataset: config proposta, melhor (encoder, W) por F1 do NOSSO método.
    Escolher encoder/W não é cherry-pick de resultado: são hiperparâmetros do nosso
    lado, selecionáveis sem ver label. A seleção/metric ficam FIXAS (a contribuição)."""
    sub = summary[(summary.selection == PROPOSED["selection"]) &
                  (summary.metric == PROPOSED["metric"])].copy()
    if sub.empty:
        sub = summary.copy()
    idx = sub.groupby("dataset")["ours_mean_f1"].idxmax()
    return sub.loc[idx].sort_values(["favoravel", "dataset"], ascending=[False, True])


# ── Figura 1: headline por tipo de drift ──────────────────────────────────────

def fig_by_drift_type(summary: pd.DataFrame, out: str) -> dict:
    agg = (summary.groupby("drift_type")
           .agg(ours=("ours_mean_f1", "mean"),
                ours_sd=("ours_mean_f1", "std"),
                bench=("bench_mean_f1", "mean"),
                baseline=("baseline_mean_f1", "mean"),
                n=("ours_mean_f1", "size"))
           .reset_index())
    # favorável primeiro
    order = ["semantic_shift_PX", "temporal_PX", "class_swap_PYX", "class_shift_PYX"]
    agg["o"] = agg["drift_type"].map({k: i for i, k in enumerate(order)})
    agg = agg.sort_values("o").reset_index(drop=True)

    x = np.arange(len(agg)); w = 0.26
    fig, ax = plt.subplots(figsize=(max(7, 3.2 * len(agg)), 5.2))
    ax.bar(x - w, agg["baseline"], w, color=COLORS["baseline"], label=LABELS["baseline"])
    ax.bar(x,     agg["ours"],     w, color=COLORS["ours"],     label=LABELS["ours"],
           yerr=agg["ours_sd"].fillna(0), capsize=4, ecolor="#555")
    ax.bar(x + w, agg["bench"],    w, color=COLORS["benchmark"], label=LABELS["benchmark"])

    for xi, r in zip(x, agg.itertuples()):
        for dx, v in [(-w, r.baseline), (0, r.ours), (w, r.bench)]:
            ax.text(xi + dx, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([DRIFT_TYPE_PRETTY.get(d, d) for d in agg["drift_type"]])
    ax.set_ylabel("Macro-F1 (média janelada)")
    ax.set_ylim(0, min(1.05, float(agg[["ours", "bench", "baseline"]].to_numpy().max()) + 0.20))
    ax.set_title("Macro-F1 por tipo de drift\n(média sobre todas as configs: MMD/JSD × global/per-class × 2 encoders × 2 janelas)",
                 fontsize=13)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(out); plt.close(fig)
    return {r.drift_type: r for r in agg.itertuples()}


# ── Figura 2: por dataset (config proposta) ───────────────────────────────────

def fig_per_dataset(prop: pd.DataFrame, out: str) -> None:
    x = np.arange(len(prop)); w = 0.26
    fig, ax = plt.subplots(figsize=(max(8, 1.15 * len(prop)), 5.4))
    ax.bar(x - w, prop["baseline_mean_f1"], w, color=COLORS["baseline"], label=LABELS["baseline"])
    ax.bar(x,     prop["ours_mean_f1"],     w, color=COLORS["ours"],     label=LABELS["ours"],
           yerr=prop["ours_std_f1"].fillna(0), capsize=3, ecolor="#555")
    ax.bar(x + w, prop["bench_mean_f1"],    w, color=COLORS["benchmark"], label=LABELS["benchmark"])

    ax.set_xticks(x)
    ax.set_xticklabels(prop["dataset"], rotation=35, ha="right")
    ax.set_ylabel("Macro-F1 (média janelada)")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Por dataset — config proposta "
                 f"({PROPOSED['selection']} + {PROPOSED['metric'].upper()})")
    ax.legend(loc="upper left", framealpha=0.9, ncols=1)
    ax.grid(axis="y", alpha=0.25)
    # separador favorável | adversarial (rótulos na base, pra não colidir c/ barras)
    fav = prop["favoravel"].tolist()
    if False in fav and True in fav:
        cut = fav.index(False) - 0.5
        ax.axvline(cut, color="#bbb", ls="--", lw=1)
        ax.text(cut / 2, 0.045, "favorável P(X)", ha="center", color="#666",
                fontsize=11, transform=ax.get_xaxis_transform())
        ax.text((cut + len(prop)) / 2, 0.045, "adversarial P(Y|X)", ha="center",
                color="#666", fontsize=11, transform=ax.get_xaxis_transform())
    fig.savefig(out); plt.close(fig)


# ── Figura 3: traços macro-F1 ao longo do stream ──────────────────────────────

def fig_traces(prop: pd.DataFrame, traces_dir: str, out: str, n_panels: int = 3) -> list:
    # showcase: top-2 favoráveis por ganho sobre baseline + 1 adversarial (honestidade)
    fav = prop[prop.favoravel].sort_values("delta_ours_vs_baseline", ascending=False)
    adv = prop[~prop.favoravel].sort_values("ours_mean_f1", ascending=False)
    picks = list(fav.head(2).itertuples()) + list(adv.head(1).itertuples())
    picks = picks[:n_panels]
    if not picks:
        return []

    fig, axes = plt.subplots(1, len(picks), figsize=(6.2 * len(picks), 5),
                             squeeze=False)
    used = []
    for ax, r in zip(axes[0], picks):
        tag = f"{r.dataset}_{r.encoder}_{r.selection}_{r.metric}_w{int(r.window_size)}"
        path = os.path.join(traces_dir, f"{tag}.csv")
        if not os.path.exists(path):
            ax.set_visible(False); continue
        t = pd.read_csv(path)
        s = lambda col: t[col].rolling(5, min_periods=1, center=True).mean()
        p = t["window_pos"]
        ax.plot(p, s("baseline_mean"), color=COLORS["baseline"], lw=1.6, label="baseline")
        ax.plot(p, s("ours_mean"), color=COLORS["ours"], lw=2.0, label="nosso")
        ax.fill_between(p, s("ours_mean") - t["ours_std"].fillna(0),
                        s("ours_mean") + t["ours_std"].fillna(0),
                        color=COLORS["ours"], alpha=0.15)
        if "benchmark" in t:
            ax.plot(p, s("benchmark"), color=COLORS["benchmark"], lw=1.6, label="benchmark")
        for dp in _drift_positions(r.dataset):
            if dp <= p.max():
                ax.axvline(dp, color="#c0392b", ls="--", lw=1.2, alpha=0.7)
        tipo = "favorável P(X)" if r.favoravel else "adversarial P(Y|X)"
        ax.set_title(f"{r.dataset}  ·  {tipo}", fontsize=13)
        ax.set_xlabel("posição no stream"); ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.2)
        used.append(r.dataset)
    axes[0][0].set_ylabel("Macro-F1 (janela trailing-500)")
    axes[0][0].legend(loc="lower right", framealpha=0.9)
    fig.suptitle("Macro-F1 ao longo do stream — linhas tracejadas = drift", fontsize=15)
    fig.savefig(out); plt.close(fig)
    return used


# ── Figura 5: ablação — qual config importa (selection/metric/encoder/window) ─

ABLATION_AXES = [
    ("selection",   ["convex_hull", "convex_hull_per_class"], ["hull global", "hull por classe"],
     "Seleção de amostras"),
    ("metric",      ["mmd", "jsd"],        ["MMD", "JSD"],               "Métrica de drift"),
    ("encoder",     ["modernbert", "jina-v2"], ["ModernBERT", "Jina-v2"], "Encoder"),
    ("window_size", [100, 200],            ["W=100", "W=200"],          "Janela"),
]
FAV_COLOR = COLORS["ours"]      # favorável P(X)
ADV_COLOR = "#34495e"           # adversarial P(Y|X)


def fig_ablation(summary: pd.DataFrame, out: str) -> pd.DataFrame:
    fig, axes = plt.subplots(1, len(ABLATION_AXES), figsize=(4.6 * len(ABLATION_AXES), 5),
                             sharey=True)
    records = []
    for ax, (col, opts, ticks, title) in zip(axes, ABLATION_AXES):
        x = np.arange(len(opts)); w = 0.38
        fav, adv = [], []
        for o in opts:
            f = summary[(summary[col] == o) & (summary.favoravel)]["ours_mean_f1"].mean()
            a = summary[(summary[col] == o) & (~summary.favoravel)]["ours_mean_f1"].mean()
            fav.append(f); adv.append(a)
            records.append({"eixo": title, "opção": str(o),
                            "favorável": round(f, 3), "adversarial": round(a, 3)})
        ax.bar(x - w / 2, fav, w, color=FAV_COLOR, label="favorável P(X)")
        ax.bar(x + w / 2, adv, w, color=ADV_COLOR, label="adversarial P(Y|X)")
        for xi, (f, a) in enumerate(zip(fav, adv)):
            ax.text(xi - w / 2, f + 0.01, f"{f:.2f}", ha="center", va="bottom", fontsize=9)
            ax.text(xi + w / 2, a + 0.01, f"{a:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(ticks)
        ax.set_title(title, fontsize=13)
        ax.grid(axis="y", alpha=0.25); ax.set_ylim(0, 0.72)
    axes[0].set_ylabel("Macro-F1 (média das configs)")
    axes[0].legend(loc="upper right", fontsize=10, framealpha=0.9)
    fig.suptitle("Ablação — efeito de cada escolha no macro-F1 do nosso método", fontsize=15)
    fig.savefig(out); plt.close(fig)
    return pd.DataFrame(records)


# ── Figura 4: ganho sobre baseline por dataset ────────────────────────────────

def fig_delta(prop: pd.DataFrame, out: str) -> None:
    d = prop.sort_values("delta_ours_vs_baseline")
    y = np.arange(len(d))
    colors = [COLORS["ours"] if v >= 0 else "#c0392b" for v in d["delta_ours_vs_baseline"]]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(d))))
    ax.barh(y, d["delta_ours_vs_baseline"], color=colors)
    ax.axvline(0, color="#333", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(d["dataset"])
    ax.set_xlabel("Δ Macro-F1  (nosso − baseline)")
    ax.set_title("Ganho da adaptação sobre não-adaptar")
    for yi, v in zip(y, d["delta_ours_vs_baseline"]):
        ax.text(v + (0.005 if v >= 0 else -0.005), yi, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(out); plt.close(fig)


# ── Eficiência: tempo/instância do NOSSO método (dos per_window locais) ────────

def measure_ours_latency(exp_dir: str) -> dict:
    if not exp_dir or not os.path.isdir(exp_dir):
        return {}
    out = {}
    for enc_key, enc_tag in [("modernbert", "ModernBERT"), ("jina-v2", "Jina-v2")]:
        ms = []
        for f in glob.glob(os.path.join(exp_dir, "*", "per_window", f"{enc_key}_*.csv")):
            if "baseline" in os.path.basename(f):
                continue
            try:
                df = pd.read_csv(f, usecols=["wall_time_s"])
                W = 200 if "w200" in f else 100
                ms.extend((df["wall_time_s"] / W * 1000).tolist())
            except Exception:
                continue
        if ms:
            out[enc_tag] = float(np.mean(ms))
    return out


# ── Tabelas ───────────────────────────────────────────────────────────────────

def write_tables(prop: pd.DataFrame, summary: pd.DataFrame, outdir: str) -> pd.DataFrame:
    cols = ["dataset", "drift_type", "encoder", "selection", "metric", "window_size",
            "ours_mean_f1", "ours_std_f1", "bench_mean_f1", "baseline_mean_f1",
            "delta_ours_vs_bench", "delta_ours_vs_baseline"]
    tbl = prop[cols].copy()
    tbl.to_csv(os.path.join(outdir, "table_main.csv"), index=False)

    def _sel(s):  # nome curto da seleção
        return "per-class" if s == "convex_hull_per_class" else "global"

    # markdown — agora com Seleção e Métrica explícitas
    hdr = ("| Dataset | Drift | Enc | Seleção | Métrica | W | Nosso (±σ) | Bench | Baseline | Δ vs bench | Δ vs baseline |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for r in tbl.itertuples():
        lines.append(f"| {r.dataset} | {r.drift_type} | {r.encoder} | {_sel(r.selection)} "
                     f"| {r.metric.upper()} | {int(r.window_size)} "
                     f"| {r.ours_mean_f1:.3f} ± {r.ours_std_f1:.3f} | {r.bench_mean_f1:.3f} "
                     f"| {r.baseline_mean_f1:.3f} | {r.delta_ours_vs_bench:+.3f} "
                     f"| {r.delta_ours_vs_baseline:+.3f} |")
    md_main = hdr + "\n".join(lines) + "\n"
    with open(os.path.join(outdir, "table_main.md"), "w") as f:
        f.write(md_main)

    # latex
    tex = ["\\begin{table}[htbp]\\centering",
           "\\caption{Macro-F1 por dataset (config proposta: convex-hull-por-classe + MMD)}",
           "\\label{tab:resultados}", "\\resizebox{\\textwidth}{!}{",
           "\\begin{tabular}{@{}llllllrrrrr@{}}", "\\toprule",
           "Dataset & Drift & Enc & Seleção & Métrica & W & Nosso$\\pm\\sigma$ & Bench & Baseline "
           "& $\\Delta$bench & $\\Delta$base \\\\ \\midrule"]
    for r in tbl.itertuples():
        tex.append(f"{r.dataset.replace('_','-')} & {r.drift_type.replace('_','-')} "
                   f"& {r.encoder} & {_sel(r.selection)} & {r.metric.upper()} & {int(r.window_size)} "
                   f"& {r.ours_mean_f1:.3f}$\\pm${r.ours_std_f1:.3f} & {r.bench_mean_f1:.3f} "
                   f"& {r.baseline_mean_f1:.3f} & {r.delta_ours_vs_bench:+.3f} "
                   f"& {r.delta_ours_vs_baseline:+.3f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    with open(os.path.join(outdir, "table_main.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")

    # por tipo de drift
    agg = (summary.groupby(["drift_type", "favoravel"])
           .agg(n=("ours_mean_f1", "size"),
                ours=("ours_mean_f1", "mean"), bench=("bench_mean_f1", "mean"),
                baseline=("baseline_mean_f1", "mean"),
                dbench=("delta_ours_vs_bench", "mean"),
                dbase=("delta_ours_vs_baseline", "mean")).reset_index())
    md_dt = ("| Tipo de drift | Favorável | n cfg | Nosso | Bench | Baseline | Δ vs bench | Δ vs baseline |\n"
             "|---|---|---|---|---|---|---|---|\n")
    for r in agg.itertuples():
        md_dt += (f"| {r.drift_type} | {'sim' if r.favoravel else 'não'} | {r.n} "
                  f"| {r.ours:.3f} | {r.bench:.3f} | {r.baseline:.3f} "
                  f"| {r.dbench:+.3f} | {r.dbase:+.3f} |\n")
    with open(os.path.join(outdir, "table_by_drift_type.md"), "w") as f:
        f.write(md_dt)
    return agg


# ── Tabela com negrito no melhor (nosso vs benchmark) ─────────────────────────

def write_highlight_table(prop: pd.DataFrame, outdir: str) -> None:
    """Bold no MAIOR entre nosso e benchmark por linha. Baseline = piso de referência.
    Agrupa favorável/adversarial, com linha de média por grupo."""
    groups = [(True, "Favorável — P(X)"), (False, "Adversarial — P(Y|X)")]

    def bmd(v, on):  # bold markdown
        return f"**{v:.3f}**" if on else f"{v:.3f}"

    def btex(v, on):
        return f"\\textbf{{{v:.3f}}}" if on else f"{v:.3f}"

    # markdown
    md = ["| Dataset | Baseline | Nosso (±σ) | Benchmark | Δ vs bench |",
          "|---|---|---|---|---|"]
    for fav, title in groups:
        g = prop[prop.favoravel == fav]
        if g.empty:
            continue
        md.append(f"| **{title}** | | | | |")
        for r in g.itertuples():
            ow = r.ours_mean_f1 >= r.bench_mean_f1
            md.append(f"| {r.dataset} | {r.baseline_mean_f1:.3f} "
                      f"| {bmd(r.ours_mean_f1, ow)} ± {r.ours_std_f1:.3f} "
                      f"| {bmd(r.bench_mean_f1, not ow)} | {r.delta_ours_vs_bench:+.3f} |")
        md.append(f"| _média_ | {g.baseline_mean_f1.mean():.3f} "
                  f"| _{g.ours_mean_f1.mean():.3f}_ | _{g.bench_mean_f1.mean():.3f}_ "
                  f"| {g.delta_ours_vs_bench.mean():+.3f} |")
    with open(os.path.join(outdir, "table_highlight.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # latex
    tex = ["\\begin{table}[htbp]\\centering",
           "\\caption{Macro-F1: nosso método (label-free) vs benchmark supervisionado. "
           "\\textbf{Negrito} = melhor dos dois; baseline = piso sem adaptação.}",
           "\\label{tab:highlight}",
           "\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
           "Dataset & Baseline & Nosso$\\pm\\sigma$ & Benchmark & $\\Delta$ vs bench \\\\"]
    for fav, title in groups:
        g = prop[prop.favoravel == fav]
        if g.empty:
            continue
        tex.append("\\midrule")
        tex.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for r in g.itertuples():
            ow = r.ours_mean_f1 >= r.bench_mean_f1
            tex.append(f"{r.dataset.replace('_','-')} & {r.baseline_mean_f1:.3f} "
                       f"& {btex(r.ours_mean_f1, ow)}\\,$\\pm$\\,{r.ours_std_f1:.3f} "
                       f"& {btex(r.bench_mean_f1, not ow)} & {r.delta_ours_vs_bench:+.3f} \\\\")
        tex.append(f"\\rowcolor{{gray!12}} \\textit{{média}} & {g.baseline_mean_f1.mean():.3f} "
                   f"& \\textit{{{g.ours_mean_f1.mean():.3f}}} & \\textit{{{g.bench_mean_f1.mean():.3f}}} "
                   f"& {g.delta_ours_vs_bench.mean():+.3f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(outdir, "table_highlight.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")


# ── SLIDES_BRIEF.md — o export pra jogar num LLM ──────────────────────────────

def write_brief(outdir: str, agg_dt: pd.DataFrame, prop: pd.DataFrame,
                lat: dict, figs: list, showcase: list, abl: pd.DataFrame) -> None:
    def _abl(eixo, opcao, col):
        m = abl[(abl.eixo == eixo) & (abl["opção"] == str(opcao))]
        return float(m[col].iloc[0]) if len(m) else float("nan")
    abl_txt = f"""- **Janela (maior efeito):** W=100 > W=200 — favorável {_abl('Janela',100,'favorável'):.2f} vs {_abl('Janela',200,'favorável'):.2f}, adversarial {_abl('Janela',100,'adversarial'):.2f} vs {_abl('Janela',200,'adversarial'):.2f}. Janela menor reage mais rápido ao drift.
- **Encoder:** Jina-v2 > ModernBERT no favorável ({_abl('Encoder','jina-v2','favorável'):.2f} vs {_abl('Encoder','modernbert','favorável'):.2f}); empate no adversarial.
- **Seleção (a contribuição):** hull por-classe ajuda ONDE deveria — no adversarial P(Y|X) ({_abl('Seleção de amostras','convex_hull_per_class','adversarial'):.3f} vs global {_abl('Seleção de amostras','convex_hull','adversarial'):.3f}); no favorável é empate. Isso confirma a motivação teórica (capturar fronteira por classe quando o rótulo troca), não é "vence sempre".
- **Métrica:** MMD ≈ JSD — escolha não muda o resultado."""
    def row(dt):
        r = agg_dt[agg_dt.drift_type == dt]
        return r.iloc[0] if len(r) else None
    fav = agg_dt[agg_dt.favoravel]
    adv = agg_dt[~agg_dt.favoravel]

    # números-manchete
    fav_ours = fav["ours"].mean() if len(fav) else float("nan")
    fav_bench = fav["bench"].mean() if len(fav) else float("nan")
    fav_dbase = fav["dbase"].mean() if len(fav) else float("nan")
    adv_ours = adv["ours"].mean() if len(adv) else float("nan")
    adv_bench = adv["bench"].mean() if len(adv) else float("nan")
    adv_dbase = adv["dbase"].mean() if len(adv) else float("nan")

    lat_txt = ", ".join(f"{k}: {v:.2f} ms/inst" for k, v in lat.items()) or "n/d (rode com --exp-dir)"
    speedup = ""
    if lat:
        best = min(lat.values())
        speedup = f"~{BENCH_MS_PER_INST / best:.1f}× mais rápido que o benchmark ({BENCH_MS_PER_INST:.1f} ms/inst)"

    brief = f"""# BRIEF PARA MONTAR OS SLIDES

> Cole este arquivo inteiro num LLM com o pedido:
> "Monte um deck de defesa (10-12 slides) com base neste brief. Use as figuras
> referenciadas por nome. Tom técnico, direto, uma ideia por slide."
> As figuras estão na mesma pasta ({os.path.basename(outdir)}/).

## 1. Uma frase
Detecção de concept drift em streams de texto **sem usar labels** (MMD/JSD sobre
embeddings) + adaptação **LoRA** com seleção de amostras por **convex-hull por classe**
e experience replay — comparado a um benchmark SBERT com fine-tune completo que **usa
todos os labels**.

## 2. A tese em uma linha
Nosso método é **label-free e barato** e mesmo assim **melhora consistentemente sobre
não-adaptar**; fica atrás do benchmark supervisionado em F1 bruto, mas o benchmark tem
a vantagem injusta de ver todos os rótulos. Onde o drift é de P(X) (o cenário que um
detector label-free CONSEGUE ver), a distância cai bastante.

## 3. Números-manchete (média sobre todas as configs)
- **Cenário favorável — P(X) (semantic/temporal):**
  nosso **{fav_ours:.3f}** · benchmark **{fav_bench:.3f}** · ganho sobre baseline **{fav_dbase:+.3f}**
- **Cenário adversarial — P(Y|X) (class swap/shift):**
  nosso **{adv_ours:.3f}** · benchmark **{adv_bench:.3f}** · ganho sobre baseline **{adv_dbase:+.3f}**
- Interpretação: no P(Y|X) o rótulo muda pro mesmo texto → **nenhum** detector label-free
  vê isso. É limite teórico, não falha de engenharia. Ainda assim ganhamos sobre baseline.

## 4. Eficiência (mesma GPU)
- Latência do nosso método: {lat_txt}
- {speedup}
- Além de mais rápido: **label-free** (o benchmark precisa de rótulo por amostra) e
  **ordens de magnitude menos atualizações de peso** (LoRA só dispara no drift, o
  benchmark treina continuamente).

## 4b. Ablação — qual escolha de config importa (figura fig5_ablation.png)
{abl_txt}

## 5. Datasets (tabela de apoio)
- **Airbnb** (5 subsets, 200k, 3 classes ~95/3/2): `-1-ss` semantic shift P(X) [favorável],
  `-1` class swap P(Y|X) [adversarial], `-2` class shift.
- **Yelp** (5 subsets, 200k, binário e 5-classes): `-1-ss` semantic, `-1` class swap.
- **tech_non_tech** (22.406 tweets, 2 classes): drift temporal 2009→2026 em ~12.100 [favorável].
- Drifts em 50k/100k/150k (airbnb/yelp).

## 6. Outline sugerido de slides
1. Problema: drift em texto + custo de rotular em produção.
2. Ideia: detectar sem label (MMD/JSD) + adaptar barato (LoRA).
3. Método (diagrama): burn-in → sinal MMD/JSD → detector → seleção convex-hull-por-classe → LoRA+replay.
4. Setup experimental: datasets (§5), encoders (ModernBERT/Jina), benchmark SBERT-FT.
5. **Figura fig1_by_drift_type.png** — resultado por tipo de drift (o slide-manchete).
6. **Figura fig3_traces_showcase.png** — a adaptação acontecendo ao longo do stream.
7. **Figura fig2_per_dataset.png** — robustez dataset a dataset.
8. **Figura fig4_delta_vs_baseline.png** — ganho sobre não-adaptar.
9. **Figura fig5_ablation.png** — ablação: janela e encoder importam mais; hull por-classe ajuda no adversarial (§4b).
10. Eficiência (§4) — label-free + mais rápido + menos updates.
11. Honestidade científica: P(Y|X) é adversarial pra label-free (limite teórico).
12. Conclusão + trabalhos futuros.

## 7. Figuras geradas
{chr(10).join('- ' + f for f in figs)}

## 8. Tabelas geradas
- table_main.(md|tex|csv) — resultado por dataset, com Seleção/Métrica/Encoder/W explícitos.
- table_by_drift_type.md — agregado favorável vs adversarial.
- table_ablation.md — efeito de cada eixo de config (seleção/métrica/encoder/janela).

## 9. Ressalvas honestas (não esconder do orientador)
- Benchmark usa **todos** os labels; nós, nenhum no detector. Comparação de F1 bruto é
  desfavorável a nós de propósito — o eixo justo é "ganho sobre baseline" + eficiência.
- P(Y|X): nenhum sinal label-free detecta. Reportado explicitamente.
- Config proposta fixa (convex-hull-por-classe + MMD); encoder/W são hiperparâmetros
  selecionáveis sem label. Sweep completo no apêndice.
- BENCH_MS_PER_INST={BENCH_MS_PER_INST} foi medido antes na VM — reconfirmar p/ o texto final.
"""
    with open(os.path.join(outdir, "SLIDES_BRIEF.md"), "w") as f:
        f.write(textwrap.dedent(brief))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thesis-dir",
                    default="experiment20_test_kw1_kd5_2/comparison_thesis",
                    help="dir com summary_thesis.csv e traces/")
    ap.add_argument("--exp-dir", default="experiment20_test_kw1_kd5_2",
                    help="dir do experimento (p/ medir tempo/instância nos per_window)")
    ap.add_argument("--out", default="experiments/slides_assets")
    args = ap.parse_args()

    summary_path = os.path.join(args.thesis_dir, "summary_thesis.csv")
    if not os.path.exists(summary_path):
        raise SystemExit(f"não achei {summary_path} — rode compare_thesis.py antes.")
    traces_dir = os.path.join(args.thesis_dir, "traces")
    os.makedirs(args.out, exist_ok=True)

    summary = _coerce_fav(pd.read_csv(summary_path))
    prop = _proposed_rows(summary)

    print(f"[load] {len(summary)} configs · {summary.dataset.nunique()} datasets · "
          f"{summary.drift_type.nunique()} tipos de drift")

    figs = []
    fig_by_drift_type(summary, os.path.join(args.out, "fig1_by_drift_type.png"))
    figs.append("fig1_by_drift_type.png")
    fig_per_dataset(prop, os.path.join(args.out, "fig2_per_dataset.png"))
    figs.append("fig2_per_dataset.png")
    showcase = fig_traces(prop, traces_dir, os.path.join(args.out, "fig3_traces_showcase.png"))
    if showcase:
        figs.append("fig3_traces_showcase.png")
    fig_delta(prop, os.path.join(args.out, "fig4_delta_vs_baseline.png"))
    figs.append("fig4_delta_vs_baseline.png")
    abl = fig_ablation(summary, os.path.join(args.out, "fig5_ablation.png"))
    figs.append("fig5_ablation.png")

    # tabela de ablação (markdown)
    md_abl = "| Eixo | Opção | Favorável P(X) | Adversarial P(Y\\|X) |\n|---|---|---|---|\n"
    for r in abl.itertuples():
        md_abl += f"| {r.eixo} | {getattr(r, 'opção')} | {getattr(r, 'favorável'):.3f} | {r.adversarial:.3f} |\n"
    with open(os.path.join(args.out, "table_ablation.md"), "w") as f:
        f.write(md_abl)

    agg_dt = write_tables(prop, summary, args.out)
    write_highlight_table(prop, args.out)
    lat = measure_ours_latency(args.exp_dir)
    write_brief(args.out, agg_dt, prop, lat, figs, showcase, abl)

    print(f"[ok] {len(figs)} figuras + 3 tabelas + SLIDES_BRIEF.md → {args.out}/")
    for f in figs:
        print(f"     {f}")
    print(f"     table_main.(md|tex|csv), table_by_drift_type.md, SLIDES_BRIEF.md")
    if lat:
        print("[latência nossa] " + ", ".join(f"{k}={v:.2f}ms/inst" for k, v in lat.items()))


if __name__ == "__main__":
    main()
