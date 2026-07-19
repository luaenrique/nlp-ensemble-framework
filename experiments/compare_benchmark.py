"""
compare_benchmark.py — Compara o método do exp-20 (LoRA + MMD/JSD + convex hull)
contra o baseline do benchmark `sbert_ft_nn` (SBERT full fine-tune + ADWIN por
classe + WordPiece sampling), na MESMA métrica e nas MESMAS posições do stream.

Métrica comum: macro-F1 JANELADA (trailing ACC_SMOOTHING=500), calculada nas
posições de janela do exp-20. O exp-20 já grava isso por janela; a do benchmark é
recalculada aqui a partir dos predictions_labels/ (predição+label por instância).

Entradas
--------
1. Saídas do exp-20:
     {EXP20_DIR}/{dataset_name}/per_window/{tag}.csv
   com tags:
     baseline : {enc}_baseline_w{W}_s{seed}
     retrain  : {enc}_{sel}_{det}_{metric}_w{W}_pct{pct}_s{seed}

2. Saídas do benchmark (rodar com sbert_ft_nn, --drift, salvando predictions_labels):
     {BENCH_DIR}/predictions_labels/{dt}-sbert_finetuning_nn-{ds}-comdrift-{j}-{scenario}.parquet
   colunas: prediction, label   (0-based, mesma ordem do stream)
   ({ds} = airbnb | yelp | yelp_binary — o cli_structure.py inclui `ds` no nome.)

   Mapeamento benchmark ds -> prefixo do dataset_name no exp-20:
     airbnb      (3 classes) -> airbnb-{j}-{ss|1}
     yelp_binary (2 classes) -> yelp-{j}-{ss|1}    (_yelp / _yelp_ss)
     yelp        (5 classes) -> yelp5-{j}-{ss|1}   (_yelp5 / _yelp5_ss)
   scenario 4 -> sufixo "ss" ; scenario 1 -> sufixo "1".

Saídas
------
  {OUT_DIR}/{dataset}_{enc}_{sel}_{metric}_w{W}.png   — traços sobrepostos
  {OUT_DIR}/comparison_summary.csv                    — tabela comparativa

Como o exp-20 e o benchmark começam iguais (500 primeiras instâncias) mas com
protocolos diferentes (exp-20 = 3 épocas de burn-in; benchmark = prequential
test-then-train desde 0), a janela do benchmark é clipada em [BURNIN_SIZE, .) para
casar com o protocolo de avaliação do exp-20.

ATENÇÃO (yelp): exp-20 faz dropna(text) ANTES de ordenar por year_review e o
benchmark não; sort_values não é estável. Instâncias individuais podem sair
deslocadas por algumas posições. A macro-F1 janelada (500) absorve isso — a
comparação de traço é robusta, mas o alinhamento por posição é aproximado.
"""

import os
import re
import glob
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

# ── Constantes espelhadas do exp-20 ──────────────────────────────────────────
BURNIN_SIZE   = 500
ACC_SMOOTHING = 500
BENCH_METHOD  = "sbert_finetuning_nn"   # method_name do sbert_ft_nn

DRIFT_POSITIONS = {
    "airbnb":        [50_000, 100_000, 150_000],
    "yelp":          list(range(50_000, 600_000, 50_000)),
    "tech_non_tech": [12_100],   # fim do bloco de 2009 -> salto temporal
}

# ── Parsing dos nomes de arquivo do benchmark ────────────────────────────────
# {dt}-sbert_finetuning_nn-{ds}-{drift_setting}-{j}-{scenario}.parquet
# (yelp_binary antes de yelp na alternância: casamento mais longo primeiro)
_BENCH_RE = re.compile(
    rf"-{BENCH_METHOD}-(?P<ds>airbnb|yelp_binary|yelp|tech_non_tech)"
    rf"-(?P<drift>comdrift|semdrift)-(?P<subset>\d+)-(?P<scenario>\d+)\.parquet$"
)

# ds do benchmark -> prefixo do dataset_name no exp-20
_DS_TO_PREFIX = {
    "airbnb":        "airbnb",         # 3 classes
    "yelp_binary":   "yelp",           # 2 classes -> _yelp / _yelp_ss
    "yelp":          "yelp5",          # 5 classes -> _yelp5 / _yelp5_ss
    "tech_non_tech": "tech_non_tech",  # arquivo único, sem subset/sufixo
}


def _bench_to_exp20_dataset(ds: str, subset: int, scenario: int) -> str:
    """('airbnb', 3, 4) -> 'airbnb-3-ss' ; ('yelp', 2, 1) -> 'yelp5-2-1'."""
    if ds == "tech_non_tech":
        return "tech_non_tech"         # nome sem subset/sufixo no exp-20
    suffix = "ss" if scenario == 4 else str(scenario)
    return f"{_DS_TO_PREFIX[ds]}-{subset}-{suffix}"


def _domain_of(dataset_name: str) -> str:
    if dataset_name.startswith("airbnb"):
        return "airbnb"
    if dataset_name.startswith("tech_non_tech"):
        return "tech_non_tech"
    return "yelp"


def find_benchmark_files(bench_dir: str) -> dict:
    """Mapeia dataset_name do exp-20 -> caminho do predictions_labels mais recente."""
    pred_dir = os.path.join(bench_dir, "predictions_labels")
    out: dict = {}
    for path in sorted(glob.glob(os.path.join(pred_dir, "*.parquet"))):
        m = _BENCH_RE.search(os.path.basename(path))
        if not m:
            continue
        ds_name = _bench_to_exp20_dataset(
            m["ds"], int(m["subset"]), int(m["scenario"])
        )
        # sorted() garante que o dt (timestamp lexicográfico) mais recente vença
        out[ds_name] = path
    return out


# ── Métrica janelada do benchmark, alinhada às posições do exp-20 ─────────────

def benchmark_windowed_macro_f1(preds: np.ndarray, labels: np.ndarray,
                                window_positions, window_size: int) -> list:
    """
    Recalcula a macro-F1 janelada (trailing ACC_SMOOTHING) do benchmark nas
    mesmas posições do exp-20.

    exp-20:  window_pos p = BURNIN_SIZE + start + window_size//2
             fim (exclusivo) da janela, em coords globais = p + window_size//2
    """
    n = len(preds)
    vals = []
    for p in window_positions:
        end = int(p) + window_size // 2            # índice global exclusivo
        if end > n:                                # exp-20 pode ir além do stream do benchmark
            vals.append(np.nan)
            continue
        lo = max(BURNIN_SIZE, end - ACC_SMOOTHING)  # clipa o burn-in p/ casar protocolo
        y_true = labels[lo:end]
        y_pred = preds[lo:end]
        if len(y_true) == 0:
            vals.append(np.nan)
            continue
        vals.append(float(f1_score(y_true, y_pred, average="macro", zero_division=0)))
    return vals


# ── Carga das saídas do exp-20 ───────────────────────────────────────────────

def load_exp20_config(pw_dir: str, enc: str, window_size: int,
                      sel: str, det: str, metric: str, pct: str,
                      seeds) -> dict:
    """
    Retorna traços médios (sobre seeds) por window_pos:
      {'positions': [...], 'baseline': [...], 'retrain': [...], 'n_seeds': k}
    macro-F1 janelada — coluna 'macro_f1' do per_window do exp-20.
    """
    base_frames, ret_frames = [], []
    for s in seeds:
        base_tag = f"{enc}_baseline_w{window_size}_s{s}"
        ret_tag  = f"{enc}_{sel}_{det}_{metric}_w{window_size}_pct{pct}_s{s}"
        base_p = os.path.join(pw_dir, f"{base_tag}.csv")
        ret_p  = os.path.join(pw_dir, f"{ret_tag}.csv")
        if os.path.exists(base_p):
            base_frames.append(pd.read_csv(base_p)[["window_pos", "macro_f1"]])
        if os.path.exists(ret_p):
            ret_frames.append(pd.read_csv(ret_p)[["window_pos", "macro_f1", "adapted"]])

    if not ret_frames:
        return {}

    def _mean_by_pos(frames, col):
        cat = pd.concat([f[["window_pos", col]] for f in frames])
        g = cat.groupby("window_pos")[col].mean().sort_index()
        return g.index.to_numpy(), g.to_numpy()

    pos_r, macro_r = _mean_by_pos(ret_frames, "macro_f1")
    out = {"positions": pos_r, "retrain": macro_r, "n_seeds": len(ret_frames)}

    if base_frames:
        pos_b, macro_b = _mean_by_pos(base_frames, "macro_f1")
        # baseline compartilha as mesmas posições; reindexa por segurança
        out["baseline"] = np.interp(pos_r, pos_b, macro_b)
    else:
        out["baseline"] = None

    # posições médias de adaptação (só p/ marcar no plot)
    adapt_pos = []
    for f in ret_frames:
        adapt_pos.extend(f.loc[f["adapted"] == 1, "window_pos"].tolist())
    out["adapt_positions"] = sorted(set(adapt_pos))
    return out


# ── Plot + resumo ────────────────────────────────────────────────────────────

def _post_drift_mean(positions, values, first_drift) -> float:
    vals = [v for p, v in zip(positions, values)
            if p >= first_drift and not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _overall_mean(values) -> float:
    vals = [v for v in values if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def make_comparison(exp20, bench_vals, positions, drift_positions,
                    title: str, out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle(title, fontsize=10)

    if exp20.get("baseline") is not None:
        ax.plot(positions, exp20["baseline"], color="steelblue", lw=1.6,
                label=f"Baseline (mean={_overall_mean(exp20['baseline']):.3f})")

    ax.plot(positions, exp20["retrain"], color="seagreen", lw=1.8,
            label=f"Ours: LoRA+CH (mean={_overall_mean(exp20['retrain']):.3f})")
    for ap in exp20.get("adapt_positions", []):
        ax.axvline(x=ap, color="seagreen", ls=":", lw=0.8, alpha=0.5)

    ax.plot(positions, bench_vals, color="crimson", lw=1.8,
            label=f"Bench: SBERT-FT (mean={_overall_mean(bench_vals):.3f})")

    drift_colors = ["#e74c3c", "#e67e22", "#9b59b6", "#2c3e50"]
    for dp, col in zip(drift_positions, drift_colors):
        if dp <= max(positions):
            ax.axvline(x=dp, color=col, ls="--", lw=1.6, alpha=0.7)

    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Windowed Macro-F1 (trailing 500)", fontsize=9)
    ax.set_xlabel("Stream position", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


SUMMARY_FIELDS = [
    "dataset", "encoder", "selection", "metric", "window_size", "n_seeds",
    "ours_mean_f1", "ours_mean_f1_post_drift",
    "bench_mean_f1", "bench_mean_f1_post_drift",
    "baseline_mean_f1", "baseline_mean_f1_post_drift",
    "delta_ours_vs_bench", "delta_ours_vs_baseline",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp20-dir", required=True,
                    help="RESULTS_DIR do exp-20 (ex.: experiment20_test_kw1_kd5_2)")
    ap.add_argument("--bench-dir", required=True,
                    help="Pasta do benchmark (contém predictions_labels/)")
    ap.add_argument("--out-dir", default=None,
                    help="Saída (default: {exp20-dir}/comparison)")
    ap.add_argument("--encoders", nargs="+", default=["modernbert", "jina-v2"])
    ap.add_argument("--windows", nargs="+", type=int, default=[100, 200])
    ap.add_argument("--selections", nargs="+",
                    default=["convex_hull", "convex_hull_per_class"])
    ap.add_argument("--detector", default="rolling")
    ap.add_argument("--metrics", nargs="+", default=["mmd", "jsd"])
    ap.add_argument("--pct", default="100")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.exp20_dir, "comparison")
    os.makedirs(out_dir, exist_ok=True)

    bench_files = find_benchmark_files(args.bench_dir)
    if not bench_files:
        raise SystemExit(f"Nenhum predictions_labels do benchmark em "
                         f"{args.bench_dir}/predictions_labels/ (arquivos: "
                         f"'{{dt}}-{BENCH_METHOD}-<prefix>-comdrift-<j>-<scenario>.parquet')")

    print(f"Benchmark: {len(bench_files)} datasets encontrados")
    summary_rows = []
    bench_cache: dict = {}   # dataset_name -> (preds, labels)

    for ds_name, bench_path in sorted(bench_files.items()):
        pw_dir = os.path.join(args.exp20_dir, ds_name, "per_window")
        if not os.path.isdir(pw_dir):
            print(f"  [SKIP] sem saídas do exp-20 p/ '{ds_name}' ({pw_dir})")
            continue

        if ds_name not in bench_cache:
            bdf = pd.read_parquet(bench_path)
            bench_cache[ds_name] = (bdf["prediction"].to_numpy(),
                                    bdf["label"].to_numpy())
        b_preds, b_labels = bench_cache[ds_name]
        drift_pos = DRIFT_POSITIONS[_domain_of(ds_name)]
        first_drift = drift_pos[0]

        for enc in args.encoders:
            for W in args.windows:
                for sel in args.selections:
                    for metric in args.metrics:
                        exp20 = load_exp20_config(
                            pw_dir, enc, W, sel, args.detector, metric,
                            args.pct, args.seeds,
                        )
                        if not exp20:
                            continue

                        positions = exp20["positions"]
                        bench_vals = benchmark_windowed_macro_f1(
                            b_preds, b_labels, positions, W,
                        )

                        tag = f"{ds_name}_{enc}_{sel}_{metric}_w{W}"
                        out_png = os.path.join(out_dir, f"{tag}.png")
                        make_comparison(
                            exp20, bench_vals, positions, drift_pos,
                            title=f"{ds_name}  enc={enc}  sel={sel}  "
                                  f"metric={metric.upper()}  W={W}",
                            out_png=out_png,
                        )

                        ours_m   = _overall_mean(exp20["retrain"])
                        ours_pd  = _post_drift_mean(positions, exp20["retrain"], first_drift)
                        bench_m  = _overall_mean(bench_vals)
                        bench_pd = _post_drift_mean(positions, bench_vals, first_drift)
                        base_m   = (_overall_mean(exp20["baseline"])
                                    if exp20.get("baseline") is not None else float("nan"))
                        base_pd  = (_post_drift_mean(positions, exp20["baseline"], first_drift)
                                    if exp20.get("baseline") is not None else float("nan"))

                        summary_rows.append({
                            "dataset": ds_name, "encoder": enc,
                            "selection": sel, "metric": metric,
                            "window_size": W, "n_seeds": exp20["n_seeds"],
                            "ours_mean_f1": round(ours_m, 4),
                            "ours_mean_f1_post_drift": round(ours_pd, 4),
                            "bench_mean_f1": round(bench_m, 4),
                            "bench_mean_f1_post_drift": round(bench_pd, 4),
                            "baseline_mean_f1": round(base_m, 4),
                            "baseline_mean_f1_post_drift": round(base_pd, 4),
                            "delta_ours_vs_bench": round(ours_m - bench_m, 4),
                            "delta_ours_vs_baseline": round(ours_m - base_m, 4),
                        })
                        print(f"  [OK] {tag}  ours={ours_m:.3f} "
                              f"bench={bench_m:.3f} Δ={ours_m - bench_m:+.3f}")

    if summary_rows:
        summary_path = os.path.join(out_dir, "comparison_summary.csv")
        pd.DataFrame(summary_rows)[SUMMARY_FIELDS].to_csv(summary_path, index=False)
        print(f"\nResumo → {summary_path}  ({len(summary_rows)} linhas)")
        print(f"Plots  → {out_dir}/")
    else:
        print("\nNenhuma combinação casada. Confira nomes de encoder/seed/tags.")


if __name__ == "__main__":
    main()
