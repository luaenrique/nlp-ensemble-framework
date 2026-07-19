"""
Converte os parquets do experimento do Cristiano em CSVs no formato per_window
do experimento 20, pra comparação lado a lado.

Cristiano salva:
  benchmarking-approaches-fine-tuning-stream/predictions_labels/{dt}-{method}-{ds_prefix}-{drift}-{subset}-{scenario}.parquet
    → colunas: prediction, label   (uma linha por amostra do stream)
  benchmarking-approaches-fine-tuning-stream/results/{dt}-{method}-{ds}-{subset}-accevolution.parquet
    → colunas: it, approach, scenario, elapsed_time, macrof1, ...  (uma linha por amostra)

Este script:
  1. Lê predictions_labels + accevolution correspondente
  2. Descarta os primeiros BURNIN_SIZE samples (pra alinhar com o exp 20)
  3. Bucketiza em janelas de WINDOW_SIZE
  4. Calcula acc e macro_f1 com sliding window ACC_SMOOTHING (mesma lógica do 20-exp-final.py)
  5. Deriva wall_time por janela a partir do elapsed_time cumulativo
  6. Salva CSV compatível com PER_WINDOW_FIELDS do exp 20

Uso:
    python experiments/compare_cristiano.py \\
        --pred-dir  benchmarking-approaches-fine-tuning-stream/predictions_labels \\
        --acc-dir   benchmarking-approaches-fine-tuning-stream/results \\
        --output-dir cristiano_per_window \\
        --window-size 100 --burnin 500 --smoothing 500
"""

import argparse
import os
import re
import csv
import glob
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PER_WINDOW_FIELDS = [
    "window_idx", "window_pos",
    "prequential_acc", "macro_f1", "mmd", "jsd",
    "warning", "drift", "adapted",
    "wall_time_s", "gpu_mem_mb",
]

PRED_FILENAME_RE = re.compile(
    r"^(?P<dt>\d{14})-(?P<method>[^-]+(?:_[^-]+)*)"
    r"-(?P<ds_prefix>[^-]+)-(?P<drift>(comdrift|semdrift))"
    r"-(?P<subset>\d+)-(?P<scenario>\d+)\.parquet$"
)


def parse_pred_filename(fname: str) -> dict:
    m = PRED_FILENAME_RE.match(fname)
    if not m:
        return None
    d = m.groupdict()
    d["subset"] = int(d["subset"])
    d["scenario"] = int(d["scenario"])
    return d


def find_matching_accevolution(acc_dir: str, method: str, subset: int) -> str:
    """
    accevolution filename: {dt}-{method}-{ds}-{subset}-accevolution.parquet
    Pode haver múltiplos runs (datetimes) — pega o mais recente.
    """
    candidates = [
        f for f in glob.glob(os.path.join(acc_dir, "*-accevolution.parquet"))
        if f"-{method}-" in os.path.basename(f)
        and f"-{subset}-accevolution" in os.path.basename(f)
    ]
    if not candidates:
        return None
    candidates.sort()  # datetime prefix orders chronologically
    return candidates[-1]


def compute_per_window(preds: np.ndarray, labels: np.ndarray,
                       elapsed_time: np.ndarray | None,
                       window_size: int, burnin_size: int,
                       smoothing: int) -> list[dict]:
    n = len(preds)
    if n <= burnin_size:
        return []

    correct_history = []
    y_true_history, y_pred_history = [], []
    rows = []

    n_windows = (n - burnin_size) // window_size
    for i in range(n_windows):
        start = burnin_size + i * window_size
        end   = start + window_size

        p_win = preds[start:end]
        y_win = labels[start:end]

        correct_history.extend((p_win == y_win).astype(int).tolist())
        y_true_history.extend(y_win.tolist())
        y_pred_history.extend(p_win.tolist())

        acc = float(np.mean(correct_history[-smoothing:]))
        macro_f1 = float(f1_score(
            y_true_history[-smoothing:],
            y_pred_history[-smoothing:],
            average="macro", zero_division=0,
        ))

        pos = start + window_size // 2

        if elapsed_time is not None and end <= len(elapsed_time):
            prev = elapsed_time[start - 1] if start > 0 else 0.0
            wall_t = float(elapsed_time[end - 1] - prev)
        else:
            wall_t = ""

        rows.append({
            "window_idx":      i + 1,
            "window_pos":      pos,
            "prequential_acc": round(acc, 4),
            "macro_f1":        round(macro_f1, 4),
            "mmd":             "",
            "jsd":             "",
            "warning":         0,
            "drift":           0,
            "adapted":         0,
            "wall_time_s":     round(wall_t, 4) if wall_t != "" else "",
            "gpu_mem_mb":      "",
        })

    return rows


def save_per_window(path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PER_WINDOW_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir",   required=True,
                    help="Diretório com predictions_labels/*.parquet do Cristiano")
    ap.add_argument("--acc-dir",    required=True,
                    help="Diretório com results/*-accevolution.parquet do Cristiano")
    ap.add_argument("--output-dir", required=True,
                    help="Onde salvar os CSVs per_window/")
    ap.add_argument("--window-size", type=int, default=100)
    ap.add_argument("--burnin",      type=int, default=500)
    ap.add_argument("--smoothing",   type=int, default=500)
    args = ap.parse_args()

    pred_files = sorted(glob.glob(os.path.join(args.pred_dir, "*.parquet")))
    if not pred_files:
        print(f"Nenhum parquet encontrado em {args.pred_dir}")
        return

    # Pra cada (method, ds_prefix, drift, subset, scenario) fica com o parquet mais recente
    latest_by_key = {}
    for path in pred_files:
        info = parse_pred_filename(os.path.basename(path))
        if info is None:
            print(f"[SKIP] filename fora do padrão: {path}")
            continue
        key = (info["method"], info["ds_prefix"], info["drift"],
               info["subset"], info["scenario"])
        # datetime string compares chronologically
        if key not in latest_by_key or info["dt"] > latest_by_key[key][1]["dt"]:
            latest_by_key[key] = (path, info)

    print(f"Encontrados {len(pred_files)} parquets, "
          f"{len(latest_by_key)} combinações únicas.\n")

    for key, (path, info) in sorted(latest_by_key.items()):
        method, ds_prefix, drift, subset, scenario = key
        print(f"→ {method} / {ds_prefix} / {drift} / subset={subset} / scenario={scenario}")

        df = pd.read_parquet(path)
        preds  = df["prediction"].to_numpy()
        labels = df["label"].to_numpy()

        acc_path = find_matching_accevolution(args.acc_dir, method, subset)
        if acc_path is None:
            print(f"    [WARN] accevolution não encontrado — sem wall_time")
            elapsed = None
        else:
            acc_df = pd.read_parquet(acc_path)
            elapsed = acc_df["elapsed_time"].to_numpy()
            if len(elapsed) != len(preds):
                print(f"    [WARN] len(elapsed)={len(elapsed)} != len(preds)={len(preds)} "
                      f"— desconsiderando wall_time")
                elapsed = None

        rows = compute_per_window(
            preds, labels, elapsed,
            window_size=args.window_size,
            burnin_size=args.burnin,
            smoothing=args.smoothing,
        )
        if not rows:
            print(f"    [SKIP] stream curto demais pra window_size={args.window_size} "
                  f"+ burnin={args.burnin}")
            continue

        # Nome do output segue mesma convenção do exp 20
        # (dataset_name = ds_prefix aqui, sem distinguir binary/multi — user pode
        #  pastear numa subpasta pra separar)
        dataset_name = f"{ds_prefix}-{subset}-{scenario}-{drift}"
        run_tag = f"cristiano_{method}_w{args.window_size}"
        out_path = os.path.join(args.output_dir, dataset_name,
                                "per_window", f"{run_tag}.csv")
        save_per_window(out_path, rows)
        print(f"    → {out_path}  ({len(rows)} janelas)")

    print("\nDone.")


if __name__ == "__main__":
    main()
