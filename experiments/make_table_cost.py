#!/usr/bin/env python3
"""
make_table_cost.py: custo computacional por dataset, tempo e memoria.

Duas metricas, medidas do MESMO jeito nos dois lados:

  Peak      maior memoria de GPU atingida no run, por
            torch.cuda.reset_peak_memory_stats() no inicio e
            max_memory_allocated() no fim. Pior caso, nao media.
  RAM-hours pico (GB) x tempo do run (h), ou seja GB.h.

Por que pico e nao a media ponderada no tempo: o nosso lado grava memoria por
janela e permitiria a integral real, mas o benchmark so gravou o pico do run.
Usar a integral de um lado e o pico do outro favoreceria este trabalho (no
Airbnb a razao cairia de 5.7x para 3.7x). Pico nos dois e a comparacao honesta,
e e um limite superior para ambos.

O gap de memoria vem de configuracao, nao da estrategia de adaptacao:
  encoder          Jina-v2 137M  contra  MiniLM-L6 22M
  batch de treino  16            contra  8
  max_seq_length   512           contra  128 (default do checkpoint SBERT)
Memoria de ativacao escala com batch x comprimento, o que ja da 8x antes de
contar o tamanho do modelo. O baseline SEM adaptar tambem atinge 7.8 GB, entao
a adaptacao responde por 4.3 GB do total, nao pelos 11.3.

    python experiments/make_table_cost.py
"""
import os
import sys
import glob

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_data as T

OUT = os.path.join(T.ROOT, "experiments", "paper_figs")
BENCH_DIR = os.path.join(T.ROOT, "benchmarking-approaches-fine-tuning-stream")
BENCH_DS = {"Airbnb": "airbnb", "Yelp-2c": "yelp_binary",
            "Yelp-5c": "yelp", "Tech": "tech_non_tech"}
FAM_TEX = {"Airbnb": "Airbnb", "Yelp-2c": "Yelp-binary",
           "Yelp-5c": "Yelp-5c", "Tech": "TechNonTech"}


def bench_cost():
    """(pico GB, minutos) do benchmark, por dataset, da sonda mem_probe."""
    out = {}
    for f in glob.glob(os.path.join(BENCH_DIR, "mem_probe", "results",
                                    "*-results*.parquet")):
        d = pd.read_parquet(f)
        if "peak_gpu_mem_mb" not in d.columns:
            continue
        for _, r in d.iterrows():
            if not np.isfinite(r.peak_gpu_mem_mb):
                continue
            out.setdefault(str(r.get("dataset", "?")), []).append(
                (float(r.peak_gpu_mem_mb) / 1024,
                 float(r.get("elapsed_time", 0)) / 60))
    return {k: (float(np.median([x[0] for x in v])),
                float(np.median([x[1] for x in v]))) for k, v in out.items()}


def ours_cost(fam, kind):
    """(minutos, pico GB) medianos de um metodo nosso numa familia."""
    mins, peaks = [], []
    for ds in [d for d in T.all_streams() if T.family(d) == fam]:
        paths = (T.run_paths(ds, k_drift=3) if kind == "ours"
                 else T.baseline_paths(ds, k_drift=3))
        for d in T.load_runs(paths):
            if "wall_time_s" not in d.columns or "gpu_mem_mb" not in d.columns:
                continue
            mins.append(d.wall_time_s.sum() / 60)
            peaks.append(d.gpu_mem_mb.max() / 1024)
    if not mins:
        return None
    return float(np.median(mins)), float(np.median(peaks))


def main():
    bench = bench_cost()
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption[Computational cost of each method.]{Computational cost per "
         r"run, by dataset. Min/run is wall-clock time; Peak is the highest GPU "
         r"memory reached at any point of the run, recorded with "
         r"\texttt{max\_memory\_allocated} after resetting the peak counter; "
         r"RAM-hours is Peak $\times$ time, in GB$\cdot$h. Both metrics are "
         r"measured the same way on both sides. Our logs would allow a "
         r"time-weighted average instead of the peak, but DA-Dual-SBERT records "
         r"only the peak of the run, and mixing the two would favour this work, "
         r"so the peak is used throughout and both figures are upper bounds. "
         r"The adaptive figures use \texttt{J/gl/JSD/W100} with "
         r"$k_{\text{drift}}=3$; times are medians over subsets and seeds.}",
         r"\label{tab:cost}", r"\small",
         r"\begin{tabular}{lrrr}", r"\hline",
         r"Method & min/run & Peak (GB) & RAM-hours (GB$\cdot$h) \\", r"\hline"]

    for fam in T.FAM_ORDER:
        b = bench.get(BENCH_DS[fam])
        o = ours_cost(fam, "ours")
        bl = ours_cost(fam, "base")
        if o is None or b is None:
            continue
        L.append(r"\multicolumn{4}{l}{\textit{" + FAM_TEX[fam] + r"}} \\")
        L.append(f"Ours (adaptive) & {o[0]:.1f} & {o[1]:.1f} & "
                 f"{o[1] * o[0] / 60:.2f} " + r"\\")
        if bl:
            L.append(f"Baseline (no adapt.) & {bl[0]:.1f} & {bl[1]:.1f} & "
                     f"{bl[1] * bl[0] / 60:.2f} " + r"\\")
        L.append(f"DA-Dual-SBERT & {b[1]:.1f} & {b[0]:.2f} & "
                 f"{b[0] * b[1] / 60:.2f} " + r"\\")
        L.append(r"\hline")

    L += [r"\end{tabular}", r"\end{table}"]
    p = os.path.join(OUT, "table_cost.tex")
    open(p, "w").write("\n".join(L) + "\n")
    print(f"OK -> {p}\n")
    print(f"  {'familia':10} {'ours min':>9} {'ours pico':>10} {'ours GB.h':>10} "
          f"{'bench GB.h':>11} {'razao':>7}")
    for fam in T.FAM_ORDER:
        b, o = bench.get(BENCH_DS[fam]), ours_cost(fam, "ours")
        if o and b:
            og, bg = o[1] * o[0] / 60, b[0] * b[1] / 60
            print(f"  {fam:10} {o[0]:9.1f} {o[1]:10.2f} {og:10.2f} {bg:11.3f} "
                  f"{og / bg:6.1f}x")


if __name__ == "__main__":
    main()
