#!/usr/bin/env python3
"""
make_table_cost.py: custo computacional, tempo de parede e PICO de memoria.

Por que pico e nao RAM hours: o protocolo descrevia RAM hours (RAM media x
tempo), mas RAM de CPU nunca foi instrumentada em nenhum dos lados, entao esse
numero nao existe nos resultados. O que o codigo grava, desde o inicio, e
torch.cuda.reset_peak_memory_stats() por janela seguido de
max_memory_allocated(), ou seja o PICO de memoria de GPU. Pico tambem responde
melhor a pergunta pratica (cabe na placa?) do que uma media ponderada por tempo.

O benchmark nao instrumenta memoria (zero ocorrencias de max_memory_allocated
em cli_structure.py), entao a coluna de memoria so cobre os dois metodos nossos.
Seu tempo vem do elapsed_time que ele proprio grava.

    python experiments/make_table_cost.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_data as T

OUT = os.path.join(T.ROOT, "experiments", "paper_figs")
BENCH_MIN, BENCH_SD, BENCH_N = 43.8, 3.7, 15   # medido nos parquets do benchmark


def collect():
    rows = []
    for ds in T.all_streams():
        if not ds.startswith("airbnb"):     # tabela e no airbnb, stream de 200k
            continue
        for lbl, paths in (("Ours (adaptive)", T.run_paths(ds, k_drift=3)),
                           ("Baseline (inference only)",
                            T.baseline_paths(ds, k_drift=3))):
            for d in T.load_runs(paths):
                if "wall_time_s" not in d.columns:
                    continue
                rows.append(dict(
                    method=lbl, minutes=d.wall_time_s.sum() / 60,
                    peak=d.gpu_mem_mb.max() / 1024 if "gpu_mem_mb" in d else np.nan,
                    idle=(d.loc[d.adapted == 0, "gpu_mem_mb"].median() / 1024
                          if "adapted" in d.columns else np.nan),
                    inst=len(d) * 100))
    return pd.DataFrame(rows)


def main():
    d = collect()
    L = [r"\begin{table}[htbp]", r"  \centering",
         r"  \caption{Computational cost on the 200k-instance Airbnb streams, "
         r"measured on the same hardware. Min/run is the wall-clock time of one "
         r"pass over a stream and ms/inst the same figure per instance. Peak is "
         r"the highest GPU memory reached at any point of the run, recorded per "
         r"window with \texttt{max\_memory\_allocated} after resetting the peak "
         r"counter, so it is a worst case rather than an average; Steady is the "
         r"median over the windows in which no adaptation was triggered, which "
         r"is what the run holds most of the time. The peak is reached only "
         r"while a LoRA adapter is being fine-tuned. Memory was not instrumented "
         r"in the benchmark, so it is reported for the two methods of this work "
         r"only; its time comes from the elapsed time it records itself. Our "
         r"timer covers the stream loop, while the benchmark's also includes "
         r"model construction, so the speedup is slightly optimistic for this "
         r"work.}",
         r"  \label{tab:cost}", r"  \small",
         r"  \begin{tabular}{@{}lrrrrr@{}}", r"    \toprule",
         r"    Method & Runs & Min/run & ms/inst & Speedup & "
         r"Peak / Steady (GB) \\", r"    \midrule"]

    for m in ("Ours (adaptive)", "Baseline (inference only)"):
        s = d[d.method == m]
        if not len(s):
            continue
        mins, inst = s.minutes.mean(), s.inst.mean()
        L.append(f"    {m:26} & {len(s):3d} & "
                 f"{mins:.1f} $\\pm$ {s.minutes.std():.1f} & "
                 f"{mins * 60 * 1000 / inst:.2f} & "
                 f"{BENCH_MIN / mins:.1f}$\\times$ & "
                 f"{s.peak.mean():.1f} / {s.idle.mean():.1f} " + r"\\")
    bench_inst = d.inst.mean()
    L += [f"    {'Benchmark (SBERT-FT)':26} & {BENCH_N:3d} & "
          f"{BENCH_MIN:.1f} $\\pm$ {BENCH_SD:.1f} & "
          f"{BENCH_MIN * 60 * 1000 / bench_inst:.2f} & "
          r"1.0$\times$ (ref) & not instrumented \\",
          r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]

    p = os.path.join(OUT, "table_cost.tex")
    open(p, "w").write("\n".join(L) + "\n")
    print(f"OK -> {p}\n")
    for m in ("Ours (adaptive)", "Baseline (inference only)"):
        s = d[d.method == m]
        print(f"  {m:26} n={len(s):3d}  {s.minutes.mean():5.1f} min  "
              f"pico {s.peak.mean():.2f} GB  regime {s.idle.mean():.2f} GB")


if __name__ == "__main__":
    main()
