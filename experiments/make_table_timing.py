#!/usr/bin/env python3
"""
make_table_timing.py: tempo de parede por run e por instancia, em k_drift=3.

A versao anterior da tabela trazia o yelp em k=5. Em k=3 o metodo adapta cerca
de duas vezes mais, entao o tempo sobe e o speedup cai: nao da para misturar os
limiares numa tabela que acompanha resultados reportados em k=3.

As linhas de ModernBERT no yelp nao existem em k=3: o exp-28 rodou ali apenas
configuracoes com Jina (preset top5). O script emite so as linhas que existem e
avisa no rodape; quando o grid completo em k=3 chegar, elas aparecem sozinhas.

Tempos do DA-Dual-SBERT vem do elapsed_time que o proprio benchmark grava.
Medianas sobre subsets e seeds, como na versao anterior.

    python experiments/make_table_timing.py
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
# nome do dataset no benchmark para cada familia nossa
BENCH_DS = {"Airbnb": "airbnb", "Yelp-2c": "yelp_binary",
            "Yelp-5c": "yelp", "Tech": "tech_non_tech"}
FAM_TEX = {"Airbnb": "Airbnb", "Yelp-2c": "Yelp-binary",
           "Yelp-5c": "Yelp-5c", "Tech": "TechNonTech"}

ROWS = [("Ours (\\texttt{J/gl/JSD/W100})", "ours", ("jina-v2", "convex_hull", "jsd", 100)),
        ("Ours (\\texttt{M/pc/JSD/W100})", "ours",
         ("modernbert", "convex_hull_per_class", "jsd", 100)),
        ("Baseline (Jina)", "base", ("jina-v2", None, None, 100)),
        ("Baseline (ModernBERT)", "base", ("modernbert", None, None, 100))]


def bench_minutes():
    """Mediana do elapsed_time do benchmark, por dataset."""
    out = {}
    for f in glob.glob(os.path.join(BENCH_DIR, "results", "*.parquet")):
        if "accevolutio" in f:
            continue
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        if "approach" not in d.columns:
            continue
        for _, r in d.iterrows():
            if not str(r.get("approach", "")).startswith("SBERT (Fine-tune)"):
                continue
            out.setdefault(str(r.get("dataset", "?")), []).append(
                float(r.get("elapsed_time", 0)) / 60)
    return {k: float(np.median(v)) for k, v in out.items() if v}


def minutes_and_inst(fam, kind, cfg):
    """(mediana de min/run, instancias do stream) ou (nan, nan)."""
    mins, inst = [], []
    for ds in [d for d in T.all_streams() if T.family(d) == fam]:
        paths = (T.run_paths(ds, *cfg, k_drift=3) if kind == "ours"
                 else T.baseline_paths(ds, cfg[0], cfg[3], 3))
        for d in T.load_runs(paths):
            if "wall_time_s" in d.columns:
                mins.append(d.wall_time_s.sum() / 60)
                inst.append(len(d) * cfg[3])
    if not mins:
        return np.nan, np.nan
    return float(np.median(mins)), float(np.median(inst))


def main():
    bench = bench_minutes()
    missing = []
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption[Wall-clock time and processing time per instance of each "
         r"method.]{Wall-clock time per run (min) and processing time per "
         r"instance (ms) for the best configuration of each encoder, the "
         r"no-adaptation baseline, and the supervised DA-Dual-SBERT method of "
         r"\citeonline{garcia2026dualsbert}, with the resulting speedup over "
         r"DA-Dual-SBERT. All adaptive figures use $k_{\text{drift}}=3$, the "
         r"threshold of the main results; at $k_{\text{drift}}=5$ the method "
         r"adapts about half as often and is correspondingly faster. Times are "
         r"medians over subsets and seeds.}",
         r"\label{tab:timing}", r"\small",
         r"\begin{tabular}{lrrr}", r"\hline",
         r"Method & min/run & ms/inst & Speedup \\", r"\hline"]

    for fam in T.FAM_ORDER:
        b = bench.get(BENCH_DS[fam])
        if b is None:
            continue
        L.append(r"\multicolumn{4}{l}{\textit{" + FAM_TEX[fam] + r"}} \\")
        for label, kind, cfg in ROWS:
            m, inst = minutes_and_inst(fam, kind, cfg)
            if np.isnan(m):
                missing.append(f"{FAM_TEX[fam]}/{label.split('(')[1].rstrip(')')}")
                continue
            ms = m * 60 * 1000 / inst
            sp = f"{b / m:.1f}$\\times$"
            if kind == "ours":
                sp = r"\textbf{" + sp + "}"
            L.append(f"{label} & {m:.1f} & {ms:.2f} & {sp} " + r"\\")
        # instancias do benchmark: as mesmas do stream, pela linha Jina
        _, inst = minutes_and_inst(fam, "base", ("jina-v2", None, None, 100))
        L.append(f"DA-Dual-SBERT & {b:.1f} & {b * 60 * 1000 / inst:.2f} & "
                 r"1.0$\times$ \\")
        L.append(r"\hline")

    L += [r"\end{tabular}"]
    if missing:
        # A nota precisa de uma caixa com largura propria. Solta depois do
        # tabular ela flui como texto inline e o \centering do table espalha as
        # linhas ao lado da tabela em vez de abaixo dela.
        L += [r"",
              r"\vspace{4pt}",
              r"\begin{minipage}{0.92\linewidth}",
              r"\footnotesize\raggedright",
              r"The ModernBERT rows are absent for Yelp because at "
              r"$k_{\text{drift}}=3$ only Jina configurations were run on that "
              r"dataset; the full grid at that threshold is available for "
              r"Airbnb and TechNonTech.",
              r"\end{minipage}"]
    L.append(r"\end{table}")

    p = os.path.join(OUT, "table_timing_kd3.tex")
    open(p, "w").write("\n".join(L) + "\n")
    print(f"OK -> {p}\n")
    for fam in T.FAM_ORDER:
        b = bench.get(BENCH_DS[fam])
        for label, kind, cfg in ROWS:
            m, inst = minutes_and_inst(fam, kind, cfg)
            if np.isnan(m):
                continue
            print(f"  {FAM_TEX[fam]:12} {label[:34]:36} {m:6.1f} min  "
                  f"{b / m:5.1f}x")
    if missing:
        print(f"\n  linhas ausentes ({len(missing)}): {', '.join(missing)}")


if __name__ == "__main__":
    main()
