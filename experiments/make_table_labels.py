#!/usr/bin/env python3
"""make_table_labels.py — custo de rotulagem por run.

O numero de rotulos NAO e gravado diretamente nos per_window, mas e
reconstruivel, porque a logica de adaptacao e deterministica dadas as colunas
`warning` e `drift`:

  - janela em warning e sem drift: a janela INTEIRA entra no warn buffer
    (window_size rotulos), ate WARNING_BUFFER_MAX;
  - janela com drift: treina com warn_buffer + n_keep amostras selecionadas do
    convex hull, onde n_keep = max(window_size // 2, ADAPT_MIN_SAMPLES);
    depois o buffer e zerado.

Este script re-simula esse acumulo janela a janela e soma os rotulos pedidos.
O benchmark supervisionado, por contraste, rotula o stream inteiro.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "paper_figs")

WARNING_BUFFER_MAX = 500
ADAPT_MIN_SAMPLES = 8
SEEDS = range(5)

# Fontes em k_drift=3 nas quatro familias. O yelp vem do exp-28 (kd3), nao do
# exp-26 (kd5): em kd3 o metodo adapta cerca de duas vezes mais, entao o custo de
# rotulagem do yelp sobe, e misturar os limiares nesta tabela a tornaria
# incomparavel com a tabela principal de resultados. O exp-28 so rodou W100 no
# yelp, entao a linha W200 daquelas familias nao aparece.
FAMS = [("Airbnb", "experiment23_airbnb200k_kd35", "rolling_kd3",
         [f"airbnb-{k}-{r}" for k in range(1, 6) for r in ("ss", "1", "2")]),
        ("Yelp-2c", "experiment28_yelp_kd3", "rolling_kd3",
         [f"yelp-{k}-{r}" for k in range(1, 6) for r in ("ss", "1", "2")]),
        ("Yelp-5c", "experiment28_yelp_kd3", "rolling_kd3",
         [f"yelp5-{k}-{r}" for k in range(1, 6) for r in ("ss", "1", "2")]),
        ("Tech", "experiment24_tech_kd35", "rolling_kd3", ["tech_non_tech"])]


def labels_for_run(df, window_size):
    """Re-simula o buffer de warning e conta os rotulos pedidos."""
    n_keep = max(window_size // 2, ADAPT_MIN_SAMPLES)
    buf, total = 0, 0
    for warned, drifted in zip(df["warning"].values, df["drift"].values):
        if drifted:
            total += buf + n_keep     # buffer acumulado + amostras do hull
            buf = 0                   # reset apos adaptar
        elif warned:
            if buf < WARNING_BUFFER_MAX:
                buf += window_size
    return total


def main():
    rows = []
    for famname, exp, det, datasets in FAMS:
        for w in (100, 200):
            per_run, streams = [], 0
            for ds in datasets:
                pw = os.path.join(ROOT, exp, ds, "per_window")
                if not os.path.isdir(pw):
                    continue
                got = False
                for s in SEEDS:
                    f = os.path.join(
                        pw, f"jina-v2_convex_hull_{det}_jsd_w{w}_pct100_s{s}.csv")
                    if not os.path.exists(f):
                        continue
                    d = pd.read_csv(f)
                    n_stream = int(d["window_pos"].max())
                    per_run.append((labels_for_run(d, w), n_stream))
                    got = True
                streams += got
            if not per_run:
                continue
            lab = np.array([x[0] for x in per_run], dtype=float)
            stream_len = np.mean([x[1] for x in per_run])
            rows.append(dict(fam=famname, w=w, streams=streams,
                             labels=lab.mean(), sd=lab.std(),
                             stream_len=stream_len,
                             pct=100 * lab.mean() / stream_len))

    t = pd.DataFrame(rows)
    print(f"{'Family':9} {'W':>4} {'streams':>8} {'labels/run':>12} "
          f"{'stream len':>11} {'% of stream':>12}")
    for _, r in t.iterrows():
        print(f"{r.fam:9} {int(r.w):4d} {int(r.streams):8d} "
              f"{r.labels:9.0f}+-{r.sd:<4.0f} {r.stream_len:11,.0f} "
              f"{r.pct:11.2f}%")

    # formato alinhado com a versao editada a mao: uma linha por dataset, so
    # W100 (a janela dos resultados principais), hline em vez de booktabs.
    L = [r"\begin{table}[htbp]", r"  \centering",
         r"  \caption{Labelling cost of adaptation for \texttt{J/gl/JSD/W100} "
         r"at $k_{\text{drift}}=3$. Labels are the instances buffered during "
         r"warnings plus the instances selected at each drift event, "
         r"reconstructed from the per-window logs. DA-Dual-SBERT labels the "
         r"entire stream.}",
         r"  \label{tab:labels}", r"  \small",
         r"  \begin{tabular}{lrrr}", r"    \hline",
         r"    Dataset & Labels/run & Stream size & Labelled (\%) \\",
         r"    \hline"]
    NAME = {"Airbnb": "Airbnb", "Yelp-2c": "Yelp-2c", "Yelp-5c": "Yelp-5c",
            "Tech": "TechNonTech"}
    for _, r in t[t.w == 100].iterrows():
        L.append(f"    {NAME.get(r.fam, r.fam):11} & {r.labels:,.0f} & "
                 f"{r.stream_len:,.0f} & {r.pct:.1f} " + r"\\")
    L += [r"    \hline", r"  \end{tabular}", r"\end{table}"]
    path = os.path.join(OUT, "table_labels.tex")
    open(path, "w").write("\n".join(L) + "\n")
    print("\nOK ->", path)


if __name__ == "__main__":
    main()
