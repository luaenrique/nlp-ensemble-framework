#!/usr/bin/env python3
"""
make_thesis_tables.py: tabelas LaTeX da dissertacao, todas em rolling_kd3.

Gera em experiments/paper_figs/:
  table_main_kd3.tex            resultado principal por familia x regime
  table_detector_ablation.tex   kd3 vs kd5 (o detector e o maior lever medido)
  table_adaptation_cost.tex     frequencia de adaptacao = custo de rotulo

Por que por familia e nao so por regime: Yelp-5c e um problema de 5 classes cujo
macro-F1 e estruturalmente menor; agregar as tres familias afunda os dois lados e
esconde que no semantic shift o metodo BATE o benchmark dentro de cada familia.

    python experiments/make_thesis_tables.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_data as T

OUT = os.path.join(T.ROOT, "experiments", "paper_figs")
os.makedirs(OUT, exist_ok=True)

REG_TEX = {"Sem. shift": r"Sem.\ shift", "Cl. swap": r"Cl.\ swap",
           "Cl. shift": r"Cl.\ shift", "Real": "Real"}


def collect(k_drift=3) -> pd.DataFrame:
    rows = []
    for ds in T.all_streams():
        rp = T.run_paths(ds, k_drift=k_drift)
        f1 = T.mean_f1(rp)
        if np.isnan(f1):
            continue
        st = T.adapt_stats(rp)
        per_seed = T.per_seed_f1(rp)
        rows.append(dict(ds=ds, fam=T.family(ds), reg=T.regime(ds), f1=f1,
                         sd=float(np.std(per_seed)) if len(per_seed) > 1 else np.nan,
                         base=T.mean_f1(T.baseline_paths(ds, k_drift=k_drift)),
                         bench=T.bench_f1(ds), n_adapt=st["n_adapt"],
                         adapt_rate=st["adapt_rate"], seeds=len(per_seed)))
    return pd.DataFrame(rows)


def blocks(d: pd.DataFrame) -> list:
    out = []
    for fam in T.FAM_ORDER:
        for reg in T.REGIME_ORDER:
            s = d[(d.fam == fam) & (d.reg == reg)]
            if not len(s):
                continue
            # desvio do bloco = raiz da media das variancias entre seeds
            sd = float(np.sqrt((s.sd.dropna() ** 2).mean())) if s.sd.notna().any() else np.nan
            out.append(dict(fam=fam, reg=reg, n=len(s), f1=s.f1.mean(), sd=sd,
                            base=s.base.mean(), bench=s.bench.mean(),
                            d_base=s.f1.mean() - s.base.mean(),
                            delta=s.f1.mean() - s.bench.mean(),
                            wins=int((s.f1 > s.bench).sum()),
                            n_adapt=s.n_adapt.mean(), adapt_rate=s.adapt_rate.mean()))
    return out


def _rows_with_rules(blks, fmt):
    L, prev = [], None
    for b in blks:
        if prev is not None and b["fam"] != prev:
            L.append(r"    \midrule")
        L.append(fmt(b, b["fam"] if b["fam"] != prev else ""))
        prev = b["fam"]
    return L


def table_main(d):
    blks = blocks(d)
    tot = sum(b["n"] for b in blks)
    wm = lambda k: sum(b[k] * b["n"] for b in blks) / tot
    L = [r"\begin{table}[htbp]", r"  \centering",
         r"  \caption{Mean windowed macro-F1 ($\times 100$) by dataset family and drift",
         r"  regime, for the single configuration " + T.HEADLINE_TAG + r" and the",
         r"  Rolling detector at $k_{\text{drift}}=3$, applied unchanged to every stream",
         r"  (no per-dataset tuning). Base.\ is the same encoder and window without",
         r"  adaptation. Bench.\ is the supervised DA-Dual-SBERT method, which consumes",
         r"  every label in the stream. $\Delta_{\text{B}}$ is the gain of adaptation",
         r"  over its own baseline, which is what the method contributes;",
         r"  $\Delta_{\text{S}}$ is the distance to the supervised benchmark.",
         r"  The $\pm$ term is the standard deviation across the five seeds, pooled over",
         r"  the streams of the block. Families are reported separately because Yelp-5c",
         r"  is a five-class problem whose macro-F1 is structurally lower; pooling it",
         r"  masks the result under semantic shift.}",
         r"  \label{tab:main-kd3}", r"  \small", r"  \setlength{\tabcolsep}{5pt}",
         r"  \begin{tabular}{@{}llrr@{\,}lrrrr@{}}", r"    \toprule",
         r"    Dataset & Regime & $n$ & \multicolumn{2}{c}{Ours} & Base. & Bench. "
         r"& $\Delta_{\text{B}}$ & $\Delta_{\text{S}}$ \\",
         r"    \midrule"]
    sd = lambda b: ("" if b["sd"] != b["sd"] else f"$\\pm${b['sd']:.1f}")
    L += _rows_with_rules(blks, lambda b, name:
        f"    {name:8} & {REG_TEX[b['reg']]:12} & {b['n']:2d} & "
        f"{b['f1']:.1f} & {sd(b):9} & {b['base']:.1f} & {b['bench']:.1f} & "
        f"${b['d_base']:+.1f}$ & ${b['delta']:+.1f}$ " + r"\\")
    all_sd = r"$\pm$" + format(wm("sd"), ".1f")
    db, dsv = wm("f1") - wm("base"), wm("f1") - wm("bench")
    L += [r"    \midrule",
          f"    All      &              & {tot:2d} & {wm('f1'):.1f} & "
          f"{all_sd:9} & {wm('base'):.1f} & {wm('bench'):.1f} & "
          f"${db:+.1f}$ & ${dsv:+.1f}$ " + r"\\",
          r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def table_ablation(d3, d5):
    b3, b5 = {(b["fam"], b["reg"]): b for b in blocks(d3)}, \
             {(b["fam"], b["reg"]): b for b in blocks(d5)}
    keys = [k for k in b3 if k in b5]
    keys.sort(key=lambda k: (T.FAM_ORDER.index(k[0]), T.REGIME_ORDER.index(k[1])))
    wins = (d3.set_index("ds").f1 > d5.set_index("ds").f1).sum()
    n_cmp = len(set(d3.ds) & set(d5.ds))
    L = [r"\begin{table}[htbp]", r"  \centering",
         r"  \caption{Detector sensitivity. Same configuration (" + T.HEADLINE_TAG + r"),",
         r"  only the Rolling threshold changes: $k_{\text{drift}}=3$ ($3\sigma$) against",
         r"  $k_{\text{drift}}=5$ ($5\sigma$). Ad.\ is the mean number of adaptation events",
         r"  per run. The looser threshold adapts roughly twice as often and wins on",
         f"  {wins} of the {n_cmp} streams, so the detector threshold, not the sample",
         r"  selection strategy, is the dominant lever in this system.}",
         r"  \label{tab:detector-ablation}", r"  \small", r"  \setlength{\tabcolsep}{5pt}",
         r"  \begin{tabular}{@{}llrrrrrrr@{}}", r"    \toprule",
         r"     &  &  & \multicolumn{2}{c}{$k_{\text{drift}}=3$} "
         r"& \multicolumn{2}{c}{$k_{\text{drift}}=5$} &  &  \\",
         r"    \cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"    Dataset & Regime & $n$ & F1 & Ad. & F1 & Ad. & $\Delta$F1 & Bench. \\",
         r"    \midrule"]
    prev = None
    for k in keys:
        a, b = b3[k], b5[k]
        if prev is not None and k[0] != prev:
            L.append(r"    \midrule")
        name = k[0] if k[0] != prev else ""
        prev = k[0]
        L.append(f"    {name:8} & {REG_TEX[k[1]]:12} & {a['n']:2d} & "
                 f"{a['f1']:.1f} & {a['n_adapt']:.0f} & {b['f1']:.1f} & "
                 f"{b['n_adapt']:.0f} & {a['f1']-b['f1']:+.1f} & {a['bench']:.1f} \\\\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def table_cost(d):
    s = d.sort_values("adapt_rate", ascending=False)
    hi, lo = s.head(5), s.tail(3)
    L = [r"\begin{table}[htbp]", r"  \centering",
         r"  \caption{Adaptation frequency under " + T.HEADLINE_TAG + r" with",
         r"  $k_{\text{drift}}=3$, for the five most and three least frequently adapting",
         r"  streams. Ad.\ is adaptation events per run and Rate is the fraction of",
         r"  windows that triggered one. On the most active streams the system",
         r"  retrains every few windows, which is closer to continuous retraining than",
         r"  to drift-triggered adaptation, and bounds how strong the label-efficiency",
         r"  claim can be made. Each event consumes the labels of the selected samples.}",
         r"  \label{tab:adaptation-cost}", r"  \small", r"  \setlength{\tabcolsep}{5pt}",
         r"  \begin{tabular}{@{}llrrrr@{}}", r"    \toprule",
         r"    Stream & Regime & Ad. & Rate (\%) & Windows/Ad. & F1 \\",
         r"    \midrule"]
    for lbl, part in (("", hi), (r"    \midrule", lo)):
        if lbl:
            L.append(lbl)
        for _, r in part.iterrows():
            wpa = 1.0 / r.adapt_rate if r.adapt_rate else np.inf
            # \texttt protege o underscore de tech_non_tech, que senao quebra o LaTeX
            name = r"\texttt{" + r.ds.replace("_", r"\_") + "}"
            L.append(f"    {name:28} & {REG_TEX[r.reg]:12} & {r.n_adapt:.0f} & "
                     f"{r.adapt_rate*100:.1f} & {wpa:.1f} & {r.f1:.1f} \\\\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main():
    d3, d5 = collect(3), collect(5)
    for name, tex in (("table_main_kd3.tex", table_main(d3)),
                      ("table_detector_ablation.tex", table_ablation(d3, d5)),
                      ("table_adaptation_cost.tex", table_cost(d3))):
        p = os.path.join(OUT, name)
        open(p, "w").write(tex)
        print(f"OK -> {p}")
    d3.to_csv(os.path.join(OUT, "thesis_streams_kd3.csv"), index=False)
    print(f"OK -> {os.path.join(OUT, 'thesis_streams_kd3.csv')}  ({len(d3)} streams)")


if __name__ == "__main__":
    main()
