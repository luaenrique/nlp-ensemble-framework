#!/usr/bin/env python3
"""
make_table_all_datasets.py: tabela em dois blocos com o top-5 de configuracoes
por dataset e regime, contra o benchmark e o baseline.

Qual k_drift em cada bloco: a grade completa de 16 configuracoes so foi rodada
em k=3 no Airbnb e no TechNonTech. No Yelp o exp-28 rodou em k=3 apenas a
configuracao manchete, com a grade completa disponivel em k=5. Como esta tabela
EXISTE para ordenar configuracoes dentro de cada bloco, cada bloco usa o limiar
em que a grade existe, e isso e declarado na legenda. Para o numero manchete de
cada bloco em k=3, ver a tabela principal.

Baseline: o mais forte entre as combinacoes de encoder e janela sem adaptacao,
que e a definicao mais exigente (e a que estava na versao anterior da tabela).

    python experiments/make_table_all_datasets.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_data as T

OUT = os.path.join(T.ROOT, "experiments", "paper_figs")
FORCE_K = None   # definido no main()

BLOCKS = [
    ("Airbnb", "Sem. shift", "Airbnb -- Semantic shift"),
    ("Airbnb", "Cl. swap", "Airbnb -- Class swap"),
    ("Airbnb", "Cl. shift", "Airbnb -- Class shift"),
    ("Yelp-2c", "Sem. shift", "Yelp-binary -- Semantic shift"),
    ("Yelp-2c", "Cl. swap", "Yelp-binary -- Class swap"),
    ("Yelp-2c", "Cl. shift", "Yelp-binary -- Class shift"),
    ("Yelp-5c", "Sem. shift", "Yelp-5c -- Semantic shift"),
    ("Yelp-5c", "Cl. swap", "Yelp-5c -- Class swap"),
    ("Yelp-5c", "Cl. shift", "Yelp-5c -- Class shift"),
    ("Tech", "Real", "Tech -- Real"),
]


def block_rows(fam, reg):
    streams = sorted(d for d in T.all_streams()
                     if T.family(d) == fam and T.regime(d) == reg)
    if not streams:
        return None
    if FORCE_K is not None:
        kd = FORCE_K
    else:
        # usa k=3 assim que houver configs suficientes para um top-5 nesse bloco.
        # Enquanto o exp-28 so tiver rodado o preset headline no yelp (1 config),
        # esses blocos caem para k=5; depois do preset top5 passam sozinhos a k=3.
        kd = 3 if len(T.grid_configs(streams[0], 3)) >= 5 else 5

    scores = {}
    for cfg in T.grid_configs(streams[0], kd):
        v = [T.mean_f1(T.run_paths(d, *cfg, k_drift=kd)) for d in streams]
        v = [x for x in v if not np.isnan(x)]
        if v:
            scores[T.cfg_tag(*cfg)] = float(np.mean(v))
    top = sorted(scores.items(), key=lambda kv: -kv[1])[:5]

    # baseline mais forte entre encoder x janela
    best_base = -np.inf
    for enc in ("jina-v2", "modernbert"):
        for w in (100, 200):
            v = [T.mean_f1(T.baseline_paths(d, enc, w, kd)) for d in streams]
            v = [x for x in v if not np.isnan(x)]
            if v:
                best_base = max(best_base, float(np.mean(v)))

    bench = float(np.nanmean([T.bench_f1(d) for d in streams]))
    return dict(n=len(streams), kd=kd, top=top, bench=bench,
                base=best_base if np.isfinite(best_base) else np.nan)


def fmt(v, best):
    s = f"{v:.1f}"
    return r"\textbf{" + s + "}" if abs(v - best) < 0.05 else s


def render(b):
    """Linhas de texto de um bloco (7 linhas: 5 configs, benchmark, baseline)."""
    best = max([v for _, v in b["top"]] + [b["bench"], b["base"]])
    out = [(cfg, fmt(v, best)) for cfg, v in b["top"]]
    while len(out) < 5:
        out.append(("--", "--"))
    out.append(("DA-Dual-SBERT", fmt(b["bench"], best)))
    out.append(("Baseline (no adapt.)", fmt(b["base"], best)))
    return out


def main(force_k=None, out_name="table_all_datasets_kd3.tex"):
    global FORCE_K
    FORCE_K = force_k
    data = []
    for fam, reg, title in BLOCKS:
        b = block_rows(fam, reg)
        if b is None:
            continue
        b["title"] = title
        data.append(b)

    half = (len(data) + 1) // 2
    left, right = data[:half], data[half:]
    kds = sorted({b["kd"] for b in data})
    # quantas das 16 configuracoes existem em disco, por familia
    ncfg = {}
    for fam in T.FAM_ORDER:
        st = [d for d in T.all_streams() if T.family(d) == fam]
        if st:
            ncfg[fam] = len(T.grid_configs(st[0], FORCE_K or 3))
    # configuracoes com cobertura de seeds incompleta entre as que a tabela
    # mostra: a media delas vem de menos runs e nao e estritamente comparavel
    thin = {}
    for b in data:
        for cfg, _ in b["top"]:
            if cfg in thin or cfg == "--":
                continue
            enc = {"J": "jina-v2", "M": "modernbert"}[cfg.split("/")[0]]
            sel = {"gl": "convex_hull", "pc": "convex_hull_per_class"}[cfg.split("/")[1]]
            met = cfg.split("/")[2].lower()
            win = int(cfg.split("/")[3][1:])
            ns = [len(T.per_seed_f1(T.run_paths(d, enc, sel, met, win, k_drift=b["kd"])))
                  for d in T.all_streams()]
            ns = [n for n in ns if n]
            if ns and min(ns) < 5:
                thin[cfg] = min(ns)

    partial = sorted(f for f, k in ncfg.items() if k < 16)
    extra = ""
    if partial and (FORCE_K in (None, 3)):
        joined = (" and ".join(partial) if len(partial) < 3
                  else ", ".join(partial[:-1]) + " and " + partial[-1])
        extra = (r" For " + joined + r" only "
                 + str(ncfg[partial[0]]) + r" of the 16 configurations were run "
                 r"at this threshold, chosen as the five best at "
                 r"$k_{\text{drift}}=5$, where the full grid is available; the "
                 r"ranking of the grid is unchanged between the two thresholds "
                 r"on the datasets where both exist, but a configuration outside "
                 r"that five cannot be ruled out of these blocks.")
    if thin:
        names = ", ".join(r"\texttt{" + c + "}" for c in sorted(thin))
        lo = min(thin.values())
        extra += (r" Configurations " + names + r" were evaluated on "
                  f"{lo}--4 of the five seeds rather than all five; every other "
                  r"figure in the table is a mean over five seeds.")
    if len(kds) == 1:
        note = (r"All blocks use $k_{\text{drift}}=" + str(kds[0]) + r"$." + extra)
    else:
        a = ", ".join(sorted({b["title"].split(" -- ")[0] for b in data if b["kd"] == 3}))
        c = ", ".join(sorted({b["title"].split(" -- ")[0] for b in data if b["kd"] == 5}))
        note = (r"The full 16-configuration grid was run at $k_{\text{drift}}=3$ "
                r"for " + a + r" and at $k_{\text{drift}}=5$ for " + c + r"; each "
                r"block uses the threshold at which its grid exists, since the "
                r"purpose of this table is to rank configurations within a block. "
                r"Absolute values are therefore not comparable across the two "
                r"groups of blocks; the headline numbers at $k_{\text{drift}}=3$ "
                r"are in Table~\ref{tab:main-kd3}.")

    L = [r"\begin{table}[t]\centering",
         r"\caption{Windowed macro-F1 ($\times$100) per dataset and regime: the "
         r"five best configurations, the supervised benchmark, and the "
         r"no-adaptation baseline. Best value per block in \textbf{bold}. $n$ is "
         r"the number of streams (subsets); the baseline is the strongest "
         r"no-adaptation encoder and window. Encoder J is Jina-v2 and MB is "
         r"ModernBERT; gl and pc are the global and per-class convex hull. "
         + note + r"}",
         r"\label{tab:all_datasets}", r"\footnotesize",
         r"\renewcommand{\arraystretch}{0.92}",
         r"\begin{tabular}{@{}lc@{\hspace{1em}}c@{\hspace{1em}}lc@{}}",
         r"\cline{1-2}\cline{4-5}",
         r"Method / configuration & Macro-F1 & & Method / configuration & Macro-F1 \\",
         r"\cline{1-2}\cline{4-5}"]

    for i in range(half):
        lb = left[i]
        rb = right[i] if i < len(right) else None
        L.append(f"% ---------- Block {i + 1} ----------")
        lt = (r"\multicolumn{2}{l}{\textit{" + lb["title"]
              + r" ($n$=" + str(lb["n"]) + r")}}")
        rt = ((r"\multicolumn{2}{l}{\textit{" + rb["title"]
               + r" ($n$=" + str(rb["n"]) + r")}}") if rb else r"\multicolumn{2}{l}{}")
        L.append(f"{lt} & & {rt} \\\\")
        lr, rr = render(lb), (render(rb) if rb else [("", "")] * 7)
        # so as configuracoes vao em \texttt; os rotulos de metodo ficam em
        # texto normal. Testar o primeiro caractere quebrou quando o benchmark
        # passou a se chamar DA-Dual-SBERT, entao a lista e explicita.
        plain = {"DA-Dual-SBERT", "Baseline (no adapt.)", "--", ""}
        tt = lambda x: x if x in plain else r"\texttt{" + x + "}"
        for (ln, lv), (rn, rv) in zip(lr, rr):
            L.append(f"{tt(ln)} & {lv} & & {tt(rn)} & {rv} \\\\")
        L.append(r"\cline{1-2}\cline{4-5}")

    L += [r"\end{tabular}", r"\end{table}"]
    p = os.path.join(OUT, out_name)
    open(p, "w").write("\n".join(L) + "\n")
    print(f"OK -> {p}\n")
    for b in data:
        print(f"  {b['title']:32} n={b['n']} k={b['kd']}  "
              f"top1={b['top'][0][0]} {b['top'][0][1]:.1f}  "
              f"bench={b['bench']:.1f}  base={b['base']:.1f}")


if __name__ == "__main__":
    # Com o grid completo em k=3 nas quatro familias, a variante em k=5 so
    # confundiria: os numeros nao bateriam com a tabela principal.
    main(None, "table_all_datasets_kd3.tex")
