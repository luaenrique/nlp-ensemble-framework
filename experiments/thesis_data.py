"""
thesis_data.py: camada de dados unica para as figuras e tabelas da dissertacao.

Resolve, para cada stream, ONDE estao os per_window do detector pedido. Isso era
espalhado por varios scripts e e a origem de um erro real: o consolidado antigo
reporta airbnb+tech com rolling_kd3 e yelp com rolling_kd5, entao metade da
tabela principal usava 3-sigma e a outra metade 5-sigma. Aqui o detector e
sempre explicito.

Fontes (verificado: reproduz ours_mean_f1 do consolidated_thesis/summary_thesis.csv
em 43/43 streams):
    airbnb-*        experiment23_airbnb200k_kd35   kd3 e kd5, 16 configs
    yelp*/yelp5*    experiment28_yelp_kd3          kd3, SO a config manchete
                    experiment26_yelp_kd5          kd5, 16 configs
    tech_non_tech   experiment24_tech_kd35         kd3 e kd5, 16 configs

Limitacao a declarar: a grade de 16 configs so existe em kd3 para airbnb e tech.
No yelp o kd3 foi rodado apenas em J/gl/JSD/W100 (exp-28 preset headline); a
grade completa custaria ~600h de GPU (EXP28_FULL_GRID=1).
"""
import os
import glob

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSOLIDATED = os.path.join(ROOT, "consolidated_thesis", "summary_thesis.csv")
# Os tracos por janela do benchmark ficam espalhados por varios comparison_thesis/.
# consolidated_thesis/traces cobre so 10 streams; somando os outros diretorios a
# cobertura e dos 44. A coluna `benchmark` nao depende do detector (e o traco do
# proprio benchmark), entao vale pegar de qualquer um deles.
BENCH_TRACE_DIRS = [
    os.path.join(ROOT, "experiment23_airbnb200k_kd35", "comparison_thesis", "traces"),
    os.path.join(ROOT, "experiment26_yelp_kd5", "comparison_thesis", "traces"),
    os.path.join(ROOT, "experiment24_tech_kd35", "comparison_thesis_kd3", "traces"),
    os.path.join(ROOT, "consolidated_thesis", "traces"),
    os.path.join(ROOT, "experiment20_test_kw1_kd5_2", "comparison_thesis", "traces"),
]

HEADLINE = ("jina-v2", "convex_hull", "jsd", 100)
HEADLINE_TAG = "J/gl/JSD/W100"
SEEDS = [0, 1, 2, 3, 4]

ENC_SHORT = {"jina-v2": "J", "modernbert": "M"}
SEL_SHORT = {"convex_hull": "gl", "convex_hull_per_class": "pc"}

REGIME_ORDER = ["Sem. shift", "Cl. swap", "Cl. shift", "Real"]
FAM_ORDER = ["Airbnb", "Yelp-2c", "Yelp-5c", "Tech"]


def family(ds: str) -> str:
    if ds == "tech_non_tech":
        return "Tech"
    if ds.startswith("yelp5"):
        return "Yelp-5c"
    if ds.startswith("yelp"):
        return "Yelp-2c"
    return "Airbnb"


def regime(ds: str) -> str:
    if ds == "tech_non_tech":
        return "Real"
    if ds.endswith("-ss"):
        return "Sem. shift"
    return "Cl. swap" if ds.endswith("-1") else "Cl. shift"


def cfg_tag(enc, sel, metric, window) -> str:
    return f"{ENC_SHORT[enc]}/{SEL_SHORT[sel]}/{metric.upper()}/W{window}"


def _source(ds: str, k_drift: int) -> tuple:
    """(exp_dir, det_token) para um stream e um k_drift."""
    if ds.startswith("airbnb"):
        return "experiment23_airbnb200k_kd35", f"rolling_kd{k_drift}"
    if ds == "tech_non_tech":
        return "experiment24_tech_kd35", f"rolling_kd{k_drift}"
    if k_drift == 3:
        return "experiment28_yelp_kd3", "rolling_kd3"
    if k_drift == 5:
        # exp-26 rodou RollingBaselineDetector() sem argumento (default k=5),
        # por isso o nome do arquivo nao tem sufixo kd
        return "experiment26_yelp_kd5", "rolling"
    raise ValueError(f"k_drift={k_drift} nao disponivel para {ds}")


def run_paths(ds, enc=HEADLINE[0], sel=HEADLINE[1], metric=HEADLINE[2],
              window=HEADLINE[3], k_drift=3, seeds=SEEDS) -> list:
    exp, det = _source(ds, k_drift)
    return [os.path.join(ROOT, exp, ds, "per_window",
                         f"{enc}_{sel}_{det}_{metric}_w{window}_pct100_s{s}.csv")
            for s in seeds]


def baseline_paths(ds, enc=HEADLINE[0], window=HEADLINE[3], k_drift=3,
                   seeds=SEEDS) -> list:
    exp, _ = _source(ds, k_drift)
    return [os.path.join(ROOT, exp, ds, "per_window",
                         f"{enc}_baseline_w{window}_s{s}.csv") for s in seeds]


def load_runs(paths) -> list:
    return [pd.read_csv(p) for p in paths if os.path.exists(p)]


def mean_f1(paths) -> float:
    """macro-F1 medio sobre janelas, depois sobre seeds (x100)."""
    v = [d.macro_f1.mean() * 100 for d in load_runs(paths)]
    return float(np.mean(v)) if v else np.nan


def per_seed_f1(paths) -> list:
    return [d.macro_f1.mean() * 100 for d in load_runs(paths)]


def adapt_stats(paths) -> dict:
    """Adaptacoes e custo de rotulo por run (media sobre seeds)."""
    runs = load_runs(paths)
    if not runs:
        return dict(n_adapt=np.nan, inst=np.nan, labels_frac=np.nan)
    na = np.mean([d.adapted.sum() for d in runs])
    # rotulos do fine-tuning nao sao gravados no exp-23/26/28 (coluna so existe
    # no exp-27), entao estimamos pelo que a adaptacao consome por evento:
    # buffer de warning (<=500) + selecao por convex hull (50% da janela).
    inst = np.mean([len(d) for d in runs])
    return dict(n_adapt=float(na), inst=float(inst),
                adapt_rate=float(na / inst) if inst else np.nan)


# ── benchmark e baseline agregados (do consolidado ja validado) ───────────────
_cons = None


def consolidated() -> pd.DataFrame:
    global _cons
    if _cons is None:
        _cons = pd.read_csv(CONSOLIDATED)
    return _cons


def bench_f1(ds) -> float:
    c = consolidated()
    r = c[(c.dataset == ds) & (c.encoder == HEADLINE[0]) &
          (c.selection == HEADLINE[1]) & (c.metric == HEADLINE[2]) &
          (c.window_size == HEADLINE[3])]
    return float(r.bench_mean_f1.iloc[0]) * 100 if len(r) else np.nan


def all_streams() -> list:
    return sorted(consolidated().dataset.unique())


def bench_trace(ds, enc=HEADLINE[0], sel=HEADLINE[1], metric=HEADLINE[2],
                window=HEADLINE[3]):
    """Traco por janela do benchmark, quando existe localmente.

    Procura em todos os BENCH_TRACE_DIRS; a cobertura somada e dos 44 streams.
    Devolve None so quando realmente falta.
    """
    name = f"{ds}_{enc}_{sel}_{metric}_w{window}.csv"
    for base in BENCH_TRACE_DIRS:
        p = os.path.join(base, name)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        if "benchmark" in d.columns and d.benchmark.notna().any():
            return d[["window_pos", "benchmark"]].dropna()
    return None


def grid_configs(ds, k_drift=3) -> list:
    """Configs realmente presentes em disco para este stream e k_drift."""
    exp, det = _source(ds, k_drift)
    out = []
    for enc in ("jina-v2", "modernbert"):
        for sel in ("convex_hull", "convex_hull_per_class"):
            for met in ("mmd", "jsd"):
                for w in (100, 200):
                    p = os.path.join(ROOT, exp, ds, "per_window",
                                     f"{enc}_{sel}_{det}_{met}_w{w}_pct100_s0.csv")
                    if os.path.exists(p):
                        out.append((enc, sel, met, w))
    return out
