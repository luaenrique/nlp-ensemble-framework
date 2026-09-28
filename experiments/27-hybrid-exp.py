"""
Experiment 27 — Deteccao HIBRIDA: sinal label-free (MMD/JSD) OR taxa de erro

Motivacao (dos resultados consolidados, config J/gl/JSD/W100):
    semantic shift  62.3 vs bench 63.0   (-0.6)  -> empate
    class swap      57.0 vs bench 67.9  (-10.9)  -> perde
    class shift     43.8 vs bench 63.7  (-19.9)  -> perde
MMD/JSD so enxergam p(X). Em class swap/shift o texto nao muda, so o rotulo,
entao o sinal e cego por construcao. O benchmark ganha la porque observa o
stream de erro, que custa rotulo.

Este experimento adiciona um SEGUNDO gatilho: taxa de erro da janela estimada a
partir de uma FRACAO dos rotulos (orcamento de 5% e 10%). Dispara adaptacao se
qualquer um dos dois ramos acusar. A adaptacao nao muda (convex hull + LoRA +
replay); muda so o gatilho. Detector em hybrid_detector.py, testado sem GPU em
test_hybrid_detector.py.

NAO existe braco de 100% de rotulo: com todo rotulo isso vira o benchmark e
perde o sentido do metodo.

Contabilidade de rotulos: cada janela grava labels_detect (gastos na deteccao) e
labels_adapt (gastos no fine-tuning), e o summary totaliza os dois + a fracao do
stream que foi rotulada. E o eixo da tese: quantos rotulos para fechar o gap.

Braco de controle: SEMPRE rodar junto ("signal" em ARMS). NAO reaproveitar os
runs rolling_kd3 do exp-23/exp-26.

A amostragem de rotulo usa RNG proprio e nao perturba o np.random global, mas
isso NAO basta: o fine-tuning LoRA na GPU nao e bit-reproduzivel. Medido no
smoke (airbnb-1-1, seed 0): controle e hyb05 sao identicos ate a janela 22, que
e a primeira adaptacao; na janela 23 o JSD ja diverge (0.011349 vs 0.011217) e
ao longo de ~130 adaptacoes as trajetorias separam de vez (130 vs 120
adaptacoes, macro-F1 0.394 vs 0.383) mesmo com o ramo de erro NUNCA tendo
disparado nesse run (n_adapt_error=0).

Consequencias praticas:
  - comparar arm contra arm SO dentro do mesmo processo (mesma GPU, mesmo
    estado inicial), que e o que este script faz;
  - o exp-23 da airbnb-1-1 seed 0 tem 100 adaptacoes e F1 0.346 contra 130 e
    0.394 aqui: a diferenca e de execucao, nao de metodo;
  - seed unica nao decide nada. O desvio entre seeds no consolidado e ~0.157 de
    macro-F1, muito maior que o efeito que estamos medindo.

Paralelismo: UM stream por processo, via env var COMBO (ex.: COMBO=airbnb-3-1).
Cada processo escreve so em experiment27_hybrid/<COMBO>/ e num summary proprio,
entao N processos em N GPUs nao brigam. Ver run_hybrid.sh.
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os
import csv
import copy
import time
import random
import collections
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from scipy.spatial import ConvexHull
from sklearn.metrics import f1_score
from cuml.manifold import TSNE

from river.drift import ADWIN

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_detector import ErrorRateDetector, HybridDetector, sample_indices

from peft import get_peft_model, LoraConfig, TaskType
from torch.optim import AdamW

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    ModernBertForSequenceClassification,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

warnings.filterwarnings("ignore")

# ── Verbosity ──────────────────────────────────────────────────────────────────
VERBOSE = False  # True só pra debug

# ── Output dirs ────────────────────────────────────────────────────────────────
# Um processo por stream: COMBO define qual. Tudo deste run vai para
# experiment27_hybrid/<COMBO>/, e o summary leva o nome do COMBO -> sem corrida
# de escrita entre processos paralelos.
RESULTS_DIR = os.environ.get("EXP27_RESULTS_DIR", "experiment27_hybrid")
COMBO       = os.environ.get("COMBO", "").strip()
SUMMARY_CSV = os.path.join(RESULTS_DIR, f"summary_{COMBO or 'x'}.csv")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _ds_dirs(dataset_name: str) -> tuple:
    """Return (plots_dir, per_window_dir) for a given dataset, creating them."""
    base       = os.path.join(RESULTS_DIR, dataset_name)
    plots_dir  = os.path.join(base, "plots")
    pw_dir     = os.path.join(base, "per_window")
    for d in [plots_dir, pw_dir]:
        os.makedirs(d, exist_ok=True)
    return plots_dir, pw_dir

# ── Fixed hyperparams ──────────────────────────────────────────────────────────
BURNIN_EPOCHS      = 3
ADAPT_EPOCHS       = 1
TRAIN_BATCH        = 16
PLOT_BUCKET_SIZE   = 1_000
ADAPT_KEEP_RATIO   = 0.5
ADAPT_MIN_SAMPLES  = 8
WARNING_BUFFER_MAX = 500
ACC_SMOOTHING      = 500

# ── Sweep grid ─────────────────────────────────────────────────────────────────
# Grade travada na config campea do consolidado (J/gl/JSD/W100), porque o que
# esta em teste aqui e o GATILHO, nao a config. Tudo sobrescrevivel por env var.
def _env_list(name, default, cast=str):
    """Aceita virgula, '+' ou espaco como separador.

    O '+' existe por causa do SLURM: `--export` usa virgula para separar
    VAR=VALOR, entao EXP27_ARMS=hyb05,hyb10 seria lido como duas variaveis.
    O submit_hybrid.sh manda hyb05+hyb10.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    raw = raw.replace("+", ",").replace(" ", ",")
    return [cast(x) for x in raw.split(",") if x]

SWEEP_WINDOW_SIZES      = _env_list("EXP27_WINDOWS",   [100], int)
SWEEP_SELECTION_METHODS = _env_list("EXP27_SELECTION", ["convex_hull"])
SWEEP_METRICS           = _env_list("EXP27_METRICS",   ["jsd"])
SWEEP_PCT_LABELED       = [1.0]        # fracao do conjunto ja selecionado p/ treino
SWEEP_SEEDS             = _env_list("EXP27_SEEDS",     [0, 1, 2], int)
K_DRIFT                 = float(os.environ.get("EXP27_K_DRIFT", 3.0))  # = rolling_kd3
ENCODER_FILTER          = os.environ.get("EXP27_ENCODER", "Jina-v2").strip()

# ── Bracos do experimento ──────────────────────────────────────────────────────
#   signal -> so MMD/JSD (controle; ja existe no exp23/exp26, nao roda por default)
#   hyb05  -> hibrido com 5%  dos rotulos para estimar a taxa de erro
#   hyb10  -> hibrido com 10% dos rotulos
# 100% de rotulo NAO entra: viraria o benchmark.
ARM_BUDGETS = {"signal": 0.0, "hyb05": 0.05, "hyb10": 0.10}
ARMS        = _env_list("EXP27_ARMS", ["hyb05", "hyb10"])
assert all(a in ARM_BUDGETS for a in ARMS), f"ARMS invalido: {ARMS}"

# Ramo de erro (ver hybrid_detector.py para a calibracao)
ERR_HISTORY_WINDOWS = int(os.environ.get("EXP27_ERR_HISTORY", 20))
ERR_WARMUP_WINDOWS  = int(os.environ.get("EXP27_ERR_WARMUP", 20))
ERR_K_DRIFT         = float(os.environ.get("EXP27_ERR_K", 3.0))
ERR_MIN_ABS_JUMP    = float(os.environ.get("EXP27_ERR_MIN_JUMP", 0.15))
LABEL_RNG_OFFSET    = 10_000   # RNG proprio: nao perturba o np.random global

# ── Datasets ───────────────────────────────────────────────────────────────────
def _binarize_yelp_stars(star) -> int:
    """1,2 → 0 (negative)   3,4,5 → 1 (positive)"""
    return 0 if int(star) <= 2 else 1


_YELP_DRIFT_POS   = list(range(50_000, 600_000, 50_000))
_AIRBNB_DRIFT_POS = [50_000, 100_000, 150_000]

def _airbnb(subset: int, variant: int) -> dict:
    return {
        "name":            f"airbnb-{subset}-{variant}",
        "path":            f"datasets/airbnb-comdrift-{subset}-{variant}.csv",
        "text_col":        "review_treated",
        "label_col":       "label",
        "sort_col":        None,
        "n_total":         None,   # stream inteiro (200k) — igual ao benchmark, pega o 3º drift
        "drift_positions": _AIRBNB_DRIFT_POS,
        "burnin_size":     500,
    }

def _airbnb_ss(subset: int) -> dict:
    return {
        "name":            f"airbnb-{subset}-ss",
        "path":            f"datasets/airbnb-comdrift-{subset}-1-ss.csv",
        "text_col":        "review_treated",
        "label_col":       "label",
        "sort_col":        None,
        "n_total":         None,   # stream inteiro (200k) — igual ao benchmark, pega o 3º drift
        "drift_positions": _AIRBNB_DRIFT_POS,
        "burnin_size":     500,
    }

def _yelp(subset: int, variant: int) -> dict:
    return {
        "name":            f"yelp-{subset}-{variant}",
        "path":            f"datasets/yelp-comdrift-{subset}-{variant}.csv",
        "text_col":        "text",
        "label_col":       "stars",
        "label_transform": _binarize_yelp_stars,
        "sort_col":        "year_review",
        "n_total":         None,
        "drift_positions": _YELP_DRIFT_POS,
        "burnin_size":     500,
    }

def _yelp_ss(subset: int) -> dict:
    return {
        "name":            f"yelp-{subset}-ss",
        "path":            f"datasets/yelp-comdrift-{subset}-1-ss.csv",
        "text_col":        "text",
        "label_col":       "stars",
        "label_transform": _binarize_yelp_stars,
        "sort_col":        "year_review",
        "n_total":         None,
        "drift_positions": _YELP_DRIFT_POS,
        "burnin_size":     500,
    }

# ── Yelp 5-classes (mesmos CSVs, SEM binarizar) ──────────────────────────────
# Espelha o `-ds yelp` do benchmark (stars 1..5). Nome com prefixo "yelp5" p/ não
# colidir com o yelp binário nas saídas.
def _yelp5(subset: int, variant: int) -> dict:
    return {
        "name":            f"yelp5-{subset}-{variant}",
        "path":            f"datasets/yelp-comdrift-{subset}-{variant}.csv",
        "text_col":        "text",
        "label_col":       "stars",
        "sort_col":        "year_review",
        "n_total":         None,
        "drift_positions": _YELP_DRIFT_POS,
        "burnin_size":     500,
    }

def _yelp5_ss(subset: int) -> dict:
    return {
        "name":            f"yelp5-{subset}-ss",
        "path":            f"datasets/yelp-comdrift-{subset}-1-ss.csv",
        "text_col":        "text",
        "label_col":       "stars",
        "sort_col":        "year_review",
        "n_total":         None,
        "drift_positions": _YELP_DRIFT_POS,
        "burnin_size":     500,
    }

# ── tech_non_tech (arquivo único, drift temporal 2009 -> 2026) ────────────────
# 22.406 tweets, labels string "tech"/"non-tech" (o label_map do exp-20 mapeia
# strings automaticamente). Ordenado por created_at; o bloco de 2009 termina
# em ~12.100, onde começa o salto temporal (a mudança de conceito).
def _tech_non_tech() -> dict:
    return {
        "name":            "tech_non_tech",
        "path":            "datasets/tech_non_tech_dataset.csv",
        "text_col":        "text",
        "label_col":       "label",
        "sort_col":        "created_at",
        "n_total":         None,
        "drift_positions": [12_100],
        "burnin_size":     500,
    }

# ── Resolucao do COMBO ─────────────────────────────────────────────────────────
# Um processo = um stream. Aceita: airbnb-{1..5}-{1,2,ss}, yelp-{1..5}-{1,2,ss},
# yelp5-{1..5}-{1,2,ss}, tech_non_tech.
def _resolve_combo(combo: str) -> dict:
    if combo == "tech_non_tech":
        return _tech_non_tech()
    parts = combo.split("-")
    if len(parts) != 3:
        raise SystemExit(f"COMBO invalido: {combo!r} (ex.: airbnb-3-1, yelp-2-ss)")
    fam, subset, variant = parts[0], parts[1], parts[2]
    if not subset.isdigit():
        raise SystemExit(f"COMBO invalido: {combo!r} (subset nao numerico)")
    subset = int(subset)
    builders = {
        ("airbnb", "ss"): lambda: _airbnb_ss(subset),
        ("yelp",   "ss"): lambda: _yelp_ss(subset),
        ("yelp5",  "ss"): lambda: _yelp5_ss(subset),
    }
    if variant == "ss":
        if (fam, "ss") not in builders:
            raise SystemExit(f"COMBO invalido: familia {fam!r} desconhecida")
        return builders[(fam, "ss")]()
    if variant not in ("1", "2"):
        raise SystemExit(f"COMBO invalido: variante {variant!r} (use 1, 2 ou ss)")
    fams = {"airbnb": _airbnb, "yelp": _yelp, "yelp5": _yelp5}
    if fam not in fams:
        raise SystemExit(f"COMBO invalido: familia {fam!r} desconhecida")
    return fams[fam](subset, int(variant))


if not COMBO:
    raise SystemExit("defina COMBO (ex.: COMBO=airbnb-3-1 python experiments/27-hybrid-exp.py)")
DATASETS = [_resolve_combo(COMBO)]

# ── Encoders ───────────────────────────────────────────────────────────────────
ENCODERS = [
    {
        "name"              : "ModernBERT",
        "model_name"        : "answerdotai/ModernBERT-base",
        "model_class"       : ModernBertForSequenceClassification,
        "trust_remote_code" : False,
    },
    {
        "name"              : "Jina-v2",
        "model_name"        : "jinaai/jina-embeddings-v2-base-en",
        "model_class"       : AutoModelForSequenceClassification,
        "trust_remote_code" : True,
    },
]

# So o encoder em teste (default Jina-v2, o da config campea) — evita rodar o
# ModernBERT de graca num experimento que testa gatilho, nao encoder.
if ENCODER_FILTER:
    ENCODERS = [e for e in ENCODERS if e["name"].lower() == ENCODER_FILTER.lower()]
    if not ENCODERS:
        raise SystemExit(f"EXP27_ENCODER={ENCODER_FILTER!r} nao bate com nenhum encoder")

# ── Device ─────────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print(f"Device: {device}")

# ── CSV helpers ────────────────────────────────────────────────────────────────
SUMMARY_FIELDS = [
    "run_tag", "dataset", "encoder",
    "selection_method", "detector", "metric", "window_size",
    "pct_labeled", "seed",
    "arm", "err_budget",
    "mean_acc_baseline", "mean_acc_retrain",
    "mean_acc_post_drift_baseline", "mean_acc_post_drift_retrain",
    "mean_macro_f1_baseline", "mean_macro_f1_retrain",
    "n_adaptations", "n_adapt_signal", "n_adapt_error", "n_adapt_both",
    # contabilidade de rotulos: detect = gastos para estimar a taxa de erro,
    # adapt = gastos no fine-tuning. frac_stream = total / instancias do stream.
    "labels_detect_total", "labels_adapt_total", "labels_total",
    "labels_frac_of_stream", "stream_instances",
    "wall_time_s", "peak_gpu_mem_mb",
]

PER_WINDOW_FIELDS = [
    "window_idx", "window_pos",
    "prequential_acc", "macro_f1", "mmd", "jsd",
    "err_rate", "warning", "drift", "trigger", "adapted",
    "labels_detect", "labels_adapt",
    "wall_time_s", "gpu_mem_mb",
]


def _init_summary_csv() -> None:
    if not os.path.exists(SUMMARY_CSV):
        with open(SUMMARY_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=SUMMARY_FIELDS).writeheader()


def _append_summary(row: dict) -> None:
    with open(SUMMARY_CSV, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=SUMMARY_FIELDS).writerow(row)


def _save_per_window(path: str, rows: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PER_WINDOW_FIELDS)
        w.writeheader()
        w.writerows(rows)


# ── Metric helpers ─────────────────────────────────────────────────────────────

def _estimate_gamma(embeddings: np.ndarray) -> float:
    if len(embeddings) > 200:
        idx = np.random.choice(len(embeddings), 200, replace=False)
        embeddings = embeddings[idx]
    sq_dists  = pdist(embeddings, metric="sqeuclidean")
    median_sq = float(np.median(sq_dists))
    return 1.0 / (2.0 * median_sq) if median_sq > 0.0 else 1.0


def compute_mmd(X: np.ndarray, Y: np.ndarray, gamma: float) -> float:
    X = np.atleast_2d(X).astype(np.float64)
    Y = np.atleast_2d(Y).astype(np.float64)
    n, m = len(X), len(Y)

    def rbf(A, B):
        A_sq = np.sum(A ** 2, axis=1, keepdims=True)
        B_sq = np.sum(B ** 2, axis=1, keepdims=True)
        return np.exp(-gamma * np.maximum(A_sq + B_sq.T - 2.0 * (A @ B.T), 0.0))

    K_XX, K_YY, K_XY = rbf(X, X), rbf(Y, Y), rbf(X, Y)
    np.fill_diagonal(K_XX, 0.0)
    np.fill_diagonal(K_YY, 0.0)
    t_XX = K_XX.sum() / (n * (n - 1)) if n > 1 else 0.0
    t_YY = K_YY.sum() / (m * (m - 1)) if m > 1 else 0.0
    return float(max(0.0, t_XX + t_YY - 2.0 * K_XY.mean()))


def compute_jsd(P: np.ndarray, Q: np.ndarray,
                eps: float = 1e-8, n_samples: int = 500) -> float:
    P = np.atleast_2d(P).astype(np.float64)
    Q = np.atleast_2d(Q).astype(np.float64)
    mu_p, var_p = P.mean(axis=0), P.var(axis=0) + eps
    mu_q, var_q = Q.mean(axis=0), Q.var(axis=0) + eps
    std_p, std_q = np.sqrt(var_p), np.sqrt(var_q)
    rng = np.random.default_rng(seed=42)
    z   = rng.standard_normal((n_samples, P.shape[1]))
    S_p = z * std_p + mu_p
    S_q = z * std_q + mu_q

    def lp1d(X, mu, var):
        return -0.5 * (np.log(2.0 * np.pi * var) + (X - mu) ** 2 / var)

    lp_sp = lp1d(S_p, mu_p, var_p); lq_sp = lp1d(S_p, mu_q, var_q)
    lp_sq = lp1d(S_q, mu_p, var_p); lq_sq = lp1d(S_q, mu_q, var_q)
    lm_sp = np.log(0.5) + np.logaddexp(lp_sp, lq_sp)
    lm_sq = np.log(0.5) + np.logaddexp(lp_sq, lq_sq)
    jsd_per_dim = np.clip(
        0.5 * ((lp_sp - lm_sp).mean(0) + (lq_sq - lm_sq).mean(0)),
        0.0, np.log(2.0),
    )
    return float(jsd_per_dim.mean())


# ── Drift detectors (all label-free, window-level MMD or JSD) ─────────────────

class ADWINDetector:
    """Two ADWIN instances on the signal stream — one for warning, one for drift."""
    def __init__(self, delta_warning: float = 0.3, delta_drift: float = 0.15):
        self._delta_w   = delta_warning
        self._delta_d   = delta_drift
        self._warn_det  = ADWIN(delta=delta_warning)
        self._drift_det = ADWIN(delta=delta_drift)
        self._warning = self._drift = False

    def update(self, value: float) -> None:
        self._warn_det.update(value)
        self._drift_det.update(value)
        self._warning = self._warn_det.drift_detected
        self._drift   = self._drift_det.drift_detected

    @property
    def warning_detected(self) -> bool: return self._warning
    @property
    def drift_detected(self)   -> bool: return self._drift

    def reset(self) -> None:
        self._warn_det  = ADWIN(delta=self._delta_w)
        self._drift_det = ADWIN(delta=self._delta_d)
        self._warning = self._drift = False


class RollingBaselineDetector:
    """Estimates mean/std of the signal during warmup, then flags deviations."""
    def __init__(self, warmup_windows: int = 20, k_warning: float = 1.0,
                 k_drift: float = 5.0):
        self._warmup  = warmup_windows
        self._k_w     = k_warning
        self._k_d     = k_drift
        self._history : list[float] = []
        self._mean    = 0.0
        self._std     = 1.0
        self._ready   = False
        self._warning = self._drift = False

    def update(self, value: float) -> None:
        if not self._ready:
            self._history.append(value)
            if len(self._history) >= self._warmup:
                self._mean  = float(np.mean(self._history))
                self._std   = float(max(np.std(self._history), 1e-6))
                self._ready = True
            self._warning = self._drift = False
            return
        self._warning = value > self._mean + self._k_w * self._std
        self._drift   = value > self._mean + self._k_d * self._std

    @property
    def warning_detected(self) -> bool: return self._warning
    @property
    def drift_detected(self)   -> bool: return self._drift

    def reset(self) -> None:
        self._warning = self._drift = False  # keep baseline stats after reset


class PageHinkleyDetector:
    """Page-Hinkley test with warmup-frozen baseline mean."""
    def __init__(self, warmup_windows: int = 20, delta: float = 0.001,
                 lambda_: float = 1.0):
        self._warmup  = warmup_windows
        self._delta   = delta
        self._lambda  = lambda_
        self._history : list[float] = []
        self._mean    = 0.0
        self._ready   = False
        self._sum     = 0.0
        self._min_sum = float("inf")
        self._warning = self._drift = False

    def update(self, value: float) -> None:
        if not self._ready:
            self._history.append(value)
            if len(self._history) >= self._warmup:
                self._mean  = float(np.mean(self._history))
                self._ready = True
            self._warning = self._drift = False
            return
        self._sum     += (value - self._mean - self._delta)
        self._min_sum  = min(self._min_sum, self._sum)
        ph = self._sum - self._min_sum
        self._warning = ph > self._lambda * 0.5
        self._drift   = ph > self._lambda

    @property
    def warning_detected(self) -> bool: return self._warning
    @property
    def drift_detected(self)   -> bool: return self._drift

    def reset(self) -> None:
        self._sum     = 0.0
        self._min_sum = float("inf")
        self._warning = self._drift = False  # keep frozen mean after reset


DETECTOR_FACTORIES = {
    #"ADWIN":   lambda: ADWINDetector(),
    "Rolling": lambda: RollingBaselineDetector(),
    #"PH":      lambda: PageHinkleyDetector(),
}

DETECTOR_STYLES = {
    "hybrid_kd3_b05": {"color": "crimson",    "linestyle": "-"},   # hibrido 5%
    "hybrid_kd3_b10": {"color": "mediumblue", "linestyle": "-"},   # hibrido 10%
    "rolling_kd3": {"color": "seagreen",   "linestyle": "-"},   # 3σ (sensível)
    "rolling_kd5": {"color": "darkorange", "linestyle": "-"},   # 5σ
}

# ── Model helpers ──────────────────────────────────────────────────────────────

def _detect_lora_targets(model: torch.nn.Module) -> list:
    candidates = {"query", "key", "value", "q_proj", "k_proj", "v_proj",
                  "Wqkv", "q_lin", "v_lin"}
    found: set = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            suffix = name.split(".")[-1]
            if suffix in candidates:
                found.add(suffix)
    return list(found) if found else ["query", "value"]


def build_model(enc: dict, num_labels: int) -> tuple:
    tokenizer = AutoTokenizer.from_pretrained(
        enc["model_name"], trust_remote_code=enc["trust_remote_code"]
    )
    model = enc["model_class"].from_pretrained(
        enc["model_name"],
        num_labels=num_labels,
        trust_remote_code=enc["trust_remote_code"],
    )
    lora_cfg = LoraConfig(
        r=8, lora_alpha=16,
        target_modules=_detect_lora_targets(model),
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(model, lora_cfg).to(device)
    return model, tokenizer


def encode_and_predict(texts, model, tokenizer, batch_size: int = 64):
    all_emb, all_preds = [], []
    model.eval()
    for i in range(0, len(texts), batch_size):
        batch  = texts[i : i + batch_size].tolist()
        inputs = tokenizer(batch, padding=True, truncation=True,
                           max_length=512, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        all_emb.append(out.hidden_states[-1][:, 0, :].cpu())
        all_preds.append(out.logits.argmax(dim=-1).cpu().numpy())
    return torch.cat(all_emb, dim=0), np.concatenate(all_preds)


def train_model(model, tokenizer, texts, labels, label_map,
                label: str = "train", epochs: int = BURNIN_EPOCHS,
                lr: float = 2e-4) -> None:
    optimizer = AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for i in range(0, len(texts), TRAIN_BATCH):
            bt = texts[i : i + TRAIN_BATCH].tolist()
            bl = torch.tensor(
                [label_map[l] for l in labels[i : i + TRAIN_BATCH]]
            ).to(device)
            inputs = tokenizer(bt, padding=True, truncation=True,
                               max_length=512, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            model(**inputs, labels=bl).loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    if VERBOSE:
        print(f"  [{label.upper()}] {len(texts):,} samples × {epochs} epochs done")


# ── Sample selection ───────────────────────────────────────────────────────────

def _tsne_2d(embeddings: np.ndarray) -> np.ndarray:
    perplexity = min(30, max(5, len(embeddings) // 3 - 1))
    return TSNE(n_components=2, random_state=seed,
                perplexity=perplexity, max_iter=300).fit_transform(embeddings)

def select_convex_hull(ref_np, win_np, X_win, y_win, win_2d) -> tuple:
    """Convex hull over the full window (all classes together)."""
    ref_centroid = ref_np.mean(axis=0)
    n_keep = max(int(ADAPT_KEEP_RATIO * len(win_np)), ADAPT_MIN_SAMPLES)
    n_keep = min(n_keep, len(win_np))

    if len(win_np) < 4:
        return X_win, y_win, np.arange(len(win_np))

    try:
        hull      = ConvexHull(win_2d)
        hull_idx  = list(hull.vertices)
    except Exception:
        dists  = np.linalg.norm(win_np - ref_centroid, axis=1)
        chosen = np.argsort(dists)[-n_keep:]
        return X_win[chosen], y_win[chosen], chosen

    non_hull = [i for i in range(len(win_np)) if i not in set(hull_idx)]

    if len(hull_idx) >= n_keep:
        dists  = np.linalg.norm(win_np[hull_idx] - ref_centroid, axis=1)
        chosen = np.array(hull_idx)[np.argsort(dists)[::-1][:n_keep]]
    else:
        extra_needed = n_keep - len(hull_idx)
        non_dists = np.linalg.norm(win_np[non_hull] - ref_centroid, axis=1)
        extra     = np.array(non_hull)[np.argsort(non_dists)[-extra_needed:]]
        chosen    = np.array(hull_idx + extra.tolist())

    idx = np.sort(np.unique(chosen)).astype(int)
    return X_win[idx], y_win[idx], idx


def select_convex_hull_per_class(ref_np, win_np, X_win, y_win, win_2d) -> tuple:
    """Convex hull applied per class, then concatenated."""
    classes      = np.unique(y_win)
    ref_centroid = ref_np.mean(axis=0)
    selected_idx = []

    for cls in classes:
        cls_mask = np.where(y_win == cls)[0]
        cls_2d   = win_2d[cls_mask]
        cls_np   = win_np[cls_mask]

        n_keep_cls = max(int(ADAPT_KEEP_RATIO * len(cls_mask)),
                         ADAPT_MIN_SAMPLES // max(len(classes), 1))
        n_keep_cls = min(n_keep_cls, len(cls_mask))

        if len(cls_mask) < 4:
            selected_idx.extend(cls_mask.tolist())
            continue

        try:
            hull       = ConvexHull(cls_2d)
            hull_local = set(hull.vertices.tolist())
        except Exception:
            dists        = np.linalg.norm(cls_np - ref_centroid, axis=1)
            chosen_local = np.argsort(dists)[-n_keep_cls:]
            selected_idx.extend(cls_mask[chosen_local].tolist())
            continue

        hull_global     = [cls_mask[i] for i in hull_local]
        non_hull_global = [cls_mask[i] for i in range(len(cls_mask))
                           if i not in hull_local]

        if len(hull_global) >= n_keep_cls:
            dists  = np.linalg.norm(win_np[hull_global] - ref_centroid, axis=1)
            chosen = np.array(hull_global)[np.argsort(dists)[::-1][:n_keep_cls]]
        else:
            extra_needed = n_keep_cls - len(hull_global)
            non_dists    = np.linalg.norm(win_np[non_hull_global] - ref_centroid, axis=1)
            extra        = np.array(non_hull_global)[np.argsort(non_dists)[-extra_needed:]]
            chosen       = np.array(hull_global + extra.tolist())

        selected_idx.extend(chosen.tolist())

    idx = np.sort(np.unique(selected_idx)).astype(int)
    return X_win[idx], y_win[idx], idx


SELECT_FN = {
    "convex_hull":           select_convex_hull,
    "convex_hull_per_class": select_convex_hull_per_class,
}

# ── Stream passes ──────────────────────────────────────────────────────────────

def pass_baseline(model, tokenizer, inv_label_map,
                  stream_texts, stream_labels,
                  window_size: int, burnin_size: int) -> tuple:
    """No drift detection, no retraining. Returns (positions, accuracies, per_window_rows)."""
    n_windows       = len(stream_texts) // window_size
    # deques limitados a ACC_SMOOTHING: só os últimos ACC_SMOOTHING itens são
    # usados, então guardar o stream inteiro era desperdício (acúmulo de memória)
    correct_history = collections.deque(maxlen=ACC_SMOOTHING)
    y_true_history  = collections.deque(maxlen=ACC_SMOOTHING)
    y_pred_history  = collections.deque(maxlen=ACC_SMOOTHING)
    positions, accuracies, per_window_rows = [], [], []
    cuda_available = torch.cuda.is_available()

    for i in range(n_windows):
        if cuda_available:
            torch.cuda.reset_peak_memory_stats()
        t_win = time.perf_counter()

        start = i * window_size
        X_win = stream_texts[start : start + window_size]
        y_win = stream_labels[start : start + window_size]

        _, win_preds = encode_and_predict(X_win, model, tokenizer)
        preds_orig = np.array([inv_label_map[p] for p in win_preds])
        correct_history.extend((preds_orig == y_win).astype(int).tolist())
        y_true_history.extend(y_win.tolist())
        y_pred_history.extend(preds_orig.tolist())
        acc = float(np.mean(correct_history))
        macro_f1 = float(f1_score(list(y_true_history), list(y_pred_history),
                                  average="macro", zero_division=0))
        pos = burnin_size + start + window_size // 2

        wall_t = time.perf_counter() - t_win
        gpu_mem = (torch.cuda.max_memory_allocated() / (1024 ** 2)
                   if cuda_available else 0.0)

        positions.append(pos)
        accuracies.append(acc)
        per_window_rows.append({
            "window_idx":      i + 1,
            "window_pos":      pos,
            "prequential_acc": round(acc, 4),
            "macro_f1":        round(macro_f1, 4),
            "mmd":             "",
            "jsd":             "",
            "err_rate":        "",
            "warning":         0,
            "drift":           0,
            "trigger":         "",
            "adapted":         0,
            "labels_detect":   0,
            "labels_adapt":    0,
            "wall_time_s":     round(wall_t, 4),
            "gpu_mem_mb":      round(gpu_mem, 1),
        })

    return positions, accuracies, per_window_rows


def pass_retrain(model, tokenizer, label_map, inv_label_map,
                 stream_texts, stream_labels,
                 burnin_texts, burnin_labels,
                 window_size: int, burnin_size: int,
                 detector, det_name: str,
                 metric_name: str,
                 selection_fn,
                 pct_labeled: float = 1.0,
                 err_budget: float = 0.0,
                 label_rng=None) -> tuple:
    """Drift detection + LoRA adaptation.

    `detector` e um HybridDetector. Com err_budget=0 o ramo de erro esta
    desligado e o comportamento e identico ao do exp-23/26 (braco de controle).

    `label_rng` e um Generator SEPARADO do np.random global: a amostragem de
    rotulos para a deteccao nao pode deslocar o stream de aleatoriedade usado
    pelo resto do metodo, senao o braco de controle deixaria de ser comparavel.
    """
    if label_rng is None:
        label_rng = np.random.default_rng(0)
    n_windows       = len(stream_texts) // window_size
    # deques limitados a ACC_SMOOTHING: só os últimos ACC_SMOOTHING itens são
    # usados, então guardar o stream inteiro era desperdício (acúmulo de memória)
    correct_history = collections.deque(maxlen=ACC_SMOOTHING)
    y_true_history  = collections.deque(maxlen=ACC_SMOOTHING)
    y_pred_history  = collections.deque(maxlen=ACC_SMOOTHING)
    positions, accuracies, adapt_positions = [], [], []
    warn_buffer_X, warn_buffer_y = [], []
    per_window_rows = []
    cuda_available = torch.cuda.is_available()
    labels_detect_total = 0      # rotulos gastos estimando a taxa de erro
    labels_adapt_total  = 0      # rotulos gastos no fine-tuning

    ref_embs_t, _ = encode_and_predict(burnin_texts, model, tokenizer)
    ref_np = ref_embs_t.cpu().numpy()
    gamma  = _estimate_gamma(ref_np)

    for i in range(n_windows):
        if cuda_available:
            torch.cuda.reset_peak_memory_stats()
        t_win = time.perf_counter()

        start = i * window_size
        X_win = stream_texts[start : start + window_size]
        y_win = stream_labels[start : start + window_size]

        win_embs_t, win_preds = encode_and_predict(X_win, model, tokenizer)
        win_np = win_embs_t.cpu().numpy()

        preds_orig = np.array([inv_label_map[p] for p in win_preds])
        correct_history.extend((preds_orig == y_win).astype(int).tolist())
        y_true_history.extend(y_win.tolist())
        y_pred_history.extend(preds_orig.tolist())
        acc = float(np.mean(correct_history))
        macro_f1 = float(f1_score(list(y_true_history), list(y_pred_history),
                                  average="macro", zero_division=0))
        pos = burnin_size + start + window_size // 2

        mmd = compute_mmd(ref_np, win_np, gamma)
        jsd = compute_jsd(ref_np, win_np)

        signal = mmd if metric_name == "mmd" else jsd

        # ── ramo de erro: rotula so uma fracao da janela ────────────────────
        # Prequential preservado: preds_orig ja foi calculado ANTES de olhar
        # qualquer rotulo desta janela, entao nao ha look-ahead.
        n_err = n_sampled = 0
        if err_budget > 0.0:
            sel_idx   = sample_indices(len(y_win), err_budget, label_rng)
            n_sampled = len(sel_idx)
            n_err     = int((preds_orig[sel_idx] != y_win[sel_idx]).sum())
            labels_detect_total += n_sampled

        detector.update(signal, n_err, n_sampled)

        warned  = detector.warning_detected
        drifted = detector.drift_detected
        trigger = detector.trigger
        err_rate = detector.error_rate
        adapted = False

        if warned and not drifted:
            if len(warn_buffer_X) < WARNING_BUFFER_MAX:
                warn_buffer_X.extend(X_win.tolist())
                warn_buffer_y.extend(y_win.tolist())
            if VERBOSE:
                print(f"  [WARN/{det_name}/{metric_name}] w{i+1}  "
                      f"{metric_name.upper()}={signal:.4f}  buf={len(warn_buffer_X)}")

        if drifted:
            if VERBOSE:
                print(f"  [DRIFT/{det_name}/{metric_name}] w{i+1} pos={pos:,}"
                      f"  {metric_name.upper()}={signal:.4f}  por={trigger}"
                      f"  err={err_rate:.3f}  buf={len(warn_buffer_X)}")

            tsne_coords = _tsne_2d(win_np)
            X_sel, y_sel, _ = selection_fn(ref_np, win_np, X_win, y_win, tsne_coords)

            if warn_buffer_X:
                X_new = np.concatenate([np.array(warn_buffer_X), X_sel])
                y_new = np.concatenate([np.array(warn_buffer_y), y_sel])
            else:
                X_new, y_new = X_sel, y_sel

            if pct_labeled < 1.0 and len(X_new) > 1:
                n_keep = max(1, int(round(len(X_new) * pct_labeled)))
                keep_idx = np.random.choice(len(X_new), n_keep, replace=False)
                X_new = X_new[keep_idx]
                y_new = y_new[keep_idx]

            # TEST: no burnin replay — adapt only with warn_buffer + X_sel
            X_train, y_train = X_new, y_new
            perm = np.random.permutation(len(X_train))
            X_train, y_train = X_train[perm], y_train[perm]

            labels_adapt_total += len(y_train)
            train_model(model, tokenizer, X_train, y_train, label_map,
                        label="adapt", epochs=ADAPT_EPOCHS, lr=5e-5)

            new_ref_t, _ = encode_and_predict(X_win, model, tokenizer)
            ref_np = new_ref_t.cpu().numpy()
            gamma  = _estimate_gamma(ref_np)
            detector.reset()
            warn_buffer_X, warn_buffer_y = [], []
            adapt_positions.append(pos)
            adapted = True

        wall_t = time.perf_counter() - t_win
        gpu_mem = (torch.cuda.max_memory_allocated() / (1024 ** 2)
                   if cuda_available else 0.0)

        positions.append(pos)
        accuracies.append(acc)
        per_window_rows.append({
            "window_idx":      i + 1,
            "window_pos":      pos,
            "prequential_acc": round(acc, 4),
            "macro_f1":        round(macro_f1, 4),
            "mmd":             round(mmd, 6),
            "jsd":             round(jsd, 6),
            "err_rate":        ("" if err_rate != err_rate else round(err_rate, 4)),
            "warning":         int(warned),
            "drift":           int(drifted),
            "trigger":         trigger,
            "adapted":         int(adapted),
            "labels_detect":   n_sampled,
            "labels_adapt":    (len(y_train) if adapted else 0),
            "wall_time_s":     round(wall_t, 4),
            "gpu_mem_mb":      round(gpu_mem, 1),
        })

    return positions, accuracies, adapt_positions, per_window_rows


# ── Plot ───────────────────────────────────────────────────────────────────────

def _bucket(positions, values, bucket_size: int = PLOT_BUCKET_SIZE):
    buckets: dict = {}
    for pos, val in zip(positions, values):
        key = (pos // bucket_size) * bucket_size
        buckets.setdefault(key, []).append(val)
    keys = sorted(buckets)
    return (
        [k + bucket_size // 2 for k in keys],
        [float(np.mean(buckets[k])) for k in keys],
    )


def save_plot(positions_base, acc_base,
              retrain_results: dict,
              run_tag: str, dataset_name: str, encoder_name: str,
              sel_method: str, metric_name: str, window_size: int,
              drift_positions: list, n_total: int,
              plots_dir: str = RESULTS_DIR) -> None:
    drift_colors = ["#e74c3c", "#e67e22", "#9b59b6"]
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle(
        f"{dataset_name}  enc={encoder_name}  sel={sel_method}"
        f"  metric={metric_name.upper()}  W={window_size}",
        fontsize=10,
    )

    pb, ab = _bucket(positions_base, acc_base)
    ax.plot(pb, ab, color="steelblue", linewidth=1.8,
            label=f"Baseline (mean={np.mean(acc_base):.3f})")
    ax.fill_between(pb, ab, alpha=0.08, color="steelblue")

    for det_name, (pos_r, acc_r, adapt_pos, _) in retrain_results.items():
        style  = DETECTOR_STYLES.get(det_name, {"color": "gray", "linestyle": "--"})
        pr, ar = _bucket(pos_r, acc_r)
        ax.plot(pr, ar, linewidth=1.5,
                label=f"{det_name} (mean={np.mean(acc_r):.3f})", **style)
        for ap in adapt_pos:
            ax.axvline(x=ap, color=style["color"], linestyle=":",
                       linewidth=1.0, alpha=0.6)

    for dp, col in zip(drift_positions, drift_colors):
        ax.axvline(x=dp, color=col, linestyle="--", linewidth=1.8, alpha=0.85)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Prequential Accuracy", fontsize=9)
    ax.set_xlabel("Stream position", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)

    bucket_step = max(n_total // 10, 1_000)
    x_ticks = np.arange(0, n_total + 1, bucket_step)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"{x//1_000}k" for x in x_ticks], fontsize=7)
    ax.set_xlim(0, n_total)

    plt.tight_layout()
    fname = os.path.join(plots_dir, f"{run_tag}.png")
    plt.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close(fig)
    if VERBOSE:
        print(f"  [PLOT] → {fname}")


# ── Main ───────────────────────────────────────────────────────────────────────

_init_summary_csv()

total_combos = (len(DATASETS) * len(ENCODERS) * len(SWEEP_SEEDS)
                * len(SWEEP_WINDOW_SIZES) * len(SWEEP_SELECTION_METHODS)
                * len(SWEEP_METRICS) * len(ARMS)
                * len(SWEEP_PCT_LABELED))
print(f"\nExperiment 27 — Deteccao hibrida (sinal OR taxa de erro)")
print(f"  COMBO={COMBO}  ->  {RESULTS_DIR}/{COMBO}/")
print(f"  bracos={ARMS}  orcamentos={[ARM_BUDGETS[a] for a in ARMS]}"
      f"  seeds={SWEEP_SEEDS}")
print(f"  encoder={[e['name'] for e in ENCODERS]}"
      f"  sel={SWEEP_SELECTION_METHODS}  metric={SWEEP_METRICS}"
      f"  W={SWEEP_WINDOW_SIZES}  k_drift={K_DRIFT}")
print(f"  ramo de erro: historico={ERR_HISTORY_WINDOWS}j  warmup={ERR_WARMUP_WINDOWS}j"
      f"  k={ERR_K_DRIFT}  piso={ERR_MIN_ABS_JUMP}")
print(f"  = {total_combos} retrain runs\n")

completed = 0


def _pct_tag(pct: float) -> str:
    return f"{int(round(pct * 100)):03d}"


for ds in DATASETS:
    dataset_name    = ds["name"]
    drift_positions = ds["drift_positions"]
    burnin_size     = ds["burnin_size"]
    text_col        = ds["text_col"]

    print(f"\n{'#'*70}")
    print(f"  Dataset: {ds['path']}")
    print(f"{'#'*70}")

    if not os.path.exists(ds["path"]):
        print(f"  [SKIP] file not found: {ds['path']}")
        continue

    com_df = pd.read_csv(ds["path"]).dropna(subset=[text_col])
    if ds["sort_col"] and ds["sort_col"] in com_df.columns:
        com_df = com_df.sort_values(ds["sort_col"]).reset_index(drop=True)
    n_total    = ds["n_total"]
    all_texts  = com_df[text_col].astype(str).values[:n_total]
    raw_labels = com_df[ds.get("label_col", "label")].values[:n_total]
    transform  = ds.get("label_transform", None)
    all_labels = np.array([transform(l) for l in raw_labels]) if transform else raw_labels

    label_map     = {v: i for i, v in enumerate(np.unique(all_labels))}
    inv_label_map = {i: v for v, i in label_map.items()}
    num_labels    = len(label_map)

    burnin_texts  = all_texts[:burnin_size]
    burnin_labels = all_labels[:burnin_size]
    stream_texts  = all_texts[burnin_size:]
    stream_labels = all_labels[burnin_size:]

    plots_dir, pw_dir = _ds_dirs(dataset_name)

    for enc in ENCODERS:
        enc_tag = enc["name"]
        print(f"\n{'='*60}")
        print(f"  Encoder: {enc_tag}")
        print(f"{'='*60}")

        for seed in SWEEP_SEEDS:
            print(f"\n  --- seed={seed} ---")
            set_seed(seed)

            t_enc_start = time.perf_counter()
            model, tokenizer = build_model(enc, num_labels)
            if VERBOSE:
                model.print_trainable_parameters()
            train_model(model, tokenizer, burnin_texts, burnin_labels,
                        label_map, label="burnin")
            initial_state = copy.deepcopy(model.state_dict())

            for window_size in SWEEP_WINDOW_SIZES:

                # ── baseline (once per window_size × seed) ──────────────
                base_tag  = f"{enc_tag.lower()}_baseline_w{window_size}_s{seed}"
                base_done = os.path.join(pw_dir, f"{base_tag}.csv")

                if not os.path.exists(base_done):
                    if VERBOSE:
                        print(f"\n  [BASELINE] W={window_size} ...")
                    set_seed(seed)
                    model.load_state_dict(copy.deepcopy(initial_state))
                    pos_base, acc_base, base_rows = pass_baseline(
                        model, tokenizer, inv_label_map,
                        stream_texts, stream_labels,
                        window_size=window_size, burnin_size=burnin_size,
                    )
                    _save_per_window(base_done, base_rows)
                    base_macro_f1 = [r["macro_f1"] for r in base_rows]
                else:
                    base_df  = pd.read_csv(base_done)
                    pos_base = base_df["window_pos"].tolist()
                    acc_base = base_df["prequential_acc"].tolist()
                    base_macro_f1 = base_df["macro_f1"].tolist()

                post_drift_base = [a for p, a in zip(pos_base, acc_base)
                                   if p >= drift_positions[0]]

                # ── retrain grid ────────────────────────────────────────
                for sel_method in SWEEP_SELECTION_METHODS:
                    for metric_name in SWEEP_METRICS:
                        for pct_labeled in SWEEP_PCT_LABELED:
                            pct_tag = _pct_tag(pct_labeled)

                            retrain_results = {}
                            for arm in ARMS:
                                err_budget = ARM_BUDGETS[arm]
                                det_name = (f"rolling_kd{int(K_DRIFT)}" if arm == "signal"
                                            else f"hybrid_kd{int(K_DRIFT)}_b{int(round(err_budget*100)):02d}")

                                run_tag = (f"{enc_tag.lower()}"
                                           f"_{sel_method}_{det_name.lower()}"
                                           f"_{metric_name}_w{window_size}"
                                           f"_pct{pct_tag}_s{seed}")
                                pw_path = os.path.join(pw_dir, f"{run_tag}.csv")

                                if os.path.exists(pw_path):
                                    if VERBOSE:
                                        print(f"  [SKIP] {run_tag}")
                                    df_r = pd.read_csv(pw_path)
                                    pos_r = df_r["window_pos"].tolist()
                                    acc_r = df_r["prequential_acc"].tolist()
                                    adapt_pos = df_r.loc[df_r["adapted"] == 1,
                                                         "window_pos"].tolist()
                                    retrain_results[det_name] = (pos_r, acc_r,
                                                                  adapt_pos, [])
                                    completed += 1
                                    continue

                                t_run = time.perf_counter()
                                print(f"  [{completed+1}/{total_combos}] {run_tag}")
                                set_seed(seed)
                                model.load_state_dict(copy.deepcopy(initial_state))

                                pos_r, acc_r, adapt_pos, pw_rows = pass_retrain(
                                    model, tokenizer, label_map, inv_label_map,
                                    stream_texts, stream_labels,
                                    burnin_texts, burnin_labels,
                                    window_size=window_size,
                                    burnin_size=burnin_size,
                                    detector=HybridDetector(
                                        RollingBaselineDetector(k_warning=1.0,
                                                                k_drift=K_DRIFT),
                                        None if err_budget <= 0.0 else ErrorRateDetector(
                                            history_windows=ERR_HISTORY_WINDOWS,
                                            warmup_windows=ERR_WARMUP_WINDOWS,
                                            k_drift=ERR_K_DRIFT,
                                            min_abs_jump=ERR_MIN_ABS_JUMP,
                                        ),
                                    ),
                                    det_name=det_name,
                                    metric_name=metric_name,
                                    selection_fn=SELECT_FN[sel_method],
                                    pct_labeled=pct_labeled,
                                    err_budget=err_budget,
                                    label_rng=np.random.default_rng(LABEL_RNG_OFFSET + seed),
                                )
                                retrain_results[det_name] = (pos_r, acc_r,
                                                              adapt_pos, pw_rows)
                                _save_per_window(pw_path, pw_rows)

                                post_drift_ret = [a for p, a in zip(pos_r, acc_r)
                                                 if p >= drift_positions[0]]
                                wall_time = round(time.perf_counter() - t_run, 1)
                                macro_f1_r = [r["macro_f1"] for r in pw_rows]
                                peak_mem = max((r["gpu_mem_mb"] for r in pw_rows),
                                               default=0.0)
                                # contabilidade de rotulos + quem puxou o gatilho
                                trigs      = [r["trigger"] for r in pw_rows if r["adapted"]]
                                n_sig      = sum(t == "signal" for t in trigs)
                                n_err_trig = sum(t == "error" for t in trigs)
                                n_both     = sum(t == "both" for t in trigs)
                                lab_detect = sum(r["labels_detect"] for r in pw_rows)
                                lab_adapt  = sum(r["labels_adapt"] for r in pw_rows)
                                n_inst     = len(pw_rows) * window_size

                                _append_summary({
                                    "run_tag":        f"{dataset_name}_{run_tag}",
                                    "dataset":        dataset_name,
                                    "encoder":        enc_tag,
                                    "selection_method": sel_method,
                                    "detector":       det_name,
                                    "metric":         metric_name,
                                    "window_size":    window_size,
                                    "pct_labeled":    pct_labeled,
                                    "seed":           seed,
                                    "arm":            arm,
                                    "err_budget":     err_budget,
                                    "mean_acc_baseline":
                                        round(float(np.mean(acc_base)), 4),
                                    "mean_acc_retrain":
                                        round(float(np.mean(acc_r)), 4),
                                    "mean_acc_post_drift_baseline":
                                        round(float(np.mean(post_drift_base)), 4)
                                        if post_drift_base else "n/a",
                                    "mean_acc_post_drift_retrain":
                                        round(float(np.mean(post_drift_ret)), 4)
                                        if post_drift_ret else "n/a",
                                    "mean_macro_f1_baseline":
                                        round(float(np.mean(base_macro_f1)), 4)
                                        if len(base_macro_f1) else "n/a",
                                    "mean_macro_f1_retrain":
                                        round(float(np.mean(macro_f1_r)), 4)
                                        if macro_f1_r else "n/a",
                                    "n_adaptations":  len(adapt_pos),
                                    "n_adapt_signal": n_sig,
                                    "n_adapt_error":  n_err_trig,
                                    "n_adapt_both":   n_both,
                                    "labels_detect_total": lab_detect,
                                    "labels_adapt_total":  lab_adapt,
                                    "labels_total":        lab_detect + lab_adapt,
                                    "labels_frac_of_stream": (
                                        round((lab_detect + lab_adapt) / n_inst, 5)
                                        if n_inst else "n/a"),
                                    "stream_instances": n_inst,
                                    "wall_time_s":    wall_time,
                                    "peak_gpu_mem_mb": round(peak_mem, 1),
                                })
                                print(f"  [DONE] n_adapt={len(adapt_pos)}"
                                      f" (sinal={n_sig} erro={n_err_trig} ambos={n_both})"
                                      f"  rotulos={lab_detect + lab_adapt:,}"
                                      f" ({(lab_detect + lab_adapt) / n_inst:.2%} do stream)"
                                      f"  wall={wall_time}s"
                                      f"  peak_mem={peak_mem:.0f}MB")
                                completed += 1

                            # ── plot ────────────────────────────────────
                            plot_tag  = (f"{enc_tag.lower()}"
                                         f"_{sel_method}_{metric_name}"
                                         f"_w{window_size}"
                                         f"_pct{pct_tag}_s{seed}")
                            plot_path = os.path.join(plots_dir, f"{plot_tag}.png")
                            if not os.path.exists(plot_path) and retrain_results:
                                save_plot(
                                    pos_base, acc_base,
                                    retrain_results,
                                    plot_tag,
                                    f"{dataset_name}  {enc_tag}  pct={pct_labeled}  seed={seed}",
                                    enc_tag,
                                    sel_method, metric_name, window_size,
                                    drift_positions, len(all_texts),
                                    plots_dir=plots_dir,
                                )

            wall_enc = round(time.perf_counter() - t_enc_start, 1)
            print(f"\n  [ENC/SEED DONE] {enc_tag} seed={seed}  total={wall_enc}s")
            del model, tokenizer, initial_state
            if device == "cuda":
                torch.cuda.empty_cache()
            elif device == "mps":
                torch.mps.empty_cache()

print(f"\n{'='*70}")
print(f"Experiment 27 (hibrido) — COMBO={COMBO} concluido.  {completed} runs.")
print(f"  Summary → {SUMMARY_CSV}")
print(f"  Plots   → {RESULTS_DIR}/{{dataset}}/plots/")