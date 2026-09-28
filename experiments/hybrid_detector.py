"""
hybrid_detector.py — deteccao hibrida: sinal label-free (MMD/JSD) OR taxa de erro.

Motivacao
---------
MMD/JSD olham so para p(X) (embeddings). Em class swap / class shift o texto nao
muda, so o rotulo muda, entao o sinal e cego por construcao. Os resultados
consolidados mostram exatamente isso: empate com o benchmark em semantic shift
(-0.6) e derrota em class swap (-10.9) e class shift (-19.9).

O hibrido adiciona um segundo gatilho baseado na taxa de erro da janela,
estimada a partir de uma FRACAO dos rotulos (o "orcamento"). Dispara adaptacao
se qualquer um dos dois ramos acusar. A adaptacao em si nao muda (convex hull +
LoRA + replay), so o gatilho.

Assimetria proposital entre os ramos no reset()
-----------------------------------------------
- Ramo do sinal: baseline CONGELADA apos adaptar (comportamento atual; a ablacao
  do exp-21 mostrou que congelado ganha de re-aquecer em 132/136 configs).
- Ramo do erro: RE-AQUECE. Depois de adaptar, o nivel de erro muda de verdade
  (esse e o objetivo da adaptacao). Manter a media do burn-in faria o ramo
  disparar para sempre depois do primeiro drift.
O re-aquecimento tambem funciona como cooldown natural: o ramo fica mudo por
`warmup_windows` janelas ate reestimar a baseline, entao nao vira retreino
continuo enquanto o erro pos-drift ainda esta alto.

So depende de numpy — da para testar sem GPU.
"""
from __future__ import annotations

import collections

import numpy as np


def sample_indices(n_total: int, budget: float, rng, min_n: int = 1) -> np.ndarray:
    """Sorteia, sem reposicao, os indices da janela que serao rotulados.

    budget >= 1.0 devolve a janela inteira (sem sorteio, sem custo de RNG).
    """
    if budget >= 1.0:
        return np.arange(n_total)
    n = int(round(budget * n_total))
    n = max(min_n, min(n, n_total))
    return rng.choice(n_total, size=n, replace=False)


class ErrorRateDetector:
    """Shewhart sobre a taxa de erro da janela, estimada por amostragem.

    Recebe (n_err, n_sampled) por janela. Acumula as ultimas `history_windows`
    janelas antes de decidir, porque com orcamento de 5% uma janela de 100
    instancias da so 5 rotulos e a estimativa pontual e ruido puro. A janela de
    historico e contada em JANELAS (nao em rotulos) de proposito: assim o
    orcamento mexe no ruido da estimativa, nao no atraso da deteccao, e os dois
    orcamentos ficam comparaveis.

    Dispara quando a taxa recente passa de `mean + max(k_drift*std, min_abs_jump)`.
    O piso absoluto (`min_abs_jump`) evita disparo por ruido quando o modelo esta
    tao estavel que o std do warmup fica perto de zero. Calibrado em stream
    sintetico de 2000 janelas (ver test_hybrid_detector.py): com 0.15 o falso
    positivo fica em ~0.2 por run no orcamento de 10% e ~1 por run no de 5%,
    contra ~3 por run com 0.05/0.10 quando o erro base e alto (30-50%, o caso do
    airbnb). O atraso de deteccao sobe so de 4 para 6 janelas. Subir k_drift
    acima de 3 nao ajuda depois que o piso passa a mandar, entao fica em 3, igual
    ao `rolling_kd3` usado no resto da tese.
    O orcamento de 5% e mais ruidoso por construcao: isso e resultado, nao bug.
    """

    def __init__(self, history_windows: int = 20, warmup_windows: int = 20,
                 k_warning: float = 1.0, k_drift: float = 3.0,
                 min_abs_jump: float = 0.15, min_samples: int = 20):
        self._history_windows = history_windows
        self._warmup          = warmup_windows
        self._k_w             = k_warning
        self._k_d             = k_drift
        self._min_abs_jump    = min_abs_jump
        self._min_samples     = min_samples
        self._recent: collections.deque = collections.deque(maxlen=history_windows)
        self._warm: list[float] = []
        self._mean    = 0.0
        self._std     = 0.0
        self._ready   = False
        self._rate    = float("nan")
        self._warning = self._drift = False

    # -- API igual a dos outros detectores do experimento -------------------
    def update(self, n_err: int, n_sampled: int) -> None:
        self._warning = self._drift = False
        if n_sampled > 0:
            self._recent.append((int(n_err), int(n_sampled)))

        tot_s = sum(s for _, s in self._recent)
        if tot_s < self._min_samples:
            self._rate = float("nan")
            return

        tot_e = sum(e for e, _ in self._recent)
        rate  = tot_e / tot_s
        self._rate = rate

        if not self._ready:
            self._warm.append(rate)
            if len(self._warm) >= self._warmup:
                self._mean  = float(np.mean(self._warm))
                self._std   = float(np.std(self._warm))
                self._ready = True
            return

        margin_w = max(self._k_w * self._std, self._min_abs_jump * 0.5)
        margin_d = max(self._k_d * self._std, self._min_abs_jump)
        self._warning = rate > self._mean + margin_w
        self._drift   = rate > self._mean + margin_d

    @property
    def warning_detected(self) -> bool: return self._warning
    @property
    def drift_detected(self) -> bool: return self._drift
    @property
    def error_rate(self) -> float: return self._rate
    @property
    def ready(self) -> bool: return self._ready

    def reset(self) -> None:
        """Re-aquece: zera historico e baseline. Ver docstring do modulo."""
        self._recent.clear()
        self._warm = []
        self._mean = self._std = 0.0
        self._ready = False
        self._rate = float("nan")
        self._warning = self._drift = False


class HybridDetector:
    """OR entre um detector de sinal (MMD/JSD) e o detector de taxa de erro.

    `signal_detector` e qualquer detector ja existente do experimento
    (RollingBaselineDetector, ADWINDetector, PageHinkleyDetector): precisa de
    update(value), .warning_detected, .drift_detected e .reset().

    Com `error_detector=None` vira um passa-through do ramo de sinal, o que da o
    braco de controle sem duplicar codigo no script do experimento.
    """

    def __init__(self, signal_detector, error_detector: ErrorRateDetector | None = None):
        self.signal = signal_detector
        self.error  = error_detector
        self._trigger = ""

    def update(self, signal_value: float, n_err: int = 0, n_sampled: int = 0) -> None:
        self.signal.update(signal_value)
        if self.error is not None:
            self.error.update(n_err, n_sampled)

        sig_d = bool(self.signal.drift_detected)
        err_d = bool(self.error.drift_detected) if self.error is not None else False
        if sig_d and err_d:
            self._trigger = "both"
        elif sig_d:
            self._trigger = "signal"
        elif err_d:
            self._trigger = "error"
        else:
            self._trigger = ""

    @property
    def warning_detected(self) -> bool:
        sig_w = bool(self.signal.warning_detected)
        err_w = bool(self.error.warning_detected) if self.error is not None else False
        return sig_w or err_w

    @property
    def drift_detected(self) -> bool:
        return self._trigger != ""

    @property
    def trigger(self) -> str:
        """'signal', 'error', 'both' ou '' — para contabilizar quem disparou."""
        return self._trigger

    @property
    def error_rate(self) -> float:
        return self.error.error_rate if self.error is not None else float("nan")

    def reset(self) -> None:
        self.signal.reset()          # congelada (mantem media/std do warmup)
        if self.error is not None:
            self.error.reset()       # re-aquece
        self._trigger = ""
