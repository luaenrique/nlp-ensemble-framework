#!/usr/bin/env python3
"""Testes do hybrid_detector em stream sintetico — rodam sem GPU.

    python experiments/test_hybrid_detector.py

Cobrem: (1) o ramo de erro detecta o que o MMD/JSD nao detecta, (2) o custo de
falso positivo do piso `min_abs_jump`, (3) o reset re-aquecendo evita retreino
continuo, (4) contabilidade de rotulos do orcamento.
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_detector import ErrorRateDetector, HybridDetector, sample_indices

W = 100


class _BlindSignal:
    """Ramo de sinal cego: e o que MMD/JSD viram quando so p(y|X) muda."""
    warning_detected = False
    drift_detected = False
    def update(self, v): pass
    def reset(self): pass


def _stream(budget, err_before, err_after, n_pre, n_post, seed, det=None):
    """Devolve (atraso ate 1o disparo apos o drift, n_disparos, rotulos usados)."""
    rng = np.random.default_rng(seed)
    det = det or ErrorRateDetector()
    delay, fires, labels, cur = None, 0, 0, err_before
    for i in range(n_pre + n_post):
        if i == n_pre:
            cur = err_after
        idx = sample_indices(W, budget, rng)
        labels += len(idx)
        det.update(int((rng.random(len(idx)) < cur).sum()), len(idx))
        if det.drift_detected:
            fires += 1
            if delay is None and i >= n_pre:
                delay = i - n_pre
            det.reset()
            cur = err_before          # adaptacao funcionou
    return delay, fires, labels


def test_detecta_class_swap():
    """Salto grande de erro (class swap) tem de ser pego em poucas janelas."""
    for b in (0.05, 0.10):
        delays = [_stream(b, 0.05, 0.70, 200, 80, s)[0] for s in range(10)]
        assert all(d is not None for d in delays), f"budget {b}: nao detectou"
        assert max(delays) <= 6, f"budget {b}: atraso alto {delays}"
    print("ok  detecta class swap (<=6 janelas) nos dois orcamentos")


def test_falso_positivo_sob_controle():
    """2000 janelas sem drift (tamanho de um stream real).

    Nao exigimos zero: com orcamento pequeno e erro base alto sobra ruido
    binomial, e isso e uma propriedade do metodo que vale reportar. O limite
    aqui e o que o piso min_abs_jump=0.15 entrega na calibracao.
    """
    limite = {0.05: 2.0, 0.10: 0.5}
    for b in (0.05, 0.10):
        for base in (0.05, 0.15, 0.30, 0.50):
            fps = [_stream(b, base, base, 2000, 0, s)[1] for s in range(10)]
            m = float(np.mean(fps))
            assert m <= limite[b], f"budget {b} base {base}: {m:.2f} FP/run > {limite[b]}"
        print(f"ok  falso positivo <= {limite[b]}/run (2000 janelas) no orcamento {b:.0%}")


def test_reset_evita_retreino_continuo():
    """Sem re-aquecer, o erro alto pos-drift faria disparar em quase toda janela."""
    rng = np.random.default_rng(0)
    det = ErrorRateDetector()
    fires = 0
    for i in range(300):
        cur = 0.05 if i < 200 else 0.70          # nunca "adapta"
        idx = sample_indices(W, 0.10, rng)
        det.update(int((rng.random(len(idx)) < cur).sum()), len(idx))
        fires += det.drift_detected
    assert fires > 50, f"esperava disparo continuo sem reset, veio {fires}"

    rng = np.random.default_rng(0)
    det = ErrorRateDetector()
    fires_reset = 0
    for i in range(300):
        cur = 0.05 if i < 200 else 0.70
        idx = sample_indices(W, 0.10, rng)
        det.update(int((rng.random(len(idx)) < cur).sum()), len(idx))
        if det.drift_detected:
            fires_reset += 1
            det.reset()
    assert fires_reset <= 5, f"reset nao segurou: {fires_reset} disparos"
    print(f"ok  reset re-aquecendo: {fires} disparos -> {fires_reset}")


def test_hibrido_usa_ramo_de_erro_quando_sinal_e_cego():
    rng = np.random.default_rng(1)
    h = HybridDetector(_BlindSignal(), ErrorRateDetector())
    triggers = []
    for i in range(300):
        cur = 0.05 if i < 200 else 0.70
        idx = sample_indices(W, 0.10, rng)
        h.update(0.001, int((rng.random(len(idx)) < cur).sum()), len(idx))
        if h.drift_detected:
            triggers.append(h.trigger)
            h.reset()
            cur = 0.05
    assert triggers and set(triggers) == {"error"}, triggers
    print(f"ok  hibrido dispara por 'error' com sinal cego ({len(triggers)} adaptacoes)")


def test_passthrough_sem_ramo_de_erro():
    """error_detector=None tem de reproduzir o ramo de sinal puro (braco de controle)."""
    class Sig:
        def __init__(self): self.n = 0; self.drift_detected = False; self.warning_detected = False
        def update(self, v): self.n += 1; self.drift_detected = (self.n % 50 == 0)
        def reset(self): pass
    h = HybridDetector(Sig(), None)
    fires = 0
    for i in range(300):
        h.update(0.5)
        if h.drift_detected:
            fires += 1
            assert h.trigger == "signal"
    assert fires == 6, fires
    print("ok  passthrough sem ramo de erro = ramo de sinal puro")


def test_contabilidade_de_rotulos():
    """O orcamento tem de bater com os rotulos realmente consumidos."""
    for b in (0.05, 0.10):
        _, _, labels = _stream(b, 0.05, 0.05, 1000, 0, 0)
        esperado = round(b * W) * 1000
        assert labels == esperado, f"budget {b}: {labels} != {esperado}"
        print(f"ok  orcamento {b:.0%}: {labels:,} rotulos em 1000 janelas de {W}"
              f" ({labels/(1000*W):.1%} do stream)")


if __name__ == "__main__":
    test_detecta_class_swap()
    test_falso_positivo_sob_controle()
    test_reset_evita_retreino_continuo()
    test_hibrido_usa_ramo_de_erro_quando_sinal_e_cego()
    test_passthrough_sem_ramo_de_erro()
    test_contabilidade_de_rotulos()
    print("\ntodos os testes passaram")
