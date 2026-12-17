"""Regresión: la línea base del backtest no debe inventar 'ventaja' en activos con tendencia."""
import numpy as np
import pandas as pd

import backtest as b


def _fwd(deriva, n=3000, sd=0.03, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({h: rng.normal(deriva, sd, n) for h in b.HORIZONTES})


def test_base_de_grupo_mixto_se_compensa():
    fwd = _fwd(0.006)
    rng = np.random.default_rng(1)
    idx = list(range(0, 3000, 6))
    dirs = {i: (1 if rng.random() < 0.45 else -1) for i in idx}          # 45% largos, 55% cortos
    res = b.evaluar_grupo("mixto", idx, dirs, fwd, costo=0.0005, sin_solape=False)
    r5 = [x for x in res if x.horizonte == 5][0]
    esperado = np.mean(list(dirs.values())) * 0.006 - 0.0005
    assert abs(r5.ret_base - esperado) < 5e-4          # no el -0.6% completo del signo medio


def test_direcciones_al_azar_no_producen_ventaja_sistematica():
    """Con direcciones aleatorias sobre un activo alcista, 'ventaja' (|t|>=2) debe ser rara (~5%), no la norma."""
    falsos = 0
    for seed in range(40):
        fwd = _fwd(0.006, seed=seed)
        rng = np.random.default_rng(100 + seed)
        idx = list(range(0, 3000, 6))
        dirs = {i: (1 if rng.random() < 0.45 else -1) for i in idx}
        res = b.evaluar_grupo("azar", idx, dirs, fwd, costo=0.0005, sin_solape=False)
        r5 = [x for x in res if x.horizonte == 5][0]
        falsos += r5.veredicto in ("ventaja", "peor que la base")
    assert falsos <= 6          # ≈ 5% esperado de 40; con el cálculo anterior eran ~todos


def test_una_senal_real_si_se_detecta():
    fwd = _fwd(0.0)
    idx = list(range(0, 3000, 6))
    dirs = {i: 1 for i in idx}
    for i in idx:                       # señal con ventaja real: tras cada señal el retorno sube 1%
        for h in b.HORIZONTES:
            fwd.loc[i, h] += 0.01
    r5 = [x for x in b.evaluar_grupo("real", idx, dirs, fwd, costo=0.0005, sin_solape=False) if x.horizonte == 5][0]
    assert r5.veredicto == "ventaja" and r5.t_vs_base > 5
