import numpy as np
import pandas as pd

import laboratorio as lab


def _activo(mu, sigma, n=2000, semilla=0):
    rng = np.random.default_rng(semilla)
    c = 50 * np.exp(np.cumsum(rng.normal(mu, sigma, n)))
    idx = pd.bdate_range(end="2026-12-10", periods=n)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6}, index=idx)


def test_azar_puro_no_supera_la_validacion():
    dfs = {f"X{i}": _activo(0.0003, 0.015, semilla=100 + i) for i in range(10)}
    res = lab.correr(dfs)
    assert not res.empty and not (res["veredicto"] == "SUPERA la validación").any()


def test_momentum_plantado_si_se_detecta():
    # cada activo tiene una deriva propia y estable: el que sube seguirá subiendo
    mus = np.linspace(-0.0015, 0.0025, 12)
    dfs = {f"M{i}": _activo(mu, 0.008, semilla=300 + i) for i, mu in enumerate(mus)}
    res = lab.correr(dfs, costo_bps=5)
    h1 = res[res["hipotesis"].str.startswith("H1") & (res["tramo"] == "validación")].iloc[0]
    assert h1["n"] >= lab.MIN_N and h1["t"] >= lab.T_MIN and h1["veredicto"] == "SUPERA la validación"


def test_veredicto_exige_consistencia_y_muestra():
    bueno = dict(n=80, t=3.0, exceso=0.01, activos_con_exceso=5)
    ent = dict(n=100, t=1.0, exceso=0.004, activos_con_exceso=5)
    assert lab.veredicto(ent, bueno) == "SUPERA la validación"
    assert lab.veredicto({**ent, "exceso": -0.001}, bueno).startswith("funciona en validación pero no")
    assert lab.veredicto(ent, {**bueno, "activos_con_exceso": 2}).startswith("funciona en validación pero no")
    assert lab.veredicto(ent, {**bueno, "n": 10}).startswith("insuficiente")
    assert lab.veredicto(ent, {**bueno, "t": -3.0, "exceso": -0.01}) == "peor que la base"
    assert lab.veredicto(ent, {**bueno, "t": 1.0}) == "no supera la validación"


def test_corte_temporal_y_formato():
    dfs = {"A": _activo(0.0003, 0.015, semilla=1), "B": _activo(0.0003, 0.015, semilla=2)}
    res = lab.correr(dfs)
    assert set(res["tramo"]) == {"entrenamiento", "validación"} and res.attrs["corte"]
    assert lab.formatear(res).shape == res.shape
    assert lab.correr({}).empty
