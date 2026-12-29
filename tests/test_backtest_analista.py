import numpy as np
import pandas as pd

import backtest_analista as ba
from test_metodologia import _serie


def test_no_mira_el_futuro():
    df = _serie(700, seed=5)
    o1 = ba.observaciones(df, "T", paso=40)
    corte = o1["pos"].iloc[len(o1) // 2]
    df2 = df.copy()
    rng = np.random.default_rng(1)
    df2.iloc[corte + 1:, df2.columns.get_loc("Close")] *= rng.uniform(0.5, 1.5, len(df2) - corte - 1)   # futuro alterado
    df2["High"] = df2[["Open", "High", "Close"]].max(axis=1)
    df2["Low"] = df2[["Open", "Low", "Close"]].min(axis=1)
    o2 = ba.observaciones(df2, "T", paso=40)
    a, b = o1[o1["pos"] <= corte], o2[o2["pos"] <= corte]
    assert list(a["veredicto"]) == list(b["veredicto"]) and list(a["puntaje"]) == list(b["puntaje"])


def _obs(ret, n=80, ticker="A", filtro_ok=True):
    return pd.DataFrame({"fecha": pd.bdate_range("2020-01-01", periods=n), "pos": np.arange(n) * 30, "ticker": ticker,
                         "veredicto": "COMPRAR" if filtro_ok else "ESPERAR", "puntaje": 4, "tendencia": "ALCISTA",
                         "r5": ret, "r10": ret, "r21": ret})


def test_exceso_sobre_la_base_y_costo():
    obs = _obs(0.02)
    base = {"A": {5: 0.005, 10: 0.005, 21: 0.005}}
    r = ba._evaluar(obs, base, ba.GRUPOS["COMPRAR"][1], 1, 5, 0.001)
    assert r["n"] == 80 and abs(r["exceso"] - (0.02 - 0.001 - 0.005)) < 1e-12 and r["activos_con_exceso"] == 1
    corto = ba._evaluar(_obs(-0.02), base, ba.GRUPOS["COMPRAR"][1], -1, 5, 0.001)           # corto gana si cae
    assert corto["exceso"] > 0
    assert ba._evaluar(_obs(0.02, filtro_ok=False), base, ba.GRUPOS["COMPRAR"][1], 1, 5, 0.0) is None


def test_no_cuenta_operaciones_solapadas():
    obs = _obs(0.01, n=60)
    obs["pos"] = np.arange(60) * 5                                                           # señales cada 5 sesiones
    base = {"A": {5: 0.0, 10: 0.0, 21: 0.0}}
    assert ba._evaluar(obs, base, ba.GRUPOS["COMPRAR"][1], 1, 21, 0.0)["n"] == 12            # señales cada 5 sesiones: con h=21 solo sirve una de cada 5 (25 sesiones)


def test_veredicto_exige_validacion_y_muestra():
    bueno = {"n": 40, "t": 3.0, "exceso": 0.01, "activos_con_exceso": 4}
    assert ba.veredicto({"exceso": 0.01}, bueno).startswith("VENTAJA")
    assert ba.veredicto({"exceso": -0.01}, bueno) == "no demostrada"                         # fallaría en entrenamiento
    assert ba.veredicto({"exceso": 0.01}, {**bueno, "t": 1.5}) == "no demostrada"
    assert ba.veredicto({"exceso": 0.01}, {**bueno, "activos_con_exceso": 2}) == "no demostrada"
    assert "insuficiente" in ba.veredicto({"exceso": 0.01}, {**bueno, "n": 10})
    assert "insuficiente" in ba.veredicto(None, None)


def test_correr_extremo_a_extremo_con_datos_sinteticos():
    dfs = {"A": _serie(900, seed=1), "B": _serie(900, seed=2), "C": _serie(900, seed=3)}
    res = ba.correr(dfs, 5.0, paso=30)
    assert res["grupo"].str.startswith("Factor ").any() and "COMPRAR" in set(res["grupo"])      # COMPRAR aparece aunque no haya observaciones
    assert not res.empty and {"grupo", "tramo", "horizonte", "n", "t", "exceso", "veredicto"} <= set(res.columns)
    assert not any(str(v).startswith("VENTAJA") for v in res["veredicto"])                   # ruido puro: nunca debe salir ventaja
    assert not ba.formatear(res).empty and ba.correr({}).empty
