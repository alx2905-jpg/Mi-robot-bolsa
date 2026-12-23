import pandas as pd

from agente_estructura import AgenteEstructuraMercado
from backtest import _sin_solape, backtest_estructura, generar_senales
from modelo_probabilidad import construir_target, entrenar_y_predecir


def test_senales_no_mira_el_futuro(precios):
    """Alterar por completo las velas posteriores al corte no debe cambiar ninguna señal anterior al corte."""
    corte = 350
    original = generar_senales(precios, "T")
    alterado = precios.copy()
    alterado.iloc[corte + 1:, :4] = alterado.iloc[corte + 1:, :4] * 3.0     # futuro distinto
    nuevo = generar_senales(alterado, "T")
    antes = lambda d: d[d["i"] < corte].reset_index(drop=True)
    pd.testing.assert_frame_equal(antes(original), antes(nuevo))
    assert len(antes(original)) > 0     # la prueba compara señales reales, no vacíos


def test_senal_con_historial_corto_no_falla(precios):
    r = AgenteEstructuraMercado().analizar_estructura("T", precios.head(10))
    assert r["estado_estructura"] == "DATOS INSUFICIENTES"


def test_modelo_probabilidades_suman_uno(precios):
    m = entrenar_y_predecir(precios)
    assert m["valido"]
    assert abs(m["prob_sube"] + m["prob_baja"] + m["prob_neutro"] - 1) < 1e-6


def test_target_no_usa_filas_sin_futuro(precios):
    y = construir_target(precios["Close"])
    assert y.tail(5).isna().all()


def test_sin_solape_descarta_senales_cercanas():
    assert _sin_solape([1, 2, 3, 10, 11], 5) == [1, 10]


def test_backtest_devuelve_resumen_con_veredicto(precios):
    r = backtest_estructura(precios, "T")
    assert not r.empty and {"n", "t_vs_base", "veredicto"} <= set(r.columns)
    assert r["veredicto"].str.contains("insuficiente|azar|ventaja|peor").all()


def test_canasta_junta_activos_y_exige_repeticion():
    import numpy as np
    import pandas as pd
    import backtest as bt
    rng = np.random.default_rng(11)
    dfs = {}
    for k, tk in enumerate(["A", "B", "C", "D"]):
        n = 700
        idx = pd.bdate_range(end="2026-12-10", periods=n)
        c = 50 * np.exp(np.cumsum(np.random.default_rng(20 + k).normal(0.0003, 0.018, n)))
        dfs[tk] = pd.DataFrame({"Open": c * (1 + rng.normal(0, 0.002, n)), "High": c * 1.012, "Low": c * 0.988,
                                "Close": c, "Volume": rng.integers(1e6, 2e6, n).astype(float)}, index=idx)
    res = bt.backtest_canasta(dfs, costo_bps=5)
    assert not res.empty and {"n", "activos", "activos_con_exceso", "veredicto"} <= set(res.columns)
    todas = res[(res["grupo"] == "TODAS (cualquier señal)") & (res["horizonte"] == 5)].iloc[0]
    # n de la canasta = suma de n de cada activo por separado
    suma = sum(bt.backtest_estructura(d, tk).query("grupo == 'TODAS (cualquier señal)' and horizonte == 5")["n"].sum()
               for tk, d in dfs.items())
    assert todas["n"] == suma and todas["activos"] <= 4
    assert not any(v == "ventaja" and a < bt.META_TICKERS for v, a in zip(res["veredicto"], res["activos_con_exceso"]))
    assert bt.formatear(res).shape[0] == len(res)       # formatear tolera la tabla de canasta
