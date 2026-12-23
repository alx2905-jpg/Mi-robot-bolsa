import numpy as np
import pandas as pd
import pytest

import calculos_opciones as c
from agente_estructura import calcular_tamano_posicion
from selector_opciones import decidir_direccion, seleccionar_top5_contratos


def test_fmt_num_escalas_y_nan():
    assert c.fmt_num(2.5e9) == "$2.50B"
    assert c.fmt_num(float("nan")) == "N/D"
    assert c.fmt_num(None) == "N/D"


def test_griegas_paridad_put_call_con_dividendos():
    S, K, T, sg, r, q = 100, 100, 0.5, 0.3, 0.045, 0.03
    dc = c.calcular_griegas_completas(S, K, T, sg, "call", r, q)["delta"]
    dp = c.calcular_griegas_completas(S, K, T, sg, "put", r, q)["delta"]
    assert dc - dp == pytest.approx(np.exp(-q * T), abs=2e-3)


def test_griegas_sin_dividendo_no_cambian():
    a = c.calcular_griegas_completas(100, 100, 0.25, 0.4, "call")
    b = c.calcular_griegas_completas(100, 100, 0.25, 0.4, "call", 0.045, 0.0)
    assert a == b and a["delta"] == pytest.approx(0.562, abs=1e-3)


def test_griegas_vencimiento_o_vol_cero_devuelven_ceros():
    assert c.calcular_griegas_completas(100, 100, 0, 0.4)["delta"] == 0.0


def test_tamano_posicion_respeta_riesgo_y_exposicion():
    r = calcular_tamano_posicion(5000, 2, 150)
    assert r["riesgo_max_usd"] == 100.0 and r["contratos_sugeridos"] == 1
    assert calcular_tamano_posicion(5000, 2, 2000)["contratos_sugeridos"] == 0   # supera 25% del capital


def test_decidir_direccion():
    assert decidir_direccion(0.5, 0.2)[0] == "CALL"
    assert decidir_direccion(0.2, 0.5)[0] == "PUT"
    assert decidir_direccion(0.4, 0.38)[0] == "ESPERAR"


def test_top5_tolera_nan_en_open_interest_y_volumen():
    """Regresión: yfinance devuelve NaN fuera de horario y antes lanzaba ValueError."""
    calls = pd.DataFrame({
        "strike": [12.0, 13.0, 14.0], "bid": [0.5, 0.4, np.nan], "ask": [0.55, 0.45, np.nan],
        "openInterest": [np.nan, 200, np.nan], "volume": [np.nan, 10, np.nan],
        "impliedVolatility": [0.5, 0.5, np.nan],
    })
    d, _, top = seleccionar_top5_contratos(calls, calls, 12.6, 0.1, 0.5, 0.2, 300)
    assert d == "CALL" and list(top["Strike ($)"]) == [13.0]


def test_resumen_open_interest():
    df = pd.DataFrame({"STRIKE": [90, 100, 110], "CALL_OI": [100, 500, 50], "PUT_OI": [300, 400, 20]})
    r = c.calcular_resumen_institucional_cadena(df, 100.0)
    assert r["muro_call_strike"] == 100.0 and r["total_call_oi"] == 650
    assert c.calcular_resumen_institucional_cadena(pd.DataFrame(), 100.0) == {}
