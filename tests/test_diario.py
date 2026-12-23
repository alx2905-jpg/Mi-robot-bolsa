from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import diario as dj


def _hist(cierres, lows=None, highs=None, inicio="2026-12-14"):
    idx = pd.bdate_range(inicio, periods=len(cierres))
    c = np.array(cierres, float)
    return pd.DataFrame({"Open": c, "High": highs if highs is not None else c + 0.5, "Low": lows if lows is not None else c - 0.5,
                         "Close": c, "Volume": 1.0}, index=idx)


def _abrir(df=None, **kw):
    base = dict(ticker="nvda", tipo="ACCION", cantidad=10, entrada=100.0, stop=95.0, tp1=110.0, motivo="rebote en soporte",
                veredicto_sistema="COMPRAR", ahora=datetime(2026, 12, 14, 10, 0))
    base.update(kw)
    f = dj.nueva_operacion(**base)
    return dj.agregar(df if df is not None else pd.DataFrame(columns=dj.COLUMNAS), f), f["id"]


def test_validaciones():
    with pytest.raises(ValueError):
        dj.nueva_operacion("X", "ACCION", 1, 100, 105, 110, "m")          # stop sobre la entrada en una compra
    with pytest.raises(ValueError):
        dj.nueva_operacion("X", "BONO", 1, 100, 95, 110, "m")
    with pytest.raises(ValueError):
        dj.nueva_operacion("X", "ACCION", 0, 100, 95, 110, "m")


def test_cierre_accion_en_r_y_usd():
    df, id_ = _abrir()
    df = dj.cerrar(df, id_, 110.0, "salí en TP1", datetime(2026, 12, 18, 12, 0))
    f = df.iloc[0]
    assert f["estado"] == "CERRADA" and f["resultado_usd"] == 100.0 and f["resultado_r"] == 2.0 and f["segun_sistema"] == "SI"
    df2, id2 = _abrir(df, veredicto_sistema="ESPERAR")
    df2 = dj.cerrar(df2, id2, 95.0)
    assert df2.iloc[1]["resultado_r"] == -1.0 and df2.iloc[1]["segun_sistema"] == "NO"
    r = dj.resumen(df2)
    assert r["total"]["n"] == 2 and r["SI"]["r_medio"] == 2.0 and r["NO"]["r_medio"] == -1.0 and not r["suficiente"]
    with pytest.raises(KeyError):
        dj.cerrar(df2, id_, 100)                                                                           # ya estaba cerrada


def test_opciones_resultado_sobre_la_prima():
    df, id_ = _abrir(tipo="CALL", cantidad=2, entrada=3.0, stop=95.0, tp1=110.0)
    df = dj.cerrar(df, id_, 4.5)
    assert df.iloc[0]["resultado_usd"] == 300.0 and df.iloc[0]["resultado_r"] == 0.5                        # (4.5-3)*100*2 / (3*100*2)
    df, id_ = _abrir(tipo="PUT", cantidad=1, entrada=2.0, stop=105.0, tp1=90.0)
    assert dj.cerrar(df, id_, 0.0).iloc[0]["resultado_r"] == -1.0                                           # prima perdida completa


def test_persistencia_local(tmp_path):
    df, _ = _abrir()
    dj.guardar(df, tmp_path)
    assert dj.cargar(tmp_path).iloc[0]["ticker"] == "NVDA"
    assert dj.cargar(tmp_path / "no_existe").empty


def test_revisar_posiciones_avisa_una_sola_vez():
    df, _ = _abrir()
    # el precio nunca toca el stop 95 ni el TP 110 -> sin mensajes
    df1, m = dj.revisar_posiciones(df, lambda t: _hist([100, 101, 102]))
    assert m == []
    # toca el objetivo
    df2, m = dj.revisar_posiciones(df, lambda t: _hist([100, 105, 111], highs=[101, 106, 112]))
    assert len(m) == 1 and "objetivo 1" in m[0] and df2.iloc[0]["aviso"] == "TP1"
    assert dj.revisar_posiciones(df2, lambda t: _hist([100, 105, 111], highs=[101, 106, 112]))[1] == []     # no repite
    # toca el stop
    df3, m = dj.revisar_posiciones(df, lambda t: _hist([100, 97, 94], lows=[99, 96, 93.5]))
    assert len(m) == 1 and "STOP" in m[0]
    # PUT: el stop está arriba
    dfp, _ = _abrir(tipo="PUT", entrada=2.0, stop=105.0, tp1=90.0)
    assert "STOP" in dj.revisar_posiciones(dfp, lambda t: _hist([100, 104, 106], highs=[101, 105, 107]))[1][0]
    # un fallo de descarga no rompe nada
    def roto(t):
        raise RuntimeError("x")
    assert dj.revisar_posiciones(df, roto)[1] == []


def test_ignora_velas_anteriores_a_la_apertura():
    df, _ = _abrir(ahora=datetime(2026, 12, 16, 10, 0))
    h = _hist([100, 90, 100, 101], lows=[99, 80, 99, 100])           # el desplome fue ANTES de abrir la operación
    assert dj.revisar_posiciones(df, lambda t: h)[1] == []
