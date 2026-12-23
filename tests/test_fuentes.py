from datetime import date

import numpy as np
import pandas as pd
import pytest

import analista_multimarco as mm
import fuentes_datos as fd


def _df(n):
    c = np.linspace(10, 20, n)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1.0}, index=pd.bdate_range(end="2026-12-10", periods=n))


def test_usa_yahoo_si_trae_datos_y_alpaca_solo_de_respaldo():
    llamadas = []
    r = fd.descargar_diario("T", yahoo=lambda t, p: _df(200), alpaca=lambda t, d: llamadas.append(t))
    assert len(r) == 200 and not llamadas
    r = fd.descargar_diario("T", yahoo=lambda t, p: _df(5), alpaca=lambda t, d: _df(250))      # Yahoo devuelve casi nada
    assert len(r) == 250


def test_si_yahoo_falla_y_no_hay_respaldo_se_propaga_el_error():
    def roto(t, p):
        raise RuntimeError("caído")
    with pytest.raises(RuntimeError):
        fd.descargar_diario("T", yahoo=roto, alpaca=lambda t, d: None)
    assert len(fd.descargar_diario("T", yahoo=roto, alpaca=lambda t, d: _df(100))) == 100


def test_alpaca_sin_llaves_o_indice_no_hace_nada(monkeypatch):
    monkeypatch.delenv("ALPACA_KEY_ID", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    assert fd._alpaca("NVDA", 100) is None
    monkeypatch.setenv("ALPACA_KEY_ID", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    assert fd._alpaca("^VIX", 100) is None


def test_alpaca_parsea_las_velas(monkeypatch):
    monkeypatch.setenv("ALPACA_KEY_ID", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")

    class R:
        def raise_for_status(self): pass
        def json(self): return {"bars": [{"t": "2026-12-09T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100},
                                         {"t": "2026-12-10T05:00:00Z", "o": 1.5, "h": 2, "l": 1, "c": 1.8, "v": 120}], "next_page_token": None}
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: R())
    df = fd._alpaca("T", 30, date(2026, 12, 11))
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"] and df.index[-1] == pd.Timestamp("2026-12-10")


def test_fila_multimarco_solo_con_entrada_y_plan_valido(tmp_path):
    df = _df(100)
    sint = {"momento": "ENTRADA POSIBLE (compra)", "alineados": 5, "total": 6}
    plan = {"valido": True, "entrada": 100.0, "stop": 96.0, "tp1": 110.0, "rr": 2.5}
    estado: dict = {}
    f = mm.fila_registro("T", df, sint, plan, estado, date(2026, 12, 10))
    assert f and f["evento"] == "MULTIMARCO_ENTRADA" and f["objetivo"] == 110.0 and f["severidad"] == "5/6 marcos"
    assert mm.fila_registro("T", df, sint, plan, estado, date(2026, 12, 11)) is None                    # enfriamiento
    assert mm.fila_registro("T", df, {**sint, "momento": "VIGILAR: x"}, plan, {}, date(2026, 12, 10)) is None
    assert mm.fila_registro("T", df, sint, {**plan, "valido": False}, {}, date(2026, 12, 10)) is None
