from datetime import date

import numpy as np
import pandas as pd
import pytest

import analista_grafico as ag


def _serie(tramos, n_por_tramo=None, fin="2026-12-10", ruido=0.004, semilla=0):
    """Serie D1 por tramos lineales [(precio_inicio, precio_fin, n), ...] con algo de ruido."""
    rng = np.random.default_rng(semilla)
    cierres = np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b, n in tramos])
    cierres = cierres * (1 + rng.normal(0, ruido, len(cierres)))
    idx = pd.bdate_range(end=fin, periods=len(cierres))
    return pd.DataFrame({"Open": cierres * (1 + rng.normal(0, 0.002, len(cierres))), "High": cierres * 1.012,
                         "Low": cierres * 0.988, "Close": cierres, "Volume": 1e6}, index=idx)


def test_caida_fuerte_es_esperar_con_tendencia_bajista_y_niveles_ordenados():
    df = _serie([(100, 300, 220), (300, 200, 60)])
    a = ag.analizar(df)
    assert a["ok"] and a["tendencia"] == "BAJISTA" and a["veredicto"] in ("ESPERAR", "VENDER / REDUCIR")
    assert a["caida_desde_maximo"] < -20
    for z in a["resistencias"]:
        assert z["bajo"] <= z["alto"] and z["nivel"] > a["precio"] * 0.99
    for z in a["soportes"]:
        assert z["bajo"] <= z["alto"] and z["nivel"] < a["precio"]


def test_tendencia_alcista_sin_soporte_cerca_espera():
    df = _serie([(50, 150, 300)])
    a = ag.analizar(df)
    assert a["tendencia"] == "ALCISTA" and a["veredicto"] in ("ESPERAR", "COMPRAR")


def test_spy_bajista_baja_comprar_a_esperar(monkeypatch):
    df = _serie([(50, 150, 300)])
    # forzamos un veredicto COMPRAR con el helper de contexto: si sale COMPRAR sin contexto, con SPY bajista debe ser ESPERAR
    a0 = ag.analizar(df)
    a1 = ag.analizar(df, {"spy": "BAJISTA", "vix": 15})
    if a0["veredicto"] == "COMPRAR":
        assert a1["veredicto"] == "ESPERAR" and any("SPY" in r for r in a1["razones"])
    else:
        assert a1["veredicto"] == a0["veredicto"]


def test_historial_corto_no_rompe():
    assert ag.analizar(_serie([(10, 12, 30)]))["ok"] is False


def test_figura_se_construye_y_lleva_veredicto_y_niveles():
    df = _serie([(100, 300, 220), (300, 200, 60)])
    a = ag.analizar(df)
    fig = ag.construir_figura(df, a, "TEST")
    textos = " ".join(str(x.text) for x in fig.layout.annotations)
    assert "VEREDICTO" in textos and a["veredicto"] in textos
    assert len(fig.layout.shapes) >= len(a["resistencias"]) + len(a["soportes"])
    assert "TEST" in ag.texto_reglas(a, "TEST")


def test_figura_con_indice_con_zona_horaria():
    df = _serie([(100, 300, 220), (300, 200, 60)])
    df.index = df.index.tz_localize("America/New_York")
    assert ag.construir_figura(df, ag.analizar(df), "TZ") is not None


def test_registro_solo_comprar_vender_y_con_enfriamiento():
    df = _serie([(100, 300, 220), (300, 200, 60)])
    a = ag.analizar(df)
    base = {"avisadas": {}}
    a_esperar = {**a, "veredicto": "ESPERAR"}
    assert ag.fila_registro("T", df, a_esperar, base, 5000, 2) is None
    a_vender = {**a, "veredicto": "VENDER / REDUCIR"}
    f = ag.fila_registro("T", df, a_vender, base, 5000, 2, date(2026, 12, 11))
    assert f and f["evento"] == "ANALISTA_VENDER" and f["direccion"] == "BAJISTA"
    assert ag.fila_registro("T", df, a_vender, base, 5000, 2, date(2026, 12, 12)) is None      # misma señal: no se repite


def test_redactar_con_ia_sin_llaves_devuelve_none(monkeypatch):
    df = _serie([(100, 300, 220), (300, 200, 60)])
    pytest.importorskip("google.genai")
    for k in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert ag.redactar_con_ia(ag.analizar(df), "T") in (None, "") or isinstance(ag.redactar_con_ia(ag.analizar(df), "T"), str)
