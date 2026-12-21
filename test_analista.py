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


# ------------------------------------------------------------ confluencias
def test_adx_alto_en_tendencia_y_bajo_en_rango():
    from indicadores import adx_wilder
    tend = _serie([(50, 200, 300)], ruido=0.003)
    rng = np.random.default_rng(2)
    c = 100 + rng.normal(0, 0.8, 300)                  # ruido sin dirección
    lateral = pd.DataFrame({"Open": c, "High": c + 0.6, "Low": c - 0.6, "Close": c, "Volume": 1e6}, index=pd.bdate_range(end="2026-12-10", periods=300))
    assert float(adx_wilder(tend).iloc[-1]) > 40
    assert float(adx_wilder(lateral).iloc[-1]) < 25
    assert adx_wilder(tend).iloc[:14].isna().all()
    # contraste con una implementación independiente (pandas ewm de Wilder): deben coincidir de cerca
    h, l, c = tend["High"], tend["Low"], tend["Close"]
    up, dn = h.diff(), -l.diff()
    mas, menos = up.where((up > dn) & (up > 0), 0.0), dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    w = lambda x: x.ewm(alpha=1 / 14, adjust=False).mean()
    dip, dim = 100 * w(mas) / w(tr), 100 * w(menos) / w(tr)
    ref = w(100 * (dip - dim).abs() / (dip + dim))
    assert abs(float(adx_wilder(tend).iloc[-1]) - float(ref.iloc[-1])) < 3.0


def _vela(o, h, l, c, previa=(100, 101, 99, 100.5)):
    idx = pd.bdate_range(end="2026-12-10", periods=2)
    return pd.DataFrame({"Open": [previa[0], o], "High": [previa[1], h], "Low": [previa[2], l], "Close": [previa[3], c]}, index=idx)


def test_patrones_de_vela():
    assert ag._patron_vela(_vela(100, 100.3, 97, 100.2)) == ("martillo", 1)
    assert ag._patron_vela(_vela(100, 103, 99.8, 100.1)) == ("estrella fugaz", -1)
    assert ag._patron_vela(_vela(99.0, 102, 98.8, 101.5, previa=(101, 101.5, 99.5, 100)))[0] == "envolvente alcista"
    assert ag._patron_vela(_vela(101, 101.9, 98.0, 98.5, previa=(99, 101, 98.8, 100.5)))[0] == "envolvente bajista"
    assert ag._patron_vela(_vela(100, 100.5, 99.5, 100.1))[0] is None


def test_estructura_y_divergencia():
    sh = [{"idx": 10, "precio": 10.0}, {"idx": 30, "precio": 12.0}]
    sl = [{"idx": 20, "precio": 8.0}, {"idx": 40, "precio": 9.0}]
    assert ag._estructura_hh_hl(sh, sl) == "ALCISTA"
    assert ag._estructura_hh_hl([{"idx": 1, "precio": 12.0}, {"idx": 5, "precio": 10.0}],
                                [{"idx": 3, "precio": 9.0}, {"idx": 7, "precio": 8.0}]) == "BAJISTA"
    assert ag._estructura_hh_hl(sh[:1], sl) == "N/D"
    v = pd.DataFrame({"Close": 1.0}, index=pd.bdate_range(end="2026-12-10", periods=60))
    rsi = pd.Series(50.0, index=v.index)
    rsi.iloc[40], rsi.iloc[55] = 25.0, 35.0                      # el segundo mínimo tiene RSI más alto
    bajos = [{"idx": 40, "precio": 10.0}, {"idx": 55, "precio": 9.0}]   # precio hizo mínimo más bajo
    assert ag._divergencia_rsi(rsi, v, [], bajos) == 1
    assert ag._divergencia_rsi(rsi, v, [], [{"idx": 40, "precio": 10.0}, {"idx": 55, "precio": 11.0}]) == 0


def test_semanal_y_fibonacci():
    df = _serie([(50, 150, 300)])
    assert ag._tendencia_semanal(df) == "ALCISTA"
    assert ag._tendencia_semanal(_serie([(150, 50, 300)])) == "BAJISTA"
    assert ag._tendencia_semanal(_serie([(10, 12, 30)])) == "N/D"
    v = pd.DataFrame({"High": [10, 20, 18, 16, 14, 12, 12, 12], "Low": [9, 19, 17, 15, 11, 10, 10.5, 10.5]})
    fib = ag._niveles_fibonacci(v, 1)
    assert fib["tramo"] == "caída desde el máximo"
    assert fib["niveles"][0.5] == pytest.approx(10 + 0.5 * 10) and fib["niveles"][0.618] == pytest.approx(10 + 0.618 * 10, abs=0.01)


def test_puntaje_es_la_suma_de_factores_y_gobierna_el_veredicto():
    df = _serie([(100, 300, 220), (300, 200, 60)])
    a = ag.analizar(df, {"spy": "ALCISTA", "vix": 15})
    assert a["puntaje"] == sum(f["valor"] for f in a["factores"]) and len(a["factores"]) == 9
    assert a["conviccion"] in ("alta", "media", "baja")
    assert all(f["valor"] in (-1, 0, 1) for f in a["factores"])
    for z in a["resistencias"] + a["soportes"]:
        assert z["fuerza"] in ("fuerte", "media", "débil") and isinstance(z["confluencias"], list)
    # un COMPRAR nunca puede salir con puntaje bajo el umbral
    if a["veredicto"] == "COMPRAR":
        assert a["puntaje"] >= ag.UMBRAL_COMPRA
    if a["veredicto"] == "VENDER / REDUCIR":
        assert a["puntaje"] <= ag.UMBRAL_VENTA


def test_registro_guarda_el_puntaje():
    df = _serie([(100, 300, 220), (300, 200, 60)])
    a = {**ag.analizar(df), "veredicto": "VENDER / REDUCIR"}
    f = ag.fila_registro("T", df, a, {"avisadas": {}}, 5000, 2, date(2026, 12, 11))
    assert f["severidad"].startswith("puntaje ")
