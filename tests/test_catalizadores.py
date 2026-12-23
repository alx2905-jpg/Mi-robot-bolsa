from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

import analista_grafico as ag
import catalizadores as cz
from test_metodologia import _serie


def test_clasificacion_por_reglas():
    assert cz.clasificar_titular("Acme cuts guidance after weak quarter")["signo"] == -1
    assert cz.clasificar_titular("Acme cuts guidance after weak quarter")["impacto"] >= 8
    assert cz.clasificar_titular("SEC charges Acme over accounting fraud")["impacto"] >= 8
    assert cz.clasificar_titular("Acme raises guidance, beats estimates")["signo"] == 1
    assert cz.clasificar_titular("Acme to present at conference")["impacto"] == 0
    assert cz.clasificar_titular("Form 8-K filed", "SEC (EDGAR)")["tema"] == "evento"
    assert cz.clasificar_titular("Nu Holdings recorta guía y enfrenta demanda colectiva")["signo"] == -1


def test_nuevas_se_avisan_una_vez_y_la_primera_vez_es_silenciosa():
    estado: dict = {}
    d = [{"titulo": "Acme files for bankruptcy", "fuente": "Reuters"}, {"titulo": "Acme at conference", "fuente": "X"}]
    r0 = cz.evaluar("ACM", d, estado, hoy=date(2026, 12, 20))
    assert r0["nuevas"] == [] and estado["ACM"]                                     # anotó, no avisó (evita inundar con viejas)
    d2 = d + [{"titulo": "Acme cuts guidance sharply", "fuente": "CNBC"}]
    r1 = cz.evaluar("ACM", d2, estado, hoy=date(2026, 12, 21))
    assert len(r1["nuevas"]) == 1 and r1["sentimiento"] == "BAJISTA" and r1["impacto"] >= 8
    assert cz.evaluar("ACM", d2, estado, hoy=date(2026, 12, 22))["nuevas"] == []     # ya vista


def test_combina_con_la_ia_y_toma_lo_mas_severo():
    r = cz.evaluar("ACM", [], {"ACM": {"x": "2026-12-20"}}, {"sentimiento_general": "BAJISTA", "puntaje_impacto": 8})
    assert r["sentimiento"] == "BAJISTA" and r["impacto"] == 8 and r["origen"] == "IA"
    assert cz.evaluar("ACM", [], {"ACM": {"x": "2026-12-20"}}, {"sentimiento_general": "NEUTRAL", "puntaje_impacto": 9})["impacto"] == 0
    assert cz.evaluar("ACM", [], {"ACM": {"x": "2026-12-20"}}, {"sentimiento_general": "ALCISTA", "puntaje_impacto": "x"})["impacto"] == 0
    assert cz.para_analista({"impacto": 0}) is None


def test_estado_se_poda_y_persiste(tmp_path):
    cz.guardar_estado({"A": {"viejo": "2026-11-01", "nuevo": "2026-12-20"}, "B": {"v": "2026-10-01"}}, tmp_path, date(2026, 12, 22))
    e = cz.cargar_estado(tmp_path)
    assert e == {"A": {"nuevo": "2026-12-20"}}


def _comprar(monkeypatch):
    monkeypatch.setattr(ag, "_patron_vela", lambda d: ("Martillo", 1))
    return _serie(400, seed=42, drift=0.0004)


def test_noticia_bajista_fuerte_baja_comprar_a_esperar(monkeypatch):
    df = _comprar(monkeypatch)
    ctx = {"spy": "ALCISTA", "vix": 15}
    assert ag.analizar(df, ctx)["veredicto"] == "COMPRAR"
    fuerte = {**ctx, "noticia": {"sentimiento": "BAJISTA", "impacto": 8, "titular": "Acme cuts guidance", "origen": "reglas"}}
    a = ag.analizar(df, fuerte)
    assert a["veredicto"] == "ESPERAR" and any("noticia bajista" in r for r in a["razones"])
    debil = {**ctx, "noticia": {"sentimiento": "BAJISTA", "impacto": 5, "titular": "", "origen": "reglas"}}
    assert ag.analizar(df, debil)["veredicto"] == "COMPRAR"                       # bajo el umbral no filtra
    alcista = {**ctx, "noticia": {"sentimiento": "ALCISTA", "impacto": 9, "titular": "", "origen": "reglas"}}
    assert ag.analizar(df, alcista)["veredicto"] == "COMPRAR"                     # una noticia positiva no cambia nada
    a = ag.analizar(df, {**ctx, "dias_earnings": 3})
    assert a["veredicto"] == "ESPERAR" and any("resultados" in r for r in a["razones"])
    assert ag.analizar(df, {**ctx, "dias_earnings": 30})["veredicto"] == "COMPRAR"


def test_lectura_tecnica_y_mensaje():
    an = ag.analizar(_serie(400, seed=3), {"spy": "ALCISTA", "vix": 15})
    neg = {"ticker": "T", "signo": -1, "impacto": 8, "origen": "reglas", "sentimiento": "BAJISTA",
           "nuevas": [{"titulo": "Acme cuts guidance", "fuente": "CNBC", "signo": -1, "impacto": 8}]}
    txt = cz.formatear(neg, an, dias_earn=3)
    assert "NOTICIA T" in txt and "BAJISTA" in txt and "IV crush" in txt
    assert "Sin análisis" in cz.lectura_tecnica(neg, None)
    pos = {**neg, "signo": 1, "sentimiento": "ALCISTA"}
    assert cz.lectura_tecnica(pos, an)                                           # siempre da una lectura


def _hist(cierres, inicio="2026-12-15"):
    c = np.array(cierres, float)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1.0}, index=pd.bdate_range(inicio, periods=len(c)))


def test_registro_hacia_adelante(tmp_path):
    cat = {"ticker": "ACM", "nuevas": [{"titulo": "Acme cuts guidance", "fuente": "CNBC", "signo": -1, "impacto": 8},
                                        {"titulo": "Evento sin sesgo", "fuente": "SEC (EDGAR)", "signo": 0, "impacto": 5}]}
    assert cz.registrar(cat, 100.0, datetime(2026, 12, 15, 10), tmp_path) == 1          # el sin sesgo no se mide
    assert cz.registrar(cat, 100.0, datetime(2026, 12, 15, 11), tmp_path) == 0          # idempotente
    # cierres desde el 16/12: +1d = 98, +5d = 90
    assert cz.actualizar_registro(lambda t: _hist([100, 98, 97, 95, 93, 90, 90], "2026-12-15"), tmp_path) == 2
    df = cz.cargar_registro(tmp_path)
    assert df.iloc[0]["ret_1d"] == -2.0 and df.iloc[0]["ret_5d"] == -10.0
    r = cz.resumen(df=df)
    assert r["bajistas"]["n"] == 1 and r["bajistas"]["ret_5d"] == -10.0 and not r["suficiente"]


def test_selector_respeta_la_direccion_forzada():
    import selector_opciones as so
    k = np.arange(8.0, 18.0)
    mk = lambda: pd.DataFrame({"strike": k, "bid": 0.5, "ask": 0.6, "lastPrice": 0.55, "volume": 50.0, "openInterest": 500.0,
                               "impliedVolatility": 0.45})
    d, _, df = so.seleccionar_top5_contratos(mk(), mk(), 12.6, 0.1, 0.30, 0.55, 500, direccion_forzada="CALL")
    assert d == "CALL"
    d, _, df = so.seleccionar_top5_contratos(mk(), mk(), 12.6, 0.1, 0.30, 0.55, 500, direccion_forzada="ESPERAR")
    assert d == "ESPERAR" and df.empty
    assert so.seleccionar_top5_contratos(mk(), mk(), 12.6, 0.1, 0.30, 0.55, 500)[0] == "PUT"     # sin forzar: decide el modelo
