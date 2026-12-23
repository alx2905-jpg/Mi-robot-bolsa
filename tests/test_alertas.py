from datetime import date

import numpy as np
import pandas as pd
import pytest

import alertas
import registro_validacion as rv


def _est(evento="CHOCH_ALCISTA", alerta="ALCISTA", s=95.0, r=110.0):
    return {"evento_smc": evento, "tipo_alerta": alerta, "severidad": "ALTA", "confluencia": True,
            "soporte_clave": s, "resistencia_clave": r}


def _df(n=60, fin="2026-12-10", precio=100.0, rango=2.0):
    idx = pd.bdate_range(end=fin, periods=n)
    c = np.full(n, precio)
    return pd.DataFrame({"Open": c, "High": c + rango / 2, "Low": c - rango / 2, "Close": c, "Volume": 1e6}, index=idx)


CTX_OK = {"spy": "ALCISTA", "vix": 16.0}


def test_sin_evento_o_neutral_no_hay_candidata():
    assert alertas.evento_candidato({"evento_smc": "NINGUNO", "tipo_alerta": "ALCISTA"}) is None
    assert alertas.evento_candidato({"evento_smc": "BOS_ALCISTA", "tipo_alerta": "NEUTRAL"}) is None
    assert alertas.evento_candidato(_est())["direccion"] == "ALCISTA"


def test_dedupe_entre_corridas_y_enfriamiento(tmp_path):
    df, hoy = _df(), date(2026, 12, 11)
    e = alertas.cargar_estado(tmp_path)
    a = alertas.procesar_ticker("NU", df, _est(), e, CTX_OK, 5000, 2, hoy, lambda t, h: None)
    assert a is not None and a["fila"]["ticker"] == "NU"
    alertas.guardar_estado(e, tmp_path)
    e2 = alertas.cargar_estado(tmp_path)                                  # "otra corrida"
    assert alertas.procesar_ticker("NU", df, _est(), e2, CTX_OK, 5000, 2, hoy, lambda t, h: None) is None
    # misma señal con otra fecha de vela pero dentro del enfriamiento -> tampoco
    df2 = _df(fin="2026-12-11")
    assert alertas.procesar_ticker("NU", df2, _est(), e2, CTX_OK, 5000, 2, date(2026, 12, 12), lambda t, h: None) is None
    # pasado el enfriamiento sí avisa; otra dirección o ticker, también
    df3 = _df(fin="2026-12-21")
    assert alertas.procesar_ticker("NU", df3, _est(), e2, CTX_OK, 5000, 2, date(2026, 12, 22), lambda t, h: None) is not None
    assert alertas.procesar_ticker("DIS", df, _est(), e2, CTX_OK, 5000, 2, hoy, lambda t, h: None) is not None


def test_poda_olvida_avisos_viejos():
    e = {"avisadas": {"A|X|ALCISTA|2026-01-01": {"fecha_aviso": "2026-01-02"},
                      "B|X|ALCISTA|2026-12-01": {"fecha_aviso": "2026-12-02"}}}
    out = alertas.podar_estado(e, date(2026, 12, 10))
    assert list(out["avisadas"]) == ["B|X|ALCISTA|2026-12-01"]


def test_estado_corrupto_no_rompe(tmp_path):
    (tmp_path / alertas.ARCHIVO_ESTADO).write_text("{no es json", encoding="utf-8")
    assert alertas.cargar_estado(tmp_path) == {"avisadas": {}}


def test_plan_largo_matematica():
    df = _df()                                    # ATR = 2, cierre 100
    p = alertas.plan_operacion(df, "ALCISTA", soporte=97.0, resistencia=110.0, capital=10000, riesgo_pct=2)
    assert p["entrada"] == 100.0 and p["atr"] == pytest.approx(2.0)
    assert p["stop"] == pytest.approx(96.5)       # 97 - 0.25*2
    assert p["objetivo"] == 110.0 and p["rr"] == pytest.approx(10 / 3.5, abs=0.01)
    assert p["acciones"] == 57                    # 200 USD de riesgo / 3.5
    assert p["riesgo_usd"] <= 200 and p["valido"]


def test_plan_corto_y_stop_lejano_usa_atr():
    df = _df()
    p = alertas.plan_operacion(df, "BAJISTA", soporte=90.0, resistencia=130.0, capital=10000, riesgo_pct=2)
    assert p["stop"] == pytest.approx(103.0)      # resistencia a 30 = más de 3 ATR -> 1.5 ATR
    assert p["objetivo"] == 90.0 and p["rr"] == pytest.approx(10 / 3, abs=0.01)     # el nivel opuesto da > 2R: se usa
    p2 = alertas.plan_operacion(df, "BAJISTA", soporte=98.0, resistencia=130.0, capital=10000, riesgo_pct=2)
    assert p2["objetivo"] == pytest.approx(94.0) and p2["rr"] == pytest.approx(2.0)   # nivel cercano: cae a 2R


def test_plan_invalido_si_capital_no_alcanza():
    p = alertas.plan_operacion(_df(precio=900.0), "ALCISTA", 880.0, 950.0, capital=500, riesgo_pct=1)
    assert not p["valido"] and p["acciones"] == 0


def test_veredicto_exige_contexto():
    plan = {"valido": True}
    assert alertas.evaluar_veredicto("ALCISTA", plan, CTX_OK, None)[0] == alertas.VEREDICTO_OK
    assert alertas.evaluar_veredicto("ALCISTA", plan, {"spy": "BAJISTA", "vix": 15}, None)[0] == "SOLO INFORMATIVA"
    assert alertas.evaluar_veredicto("ALCISTA", plan, {"spy": "ALCISTA", "vix": 35}, None)[0] == "SOLO INFORMATIVA"
    assert alertas.evaluar_veredicto("ALCISTA", plan, CTX_OK, 3)[0] == "SOLO INFORMATIVA"
    assert alertas.evaluar_veredicto("ALCISTA", plan, {"spy": "N/D", "vix": None}, None)[0] == "SOLO INFORMATIVA"
    assert alertas.evaluar_veredicto("ALCISTA", {"valido": False, "motivo": "x"}, CTX_OK, None)[0] == "SOLO INFORMATIVA"


def test_mensaje_corto_y_sin_ordenes():
    a = alertas.procesar_ticker("NU", _df(), _est(), {"avisadas": {}}, CTX_OK, 5000, 2, date(2026, 12, 11), lambda t, h: 20)
    m = a["mensaje"]
    assert len(m) < 600 and "NU" in m and "stop" in m and "earnings en 20d" in m
    assert "COMPRAR" not in m.upper().replace("COMPRA)", "")
    assert "NO es una recomendación" in alertas.pie_evidencia(None) and "sin ventaja" in alertas.pie_evidencia(None)


def test_tendencia_spy():
    up = pd.DataFrame({"Close": np.linspace(100, 160, 80)})
    assert alertas.tendencia_spy(up) == "ALCISTA"
    assert alertas.tendencia_spy(up.iloc[::-1].reset_index(drop=True)) == "BAJISTA"
    assert alertas.tendencia_spy(None) == "N/D"


# ----------------------------------------------------- registro de validación
def _hist(cierres, opens=None, altos=None, bajos=None, fin="2026-12-30"):
    n = len(cierres)
    idx = pd.bdate_range(end=fin, periods=n)
    c = np.array(cierres, float)
    return pd.DataFrame({"Open": c if opens is None else opens, "High": c + 0.5 if altos is None else altos,
                         "Low": c - 0.5 if bajos is None else bajos, "Close": c}, index=idx), idx


def _fila(idx, pos, direccion="ALCISTA", stop=98.0, obj=104.0, ticker="NU"):
    return {"id": f"{ticker}|E|{direccion}|{idx[pos].date()}", "fecha_alerta": "x", "fecha_senal": idx[pos].date().isoformat(),
            "ticker": ticker, "evento": "E", "direccion": direccion, "severidad": "ALTA", "confluencia": True,
            "plan_valido": True, "veredicto": "CANDIDATA A REVISAR", "precio_ref": 100.0, "entrada": 100.0,
            "stop": stop, "objetivo": obj}


def test_registro_idempotente_y_resultado(tmp_path):
    cierres = [100] * 30 + [100, 101, 102, 103, 104, 105, 106, 107]
    h, idx = _hist(cierres)
    f = _fila(idx, 30)
    assert rv.registrar(f, tmp_path) and not rv.registrar(f, tmp_path)
    assert len(rv.cargar(tmp_path)) == 1
    assert rv.actualizar(lambda t: h, tmp_path, costo_bps=0) > 0
    r = rv.cargar(tmp_path).iloc[0]
    # entrada = Open de idx[31] = 101; Close[s+1]=101, Close[s+3]=103, Close[s+5]=105
    assert r["estado"] == "cerrada"
    assert r["ret_1d"] == pytest.approx(0.0, abs=1e-6)
    assert r["ret_3d"] == pytest.approx((103 / 101 - 1) * 100, abs=1e-3)
    assert r["ret_5d"] == pytest.approx((105 / 101 - 1) * 100, abs=1e-3)
    assert rv.actualizar(lambda t: h, tmp_path, costo_bps=0) == 0       # segunda vez: sin cambios


def test_alerta_reciente_queda_abierta(tmp_path):
    h, idx = _hist([100] * 40)
    rv.registrar(_fila(idx, 38), tmp_path)
    rv.actualizar(lambda t: h, tmp_path)
    assert rv.cargar(tmp_path).iloc[0]["estado"] == "abierta"


def test_bajista_gana_si_cae_y_costo_resta(tmp_path):
    cierres = [100] * 30 + [100, 99, 98, 97, 96, 95, 94]
    h, idx = _hist(cierres)
    rv.registrar(_fila(idx, 30, "BAJISTA", stop=102.0, obj=94.0), tmp_path)
    rv.actualizar(lambda t: h, tmp_path, costo_bps=10)
    r = rv.cargar(tmp_path).iloc[0]
    assert r["ret_5d"] == pytest.approx(-(95 / 99 - 1) * 100 - 0.10, abs=1e-3) and r["resultado"] == "ganadora"


def test_r_multiple_stop_gana_si_toca_ambos():
    cierres = [100] * 8
    h, idx = _hist(cierres, altos=[100] * 3 + [110] * 5, bajos=[100] * 3 + [90] * 5)
    r = rv._simular_r(h.iloc[3:8], "ALCISTA", 100.0, 98.0, 104.0, 100.0)
    assert r == pytest.approx(-1.0)                      # stop y objetivo el mismo día -> stop
    gap = h.iloc[3:8].copy(); gap.iloc[0, gap.columns.get_loc("Open")] = 95.0
    assert rv._simular_r(gap, "ALCISTA", 100.0, 98.0, 104.0, 100.0) == pytest.approx(-2.5)   # gap bajo el stop
    sube = h.iloc[3:8].copy(); sube["High"] = [105.0] * 5; sube["Low"] = [99.0] * 5
    assert rv._simular_r(sube, "ALCISTA", 100.0, 98.0, 104.0, 100.0) == pytest.approx(2.0)


def test_resumen_honesto_con_pocos_datos(tmp_path):
    cierres = [100] * 30 + [100, 101, 102, 103, 104, 105, 106, 107]
    h, idx = _hist(cierres)
    rv.registrar(_fila(idx, 30), tmp_path)
    rv.actualizar(lambda t: h, tmp_path)
    res = rv.resumen(directorio=tmp_path)
    assert res["n"] == 1 and res["veredicto"] == "insuficiente (n<30)" and res["abiertas"] == 0
    assert rv.resumen(pd.DataFrame(columns=rv.COLUMNAS))["n"] == 0


def test_resumen_detecta_ventaja_con_muestra_grande():
    rng = np.random.default_rng(3)
    n = 80
    df = pd.DataFrame({"estado": ["cerrada"] * n, "ret_5d": rng.normal(2.0, 1.0, n), "direccion": ["ALCISTA"] * n,
                       "deriva_5d": [0.2] * n, "r_multiple": rng.normal(0.5, 1, n), "evento": ["BOS_ALCISTA"] * n,
                       "veredicto": ["CANDIDATA A REVISAR"] * n})
    assert rv.resumen(df)["veredicto"] == "ventaja"
    df["ret_5d"] = rng.normal(0.2, 3.0, n)
    assert rv.resumen(df)["veredicto"] == "no distinguible de azar"
