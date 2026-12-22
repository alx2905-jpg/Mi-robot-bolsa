import numpy as np
import pandas as pd
import pytest

import analista_grafico as ag
import analista_multimarco as mm

NY = "America/New_York"


def _intradia(dias=12, paso="15min", precio=100.0, semilla=0, tendencia=0.0005):
    """Velas intradía dentro de la sesión (9:30–16:00 NY), solo días hábiles."""
    rng = np.random.default_rng(semilla)
    idx = []
    for dia in pd.bdate_range(end="2026-12-18", periods=dias):
        idx += list(pd.date_range(dia + pd.Timedelta(hours=9, minutes=30), dia + pd.Timedelta(hours=15, minutes=59), freq=paso))
    idx = pd.DatetimeIndex(idx).tz_localize(NY)
    c = precio * np.exp(np.cumsum(rng.normal(tendencia / 10, 0.002, len(idx))))
    return pd.DataFrame({"Open": c * (1 + rng.normal(0, 0.0005, len(c))), "High": c * 1.002, "Low": c * 0.998, "Close": c,
                         "Volume": rng.integers(1e4, 5e4, len(c)).astype(float)}, index=idx)


def test_a_4h_agrega_bien():
    h = _intradia(dias=5, paso="60min")
    q = mm.a_4h(h)
    assert len(q) == 10                                     # 2 velas de 4h por sesión (9:30 y 13:30)
    assert {t.strftime("%H:%M") for t in q.index} == {"09:30", "13:30"}
    primer = h[h.index.date == h.index[0].date()]
    v = q.iloc[0]
    assert v["Open"] == primer["Open"].iloc[0] and v["High"] == primer["High"].iloc[:4].max()
    assert v["Low"] == primer["Low"].iloc[:4].min() and v["Close"] == primer["Close"].iloc[3]
    assert v["Volume"] == pytest.approx(primer["Volume"].iloc[:4].sum())


def test_recortar_vela_en_formacion():
    h = _intradia(dias=3, paso="15min")
    ultima = h.index[-1]                                    # 15:45 del último día (cierra a las 16:00)
    en_curso = ultima + pd.Timedelta(minutes=5)
    assert len(mm.recortar_formacion(h, "15m", en_curso)) == len(h) - 1
    assert len(mm.recortar_formacion(h, "15m", ultima + pd.Timedelta(minutes=20))) == len(h)   # ya cerró
    h1 = _intradia(dias=3, paso="60min")
    assert len(mm.recortar_formacion(h1, "1h", h1.index[-1] + pd.Timedelta(minutes=40))) == len(h1)   # 15:30 + 1h pasa de las 16:00
    mensual = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0},
                           index=pd.to_datetime(["2026-10-01", "2026-11-01", "2026-12-01"]))
    assert len(mm.recortar_formacion(mensual, "1mo", pd.Timestamp("2026-12-18", tz=NY))) == 2
    assert len(mm.recortar_formacion(mensual, "1mo", pd.Timestamp("2027-01-05", tz=NY))) == 3


def test_barras_futuras_saltan_noches_y_fines_de_semana():
    viernes = pd.Timestamp("2026-12-18 15:45")
    f = ag._barras_futuras(viernes, "15m", 3)
    assert f[0] == pd.Timestamp("2026-12-21 09:30") and f[1] == pd.Timestamp("2026-12-21 09:45")
    f4 = ag._barras_futuras(pd.Timestamp("2026-12-17 09:30"), "4h", 3)
    assert [t.strftime("%d %H:%M") for t in f4] == ["17 13:30", "18 09:30", "18 13:30"]
    assert ag._barras_futuras(pd.Timestamp("2026-12-18"), "1d", 2)[0] == pd.Timestamp("2026-12-21")


@pytest.mark.parametrize("marco,paso", [("15m", "15min"), ("1h", "60min")])
def test_analisis_y_figura_intradia(marco, paso):
    df = _intradia(dias=30, paso=paso)
    a = ag.analizar(df, None, marco=marco)
    assert a["ok"] and a["marco"] == marco and a["semanal"] == "N/D"
    fig = ag.construir_figura(df, a, "T", marco=marco)
    assert fig.layout.xaxis.rangebreaks or fig.layout.xaxis2.rangebreaks
    assert ag.NOMBRE_MARCO[marco] in " ".join(str(x.text) for x in fig.layout.annotations)


def _fake(tend, punt, cerca_sop=False, vela=0, precio=100.0, sop=((97.0, 98.0),), res_=((106.0, 107.0),), **extra):
    return {"a": {"tendencia": tend, "puntaje": punt, "cerca_soporte": cerca_sop, "cerca_resistencia": False, "vela_signo": vela,
                  "vela_low": 99.0, "precio": precio, "atr": 1.0, "divergencia": 0, "demanda": [], "oferta": [], "retest": None,
                  "squeeze": False, "redondos": {}, "vol_rel": 1.0, "marco": "x", **extra,
                  "soportes": [{"bajo": b, "alto": a} for b, a in sop], "resistencias": [{"bajo": b, "alto": a} for b, a in res_]}}


def test_sintesis_de_arriba_hacia_abajo():
    base = {"1mo": _fake("ALCISTA", 3), "1d": _fake("ALCISTA", 4), "4h": _fake("MIXTA", 1, cerca_sop=True),
            "1h": _fake("ALCISTA", 3, cerca_sop=True, vela=1), "15m": _fake("ALCISTA", 2, cerca_sop=True, vela=1)}
    s = mm.sintetizar(base)
    assert s["sesgo"] == "ALCISTA" and s["momento"] == "ENTRADA POSIBLE (compra)" and s["alineados"] == 5
    sin_gatillo = {**base, "1h": _fake("MIXTA", 0), "15m": _fake("MIXTA", 0)}
    assert mm.sintetizar(sin_gatillo)["momento"].startswith("VIGILAR")
    sin_setup = {**base, "4h": _fake("MIXTA", 0, cerca_sop=False)}
    assert mm.sintetizar(sin_setup)["momento"].startswith("ESPERAR: sesgo alcista")
    bajista = {**base, "1d": _fake("BAJISTA", -4), "1mo": _fake("BAJISTA", -3)}
    assert mm.sintetizar(bajista)["momento"].startswith("NO COMPRAR")
    mixto = {**base, "1d": _fake("ALCISTA", 2), "1mo": _fake("BAJISTA", -2)}
    assert mm.sintetizar(mixto)["sesgo"] == "NEUTRAL"
    assert mm.sintetizar({"1mo": {"error": "x"}})["momento"].startswith("SIN DATOS")
    assert mm.sintetizar({**base, "1mo": {"error": "sin datos"}})["sesgo"] == "ALCISTA"          # un marco caído no rompe la síntesis


def test_plan_de_entrada_matematica():
    res = {"1mo": _fake("ALCISTA", 3), "1d": _fake("ALCISTA", 4, res_=((110.0, 111.0),)), "4h": _fake("MIXTA", 1, True, res_=((106.0, 107.0),)),
           "1h": _fake("ALCISTA", 3, cerca_sop=True, vela=1), "15m": _fake("ALCISTA", 2, cerca_sop=True, vela=1)}
    s = mm.sintetizar(res)
    p = mm.plan_entrada(res, s, capital=10000, riesgo_pct=2)
    assert p["entrada"] == 100.0 and p["stop"] == pytest.approx(96.75)           # soporte 97 - 0.25*ATR
    assert p["objetivo"] == p["tp1"] == 106.0 and p["tp2"] == 110.0 and p["rr"] == pytest.approx(6 / 3.25, abs=0.01)
    assert p["acciones"] == int(200 // 3.25) and p["riesgo_usd"] <= 200 and not p["valido"]    # R:R 1.85 < 2
    res["4h"] = _fake("MIXTA", 1, True, res_=((110.0, 111.0),))
    assert mm.plan_entrada(res, mm.sintetizar(res), 10000, 2)["valido"]
    assert mm.plan_entrada({**res, "1d": _fake("BAJISTA", -4), "1mo": _fake("BAJISTA", -3)}, mm.sintetizar({**res, "1d": _fake("BAJISTA", -4), "1mo": _fake("BAJISTA", -3)}), 10000, 2) is None


def test_analizar_marcos_tolera_fallos_de_descarga():
    rng = np.random.default_rng(1)
    c = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, 400)))
    diario = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6},
                          index=pd.bdate_range(end="2026-12-10", periods=400))
    intra = _intradia(dias=30, paso="15min")

    def descargar(t, m):
        if m == "1mo":
            raise RuntimeError("Yahoo caído")
        return intra if m == "15m" else mm.a_4h(_intradia(dias=60, paso="60min")) if m == "4h" else _intradia(dias=40, paso="60min")
    res = mm.analizar_marcos("T", diario, {"spy": "ALCISTA", "vix": 15}, descargar=descargar)
    assert "error" in res["1mo"] and all("a" in res[m] for m in ("1d", "4h", "1h", "15m"))
    assert mm.sintetizar(res)["sesgo"] in ("ALCISTA", "BAJISTA", "NEUTRAL")


def test_semanal_manda_y_opciones():
    base = {"1mo": _fake("ALCISTA", 3), "1w": _fake("ALCISTA", 3), "1d": _fake("ALCISTA", 4), "4h": _fake("MIXTA", 1, cerca_sop=True),
            "1h": _fake("ALCISTA", 3, cerca_sop=True, vela=1, vol_rel=2.0), "15m": _fake("ALCISTA", 2, cerca_sop=True, vela=1)}
    s = mm.sintetizar(base)
    assert s["sesgo"] == "ALCISTA" and s["momento"].startswith("ENTRADA")
    assert mm.sintetizar({**base, "1w": _fake("BAJISTA", -3)})["sesgo"] == "NEUTRAL"          # semanal en contra: sin sesgo
    # vela fuera de zona no es gatillo
    assert not mm.sintetizar({**base, "1h": _fake("ALCISTA", 3, vela=1), "15m": _fake("ALCISTA", 2, vela=1)})["gatillo"]
    plan = mm.plan_entrada(base, s, 10000, 2)
    # opciones: hay dirección y zona, pero sin catalizador ni pico en el día -> solo vigilar; objetivo a 6 con ATR 1 necesita 36 días
    op = mm.evaluar_opciones(base, s, 7, plan)
    assert op["direccion"] == "CALL" and "NO OPERAR" in op["veredicto"] and op["alcance"]["dias_minimos"] == 36
    op2 = mm.evaluar_opciones(base, s, 60, {**plan, "rr": 3.0})
    assert not op2["bloqueos"] and op2["veredicto"] == "CALL: VIGILAR"                        # sin catalizador no es candidata
    assert plan["rr"] < 2                                                                   # R:R 1,85: tampoco candidata
    base["1d"] = _fake("ALCISTA", 4, squeeze=True, res_=((108.0, 109.0),))
    base["4h"] = _fake("MIXTA", 1, cerca_sop=True, res_=((108.0, 109.0),))
    plan = mm.plan_entrada(base, s, 10000, 2)
    assert plan["rr"] > 2 and mm.evaluar_opciones(base, s, 90, plan)["veredicto"] == "CALL CANDIDATA"
    bajista = {**base, "1mo": _fake("BAJISTA", -3), "1w": _fake("BAJISTA", -3), "1d": _fake("BAJISTA", -4)}
    assert mm.evaluar_opciones(bajista, mm.sintetizar(bajista), 7)["direccion"] == "PUT"
    neutro = {**base, "1w": _fake("BAJISTA", -3)}
    assert "NO OPERAR" in mm.evaluar_opciones(neutro, mm.sintetizar(neutro), 7)["veredicto"]


def test_recorte_semana_en_curso():
    sem = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0}, index=pd.to_datetime(["2026-12-07", "2026-12-14"]))
    assert len(mm.recortar_formacion(sem, "1w", pd.Timestamp("2026-12-17", tz=NY))) == 1
    assert len(mm.recortar_formacion(sem, "1w", pd.Timestamp("2026-12-22", tz=NY))) == 2
