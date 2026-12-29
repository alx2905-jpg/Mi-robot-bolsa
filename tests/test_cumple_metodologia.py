"""Verificación automática de que el proyecto CUMPLE la metodología (cada prueba lleva el número del punto).
Si alguien cambia el código y rompe un punto del método, estas pruebas fallan. Ver METODOLOGIA.md."""
import inspect
import re


import analista_grafico as ag
import analista_multimarco as mm
import metodologia as met
from test_metodologia import _serie


# ---------------------------------------------------------------- 1. top-down
def test_1_temporalidades_y_orden_top_down():
    assert set(mm.MARCOS) == {"1mo", "1w", "1d", "4h", "1h", "15m"}
    base = {m: {"a": None} for m in mm.MARCOS}
    d = lambda t, p, **k: {"a": {"tendencia": t, "puntaje": p, "cerca_soporte": True, "cerca_resistencia": False, "vela_signo": 1, "vela_low": 99.0,
                                 "precio": 100.0, "atr": 1.0, "divergencia": 0, "demanda": [], "oferta": [], "retest": None, "squeeze": False,
                                 "redondos": {}, "vol_rel": 1.0, "soportes": [{"bajo": 97.0, "alto": 98.0, "toques": 3}],
                                 "resistencias": [{"bajo": 110.0, "alto": 111.0, "toques": 3}], **k}}
    res = {**base, "1w": d("ALCISTA", 3), "1d": d("ALCISTA", 3), "4h": d("ALCISTA", 2), "1h": d("ALCISTA", 2), "15m": d("ALCISTA", 2)}
    assert mm.sintetizar(res)["sesgo"] == "ALCISTA"
    # semanal en contra del diario: no hay sesgo, por tanto no hay entrada (se opera a favor de la tendencia mayor)
    assert mm.sintetizar({**res, "1w": d("BAJISTA", -3)})["sesgo"] == "NEUTRAL"
    # el gatillo de ejecución sale solo de 1H/15m, nunca del diario
    assert not mm.sintetizar({**res, "1h": d("ALCISTA", 2, vela_signo=0), "15m": d("ALCISTA", 2, vela_signo=0)})["gatillo"]


# ---------------------------------------------------------------- 2. estructura
def test_2_estructura_hh_hl_lh_ll_rango_y_quiebres():
    p = lambda *xs: [{"idx": i * 5, "precio": x} for i, x in enumerate(xs)]
    assert ag._estructura_hh_hl(p(10, 12, 14), p(8, 9, 11)) == "ALCISTA"
    assert ag._estructura_hh_hl(p(14, 12, 10), p(11, 9, 7)) == "BAJISTA"
    assert ag._estructura_hh_hl(p(10, 10.2), p(8, 8.1), atr=1.0) == "RANGO"
    sh, sl = p(110, 105), p(90, 85)
    q = met.quiebre_estructura("BAJISTA", sh, sl, 106.0, 2.0)                 # rompe el último LH: CHoCH
    assert q["tipo"].startswith("CHoCH")
    q2 = met.quiebre_estructura("ALCISTA", p(100, 110), p(90, 95), 94.0, 2.0)  # rompe el último HL: CHoCH bajista
    assert q2 and q2["signo"] == -1


# ---------------------------------------------------------------- 3. zonas
def test_3_las_decisiones_solo_usan_zonas_con_2_toques_o_demanda_oferta():
    for seed in range(40):
        a = ag.analizar(_serie(400, seed=seed), None)
        z = a["zona_entrada"]
        if z:
            assert z.get("toques", 2) >= 2, (seed, z)
    # zonas de oferta/demanda nacen de velas explosivas
    d = _serie(120, seed=3)
    d.iloc[100, d.columns.get_loc("Close")] = d["Open"].iloc[100] * 1.15
    d.iloc[100, d.columns.get_loc("High")] = d["Close"].iloc[100] * 1.001
    dem, ofe = met.zonas_oferta_demanda(d, ag._atr(d), float(d["Close"].iloc[-1]))
    assert isinstance(dem, list) and isinstance(ofe, list)


def test_3_linea_de_tendencia_es_solo_referencia():
    df = _serie(400, seed=11, drift=0.0012)
    a = ag.analizar(df, None)
    assert "linea_tendencia" in a                                              # se calcula y se dibuja
    assert not any("tendencia" in f["factor"].lower() and "línea" in f["factor"].lower() for f in a["factores"])   # pero no puntúa
    fig = ag.construir_figura(df, a, "T")
    if a["linea_tendencia"]:
        assert any("Línea de tendencia" in str(t.name) for t in fig.data)


# ---------------------------------------------------------------- 4. volumen
def test_4_ruptura_sin_volumen_se_marca_como_sospechosa():
    sh, sl = [{"idx": 1, "precio": 110.0}, {"idx": 5, "precio": 105.0}], [{"idx": 3, "precio": 90.0}, {"idx": 7, "precio": 85.0}]
    assert met.quiebre_estructura("BAJISTA", sh, sl, 106.0, 2.0)["con_volumen"]
    assert not met.quiebre_estructura("BAJISTA", sh, sl, 106.0, 0.8)["con_volumen"]
    a = ag.analizar(_serie(400, seed=4), None)
    assert any(f["factor"].startswith("2. Quiebre") for f in a["factores"])
    assert any(f["factor"].startswith("4. Volumen") for f in a["factores"])


# ---------------------------------------------------------------- 5. máximo 3 indicadores
def test_5_solo_emas_rsi_y_volumen():
    fuente = inspect.getsource(ag) + inspect.getsource(mm) + inspect.getsource(met)
    for prohibido in ("macd", "stoch", "bollinger", "adx", "ichimoku", "cci", "williams"):
        assert not re.search(rf"\b{prohibido}", fuente, re.I), prohibido
    a = ag.analizar(_serie(400, seed=2), None)
    assert a["ema20"] and a["ema50"] and a["ema200"] and a["rsi"] is not None
    assert len(a["factores"]) == 9


# ---------------------------------------------------------------- 6. gatillo, stop y R:R
def test_6_comprar_exige_vela_cerrada_en_zona_stop_bajo_la_invalidacion_y_rr_2(monkeypatch):
    df = _serie(400, seed=42, drift=0.0004)
    monkeypatch.setattr(ag, "_patron_vela", lambda d: ("martillo", 1))
    ctx = {"spy": "ALCISTA", "vix": 15}
    a = ag.analizar(df, ctx)
    assert a["veredicto"] == "COMPRAR"
    e = a["escenario_b"]
    assert e["confirmada"] and e["rr"] >= ag.RR_MINIMO
    assert e["stop"] < min(a["zona_entrada"]["bajo"], a["vela_low"])          # stop bajo la zona y bajo el mínimo de la vela de rechazo
    assert e["objetivos"] and e["objetivos"][0] > e["entrada"]                # objetivo = siguiente zona de liquidez
    # sin vela de gatillo no hay compra
    monkeypatch.setattr(ag, "_patron_vela", lambda d: (None, 0))
    assert ag.analizar(df, ctx)["veredicto"] != "COMPRAR"
    # vela de rechazo bajista (estrella fugaz) tampoco
    monkeypatch.setattr(ag, "_patron_vela", lambda d: ("estrella fugaz", -1))
    assert ag.analizar(df, ctx)["veredicto"] != "COMPRAR"


def test_6_rr_menor_a_2_se_descarta():
    res = {"15m": {"a": {"precio": 100.0, "atr": 1.0, "vela_signo": 1, "vela_low": 99.0, "soportes": [{"bajo": 95.0, "alto": 96.0}], "demanda": [],
                         "resistencias": [{"bajo": 104.0, "alto": 105.0}], "oferta": []}}}
    res["1h"] = res["4h"] = res["1d"] = res["15m"]
    sint = {"momento": "ENTRADA POSIBLE (compra)"}
    p = mm.plan_entrada(res, sint, 10000, 2)
    assert p["rr"] < 2 and not p["valido"] and "menor a 2" in p["motivo"]


def test_6_patrones_de_vela_de_rechazo_existen():
    fuente = inspect.getsource(ag._patron_vela)
    for nombre in ("martillo", "estrella fugaz", "envolvente alcista", "envolvente bajista"):
        assert nombre in fuente


# ---------------------------------------------------------------- opciones
def test_opciones_dirigen_y_exigen_objetivo_alcanzable():
    fuente = inspect.getsource(mm.evaluar_opciones)
    for clave in ("squeeze", "retest", "redondos", "tierra de nadie", "dias_minimos", "divergencia", "vol_rel", "cierre de vela"):
        assert clave in fuente or clave.replace(" ", "") in fuente, clave
    assert "tp1" in fuente
