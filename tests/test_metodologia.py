import numpy as np
import pandas as pd

import analista_grafico as ag
import metodologia as met


def _serie(n=300, seed=3, drift=0.0006):
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(drift, 0.014, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.006, "Low": np.minimum(o, c) * 0.994, "Close": c,
                         "Volume": rng.integers(8e5, 1.2e6, n).astype(float)}, index=pd.bdate_range(end="2026-12-10", periods=n))


def test_volumen_relativo_y_quiebre():
    d = _serie()
    d.iloc[-1, d.columns.get_loc("Volume")] = 5e6
    assert met.volumen_relativo(d) > 3
    sh = [{"idx": 1, "precio": 110.0}, {"idx": 5, "precio": 105.0}]
    sl = [{"idx": 3, "precio": 90.0}, {"idx": 7, "precio": 85.0}]
    q = met.quiebre_estructura("BAJISTA", sh, sl, 106.0, 2.0)          # rompe el último máximo más bajo (105)
    assert q and q["tipo"].startswith("CHoCH") and q["signo"] == 1 and q["con_volumen"]
    assert not met.quiebre_estructura("BAJISTA", sh, sl, 106.0, 0.8)["con_volumen"]
    assert met.quiebre_estructura("BAJISTA", sh, sl, 100.0, 2.0) is None


def test_zonas_oferta_demanda_y_redondos():
    d = _serie(120)
    i = 100
    d.iloc[i, d.columns.get_loc("Open")] = d["Close"].iloc[i - 1]
    d.iloc[i, d.columns.get_loc("Close")] = d["Close"].iloc[i - 1] * 1.12             # vela explosiva alcista
    d.iloc[i, d.columns.get_loc("High")] = d["Close"].iloc[i] * 1.002
    d.iloc[i, d.columns.get_loc("Low")] = d["Open"].iloc[i] * 0.998
    d.iloc[i + 1:, d.columns.get_loc("Close")] = d["Close"].iloc[i]
    precio = float(d["Close"].iloc[-1])
    dem, ofe = met.zonas_oferta_demanda(d, ag._atr(d), precio)
    assert isinstance(dem, list) and isinstance(ofe, list)
    r = met.numeros_redondos(123.4, 2.0)
    assert r["abajo"] == 120 and r["arriba"] == 130


def test_analisis_trae_checklist_y_emas():
    d = _serie(400)
    a = ag.analizar(d, None)
    assert a["ok"] and len(a["checklist"]) == 6 and a["ema200"] is not None and "sma50" not in a
    assert len(a["factores"]) == 9 and a["puntaje"] == sum(f["valor"] for f in a["factores"])
    assert a["estructura"] in ("ALCISTA", "BAJISTA", "MIXTA", "RANGO", "N/D")
    if a["veredicto"] == "COMPRAR":                                           # nunca sin vela de gatillo cerrada ni R:R >= 2
        assert a["vela_signo"] > 0 and a["escenario_b"]["confirmada"] and a["escenario_b"]["rr"] >= 2
    fig = ag.construir_figura(d, a, "T", plan={"stop": a["precio"] * 0.95, "tp1": a["precio"] * 1.1, "tp2": a["precio"] * 1.2})
    nombres = {t.name for t in fig.data}
    assert {"EMA20", "EMA50", "EMA200"} <= nombres
    assert any("STOP" in str(x.annotation.text) for x in fig.layout.shapes if getattr(x, "annotation", None)) or \
        any("STOP" in str(x.text) for x in fig.layout.annotations)
