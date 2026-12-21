"""Analista de gráfico D1: veredicto por reglas + escenarios A/B/C + gráfico anotado con los niveles reales.

Diseño:
  * Todos los números (zonas, gatillos, stops, objetivos, relación riesgo/beneficio) salen de los datos, no de
    una IA: así los niveles quedan exactamente donde deben estar en el gráfico.
  * El veredicto (COMPRAR / VENDER-REDUCIR / ESPERAR) sale de reglas explícitas y visibles.
  * La IA (opcional) solo redacta el texto a partir de esos datos; no inventa precios.
  * Es criterio técnico, NO evidencia estadística: el radar registra los veredicto COMPRAR/VENDER para medirlos
    hacia adelante (registro_validacion).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import alertas
from agente_estructura import _atr, agrupar_niveles, detectar_pivotes
from indicadores import rsi_wilder
from registro import logger

MIN_VELAS = 60
VENTANA_ANALISIS = 250           # velas D1 que se consideran (≈ 1 año)
RR_MINIMO = 2.0
STOP_ATR = 1.5

COLOR_VEREDICTO = {"COMPRAR": "#00b87a", "VENDER / REDUCIR": "#e0364f", "ESPERAR": "#e6a100"}


# ------------------------------------------------------------------ niveles
def _zona(z: dict, atr: float) -> dict:
    lo, hi = min(z["precios"]), max(z["precios"])
    if hi - lo < 1.0 * atr:                                   # zona de pocos toques: se ensancha ±0.5 ATR
        lo, hi = z["nivel"] - 0.5 * atr, z["nivel"] + 0.5 * atr
    return {"bajo": round(lo, 2), "alto": round(hi, 2), "nivel": round(z["nivel"], 2), "toques": z["toques"]}


def _zonas_cercanas(zonas: list[dict], precio: float, arriba: bool, atr: float, n: int = 2) -> list[dict]:
    sel = [z for z in zonas if (z["nivel"] > precio if arriba else z["nivel"] < precio)]
    fuertes = [z for z in sel if z["toques"] >= 2]
    sel = fuertes if len(fuertes) >= n else sel                # primero las zonas con 2+ toques
    sel = sorted(sel, key=lambda z: abs(z["nivel"] - precio))[:n]      # la más cercana primero
    return [_zona(z, atr) for z in sel]


def _rr(entrada: float, stop: float, objetivo: float | None) -> float | None:
    riesgo = abs(entrada - stop)
    if objetivo is None or riesgo <= 0:
        return None
    return round(abs(objetivo - entrada) / riesgo, 2)


# ----------------------------------------------------------------- análisis
def analizar(df: pd.DataFrame, contexto: dict | None = None) -> dict:
    """Análisis D1 sobre la última vela CERRADA. `contexto` (opcional) = {'spy': 'ALCISTA'|'BAJISTA'|'N/D', 'vix': float}."""
    d = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if alertas.hay_vela_en_formacion(d) and len(d) > 1:
        d = d.iloc[:-1]
    d = d.tail(VENTANA_ANALISIS + 200)                          # holgura para la SMA200
    if len(d) < MIN_VELAS:
        return {"ok": False, "motivo": f"Historial insuficiente ({len(d)} velas; se necesitan {MIN_VELAS})."}

    c = d["Close"].astype(float)
    precio = float(c.iloc[-1])
    atr = float(_atr(d))
    sma50 = float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else float("nan")
    sma200 = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else float("nan")
    rsi = float(rsi_wilder(c).iloc[-1])
    v = d.tail(VENTANA_ANALISIS)
    i_max = int(np.argmax(v["High"].values))
    maximo, fecha_max = float(v["High"].iloc[i_max]), v.index[i_max]
    caida = (precio / maximo - 1.0) * 100.0
    var_1d = (precio / float(c.iloc[-2]) - 1.0) * 100.0 if len(c) > 1 else 0.0

    # tendencia
    if not np.isnan(sma50) and precio > sma50 and (np.isnan(sma200) or sma50 > sma200):
        tendencia = "ALCISTA"
    elif not np.isnan(sma50) and precio < sma50 and (np.isnan(sma200) or precio < sma200):
        tendencia = "BAJISTA"
    else:
        tendencia = "MIXTA"

    # zonas de soporte y resistencia
    sh, sl = detectar_pivotes(v)
    tol = float(np.clip(0.6 * atr / precio, 0.007, 0.03))
    zonas_res, zonas_sup = agrupar_niveles(sh, tol), agrupar_niveles(sl, tol)
    resistencias = _zonas_cercanas(zonas_res, precio, True, atr)
    soportes = _zonas_cercanas(zonas_sup, precio, False, atr)
    # soporte recién perdido: zona de pivotes bajos (2+ toques) que quedó por encima del precio tras cerrar debajo
    cierres_recientes = c.tail(6).values[:-1]
    perdido = None
    for z in sorted([z for z in zonas_sup if z["toques"] >= 2 and z["nivel"] > precio], key=lambda z: z["nivel"] - precio):
        zz = _zona(z, atr)
        if precio < zz["bajo"] - 0.1 * atr and bool(np.any(cierres_recientes >= zz["bajo"])):
            perdido = zz
            break

    # gatillo alcista = máximo reciente a más de 1 ATR por encima del precio (si no, el borde de la resistencia)
    recientes = [p["precio"] for p in sh if p["precio"] >= precio + 1.0 * atr and p["idx"] >= len(v) - 60]
    gatillo_up = round(min(recientes), 2) if recientes else (resistencias[0]["bajo"] if resistencias else None)
    sup1 = soportes[0] if soportes else None
    gatillo_down = round(sup1["bajo"] - 0.1 * atr, 2) if sup1 else None

    objetivos = [z["bajo"] for z in resistencia_sobre(resistencias, gatillo_up)] if gatillo_up else []

    # Escenario A: compra por confirmación (cierre diario > gatillo)
    esc_a = None
    if gatillo_up:
        entrada = gatillo_up
        stop = round(entrada - STOP_ATR * atr, 2)
        obj = objetivos[0] if objetivos else None
        esc_a = {"condicion": f"cierre diario > {gatillo_up}", "entrada": entrada, "stop": stop,
                 "objetivos": objetivos[:2], "rr": _rr(entrada, stop, obj)}

    # Escenario B: compra en soporte (rebote con vela de giro)
    esc_b = None
    if sup1:
        entrada = round((sup1["bajo"] + sup1["alto"]) / 2, 2)
        stop = round(sup1["bajo"] - 0.25 * atr, 2)
        obj = gatillo_up or (resistencias[0]["bajo"] if resistencias else None)
        esc_b = {"condicion": f"rebote en {sup1['bajo']}–{sup1['alto']} con vela de giro", "entrada": entrada,
                 "stop": stop, "objetivos": [obj] if obj else [], "rr": _rr(entrada, stop, obj)}

    # Escenario C: ruptura bajista
    esc_c = None
    if gatillo_down:
        prox = soportes[1] if len(soportes) > 1 else None
        esc_c = {"condicion": f"cierre diario < {gatillo_down}", "gatillo": gatillo_down,
                 "proxima_zona": [prox["bajo"], prox["alto"]] if prox else None}

    # ---- veredicto por reglas
    razones: list[str] = []
    cerca_soporte = bool(sup1) and (precio - sup1["alto"]) <= 1.0 * atr and precio >= sup1["bajo"]
    veredicto = "ESPERAR"
    if tendencia == "BAJISTA":
        razones.append(f"tendencia bajista: precio bajo SMA50 ({sma50:.2f})"
                       + (f" y SMA200 ({sma200:.2f})" if not np.isnan(sma200) else ""))
        razones.append("no hay confirmación de giro: comprar contra la tendencia sin gatillo es adivinar")
    elif tendencia == "ALCISTA":
        razones.append(f"tendencia alcista: precio sobre SMA50 ({sma50:.2f})")
        if cerca_soporte and esc_b and (esc_b["rr"] or 0) >= RR_MINIMO:
            veredicto = "COMPRAR"
            razones.append(f"precio cerca de soporte ({sup1['bajo']}–{sup1['alto']}) con R:R {esc_b['rr']}")
        else:
            razones.append("sin punto de entrada con buena relación riesgo/beneficio: esperar retroceso a soporte")
    else:
        razones.append("tendencia mixta (precio entre medias): sin ventaja clara de ninguna dirección")

    if perdido and tendencia != "ALCISTA":
        veredicto = "VENDER / REDUCIR"
        razones.append(f"el último cierre ({precio:.2f}) perdió el soporte {perdido['bajo']}–{perdido['alto']}")

    if contexto and veredicto == "COMPRAR":
        if contexto.get("spy") == "BAJISTA":
            veredicto = "ESPERAR"
            razones.append("SPY en tendencia bajista: se baja de COMPRAR a ESPERAR")
        elif (contexto.get("vix") or 0) >= alertas.VIX_ALTO:
            veredicto = "ESPERAR"
            razones.append(f"VIX alto ({contexto.get('vix')}): se baja de COMPRAR a ESPERAR")
    if rsi < 30:
        razones.append(f"RSI {rsi:.0f}: sobreventa (puede rebotar, pero no es una señal de compra por sí sola)")
    elif rsi > 70:
        razones.append(f"RSI {rsi:.0f}: sobrecompra")

    return {
        "ok": True, "precio": round(precio, 2), "fecha": str(pd.Timestamp(d.index[-1]).date()), "atr": round(atr, 2),
        "var_1d": round(var_1d, 2), "sma50": None if np.isnan(sma50) else round(sma50, 2),
        "sma200": None if np.isnan(sma200) else round(sma200, 2), "rsi": round(rsi, 1),
        "maximo": round(maximo, 2), "fecha_maximo": str(pd.Timestamp(fecha_max).date()), "caida_desde_maximo": round(caida, 1),
        "tendencia": tendencia, "resistencias": resistencias, "soportes": soportes, "gatillo_up": gatillo_up,
        "gatillo_down": gatillo_down, "escenario_a": esc_a, "escenario_b": esc_b, "escenario_c": esc_c,
        "veredicto": veredicto, "razones": razones, "contexto": contexto or {},
    }


def resistencia_sobre(resistencias: list[dict], nivel: float | None) -> list[dict]:
    return [z for z in resistencias if nivel is not None and z["bajo"] > nivel]


# ------------------------------------------------------------------- texto
def texto_reglas(a: dict, ticker: str) -> str:
    """Redacción sin IA (siempre disponible)."""
    L = [f"{ticker} · D1 · cierre {a['fecha']}: {a['precio']} USD ({a['var_1d']:+.2f}%). "
         f"Veredicto por reglas: {a['veredicto']}."]
    L += [f"- {r}" for r in a["razones"]]
    L.append(f"- máximo del último año {a['maximo']} ({a['fecha_maximo']}); hoy a {a['caida_desde_maximo']:+.1f}% de ese máximo.")
    return "\n".join(L)


def redactar_con_ia(a: dict, ticker: str) -> str | None:
    """Pide a la IA que redacte (no que calcule). Devuelve None si no hay IA disponible."""
    try:
        from ai_brain import CerebroFinanciero
        datos = {k: a[k] for k in ("precio", "fecha", "var_1d", "tendencia", "sma50", "sma200", "rsi", "maximo",
                                   "caida_desde_maximo", "resistencias", "soportes", "escenario_a", "escenario_b",
                                   "escenario_c", "veredicto", "razones", "contexto")}
        prompt = (
            f"Eres un analista técnico prudente. Redacta en español (máx. 140 palabras) el análisis D1 de {ticker} "
            "usando SOLO los datos JSON de abajo. No inventes precios ni niveles; no cambies el veredicto; "
            "explica en lenguaje simple por qué el veredicto es ese, qué debería pasar para que cambie y "
            "recuerda en una frase que es criterio técnico sin ventaja estadística demostrada.\n\n"
            + json.dumps(datos, ensure_ascii=False, default=str))
        return CerebroFinanciero().analizar_profundo(prompt, "Analista técnico prudente. Solo usa los datos entregados.")
    except Exception as e:
        logger.warning("analista redactar_con_ia: %s: %s", type(e).__name__, e)
        return None


# ----------------------------------------------------------------- gráfico
def construir_figura(df: pd.DataFrame, a: dict, ticker: str, dias: int = 250):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    d = df.dropna(subset=["Open", "High", "Low", "Close"])
    if alertas.hay_vela_en_formacion(d) and len(d) > 1:
        d = d.iloc[:-1]
    sma50, sma200 = d["Close"].rolling(50).mean(), d["Close"].rolling(200).mean()
    v = d.tail(dias)
    futuro = pd.Timestamp(v.index[-1]) + pd.offsets.BDay(60)
    if v.index.tz is not None and futuro.tzinfo is None:
        futuro = futuro.tz_localize(v.index.tz)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.02)
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"], name=ticker,
                                 increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), row=1, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=sma50.loc[v.index], name="SMA50", line=dict(color="#4aa3ff", width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=sma200.loc[v.index], name="SMA200", line=dict(color="#b07cff", width=1.3)), row=1, col=1)
    if "Volume" in v:
        fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color="#5b6b82", name="Volumen", showlegend=False), row=2, col=1)

    x0, x1 = v.index[0], futuro
    for z in a["resistencias"]:
        fig.add_shape(type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=z["bajo"], y1=z["alto"],
                      fillcolor="rgba(239,83,80,0.28)", line=dict(width=0), layer="below")
        fig.add_annotation(x=x0, y=z["alto"], xanchor="left", yanchor="bottom", showarrow=False, font=dict(size=11, color="#ff8a8a"),
                           text=f"Resistencia {z['bajo']}–{z['alto']}", row=1, col=1)
    for z in a["soportes"]:
        fig.add_shape(type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=z["bajo"], y1=z["alto"],
                      fillcolor="rgba(0,184,122,0.28)", line=dict(width=0), layer="below")
        fig.add_annotation(x=x0, y=z["bajo"], xanchor="left", yanchor="top", showarrow=False, font=dict(size=11, color="#5fe0b0"),
                           text=f"Soporte {z['bajo']}–{z['alto']}", row=1, col=1)
    if a["gatillo_up"]:
        fig.add_hline(y=a["gatillo_up"], line_dash="dot", line_color="#ffb300", row=1, col=1,
                      annotation_text=f"GATILLO {a['gatillo_up']}", annotation_position="top right", annotation_font_color="#ffb300")

    # máximo y escenarios (flechas con los precios reales)
    fig.add_annotation(x=a["fecha_maximo"], y=a["maximo"], text=f"Máximo {a['maximo']}", showarrow=True, arrowhead=2,
                       ax=0, ay=-30, font=dict(color="#ff8a8a", size=11), row=1, col=1)
    px = pd.Timestamp(v.index[-1])
    mitad = px + (futuro - px) * 0.5
    if v.index.tz is not None:
        mitad = mitad.tz_localize(None).tz_localize(v.index.tz) if mitad.tzinfo is None else mitad

    def flecha(y_fin, color, etiqueta):
        fig.add_trace(go.Scatter(x=[v.index[-1], mitad], y=[a["precio"], y_fin], mode="lines+markers+text",
                                 line=dict(color=color, dash="dash", width=2), marker=dict(size=[0, 8], color=color),
                                 text=["", etiqueta], textposition="middle right", textfont=dict(color=color, size=11),
                                 showlegend=False, hoverinfo="skip"), row=1, col=1)
    ea, eb, ec = a["escenario_a"], a["escenario_b"], a["escenario_c"]
    if ea:
        destino = ea["objetivos"][0] if ea["objetivos"] else ea["entrada"]
        flecha(destino, "#26d07c", f"A) Rebote → {destino}")
    if eb:
        flecha(eb["entrada"], "#4aa3ff", f"B) Soporte {eb['entrada']}")
    if ec:
        destino = ec["proxima_zona"][1] if ec["proxima_zona"] else ec["gatillo"]
        flecha(destino, "#ff5470", f"C) Ruptura → {destino}")

    color = COLOR_VEREDICTO.get(a["veredicto"], "#e6a100")
    fig.add_annotation(xref="paper", yref="paper", x=0.99, y=1.07, xanchor="right", showarrow=False, align="center",
                       text=f"<b>VEREDICTO: {a['veredicto']}</b>", font=dict(size=14, color="#ffffff"), bgcolor=color,
                       borderpad=6)
    fig.add_annotation(xref="paper", yref="paper", x=0.01, y=1.07, xanchor="left", showarrow=False, align="left",
                       text=(f"{ticker} · D1 · cierre {a['fecha']}: {a['precio']} USD · {a['caida_desde_maximo']:+.0f}% desde máx. · "
                             f"tendencia {a['tendencia'].lower()} · RSI {a['rsi']:.0f}"), font=dict(size=12, color="#c9d3e3"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#060b12", plot_bgcolor="#0b1220", height=640,
                      xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=60, b=70),
                      legend=dict(orientation="h", y=-0.07),
                      xaxis2=dict(range=[x0, futuro]))
    fig.add_annotation(xref="paper", yref="paper", x=0, y=-0.17, xanchor="left", showarrow=False,
                       text="Análisis por reglas sobre datos D1. Criterio técnico, sin ventaja estadística demostrada; no es una orden.",
                       font=dict(size=10, color="#7f8da3"))
    return fig


# ---------------------------------------------------------------- registro
def fila_registro(ticker: str, df: pd.DataFrame, a: dict, estado: dict, capital: float, riesgo_pct: float,
                  hoy=None) -> dict | None:
    """Fila para el registro hacia adelante si el veredicto es COMPRAR o VENDER/REDUCIR y no se repitió hace poco."""
    if not a.get("ok") or a["veredicto"] == "ESPERAR":
        return None
    comprar = a["veredicto"] == "COMPRAR"
    direccion = "ALCISTA" if comprar else "BAJISTA"
    evento = "ANALISTA_COMPRAR" if comprar else "ANALISTA_VENDER"
    fecha_senal = alertas.fecha_ultima_vela_cerrada(df)
    nueva, _ = alertas.es_nueva(estado, ticker, evento, direccion, fecha_senal, hoy)
    if not nueva:
        return None
    sop = a["soportes"][0]["bajo"] if a["soportes"] else 0.0
    res = a["resistencias"][0]["bajo"] if a["resistencias"] else 0.0
    plan = alertas.plan_operacion(df, direccion, sop, res, capital, riesgo_pct)
    alertas.marcar_avisada(estado, ticker, evento, direccion, fecha_senal, hoy)
    return {"id": alertas.clave_alerta(ticker, evento, direccion, fecha_senal),
            "fecha_alerta": pd.Timestamp.now().isoformat(timespec="minutes"), "fecha_senal": fecha_senal.isoformat(),
            "ticker": ticker.upper(), "evento": evento, "direccion": direccion, "severidad": "ANALISTA",
            "confluencia": False, "plan_valido": plan["valido"], "veredicto": a["veredicto"], "precio_ref": plan["entrada"],
            "entrada": plan["entrada"], "stop": plan["stop"], "objetivo": plan["objetivo"]}
