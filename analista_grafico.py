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
import metodologia as met
from indicadores import rsi_wilder
from registro import logger

MIN_VELAS = 60
VENTANA_ANALISIS = 250           # velas D1 que se consideran (≈ 1 año)
RR_MINIMO = 2.0
STOP_ATR = 1.5
UMBRAL_NOTICIA = 7          # impacto (1-10) de una noticia bajista que baja COMPRAR a ESPERAR
UMBRAL_COMPRA = 3             # puntaje de confluencias mínimo para COMPRAR
UMBRAL_VENTA = -2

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
    sel = sorted(sel, key=lambda z: abs(z["nivel"] - precio))      # la más cercana primero
    out: list[dict] = []
    for z in (_zona(z, atr) for z in sel):
        previa = next((o for o in out if z["bajo"] <= o["alto"] and z["alto"] >= o["bajo"]), None)
        if previa:                                                  # zonas que se solapan se funden en una sola
            previa["bajo"], previa["alto"] = min(previa["bajo"], z["bajo"]), max(previa["alto"], z["alto"])
            previa["toques"] += z["toques"]
        elif len(out) < n:
            out.append(z)
    return out


def _rr(entrada: float, stop: float, objetivo: float | None) -> float | None:
    riesgo = abs(entrada - stop)
    if objetivo is None or riesgo <= 0:
        return None
    return round(abs(objetivo - entrada) / riesgo, 2)



def _linea_tendencia(v: pd.DataFrame, estructura: str, sh: list[dict], sl: list[dict]) -> dict | None:
    """Línea de tendencia como REFERENCIA dinámica (nunca puntúa ni decide): en tendencia alcista une los dos últimos mínimos
    crecientes; en bajista, los dos últimos máximos decrecientes."""
    if estructura == "ALCISTA" and len(sl) >= 2 and sl[-1]["precio"] > sl[-2]["precio"]:
        p1, p2, tipo = sl[-2], sl[-1], "soporte dinámico"
    elif estructura == "BAJISTA" and len(sh) >= 2 and sh[-1]["precio"] < sh[-2]["precio"]:
        p1, p2, tipo = sh[-2], sh[-1], "resistencia dinámica"
    else:
        return None
    if p2["idx"] <= p1["idx"]:
        return None
    pendiente = (p2["precio"] - p1["precio"]) / (p2["idx"] - p1["idx"])
    ultimo = len(v) - 1
    return {"tipo": tipo, "fecha1": v.index[p1["idx"]], "precio1": round(p1["precio"], 2),
            "fecha2": v.index[ultimo], "precio2": round(p2["precio"] + pendiente * (ultimo - p2["idx"]), 2)}


# --------------------------------------------------------- confluencias técnicas
def _tendencia_semanal(d: pd.DataFrame) -> str:
    w = d["Close"].astype(float).resample("W").last().dropna()
    if len(w) < 12:
        return "N/D"
    p, s10 = float(w.iloc[-1]), float(w.rolling(10).mean().iloc[-1])
    s30 = float(w.rolling(30).mean().iloc[-1]) if len(w) >= 30 else float("nan")
    if p > s10 and (np.isnan(s30) or s10 > s30):
        return "ALCISTA"
    if p < s10 and (np.isnan(s30) or p < s30):
        return "BAJISTA"
    return "MIXTA"


def _estructura_hh_hl(sh: list[dict], sl: list[dict], atr: float | None = None) -> str:
    if len(sh) < 2 or len(sl) < 2:
        return "N/D"
    if atr and abs(sh[-1]["precio"] - sh[-2]["precio"]) <= atr and abs(sl[-1]["precio"] - sl[-2]["precio"]) <= atr:
        return "RANGO"                                   # techo y piso a la misma altura
    hh, hl = sh[-1]["precio"] > sh[-2]["precio"], sl[-1]["precio"] > sl[-2]["precio"]
    if hh and hl:
        return "ALCISTA"
    if not hh and not hl:
        return "BAJISTA"
    return "MIXTA"


def _patron_vela(d: pd.DataFrame) -> tuple[str | None, int]:
    """Patrón de la última vela cerrada: (nombre, +1 alcista / -1 bajista)."""
    o, h, l, c = (float(d[k].iloc[-1]) for k in ("Open", "High", "Low", "Close"))
    rango = h - l
    if rango <= 0:
        return None, 0
    cuerpo = max(abs(c - o), 0.05 * rango)
    inf, sup = min(o, c) - l, h - max(o, c)
    if inf >= 2 * cuerpo and sup <= max(cuerpo, 0.15 * rango) and cuerpo <= 0.35 * rango:
        return "martillo", 1
    if sup >= 2 * cuerpo and inf <= max(cuerpo, 0.15 * rango) and cuerpo <= 0.35 * rango:
        return "estrella fugaz", -1
    if len(d) > 1:
        po, pc = float(d["Open"].iloc[-2]), float(d["Close"].iloc[-2])
        if pc < po and c > o and c >= po and o <= pc:
            return "envolvente alcista", 1
        if pc > po and c < o and c <= po and o >= pc:
            return "envolvente bajista", -1
    return None, 0


def _divergencia_rsi(rsi: pd.Series, v: pd.DataFrame, sh: list[dict], sl: list[dict]) -> int:
    """+1 divergencia alcista (precio hace mínimo más bajo y el RSI no), -1 bajista; solo si el último pivote es reciente."""
    def val(p):
        try:
            return float(rsi.loc[v.index[p["idx"]]])
        except Exception:
            return float("nan")
    n = len(v)
    if len(sl) >= 2 and sl[-1]["idx"] >= n - 30 and sl[-1]["precio"] < sl[-2]["precio"] and val(sl[-1]) > val(sl[-2]) + 2:
        return 1
    if len(sh) >= 2 and sh[-1]["idx"] >= n - 30 and sh[-1]["precio"] > sh[-2]["precio"] and val(sh[-1]) < val(sh[-2]) - 2:
        return -1
    return 0


def _niveles_fibonacci(v: pd.DataFrame, i_max: int) -> dict:
    """Retrocesos 38.2 / 50 / 61.8 % del último tramo importante (caída desde el máximo o subida hasta él)."""
    maximo = float(v["High"].iloc[i_max])
    if i_max < len(v) - 5:                      # hubo caída desde el máximo: niveles del posible rebote
        minimo = float(v["Low"].iloc[i_max:].min())
        base = {f: round(minimo + f * (maximo - minimo), 2) for f in (0.382, 0.5, 0.618)}
        return {"tramo": "caída desde el máximo", "niveles": base}
    minimo = float(v["Low"].iloc[:i_max + 1].min())
    return {"tramo": "subida hasta el máximo", "niveles": {f: round(maximo - f * (maximo - minimo), 2) for f in (0.382, 0.5, 0.618)}}


def _etiquetar_confluencias(zonas: list[dict], atr: float, medias: dict, fib: dict, demanda: list[dict], oferta: list[dict]) -> None:
    for z in zonas:
        tags = []
        lo, hi = z["bajo"] - 0.25 * atr, z["alto"] + 0.25 * atr
        for nombre, valor in medias.items():
            if not np.isnan(valor) and lo <= valor <= hi:
                tags.append(nombre)
        for f, nivel in fib["niveles"].items():
            if lo <= nivel <= hi:
                tags.append(f"Fib {f * 100:.1f}%")
        for nombre, lista in (("Demanda", demanda), ("Oferta", oferta)):
            if any(x["bajo"] <= z["alto"] and x["alto"] >= z["bajo"] for x in lista):
                tags.append(nombre)
        z["confluencias"] = tags
        z["fuerza"] = "fuerte" if (z["toques"] >= 3 or (z["toques"] >= 2 and tags)) else ("media" if z["toques"] >= 2 or tags else "débil")


def _f(nombre: str, valor: int, detalle: str) -> dict:
    return {"factor": nombre, "valor": int(valor), "detalle": detalle}


def _zona_cercana(candidatas: list[dict], precio: float, atr: float, soporte: bool) -> dict | None:
    """Zona (soporte/demanda/retesteo si soporte=True; resistencia/oferta si no) en la que está el precio o a menos de 1 ATR."""
    cerca = []
    for z in candidatas:
        if soporte and z["bajo"] <= precio <= z["alto"] + 1.0 * atr:
            cerca.append(z)
        elif not soporte and z["bajo"] - 1.0 * atr <= precio <= z["alto"]:
            cerca.append(z)
    if not cerca:
        return None
    return max(cerca, key=lambda z: z["alto"]) if soporte else min(cerca, key=lambda z: z["bajo"])


# ----------------------------------------------------------------- análisis
def analizar(df: pd.DataFrame, contexto: dict | None = None, marco: str = "1d") -> dict:
    """Análisis sobre la última vela CERRADA del marco indicado (1mo, 1w, 1d, 4h, 1h, 15m). En los marcos distintos de 1d
    quien llama ya debe haber quitado la vela en formación (ver analista_multimarco.recortar_formacion).

    Sigue el método top-down: contexto mayor → estructura → zonas → volumen → (EMA + RSI) → vela de gatillo y R:R.
    `contexto` (opcional) = {'spy': 'ALCISTA'|'BAJISTA'|'N/D', 'vix': float}."""
    d = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if marco == "1d" and alertas.hay_vela_en_formacion(d) and len(d) > 1:
        d = d.iloc[:-1]
    d = d.tail(VENTANA_ANALISIS + 200)                          # holgura para la EMA200
    if len(d) < MIN_VELAS:
        return {"ok": False, "motivo": f"Historial insuficiente ({len(d)} velas; se necesitan {MIN_VELAS})."}

    c = d["Close"].astype(float)
    precio = float(c.iloc[-1])
    atr = float(_atr(d))

    def ema(n: int) -> float:
        return float(c.ewm(span=n, adjust=False).mean().iloc[-1]) if len(c) >= n else float("nan")
    ema20, ema50, ema200 = ema(20), ema(50), ema(200)
    rsi = float(rsi_wilder(c).iloc[-1])
    v = d.tail(VENTANA_ANALISIS)
    i_max = int(np.argmax(v["High"].values))
    maximo, fecha_max = float(v["High"].iloc[i_max]), v.index[i_max]
    caida = (precio / maximo - 1.0) * 100.0
    var_1d = (precio / float(c.iloc[-2]) - 1.0) * 100.0 if len(c) > 1 else 0.0

    # 1. tendencia / contexto
    if not np.isnan(ema50) and precio > ema50 and (np.isnan(ema200) or ema50 > ema200):
        tendencia = "ALCISTA"
    elif not np.isnan(ema50) and precio < ema50 and (np.isnan(ema200) or precio < ema200):
        tendencia = "BAJISTA"
    else:
        tendencia = "MIXTA"
    semanal = _tendencia_semanal(d) if marco == "1d" else "N/D"          # el contexto semanal solo se lee desde velas diarias

    # 2. estructura (precio puro)
    sh, sl = detectar_pivotes(v)
    estructura = _estructura_hh_hl(sh, sl, atr)
    vol_rel = met.volumen_relativo(d)
    quiebre = met.quiebre_estructura(estructura, sh, sl, precio, vol_rel)

    # 3. zonas: soportes/resistencias (2+ toques), oferta/demanda, retesteo
    tol = float(np.clip(0.6 * atr / precio, 0.0015, 0.03))
    zonas_res, zonas_sup = agrupar_niveles(sh, tol), agrupar_niveles(sl, tol)
    resistencias = _zonas_cercanas(zonas_res, precio, True, atr)
    soportes = _zonas_cercanas(zonas_sup, precio, False, atr)
    demanda, oferta = met.zonas_oferta_demanda(d, atr, precio)
    vela, vela_signo = _patron_vela(d)
    vela_low = float(d["Low"].iloc[-1])
    vela_high = float(d["High"].iloc[-1])
    retest = met.ruptura_y_retesteo(v, [_zona(z, atr) for z in zonas_res if z["toques"] >= 2],
                                    [_zona(z, atr) for z in zonas_sup if z["toques"] >= 2], atr, vela_signo)
    fib = _niveles_fibonacci(v, i_max)
    linea = _linea_tendencia(v, estructura, sh, sl)
    _etiquetar_confluencias(resistencias + soportes, atr, {"EMA20": ema20, "EMA50": ema50, "EMA200": ema200}, fib, demanda, oferta)
    cierres_recientes = c.tail(6).values[:-1]
    perdido = None
    for z in sorted([z for z in zonas_sup if z["toques"] >= 2 and z["nivel"] > precio], key=lambda z: z["nivel"] - precio):
        zz = _zona(z, atr)
        if precio < zz["bajo"] - 0.1 * atr and bool(np.any(cierres_recientes >= zz["bajo"])):
            perdido = zz
            break
    fuertes = lambda zs: [z for z in zs if z["toques"] >= 2]        # método: «rebotado al menos 2 o 3 veces»; con 1 toque no se decide
    zonas_alcistas = fuertes(soportes)[:1] + demanda[:1] + ([{"bajo": retest["zona"][0], "alto": retest["zona"][1]}]
                                                    if retest and retest["direccion"] == "ALCISTA" else [])
    zonas_bajistas = fuertes(resistencias)[:1] + oferta[:1] + ([{"bajo": retest["zona"][0], "alto": retest["zona"][1]}]
                                                       if retest and retest["direccion"] == "BAJISTA" else [])
    zona_entrada = _zona_cercana(zonas_alcistas, precio, atr, True)
    zona_techo = _zona_cercana(zonas_bajistas, precio, atr, False)
    cerca_soporte, cerca_resistencia = zona_entrada is not None, zona_techo is not None

    # 4. volumen
    d20 = d.tail(21)
    sube = d20["Close"].diff() > 0
    vol_sube, vol_baja = float(d20["Volume"][sube].sum()), float(d20["Volume"][~sube & d20["Close"].diff().notna()].sum())
    ratio_vol = vol_sube / vol_baja if vol_baja > 0 else float("inf")

    # 5. indicadores (máximo 3: medias, RSI y volumen)
    diverg = _divergencia_rsi(rsi_wilder(c), v, sh, sl)
    squeeze = met.compresion(d, atr, ema20, ema50)
    redondos = met.numeros_redondos(precio, atr)

    # gatillos y escenarios
    recientes = [p["precio"] for p in sh if p["precio"] >= precio + 1.0 * atr and p["idx"] >= len(v) - 60]
    gatillo_up = round(min(recientes), 2) if recientes else (resistencias[0]["bajo"] if resistencias else None)
    sup1 = soportes[0] if soportes else None
    gatillo_down = round(sup1["bajo"] - 0.1 * atr, 2) if sup1 else None
    liquidez_arriba = sorted(set([z["bajo"] for z in resistencias] + [z["bajo"] for z in oferta]))

    esc_a = None
    if gatillo_up:
        entrada = gatillo_up
        stop = round(entrada - STOP_ATR * atr, 2)
        objetivos = [x for x in liquidez_arriba if x > gatillo_up][:2]
        esc_a = {"condicion": f"cierre diario > {gatillo_up}" if marco == "1d" else f"cierre de vela > {gatillo_up}",
                 "entrada": entrada, "stop": stop, "objetivos": objetivos, "rr": _rr(entrada, stop, objetivos[0] if objetivos else None)}

    esc_b = None
    zona_b = zona_entrada or (sup1 if sup1 else None)
    if zona_b:
        confirmada = bool(zona_entrada) and vela_signo > 0
        entrada = round(precio if confirmada else (zona_b["bajo"] + zona_b["alto"]) / 2, 2)
        base_stop = min(zona_b["bajo"], vela_low) if confirmada else zona_b["bajo"]     # invalidación: bajo la zona o el mínimo de la vela de rechazo
        stop = round(base_stop - 0.25 * atr, 2)
        objetivos = [x for x in sorted(set(liquidez_arriba + ([gatillo_up] if gatillo_up else []))) if x > entrada][:2]
        esc_b = {"condicion": f"rebote en {zona_b['bajo']}–{zona_b['alto']} con vela de giro cerrada", "entrada": entrada,
                 "stop": stop, "objetivos": objetivos, "rr": _rr(entrada, stop, objetivos[0] if objetivos else None),
                 "confirmada": confirmada}

    esc_c = None
    if gatillo_down:
        prox = soportes[1] if len(soportes) > 1 else None
        esc_c = {"condicion": f"cierre diario < {gatillo_down}" if marco == "1d" else f"cierre de vela < {gatillo_down}",
                 "gatillo": gatillo_down, "proxima_zona": [prox["bajo"], prox["alto"]] if prox else None}

    # ---- puntaje de confluencias en el orden del método (+1 alcista, -1 bajista, 0 neutro)
    signo = {"ALCISTA": 1, "BAJISTA": -1}
    spy = (contexto or {}).get("spy", "N/D")
    dir_tend = signo.get(tendencia, 0)
    vela_en_zona = (vela_signo > 0 and cerca_soporte) or (vela_signo < 0 and cerca_resistencia)
    q_valor = quiebre["signo"] if quiebre and quiebre["con_volumen"] else 0
    factores = [
        _f("1. Contexto mayor (semanal)", signo.get(semanal, 0), semanal.lower() if semanal != "N/D" else "no aplica en este marco (lo da el análisis multi-marco)"),
        _f("1. Tendencia (EMA 20/50/200)", dir_tend, tendencia.lower() + (f" · precio {'sobre' if precio > ema20 else 'bajo'} la EMA20" if not np.isnan(ema20) else "")),
        _f("2. Estructura de mercado", signo.get(estructura, 0), {"ALCISTA": "máximos y mínimos crecientes (HH/HL)", "BAJISTA": "máximos y mínimos decrecientes (LH/LL)",
           "MIXTA": "mixta", "RANGO": "rango: rebota entre un techo y un piso", "N/D": "pocos pivotes"}[estructura]),
        _f("2. Quiebre de estructura (BOS/CHoCH)", q_valor,
           "sin quiebre" if not quiebre else f"{quiebre['tipo']} en {quiebre['nivel']}" + (" con volumen" if quiebre["con_volumen"] else " SIN volumen: posible falsa ruptura")),
        _f("3. Ubicación en zona (soporte/demanda · resistencia/oferta)", 1 if cerca_soporte else -1 if cerca_resistencia else 0,
           "en/cerca de zona de soporte-demanda" if cerca_soporte else "en/cerca de zona de resistencia-oferta" if cerca_resistencia else "zona intermedia (tierra de nadie)"),
        _f("4. Volumen (20 días)", 1 if ratio_vol >= 1.2 else -1 if ratio_vol <= 0.8 else 0,
           f"volumen en días de subida / bajada = {ratio_vol:.2f}" if np.isfinite(ratio_vol) else "solo días de subida"),
        _f("5. RSI: divergencia", diverg, {1: "divergencia alcista", -1: "divergencia bajista", 0: "sin divergencia"}[diverg]),
        _f("6. Vela de gatillo en la zona", vela_signo if vela_en_zona else 0,
           (vela or "sin patrón") + ("" if (vela_en_zona or not vela) else " (fuera de zona: no cuenta)")),
        _f("Mercado (SPY)", signo.get(spy, 0), spy.lower() if spy != "N/D" else "sin dato"),
    ]
    puntaje = sum(f["valor"] for f in factores)
    conviccion = "alta" if abs(puntaje) >= 5 else "media" if abs(puntaje) >= 3 else "baja"

    # ---- veredicto por reglas
    razones: list[str] = []
    veredicto = "ESPERAR"
    if tendencia == "BAJISTA":
        razones.append(f"tendencia bajista: precio bajo la EMA50 ({ema50:.2f})" + (f" y la EMA200 ({ema200:.2f})" if not np.isnan(ema200) else ""))
        razones.append("no hay confirmación de giro: comprar contra la tendencia sin gatillo es adivinar")
    elif tendencia == "ALCISTA":
        razones.append(f"tendencia alcista: precio sobre la EMA50 ({ema50:.2f})")
        if cerca_soporte and esc_b and (esc_b["rr"] or 0) >= RR_MINIMO:
            if not esc_b["confirmada"]:
                razones.append("el precio está en zona de interés, pero falta la vela de gatillo CERRADA (martillo o envolvente alcista): no se entra antes de que cierre")
            elif puntaje >= UMBRAL_COMPRA:
                veredicto = "COMPRAR"
                razones.append(f"vela de gatillo ({vela}) cerrada en zona {zona_entrada['bajo']}–{zona_entrada['alto']}, R:R {esc_b['rr']} y puntaje {puntaje:+d} (mínimo {UMBRAL_COMPRA})")
            else:
                razones.append(f"gatillo y R:R {esc_b['rr']} correctos, pero el puntaje de confluencias ({puntaje:+d}) no llega a {UMBRAL_COMPRA}")
        elif cerca_soporte and esc_b:
            razones.append(f"en zona de interés, pero el R:R ({esc_b['rr'] or 'n/d'}) no llega a {RR_MINIMO:.0f}: se descarta la operación")
        else:
            razones.append("sin punto de entrada con buena relación riesgo/beneficio: esperar retroceso a una zona")
    else:
        razones.append("tendencia mixta (precio entre medias): sin ventaja clara de ninguna dirección")

    if perdido and tendencia != "ALCISTA":
        if puntaje <= UMBRAL_VENTA:
            veredicto = "VENDER / REDUCIR"
            razones.append(f"el último cierre ({precio:.2f}) perdió el soporte {perdido['bajo']}–{perdido['alto']} y el puntaje es {puntaje:+d}")
        else:
            razones.append(f"perdió el soporte {perdido['bajo']}–{perdido['alto']}, pero las confluencias ({puntaje:+d}) no confirman la venta")
    elif tendencia == "BAJISTA" and cerca_resistencia and vela_signo < 0 and puntaje <= UMBRAL_VENTA and veredicto == "ESPERAR":
        veredicto = "VENDER / REDUCIR"
        razones.append(f"rechazo en resistencia/oferta con {vela} cerrada y puntaje {puntaje:+d}")

    if contexto and veredicto == "COMPRAR":
        if contexto.get("spy") == "BAJISTA":
            veredicto = "ESPERAR"
            razones.append("SPY en tendencia bajista: se baja de COMPRAR a ESPERAR")
        elif (contexto.get("vix") or 0) >= alertas.VIX_ALTO:
            veredicto = "ESPERAR"
            razones.append(f"VIX alto ({contexto.get('vix')}): se baja de COMPRAR a ESPERAR")
        else:
            noticia = contexto.get("noticia")
            dias_earn = contexto.get("dias_earnings")
            if noticia and noticia["sentimiento"] == "BAJISTA" and noticia["impacto"] >= UMBRAL_NOTICIA:
                veredicto = "ESPERAR"
                razones.append(f"noticia bajista de impacto {noticia['impacto']}/10"
                               + (f" («{noticia['titular'][:90]}»)" if noticia.get("titular") else "")
                               + ": se baja de COMPRAR a ESPERAR hasta ver la reacción del precio")
            elif dias_earn is not None and dias_earn <= alertas.DIAS_BLACKOUT_EARNINGS:
                veredicto = "ESPERAR"
                razones.append(f"resultados trimestrales en {dias_earn} día(s): se baja de COMPRAR a ESPERAR (evento binario)")
    if quiebre and not quiebre["con_volumen"]:
        razones.append(f"{quiebre['tipo']} sin volumen (vol. relativo {quiebre['vol_rel']}): suele ser falsa ruptura; esperar confirmación")
    if rsi < 30:
        razones.append(f"RSI {rsi:.0f}: sobreventa (puede rebotar, pero no es una señal de compra por sí sola)")
    elif rsi > 70:
        razones.append(f"RSI {rsi:.0f}: sobrecompra")
    if semanal != "N/D" and tendencia in signo and semanal in signo and semanal != tendencia:
        razones.append(f"marcos temporales en conflicto: diario {tendencia.lower()}, semanal {semanal.lower()}")

    # ---- checklist del método (6 pasos)
    def paso(ok, detalle):
        return {"ok": ok, "detalle": detalle}
    sesgo_ok = dir_tend != 0
    checklist = [
        {"paso": "1. Contexto mayor (top-down)", **paso(None if semanal == "N/D" else (semanal == tendencia and sesgo_ok), f"diario {tendencia.lower()} · semanal {semanal.lower()}")},
        {"paso": "2. Estructura de mercado", **paso(sesgo_ok and estructura == tendencia, f"{estructura.lower()}" + (f" · {quiebre['tipo']}" if quiebre else ""))},
        {"paso": "3. Zonas de liquidez", **paso(cerca_soporte or cerca_resistencia, ("en zona de soporte/demanda" if cerca_soporte else "en zona de resistencia/oferta" if cerca_resistencia else "en tierra de nadie"))},
        {"paso": "4. Volumen", **paso((quiebre["con_volumen"] if quiebre else ratio_vol >= 1.0), f"vol. relativo {vol_rel:.2f}" if not np.isnan(vol_rel) else "sin dato")},
        {"paso": "5. Indicadores (EMA + RSI)", **paso(sesgo_ok and diverg != -dir_tend, f"EMAs {tendencia.lower()} · RSI {rsi:.0f}" + (" · divergencia en contra" if (diverg == -dir_tend and diverg != 0) else ""))},
        {"paso": "6. Vela de gatillo y R:R ≥ 2", **paso(bool(esc_b and esc_b["confirmada"] and (esc_b["rr"] or 0) >= RR_MINIMO),
                                                   f"vela: {vela or 'ninguna'} · R:R {esc_b['rr'] if esc_b and esc_b['rr'] else 'n/d'}")},
    ]

    return {
        "ok": True, "marco": marco, "precio": round(precio, 2),
        "fecha": str(pd.Timestamp(d.index[-1]).date()) if marco in ("1d", "1w", "1mo") else str(pd.Timestamp(d.index[-1]))[:16],
        "atr": round(atr, 2), "var_1d": round(var_1d, 2),
        "ema20": None if np.isnan(ema20) else round(ema20, 2), "ema50": None if np.isnan(ema50) else round(ema50, 2),
        "ema200": None if np.isnan(ema200) else round(ema200, 2), "rsi": round(rsi, 1),
        "maximo": round(maximo, 2), "fecha_maximo": str(pd.Timestamp(fecha_max).date()), "fecha_maximo_ts": pd.Timestamp(fecha_max),
        "caida_desde_maximo": round(caida, 1), "tendencia": tendencia, "resistencias": resistencias, "soportes": soportes,
        "demanda": demanda, "oferta": oferta, "gatillo_up": gatillo_up, "gatillo_down": gatillo_down,
        "escenario_a": esc_a, "escenario_b": esc_b, "escenario_c": esc_c, "veredicto": veredicto, "razones": razones,
        "contexto": contexto or {}, "puntaje": puntaje, "conviccion": conviccion, "factores": factores, "checklist": checklist,
        "semanal": semanal, "estructura": estructura, "fibonacci": fib, "quiebre": quiebre, "retest": retest,
        "squeeze": squeeze, "redondos": redondos, "linea_tendencia": linea, "vol_rel": None if np.isnan(vol_rel) else round(vol_rel, 2),
        "cerca_soporte": bool(cerca_soporte), "cerca_resistencia": bool(cerca_resistencia), "vela": vela,
        "vela_signo": vela_signo, "vela_low": round(vela_low, 2), "vela_high": round(vela_high, 2), "divergencia": diverg,
        "zona_entrada": zona_entrada, "zona_techo": zona_techo,
    }


# ------------------------------------------------------------------- texto
def redactar_con_ia(a: dict, ticker: str) -> str | None:
    """Pide a la IA que redacte (no que calcule). Devuelve None si no hay IA disponible."""
    try:
        from ai_brain import CerebroFinanciero
        datos = {k: a[k] for k in ("precio", "fecha", "var_1d", "tendencia", "ema20", "ema50", "ema200", "rsi", "maximo",
                                   "caida_desde_maximo", "resistencias", "soportes", "escenario_a", "escenario_b",
                                   "escenario_c", "veredicto", "razones", "contexto", "puntaje", "factores", "semanal",
                                   "estructura", "quiebre", "retest", "squeeze", "demanda", "oferta", "checklist", "vol_rel")}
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
def _naive_local(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Hora de reloj de Nueva York sin zona horaria (así los cortes nocturnos del gráfico coinciden con la sesión)."""
    return idx.tz_convert("America/New_York").tz_localize(None) if idx.tz is not None else idx


def _barras_futuras(ultima: pd.Timestamp, marco: str, n: int) -> list[pd.Timestamp]:
    """Marcas de tiempo de las próximas n velas, saltando noches y fines de semana en los marcos intradía."""
    if marco == "1d":
        return list(pd.bdate_range(start=ultima, periods=n + 1)[1:])
    if marco == "1mo":
        return [ultima + pd.DateOffset(months=k) for k in range(1, n + 1)]
    if marco == "1w":
        return [ultima + pd.Timedelta(weeks=k) for k in range(1, n + 1)]
    paso = {"15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4)}[marco]
    out, t = [], ultima
    while len(out) < n:
        t = t + paso
        if t.weekday() >= 5 or t.hour * 60 + t.minute >= 16 * 60 or t.hour * 60 + t.minute < 9 * 60 + 30:
            t = (t.normalize() + pd.offsets.BDay(1)).replace(hour=9, minute=30)
        out.append(t)
    return out


FUTURO_BARRAS = {"1d": 60, "1w": 20, "1mo": 14, "4h": 20, "1h": 40, "15m": 60}
NOMBRE_MARCO = {"1mo": "1M", "1w": "1S", "1d": "D1", "4h": "4H", "1h": "1H", "15m": "15m"}


def construir_figura(df: pd.DataFrame, a: dict, ticker: str, dias: int = 250, marco: str = "1d", plan: dict | None = None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    d = df.dropna(subset=["Open", "High", "Low", "Close"])
    if marco == "1d" and alertas.hay_vela_en_formacion(d) and len(d) > 1:
        d = d.iloc[:-1]
    d = d.copy()
    d.index = _naive_local(pd.DatetimeIndex(d.index))
    emas = {n: d["Close"].ewm(span=n, adjust=False).mean() for n in (20, 50, 200)}
    v = d.tail(dias)
    futuras = _barras_futuras(pd.Timestamp(v.index[-1]), marco, FUTURO_BARRAS.get(marco, 60))
    futuro = futuras[-1]
    fecha_max = pd.Timestamp(a.get("fecha_maximo_ts", a["fecha_maximo"]))
    if fecha_max.tzinfo is not None:
        fecha_max = fecha_max.tz_convert("America/New_York").tz_localize(None)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.02)
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"], name=ticker,
                                 increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), row=1, col=1)
    for n, col in ((20, "#ffd166"), (50, "#4aa3ff"), (200, "#b07cff")):
        if len(d) >= n:
            fig.add_trace(go.Scatter(x=v.index, y=emas[n].loc[v.index], name=f"EMA{n}", line=dict(color=col, width=1.3)), row=1, col=1)
    if "Volume" in v:
        fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color="#5b6b82", name="Volumen", showlegend=False), row=2, col=1)

    x0, x1 = v.index[0], futuro
    for z in a["resistencias"]:
        fig.add_shape(type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=z["bajo"], y1=z["alto"],
                      fillcolor="rgba(239,83,80,0.28)", line=dict(width=0), layer="below")
        fig.add_annotation(x=x0, y=z["alto"], xanchor="left", yanchor="bottom", showarrow=False, font=dict(size=11, color="#ff8a8a"),
                           text=f"Resistencia {z['bajo']}–{z['alto']}" + (f" ({', '.join(z['confluencias'])})" if z.get("confluencias") else ""),
                           row=1, col=1)
    for z in a["soportes"]:
        fig.add_shape(type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=z["bajo"], y1=z["alto"],
                      fillcolor="rgba(0,184,122,0.28)", line=dict(width=0), layer="below")
        fig.add_annotation(x=x0, y=z["bajo"], xanchor="left", yanchor="top", showarrow=False, font=dict(size=11, color="#5fe0b0"),
                           text=f"Soporte {z['bajo']}–{z['alto']}" + (f" ({', '.join(z['confluencias'])})" if z.get("confluencias") else ""),
                           row=1, col=1)
    for lista, rgb, etiqueta in ((a.get("demanda", []), "0,184,122", "Demanda"), (a.get("oferta", []), "239,83,80", "Oferta")):
        for z in lista[:2]:
            fig.add_shape(type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=z["bajo"], y1=z["alto"], fillcolor=f"rgba({rgb},0.10)",
                          line=dict(color=f"rgba({rgb},0.8)", width=1, dash="dash"), layer="below")
            fig.add_annotation(x=x1, y=z["alto"], xanchor="right", yanchor="bottom", showarrow=False, font=dict(size=10, color=f"rgb({rgb})"),
                               text=f"{etiqueta} {z['bajo']}–{z['alto']}", row=1, col=1)
    for nivel in (a.get("redondos") or {}).get("arriba"), (a.get("redondos") or {}).get("abajo"):
        if nivel is None:
            continue
        fig.add_hline(y=nivel, line_color="rgba(200,200,220,0.18)", line_width=1, row=1, col=1,
                      annotation_text=f"{nivel:g}", annotation_position="top left", annotation_font=dict(size=9, color="#7f8da3"))
    lt = a.get("linea_tendencia")
    if lt:
        fig.add_trace(go.Scatter(x=[lt["fecha1"], lt["fecha2"]], y=[lt["precio1"], lt["precio2"]], mode="lines",
                                 name=f"Línea de tendencia ({lt['tipo']}, referencia)", line=dict(color="#9aa7bd", width=1.2, dash="dot")), row=1, col=1)
    q = a.get("quiebre")
    if q:
        fig.add_hline(y=q["nivel"], line_dash="dashdot", line_color="#ffb300" if q["con_volumen"] else "#8a97ad", line_width=1, row=1, col=1,
                      annotation_text=f"{q['tipo']}" + ("" if q["con_volumen"] else " (sin vol.)"), annotation_position="bottom left",
                      annotation_font=dict(size=10, color="#ffb300"))
    rt = a.get("retest")
    if rt:
        fig.add_annotation(x=v.index[-1], y=rt["zona"][1] if rt["direccion"] == "ALCISTA" else rt["zona"][0], text=f"Ruptura y retesteo ({rt['direccion'].lower()})",
                           showarrow=True, arrowhead=2, ax=-40, ay=40 if rt["direccion"] == "ALCISTA" else -40, font=dict(size=10, color="#ffb300"), row=1, col=1)
    pl = plan or ({"stop": a["escenario_b"]["stop"], "tp1": (a["escenario_b"]["objetivos"] or [None])[0],
                   "tp2": (a["escenario_b"]["objetivos"] + [None, None])[1]} if a["veredicto"] == "COMPRAR" and a.get("escenario_b") else None)
    if pl:
        for clave, nombre, col in (("stop", "STOP", "#ff5470"), ("tp1", "TP1", "#26d07c"), ("tp2", "TP2", "#26d07c")):
            if pl.get(clave):
                fig.add_hline(y=pl[clave], line_dash="longdash", line_color=col, line_width=1.5, row=1, col=1,
                              annotation_text=f"{nombre} {pl[clave]}", annotation_position="top right", annotation_font=dict(size=10, color=col))
    for f, nivel in a.get("fibonacci", {}).get("niveles", {}).items():
        fig.add_hline(y=nivel, line_dash="dot", line_color="rgba(160,170,190,0.45)", line_width=1, row=1, col=1,
                      annotation_text=f"Fib {f * 100:.1f}%", annotation_position="bottom right",
                      annotation_font=dict(size=9, color="#8a97ad"))
    if a["gatillo_up"]:
        fig.add_hline(y=a["gatillo_up"], line_dash="dot", line_color="#ffb300", row=1, col=1,
                      annotation_text=f"GATILLO {a['gatillo_up']}", annotation_position="top right", annotation_font_color="#ffb300")

    # máximo y escenarios (flechas con los precios reales)
    fig.add_annotation(x=fecha_max, y=a["maximo"], text=f"Máximo {a['maximo']}", showarrow=True, arrowhead=2,
                       ax=0, ay=-30, font=dict(color="#ff8a8a", size=11), row=1, col=1)
    mitad = futuras[len(futuras) // 2]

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
                       text=(f"{ticker} · {NOMBRE_MARCO.get(marco, marco)} · cierre {a['fecha']}: {a['precio']} USD · {a['caida_desde_maximo']:+.0f}% desde máx. · "
                             f"tendencia {a['tendencia'].lower()}"
                             + (f" (sem. {a['semanal'].lower()})" if a['semanal'] != "N/D" else "") + f" · RSI {a['rsi']:.0f} · "
                             f"puntaje {a['puntaje']:+d} ({a['conviccion']})"), font=dict(size=12, color="#c9d3e3"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#060b12", plot_bgcolor="#0b1220", height=640,
                      xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=60, b=70),
                      legend=dict(orientation="h", y=-0.07),
                      xaxis2=dict(range=[x0, futuro]))
    if marco in ("4h", "1h", "15m"):             # ocultar noches, fines de semana y días sin negociación
        presentes = set(pd.DatetimeIndex(v.index).normalize())
        faltan = [str(x.date()) for x in pd.bdate_range(v.index[0].normalize(), v.index[-1].normalize()) if x not in presentes]
        cortes = [dict(bounds=["sat", "mon"]), dict(bounds=[16, 9.5], pattern="hour")]
        if faltan:
            cortes.append(dict(values=faltan))
        fig.update_xaxes(rangebreaks=cortes)
    fig.add_annotation(xref="paper", yref="paper", x=0, y=-0.17, xanchor="left", showarrow=False,
                       text="Análisis por reglas sobre datos del marco indicado. Criterio técnico, sin ventaja estadística demostrada; no es una orden.",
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
            "ticker": ticker.upper(), "evento": evento, "direccion": direccion, "severidad": f"puntaje {a.get('puntaje', 0):+d}",
            "confluencia": False, "plan_valido": plan["valido"], "veredicto": a["veredicto"], "precio_ref": plan["entrada"],
            "entrada": plan["entrada"], "stop": plan["stop"], "objetivo": plan["objetivo"]}
