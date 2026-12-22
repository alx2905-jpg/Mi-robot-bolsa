"""Análisis en varios marcos temporales (1M, D1, 4H, 1H, 15m) y síntesis «de arriba hacia abajo» para buscar
momentos de entrada.

Lógica (como la usa un operador técnico):
  1. SESGO MAYOR (1M + D1): ¿a favor de qué lado conviene operar?
  2. SETUP (4H): ¿el precio está en una zona de interés (retroceso a soporte) o con la tendencia del marco a favor?
  3. GATILLO (1H y 15m): ¿hay confirmación de giro o de continuación en los marcos cortos?
Solo cuando los tres niveles coinciden aparece «ENTRADA POSIBLE». Es criterio técnico: los marcos cortos tienen más
ruido y más costo por operación, y el backtest diario no encontró ventaja; no hay evidencia de que los intradía sí.
"""
from __future__ import annotations

import math

import pandas as pd

import alertas
import analista_grafico as ag
from registro import logger

MARCOS = ("1mo", "1w", "1d", "4h", "1h", "15m")
# marco -> (intervalo de yfinance, periodo, remuestreo). El 4H no existe en Yahoo: se arma con velas de 1 hora.
CONFIG_DESCARGA = {"1mo": ("1mo", "10y", None), "1w": ("1wk", "5y", None), "1d": ("1d", "2y", None), "4h": ("1h", "6mo", "4h"),
                   "1h": ("1h", "3mo", None), "15m": ("15m", "30d", None)}
DURACION = {"15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4)}
NY = "America/New_York"


def a_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Velas de 4 horas ancladas a la apertura de Nueva York (9:30–13:30 y 13:30–16:00)."""
    d = df_1h.dropna(subset=["Open", "High", "Low", "Close"])
    if d.empty:
        return d
    idx = d.index.tz_convert(NY) if d.index.tz is not None else d.index
    d = d.copy()
    d.index = idx
    out = d.resample("4h", offset="9h30min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last",
                                                    "Volume": "sum"})
    return out.dropna(subset=["Open"])


def descargar_marco(ticker: str, marco: str) -> pd.DataFrame:
    import yfinance as yf
    intervalo, periodo, remuestreo = CONFIG_DESCARGA[marco]
    df = yf.Ticker(ticker).history(period=periodo, interval=intervalo, auto_adjust=True)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    return a_4h(df) if remuestreo == "4h" else df


def recortar_formacion(df: pd.DataFrame, marco: str, ahora: pd.Timestamp | None = None) -> pd.DataFrame:
    """Quita la última vela si todavía no cerró (para no analizar una vela a medias)."""
    if len(df) < 2:
        return df
    ahora = ahora or pd.Timestamp.now(tz=NY)
    ultima = pd.Timestamp(df.index[-1])
    if ultima.tzinfo is None:
        ultima = ultima.tz_localize(NY)
    if marco == "1mo":
        return df.iloc[:-1] if (ultima.year, ultima.month) == (ahora.year, ahora.month) else df
    if marco == "1w":                                       # la semana en curso no está cerrada
        lunes = lambda t: (t.normalize() - pd.Timedelta(days=t.weekday())).tz_localize(None) if t.tzinfo else t.normalize() - pd.Timedelta(days=t.weekday())
        return df.iloc[:-1] if lunes(ultima) == lunes(ahora) else df
    if marco == "1d":
        return df.iloc[:-1] if alertas.hay_vela_en_formacion(df) else df
    fin = min(ultima + DURACION[marco], ultima.normalize() + pd.Timedelta(hours=16))   # no pasa del cierre de las 16:00
    return df.iloc[:-1] if ahora < fin else df


def analizar_marcos(ticker: str, df_diario: pd.DataFrame, contexto: dict | None = None, marcos=MARCOS,
                    descargar=descargar_marco) -> dict:
    """Devuelve {marco: {'df': datos recortados, 'a': análisis}}; los marcos sin datos quedan con 'error'."""
    res: dict[str, dict] = {}
    for m in marcos:
        try:
            df = df_diario if m == "1d" else descargar(ticker, m)
            df = recortar_formacion(df, m)
            a = ag.analizar(df, contexto, marco=m)
            res[m] = {"df": df, "a": a} if a.get("ok") else {"error": a.get("motivo", "sin datos suficientes")}
        except Exception as e:
            logger.warning("analizar_marcos %s %s: %s: %s", ticker, m, type(e).__name__, e)
            res[m] = {"error": f"no se pudo descargar o analizar ({type(e).__name__})"}
    return res


# --------------------------------------------------------------- síntesis
def _ok(res: dict, m: str) -> dict | None:
    r = res.get(m)
    return r["a"] if r and "a" in r else None


def _vela_cerrada_alcista(a: dict | None) -> bool:
    return bool(a) and a["vela_signo"] > 0 and (a["cerca_soporte"] or bool(a.get("retest")))


def sintetizar(res: dict) -> dict:
    """Paso 1 del método (top-down): sesgo = semanal + diario (la mensual puede vetar); setup en 4H (zona o retesteo);
    gatillo = vela de rechazo CERRADA en 1H o 15m."""
    mo, w, d1, h4, h1, m15 = (_ok(res, m) for m in ("1mo", "1w", "1d", "4h", "1h", "15m"))
    if d1 is None:
        return {"sesgo": "N/D", "momento": "SIN DATOS: no se pudo analizar el marco diario", "setup": False, "gatillo": False,
                "alineados": 0, "total": 0, "detalle": [], "notas": []}
    mayores = [x["tendencia"] for x in (w, d1) if x]
    if all(t == "ALCISTA" for t in mayores) and (mo is None or mo["tendencia"] != "BAJISTA"):
        sesgo = "ALCISTA"
    elif all(t == "BAJISTA" for t in mayores) and (mo is None or mo["tendencia"] != "ALCISTA"):
        sesgo = "BAJISTA"
    elif d1["tendencia"] == "ALCISTA" and w is None and (mo is None or mo["tendencia"] != "BAJISTA"):
        sesgo = "ALCISTA"
    elif d1["tendencia"] == "BAJISTA" and w is None and (mo is None or mo["tendencia"] != "ALCISTA"):
        sesgo = "BAJISTA"
    else:
        sesgo = "NEUTRAL"

    setup = bool(h4) and (h4["cerca_soporte"] or bool(h4.get("retest") and h4["retest"]["direccion"] == "ALCISTA") or h4["puntaje"] >= 2)
    gatillo = _vela_cerrada_alcista(h1) or _vela_cerrada_alcista(m15)
    if h1 is not None and m15 is not None and gatillo:
        gatillo = (h1["puntaje"] >= 1 or m15["puntaje"] >= 1)

    notas = []
    if sesgo == "ALCISTA":
        if setup and gatillo:
            momento = "ENTRADA POSIBLE (compra)"
        elif setup:
            momento = "VIGILAR: hay setup en 4H, falta vela de gatillo cerrada en 1H/15m"
        else:
            momento = "ESPERAR: sesgo alcista, pero sin retroceso a zona ni retesteo en 4H"
    elif sesgo == "BAJISTA":
        momento = "NO COMPRAR: sesgo bajista en 1S/D1"
    else:
        momento = "ESPERAR: 1S y D1 no están alineados"
    puntajes = {m: _ok(res, m)["puntaje"] for m in MARCOS if _ok(res, m)}
    alineados = sum(1 for p in puntajes.values() if (p > 0 if sesgo == "ALCISTA" else p < 0 if sesgo == "BAJISTA" else False))
    for m, nombre in (("1w", "1S"), ("4h", "4H"), ("1h", "1H")):
        if _ok(res, m) is None:
            notas.append(f"sin datos de {nombre}")
    return {"sesgo": sesgo, "momento": momento, "setup": setup, "gatillo": gatillo, "alineados": alineados,
            "total": len(puntajes), "detalle": [], "notas": notas}


def plan_entrada(res: dict, sintesis: dict, capital: float, riesgo_pct: float) -> dict | None:
    """Plan para ENTRADA POSIBLE o VIGILAR. Entrada = último cierre del marco corto; stop = invalidación (bajo la zona
    o el mínimo de la vela de rechazo, el que esté más abajo) − 0,25 ATR; TP1/TP2 = primera y segunda zona de liquidez
    por encima; válido solo si R:R a TP1 ≥ 2."""
    if not sintesis["momento"].startswith(("ENTRADA", "VIGILAR")):
        return None
    corto = _ok(res, "15m") or _ok(res, "1h")
    ref = _ok(res, "1h") or corto
    if not corto or not ref:
        return None
    entrada = corto["precio"]
    soportes = [z for m in ("1h", "4h") if (a := _ok(res, m)) for z in a["soportes"] + a.get("demanda", []) if z["bajo"] < entrada]
    if not soportes:
        return {"valido": False, "motivo": "no hay soporte reconocible debajo del precio para ubicar el stop"}
    cercano = max(soportes, key=lambda z: z["alto"])
    base = cercano["bajo"]
    for m in ("15m", "1h"):                                          # mínimo de la vela de rechazo, si fue alcista
        a = _ok(res, m)
        if a and a["vela_signo"] > 0:
            base = min(base, a["vela_low"])
    stop = round(base - 0.25 * ref["atr"], 2)
    resist = sorted({z["bajo"] for m in ("4h", "1d") if (a := _ok(res, m)) for z in a["resistencias"] + a.get("oferta", []) if z["bajo"] > entrada})
    tp1, tp2 = (resist + [None, None])[:2]
    riesgo = entrada - stop
    if riesgo <= 0:
        return {"valido": False, "motivo": "el stop quedó por encima de la entrada"}
    rr = round((tp1 - entrada) / riesgo, 2) if tp1 else None
    acciones = int((max(capital, 0) * max(riesgo_pct, 0) / 100.0) // riesgo)
    acciones = max(min(acciones, int(max(capital, 0) // entrada)), 0)
    valido = acciones >= 1 and (rr or 0) >= alertas.RR_MINIMO
    motivo = "" if valido else ("el riesgo permitido no alcanza para 1 acción" if acciones < 1
                                else "relación riesgo/beneficio menor a 2: se descarta" if rr else "no hay objetivo claro por encima")
    return {"valido": valido, "entrada": entrada, "stop": stop, "objetivo": tp1, "tp1": tp1, "tp2": tp2, "rr": rr,
            "acciones": acciones, "riesgo_usd": round(acciones * riesgo, 2), "posicion_usd": round(acciones * entrada, 2),
            "motivo": motivo, "soporte": [cercano["bajo"], cercano["alto"]]}


# ---------------------------------------------------------------- opciones
def evaluar_opciones(res: dict, sintesis: dict, dias_vencimiento: int, plan: dict | None = None) -> dict:
    """Guía técnica para opciones (método quirúrgico). No elige contrato: dice si el gráfico justifica CALL/PUT, si el
    objetivo es alcanzable antes del vencimiento y dónde salir según el gráfico. Alcance: ATR diario · √días (heurística)."""
    d1, h1, m15 = _ok(res, "1d"), _ok(res, "1h"), _ok(res, "15m")
    if d1 is None:
        return {"veredicto": "SIN DATOS", "direccion": None, "checklist": [], "bloqueos": ["no hay análisis diario"]}
    direccion = {"ALCISTA": "CALL", "BAJISTA": "PUT"}.get(sintesis["sesgo"])
    ejec = h1 or m15 or d1
    precio = ejec["precio"]
    checklist, bloqueos = [], []

    def item(nombre, ok, detalle, bloquea=False):
        checklist.append({"paso": nombre, "ok": ok, "detalle": detalle})
        if bloquea and ok is False:
            bloqueos.append(nombre)

    item("1. Dirección alineada (1S/D1 → 1H/15m)", direccion is not None, f"sesgo {sintesis['sesgo'].lower()}" +
         (f" → {direccion}" if direccion else ": sin dirección clara, no se compra prima"), True)
    if direccion is None:
        return {"veredicto": "NO OPERAR OPCIONES", "direccion": None, "checklist": checklist, "bloqueos": bloqueos,
                "salida": None, "tp": None, "alcance": None}
    sube = direccion == "CALL"
    cat = []
    if d1.get("squeeze") or ejec.get("squeeze"):
        cat.append("compresión (squeeze)")
    rt = d1.get("retest") or ejec.get("retest")
    if rt and (rt["direccion"] == ("ALCISTA" if sube else "BAJISTA")):
        cat.append("ruptura y retesteo")
    rd = d1.get("redondos") or {}
    if rd.get("pegado"):
        cat.append(f"número redondo cerca ({rd['abajo' if sube else 'arriba']})")
    item("2. Catalizador técnico", bool(cat), ", ".join(cat) if cat else "sin squeeze, retesteo ni nivel redondo: el mercado lateral se come la prima (theta)")

    zona_ok = ejec["cerca_soporte"] if sube else ejec["cerca_resistencia"]
    item("3. No está en «tierra de nadie»", zona_ok or bool(rt), "en zona de interés" if zona_ok or rt else "precio entre zonas: esperar retroceso o quiebre confirmado", True)

    # objetivo técnico y alcance
    objetivos = sorted({z["bajo"] for m in ("1h", "4h", "1d") if (a := _ok(res, m)) for z in a["resistencias"] + a.get("oferta", []) if z["bajo"] > precio}) if sube \
        else sorted({z["alto"] for m in ("1h", "4h", "1d") if (a := _ok(res, m)) for z in a["soportes"] + a.get("demanda", []) if z["alto"] < precio}, reverse=True)
    objetivo = objetivos[0] if objetivos else None
    atr_d = d1["atr"]
    alcance = None
    if objetivo is None:
        item("4. Objetivo alcanzable antes del vencimiento", False, "no hay zona clara hacia donde ir", True)
    else:
        dist = abs(objetivo - precio)
        dias_min = max(1, math.ceil((dist / atr_d) ** 2)) if atr_d > 0 else None
        alcance = {"objetivo": objetivo, "distancia": round(dist, 2), "dias_minimos": dias_min,
                   "strike_max": round(precio + 0.5 * dist if sube else precio - 0.5 * dist, 2)}
        item("4. Objetivo alcanzable antes del vencimiento", bool(dias_min and dias_min <= dias_vencimiento),
             f"objetivo {objetivo} a {dist:.2f} (ATR diario {atr_d}); alcanzable en ~{dias_min} días, vencimiento en {dias_vencimiento}", True)

    pico = (ejec.get("vol_rel") or 0) >= met_vol_pico()
    item("5. Pico de volumen en la vela clave", pico, f"volumen relativo {ejec.get('vol_rel')}" + ("" if pico else " (se pide ≥ 1,5)"))
    diverg_contra = d1["divergencia"] == (-1 if sube else 1) or ejec["divergencia"] == (-1 if sube else 1)
    item("6. RSI sin divergencia en contra", not diverg_contra, "divergencia en contra: evitar" if diverg_contra else "sin divergencia en contra")
    rr = plan.get("rr") if plan else None
    item("7. R:R del gráfico ≥ 2", None if rr is None else rr >= alertas.RR_MINIMO, f"R:R {rr}" if rr else "sin plan de acciones calculado")

    fallos = [c for c in checklist if c["ok"] is False]
    if bloqueos:
        veredicto = "NO OPERAR OPCIONES"
    elif not fallos and cat and sintesis["momento"].startswith("ENTRADA"):
        veredicto = f"{direccion} CANDIDATA"
    else:
        veredicto = f"{direccion}: VIGILAR"
    ref_stop = (plan or {}).get("stop")
    marco_stop = "15m" if m15 else "1H"
    salida = (f"cierre de vela {marco_stop} {'por debajo' if sube else 'por encima'} de {ref_stop}" if ref_stop else
              f"cierre de vela {marco_stop} fuera de la zona de invalidación") + " (no por % de la prima)"
    tp = {"tp1": objetivo, "regla": "en TP1 cierra parciales o mueve el stop a punto de equilibrio; deja correr hasta TP2 solo con el stop protegido"}
    return {"veredicto": veredicto, "direccion": direccion, "checklist": checklist, "bloqueos": bloqueos, "salida": salida,
            "tp": tp, "alcance": alcance, "dias_vencimiento": dias_vencimiento}


def met_vol_pico() -> float:
    import metodologia
    return metodologia.VOL_PICO


# ---------------------------------------------------------------- registro
def fila_registro(ticker: str, df_diario: pd.DataFrame, sint: dict, plan: dict | None, estado: dict, hoy=None) -> dict | None:
    """Fila para el registro hacia adelante cuando hay ENTRADA POSIBLE con plan válido (R:R ≥ 2) y no se repitió hace poco.
    La validación posterior usa velas diarias: es una medición aproximada de entradas que se decidieron en marcos cortos."""
    if not sint["momento"].startswith("ENTRADA") or not plan or not plan.get("valido"):
        return None
    evento, direccion = "MULTIMARCO_ENTRADA", "ALCISTA"
    fecha_senal = alertas.fecha_ultima_vela_cerrada(df_diario)
    nueva, _ = alertas.es_nueva(estado, ticker, evento, direccion, fecha_senal, hoy)
    if not nueva:
        return None
    alertas.marcar_avisada(estado, ticker, evento, direccion, fecha_senal, hoy)
    return {"id": alertas.clave_alerta(ticker, evento, direccion, fecha_senal),
            "fecha_alerta": pd.Timestamp.now().isoformat(timespec="minutes"), "fecha_senal": fecha_senal.isoformat(),
            "ticker": ticker.upper(), "evento": evento, "direccion": direccion,
            "severidad": f"{sint['alineados']}/{sint['total']} marcos", "confluencia": False, "plan_valido": True,
            "veredicto": "ENTRADA POSIBLE", "precio_ref": plan["entrada"], "entrada": plan["entrada"], "stop": plan["stop"],
            "objetivo": plan["tp1"]}
