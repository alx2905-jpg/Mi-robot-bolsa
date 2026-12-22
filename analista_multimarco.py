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

import pandas as pd

import alertas
import analista_grafico as ag
from registro import logger

MARCOS = ("1mo", "1d", "4h", "1h", "15m")
# marco -> (intervalo de yfinance, periodo, remuestreo). El 4H no existe en Yahoo: se arma con velas de 1 hora.
CONFIG_DESCARGA = {"1mo": ("1mo", "10y", None), "1d": ("1d", "2y", None), "4h": ("1h", "6mo", "4h"),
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


def sintetizar(res: dict) -> dict:
    """Sesgo mayor + setup + gatillo -> momento de entrada."""
    mo, d1, h4, h1, m15 = (_ok(res, m) for m in ("1mo", "1d", "4h", "1h", "15m"))
    if d1 is None:
        return {"sesgo": "N/D", "momento": "SIN DATOS: no se pudo analizar el marco diario", "setup": False, "gatillo": False,
                "alineados": 0, "total": 0, "detalle": []}
    if d1["tendencia"] == "ALCISTA" and (mo is None or mo["tendencia"] != "BAJISTA"):
        sesgo = "ALCISTA"
    elif d1["tendencia"] == "BAJISTA" and (mo is None or mo["tendencia"] != "ALCISTA"):
        sesgo = "BAJISTA"
    else:
        sesgo = "NEUTRAL"

    setup = bool(h4) and (h4["cerca_soporte"] or h4["puntaje"] >= 2)
    if h1 is None:
        gatillo = False
    else:
        corto_ok = m15 is None or m15["puntaje"] >= 1 or m15["vela_signo"] > 0
        gatillo = h1["puntaje"] >= 2 and corto_ok

    detalle, notas = [], []
    if sesgo == "ALCISTA":
        if setup and gatillo:
            momento = "ENTRADA POSIBLE (compra)"
        elif setup:
            momento = "VIGILAR: hay setup en 4H, falta gatillo en 1H/15m"
        else:
            momento = "ESPERAR: sesgo alcista, pero sin retroceso a soporte en 4H"
    elif sesgo == "BAJISTA":
        momento = "NO COMPRAR: sesgo bajista en D1/1M"
    else:
        momento = "ESPERAR: D1 y 1M no están alineados"

    puntajes = {m: _ok(res, m)["puntaje"] for m in MARCOS if _ok(res, m)}
    alineados = sum(1 for p in puntajes.values() if (p > 0 if sesgo == "ALCISTA" else p < 0 if sesgo == "BAJISTA" else False))
    if h4 is None:
        notas.append("sin datos de 4H")
    if h1 is None:
        notas.append("sin datos de 1H")
    return {"sesgo": sesgo, "momento": momento, "setup": setup, "gatillo": gatillo, "alineados": alineados,
            "total": len(puntajes), "detalle": detalle, "notas": notas}


def plan_entrada(res: dict, sintesis: dict, capital: float, riesgo_pct: float) -> dict | None:
    """Plan mecánico para ENTRADA POSIBLE o VIGILAR: entrada = último cierre del marco más corto disponible,
    stop bajo el soporte más cercano de 1H/4H, objetivo = primera resistencia por encima en 4H/D1."""
    if not sintesis["momento"].startswith(("ENTRADA", "VIGILAR")):
        return None
    corto = _ok(res, "15m") or _ok(res, "1h")
    ref = _ok(res, "1h") or corto
    if not corto or not ref:
        return None
    entrada = corto["precio"]
    soportes = [z for m in ("1h", "4h") if (a := _ok(res, m)) for z in a["soportes"] if z["bajo"] < entrada]
    if not soportes:
        return {"valido": False, "motivo": "no hay soporte reconocible debajo del precio para ubicar el stop"}
    cercano = max(soportes, key=lambda z: z["alto"])
    stop = round(cercano["bajo"] - 0.25 * ref["atr"], 2)
    resist = sorted(z["bajo"] for m in ("4h", "1d") if (a := _ok(res, m)) for z in a["resistencias"] if z["bajo"] > entrada)
    objetivo = resist[0] if resist else None
    riesgo = entrada - stop
    if riesgo <= 0:
        return {"valido": False, "motivo": "el stop quedó por encima de la entrada"}
    rr = round((objetivo - entrada) / riesgo, 2) if objetivo else None
    acciones = int((max(capital, 0) * max(riesgo_pct, 0) / 100.0) // riesgo)
    acciones = max(min(acciones, int(max(capital, 0) // entrada)), 0)
    valido = acciones >= 1 and (rr or 0) >= alertas.RR_MINIMO
    motivo = "" if valido else ("el riesgo permitido no alcanza para 1 acción" if acciones < 1
                                else "relación riesgo/beneficio menor a 2" if rr else "no hay objetivo claro por encima")
    return {"valido": valido, "entrada": entrada, "stop": stop, "objetivo": objetivo, "rr": rr, "acciones": acciones,
            "riesgo_usd": round(acciones * riesgo, 2), "posicion_usd": round(acciones * entrada, 2), "motivo": motivo,
            "soporte": [cercano["bajo"], cercano["alto"]]}
