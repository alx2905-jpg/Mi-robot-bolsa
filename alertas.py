"""Agente de alertas con memoria (100 % determinístico, sin IA).

Responsabilidades:
  1. Decidir si una estructura detectada es una ALERTA candidata (evento SMC/CRT con dirección).
  2. Recordar lo ya avisado (archivo de estado) para no repetir la misma señal en cada corrida.
  3. Calcular un plan de operación (entrada, stop, objetivo, relación riesgo/beneficio, tamaño).
  4. Evaluar el contexto (tendencia de SPY, VIX, resultados trimestrales cercanos).
  5. Redactar un mensaje corto y honesto para WhatsApp.

Nunca dice "compre": etiqueta PLAN CUMPLE REGLAS o SOLO INFORMATIVA (ninguna implica ventaja: los backtests no la encontraron). La decisión es de la persona.
"""
from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from agente_estructura import _atr, hay_vela_en_formacion
from registro import logger

DIRECTORIO_DATOS = Path(os.environ.get("DATOS_DIR", "datos"))
ARCHIVO_ESTADO = "estado_alertas.json"

VEREDICTO_OK = "PLAN CUMPLE REGLAS"          # antes "CANDIDATA A REVISAR": no sugiere ventaja demostrada
VEREDICTO_OK_ANTIGUO = "CANDIDATA A REVISAR"
ENFRIAMIENTO_DIAS = 5        # misma acción + evento + dirección: no se repite antes de estos días
RETENCION_DIAS = 30          # el estado olvida avisos más viejos que esto
ATR_STOP_MULT = 1.5          # stop por defecto = entrada ∓ 1.5·ATR
ATR_MARGEN_NIVEL = 0.25      # margen más allá del soporte/resistencia usado como stop
RR_MINIMO = 2.0
MAX_POSICION_PCT_CAPITAL = 100.0   # sin apalancamiento: la posición no excede el capital
DIAS_BLACKOUT_EARNINGS = 7
VIX_ALTO = 30.0


# ------------------------------------------------------------------ eventos
def fecha_ultima_vela_cerrada(df: pd.DataFrame) -> date:
    """Fecha de la última vela diaria ya cerrada (descarta la de hoy si sigue en formación)."""
    i = -2 if (hay_vela_en_formacion(df) and len(df) > 1) else -1
    return pd.Timestamp(df.index[i]).date()


def evento_candidato(est: dict) -> dict | None:
    """Devuelve {evento, direccion, severidad, confluencia} si la estructura merece alerta; si no, None."""
    evento = est.get("evento_smc", "NINGUNO")
    direccion = est.get("tipo_alerta", "NEUTRAL")
    if evento in (None, "", "NINGUNO") or direccion not in ("ALCISTA", "BAJISTA"):
        return None
    return {"evento": evento, "direccion": direccion, "severidad": est.get("severidad", "INFO"),
            "confluencia": bool(est.get("confluencia", False))}


def clave_alerta(ticker: str, evento: str, direccion: str, fecha_senal: date) -> str:
    return f"{ticker.upper()}|{evento}|{direccion}|{fecha_senal.isoformat()}"


# ------------------------------------------------------------------ memoria
def cargar_estado(directorio: Path | str | None = None) -> dict:
    ruta = Path(directorio or DIRECTORIO_DATOS) / ARCHIVO_ESTADO
    try:
        with open(ruta, "r", encoding="utf-8") as f:
            datos = json.load(f)
        return datos if isinstance(datos, dict) and "avisadas" in datos else {"avisadas": {}}
    except FileNotFoundError:
        return {"avisadas": {}}
    except Exception as e:
        logger.warning("cargar_estado: %s: %s", type(e).__name__, e)
        return {"avisadas": {}}


def guardar_estado(estado: dict, directorio: Path | str | None = None) -> None:
    carpeta = Path(directorio or DIRECTORIO_DATOS)
    carpeta.mkdir(parents=True, exist_ok=True)
    tmp = carpeta / (ARCHIVO_ESTADO + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(estado, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, carpeta / ARCHIVO_ESTADO)


def podar_estado(estado: dict, hoy: date) -> dict:
    corte = hoy - timedelta(days=RETENCION_DIAS)
    estado["avisadas"] = {k: v for k, v in estado.get("avisadas", {}).items()
                          if _a_fecha(v.get("fecha_aviso")) is None or _a_fecha(v["fecha_aviso"]) >= corte}
    return estado


def _a_fecha(s) -> date | None:
    try:
        return date.fromisoformat(str(s)[:10])
    except Exception:
        return None


def es_nueva(estado: dict, ticker: str, evento: str, direccion: str, fecha_senal: date,
             hoy: date | None = None) -> tuple[bool, str]:
    """True si la alerta no se avisó antes y no está dentro del enfriamiento de otra igual."""
    hoy = hoy or date.today()
    clave = clave_alerta(ticker, evento, direccion, fecha_senal)
    avisadas = estado.get("avisadas", {})
    if clave in avisadas:
        return False, "ya avisada"
    prefijo = f"{ticker.upper()}|{evento}|{direccion}|"
    for k, v in avisadas.items():
        if k.startswith(prefijo):
            f_aviso = _a_fecha(v.get("fecha_aviso"))
            if f_aviso and (hoy - f_aviso).days < ENFRIAMIENTO_DIAS:
                return False, f"enfriamiento ({ENFRIAMIENTO_DIAS} días) por aviso del {f_aviso}"
    return True, "nueva"


def marcar_avisada(estado: dict, ticker: str, evento: str, direccion: str, fecha_senal: date,
                   hoy: date | None = None) -> None:
    hoy = hoy or date.today()
    estado.setdefault("avisadas", {})[clave_alerta(ticker, evento, direccion, fecha_senal)] = {
        "fecha_aviso": hoy.isoformat()}


# --------------------------------------------------------------------- plan
def plan_operacion(df: pd.DataFrame, direccion: str, soporte: float, resistencia: float,
                   capital: float, riesgo_pct: float, rr_min: float = RR_MINIMO) -> dict:
    """Plan mecánico sobre la última vela CERRADA.

    Entrada = cierre de esa vela. Stop = más allá del nivel contrario (si queda a una distancia razonable:
    entre 0.5 y 3 ATR) o 1.5 ATR. Objetivo = nivel opuesto si da al menos rr_min; si no, 2R."""
    d = df.iloc[:-1] if (hay_vela_en_formacion(df) and len(df) > 1) else df
    entrada = float(d["Close"].iloc[-1])
    atr = float(_atr(d))
    vacio = {"valido": False, "entrada": round(entrada, 2), "stop": None, "objetivo": None, "rr": None,
             "acciones": 0, "riesgo_usd": 0.0, "posicion_usd": 0.0, "atr": round(atr, 4), "motivo": ""}
    if direccion not in ("ALCISTA", "BAJISTA") or not (entrada > 0) or not (atr > 0) or math.isnan(atr):
        vacio["motivo"] = "datos insuficientes para el plan"
        return vacio

    largo = direccion == "ALCISTA"
    nivel_stop = soporte if largo else resistencia
    stop = None
    if nivel_stop and nivel_stop > 0:
        cand = nivel_stop - ATR_MARGEN_NIVEL * atr if largo else nivel_stop + ATR_MARGEN_NIVEL * atr
        dist = (entrada - cand) if largo else (cand - entrada)
        if 0.5 * atr <= dist <= 3.0 * atr:
            stop = cand
    if stop is None:
        stop = entrada - ATR_STOP_MULT * atr if largo else entrada + ATR_STOP_MULT * atr
    riesgo_acc = abs(entrada - stop)
    if riesgo_acc <= 0:
        vacio["motivo"] = "stop inválido"
        return vacio

    nivel_obj = resistencia if largo else soporte
    objetivo = None
    if nivel_obj and nivel_obj > 0:
        ganancia = (nivel_obj - entrada) if largo else (entrada - nivel_obj)
        if ganancia / riesgo_acc >= rr_min:
            objetivo = nivel_obj
    if objetivo is None:
        objetivo = entrada + rr_min * riesgo_acc if largo else entrada - rr_min * riesgo_acc
        origen_obj = f"{rr_min:.0f}R (no hay nivel que dé R:R ≥ {rr_min:.0f})"
    else:
        origen_obj = "nivel opuesto"
    rr = abs(objetivo - entrada) / riesgo_acc

    riesgo_usd = max(capital, 0.0) * max(riesgo_pct, 0.0) / 100.0
    acciones = int(riesgo_usd // riesgo_acc)
    tope = int((max(capital, 0.0) * MAX_POSICION_PCT_CAPITAL / 100.0) // entrada)
    acciones = max(min(acciones, tope), 0)
    valido = acciones >= 1 and rr >= rr_min - 1e-9
    motivo = "" if valido else ("el riesgo permitido no alcanza para 1 acción" if acciones < 1
                                else f"R:R {rr:.2f} < {rr_min:.1f}")
    return {"valido": valido, "entrada": round(entrada, 2), "stop": round(stop, 2), "objetivo": round(objetivo, 2),
            "rr": round(rr, 2), "acciones": acciones, "riesgo_usd": round(acciones * riesgo_acc, 2),
            "posicion_usd": round(acciones * entrada, 2), "atr": round(atr, 4),
            "origen_objetivo": origen_obj, "motivo": motivo}


# ----------------------------------------------------------------- contexto
def tendencia_spy(spy: pd.DataFrame | None) -> str:
    """'ALCISTA' si el último cierre está sobre su EMA50, 'BAJISTA' si está debajo, 'N/D' sin datos."""
    try:
        if spy is None or len(spy) < 55:
            return "N/D"
        c = spy["Close"]
        return "ALCISTA" if float(c.iloc[-1]) > float(c.ewm(span=50, adjust=False).mean().iloc[-1]) else "BAJISTA"
    except Exception as e:
        logger.warning("tendencia_spy: %s: %s", type(e).__name__, e)
        return "N/D"


def nivel_vix(vix: pd.DataFrame | None) -> float | None:
    try:
        return None if vix is None or vix.empty else round(float(vix["Close"].iloc[-1]), 1)
    except Exception:
        return None


def dias_a_earnings(ticker: str, hoy: date | None = None) -> int | None:
    """Días hasta los próximos resultados trimestrales (None si no se conoce). Requiere red."""
    hoy = hoy or date.today()
    try:
        import yfinance as yf
        cal = yf.Ticker(ticker).calendar
        fechas = cal.get("Earnings Date") if isinstance(cal, dict) else None
        proximas = [pd.Timestamp(f).date() for f in (fechas or []) if pd.Timestamp(f).date() >= hoy]
        return (min(proximas) - hoy).days if proximas else None
    except Exception as e:
        logger.warning("dias_a_earnings %s: %s: %s", ticker, type(e).__name__, e)
        return None


def obtener_contexto(descargar) -> dict:
    """Contexto común a todas las alertas de una corrida. `descargar(ticker)` devuelve el DataFrame diario."""
    spy = vix = None
    try:
        spy = descargar("SPY")
    except Exception as e:
        logger.warning("contexto SPY: %s: %s", type(e).__name__, e)
    try:
        vix = descargar("^VIX")
    except Exception as e:
        logger.warning("contexto VIX: %s: %s", type(e).__name__, e)
    return {"spy": tendencia_spy(spy), "vix": nivel_vix(vix)}


def evaluar_veredicto(direccion: str, plan: dict, contexto: dict, dias_earn: int | None) -> tuple[str, list[str]]:
    """PLAN CUMPLE REGLAS solo si: plan válido, mercado a favor, VIX sin pánico y sin earnings inminentes."""
    notas: list[str] = []
    ok = True
    if not plan.get("valido"):
        ok = False
        notas.append(f"plan no válido ({plan.get('motivo') or 'sin detalle'})")
    spy = contexto.get("spy", "N/D")
    if spy == "N/D":
        ok = False
        notas.append("tendencia de SPY desconocida")
    elif spy != direccion:
        ok = False
        notas.append(f"SPY {spy.lower()}: contra la dirección de la señal")
    vix = contexto.get("vix")
    if vix is not None and vix >= VIX_ALTO:
        ok = False
        notas.append(f"VIX alto ({vix})")
    if dias_earn is not None and dias_earn <= DIAS_BLACKOUT_EARNINGS:
        ok = False
        notas.append(f"resultados trimestrales en {dias_earn} día(s)")
    return (VEREDICTO_OK if ok else "SOLO INFORMATIVA"), notas


# ------------------------------------------------------------------ mensaje
def formatear_alerta(ticker: str, cand: dict, fecha_senal: date, plan: dict, contexto: dict,
                     dias_earn: int | None, veredicto: str, notas: list[str]) -> str:
    flecha = "▲" if cand["direccion"] == "ALCISTA" else "▼"
    conf = " + CONFLUENCIA" if cand.get("confluencia") else ""
    lineas = [f"{flecha} {ticker} {cand['direccion']} · {cand['evento']}{conf} ({fecha_senal:%d/%m})",
              f"Veredicto: {veredicto}"]
    if plan.get("stop") is not None:
        lado = "compra" if cand["direccion"] == "ALCISTA" else "venta en corto"
        lineas.append(f"Plan ({lado}): entrada ${plan['entrada']} · stop ${plan['stop']} · objetivo ${plan['objetivo']} "
                      f"· R:R {plan['rr']}")
        lineas.append(f"Tamaño: {plan['acciones']} acc (${plan['posicion_usd']:,.0f}) · riesgo ${plan['riesgo_usd']:,.0f}")
    vix = contexto.get("vix")
    lineas.append(f"Contexto: SPY {contexto.get('spy', 'N/D').lower()} · VIX {vix if vix is not None else 'N/D'}"
                  + (f" · earnings en {dias_earn}d" if dias_earn is not None else ""))
    if notas:
        lineas.append("Reparos: " + "; ".join(notas))
    return "\n".join(lineas)


def pie_evidencia(resumen: dict | None) -> str:
    """Línea final con la evidencia real acumulada (honestidad por defecto)."""
    base = "Backtest (20 activos, 12 años): sin ventaja demostrada en estas señales. "
    if not resumen or resumen.get("n", 0) == 0:
        return base + "Alertas reales cerradas: 0. NO es una recomendación."
    return (base + f"Alertas reales cerradas: {resumen['n']}, veredicto «{resumen['veredicto']}». "
            "NO es una recomendación.")


# --------------------------------------------------------------- orquestador
def procesar_ticker(ticker: str, df: pd.DataFrame, est: dict, estado: dict, contexto: dict,
                    capital: float, riesgo_pct: float, hoy: date | None = None,
                    dias_earn_fn=None) -> dict | None:
    """Si hay una alerta NUEVA devuelve {fila, mensaje} y la anota en `estado`; si no, None."""
    hoy = hoy or date.today()
    dias_earn_fn = dias_earn_fn or dias_a_earnings
    cand = evento_candidato(est)
    if cand is None:
        return None
    fecha_senal = fecha_ultima_vela_cerrada(df)
    nueva, _motivo = es_nueva(estado, ticker, cand["evento"], cand["direccion"], fecha_senal, hoy)
    if not nueva:
        return None
    plan = plan_operacion(df, cand["direccion"], est.get("soporte_clave", 0.0), est.get("resistencia_clave", 0.0),
                          capital, riesgo_pct)
    dias_earn = dias_earn_fn(ticker, hoy)
    veredicto, notas = evaluar_veredicto(cand["direccion"], plan, contexto, dias_earn)
    marcar_avisada(estado, ticker, cand["evento"], cand["direccion"], fecha_senal, hoy)
    mensaje = formatear_alerta(ticker, cand, fecha_senal, plan, contexto, dias_earn, veredicto, notas)
    fila = {"id": clave_alerta(ticker, cand["evento"], cand["direccion"], fecha_senal),
            "fecha_alerta": datetime.now().isoformat(timespec="minutes"), "fecha_senal": fecha_senal.isoformat(),
            "ticker": ticker.upper(), "evento": cand["evento"], "direccion": cand["direccion"],
            "severidad": cand["severidad"], "confluencia": cand["confluencia"], "plan_valido": plan["valido"],
            "veredicto": veredicto, "precio_ref": plan["entrada"], "entrada": plan["entrada"],
            "stop": plan["stop"], "objetivo": plan["objetivo"]}
    return {"fila": fila, "mensaje": mensaje, "plan": plan, "veredicto": veredicto}
