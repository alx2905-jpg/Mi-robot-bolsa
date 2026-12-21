"""Registro de validación HACIA ADELANTE.

Cada alerta que envía el radar se guarda aquí con su plan. Los días siguientes se completa con lo que
realmente pasó (sin mirar el futuro al decidir): así se mide, con datos nuevos, si las señales tienen ventaja.

Convención (igual que el backtest): entrada = apertura de la sesión siguiente a la señal, salida = cierre a
1, 3 y 5 sesiones de la señal, menos un costo por operación. Retornos en %, ya con costo y con signo de la
dirección (en una señal BAJISTA, que el precio caiga es ganancia).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from registro import logger

DIRECTORIO_DATOS = Path(os.environ.get("DATOS_DIR", "datos"))
ARCHIVO_LOG = "registro_alertas.csv"
HORIZONTES = (1, 3, 5)
COSTO_BPS_DEFECTO = 5.0
MIN_MUESTRA = 30

COLUMNAS = ["id", "fecha_alerta", "fecha_senal", "ticker", "evento", "direccion", "severidad", "confluencia",
            "plan_valido", "veredicto", "precio_ref", "entrada", "stop", "objetivo", "estado", "fecha_entrada",
            "ret_1d", "ret_3d", "ret_5d", "r_multiple", "resultado", "deriva_5d"]


def _ruta(directorio=None) -> Path:
    return Path(directorio or DIRECTORIO_DATOS) / ARCHIVO_LOG


def cargar(directorio=None) -> pd.DataFrame:
    ruta = _ruta(directorio)
    if not ruta.exists():
        return pd.DataFrame(columns=COLUMNAS)
    try:
        df = pd.read_csv(ruta)
    except Exception as e:
        logger.warning("registro_validacion.cargar: %s: %s", type(e).__name__, e)
        return pd.DataFrame(columns=COLUMNAS)
    for c in COLUMNAS:
        if c not in df.columns:
            df[c] = np.nan
    return df[COLUMNAS]


def guardar(df: pd.DataFrame, directorio=None) -> None:
    ruta = _ruta(directorio)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    df[COLUMNAS].to_csv(tmp, index=False)
    os.replace(tmp, ruta)


def registrar(fila: dict, directorio=None) -> bool:
    """Agrega la alerta si su id no existe. Devuelve True si la agregó (idempotente)."""
    df = cargar(directorio)
    if fila["id"] in set(df["id"].astype(str)):
        return False
    nueva = {c: fila.get(c, np.nan) for c in COLUMNAS}
    nueva["estado"] = "abierta"
    df = pd.concat([df, pd.DataFrame([nueva])], ignore_index=True) if len(df) else pd.DataFrame([nueva])
    guardar(df, directorio)
    return True


# ------------------------------------------------------------- resultados
def _signo(direccion: str) -> int:
    return 1 if str(direccion).upper() == "ALCISTA" else -1


def _simular_r(sub: pd.DataFrame, direccion: str, entrada_real: float, stop: float, objetivo: float,
               cierre_final: float) -> float:
    """Múltiplo R recorriendo las sesiones con alto/bajo diario. Si en un mismo día toca stop y objetivo,
    gana el stop (supuesto pesimista). Un gap más allá del stop sale a la apertura."""
    s = _signo(direccion)
    riesgo = abs(entrada_real - stop)
    if not riesgo or math.isnan(riesgo):
        return float("nan")
    salida = cierre_final
    for _, v in sub.iterrows():
        ap, alto, bajo = float(v["Open"]), float(v["High"]), float(v["Low"])
        if s == 1:
            if ap <= stop:
                salida = ap; break
            if bajo <= stop:
                salida = stop; break
            if alto >= objetivo:
                salida = objetivo; break
        else:
            if ap >= stop:
                salida = ap; break
            if alto >= stop:
                salida = stop; break
            if bajo <= objetivo:
                salida = objetivo; break
    return s * (salida - entrada_real) / riesgo


def _evaluar_fila(fila: pd.Series, hist: pd.DataFrame, costo: float) -> dict:
    """Calcula lo que ya se puede saber de una alerta con el historial disponible."""
    out: dict = {}
    idx = pd.DatetimeIndex(hist.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    fechas = idx.normalize()
    f_senal = pd.Timestamp(fila["fecha_senal"]).normalize()
    pos = np.flatnonzero(fechas == f_senal)
    if len(pos) == 0:
        return out
    s = int(pos[0])
    if s + 1 >= len(hist):
        return out                                      # aún no hay sesión de entrada
    sg = _signo(fila["direccion"])
    entrada_real = float(hist["Open"].iloc[s + 1])
    out["fecha_entrada"] = fechas[s + 1].date().isoformat()
    for h in HORIZONTES:
        if s + h < len(hist):
            bruto = float(hist["Close"].iloc[s + h]) / entrada_real - 1.0
            out[f"ret_{h}d"] = round((sg * bruto - costo) * 100.0, 4)
    if s + max(HORIZONTES) < len(hist):
        c = hist["Close"].values
        paso = c[5:] / c[:-5] - 1.0
        out["deriva_5d"] = round(float(np.nanmean(paso[-500:])) * 100.0, 4) if len(paso) else np.nan
        out["estado"] = "cerrada"
        try:
            stop, obj = float(fila["stop"]), float(fila["objetivo"])
            if not (math.isnan(stop) or math.isnan(obj)):
                sub = hist.iloc[s + 1: s + max(HORIZONTES) + 1]
                r = _simular_r(sub, fila["direccion"], entrada_real, stop, obj, float(hist["Close"].iloc[s + 5]))
                out["r_multiple"] = round(r - costo * entrada_real / abs(entrada_real - stop), 3)
                out["resultado"] = "ganadora" if out["ret_5d"] > 0 else "perdedora"
        except Exception as e:
            logger.warning("registro_validacion R %s: %s: %s", fila.get("id"), type(e).__name__, e)
    return out


def actualizar(descargar, directorio=None, costo_bps: float = COSTO_BPS_DEFECTO) -> int:
    """Completa los resultados de las alertas abiertas. `descargar(ticker)` devuelve el diario (≥ 2 años).
    Devuelve cuántas filas cambiaron."""
    df = cargar(directorio)
    if df.empty:
        return 0
    costo = costo_bps / 1e4
    cambios = 0
    cache: dict[str, pd.DataFrame] = {}
    for i in df.index[df["estado"].astype(str) != "cerrada"]:
        tk = str(df.at[i, "ticker"])
        try:
            if tk not in cache:
                cache[tk] = descargar(tk)
            res = _evaluar_fila(df.loc[i], cache[tk], costo)
        except Exception as e:
            logger.warning("registro_validacion.actualizar %s: %s: %s", tk, type(e).__name__, e)
            continue
        for k, v in res.items():
            if str(df.at[i, k]) != str(v):
                df[k] = df[k].astype(object)
                df.at[i, k] = v
                cambios += 1
    if cambios:
        guardar(df, directorio)
    return cambios


# ---------------------------------------------------------------- resumen
def _t(x: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else float("nan")


def _veredicto(n: int, exceso_medio: float, t: float) -> str:
    if n < MIN_MUESTRA:
        return "insuficiente (n<30)"
    if math.isnan(t):
        return "no distinguible de azar"
    if t >= 2 and exceso_medio > 0:
        return "ventaja"
    if t <= -2 and exceso_medio < 0:
        return "peor que la base"
    return "no distinguible de azar"


def _resumir(c: pd.DataFrame, costo: float) -> dict:
    n = len(c)
    if n == 0:
        return {"n": 0, "acierto": float("nan"), "ret_medio": float("nan"), "base": float("nan"),
                "exceso": float("nan"), "t": float("nan"), "r_medio": float("nan"),
                "veredicto": "insuficiente (n<30)"}
    ret = c["ret_5d"].astype(float).values
    sg = c["direccion"].map(_signo).values
    deriva = c["deriva_5d"].astype(float).fillna(0.0).values
    base = sg * deriva - costo * 100.0                  # base por operación (mismo costo)
    ex = ret - base
    r = c["r_multiple"].astype(float)
    t = _t(ex)
    return {"n": n, "acierto": float((ret > 0).mean()), "ret_medio": float(ret.mean()), "base": float(base.mean()),
            "exceso": float(ex.mean()), "t": t, "r_medio": float(r.mean()) if r.notna().any() else float("nan"),
            "veredicto": _veredicto(n, float(ex.mean()), t)}


def resumen(df: pd.DataFrame | None = None, costo_bps: float = COSTO_BPS_DEFECTO, directorio=None) -> dict:
    """Estadística honesta de las alertas CERRADAS (retorno a 5 sesiones vs. base del mismo activo)."""
    df = cargar(directorio) if df is None else df
    cerr = df[(df["estado"].astype(str) == "cerrada") & df["ret_5d"].notna()]
    total = _resumir(cerr, costo_bps / 1e4)
    total["abiertas"] = int((df["estado"].astype(str) != "cerrada").sum()) if len(df) else 0
    total["por_evento"] = {ev: _resumir(g, costo_bps / 1e4) for ev, g in cerr.groupby("evento")}
    total["solo_candidatas"] = _resumir(cerr[cerr["veredicto"].astype(str).isin(["PLAN CUMPLE REGLAS", "CANDIDATA A REVISAR"])], costo_bps / 1e4)
    return total
