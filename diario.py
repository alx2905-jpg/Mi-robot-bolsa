"""Diario de operaciones: registra lo que HICISTE y por qué, compara tus resultados con lo que decía el sistema y
vigila tus posiciones abiertas (el radar avisa por WhatsApp si el precio toca tu stop o tu primer objetivo).

Persistencia: datos/diario_operaciones.csv. Desde la app se guarda también en GitHub (como la watchlist) para que sobreviva
al reinicio de Streamlit Cloud y lo lea el radar. Todo el cálculo es determinista; no hay IA.
"""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

import alertas
from registro import logger

ARCHIVO = "diario_operaciones.csv"
REPO_API = "https://api.github.com/repos/alx2905-jpg/Mi-robot-bolsa/contents/datos/" + ARCHIVO
COLUMNAS = ["id", "fecha", "ticker", "tipo", "cantidad", "entrada", "stop", "tp1", "motivo", "veredicto_sistema", "segun_sistema",
            "estado", "fecha_cierre", "salida", "resultado_usd", "resultado_r", "notas", "aviso"]
TIPOS = ("ACCION", "CALL", "PUT")
# veredictos del sistema que cuentan como «el sistema respaldaba esta operación»
VEREDICTOS_A_FAVOR = ("COMPRAR", "ENTRADA POSIBLE", "CALL CANDIDATA", "PUT CANDIDATA", "PLAN CUMPLE REGLAS")


def _ruta(directorio=None) -> Path:
    return Path(directorio or alertas.DIRECTORIO_DATOS) / ARCHIVO


def es_larga(tipo: str) -> bool:
    """Acción y CALL ganan si el subyacente sube; PUT gana si baja."""
    return tipo != "PUT"


def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
    for c in COLUMNAS:
        if c not in df.columns:
            df[c] = np.nan
    return df[COLUMNAS]


def desde_texto(texto: str) -> pd.DataFrame:
    if not texto or not texto.strip():
        return pd.DataFrame(columns=COLUMNAS)
    return _normalizar(pd.read_csv(StringIO(texto)))


def cargar(directorio=None) -> pd.DataFrame:
    ruta = _ruta(directorio)
    if not ruta.exists():
        return pd.DataFrame(columns=COLUMNAS)
    try:
        return desde_texto(ruta.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning("diario: no se pudo leer (%s)", type(e).__name__)
        return pd.DataFrame(columns=COLUMNAS)


def guardar(df: pd.DataFrame, directorio=None) -> None:
    ruta = _ruta(directorio)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    _normalizar(df).to_csv(tmp, index=False)
    tmp.replace(ruta)


# ----------------------------------------------------------------- GitHub
def _cabeceras(token: str) -> dict:
    return {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json", "User-Agent": "OptionBotPro"}


def cargar_remoto(token: str) -> pd.DataFrame | None:
    """Lee el diario del repo (la fuente de verdad). None si no se pudo; (404 = aún no existe -> vacío)."""
    try:
        req = urllib.request.Request(REPO_API, headers=_cabeceras(token))
        with urllib.request.urlopen(req, timeout=10) as r:
            return desde_texto(base64.b64decode(json.loads(r.read().decode("utf-8"))["content"]).decode("utf-8"))
    except urllib.error.HTTPError as e:
        return pd.DataFrame(columns=COLUMNAS) if e.code == 404 else None
    except Exception as e:
        logger.warning("diario remoto (lectura): %s", type(e).__name__)
        return None


def guardar_remoto(df: pd.DataFrame, token: str, mensaje: str = "Diario de operaciones") -> bool:
    try:
        sha = None
        try:
            with urllib.request.urlopen(urllib.request.Request(REPO_API, headers=_cabeceras(token)), timeout=10) as r:
                sha = json.loads(r.read().decode("utf-8"))["sha"]
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        cuerpo = {"message": mensaje, "content": base64.b64encode(_normalizar(df).to_csv(index=False).encode("utf-8")).decode("utf-8")}
        if sha:
            cuerpo["sha"] = sha
        req = urllib.request.Request(REPO_API, data=json.dumps(cuerpo).encode("utf-8"), headers=_cabeceras(token), method="PUT")
        with urllib.request.urlopen(req, timeout=10):
            return True
    except Exception as e:
        logger.warning("diario remoto (escritura): %s", type(e).__name__)
        return False


# --------------------------------------------------------------- operaciones
def nueva_operacion(ticker: str, tipo: str, cantidad: float, entrada: float, stop: float, tp1: float | None, motivo: str,
                    veredicto_sistema: str = "", ahora: datetime | None = None) -> dict:
    """Valida y arma la fila. `entrada` es el precio de la acción o la prima por unidad (opciones);
    `stop` y `tp1` siempre son niveles del PRECIO DE LA ACCIÓN (el gráfico manda, no la prima)."""
    if tipo not in TIPOS:
        raise ValueError("tipo debe ser ACCION, CALL o PUT")
    if cantidad <= 0 or entrada <= 0 or stop <= 0:
        raise ValueError("cantidad, entrada y stop deben ser positivos")
    if tipo == "ACCION" and (stop >= entrada if es_larga(tipo) else stop <= entrada):
        raise ValueError("para una compra el stop debe estar por debajo de la entrada")
    if tp1 and tp1 <= 0:
        raise ValueError("el objetivo debe ser positivo")
    ahora = ahora or datetime.now()
    sistema = (veredicto_sistema or "").strip()
    return {"id": f"{ahora:%Y%m%d%H%M%S}-{uuid.uuid4().hex[:4]}", "fecha": f"{ahora:%Y-%m-%d %H:%M}", "ticker": ticker.upper().strip(),
            "tipo": tipo, "cantidad": float(cantidad), "entrada": float(entrada), "stop": float(stop),
            "tp1": float(tp1) if tp1 else np.nan, "motivo": motivo.strip(), "veredicto_sistema": sistema,
            "segun_sistema": ("SI" if sistema in VEREDICTOS_A_FAVOR else "NO") if sistema else "N/D",
            "estado": "ABIERTA", "fecha_cierre": "", "salida": np.nan, "resultado_usd": np.nan, "resultado_r": np.nan, "notas": "", "aviso": ""}


def agregar(df: pd.DataFrame, fila: dict) -> pd.DataFrame:
    return _normalizar(pd.concat([df, pd.DataFrame([fila])], ignore_index=True))


def resultado(fila: pd.Series | dict, salida: float) -> tuple[float, float]:
    """(P&L en USD, resultado en R). Acciones: por precio; opciones: `entrada` y `salida` son primas (×100 por contrato).
    R = P&L / riesgo; riesgo = |entrada − stop|·cantidad en acciones y la prima pagada en opciones."""
    tipo, cant, ent, stop = fila["tipo"], float(fila["cantidad"]), float(fila["entrada"]), float(fila["stop"])
    if tipo == "ACCION":
        pnl = (salida - ent) * cant if es_larga(tipo) else (ent - salida) * cant
        riesgo = abs(ent - stop) * cant
    else:
        pnl = (salida - ent) * 100.0 * cant
        riesgo = ent * 100.0 * cant
    return round(pnl, 2), (round(pnl / riesgo, 2) if riesgo > 0 else float("nan"))


def cerrar(df: pd.DataFrame, id_op: str, salida: float, notas: str = "", ahora: datetime | None = None) -> pd.DataFrame:
    df = df.copy()
    idx = df.index[(df["id"] == id_op) & (df["estado"] == "ABIERTA")]
    if len(idx) == 0:
        raise KeyError("operación abierta no encontrada")
    i = idx[0]
    pnl, r = resultado(df.loc[i], salida)
    ahora = ahora or datetime.now()
    df.loc[i, ["estado", "fecha_cierre", "salida", "resultado_usd", "resultado_r", "notas"]] = ["CERRADA", f"{ahora:%Y-%m-%d %H:%M}", salida, pnl, r, notas]
    return df


def eliminar(df: pd.DataFrame, id_op: str) -> pd.DataFrame:
    return df[df["id"] != id_op].reset_index(drop=True)


def resumen(df: pd.DataFrame) -> dict:
    """Estadística de las operaciones cerradas, separando las que el sistema respaldaba de las que no."""
    c = df[df["estado"] == "CERRADA"].copy()
    c["resultado_r"] = pd.to_numeric(c["resultado_r"], errors="coerce")
    c["resultado_usd"] = pd.to_numeric(c["resultado_usd"], errors="coerce")

    def agrupar(x: pd.DataFrame) -> dict:
        r = x["resultado_r"].dropna()
        return {"n": int(len(r)), "ganadoras": round(float((r > 0).mean()) * 100, 0) if len(r) else None,
                "r_medio": round(float(r.mean()), 2) if len(r) else None, "pnl_usd": round(float(x["resultado_usd"].sum()), 2)}
    out = {"total": agrupar(c), "abiertas": int((df["estado"] == "ABIERTA").sum())}
    for clave in ("SI", "NO"):
        out[clave] = agrupar(c[c["segun_sistema"] == clave])
    out["suficiente"] = out["total"]["n"] >= 20
    return out


# ------------------------------------------------------------- vigilancia
def revisar_posiciones(df: pd.DataFrame, descargar) -> tuple[pd.DataFrame, list[str]]:
    """Revisa las posiciones abiertas con las velas diarias desde su apertura. Devuelve (diario actualizado, mensajes nuevos).
    Cada aviso se manda una sola vez (columna `aviso`: STOP o TP1). `descargar(ticker)` devuelve el diario."""
    df = df.copy()
    mensajes: list[str] = []
    cache: dict[str, pd.DataFrame] = {}
    for i, f in df[df["estado"] == "ABIERTA"].iterrows():
        tk = f["ticker"]
        try:
            if tk not in cache:
                cache[tk] = descargar(tk)
            h = cache[tk]
            h = h[h.index >= pd.Timestamp(str(f["fecha"])[:10])]
            if h.empty:
                continue
            larga, stop, tp1 = es_larga(f["tipo"]), float(f["stop"]), f["tp1"]
            ultimo = float(h["Close"].iloc[-1])
            toco_stop = bool((h["Low"] <= stop).any()) if larga else bool((h["High"] >= stop).any())
            toco_tp = pd.notna(tp1) and bool((h["High"] >= float(tp1)).any() if larga else (h["Low"] <= float(tp1)).any())
            aviso = str(f["aviso"] or "")
            if toco_stop and "STOP" not in aviso:
                mensajes.append(f"DIARIO · {tk} {f['tipo']}: el precio TOCÓ TU STOP {stop:g} (último cierre {ultimo:.2f}). "
                                "Revisa y cierra según tu plan; luego regístralo en el diario.")
                df.loc[i, "aviso"] = (aviso + " STOP").strip()
            elif toco_tp and not toco_stop and "TP1" not in aviso:
                mensajes.append(f"DIARIO · {tk} {f['tipo']}: llegó al objetivo 1 ({float(tp1):g}; último cierre {ultimo:.2f}). "
                                "Según tu plan: asegura parciales o sube el stop a punto de equilibrio.")
                df.loc[i, "aviso"] = (aviso + " TP1").strip()
        except Exception as e:
            logger.warning("diario revisar %s: %s", tk, type(e).__name__)
    return df, mensajes
