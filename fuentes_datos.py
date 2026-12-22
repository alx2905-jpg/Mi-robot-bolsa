"""Descarga de velas diarias con respaldo: Yahoo Finance primero y, si falla o devuelve pocos datos, Alpaca (opcional).

Alpaca solo se usa si existen ALPACA_KEY_ID y ALPACA_SECRET_KEY (cuenta gratuita de datos). Sin llaves, todo sigue igual que antes.
Es un respaldo de DISPONIBILIDAD (que el radar no se quede ciego): no agrega señales ni ventaja estadística.
"""
from __future__ import annotations

import os
from datetime import date, timedelta

import pandas as pd

from registro import logger

MIN_VELAS = 60
URL_ALPACA = "https://data.alpaca.markets/v2/stocks/{simbolo}/bars"


def _yahoo(ticker: str, periodo: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(ticker).history(period=periodo, interval="1d", auto_adjust=True)
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def _alpaca(ticker: str, dias: int, hoy: date | None = None) -> pd.DataFrame | None:
    """Velas diarias ajustadas de Alpaca (feed IEX, gratuito). None si no hay llaves o falla. No sirve para índices (^VIX)."""
    clave, secreto = os.environ.get("ALPACA_KEY_ID", ""), os.environ.get("ALPACA_SECRET_KEY", "")
    if not clave or not secreto or ticker.startswith("^"):
        return None
    import requests
    inicio = (hoy or date.today()) - timedelta(days=dias)
    filas, token = [], None
    try:
        for _ in range(10):                                           # paginación defensiva
            params = {"timeframe": "1Day", "start": inicio.isoformat(), "adjustment": "all", "feed": "iex", "limit": 10000}
            if token:
                params["page_token"] = token
            r = requests.get(URL_ALPACA.format(simbolo=ticker), params=params, timeout=20,
                             headers={"APCA-API-KEY-ID": clave, "APCA-API-SECRET-KEY": secreto})
            r.raise_for_status()
            j = r.json()
            filas += j.get("bars") or []
            token = j.get("next_page_token")
            if not token:
                break
    except Exception as e:
        logger.warning("alpaca %s: %s", ticker, type(e).__name__)      # sin imprimir la URL ni las cabeceras
        return None
    if not filas:
        return None
    df = pd.DataFrame(filas).rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    df.index = pd.to_datetime(df["t"]).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna()


def descargar_diario(ticker: str, periodo: str = "1y", dias: int = 400, yahoo=_yahoo, alpaca=_alpaca) -> pd.DataFrame:
    """Diario con respaldo. Si ambas fuentes fallan, relanza el error de Yahoo (o devuelve el DataFrame que haya)."""
    error, df = None, pd.DataFrame()
    try:
        df = yahoo(ticker, periodo)
    except Exception as e:
        error = e
        logger.warning("yahoo %s: %s", ticker, type(e).__name__)
    if len(df) >= MIN_VELAS:
        return df
    respaldo = alpaca(ticker, dias)
    if respaldo is not None and len(respaldo) >= MIN_VELAS:
        logger.warning("%s: se usó Alpaca como respaldo (Yahoo devolvió %d velas)", ticker, len(df))
        return respaldo
    if error is not None and df.empty:
        raise error
    return df


def comparar_fuentes(ticker: str, tolerancia: float = 0.01) -> dict | None:
    """Contrasta los últimos cierres de Yahoo y Alpaca; avisa si difieren más de `tolerancia`. None si no hay segunda fuente."""
    a = _alpaca(ticker, 30)
    if a is None or a.empty:
        return None
    y = _yahoo(ticker, "1mo")
    comunes = y.index.normalize().intersection(a.index)
    if len(comunes) == 0:
        return None
    ya = y.copy()
    ya.index = ya.index.normalize().tz_localize(None) if ya.index.tz is not None else ya.index.normalize()
    dif = ((ya["Close"].reindex(comunes) / a["Close"].reindex(comunes)) - 1).abs()
    return {"velas_comparadas": int(len(comunes)), "dif_max": round(float(dif.max()), 4), "ok": bool(dif.max() <= tolerancia)}
