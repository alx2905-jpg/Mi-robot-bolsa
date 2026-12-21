"""Indicadores técnicos compartidos (una sola definición para app, radar y modelo)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rma(valores: np.ndarray, n: int) -> np.ndarray:
    """Media móvil de Wilder (RMA): la primera es la media simple de n valores y luego se suaviza con 1/n."""
    out = np.full(len(valores), np.nan)
    if len(valores) < n:
        return out
    out[n - 1] = valores[:n].mean()
    for i in range(n, len(valores)):
        out[i] = (out[i - 1] * (n - 1) + valores[i]) / n
    return out


def rsi_wilder(close: pd.Series, n: int = 14) -> pd.Series:
    """RSI con suavizado de Wilder (el de TradingView/StockCharts). Las primeras n velas son NaN."""
    c = close.astype(float)
    delta = c.diff().to_numpy()
    gan = np.where(np.isnan(delta), np.nan, np.clip(delta, 0, None))
    per = np.where(np.isnan(delta), np.nan, np.clip(-delta, 0, None))
    # el primer valor de diff es NaN: la semilla usa los n cambios siguientes
    g, p = np.full(len(c), np.nan), np.full(len(c), np.nan)
    g[1:], p[1:] = _rma(gan[1:], n), _rma(per[1:], n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = g / p
        rsi = 100 - 100 / (1 + rs)
    rsi = np.where((p == 0) & (g > 0), 100.0, rsi)   # sin pérdidas: RSI 100
    rsi = np.where((p == 0) & (g == 0), 50.0, rsi)   # precio sin movimiento: 50
    return pd.Series(rsi, index=close.index)


def adx_wilder(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """ADX de Wilder (fuerza de la tendencia, sin dirección). Menos de 20: rango; más de 25: tendencia definida."""
    h, l, c = df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float)
    arriba, abajo = h[1:] - h[:-1], l[:-1] - l[1:]
    mas = np.where((arriba > abajo) & (arriba > 0), arriba, 0.0)
    menos = np.where((abajo > arriba) & (abajo > 0), abajo, 0.0)
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    tr_s, mas_s, menos_s = _rma(tr, n), _rma(mas, n), _rma(menos, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        di_mas, di_menos = 100 * mas_s / tr_s, 100 * menos_s / tr_s
        dx = 100 * np.abs(di_mas - di_menos) / (di_mas + di_menos)
    adx = np.full(len(df), np.nan)
    valido = ~np.isnan(dx)
    if valido.sum() >= n:
        primero = int(np.flatnonzero(valido)[0])
        adx[1 + primero:] = _rma(dx[primero:], n)
    return pd.Series(adx, index=df.index)
