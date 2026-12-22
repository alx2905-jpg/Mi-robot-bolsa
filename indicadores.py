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


