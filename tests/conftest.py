"""Configuración de pytest: pone la raíz del proyecto en el path y, si no hay yfinance instalado,
usa un sustituto vacío (los tests no usan la red)."""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

try:
    import yfinance  # noqa: F401
except ImportError:
    falso = types.ModuleType("yfinance")
    falso.Ticker = object
    sys.modules["yfinance"] = falso


@pytest.fixture
def precios():
    """500 velas diarias sintéticas, reproducibles."""
    rng = np.random.default_rng(1)
    n = 500
    idx = pd.bdate_range(end="2026-12-10", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, n)))
    return pd.DataFrame({
        "Open": c * (1 + rng.normal(0, 0.003, n)), "High": c * 1.01, "Low": c * 0.99,
        "Close": c, "Volume": rng.integers(1_000_000, 2_000_000, n),
    }, index=idx)
