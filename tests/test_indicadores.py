import numpy as np
import pandas as pd

from indicadores import rsi_wilder

# Serie de ejemplo clásica de Wilder / StockCharts (RSI de 14 periodos)
SERIE = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03,
         45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64]


def test_rsi_coincide_con_referencia_de_wilder():
    r = rsi_wilder(pd.Series(SERIE)).dropna().round(1).tolist()
    assert r[0] == 70.5 and r[-1] == 57.9


def test_rsi_primeras_velas_son_nan():
    assert rsi_wilder(pd.Series(SERIE)).iloc[:14].isna().all()


def test_rsi_sin_caidas_es_100_y_sin_movimiento_es_50():
    assert rsi_wilder(pd.Series(np.arange(1, 40.0))).iloc[-1] == 100.0
    assert rsi_wilder(pd.Series([5.0] * 30)).iloc[-1] == 50.0
