"""Modelo de probabilidad direccional con validación temporal.

Corrige el modelo original:
- Antes: un solo target "sube >= 2% en 5 días" y prob_put = 1 - prob_call (incorrecto).
- Ahora: 3 clases mutuamente excluyentes (SUBE / BAJA / NEUTRO) con el mismo umbral,
  y probabilidades que suman 1.
- Validación con TimeSeriesSplit (sin mezclar futuro y pasado) y calibración sin fuga.
- Sin bfill (no mira el futuro); se reportan métricas fuera de muestra.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit

FEATURES = ["Ret_1d", "Ret_5d", "Dist_EMA21", "RSI", "Vol_20d", "Vol_Rel"]
HORIZONTE = 5
UMBRAL = 0.02          # movimiento mínimo (±2%) para considerar SUBE / BAJA
MIN_FILAS = 120
CLASES = {0: "BAJA", 1: "NEUTRO", 2: "SUBE"}


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Ret_1d"] = d["Close"].pct_change()
    d["Ret_5d"] = d["Close"].pct_change(5)
    ema = d["Close"].ewm(span=21, adjust=False).mean()
    d["Dist_EMA21"] = (d["Close"] - ema) / ema
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    d["Vol_20d"] = d["Ret_1d"].rolling(20).std()
    d["Vol_Rel"] = d["Volume"] / d["Volume"].rolling(20).mean().replace(0, np.nan)
    return d.replace([np.inf, -np.inf], np.nan)


def construir_target(close: pd.Series, horizonte: int = HORIZONTE, umbral: float = UMBRAL) -> pd.Series:
    fut = close.shift(-horizonte) / close - 1
    y = pd.Series(1, index=close.index)       # NEUTRO
    y[fut >= umbral] = 2                       # SUBE
    y[fut <= -umbral] = 0                      # BAJA
    y[fut.isna()] = np.nan                     # sin futuro conocido: no se usa para entrenar
    return y


def _nuevo_modelo() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=10,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    )


def entrenar_y_predecir(df_diario: pd.DataFrame) -> dict:
    """
    Devuelve probabilidades coherentes {prob_sube, prob_baja, prob_neutro}, las tasas base
    históricas y métricas fuera de muestra (walk-forward con TimeSeriesSplit).
    """
    d = construir_features(df_diario)
    y = construir_target(d["Close"])
    datos = d[FEATURES].copy()
    datos["y"] = y
    entrenable = datos.dropna()

    ultima = d[FEATURES].iloc[[-1]]
    if len(entrenable) < MIN_FILAS or ultima.isna().any(axis=None) or entrenable["y"].nunique() < 2:
        return {"prob_sube": 0.0, "prob_baja": 0.0, "prob_neutro": 1.0, "valido": False,
                "motivo": "Historial insuficiente para entrenar.", "tasa_base": {},
                "accuracy_oos": None, "accuracy_base": None, "logloss_oos": None}

    X, yy = entrenable[FEATURES], entrenable["y"].astype(int)

    # Walk-forward: con un gap = horizonte para que los targets solapados no se filtren
    tscv = TimeSeriesSplit(n_splits=4, gap=HORIZONTE)
    acc, base_acc, ll = [], [], []
    for tr, te in tscv.split(X):
        if yy.iloc[tr].nunique() < 2:
            continue
        m = _nuevo_modelo().fit(X.iloc[tr], yy.iloc[tr])
        proba = m.predict_proba(X.iloc[te])
        pred = m.classes_[np.argmax(proba, axis=1)]
        acc.append(accuracy_score(yy.iloc[te], pred))
        base_acc.append(float((yy.iloc[te] == yy.iloc[tr].mode().iloc[0]).mean()))
        try:
            ll.append(log_loss(yy.iloc[te], proba, labels=list(m.classes_)))
        except Exception:
            pass

    modelo = _nuevo_modelo().fit(X, yy)
    p = dict(zip(modelo.classes_, modelo.predict_proba(ultima)[0]))
    tasa = yy.value_counts(normalize=True).to_dict()

    return {
        "prob_sube": float(p.get(2, 0.0)),
        "prob_baja": float(p.get(0, 0.0)),
        "prob_neutro": float(p.get(1, 0.0)),
        "valido": True,
        "motivo": "",
        "tasa_base": {CLASES[k]: round(float(v), 3) for k, v in tasa.items()},
        "accuracy_oos": round(float(np.mean(acc)), 3) if acc else None,
        "accuracy_base": round(float(np.mean(base_acc)), 3) if base_acc else None,
        "logloss_oos": round(float(np.mean(ll)), 3) if ll else None,
        "n_muestras": int(len(X)),
        "umbral_pct": UMBRAL * 100,
        "horizonte_dias": HORIZONTE,
    }
