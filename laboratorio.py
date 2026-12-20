"""Laboratorio de hipótesis: prueba ideas definidas ANTES de ver los resultados, con validación fuera de muestra.

Reglas de honestidad:
  * Las 3 hipótesis y sus parámetros están fijos en este archivo (no se ajustan para que salgan bien).
  * La historia se parte por fecha: 60 % ENTRENAMIENTO (primeros años) y 40 % VALIDACIÓN (últimos años).
  * Una hipótesis solo «supera la validación» si en el tramo de validación: n ≥ 30, t ≥ T_MIN (2.5, más
    exigente que 2 porque se prueban varias a la vez), exceso > 0 sobre la base y, además, exceso > 0 en
    el entrenamiento y en al menos 3 activos (cuando aplica).

H1  Momentum relativo: cada 21 sesiones se ordenan los activos por su retorno de 126 sesiones; se compra el
    tercio más fuerte y se vende el más débil. Medida: diferencia de retorno a 21 sesiones (una observación
    por fecha, así los activos que se mueven juntos no inflan el resultado).
H2  Retroceso en tendencia: Close > SMA200 y RSI(14) < 35  -> compra; salida a 5 y 10 sesiones.
H3  Tendencia: Close > SMA200 -> compra; salida a 21 sesiones.

Entrada = apertura de la sesión siguiente a la señal; salida = cierre h sesiones después de la señal; costo por
operación descontado. La base de H2 y H3 es el retorno medio de ese mismo activo en cualquier día.
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import pandas as pd

from indicadores import rsi_wilder

T_MIN = 2.5
MIN_N = 30
FRACCION_ENTRENAMIENTO = 0.6
PASO_MOMENTUM = 21
VENTANA_MOMENTUM = 126
SMA_TENDENCIA = 200
RSI_SOBREVENTA = 35.0
MIN_ACTIVOS_PARA_RANKING = 6


def _t(x: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else float("nan")


def retorno_adelante(df: pd.DataFrame, h: int) -> pd.Series:
    """Retorno de comprar a la apertura siguiente y vender al cierre h sesiones después de la señal."""
    return df["Close"].shift(-h) / df["Open"].shift(-1) - 1.0


def _sin_solape(pos: list[int], h: int) -> list[int]:
    out, ultimo = [], -10**9
    for p in sorted(pos):
        if p - ultimo >= h:
            out.append(p)
            ultimo = p
    return out


def _fecha_corte(dfs: dict[str, pd.DataFrame]) -> pd.Timestamp:
    ini = min(pd.Timestamp(d.index[0]).tz_localize(None) if d.index.tz else pd.Timestamp(d.index[0]) for d in dfs.values())
    fin = max(pd.Timestamp(d.index[-1]).tz_localize(None) if d.index.tz else pd.Timestamp(d.index[-1]) for d in dfs.values())
    return ini + (fin - ini) * FRACCION_ENTRENAMIENTO


def _naive(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_localize(None) if idx.tz is not None else idx


# ---------------------------------------------------------------- H2 y H3 (por activo)
def _eventos_por_activo(df: pd.DataFrame, regla: str) -> np.ndarray:
    c = df["Close"]
    sma = c.rolling(SMA_TENDENCIA).mean()
    if regla == "retroceso":
        cond = (c > sma) & (rsi_wilder(c) < RSI_SOBREVENTA)
    elif regla == "tendencia":
        cond = c > sma
    else:
        raise ValueError(regla)
    return np.flatnonzero(cond.fillna(False).values)


def _evaluar_eventos(dfs: dict[str, pd.DataFrame], regla: str, h: int, costo: float,
                     corte: pd.Timestamp) -> dict[str, dict]:
    """Devuelve, por tramo, los retornos netos, las bases y por activo el exceso medio."""
    acum = {"entrenamiento": [], "validación": []}
    for tk, df in dfs.items():
        if len(df) < SMA_TENDENCIA + 60:
            continue
        fwd = retorno_adelante(df, h)
        base_activo = float(fwd.dropna().mean())
        fechas = _naive(pd.DatetimeIndex(df.index))
        for p in _sin_solape(list(_eventos_por_activo(df, regla)), h):
            if np.isnan(fwd.iloc[p]):
                continue
            tramo = "entrenamiento" if fechas[p] <= corte else "validación"
            acum[tramo].append((tk, float(fwd.iloc[p]) - costo, base_activo - costo))
    out = {}
    for tramo, filas in acum.items():
        if not filas:
            out[tramo] = None
            continue
        r = np.array([f[1] for f in filas]); b = np.array([f[2] for f in filas])
        por_activo: dict[str, list[float]] = {}
        for tk, rr, bb in filas:
            por_activo.setdefault(tk, []).append(rr - bb)
        out[tramo] = {"r": r, "b": b, "activos": sum(1 for v in por_activo.values() if len(v) >= 5),
                      "activos_con_exceso": sum(1 for v in por_activo.values() if len(v) >= 5 and np.mean(v) > 0)}
    return out


# ---------------------------------------------------------------- H1 (entre activos)
def _evaluar_momentum(dfs: dict[str, pd.DataFrame], costo: float, corte: pd.Timestamp) -> dict[str, dict | None]:
    h = PASO_MOMENTUM
    close = pd.DataFrame({tk: d["Close"] for tk, d in dfs.items()})
    abre = pd.DataFrame({tk: d["Open"] for tk, d in dfs.items()})
    close.index = _naive(pd.DatetimeIndex(close.index)); abre.index = close.index
    fwd = close.shift(-h) / abre.shift(-1) - 1.0
    mom = close / close.shift(VENTANA_MOMENTUM) - 1.0
    acum = {"entrenamiento": [], "validación": []}
    for p in range(VENTANA_MOMENTUM, len(close) - h - 1, PASO_MOMENTUM):
        m, f = mom.iloc[p].dropna(), fwd.iloc[p].dropna()
        comunes = m.index.intersection(f.index)
        if len(comunes) < MIN_ACTIVOS_PARA_RANKING:
            continue
        orden = m[comunes].sort_values()
        k = max(len(orden) // 3, 1)
        diferencia = float(f[orden.index[-k:]].mean() - f[orden.index[:k]].mean()) - 2 * costo   # largo fuertes − corto débiles
        tramo = "entrenamiento" if close.index[p] <= corte else "validación"
        acum[tramo].append(diferencia)
    return {t: ({"r": np.array(v), "b": np.zeros(len(v)), "activos": len(dfs), "activos_con_exceso": None} if v else None)
            for t, v in acum.items()}


# ---------------------------------------------------------------- resumen
def _fila(hip: str, tramo: str, h: int, d: dict | None) -> dict:
    base = {"hipotesis": hip, "tramo": tramo, "horizonte": h}
    if not d:
        return {**base, "n": 0, "activos": 0, "activos_con_exceso": None, "acierto": float("nan"), "ret_medio": float("nan"),
                "ret_base": float("nan"), "exceso": float("nan"), "t": float("nan")}
    r, b = d["r"], d["b"]
    return {**base, "n": len(r), "activos": d["activos"], "activos_con_exceso": d["activos_con_exceso"],
            "acierto": float((r > 0).mean()), "ret_medio": float(r.mean()), "ret_base": float(b.mean()),
            "exceso": float((r - b).mean()), "t": _t(r - b)}


def veredicto(entren: dict, valid: dict) -> str:
    if valid["n"] < MIN_N:
        return "insuficiente (n<30 en validación)"
    ok_val = valid["t"] >= T_MIN and valid["exceso"] > 0
    ok_ent = entren["n"] >= MIN_N and entren["exceso"] > 0
    ac = valid["activos_con_exceso"]
    ok_act = ac is None or ac >= 3
    if ok_val and ok_ent and ok_act:
        return "SUPERA la validación"
    if valid["t"] <= -T_MIN:
        return "peor que la base"
    if ok_val and not (ok_ent and ok_act):
        return "funciona en validación pero no es consistente (descartar)"
    return "no supera la validación"


def correr(dfs: dict[str, pd.DataFrame], costo_bps: float = 5.0) -> pd.DataFrame:
    costo = costo_bps / 1e4
    dfs = {k: v for k, v in dfs.items() if len(v) > 0}
    if not dfs:
        return pd.DataFrame()
    corte = _fecha_corte(dfs)
    pruebas = [("H1 Momentum relativo (126d, 21d)", PASO_MOMENTUM, _evaluar_momentum(dfs, costo, corte))]
    for nombre, regla, hs in (("H2 Retroceso en tendencia (SMA200 + RSI<35)", "retroceso", (5, 10)),
                              ("H3 Tendencia (cierre > SMA200)", "tendencia", (21,))):
        for h in hs:
            pruebas.append((nombre, h, _evaluar_eventos(dfs, regla, h, costo, corte)))
    filas = []
    for nombre, h, res in pruebas:
        fe, fv = _fila(nombre, "entrenamiento", h, res["entrenamiento"]), _fila(nombre, "validación", h, res["validación"])
        v = veredicto(fe, fv)
        fe["veredicto"] = fv["veredicto"] = v
        filas += [fe, fv]
    out = pd.DataFrame(filas)
    out.attrs["corte"] = str(corte.date())
    return out


def formatear(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()
    f["acierto"] = (f["acierto"] * 100).round(1)
    for c in ("ret_medio", "ret_base", "exceso"):
        f[c] = (f[c] * 100).round(2)
    f["t"] = f["t"].round(2)
    return f


def descargar(ticker: str, anos: int) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(ticker).history(period=f"{anos}y", interval="1d", auto_adjust=True)
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Laboratorio de hipótesis con validación fuera de muestra")
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--anos", type=int, default=10)
    ap.add_argument("--costo-bps", type=float, default=5.0)
    ap.add_argument("--csv", default="")
    a = ap.parse_args(argv)
    dfs = {}
    for t in a.tickers:
        try:
            dfs[t.upper()] = descargar(t.upper(), a.anos)
        except Exception as e:
            print(f"{t}: no se pudo descargar ({type(e).__name__})")
    res = correr(dfs, a.costo_bps)
    if res.empty:
        print("Sin datos.")
        return 0
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(f"===== LABORATORIO | {len(dfs)} activos | {a.anos} años | costo {a.costo_bps:g} pb | "
          f"entrenamiento hasta {res.attrs['corte']}, validación después =====")
    print(formatear(res).to_string(index=False))
    if a.csv:
        res.to_csv(a.csv, index=False)
        print(f"\nGuardado: {a.csv}")
    print("\nNota: pocos activos y todos ganadores de hoy (sesgo de supervivencia); resultados históricos no garantizan el futuro.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
