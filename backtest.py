"""Backtest de las señales de estructura (SMC/CRT/rupturas) y del modelo de probabilidad.

Uso:
    python backtest.py NVDA AAPL --anos 5
    python backtest.py NU --anos 8 --costo-bps 5 --modelo

Principios para evitar autoengaño:
- Sin lookahead: la señal del día i se calcula solo con datos hasta el cierre de i.
- Entrada realista: se compra/vende en la APERTURA del día siguiente (i+1).
- Salida a 1, 3 y 5 días de operación desde esa entrada (cierre).
- Se descuenta un costo por operación (ida y vuelta) en puntos básicos.
- Se compara cada señal con la línea base (promedio de TODOS los días en la misma dirección).
- Modo "sin solape": tras una señal, se ignoran las siguientes del mismo tipo hasta que termine el horizonte.
- Se informa n, tasa de acierto, retorno medio/mediano, exceso vs base y estadístico t.
  Con n < 30 el resultado se marca como "insuficiente": no concluye nada.

Esto mide el pasado de unos pocos activos; no garantiza resultados futuros ni es asesoría financiera.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from agente_estructura import AgenteEstructuraMercado

HORIZONTES = (1, 3, 5)
MIN_N = 30
CALENTAMIENTO = 60       # velas mínimas antes de empezar a generar señales


# ---------------------------------------------------------------- datos
def descargar(ticker: str, anos: int) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(ticker).history(period=f"{anos}y", interval="1d", auto_adjust=True)
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


# ---------------------------------------------------------------- señales
def generar_senales(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """Recorre el histórico con ventana expansiva; devuelve una fila por señal (sin NINGUNO)."""
    agente = AgenteEstructuraMercado()
    filas = []
    for i in range(CALENTAMIENTO, len(df) - 1):          # i+1 debe existir para la entrada
        s = agente.calcular_senal(df.iloc[: i + 1], ticker, solo_velas_cerradas=False)
        if s["evento_smc"] == "NINGUNO" or s["tipo_alerta"] not in ("ALCISTA", "BAJISTA"):
            continue
        filas.append({
            "i": i,
            "fecha": df.index[i],
            "evento": s["evento_smc"],
            "direccion": 1 if s["tipo_alerta"] == "ALCISTA" else -1,
            "confluencia": bool(s["confluencia"]),
            "vol_confirmado": bool(s["confirmado_volumen"]),
        })
    return pd.DataFrame(filas)


def retornos_adelante(df: pd.DataFrame, horizontes=HORIZONTES, costo_bps: float = 0.0) -> pd.DataFrame:
    """Retorno bruto LARGO por día de señal i: entra en Open[i+1], sale en Close[i+h]. Menos costo ida y vuelta."""
    o, c = df["Open"].values, df["Close"].values
    out = {}
    n = len(df)
    for h in horizontes:
        r = np.full(n, np.nan)
        for i in range(n - 1):
            j = i + h
            if j < n and j >= i + 1:
                r[i] = c[j] / o[i + 1] - 1
        out[h] = r
    return pd.DataFrame(out, index=df.index)


def _sin_solape(indices: list[int], h: int) -> list[int]:
    elegidos, ultimo = [], -10 ** 9
    for i in sorted(indices):
        if i >= ultimo + h:
            elegidos.append(i)
            ultimo = i
    return elegidos


def _t_stat(x: np.ndarray, media_ref: float) -> float:
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float((x.mean() - media_ref) / (sd / math.sqrt(len(x)))) if sd > 0 else float("nan")


@dataclass
class Resumen:
    grupo: str
    horizonte: int
    n: int
    acierto: float
    ret_medio: float
    ret_mediano: float
    ret_base: float
    exceso: float
    t_vs_base: float
    veredicto: str


def _trades_grupo(idx: list[int], direcciones: dict[int, int], fwd: pd.DataFrame, costo: float, h: int,
                  sin_solape: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Retorno neto de cada operación y su base propia (misma dirección, deriva media del activo, mismo costo)."""
    base_larga = fwd[h].dropna()
    ids = _sin_solape(idx, h) if sin_solape else sorted(idx)
    validos = [i for i in ids if not np.isnan(fwd[h].iloc[i])]
    if not validos:
        return np.array([]), np.array([])
    dirs = np.array([direcciones[i] for i in validos], dtype=float)
    r = np.array([direcciones[i] * fwd[h].iloc[i] - costo for i in validos])
    # Línea base honesta: lo que ganaría operar las MISMAS direcciones en días cualesquiera (long: +deriva,
    # corto: -deriva). Con el signo medio de todo el grupo se inflaba la "ventaja" en activos con tendencia.
    base_i = dirs * float(base_larga.mean()) - costo
    return r, base_i


def _veredicto(r: np.ndarray, base_i: np.ndarray) -> tuple[float, str]:
    t = _t_stat(r - base_i, 0.0)          # exceso por operación frente a su propia base
    if len(r) < MIN_N:
        return t, "insuficiente (n<30)"
    if np.isnan(t) or abs(t) < 2:
        return t, "no distinguible de azar"
    return t, ("ventaja" if r.mean() > base_i.mean() else "peor que la base")


def evaluar_grupo(nombre: str, idx: list[int], direcciones: dict[int, int], fwd: pd.DataFrame,
                  costo: float, sin_solape: bool = True) -> list[Resumen]:
    res = []
    for h in HORIZONTES:
        r, base_i = _trades_grupo(idx, direcciones, fwd, costo, h, sin_solape)
        if len(r) == 0:
            continue
        ret_base = float(base_i.mean())
        t, v = _veredicto(r, base_i)
        res.append(Resumen(nombre, h, len(r), float((r > 0).mean()), float(r.mean()), float(np.median(r)),
                           ret_base, float(r.mean() - ret_base), t, v))
    return res


def _grupos(senales: pd.DataFrame) -> dict[str, list[int]]:
    grupos: dict[str, list[int]] = {}
    for ev, g in senales.groupby("evento"):
        grupos[ev] = list(g["i"])
    grupos["TODAS (cualquier señal)"] = list(senales["i"])
    grupos["CONFLUENCIA SMC+CRT"] = list(senales.loc[senales["confluencia"], "i"])
    grupos["con volumen confirmado"] = list(senales.loc[senales["vol_confirmado"], "i"])
    grupos["ALCISTAS"] = list(senales.loc[senales["direccion"] == 1, "i"])
    grupos["BAJISTAS"] = list(senales.loc[senales["direccion"] == -1, "i"])
    return grupos


def backtest_estructura(df: pd.DataFrame, ticker: str = "", costo_bps: float = 5.0,
                        sin_solape: bool = True) -> pd.DataFrame:
    senales = generar_senales(df, ticker)
    if senales.empty:
        return pd.DataFrame()
    fwd = retornos_adelante(df)
    costo = costo_bps / 10_000.0
    dirs = dict(zip(senales["i"], senales["direccion"]))

    grupos = _grupos(senales)

    filas = []
    for nombre, idx in grupos.items():
        if idx:
            filas += [r.__dict__ for r in evaluar_grupo(nombre, idx, dirs, fwd, costo, sin_solape)]
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- canasta (varios activos juntos)
META_TICKERS = 3


def backtest_canasta(dfs: dict[str, pd.DataFrame], costo_bps: float = 5.0, sin_solape: bool = True) -> pd.DataFrame:
    """Junta las operaciones de varios activos para tener n suficiente. Cada operación se compara con la base
    de SU activo; el t se calcula sobre el exceso de todas las operaciones juntas.

    Un grupo solo se llama «ventaja» si además el exceso es positivo en al menos META_TICKERS activos
    (para que no dependa de un solo valor). Aviso: las operaciones de distintos activos en las mismas fechas
    están correlacionadas con el mercado, así que el t real es algo menor que el mostrado."""
    costo = costo_bps / 10_000.0
    acum: dict[tuple[str, int], list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for tk, df in dfs.items():
        if len(df) < CALENTAMIENTO + 20:
            continue
        senales = generar_senales(df, tk)
        if senales.empty:
            continue
        fwd = retornos_adelante(df)
        dirs = dict(zip(senales["i"], senales["direccion"]))
        for nombre, idx in _grupos(senales).items():
            for h in HORIZONTES:
                r, b = _trades_grupo(idx, dirs, fwd, costo, h, sin_solape)
                if len(r):
                    acum.setdefault((nombre, h), []).append((tk, r, b))
    filas = []
    for (nombre, h), partes in acum.items():
        r = np.concatenate([p[1] for p in partes])
        b = np.concatenate([p[2] for p in partes])
        t, v = _veredicto(r, b)
        pos = sum(1 for _, rr, bb in partes if len(rr) >= 5 and (rr - bb).mean() > 0)
        con_datos = sum(1 for _, rr, _b in partes if len(rr) >= 5)
        if v == "ventaja" and pos < META_TICKERS:
            v = f"ventaja solo en {pos} activo(s): no se repite"
        filas.append({"grupo": nombre, "horizonte": h, "n": len(r), "activos": con_datos, "activos_con_exceso": pos,
                      "acierto": float((r > 0).mean()), "ret_medio": float(r.mean()), "ret_base": float(b.mean()),
                      "exceso": float(r.mean() - b.mean()), "t_vs_base": t, "veredicto": v})
    return pd.DataFrame(filas).sort_values(["grupo", "horizonte"]).reset_index(drop=True) if filas else pd.DataFrame()


# ---------------------------------------------------------------- modelo (walk-forward)
def backtest_modelo(df: pd.DataFrame, costo_bps: float = 5.0, reentrenar_cada: int = 21,
                    edge_min: float = 0.05, entrenar_min: int = 250) -> dict:
    """Walk-forward: reentrena cada N velas SOLO con filas cuyo target ya era conocido; opera el horizonte de 5d."""
    from modelo_probabilidad import FEATURES, HORIZONTE, _nuevo_modelo, construir_features, construir_target

    d = construir_features(df)
    y = construir_target(d["Close"])
    X = d[FEATURES]
    o, c = df["Open"].values, df["Close"].values
    costo = costo_bps / 10_000.0

    registros = []
    validas = [i for i in range(entrenar_min, len(df) - HORIZONTE - 1) if not X.iloc[i].isna().any()]
    for ini in range(entrenar_min, len(df) - HORIZONTE - 1, reentrenar_cada):
        bloque = [i for i in validas if ini <= i < ini + reentrenar_cada]
        if not bloque:
            continue
        # entrena SOLO con filas cuyo target ya se conocía en el día `ini`
        tr = X.iloc[: ini - HORIZONTE + 1].join(y.rename("y")).dropna()
        if len(tr) < 120 or tr["y"].nunique() < 2:
            continue
        modelo = _nuevo_modelo().fit(tr[FEATURES], tr["y"].astype(int))
        proba = modelo.predict_proba(X.iloc[bloque])        # una sola predicción por bloque
        for k, i in enumerate(bloque):
            p = dict(zip(modelo.classes_, proba[k]))
            registros.append({
                "i": i, "ps": p.get(2, 0.0), "pb": p.get(0, 0.0),
                "ret": c[i + HORIZONTE] / o[i + 1] - 1,
                "real": int(y.iloc[i]) if not np.isnan(y.iloc[i]) else None,
                "pred": int(modelo.classes_[int(np.argmax(proba[k]))]),
            })

    r = pd.DataFrame(registros)
    if r.empty:
        return {"valido": False, "motivo": "Historial insuficiente."}

    r["dir"] = np.where(r["ps"] - r["pb"] >= edge_min, 1, np.where(r["ps"] - r["pb"] <= -edge_min, -1, 0))
    ops = r[r["dir"] != 0]
    elegidos = _sin_solape(list(ops["i"]), HORIZONTE)
    ops = ops[ops["i"].isin(elegidos)]
    rets = (ops["dir"] * ops["ret"] - costo).values
    base_larga = float(r["ret"].mean())
    base_i = ops["dir"].values.astype(float) * base_larga - costo      # deriva según la dirección de cada operación
    base = float(base_i.mean()) if len(base_i) else 0.0
    t_modelo = _t_stat(rets - base_i, 0.0) if len(rets) > 1 else float("nan")
    clase_comun = r["real"].dropna().mode().iloc[0]
    return {
        "valido": True,
        "dias_evaluados": len(r),
        "operaciones": len(ops),
        "acierto_clase": round(float((r["pred"] == r["real"]).mean()), 3),
        "acierto_base_clase_comun": round(float((r["real"] == clase_comun).mean()), 3),
        "acierto_operaciones": round(float((rets > 0).mean()), 3) if len(rets) else None,
        "ret_medio_op": round(float(rets.mean()), 5) if len(rets) else None,
        "ret_base": round(base, 5),
        "t_vs_base": round(t_modelo, 2) if len(rets) > 1 else None,
        "veredicto": ("insuficiente (n<30)" if len(rets) < MIN_N else
                      "no distinguible de azar" if abs(t_modelo) < 2 else
                      "ventaja" if rets.mean() > base else "peor que la base"),
    }


# ---------------------------------------------------------------- presentación
def formatear(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    f = df.copy()
    f["acierto"] = (f["acierto"] * 100).round(1).astype(str) + "%"
    for col in ("ret_medio", "ret_mediano", "ret_base", "exceso"):
        if col not in f:
            continue
        f[col] = (f[col] * 100).round(2).astype(str) + "%"
    f["t_vs_base"] = f["t_vs_base"].round(2).astype(object).where(f["t_vs_base"].notna(), "—")
    return f.rename(columns={"horizonte": "h(d)", "ret_medio": "ret medio", "ret_mediano": "ret mediano",
                             "ret_base": "base", "t_vs_base": "t vs base"})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Backtest de señales de estructura y modelo")
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--anos", type=int, default=5)
    ap.add_argument("--costo-bps", type=float, default=5.0, help="costo ida y vuelta por operación (pb)")
    ap.add_argument("--con-solape", action="store_true", help="no filtra señales solapadas (infla n)")
    ap.add_argument("--modelo", action="store_true", help="incluye walk-forward del modelo de probabilidad")
    ap.add_argument("--csv", default="", help="guarda el resumen en este CSV")
    ap.add_argument("--canasta", action="store_true", help="junta todos los tickers en un solo backtest (n mayor)")
    a = ap.parse_args(argv)

    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_rows", 200)
    if a.canasta:
        dfs = {}
        for t in a.tickers:
            try:
                dfs[t.upper()] = descargar(t.upper(), a.anos)
            except Exception as e:
                print(f"{t}: no se pudo descargar ({type(e).__name__})")
        res = backtest_canasta(dfs, a.costo_bps, sin_solape=not a.con_solape)
        if res.empty:
            print("Sin señales en la canasta.")
            return 0
        print(f"\n===== CANASTA: {', '.join(dfs)} | {a.anos} años | costo {a.costo_bps:g} pb =====")
        print(formatear(res).to_string(index=False))
        if a.csv:
            res.to_csv(a.csv, index=False)
            print(f"\nGuardado: {a.csv}")
        print("\nNota: resultados históricos; no garantizan resultados futuros.")
        return 0

    todos = []
    for t in a.tickers:
        t = t.upper()
        df = descargar(t, a.anos)
        if len(df) < CALENTAMIENTO + 20:
            print(f"{t}: historial insuficiente ({len(df)} velas)")
            continue
        print(f"\n===== {t} | {len(df)} velas | {df.index[0].date()} → {df.index[-1].date()} =====")
        res = backtest_estructura(df, t, a.costo_bps, sin_solape=not a.con_solape)
        if res.empty:
            print("Sin señales.")
        else:
            res.insert(0, "ticker", t)
            todos.append(res)
            print(formatear(res.drop(columns="ticker")).to_string(index=False))
        if a.modelo:
            print("\nModelo (walk-forward):", backtest_modelo(df, a.costo_bps))

    if todos and len(a.tickers) > 1:
        # agregado: n sumado no es exacto para el t; se muestra solo n y acierto ponderado
        agg = pd.concat(todos)
        print("\n===== AGREGADO (ponderado por n; t no recalculado) =====")
        g = agg.groupby(["grupo", "horizonte"]).apply(
            lambda x: pd.Series({
                "n": x["n"].sum(),
                "acierto": np.average(x["acierto"], weights=x["n"]),
                "ret_medio": np.average(x["ret_medio"], weights=x["n"]),
                "base": np.average(x["ret_base"], weights=x["n"]),
            }), include_groups=False).reset_index()
        g["acierto"] = (g["acierto"] * 100).round(1)
        g["ret_medio"] = (g["ret_medio"] * 100).round(2)
        g["base"] = (g["base"] * 100).round(2)
        print(g.to_string(index=False))
    if a.csv and todos:
        pd.concat(todos).to_csv(a.csv, index=False)
        print(f"\nGuardado: {a.csv}")
    print("\nNota: resultados históricos de pocos activos; no garantizan resultados futuros.")


if __name__ == "__main__":
    sys.exit(main())
