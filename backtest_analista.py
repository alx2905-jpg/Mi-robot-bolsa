"""Backtest del PROPIO analista de gráfico: ¿sus veredictos y su puntaje anticipan algo que el azar no explique?

Método (sin mirar el futuro): cada `paso` sesiones se corta la historia hasta ese día, se corre `analista_grafico.analizar` tal cual
lo vería el usuario ese día y se registra veredicto y puntaje. Luego se mide el retorno hacia adelante: entrada = apertura de la sesión
siguiente, salida = cierre h sesiones después de la señal, con costo. Cada grupo se compara con el retorno medio de ese mismo activo
(base) y se parte la historia en ENTRENAMIENTO (60 %) y VALIDACIÓN (40 %, los años recientes).

«Ventaja demostrada» exige en validación: n ≥ 30 (sin solapar operaciones), t ≥ 2.5, exceso > 0 sobre la base, exceso > 0 en
entrenamiento y exceso > 0 en al menos 3 activos. Limitaciones: no incluye SPY/VIX/noticias ni los marcos cortos; usa los activos que
se le den (sesgo de supervivencia si son los ganadores de hoy).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import analista_grafico as ag
from laboratorio import MIN_N, T_MIN, _naive, _sin_solape, _t, descargar, retorno_adelante

MINIMO_VELAS = 260
HORIZONTES = (5, 10, 21)
FRACCION_ENTRENAMIENTO = 0.6
MIN_ACTIVOS = 3
# grupo -> (descripción, filtro, dirección). La dirección decide si se mide largo (+1) o corto (-1).
GRUPOS = {
    "COMPRAR": ("veredicto COMPRAR", lambda o: o["veredicto"] == "COMPRAR", 1),
    "VENDER / REDUCIR": ("veredicto VENDER / REDUCIR", lambda o: o["veredicto"].startswith("VENDER"), -1),
    "ESPERAR": ("veredicto ESPERAR (diagnóstico)", lambda o: o["veredicto"] == "ESPERAR", 1),
    "PUNTAJE >= 3": ("puntaje de confluencias ≥ 3", lambda o: o["puntaje"] >= 3, 1),
    "PUNTAJE <= -3": ("puntaje de confluencias ≤ -3 (corto)", lambda o: o["puntaje"] <= -3, -1),
    "TENDENCIA ALCISTA": ("tendencia EMA alcista", lambda o: o["tendencia"] == "ALCISTA", 1),
}


def observaciones(df: pd.DataFrame, ticker: str, paso: int = 5, minimo: int = MINIMO_VELAS, ventana: int = 700) -> pd.DataFrame:
    """Veredicto del analista cada `paso` sesiones y retornos hacia adelante. Solo usa datos hasta el día de la señal."""
    df = df.copy()
    df.index = _naive(pd.DatetimeIndex(df.index))
    fwd = {h: retorno_adelante(df, h).to_numpy() for h in HORIZONTES}
    filas, nombres = [], []
    for i in range(minimo, len(df) - max(HORIZONTES) - 1, paso):
        a = ag.analizar(df.iloc[max(0, i + 1 - ventana):i + 1], None)
        if not a.get("ok"):
            continue
        filas.append({"fecha": df.index[i], "pos": i, "ticker": ticker, "veredicto": a["veredicto"], "puntaje": a["puntaje"],
                      "tendencia": a["tendencia"], **{f"f{k}": f["valor"] for k, f in enumerate(a["factores"])},
                      **{f"r{h}": fwd[h][i] for h in HORIZONTES}})
        nombres = nombres or [f["factor"] for f in a["factores"]]
    out = pd.DataFrame(filas)
    out.attrs["factores"] = nombres
    return out


def _evaluar(obs: pd.DataFrame, base: dict[str, float], filtro, direccion: int, h: int, costo: float) -> dict | None:
    """Exceso medio por operación (sin solapar por activo) sobre la base del mismo activo; t, n y activos con exceso positivo."""
    exc, por_activo = [], {}
    for tk, g in obs.groupby("ticker"):
        g = g[g.apply(filtro, axis=1)] if len(g) else g
        if g.empty:
            continue
        pos = set(_sin_solape(g["pos"].tolist(), h))
        g = g[g["pos"].isin(pos)]
        r = g[f"r{h}"].dropna().to_numpy()
        if len(r) == 0:
            continue
        e = direccion * r - costo - direccion * base[tk][h]
        exc += e.tolist()
        por_activo[tk] = float(np.mean(e))
    if not exc:
        return None
    x = np.array(exc)
    return {"n": int(len(x)), "activos": len(por_activo), "activos_con_exceso": sum(v > 0 for v in por_activo.values()),
            "exceso": float(x.mean()), "t": _t(x), "acierto": float((x > 0).mean())}


def veredicto(entren: dict | None, valid: dict | None) -> str:
    if not valid or valid["n"] < MIN_N:
        return f"muestra insuficiente (n<{MIN_N})"
    if (valid["exceso"] > 0 and valid["t"] >= T_MIN and entren and entren["exceso"] > 0
            and valid["activos_con_exceso"] >= MIN_ACTIVOS):
        return "VENTAJA en validación (confirmar hacia adelante)"
    return "no demostrada"


def correr(dfs: dict[str, pd.DataFrame], costo_bps: float = 5.0, paso: int = 1) -> pd.DataFrame:
    costo = costo_bps / 10000.0
    partes = [observaciones(df, tk, paso) for tk, df in dfs.items()]
    partes = [p for p in partes if not p.empty]
    if not partes:
        return pd.DataFrame()
    nombres = next((p.attrs["factores"] for p in partes if p.attrs.get("factores")), [])
    obs = pd.concat(partes, ignore_index=True)
    base = {tk: {h: float(np.nanmean(g[f"r{h}"])) for h in HORIZONTES} for tk, g in obs.groupby("ticker")}
    ini, fin = obs["fecha"].min(), obs["fecha"].max()
    corte = ini + (fin - ini) * FRACCION_ENTRENAMIENTO
    tramos = {"entrenamiento": obs[obs["fecha"] <= corte], "validación": obs[obs["fecha"] > corte]}
    grupos = dict(GRUPOS)
    for k, nom in enumerate(nombres):             # cada factor del puntaje por separado: +1 se mide largo, -1 corto
        for val, d in ((1, 1), (-1, -1)):
            grupos[f"Factor {nom} = {val:+d}"] = (nom, (lambda o, k=k, val=val: o[f"f{k}"] == val), d)
    filas = []
    for nombre, (desc, filtro, d) in grupos.items():
        for h in HORIZONTES:
            r = {t: _evaluar(o, base, filtro, d, h, costo) if len(o) else None for t, o in tramos.items()}
            ver = veredicto(r["entrenamiento"], r["validación"])
            for t, res in r.items():
                vacio = {"n": 0, "activos": 0, "activos_con_exceso": 0, "exceso": np.nan, "t": np.nan, "acierto": np.nan}
                filas.append({"grupo": nombre, "tramo": t, "horizonte": h, **(res or vacio), "veredicto": ver})   # n=0 también se muestra
    out = pd.DataFrame(filas)
    out.attrs["corte"] = str(corte.date())
    out.attrs["observaciones"] = len(obs)
    return out


def formatear(df: pd.DataFrame) -> pd.DataFrame:
    v = df[df["tramo"] == "validación"].copy()
    for c in ("exceso", "acierto"):
        v[c] = (v[c] * 100).round(2)
    v["t"] = v["t"].round(2)
    return v[["grupo", "horizonte", "n", "activos", "activos_con_exceso", "acierto", "exceso", "t", "veredicto"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Backtest del analista de gráfico con validación fuera de muestra")
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--anos", type=int, default=10)
    ap.add_argument("--costo-bps", type=float, default=5.0)
    ap.add_argument("--paso", type=int, default=1, help="cada cuántas sesiones se evalúa (1 = todas; no se pierden señales de un solo día)")
    ap.add_argument("--csv", default="")
    a = ap.parse_args(argv)
    dfs = {}
    for t in a.tickers:
        try:
            dfs[t.upper()] = descargar(t.upper(), a.anos)
        except Exception as e:
            print(f"{t}: no se pudo descargar ({type(e).__name__})")
    res = correr(dfs, a.costo_bps, a.paso)
    if res.empty:
        print("Sin datos.")
        return 0
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(f"===== BACKTEST DEL ANALISTA | {len(dfs)} activos | {a.anos} años | {res.attrs['observaciones']} observaciones | "
          f"costo {a.costo_bps:g} pb | entrenamiento hasta {res.attrs['corte']}, validación después =====")
    print(formatear(res).to_string(index=False))
    if a.csv:
        res.to_csv(a.csv, index=False)
        print(f"\nGuardado: {a.csv}")
    print("\nExceso = retorno por operación menos el retorno medio del mismo activo (base) y el costo; los cortos miden la caída. "
          "No incluye SPY/VIX/noticias ni marcos cortos. Resultados históricos no garantizan el futuro.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
