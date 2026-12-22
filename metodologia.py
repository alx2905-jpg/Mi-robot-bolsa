"""Herramientas de «acción del precio» (price action) del método top-down: quiebres de estructura, zonas de oferta y
demanda, ruptura + retesteo, compresión de volatilidad, números redondos y volumen relativo.

Todas son determinísticas, trabajan solo con velas cerradas y no usan indicadores (salvo las medias que recibe
`compresion` ya calculadas)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

VOL_QUIEBRE_MIN = 1.3        # volumen de la vela de quiebre / promedio de 20 velas para llamarlo «con volumen»
VOL_PICO = 1.5


def volumen_relativo(d: pd.DataFrame, n: int = 20) -> float:
    """Volumen de la última vela dividido por el promedio de las n anteriores."""
    vol = d["Volume"].astype(float)
    if len(vol) < n + 1:
        return float("nan")
    base = float(vol.iloc[-n - 1:-1].mean())
    return float(vol.iloc[-1] / base) if base > 0 else float("nan")


def quiebre_estructura(estructura: str, sh: list[dict], sl: list[dict], precio: float, vol_rel: float) -> dict | None:
    """BOS (continuación) o CHoCH (cambio de carácter) de la última vela cerrada frente al último pivote."""
    if not sh or not sl or estructura not in ("ALCISTA", "BAJISTA"):
        return None
    ult_h, ult_l = sh[-1]["precio"], sl[-1]["precio"]
    if estructura == "BAJISTA" and precio > ult_h:
        tipo, signo, nivel = "CHoCH alcista", 1, ult_h
    elif estructura == "ALCISTA" and precio < ult_l:
        tipo, signo, nivel = "CHoCH bajista", -1, ult_l
    elif estructura == "ALCISTA" and precio > ult_h:
        tipo, signo, nivel = "BOS alcista", 1, ult_h
    elif estructura == "BAJISTA" and precio < ult_l:
        tipo, signo, nivel = "BOS bajista", -1, ult_l
    else:
        return None
    con_volumen = bool(not math.isnan(vol_rel) and vol_rel >= VOL_QUIEBRE_MIN)
    return {"tipo": tipo, "signo": signo, "nivel": round(float(nivel), 2), "vol_rel": None if math.isnan(vol_rel) else round(vol_rel, 2),
            "con_volumen": con_volumen}


def zonas_oferta_demanda(d: pd.DataFrame, atr: float, precio: float, ventana: int = 250, n: int = 2) -> tuple[list[dict], list[dict]]:
    """Zonas de donde salieron movimientos explosivos (vela de cuerpo ≥ 1.5 ATR y ≥ 60 % de su rango).
    La zona es la vela anterior (la «base»). Solo se conservan las que el precio no ha invalidado desde entonces."""
    t = d.tail(ventana)
    o, h, l, c = (t[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    cuerpo, rango = np.abs(c - o), np.maximum(h - l, 1e-9)
    explosiva = (cuerpo >= 1.5 * atr) & (cuerpo >= 0.6 * rango)
    demanda, oferta = [], []
    for i in np.flatnonzero(explosiva[:-1]):
        if i == 0:
            continue
        bajo, alto = float(l[i - 1]), float(h[i - 1])
        if alto - bajo < 0.3 * atr:
            centro = (alto + bajo) / 2
            bajo, alto = centro - 0.15 * atr, centro + 0.15 * atr
        zona = {"bajo": round(bajo, 2), "alto": round(alto, 2), "fecha": str(t.index[i])[:16]}
        if c[i] > o[i] and bool((c[i + 1:] >= bajo).all()) and alto < precio:
            demanda.append(zona)
        elif c[i] < o[i] and bool((c[i + 1:] <= alto).all()) and bajo > precio:
            oferta.append(zona)
    demanda = sorted(demanda, key=lambda z: precio - z["alto"])[:n]
    oferta = sorted(oferta, key=lambda z: z["bajo"] - precio)[:n]
    return demanda, oferta


def ruptura_y_retesteo(d: pd.DataFrame, zonas_res: list[dict], zonas_sup: list[dict], atr: float, vela_signo: int,
                       max_barras: int = 15) -> dict | None:
    """Ruptura de una zona con cierre, regreso a tocarla sin perderla y (si la hay) vela de rechazo.
    zonas_*: dicts con 'bajo' y 'alto'. Devuelve la ruptura más reciente."""
    c, h, l = (d[k].to_numpy(float) for k in ("Close", "High", "Low"))
    vol = d["Volume"].astype(float).to_numpy()
    n = len(d)
    hallazgos = []

    def vol_rel(j: int) -> float:
        base = vol[max(0, j - 20):j].mean() if j > 0 else float("nan")
        return float(vol[j] / base) if base and base > 0 else float("nan")

    for z in zonas_res:                                         # ruptura alcista de una resistencia
        lo, hi = z["bajo"], z["alto"]
        for j in range(n - 1, max(n - max_barras - 1, 0), -1):
            if c[j] > hi and c[j - 1] <= hi:
                tocó = j < n - 1 and bool((l[j + 1:] <= hi + 0.25 * atr).any())
                if bool((c[j:] >= lo).all()) and tocó:
                    hallazgos.append({"direccion": "ALCISTA", "zona": [lo, hi], "vol_ruptura": round(vol_rel(j), 2),
                                      "estado": "confirmado" if vela_signo > 0 else "en retesteo", "barras": n - 1 - j})
                break
    for z in zonas_sup:                                         # ruptura bajista de un soporte
        lo, hi = z["bajo"], z["alto"]
        for j in range(n - 1, max(n - max_barras - 1, 0), -1):
            if c[j] < lo and c[j - 1] >= lo:
                tocó = j < n - 1 and bool((h[j + 1:] >= lo - 0.25 * atr).any())
                if bool((c[j:] <= hi).all()) and tocó:
                    hallazgos.append({"direccion": "BAJISTA", "zona": [lo, hi], "vol_ruptura": round(vol_rel(j), 2),
                                      "estado": "confirmado" if vela_signo < 0 else "en retesteo", "barras": n - 1 - j})
                break
    return min(hallazgos, key=lambda x: x["barras"]) if hallazgos else None


def compresion(d: pd.DataFrame, atr: float, ema_corta: float, ema_media: float) -> bool:
    """Squeeze: velas mucho más pequeñas que antes y medias juntas (el precio suele acelerar al salir)."""
    rango = (d["High"] - d["Low"]).astype(float)
    if len(rango) < 47 or math.isnan(ema_corta) or math.isnan(ema_media):
        return False
    reciente, previo = float(rango.iloc[-7:].mean()), float(rango.iloc[-47:-7].mean())
    return bool(previo > 0 and reciente / previo < 0.7 and abs(ema_corta - ema_media) < 1.0 * atr)


def numeros_redondos(precio: float, atr: float) -> dict:
    """Números redondos más cercanos (donde suelen concentrarse órdenes y contratos de opciones)."""
    paso = 0.5 if precio < 5 else 1 if precio < 20 else 5 if precio < 100 else 10 if precio < 300 else 50 if precio < 1000 else 100
    abajo = math.floor(precio / paso) * paso
    if abs(abajo - precio) < 1e-9:
        abajo -= paso
    arriba = abajo + paso if abajo + paso > precio + 1e-9 else abajo + 2 * paso
    return {"arriba": round(arriba, 2), "abajo": round(abajo, 2), "paso": paso,
            "pegado": bool(min(arriba - precio, precio - abajo) <= 0.5 * atr)}
