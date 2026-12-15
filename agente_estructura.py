"""Agente de estructura de mercado: SMC (CHoCH / BOS), CRT (Candle Range Theory),
soportes/resistencias y tamaño de posición.

Diseño: todo el cálculo de señales es determinístico y no usa red ni IA, así que
se puede reutilizar tal cual en el backtest (backtest.py). La IA solo redacta el
diagnóstico y es opcional (usar_ia=True).
"""
from __future__ import annotations

from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from registro import logger

VENTANA_PIVOTE = 4          # velas a cada lado para confirmar un swing
PERSISTENCIA_RUPTURA = 3    # una ruptura sigue "vigente" este nº de velas
UMBRAL_VOL_CONFIRMA = 1.2   # volumen relativo mínimo para marcar confirmación
MIN_VELAS = 35


# ----------------------------------------------------------------- utilidades
def hay_vela_en_formacion(df: pd.DataFrame) -> bool:
    """True si la última vela diaria corresponde a hoy y el mercado de EE. UU. aún no cerró."""
    try:
        ny = ZoneInfo("America/New_York")
        ahora = datetime.now(ny)
        ultima = pd.Timestamp(df.index[-1])
        ultima_fecha = ultima.date()
        if ultima_fecha != ahora.date():
            return False
        if ahora.weekday() >= 5:
            return False
        return dtime(9, 30) <= ahora.time() < dtime(16, 15)
    except Exception as _e:
        logger.warning("hay_vela_en_formacion: %s: %s", type(_e).__name__, _e)
        return False


def _atr(df: pd.DataFrame, n: int = 14) -> float:
    h, l, c = df["High"].values, df["Low"].values, df["Close"].values
    if len(df) < n + 1:
        return float(np.mean(h - l))
    pc = c[:-1]
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - pc), np.abs(l[1:] - pc)))
    return float(np.mean(tr[-n:]))


def detectar_pivotes(df: pd.DataFrame, ventana: int = VENTANA_PIVOTE) -> tuple[list[dict], list[dict]]:
    """Swing highs/lows confirmados (vectorizado). Empates: se toma el primer extremo."""
    highs, lows = df["High"].values.astype(float), df["Low"].values.astype(float)
    fechas = [str(i)[:10] for i in df.index]
    n = len(df)
    if n < 2 * ventana + 1:
        return [], []

    wh = np.lib.stride_tricks.sliding_window_view(highs, 2 * ventana + 1)
    wl = np.lib.stride_tricks.sliding_window_view(lows, 2 * ventana + 1)
    ch, cl = wh[:, ventana], wl[:, ventana]
    es_sh = (ch > wh[:, :ventana].max(axis=1)) & (ch >= wh[:, ventana + 1:].max(axis=1))
    es_sl = (cl < wl[:, :ventana].min(axis=1)) & (cl <= wl[:, ventana + 1:].min(axis=1))

    sh = [{"idx": int(i + ventana), "fecha": fechas[i + ventana], "precio": float(ch[i])}
          for i in np.flatnonzero(es_sh)]
    sl = [{"idx": int(i + ventana), "fecha": fechas[i + ventana], "precio": float(cl[i])}
          for i in np.flatnonzero(es_sl)]
    return sh, sl


def agrupar_niveles(pivotes: list[dict], tolerancia_pct: float) -> list[dict]:
    """Agrupa pivotes cercanos en zonas; tolerancia proporcional a la volatilidad (ATR)."""
    zonas: list[dict] = []
    for p in sorted(pivotes, key=lambda x: x["precio"]):
        for z in zonas:
            if abs(p["precio"] - z["nivel"]) / z["nivel"] <= tolerancia_pct:
                z["precios"].append(p["precio"])
                z["nivel"] = float(np.mean(z["precios"]))
                z["toques"] += 1
                break
        else:
            zonas.append({"nivel": p["precio"], "precios": [p["precio"]], "toques": 1})
    return zonas


def _nivel_cercano(zonas: list[dict], precio: float, arriba: bool) -> float | None:
    """Zona más cercana por encima (resistencia) o por debajo (soporte); toques desempatan."""
    cand = [z for z in zonas if (z["nivel"] > precio if arriba else z["nivel"] < precio)]
    if not cand:
        return None
    return min(cand, key=lambda z: (abs(z["nivel"] - precio), -z["toques"]))["nivel"]


# ------------------------------------------------------------------------ CRT
def analizar_crt(df: pd.DataFrame) -> dict:
    """
    Candle Range Theory sobre las dos últimas velas CERRADAS del DataFrame.
    - Sweep: barre UN solo extremo de la vela CRT y cierra DENTRO de su rango.
    - Expansión: cierra fuera del rango CRT.
    - Outside bar: barre ambos extremos (sin sesgo).
    """
    v_crt, v_act = df.iloc[-2], df.iloc[-1]
    hi, lo = round(float(v_crt["High"]), 2), round(float(v_crt["Low"]), 2)
    mid = round((hi + lo) / 2.0, 2)
    rango = max(1e-9, hi - lo)
    a_hi, a_lo, a_cl = float(v_act["High"]), float(v_act["Low"]), float(v_act["Close"])

    barre_low, barre_high = a_lo < lo, a_hi > hi
    dentro = lo <= a_cl <= hi

    sesgo, tipo = "NEUTRAL", "RANGO"
    patron = f"Dentro de rango CRT (${lo:.2f} - ${hi:.2f})"
    detalle = f"Rango CRT previo: Low ${lo:.2f} | 50% ${mid:.2f} | High ${hi:.2f}."

    if barre_low and barre_high:
        tipo = "OUTSIDE"
        patron = f"CRT OUTSIDE BAR (barrió ambos extremos de ${lo:.2f}-${hi:.2f})"
        detalle = "La vela barrió ambos lados del rango CRT: sin sesgo claro."
    elif barre_low and dentro:
        sesgo, tipo = "ALCISTA", "SWEEP"
        patron = f"CRT SWEEP ALCISTA (barrió Low ${lo:.2f} y cerró dentro en ${a_cl:.2f})"
        detalle = (f"Toma de liquidez bajo CRT Low (${lo:.2f}, mínimo ${a_lo:.2f}) con cierre dentro del rango. "
                   f"Objetivo CRT High: ${hi:.2f}.")
    elif barre_high and dentro:
        sesgo, tipo = "BAJISTA", "SWEEP"
        patron = f"CRT SWEEP BAJISTA (barrió High ${hi:.2f} y cerró dentro en ${a_cl:.2f})"
        detalle = (f"Toma de liquidez sobre CRT High (${hi:.2f}, máximo ${a_hi:.2f}) con cierre dentro del rango. "
                   f"Objetivo CRT Low: ${lo:.2f}.")
    elif a_cl > hi:
        sesgo, tipo = "ALCISTA", "EXPANSION"
        patron = f"CRT EXPANSIÓN ALCISTA (cierre sobre CRT High ${hi:.2f})"
        detalle = f"Expansión por encima del máximo CRT (${hi:.2f})."
    elif a_cl < lo:
        sesgo, tipo = "BAJISTA", "EXPANSION"
        patron = f"CRT EXPANSIÓN BAJISTA (cierre bajo CRT Low ${lo:.2f})"
        detalle = f"Expansión por debajo del mínimo CRT (${lo:.2f})."
    else:
        pos = (a_cl - lo) / rango * 100.0
        zona = "Premium (>50%)" if a_cl >= mid else "Discount (<50%)"
        patron = f"CRT RANGO (zona {zona} • {pos:.0f}%)"

    return {"crt_high": hi, "crt_low": lo, "crt_mid": mid, "sesgo_crt": sesgo,
            "tipo_crt": tipo, "patron_crt": patron, "detalle_crt": detalle}


# ------------------------------------------------------------------- agente
class AgenteEstructuraMercado:
    """Analiza estructura SMC + CRT + niveles. Determinístico; la IA es opcional."""

    def _respuesta_vacia(self, motivo: str) -> dict:
        return {
            "estado_estructura": "DATOS INSUFICIENTES", "tipo_alerta": "NEUTRAL", "severidad": "INFO",
            "titular": "Historial corto para análisis estructural", "soporte_clave": 0.0,
            "resistencia_clave": 0.0, "ruptura_nivel": "Sin ruptura", "volumen_relativo": 1.0,
            "patron_crt": "N/D", "tipo_crt": "N/D", "crt_low": 0.0, "crt_high": 0.0,
            "evento_smc": "NINGUNO", "confluencia": False, "confirmado_volumen": False,
            "vela_en_formacion_descartada": False, "diagnostico_experto": motivo,
        }

    def calcular_senal(self, df: pd.DataFrame, ticker: str = "", solo_velas_cerradas: bool = True) -> dict:
        """Núcleo sin red ni IA. Usa SOLO datos hasta la última fila (sin mirar el futuro)."""
        d = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
        descartada = False
        if solo_velas_cerradas and len(d) > 1 and hay_vela_en_formacion(d):
            d = d.iloc[:-1]
            descartada = True
        d = d.tail(140)
        if len(d) < MIN_VELAS:
            r = self._respuesta_vacia("Se requieren al menos 35 velas para trazar pivotes.")
            r["vela_en_formacion_descartada"] = descartada
            return r

        closes = d["Close"].values.astype(float)
        precio, prev = float(closes[-1]), float(closes[-2])

        # Volumen relativo: vela actual vs promedio de las 20 previas (sin incluirla)
        vol_prom = float(d["Volume"].iloc[-21:-1].mean())
        vol_rel = round(float(d["Volume"].iloc[-1]) / vol_prom, 2) if vol_prom > 0 else 1.0
        confirma_vol = vol_rel >= UMBRAL_VOL_CONFIRMA

        crt = analizar_crt(d)
        sh, sl = detectar_pivotes(d)

        tol = float(np.clip(0.6 * _atr(d) / precio, 0.007, 0.03))
        zonas_res = agrupar_niveles(sh, tol)
        zonas_sup = agrupar_niveles(sl, tol)
        resistencia = _nivel_cercano(zonas_res, precio, arriba=True)
        soporte = _nivel_cercano(zonas_sup, precio, arriba=False)
        resistencia = round(resistencia if resistencia else float(d["High"].tail(30).max()), 2)
        soporte = round(soporte if soporte else float(d["Low"].tail(30).min()), 2)

        # ---- Estructura SMC -------------------------------------------------
        estado, evento, alerta, sev = "CONSOLIDACIÓN / RANGO", "NINGUNO", "NEUTRAL", "INFO"
        titular = (f"{ticker}: estructura lateral entre soporte ${soporte} y resistencia ${resistencia} "
                   f"| {crt['patron_crt']}").strip()

        def rompio_arriba(nivel: float) -> bool:
            ventana = closes[-(PERSISTENCIA_RUPTURA + 1):-1]
            return precio > nivel and bool(np.any(ventana <= nivel))

        def rompio_abajo(nivel: float) -> bool:
            ventana = closes[-(PERSISTENCIA_RUPTURA + 1):-1]
            return precio < nivel and bool(np.any(ventana >= nivel))

        if len(sh) >= 2 and len(sl) >= 2:
            sh1, sh2 = sh[-2]["precio"], sh[-1]["precio"]
            sl1, sl2 = sl[-2]["precio"], sl[-1]["precio"]
            bajista = sh2 < sh1 and sl2 < sl1       # LH + LL
            alcista = sh2 > sh1 and sl2 > sl1       # HH + HL

            if bajista and rompio_arriba(sh2):
                estado, evento, alerta, sev = "CHoCH ALCISTA (FIN DE BAJADA)", "CHOCH_ALCISTA", "ALCISTA", "ALTA"
                titular = f"🔄 CHoCH ALCISTA ({ticker}): ruptura del último máximo descendente (${sh2:.2f}) | {crt['patron_crt']}"
            elif alcista and rompio_abajo(sl2):
                estado, evento, alerta, sev = "CHoCH BAJISTA (FIN DE SUBIDA)", "CHOCH_BAJISTA", "BAJISTA", "ALTA"
                titular = f"🔄 CHoCH BAJISTA ({ticker}): pérdida del último mínimo ascendente (${sl2:.2f}) | {crt['patron_crt']}"
            elif alcista:
                estado = "TENDENCIA ALCISTA (HH + HL)"
                if rompio_arriba(sh2):
                    evento, alerta, sev = "BOS_ALCISTA", "ALCISTA", "MEDIA"
                    titular = f"🚀 BOS ALCISTA ({ticker}): ruptura de máximo previo (${sh2:.2f}) | {crt['patron_crt']}"
            elif bajista:
                estado = "TENDENCIA BAJISTA (LH + LL)"
                if rompio_abajo(sl2):
                    evento, alerta, sev = "BOS_BAJISTA", "BAJISTA", "MEDIA"
                    titular = f"🔻 BOS BAJISTA ({ticker}): ruptura de mínimo previo (${sl2:.2f}) | {crt['patron_crt']}"
            elif sh2 < sh1 and sl2 > sl1:
                estado = "COMPRESIÓN (máximos menores, mínimos mayores)"
            else:
                estado = "EXPANSIÓN LATERAL (máximos mayores, mínimos menores)"

        # ---- Ruptura de soporte/resistencia (con persistencia) --------------
        ruptura = "Dentro del rango clave"
        if rompio_arriba(resistencia):
            ruptura = f"RUPTURA RESISTENCIA (${resistencia:.2f}) • Vol {vol_rel}x"
            if sev == "INFO":
                alerta, sev, evento = "ALCISTA", "ALTA" if confirma_vol else "MEDIA", "RUPTURA_RESISTENCIA"
                titular = f"💥 RUPTURA DE RESISTENCIA ({ticker}): supera ${resistencia:.2f} (Vol {vol_rel}x) | {crt['patron_crt']}"
        elif rompio_abajo(soporte):
            ruptura = f"RUPTURA SOPORTE (${soporte:.2f}) • Vol {vol_rel}x"
            if sev == "INFO":
                alerta, sev, evento = "BAJISTA", "ALTA" if confirma_vol else "MEDIA", "RUPTURA_SOPORTE"
                titular = f"💥 RUPTURA DE SOPORTE ({ticker}): pierde ${soporte:.2f} (Vol {vol_rel}x) | {crt['patron_crt']}"
        elif crt["tipo_crt"] == "SWEEP" and sev == "INFO":
            alerta, sev, evento = crt["sesgo_crt"], "MEDIA", "CRT_SWEEP"
            titular = f"🕯️ {crt['patron_crt']} en {ticker} (soporte ${soporte} / resistencia ${resistencia})"
        else:
            dist_r = (resistencia - precio) / precio * 100
            dist_s = (precio - soporte) / precio * 100
            if 0 <= dist_r <= 1.5:
                ruptura = f"Testeando resistencia ${resistencia:.2f} (a {dist_r:.1f}%)"
            elif 0 <= dist_s <= 1.5:
                ruptura = f"Testeando soporte ${soporte:.2f} (a {dist_s:.1f}%)"

        if sev == "INFO" and evento == "NINGUNO":
            titular = (f"{ticker}: {estado} · soporte ${soporte} / resistencia ${resistencia} "
                       f"| {crt['patron_crt']}").strip()

        # ---- Confluencia: dos fuentes DISTINTAS en la misma dirección --------
        # (evento estructural SMC/ruptura de nivel) + (CRT SWEEP, no expansión: la expansión es
        #  prácticamente la misma ruptura vista dos veces).
        smc_dir = alerta if evento in {"CHOCH_ALCISTA", "CHOCH_BAJISTA", "BOS_ALCISTA", "BOS_BAJISTA",
                                       "RUPTURA_RESISTENCIA", "RUPTURA_SOPORTE"} else "NEUTRAL"
        confluencia = smc_dir != "NEUTRAL" and crt["tipo_crt"] == "SWEEP" and smc_dir == crt["sesgo_crt"]
        if confluencia:
            titular = f"🔥 CONFLUENCIA SMC + CRT ({alerta}): " + titular

        return {
            "estado_estructura": estado, "tipo_alerta": alerta, "severidad": sev, "titular": titular,
            "soporte_clave": soporte, "resistencia_clave": resistencia, "ruptura_nivel": ruptura,
            "volumen_relativo": vol_rel, "patron_crt": crt["patron_crt"], "tipo_crt": crt["tipo_crt"],
            "sesgo_crt": crt["sesgo_crt"], "crt_low": crt["crt_low"], "crt_high": crt["crt_high"],
            "detalle_crt": crt["detalle_crt"], "evento_smc": evento, "confluencia": confluencia,
            "confirmado_volumen": confirma_vol, "vela_en_formacion_descartada": descartada,
            "precio_referencia": round(precio, 2),
        }

    def analizar_estructura(self, ticker: str, df: pd.DataFrame, usar_ia: bool = False,
                            solo_velas_cerradas: bool = True) -> dict:
        """Señal determinística + diagnóstico (texto por reglas; IA solo si usar_ia=True)."""
        r = self.calcular_senal(df, ticker, solo_velas_cerradas)
        if r["estado_estructura"] == "DATOS INSUFICIENTES":
            return r
        r["diagnostico_experto"] = self._lectura(ticker, r, usar_ia)
        return r

    # ------------------------------------------------------------- redacción
    @staticmethod
    def _lectura_reglas(r: dict) -> str:
        vol = (f"Volumen de {r['volumen_relativo']}x respalda el movimiento."
               if r["confirmado_volumen"] else f"Volumen moderado ({r['volumen_relativo']}x).")
        conf = " Confluencia SMC + CRT en la misma dirección." if r["confluencia"] else ""
        nota = " (Vela del día en formación descartada.)" if r["vela_en_formacion_descartada"] else ""
        return (f"SMC: {r['estado_estructura']} (soporte ${r['soporte_clave']:.2f} | "
                f"resistencia ${r['resistencia_clave']:.2f}). CRT: {r['detalle_crt']} {vol}{conf}{nota}")

    def _lectura(self, ticker: str, r: dict, usar_ia: bool) -> str:
        base = self._lectura_reglas(r)
        if not usar_ia:
            return base
        try:
            from ai_brain import CerebroFinanciero  # import perezoso: el backtest no lo necesita
            prompt = (
                f"Eres un analista técnico. En máximo 2 oraciones en español, describe qué implica esta lectura "
                f"para {ticker} (${r['precio_referencia']}): {base} "
                "Describe el escenario y el nivel de invalidación; no des órdenes de compra o venta."
            )
            return CerebroFinanciero().filtrar_rapido(prompt, json_mode=False).strip() or base
        except Exception as _e:
            logger.warning("_lectura: %s: %s", type(_e).__name__, _e)
            return base


# ---------------------------------------------------------- gestión de riesgo
def calcular_tamano_posicion(
    capital_cuenta: float,
    riesgo_pct: float,
    costo_contrato_usd: float,
    stop_loss_prima_pct: float = 50.0,
    max_inversion_pct_capital: float = 25.0,
) -> dict:
    """
    Cuántos contratos comprar sin exceder el riesgo definido NI la exposición máxima.
    - contratos_sugeridos: según el stop sobre la prima (puede fallar por gaps/iliquidez).
    - contratos_peor_caso: si la prima se va a cero (pérdida del 100%).
    """
    if capital_cuenta <= 0 or costo_contrato_usd <= 0:
        return {"riesgo_max_usd": 0.0, "perdida_por_contrato": 0.0, "contratos_sugeridos": 0,
                "contratos_peor_caso": 0, "inversion_total": 0.0, "riesgo_real_usd": 0.0,
                "perdida_maxima_usd": 0.0, "mensaje": "Capital o costo de contrato inválido."}

    stop = min(max(stop_loss_prima_pct, 1.0), 100.0)
    riesgo_max = capital_cuenta * (riesgo_pct / 100.0)
    perdida_stop = costo_contrato_usd * (stop / 100.0)
    tope_exposicion = capital_cuenta * (max_inversion_pct_capital / 100.0)

    por_stop = int(riesgo_max // max(perdida_stop, 0.01))
    por_exposicion = int(tope_exposicion // costo_contrato_usd)
    contratos = max(0, min(por_stop, por_exposicion))
    peor_caso = int(riesgo_max // costo_contrato_usd)

    mensaje = ""
    if contratos == 0:
        if por_exposicion == 0:
            mensaje = (f"Un contrato (${costo_contrato_usd:,.0f}) supera la exposición máxima "
                       f"({max_inversion_pct_capital:.0f}% del capital = ${tope_exposicion:,.0f}).")
        else:
            mensaje = (f"Con riesgo de ${riesgo_max:,.0f} y stop del {stop:.0f}%, un contrato arriesga "
                       f"${perdida_stop:,.0f}: no cabe. Busca una prima menor o ajusta el riesgo.")
    elif contratos > peor_caso:
        mensaje = (f"Si la prima se va a cero perderías ${contratos * costo_contrato_usd:,.0f}, más que "
                   f"tu riesgo definido (${riesgo_max:,.0f}). El stop no está garantizado (gaps, spreads).")

    return {
        "riesgo_max_usd": round(riesgo_max, 2),
        "perdida_por_contrato": round(perdida_stop, 2),
        "contratos_sugeridos": contratos,
        "contratos_peor_caso": peor_caso,
        "inversion_total": round(contratos * costo_contrato_usd, 2),
        "riesgo_real_usd": round(contratos * perdida_stop, 2),
        "perdida_maxima_usd": round(contratos * costo_contrato_usd, 2),
        "mensaje": mensaje,
    }
