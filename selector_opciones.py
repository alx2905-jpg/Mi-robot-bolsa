from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm


def obtener_alerta_earnings(activo: yf.Ticker, fecha_vencimiento: str) -> dict:
    """
    Verifica si existe un reporte de resultados (Earnings) programado antes
    del vencimiento de la opción para alertar sobre riesgo de IV Crush.
    """
    try:
        venc_dt = datetime.strptime(fecha_vencimiento, "%Y-%m-%d").date()
        hoy = datetime.now().date()
        cal = activo.calendar

        fecha_earnings = None
        if isinstance(cal, dict) and "Earnings Date" in cal:
            fechas = cal["Earnings Date"]
            if isinstance(fechas, list) and len(fechas) > 0:
                fecha_earnings = fechas[0]
            elif hasattr(fechas, "date"):
                fecha_earnings = fechas.date()

        if fecha_earnings is None:
            df_ed = activo.earnings_dates
            if df_ed is not None and not df_ed.empty:
                futuras = [idx.date() for idx in df_ed.index if idx.date() >= hoy]
                if futuras:
                    fecha_earnings = min(futuras)

        if fecha_earnings:
            if hasattr(fecha_earnings, "date"):
                fecha_earnings = fecha_earnings.date()
            dias_para_earnings = (fecha_earnings - hoy).days
            cruza_vencimiento = hoy <= fecha_earnings <= venc_dt
            return {
                "tiene_fecha": True,
                "fecha": fecha_earnings.strftime("%Y-%m-%d"),
                "dias": dias_para_earnings,
                "riesgo_iv_crush": cruza_vencimiento,
            }
    except Exception:
        pass

    return {"tiene_fecha": False, "fecha": "N/D", "dias": None, "riesgo_iv_crush": False}


def calcular_iv_rank(df_diario: pd.DataFrame, iv_actual_pct: float) -> dict:
    """
    Estima el IV Rank (0 a 100%) comparando la volatilidad implícita actual
    contra el rango mínimo y máximo de volatilidad realizada de 20 días en el último año.
    """
    try:
        ret = np.log(df_diario["Close"] / df_diario["Close"].shift(1)).dropna()
        hv_20 = (ret.rolling(20).std() * np.sqrt(252) * 100).dropna().tail(252)
        if hv_20.empty:
            return {"iv_rank": 50.0, "estado": "NEUTRAL", "consejo": "Volatilidad en rango estándar."}

        hv_min = float(hv_20.min())
        hv_max = float(hv_20.max())
        if hv_max <= hv_min:
            iv_rank = 50.0
        else:
            iv_rank = float(np.clip(((iv_actual_pct - hv_min) / (hv_max - hv_min)) * 100, 0.0, 100.0))

        if iv_rank < 30:
            estado = "PRIMAS BARATAS (IV Bajo)"
            consejo = "Favorable para compra directa (Long Call / Long Put)."
        elif iv_rank <= 65:
            estado = "PRIMAS NORMALES (IV Medio)"
            consejo = "Equilibrio sano; ideales los Debit Spreads o compras ATM/OTM cercanas."
        else:
            estado = "PRIMAS CARAS (IV Alto)"
            consejo = "Cautela con compras directas; preferir Vertical Spreads para neutralizar Vega."

        return {"iv_rank": round(iv_rank, 1), "estado": estado, "consejo": consejo}
    except Exception:
        return {"iv_rank": 50.0, "estado": "NEUTRAL", "consejo": "Sin datos suficientes de rango IV."}


def seleccionar_top5_contratos(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    precio_actual: float,
    T: float,
    prob_call_rf: float,
    inteligencia_ia: dict | None,
    presupuesto_max: float,
    r: float = 0.045,
) -> tuple[str, float, pd.DataFrame]:
    """
    Combina el modelo cuantitativo (Random Forest) con el veredicto de los Agentes IA
    y filtra el Top 5 de contratos que caben en el presupuesto del usuario.
    """
    # 1. Fusión de probabilidad cuantitativa + análogos históricos IA
    prob_ia = None
    if inteligencia_ia and "metricas_probabilidad" in inteligencia_ia:
        prob_ia = inteligencia_ia["metricas_probabilidad"].get("prob_subida_15d", 50.0) / 100.0

    if prob_ia is not None:
        # Ponderación: 55% modelo técnico/cuantitativo + 45% evidencia histórica IA
        prob_alcista_final = (0.55 * prob_call_rf) + (0.45 * prob_ia)
    else:
        prob_alcista_final = prob_call_rf

    prob_bajista_final = 1.0 - prob_alcista_final

    if prob_alcista_final >= 0.52:
        direccion = "CALL"
        prob_dir = prob_alcista_final
        df_fuente = calls.copy()
    else:
        direccion = "PUT"
        prob_dir = prob_bajista_final
        df_fuente = puts.copy()

    candidatos = []
    for _, row in df_fuente.iterrows():
        bid = float(row.get("bid", 0) or 0)
        ask = float(row.get("ask", 0) or 0)
        last_p = float(row.get("lastPrice", 0) or 0)
        prima = round((bid + ask) / 2, 2) if (bid > 0 and ask > 0) else round(last_p, 2)
        costo_contrato = round(prima * 100, 2)

        # Filtrar contratos fuera de presupuesto o sin precio válido
        if costo_contrato <= 0 or costo_contrato > presupuesto_max:
            continue

        K = float(row["strike"])
        sigma = float(row.get("impliedVolatility", 0.35) or 0.35)
        oi = int(row.get("openInterest", 0) or 0)
        vol_opt = int(row.get("volume", 0) or 0)

        if T <= 0 or sigma <= 0:
            continue

        d1 = (np.log(precio_actual / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        if direccion == "CALL":
            delta = float(norm.cdf(d1))
            prob_itm = float(norm.cdf(d2)) * 100
            breakeven = round(K + prima, 2)
            dist_be_pct = round(((breakeven - precio_actual) / precio_actual) * 100, 2)
        else:
            delta = float(norm.cdf(d1) - 1)
            prob_itm = float(norm.cdf(-d2)) * 100
            breakeven = round(K - prima, 2)
            dist_be_pct = round(((precio_actual - breakeven) / precio_actual) * 100, 2)

        # Puntaje compuesto: premia Delta óptimo (0.35 - 0.65), liquidez (OI) y cercanía al breakeven
        score_delta = 100 - abs(abs(delta) - 0.45) * 120
        score_liq = min(30.0, np.log1p(oi + vol_opt) * 4.0)
        score_be = max(0.0, 40.0 - abs(dist_be_pct) * 4.0)
        score_total = round(max(1.0, score_delta + score_liq + score_be), 1)

        candidatos.append({
            "Tipo": direccion,
            "Strike ($)": K,
            "Prima ($)": prima,
            "Costo Total ($)": costo_contrato,
            "Breakeven ($)": breakeven,
            "Dist. BE (%)": f"{dist_be_pct:+.2f}%",
            "Delta (Δ)": round(delta, 3),
            "Prob. ITM (%)": f"{prob_itm:.1f}%",
            "Open Int.": oi,
            "Score IA": score_total,
        })

    if not candidatos:
        return direccion, round(prob_dir * 100, 1), pd.DataFrame()

    df_top = pd.DataFrame(candidatos).sort_values("Score IA", ascending=False).head(5)
    return direccion, round(prob_dir * 100, 1), df_top
