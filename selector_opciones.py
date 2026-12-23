from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from registro import logger

MIN_OPEN_INTEREST = 50
MAX_SPREAD_PCT = 25.0        # (ask - bid) / mid, en %
IV_MIN, IV_MAX = 0.05, 3.0   # rango razonable de IV (5% - 300%); fuera de él, yfinance suele traer basura
EDGE_MINIMO = 0.05           # diferencia mínima prob_sube - prob_baja para operar una dirección


def _num(valor, default: float = 0.0) -> float:
    """float seguro: yfinance devuelve NaN/None en bid, ask, volumen u open interest fuera de horario."""
    try:
        x = float(valor)
    except (TypeError, ValueError):
        return default
    return x if np.isfinite(x) else default


def _a_fecha(valor) -> date | None:
    if valor is None:
        return None
    if isinstance(valor, datetime):
        return valor.date()
    if isinstance(valor, date):
        return valor
    if hasattr(valor, "to_pydatetime"):
        return valor.to_pydatetime().date()
    return None


def obtener_alerta_earnings(activo: yf.Ticker, fecha_vencimiento: str) -> dict:
    """Detecta reporte de resultados antes del vencimiento (riesgo de IV Crush)."""
    vacio = {"tiene_fecha": False, "fecha": "N/D", "dias": None, "riesgo_iv_crush": False}
    try:
        venc = datetime.strptime(fecha_vencimiento, "%Y-%m-%d").date()
        hoy = datetime.now().date()
        proxima = None

        cal = activo.calendar
        if isinstance(cal, dict) and cal.get("Earnings Date"):
            fechas = cal["Earnings Date"]
            candidatas = [_a_fecha(f) for f in (fechas if isinstance(fechas, (list, tuple)) else [fechas])]
            futuras = [f for f in candidatas if f and f >= hoy]
            proxima = min(futuras) if futuras else None

        if proxima is None:
            df_ed = activo.earnings_dates
            if df_ed is not None and not df_ed.empty:
                futuras = [f for f in (_a_fecha(i) for i in df_ed.index) if f and f >= hoy]
                proxima = min(futuras) if futuras else None

        if proxima:
            return {"tiene_fecha": True, "fecha": proxima.strftime("%Y-%m-%d"),
                    "dias": (proxima - hoy).days, "riesgo_iv_crush": hoy <= proxima <= venc}
    except Exception as _e:
        logger.warning("obtener_alerta_earnings: %s: %s", type(_e).__name__, _e)
        pass
    return vacio


def calcular_iv_rank(df_diario: pd.DataFrame, iv_actual_pct: float) -> dict:
    """
    IV Rank ESTIMADO: compara la IV actual con el rango de la volatilidad REALIZADA (20d) del último año.
    No es un IV Rank real (no hay historial de IV en yfinance); úsalo solo como referencia.
    """
    base = {"metodo": "estimado con volatilidad realizada (no es IV histórica)"}
    try:
        ret = np.log(df_diario["Close"] / df_diario["Close"].shift(1)).dropna()
        hv = (ret.rolling(20).std() * np.sqrt(252) * 100).dropna().tail(252)
        if hv.empty:
            return {**base, "iv_rank": 50.0, "estado": "NEUTRAL", "consejo": "Sin datos suficientes de volatilidad."}

        lo, hi = float(hv.min()), float(hv.max())
        rank = 50.0 if hi <= lo else float(np.clip((iv_actual_pct - lo) / (hi - lo) * 100, 0, 100))

        if rank < 30:
            estado, consejo = "PRIMAS BARATAS (IV baja)", "Favorable para compra directa (Long Call / Long Put)."
        elif rank <= 65:
            estado, consejo = "PRIMAS NORMALES (IV media)", "Equilibrio sano; valora Debit Spreads o compras ATM/OTM cercanas."
        else:
            estado, consejo = "PRIMAS CARAS (IV alta)", "Cautela con compras directas; valora Vertical Spreads para reducir Vega."
        return {**base, "iv_rank": round(rank, 1), "estado": estado, "consejo": consejo}
    except Exception as _e:
        logger.warning("calcular_iv_rank: %s: %s", type(_e).__name__, _e)
        return {**base, "iv_rank": 50.0, "estado": "NEUTRAL", "consejo": "Sin datos suficientes de volatilidad."}


def decidir_direccion(prob_sube: float, prob_baja: float) -> tuple[str, float]:
    """CALL / PUT / ESPERAR según la ventaja entre probabilidades COHERENTES del modelo."""
    edge = prob_sube - prob_baja
    if edge >= EDGE_MINIMO:
        return "CALL", prob_sube
    if edge <= -EDGE_MINIMO:
        return "PUT", prob_baja
    return "ESPERAR", max(prob_sube, prob_baja)


def seleccionar_top5_contratos(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    precio_actual: float,
    T: float,
    prob_sube: float,
    prob_baja: float,
    presupuesto_max: float,
    r: float = 0.045,
    q: float = 0.0,
    min_oi: int = MIN_OPEN_INTEREST,
    max_spread_pct: float = MAX_SPREAD_PCT,
    direccion_forzada: str | None = None,
) -> tuple[str, float, pd.DataFrame]:
    """
    Top 5 contratos de la dirección que sugiere el modelo, aplicando filtros de liquidez.
    Los análogos de la IA NO se mezclan numéricamente (n=4 no es una probabilidad): son contexto.
    Devuelve (direccion, probabilidad_en_%, dataframe). Si la dirección es ESPERAR, el DataFrame va vacío.
    """
    direccion, prob_dir = decidir_direccion(prob_sube, prob_baja)
    if direccion_forzada in ("CALL", "PUT", "ESPERAR"):      # dirección decidida por el análisis de gráfico (o por el usuario)
        direccion = direccion_forzada
        prob_dir = prob_sube if direccion == "CALL" else prob_baja if direccion == "PUT" else prob_dir
    if direccion == "ESPERAR" or T <= 0:
        return direccion, round(prob_dir * 100, 1), pd.DataFrame()

    fuente = calls if direccion == "CALL" else puts
    filas = []
    for _, row in fuente.iterrows():
        bid = _num(row.get("bid"))
        ask = _num(row.get("ask"))
        if bid <= 0 or ask <= 0 or ask < bid:        # sin cotización viva: no se usa lastPrice (puede ser viejo)
            continue
        prima = round((bid + ask) / 2, 2)
        costo = round(prima * 100, 2)
        if costo <= 0 or costo > presupuesto_max:
            continue

        spread_pct = (ask - bid) / prima * 100
        oi = int(_num(row.get("openInterest")))
        vol_opt = int(_num(row.get("volume")))
        sigma = _num(row.get("impliedVolatility"))
        if oi < min_oi or spread_pct > max_spread_pct or not (IV_MIN <= sigma <= IV_MAX):
            continue

        K = float(row["strike"])
        d1 = (np.log(precio_actual / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        if direccion == "CALL":
            delta, prob_itm = float(np.exp(-q * T) * norm.cdf(d1)), float(norm.cdf(d2)) * 100
            breakeven = round(K + prima, 2)
            dist_be = (breakeven - precio_actual) / precio_actual * 100
        else:
            delta, prob_itm = float(np.exp(-q * T) * (norm.cdf(d1) - 1)), float(norm.cdf(-d2)) * 100
            breakeven = round(K - prima, 2)
            dist_be = (precio_actual - breakeven) / precio_actual * 100

        score_delta = 100 - abs(abs(delta) - 0.45) * 120
        score_liq = min(30.0, np.log1p(oi + vol_opt) * 4.0)
        score_be = max(0.0, 40.0 - abs(dist_be) * 4.0)
        score_spread = -spread_pct * 0.8           # penaliza spreads anchos
        score = round(max(1.0, score_delta + score_liq + score_be + score_spread), 1)

        filas.append({
            "Tipo": direccion, "Strike ($)": K, "Prima ($)": prima, "Costo Total ($)": costo,
            "Breakeven ($)": breakeven, "Dist. BE (%)": f"{dist_be:+.2f}%", "Delta (Δ)": round(delta, 3),
            "Prob. ITM (%)": f"{prob_itm:.1f}%", "Spread (%)": round(spread_pct, 1),
            "IV (%)": round(sigma * 100, 1), "Open Int.": oi, "Score": score,
        })

    if not filas:
        return direccion, round(prob_dir * 100, 1), pd.DataFrame()
    top = pd.DataFrame(filas).sort_values("Score", ascending=False).head(5).reset_index(drop=True)
    return direccion, round(prob_dir * 100, 1), top
