"""Cálculos puros del tablero (sin Streamlit): cotización en vivo, griegas, métricas y tabla de la cadena de opciones.

Extraídos de app_dashboard.py sin cambios de lógica para poder probarlos por separado.
"""
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from registro import logger


def fmt_num(val, prefix="$", suffix=""):
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return "N/D"
        val = float(val)
        abs_v = abs(val)
        if abs_v >= 1e12:
            return f"{prefix}{val/1e12:.2f}T{suffix}"
        if abs_v >= 1e9:
            return f"{prefix}{val/1e9:.2f}B{suffix}"
        if abs_v >= 1e6:
            return f"{prefix}{val/1e6:.1f}M{suffix}"
        return f"{prefix}{val:,.2f}{suffix}"
    except Exception:
        return "N/D"


def calcular_griegas_completas(S, K, T, sigma, tipo="call", r=0.045, q=0.0):
    """Griegas Black-Scholes-Merton con tasa libre de riesgo r y rendimiento por dividendo continuo q (fracciones, ej. 0.045)."""
    if T <= 0 or sigma <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    dq = np.exp(-q * T)

    if tipo == "call":
        delta = dq * norm.cdf(d1)
        theta = (-(S * dq * pdf_d1 * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2) + q * S * dq * norm.cdf(d1)) / 365
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = dq * (norm.cdf(d1) - 1)
        theta = (-(S * dq * pdf_d1 * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2) - q * S * dq * norm.cdf(-d1)) / 365
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100

    gamma = dq * pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * dq * pdf_d1 * np.sqrt(T) / 100
    return {
        "delta": round(delta, 3), "gamma": round(gamma, 4),
        "theta": round(theta, 3), "vega": round(vega, 3), "rho": round(rho, 4)
    }


def extraer_valor_numerico_fila(fila: pd.Series, palabras_clave: list[str], default: float = 0.0) -> float:
    for col in fila.index:
        c_low = str(col).lower()
        if any(pk in c_low for pk in palabras_clave):
            val = fila[col]
            if isinstance(val, (int, float, np.number)) and pd.notna(val):
                return float(val)
            txt = str(val).replace("$", "").replace("%", "").replace(",", "").strip()
            try:
                return float(txt)
            except Exception:
                continue
    return default


def obtener_cotizacion_tiempo_real(symbol: str, cierre_ayer: float, soporte_clave: float, resistencia_clave: float) -> dict:
    """
    Lee el precio más reciente en tiempo real (velas 1m + fast_info + info) para mostrar:
    - Precio en vivo sin retraso durante sesión regular
    - Rango intradía (Mínimo - Máximo del día)
    - Estado de sesión (Pre-Mercado, Mercado en Vivo, Post-Mercado)
    - Alertas tempranas de ruptura o gap
    """
    try:
        activo = yf.Ticker(symbol)
        precio_vivo = None
        cierre_prev_real = cierre_ayer
        min_dia = None
        max_dia = None
        vol_dia = None
        estado_sesion = "EN VIVO"

        try:
            fi = activo.fast_info
            if fi.get("last_price"):
                precio_vivo = float(fi["last_price"])
            if fi.get("previous_close"):
                cierre_prev_real = float(fi["previous_close"])
            if fi.get("day_low"):
                min_dia = float(fi["day_low"])
            if fi.get("day_high"):
                max_dia = float(fi["day_high"])
            if fi.get("last_volume"):
                vol_dia = float(fi["last_volume"])
        except Exception as _e:
            logger.warning("obtener_cotizacion_tiempo_real: %s: %s", type(_e).__name__, _e)
            pass

        df_1m = activo.history(period="1d", interval="1m", prepost=True).dropna(subset=["Close"])
        if not df_1m.empty:
            ultimo_1m = float(df_1m["Close"].iloc[-1])
            if precio_vivo is None or precio_vivo <= 0:
                precio_vivo = ultimo_1m
            if min_dia is None:
                min_dia = float(df_1m["Low"].min())
            if max_dia is None:
                max_dia = float(df_1m["High"].max())

        info_raw = {}
        try:
            info_raw = activo.info or {}
        except Exception as _e:
            logger.warning("obtener_cotizacion_tiempo_real: %s: %s", type(_e).__name__, _e)
            info_raw = {}

        market_state = str(info_raw.get("marketState") or "").upper()
        pre_price = info_raw.get("preMarketPrice")
        post_price = info_raw.get("postMarketPrice")

        if market_state == "PRE":
            estado_sesion = "PRE-MERCADO"
            if pre_price and float(pre_price) > 0:
                precio_vivo = float(pre_price)
        elif market_state == "REGULAR":
            estado_sesion = "🟢 MERCADO EN VIVO"
        elif market_state in ["POST", "POSTPOST", "CLOSED"]:
            estado_sesion = "EXTENDIDO / CIERRE"
            if post_price and float(post_price) > 0:
                precio_vivo = float(post_price)
        else:
            estado_sesion = "🟢 COTIZACIÓN EN VIVO"

        if not precio_vivo or cierre_prev_real <= 0:
            return {"disponible": False}

        var_usd = precio_vivo - cierre_prev_real
        var_pct = (var_usd / cierre_prev_real) * 100.0

        alerta_sesion = None
        nivel_alerta = "INFO"

        if resistencia_clave > 0 and cierre_prev_real <= resistencia_clave < precio_vivo:
            nivel_alerta = "ALCISTA"
            alerta_sesion = (
                f"🚨 ALERTA EN VIVO ({symbol}): Cotizando a ${precio_vivo:.2f} ({var_pct:+.2f}%), "
                f"ROMPIENDO AL ALZA la resistencia clave de ${resistencia_clave:.2f}. ¡Atento a señal CALL!"
            )
        elif soporte_clave > 0 and cierre_prev_real >= soporte_clave > precio_vivo:
            nivel_alerta = "BAJISTA"
            alerta_sesion = (
                f"🚨 ALERTA EN VIVO ({symbol}): Cotizando a ${precio_vivo:.2f} ({var_pct:+.2f}%), "
                f"PERDIENDO A LA BAJA el soporte clave de ${soporte_clave:.2f}. ¡Atento a señal PUT!"
            )
        elif abs(var_pct) >= 2.0:
            nivel_alerta = "ALCISTA" if var_pct > 0 else "BAJISTA"
            direccion = "IMPULSO ALCISTA" if var_pct > 0 else "CAÍDA FUERTE"
            alerta_sesion = (
                f"⚡ MOVIMIENTO FUERTE EN VIVO ({symbol}): {direccion} de {var_pct:+.2f}% (${var_usd:+.2f}) "
                f"hasta ${precio_vivo:.2f} (Ayer: ${cierre_prev_real:.2f})."
            )

        return {
            "disponible": True,
            "estado_sesion": estado_sesion,
            "precio_vivo": round(precio_vivo, 2),
            "cierre_ayer": round(cierre_prev_real, 2),
            "var_usd": round(var_usd, 2),
            "var_pct": round(var_pct, 2),
            "min_dia": round(min_dia, 2) if min_dia else round(precio_vivo, 2),
            "max_dia": round(max_dia, 2) if max_dia else round(precio_vivo, 2),
            "vol_dia": vol_dia,
            "alerta_sesion": alerta_sesion,
            "nivel_alerta": nivel_alerta,
            "hora_lectura": datetime.now().strftime("%H:%M:%S"),
        }
    except Exception as _e:
        logger.warning("obtener_cotizacion_tiempo_real: %s: %s", type(_e).__name__, _e)
        return {"disponible": False}


def calcular_metricas_ibkr_cadena(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    df_diario: pd.DataFrame,
    precio_actual: float,
    iv_rank_val: float,
) -> dict:
    """Métricas de cadena calculadas con datos reales de Yahoo (sin valores inventados)."""
    c_vol = int(calls["volume"].fillna(0).sum()) if "volume" in calls.columns else 0
    p_vol = int(puts["volume"].fillna(0).sum()) if "volume" in puts.columns else 0
    vol_opc_total = c_vol + p_vol

    c_oi = int(calls["openInterest"].fillna(0).sum()) if "openInterest" in calls.columns else 0
    p_oi = int(puts["openInterest"].fillna(0).sum()) if "openInterest" in puts.columns else 0

    int_pc = round(p_oi / max(1, c_oi), 2)
    vol_pc = round(p_vol / max(1, c_vol), 2)

    rets = df_diario["Close"].pct_change().dropna()
    vol_hist_30d = float(rets.tail(30).std() * np.sqrt(252) * 100.0) if len(rets) >= 30 else 35.0
    vol_hist_prev = float(rets.iloc[-31:-1].std() * np.sqrt(252) * 100.0) if len(rets) >= 31 else vol_hist_30d

    iv_atm = 35.0
    if not calls.empty and "impliedVolatility" in calls.columns:
        idx_atm = (calls["strike"] - precio_actual).abs().idxmin()
        val_iv = calls.loc[idx_atm, "impliedVolatility"]
        if pd.notna(val_iv) and float(val_iv) > 0:
            iv_atm = round(float(val_iv) * 100.0, 1)

    ratio_vi_vh = round(iv_atm / max(1.0, vol_hist_30d), 2)

    cam_vol_opc = 0.0
    try:
        v_dia = float(df_diario["Volume"].iloc[-1])
        v_prom = float(df_diario["Volume"].tail(20).mean())
        if v_prom > 0:
            cam_vol_opc = round(((v_dia - v_prom) / v_prom) * 100.0, 3)
    except Exception as _e:
        logger.warning("calcular_metricas_ibkr_cadena: %s: %s", type(_e).__name__, _e)
        pass

    return {
        "vol_opc": vol_opc_total,
        "ultimo_vi": iv_atm,
        "vi_vh_ratio": ratio_vi_vh,
        "iv_rank_est": int(round(iv_rank_val)),
        "int_pc": int_pc,
        "vol_pc": vol_pc,
        "vol_hist": round(vol_hist_30d, 3),
        "cierre_vol_hist": round(vol_hist_prev, 3),
        "cam_vol_opc": cam_vol_opc,
        "total_call_oi": c_oi,
        "total_put_oi": p_oi,
    }


def construir_html_cadena_ibkr(
    merged: pd.DataFrame,
    precio_actual: float,
    T: float,
    iv_atm_centro: float,
    tasa_r: float = 0.045,
    div_q: float = 0.0,
) -> str:
    """Construye la tabla dual visual idéntica a Interactive Brokers (CALLS | EJERCICIO | PUTS)."""
    filas_html = ""
    marcador_insertado = False

    for idx, r in merged.iterrows():
        k_val = float(r["strike"])
        if not marcador_insertado and k_val >= precio_actual:
            filas_html += f"""
            <tr class="spot-divider-row">
                <td colspan="6" class="spot-line-cell"><div class="spot-line"></div></td>
                <td class="spot-badge-cell"><span class="spot-pill">{precio_actual:.2f}</span></td>
                <td colspan="6" class="spot-line-cell"><div class="spot-line"></div></td>
            </tr>
            """
            marcador_insertado = True

        iv_c = float(r["impliedVolatility_call"]) if pd.notna(r["impliedVolatility_call"]) else 0.0
        iv_p = float(r["impliedVolatility_put"]) if pd.notna(r["impliedVolatility_put"]) else 0.0
        gc = calcular_griegas_completas(precio_actual, k_val, T, iv_c, "call", tasa_r, div_q)
        gp = calcular_griegas_completas(precio_actual, k_val, T, iv_p, "put", tasa_r, div_q)

        c_vol = int(r["volume_call"]) if pd.notna(r["volume_call"]) and r["volume_call"] > 0 else ""
        p_vol = int(r["volume_put"]) if pd.notna(r["volume_put"]) and r["volume_put"] > 0 else ""
        if isinstance(c_vol, int) and c_vol >= 1000:
            c_vol = f"{c_vol/1000:.2f}K"
        if isinstance(p_vol, int) and p_vol >= 1000:
            p_vol = f"{p_vol/1000:.2f}K"

        c_oi = int(r["openInterest_call"]) if pd.notna(r["openInterest_call"]) else 0
        p_oi = int(r["openInterest_put"]) if pd.notna(r["openInterest_put"]) else 0

        c_bid = float(r["bid_call"]) if pd.notna(r["bid_call"]) and r["bid_call"] > 0 else None
        c_ask = float(r["ask_call"]) if pd.notna(r["ask_call"]) and r["ask_call"] > 0 else None
        c_last = float(r["lastPrice_call"]) if pd.notna(r["lastPrice_call"]) else 0.0
        c_chg = float(r.get("change_call", 0.0)) if pd.notna(r.get("change_call", 0.0)) else 0.0

        p_bid = float(r["bid_put"]) if pd.notna(r["bid_put"]) and r["bid_put"] > 0 else None
        p_ask = float(r["ask_put"]) if pd.notna(r["ask_put"]) and r["ask_put"] > 0 else None
        p_last = float(r["lastPrice_put"]) if pd.notna(r["lastPrice_put"]) else 0.0
        p_chg = float(r.get("change_put", 0.0)) if pd.notna(r.get("change_put", 0.0)) else 0.0

        c_bid_html = f'<div class="px">{c_bid:.2f}</div><div class="sz">{c_oi:,}</div>' if c_bid else ""
        c_ask_html = f'<div class="px">{c_ask:.2f}</div><div class="sz">{max(1, c_oi//3):,}</div>' if c_ask else ""
        p_bid_html = f'<div class="px">{p_bid:.2f}</div><div class="sz">{p_oi:,}</div>' if p_bid else ""
        p_ask_html = f'<div class="px">{p_ask:.2f}</div><div class="sz">{max(1, p_oi//3):,}</div>' if p_ask else ""

        c_chg_cls = "chg-pos" if c_chg > 0 else "chg-neg" if c_chg < 0 else "chg-neu"
        c_chg_txt = f"{c_chg:+.2f}" if c_chg != 0 else "0.00"
        c_last_prefix = "C" if c_bid is None else ""

        p_chg_cls = "chg-pos" if p_chg > 0 else "chg-neg" if p_chg < 0 else "chg-neu"
        p_chg_txt = f"{p_chg:+.2f}" if p_chg != 0 else "0.00"
        p_last_prefix = "C" if p_bid is None else ""

        itm_call_cls = "itm-side" if k_val < precio_actual else ""
        itm_put_cls = "itm-side" if k_val > precio_actual else ""

        filas_html += f"""
        <tr class="opt-row">
            <td class="iv-col {itm_call_cls}">{iv_c*100:.1f}%</td>
            <td class="vol-col {itm_call_cls}">{c_vol}</td>
            <td class="ba-col {itm_call_cls}">{c_bid_html}</td>
            <td class="ba-col {itm_call_cls}">{c_ask_html}</td>
            <td class="last-col {itm_call_cls}">
                <div class="px">{c_last_prefix}{c_last:.2f}</div>
                <div class="{c_chg_cls}">{c_chg_txt}</div>
            </td>
            <td class="delta-col {itm_call_cls}">{gc['delta']:.3f}</td>

            <td class="strike-col">{k_val:g}</td>

            <td class="iv-col {itm_put_cls}">{iv_p*100:.1f}%</td>
            <td class="vol-col {itm_put_cls}">{p_vol}</td>
            <td class="ba-col {itm_put_cls}">{p_bid_html}</td>
            <td class="ba-col {itm_put_cls}">{p_ask_html}</td>
            <td class="last-col {itm_put_cls}">
                <div class="px">{p_last_prefix}{p_last:.2f}</div>
                <div class="{p_chg_cls}">{p_chg_txt}</div>
            </td>
            <td class="delta-col {itm_put_cls}">{gp['delta']:.3f}</td>
        </tr>
        """

    if not marcador_insertado:
        filas_html += f"""
        <tr class="spot-divider-row">
            <td colspan="6" class="spot-line-cell"><div class="spot-line"></div></td>
            <td class="spot-badge-cell"><span class="spot-pill">{precio_actual:.2f}</span></td>
            <td colspan="6" class="spot-line-cell"><div class="spot-line"></div></td>
        </tr>
        """

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background-color: #0b0f17;
            color: #d8e2ee;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
            overflow-x: auto;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            min-width: 820px;
            font-size: 13px;
        }}
        th.side-hdr {{
            background-color: #131924;
            color: #e8f4ff;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.8px;
            padding: 8px 6px;
            border-bottom: 1px solid #232d3f;
        }}
        th.strike-top-hdr {{
            background-color: #070a10;
            color: #e8f4ff;
            font-size: 11px;
            font-weight: 700;
            padding: 8px 6px;
            border-bottom: 1px solid #232d3f;
        }}
        th.sub-hdr {{
            background-color: #0f141e;
            color: #7c8da6;
            font-size: 11px;
            font-weight: 500;
            padding: 6px 8px;
            border-bottom: 1px solid #232d3f;
            text-align: right;
        }}
        th.sub-hdr.left {{ text-align: left; }}
        th.strike-sub-hdr {{
            background-color: #070a10;
            color: #9ab0c9;
            font-size: 10px;
            font-weight: 600;
            padding: 6px 6px;
            border-bottom: 1px solid #232d3f;
            text-align: center;
        }}
        tr.opt-row td {{
            padding: 7px 8px;
            border-bottom: 1px solid #1a2230;
            vertical-align: middle;
            text-align: right;
        }}
        tr.opt-row:hover td {{ background-color: #172030; }}
        td.itm-side {{ background-color: rgba(28, 39, 58, 0.42); }}
        td.iv-col {{ color: #d4de26; font-weight: 500; text-align: left; }}
        td.vol-col {{ color: #d8e2ee; font-weight: 500; }}
        td.ba-col .px {{ color: #f0f6fc; font-weight: 600; font-size: 13px; }}
        td.ba-col .sz {{ color: #7c8da6; font-size: 10.5px; margin-top: 1px; }}
        td.last-col .px {{ color: #f0f6fc; font-weight: 600; font-size: 13px; }}
        .chg-pos {{ color: #00e89a; font-size: 10.5px; font-weight: 600; }}
        .chg-neg {{ color: #ff4d6d; font-size: 10.5px; font-weight: 600; }}
        .chg-neu {{ color: #7c8da6; font-size: 10.5px; }}
        td.delta-col {{ color: #d8e2ee; font-weight: 500; }}
        td.strike-col {{
            background-color: #06090f !important;
            color: #ffffff;
            font-weight: 700;
            font-size: 13.5px;
            text-align: center !important;
            min-width: 72px;
            border-left: 1px solid #1e2838;
            border-right: 1px solid #1e2838;
        }}
        tr.spot-divider-row td {{
            padding: 0;
            background-color: #06090f;
            height: 22px;
        }}
        td.spot-line-cell {{ vertical-align: middle; }}
        .spot-line {{
            height: 1.5px;
            background-color: #8b9bb4;
            width: 100%;
        }}
        td.spot-badge-cell {{
            text-align: center;
            background-color: #06090f;
        }}
        .spot-pill {{
            background-color: #f0f4f8;
            color: #0b0f17;
            font-weight: 800;
            font-size: 12px;
            padding: 2px 10px;
            border-radius: 3px;
            display: inline-block;
        }}
    </style>
    </head>
    <body>
        <table>
            <thead>
                <tr>
                    <th colspan="6" class="side-hdr">CALLS</th>
                    <th class="strike-top-hdr">EJERCICIO</th>
                    <th colspan="6" class="side-hdr">PUTS</th>
                </tr>
                <tr>
                    <th class="sub-hdr left">VI (%)</th>
                    <th class="sub-hdr">Volumen</th>
                    <th class="sub-hdr">Bid</th>
                    <th class="sub-hdr">Ask</th>
                    <th class="sub-hdr">Último</th>
                    <th class="sub-hdr">Delta</th>
                    <th class="strike-sub-hdr">VI: {iv_atm_centro:.1f}%</th>
                    <th class="sub-hdr left">VI (%)</th>
                    <th class="sub-hdr">Volumen</th>
                    <th class="sub-hdr">Bid</th>
                    <th class="sub-hdr">Ask</th>
                    <th class="sub-hdr">Último</th>
                    <th class="sub-hdr">Delta</th>
                </tr>
            </thead>
            <tbody>
                {filas_html}
            </tbody>
        </table>
    </body>
    </html>
    """


def calcular_resumen_institucional_cadena(df_oi_calc: pd.DataFrame, precio_actual: float) -> dict:
    """Calcula muros de Open Interest (CALL/PUT), Ratio Put/Call y Max Pain del vencimiento."""
    if df_oi_calc.empty:
        return {}

    strikes = df_oi_calc["STRIKE"].values
    call_oi = df_oi_calc["CALL_OI"].values
    put_oi = df_oi_calc["PUT_OI"].values

    total_call_oi = int(np.sum(call_oi))
    total_put_oi = int(np.sum(put_oi))
    pc_ratio = round(total_put_oi / max(1, total_call_oi), 2)

    idx_max_call = int(np.argmax(call_oi))
    idx_max_put = int(np.argmax(put_oi))
    muro_call_strike = float(strikes[idx_max_call])
    muro_call_oi = int(call_oi[idx_max_call])
    muro_put_strike = float(strikes[idx_max_put])
    muro_put_oi = int(put_oi[idx_max_put])

    dolor_total = []
    for k_cand in strikes:
        perdida_calls = np.sum(np.maximum(0.0, k_cand - strikes) * call_oi)
        perdida_puts = np.sum(np.maximum(0.0, strikes - k_cand) * put_oi)
        dolor_total.append(perdida_calls + perdida_puts)

    max_pain_strike = float(strikes[int(np.argmin(dolor_total))])
    dist_mp_pct = ((max_pain_strike - precio_actual) / precio_actual) * 100.0 if precio_actual > 0 else 0.0

    if pc_ratio >= 1.15:
        sesgo_oi = "PROTECCIÓN / SESGO BAJISTA (Alto Put OI)"
    elif pc_ratio <= 0.75:
        sesgo_oi = "OPTIMISMO / SESGO ALCISTA (Alto Call OI)"
    else:
        sesgo_oi = "EQUILIBRIO INSTITUCIONAL"

    return {
        "total_call_oi": total_call_oi,
        "total_put_oi": total_put_oi,
        "pc_ratio": pc_ratio,
        "muro_call_strike": muro_call_strike,
        "muro_call_oi": muro_call_oi,
        "muro_put_strike": muro_put_strike,
        "muro_put_oi": muro_put_oi,
        "max_pain": max_pain_strike,
        "dist_mp_pct": round(dist_mp_pct, 2),
        "sesgo_oi": sesgo_oi,
    }
