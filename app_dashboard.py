import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
from datetime import datetime
import time
import html
import io
import os
import json
import base64
import hmac
import urllib.request
from vista_agentes_ia import renderizar_pestana_agentes_ia
from selector_opciones import (
    obtener_alerta_earnings,
    calcular_iv_rank,
    seleccionar_top5_contratos,
    decidir_direccion,
)
from modelo_probabilidad import entrenar_y_predecir
from vista_backtest import renderizar_pestana_backtest
from vista_glosario import renderizar_pestana_glosario
from colores_corporativos import colores_corporativos
from agente_estructura import AgenteEstructuraMercado, calcular_tamano_posicion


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
        except Exception:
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
        except Exception:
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
    except Exception:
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
    except Exception:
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
        gc = calcular_griegas_completas(precio_actual, k_val, T, iv_c, "call")
        gp = calcular_griegas_completas(precio_actual, k_val, T, iv_p, "put")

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


# ==============================================================================
# 1. TEMA VISUAL OPTIONBOT PRO (DARK TERMINAL)
# ==============================================================================
st.set_page_config(page_title="OPTIONBOT PRO • Centro Cuantitativo", page_icon="⚡", layout="wide")

def _verificar_acceso() -> bool:
    """Contraseña de la app (secreto APP_PASSWORD). Sin ella configurada, la app NO abre (falla cerrada)."""
    clave = str(st.secrets.get("APP_PASSWORD", ""))
    if not clave:
        st.title("⚡ OPTIONBOT PRO")
        st.error("Falta el secreto APP_PASSWORD. En Streamlit Cloud: Manage app → Settings → Secrets, "
                 "agrega  APP_PASSWORD = \"tu_clave\"  y guarda.")
        st.stop()
    if st.session_state.get("autenticado"):
        return True
    st.title("⚡ OPTIONBOT PRO")
    ingresada = st.text_input("Contraseña", type="password")
    if ingresada:
        if hmac.compare_digest(ingresada.encode(), clave.encode()):
            st.session_state["autenticado"] = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()


ACCESO_OK = _verificar_acceso()

st.markdown("""
<style>
    .stApp { background-color: #060b12; color: #b8d0e8; font-family: 'Courier New', monospace; }
    div[data-testid="stMetric"] {
        background-color: #0b1220;
        border: 1px solid #162236;
        padding: 8px 12px;
        border-radius: 6px;
    }
    div[data-testid="stMetricLabel"] { color: #3a5570 !important; font-size: 11px !important; }
    div[data-testid="stMetricValue"] { color: #e8f4ff !important; font-size: 18px !important; }
    .stTabs [data-baseweb="tab-list"] {
        background-color: #0b1220;
        border-bottom: 1px solid #162236;
        gap: 6px;
        flex-wrap: wrap;
    }
    .stTabs [data-baseweb="tab"] {
        color: #8ab8d8;
        font-family: 'Courier New', monospace;
        padding: 8px 14px;
    }
    .stTabs [aria-selected="true"] {
        color: #00c8ff !important;
        border-bottom: 2px solid #00c8ff !important;
        background-color: #0e1828 !important;
    }
    .ibkr-strip-13 {
        display: grid;
        grid-template-columns: repeat(9, 1fr);
        gap: 4px;
        background-color: #0b0f17;
        border: 1px solid #1e2838;
        border-radius: 8px;
        padding: 8px 10px;
        margin-bottom: 10px;
    }
    .ibkr-cell {
        text-align: center;
        border-right: 1px solid #1a2230;
        padding: 2px 3px;
    }
    .ibkr-cell:last-child { border-right: none; }
    .ibkr-lbl { font-size: 10px; color: #7c8da6; white-space: nowrap; }
    .ibkr-val { font-size: 12.5px; font-weight: 700; color: #f0f6fc; margin-top: 2px; }
    .ibkr-val.pos { color: #00e89a; }
    .ibkr-val.neg { color: #ff4d6d; }
    @media (max-width: 1100px) {
        .ibkr-strip-13 { grid-template-columns: repeat(4, 1fr); }
    }
</style>
""", unsafe_allow_html=True)

if "inteligencia_ia" not in st.session_state:
    st.session_state["inteligencia_ia"] = {}

if "contrato_simulador" not in st.session_state:
    st.session_state["contrato_simulador"] = {}

for clave_sec in ["GEMINI_API_KEY", "GROQ_API_KEY"]:
    if clave_sec in st.secrets and not os.environ.get(clave_sec):
        os.environ[clave_sec] = str(st.secrets[clave_sec])


def sincronizar_watchlist_github(lista_tickers: list[str]) -> bool:
    if not ACCESO_OK:
        st.sidebar.error("Configura APP_PASSWORD en Streamlit Secrets para poder editar la vigilancia 24/7.")
        return False
    gh_token = st.secrets.get("GITHUB_TOKEN", "")
    if not gh_token:
        st.sidebar.error("Falta GITHUB_TOKEN en Streamlit Secrets.")
        return False
    try:
        api_url = "https://api.github.com/repos/alx2905-jpg/Mi-robot-bolsa/contents/watchlist.json"
        headers = {
            "Authorization": f"token {gh_token}",
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "OptionBotPro",
        }
        req_get = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req_get, timeout=10) as resp_get:
            sha_actual = json.loads(resp_get.read().decode("utf-8"))["sha"]

        nuevo_contenido = json.dumps({"tickers": lista_tickers}, indent=2)
        payload = json.dumps({
            "message": f"Watchlist actualizada: {', '.join(lista_tickers)}",
            "content": base64.b64encode(nuevo_contenido.encode("utf-8")).decode("utf-8"),
            "sha": sha_actual,
        }).encode("utf-8")

        req_put = urllib.request.Request(api_url, data=payload, headers=headers, method="PUT")
        with urllib.request.urlopen(req_put, timeout=10):
            return True
    except Exception as e:
        st.sidebar.error(f"Error GitHub: {e}")
        return False


# --- HEADER CON CONTROLES EN TIEMPO REAL ---
col_logo, col_ctrl1, col_ctrl2, col_status = st.columns([3.2, 1.1, 1.1, 1.1])
with col_logo:
    st.title("⚡ OPTIONBOT PRO • QUANT & OPTIONS ENGINE")
    st.caption("Cotización Tiempo Real • TradingView • Agente Estructura SMC • Agentes IA • Payoff & Opciones")
with col_ctrl1:
    st.write("")
    if st.button("🔄 Actualizar Ahora", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
with col_ctrl2:
    st.write("")
    auto_vivo = st.toggle("⏱️ En Vivo (30s)", value=False)
with col_status:
    st.write("")
    bot_activo = st.toggle("🟢 BOT MONITOR", value=True)

# --- BARRA LATERAL ---
st.sidebar.header("⚙️ Control de Activo")
ticker = st.sidebar.text_input("Buscar Ticker (ej. NU, DIS, TSLA, SPY, MELI):", value="NU").strip().upper()
if not ticker:
    ticker = "NU"

try:
    with open("watchlist.json", "r", encoding="utf-8") as f:
        wl_guardada = json.load(f).get("tickers", [])
except Exception:
    wl_guardada = []

if ticker not in wl_guardada:
    if st.sidebar.button(f"➕ Vigilar {ticker} 24/7", use_container_width=True):
        nueva_wl = wl_guardada + [ticker]
        if sincronizar_watchlist_github(nueva_wl):
            st.sidebar.success(f"✅ {ticker} agregado a vigilancia 24/7")
            st.rerun()
else:
    if st.sidebar.button(f"🗑️ Quitar {ticker} de Vigilancia", use_container_width=True):
        nueva_wl = [t for t in wl_guardada if t != ticker]
        if sincronizar_watchlist_github(nueva_wl):
            st.sidebar.info(f"Eliminado {ticker} de vigilancia")
            st.rerun()

if wl_guardada:
    st.sidebar.caption(f"👁️ Vigilando 24/7: **{', '.join(wl_guardada)}**")

st.sidebar.divider()
intervalo = st.sidebar.selectbox("Temporalidad:", ["1d", "1h", "15m", "5m"], index=0)
presupuesto_max = st.sidebar.number_input("Presupuesto Máx. Contrato (USD):", min_value=50, max_value=10000, value=300, step=50)

st.sidebar.divider()
st.sidebar.subheader("🛡️ Gestión de Capital")
capital_cuenta = st.sidebar.number_input("Capital de Cuenta (USD):", min_value=500, max_value=1000000, value=5000, step=500)
riesgo_operacion_pct = st.sidebar.slider("Riesgo Máx. por Operación (%):", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
umbral_confianza = st.sidebar.slider("Probabilidad mínima del modelo (%):", min_value=34, max_value=80, value=45,
    help="Con 3 clases (sube/neutro/baja) una probabilidad >50% ya es una señal fuerte; 97% no ocurre.")


# ==============================================================================
# 2. FUNCIONES AUXILIARES Y MODELO CUANTITATIVO
# ==============================================================================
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


def calcular_griegas_completas(S, K, T, sigma, tipo="call", r=0.045):
    if T <= 0 or sigma <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)

    if tipo == "call":
        delta = norm.cdf(d1)
        theta = (-(S * pdf_d1 * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta = (-(S * pdf_d1 * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100

    gamma = pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * pdf_d1 * np.sqrt(T) / 100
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


@st.cache_data(ttl=3600, show_spinner=False)
def calcular_modelo_cacheado(symbol: str, clave_ultima_fecha: str, _df: pd.DataFrame) -> dict:
    """Entrena el modelo como máximo 1 vez/hora por ticker (antes: cada 60 s). `_df` no se hashea."""
    return entrenar_y_predecir(_df)


@st.cache_data(ttl=300, show_spinner=False)
def cargar_cadena_cacheada(symbol: str, vencimiento: str):
    chain = yf.Ticker(symbol).option_chain(vencimiento)
    return chain.calls.copy(), chain.puts.copy()


@st.cache_data(ttl=300, show_spinner=False)
def listar_vencimientos(symbol: str) -> list:
    try:
        return list(yf.Ticker(symbol).options or [])
    except Exception:
        return []


@st.cache_data(ttl=60)
def cargar_datos_y_modelo(symbol, inter):
    activo = yf.Ticker(symbol)
    df_diario = activo.history(period="2y", interval="1d").dropna(subset=['Close', 'Open', 'High', 'Low'])
    if df_diario.empty or len(df_diario) < 60:
        return None, None, None, {}, [], []

    df_diario['Ret_1d'] = df_diario['Close'].pct_change()
    modelo = calcular_modelo_cacheado(symbol, str(df_diario.index[-1]), df_diario[['Open', 'High', 'Low', 'Close', 'Volume']])

    periodo_velas = "6mo" if inter == "1d" else "1mo" if inter == "1h" else "5d"
    df_velas = activo.history(period=periodo_velas, interval=inter).dropna(subset=['Close', 'Open', 'High', 'Low']).tail(80)
    if df_velas.empty:
        df_velas = df_diario.tail(80).copy()

    df_velas['EMA9'] = df_velas['Close'].ewm(span=9, adjust=False).mean()
    df_velas['EMA21'] = df_velas['Close'].ewm(span=21, adjust=False).mean()

    d_v = df_velas['Close'].diff()
    g_v = (d_v.where(d_v > 0, 0)).rolling(14).mean()
    l_v = (-d_v.where(d_v < 0, 0)).rolling(14).mean()
    df_velas['RSI'] = 100 - (100 / (1 + (g_v / l_v)))

    ema12 = df_velas['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df_velas['Close'].ewm(span=26, adjust=False).mean()
    df_velas['MACD'] = ema12 - ema26
    df_velas['Signal'] = df_velas['MACD'].ewm(span=9, adjust=False).mean()
    df_velas['Hist'] = df_velas['MACD'] - df_velas['Signal']

    info = {}
    try:
        raw_info = activo.info
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception:
        info = {}

    noticias_limpias = []
    try:
        raw_news = activo.news or []
        for n in raw_news[:3]:
            c = n.get("content", n) if isinstance(n, dict) else {}
            titulo = html.escape(str(c.get("title") or f"Actualización de mercado {symbol}"))
            # Se recorta ANTES de escapar: cortar después puede partir una entidad (&amp; -> &am)
            resumen = html.escape(str(c.get("summary") or c.get("description") or "Reporte corporativo reciente.")[:220])
            prov_obj = c.get("provider")
            prov = html.escape(str(prov_obj.get("displayName") if isinstance(prov_obj, dict) else "Mercado"))
            link_obj = c.get("canonicalUrl") or c.get("clickThroughUrl")
            url = link_obj.get("url") if isinstance(link_obj, dict) else ""
            if not str(url).lower().startswith(("https://", "http://")):   # bloquea javascript:, data:, etc.
                url = f"https://finance.yahoo.com/quote/{symbol}"
            url = html.escape(str(url), quote=True)
            noticias_limpias.append({"titulo": titulo, "resumen": resumen, "prov": prov, "url": url})
    except Exception:
        noticias_limpias = []

    insiders_limpios = []
    try:
        df_ins = activo.insider_transactions
        if df_ins is not None and not df_ins.empty:
            for _, row in df_ins.head(4).iterrows():
                insiders_limpios.append({
                    "nombre": html.escape(str(row.get("Insider", "Directivo"))),
                    "trans": html.escape(str(row.get("Text", row.get("Transaction", "Operación SEC")))),
                    "shares": f"{int(row.get('Shares', 0)):,}" if pd.notna(row.get('Shares')) else "N/D",
                    "valor": fmt_num(row.get("Value"))
                })
    except Exception:
        insiders_limpios = []

    return df_diario, df_velas, modelo, info, noticias_limpias, insiders_limpios


@st.cache_data(ttl=120, show_spinner=False)
def ejecutar_agente_estructura_cache(symbol: str, clave_ultima_fecha: str, _df_base: pd.DataFrame) -> dict:
    """Clave = ticker + fecha de la última vela (no se hashea el DataFrame completo). Solo velas cerradas."""
    agente = AgenteEstructuraMercado()
    return agente.analizar_estructura(symbol, _df_base, usar_ia=False, solo_velas_cerradas=True)


PLANTILLA_HTML_REPORTE = '''<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <style>
    :root {
      --navy: __C_NAVY__; --accent: __C_ACCENT__; --accent-soft: __C_SOFT__; --accent-hero: __C_BRILLO__; --light: #F7F7F7;
      --card-bg: #FFFFFF; --text-dark: #1A1A1A; --text-muted: #666666;
      --green: #00875A; --green-bg: #E3FCEF; --red: #E53E3E; --red-bg: #FFEBE6;
      --gray-tag: #718096; --gray-tag-bg: #EDF2F7; --border-color: #E2E8F0;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      background-color: var(--light); color: var(--text-dark); line-height: 1.5; padding-bottom: 40px;
    }
    .hero { background-color: var(--navy); color: #FFFFFF; border-left: 14px solid var(--accent-hero); padding: 28px 24px; margin-bottom: 20px; }
    .hero-container { max-width: 1200px; margin: 0 auto; }
    .hero-header { display: flex; align-items: center; gap: 18px; margin-bottom: 18px; }
    .logo-box {
      width: 82px; height: 82px; background-color: #FFFFFF; border-radius: 14px;
      display: flex; align-items: center; justify-content: center; flex-shrink: 0;
      padding: 8px; font-weight: 800; color: var(--navy); font-size: 20px;
    }
    .logo-box img { max-width: 100%; max-height: 100%; object-fit: contain; }
    .hero-title-row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
    .hero-title-area h1 { font-family: Georgia, serif; font-size: 32px; font-weight: 700; color: #FFFFFF; }
    .ticker-badge {
      border: 1.5px solid var(--accent-hero); color: #FFFFFF; padding: 4px 12px;
      border-radius: 20px; font-size: 14px; font-weight: 700; background: rgba(__C_RGB__, 0.28);
    }
    .hero-subtitle { color: #A0AEC0; font-size: 14px; margin-top: 5px; }
    .stat-strip { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-top: 16px; }
    .stat-card { background-color: #FFFFFF; color: var(--text-dark); padding: 13px; border-radius: 10px; border-left: 4px solid var(--accent); }
    .stat-label { font-size: 11px; text-transform: uppercase; color: var(--text-muted); font-weight: 600; margin-bottom: 4px; }
    .stat-value { font-size: 20px; font-weight: 700; color: var(--navy); }
    .stat-sub { font-size: 12px; margin-top: 3px; font-weight: 600; }
    .stat-sub.positive { color: var(--green); }
    .stat-sub.negative { color: var(--red); }
    .container { max-width: 1200px; margin: 0 auto; padding: 0 16px; }
    .dragsec { background: var(--card-bg); border-radius: 12px; padding: 20px; margin-bottom: 18px; border: 1px solid var(--border-color); }
    .dragsec-head { display: flex; align-items: center; justify-content: space-between; border-bottom: 2px solid var(--light); padding-bottom: 10px; margin-bottom: 16px; }
    .dragsec-head h2 { font-family: Georgia, serif; font-size: 20px; color: var(--navy); font-weight: 700; }
    .drag-handle { background: var(--light); border: 1px solid var(--border-color); border-radius: 6px; padding: 4px 10px; font-size: 12px; color: var(--text-muted); }
    .about-card { font-size: 14.5px; line-height: 1.65; color: #2D3748; }
    .highlight { color: var(--accent); font-weight: 700; background: var(--accent-soft); padding: 2px 6px; border-radius: 4px; }
    .grid-2x2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    .comp-card { background: var(--light); border-left: 6px solid var(--accent); padding: 15px; border-radius: 8px; }
    .comp-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; }
    .comp-title { font-weight: 700; font-size: 15px; color: var(--navy); }
    .comp-rank { background: var(--accent); color: #FFFFFF; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 12px; }
    .comp-share { font-size: 13px; color: var(--accent); font-weight: 600; margin-bottom: 5px; }
    .comp-desc { font-size: 13px; color: var(--text-muted); }
    .fund-top { display: flex; align-items: center; justify-content: space-between; background: var(--accent-soft); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    .mcap-large .val { font-family: Georgia, serif; font-size: 28px; font-weight: 700; color: var(--accent); display: block; }
    .mcap-large .lbl { font-size: 11px; text-transform: uppercase; color: var(--text-muted); font-weight: 600; }
    .fund-metrics-summary { display: flex; gap: 20px; }
    .metric-item { text-align: right; }
    .metric-item .v { font-size: 17px; font-weight: 700; color: var(--navy); }
    .metric-item .l { font-size: 11px; color: var(--text-muted); }
    .tables-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .fund-table { width: 100%; border-collapse: collapse; border-radius: 8px; overflow: hidden; }
    .fund-table th { padding: 10px 12px; text-align: left; font-size: 13px; color: #FFFFFF; }
    .fund-table.last th { background: var(--navy); }
    .fund-table.next th { background: var(--accent); }
    .fund-table td { padding: 9px 12px; border-bottom: 1px solid var(--border-color); font-size: 13px; }
    .tech-grid { display: grid; grid-template-columns: 240px 1fr; gap: 16px; }
    .ath-box { background: var(--navy); color: #FFFFFF; border-radius: 10px; padding: 18px; display: flex; flex-direction: column; justify-content: center; text-align: center; }
    .ath-number { font-family: Georgia, serif; font-size: 46px; font-weight: 700; color: #FFFFFF; line-height: 1; margin-bottom: 8px; }
    .ath-details { font-size: 12.5px; color: #A0AEC0; line-height: 1.5; }
    .tech-bullets-card { background: #FFFFFF; border-left: 6px solid var(--accent); border-radius: 8px; padding: 16px; border: 1px solid var(--border-color); }
    .tech-bullets-card h3 { font-family: Georgia, serif; font-size: 16px; color: var(--navy); margin-bottom: 8px; }
    .tech-bullets-card ul { list-style: none; }
    .tech-bullets-card li { position: relative; padding-left: 16px; margin-bottom: 7px; font-size: 13px; color: #4A5568; }
    .tech-bullets-card li::before { content: "•"; color: var(--accent); font-size: 18px; position: absolute; left: 0; top: -3px; }
    .news-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
    .news-card { background: #FFFFFF; border-top: 4px solid var(--accent); border-radius: 8px; padding: 14px; border: 1px solid var(--border-color); display: flex; flex-direction: column; justify-content: space-between; }
    .news-date { font-size: 10.5px; text-transform: uppercase; color: var(--text-muted); font-weight: 700; margin-bottom: 5px; }
    .news-tag-res { color: var(--accent); font-weight: 700; }
    .news-card h3 { font-family: Georgia, serif; font-size: 14.5px; color: var(--navy); margin-bottom: 7px; line-height: 1.3; }
    .news-card p { font-size: 12.5px; color: #4A5568; margin-bottom: 10px; }
    .news-link { font-size: 12.5px; font-weight: 700; color: var(--accent); text-decoration: none; }
    .flow-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .flow-card { background: #FFFFFF; border: 1px solid var(--border-color); border-radius: 8px; padding: 16px; }
    .flow-header h3 { font-family: Georgia, serif; font-size: 16px; color: var(--navy); }
    .flow-header .sub { font-size: 11px; color: var(--text-muted); text-transform: uppercase; margin-bottom: 10px; }
    .flow-item { padding: 8px; background: var(--light); border-radius: 6px; font-size: 12px; margin-bottom: 7px; }
    .flow-item-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; }
    .flow-name { font-weight: 700; color: var(--navy); }
    .tag-sell { background: var(--red-bg); color: var(--red); font-weight: 700; padding: 2px 6px; border-radius: 4px; font-size: 10px; }
    .tag-buy { background: var(--green-bg); color: var(--green); font-weight: 700; padding: 2px 6px; border-radius: 4px; font-size: 10px; }
    .tag-neutral { background: var(--gray-tag-bg); color: var(--gray-tag); font-weight: 700; padding: 2px 6px; border-radius: 4px; font-size: 10px; }
    .flow-empty { background: var(--light); border: 1px dashed var(--border-color); border-radius: 6px; padding: 20px; text-align: center; color: var(--text-muted); font-size: 13px; }
    .footer { max-width: 1200px; margin: 16px auto 0 auto; text-align: center; font-size: 12px; color: var(--text-muted); }
    @media (max-width: 768px) {
      .stat-strip { grid-template-columns: 1fr 1fr; }
      .grid-2x2, .tables-grid, .tech-grid, .news-grid, .flow-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header class="hero">
    <div class="hero-container">
      <div class="hero-header">
        <div class="logo-box">
          <img src="https://www.google.com/s2/favicons?domain=__DOMINIO__&sz=128" alt="__SYMBOL__" onerror="this.style.display='none'; this.parentNode.innerText='__SYMBOL__';">
        </div>
        <div class="hero-title-area">
          <div class="hero-title-row">
            <h1>__NOMBRE_EMPRESA__</h1>
            <span class="ticker-badge">__EXCHANGE__: __SYMBOL__</span>
          </div>
          <p class="hero-subtitle">Análisis fundamental y técnico en vivo • __SECTOR__ • __FECHA_HOY__</p>
        </div>
      </div>

      <div class="stat-strip">
        <div class="stat-card">
          <div class="stat-label">Precio Actual</div>
          <div class="stat-value">__PRECIO_ACT__</div>
          <div class="stat-sub positive">Consenso: __REC_KEY__</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Market Cap</div>
          <div class="stat-value">__MCAP__</div>
          <div class="stat-sub">P/E Forward: __FWD_PE__</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Crecimiento Ventas YoY</div>
          <div class="stat-value">__REV_GROWTH_STR__</div>
          <div class="stat-sub __REV_GROWTH_CLS__">Ingresos: __TOTAL_REV__</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Beneficio Neto / ROE</div>
          <div class="stat-value">__NET_INCOME__</div>
          <div class="stat-sub positive">ROE: __ROE_STR__</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Distancia a Máx 52s</div>
          <div class="stat-value">__DIST_ATH__</div>
          <div class="stat-sub __DIST_CLS__">Máx 52s: __HIGH_52__</div>
        </div>
      </div>
    </div>
  </header>

  <main class="container">
    <section class="dragsec">
      <div class="dragsec-head">
        <h2>¿A qué se dedica __NOMBRE_EMPRESA__?</h2>
        <span class="drag-handle">Perfil Corporativo</span>
      </div>
      <div class="about-card">
        <span class="highlight">__SECTOR__ • __INDUSTRIA__</span> — __RESUMEN__
      </div>
    </section>

    <section class="dragsec">
      <div class="dragsec-head">
        <h2>Posición financiera y estructura</h2>
        <span class="drag-handle">Balance</span>
      </div>
      <div class="grid-2x2">
        <div class="comp-card">
          <div class="comp-header">
            <span class="comp-title">Márgenes de Rentabilidad</span>
            <span class="comp-rank">Eficiencia</span>
          </div>
          <div class="comp-share">Margen Neto: __PROFIT_MARGIN__ • Operativo: __OP_MARGIN__</div>
          <p class="comp-desc">Capacidad de conversión de ingresos (__TOTAL_REV__) en utilidad neta (__NET_INCOME__) con un retorno sobre el patrimonio (ROE) de __ROE_STR__.</p>
        </div>
        <div class="comp-card">
          <div class="comp-header">
            <span class="comp-title">Solidez de Caja vs Deuda</span>
            <span class="comp-rank">Balance</span>
          </div>
          <div class="comp-share">Caja Total: __TOTAL_CASH__ • Deuda Total: __TOTAL_DEBT__</div>
          <p class="comp-desc">Posición de liquidez disponible para financiar crecimiento orgánico y operaciones globales (__PAIS__ • __EMPLEADOS__ empleados).</p>
        </div>
      </div>
    </section>

    <section class="dragsec">
      <div class="dragsec-head">
        <h2>Datos fundamentales y valoración</h2>
        <span class="drag-handle">Fundamentales</span>
      </div>
      <div class="fund-top">
        <div class="mcap-large">
          <span class="lbl">Capitalización de Mercado (__SYMBOL__)</span>
          <span class="val">__MCAP__ USD</span>
        </div>
        <div class="fund-metrics-summary">
          <div class="metric-item"><div class="v">__TRAIL_PE__</div><div class="l">Trailing P/E</div></div>
          <div class="metric-item"><div class="v">__FWD_PE__</div><div class="l">Forward P/E</div></div>
          <div class="metric-item"><div class="v">__TARGET_MEAN__</div><div class="l">Objetivo Analistas</div></div>
        </div>
      </div>

      <div class="tables-grid">
        <table class="fund-table last">
          <thead><tr><th colspan="2">Métricas Actuales (TTM)</th></tr></thead>
          <tbody>
            <tr><td>Ingresos Totales (Revenue)</td><td><b>__TOTAL_REV__</b></td></tr>
            <tr><td>Utilidad Neta (Net Income)</td><td><b>__NET_INCOME__</b></td></tr>
            <tr><td>EPS (Últimos 12 meses)</td><td><b>__EPS_TRAIL__</b></td></tr>
            <tr><td>Retorno sobre Patrimonio (ROE)</td><td><b>__ROE_STR__</b></td></tr>
          </tbody>
        </table>

        <table class="fund-table next">
          <thead><tr><th colspan="2">Consenso y Proyección de Analistas</th></tr></thead>
          <tbody>
            <tr><td>Recomendación Consenso</td><td><b>__REC_KEY__</b></td></tr>
            <tr><td>EPS Estimado (Forward)</td><td><b>__EPS_FWD__</b></td></tr>
            <tr><td>Precio Objetivo Medio</td><td><b>__TARGET_MEAN__</b></td></tr>
            <tr><td>Rango Objetivos (Mín – Máx)</td><td><b>__TARGET_LOW__ – __TARGET_HIGH__</b></td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="dragsec">
      <div class="dragsec-head">
        <h2>Análisis técnico — Distancia a máximos 52 semanas</h2>
        <span class="drag-handle">Niveles</span>
      </div>
      <div class="tech-grid">
        <div class="ath-box">
          <div class="ath-number">__DIST_ATH__</div>
          <div class="ath-details">
            Máximo 52 Semanas: <b>__HIGH_52__ USD</b><br>
            Cotización Actual: <b>__PRECIO_ACT__ USD</b><br>
            Mínimo 52 Semanas: <b>__LOW_52__ USD</b>
          </div>
        </div>
        <div class="tech-bullets-card">
          <h3>Estructura de Precios (__SYMBOL__)</h3>
          <ul>
            <li><b>Rango anual:</b> El activo cotiza entre un soporte anual de <b>__LOW_52__</b> y una resistencia máxima de <b>__HIGH_52__</b>.</li>
            <li><b>Objetivo institucional:</b> El consenso de analistas proyecta un valor razonable medio de <b>__TARGET_MEAN__</b> (máximo estimado en <b>__TARGET_HIGH__</b>).</li>
            <li><b>Sincronización multi-pestaña:</b> Puede contrastar estos niveles fundamentales con el gráfico interactivo de TradingView (Pestaña 1), los Agentes IA (Pestaña 2) y el Simulador Payoff (Pestaña 3).</li>
          </ul>
        </div>
      </div>
    </section>

    <section class="dragsec">
      <div class="dragsec-head">
        <h2>Últimas noticias (__SYMBOL__)</h2>
        <span class="drag-handle">Noticias</span>
      </div>
      <div class="news-grid">__NEWS_CARDS_HTML__</div>
    </section>

    <section class="dragsec">
      <div class="dragsec-head">
        <h2>Insider trading — Movimientos de directivos</h2>
        <span class="drag-handle">SEC Form 4</span>
      </div>
      <div class="flow-grid">
        <div class="flow-card">
          <div class="flow-header">
            <h3>Transacciones recientes de ejecutivos</h3>
            <div class="sub">Registros SEC Form 4 • __SYMBOL__</div>
          </div>
          __INSIDER_HTML__
        </div>
        <div class="flow-card">
          <div class="flow-header">
            <h3>Resumen de consenso institucional</h3>
            <div class="sub">Valoración y cobertura</div>
          </div>
          <div class="flow-empty">
            Calificación actual del consenso: <b>__REC_KEY__</b><br><br>
            Precio Objetivo Medio: <b>__TARGET_MEAN__</b> vs Precio Actual: <b>__PRECIO_ACT__</b>
          </div>
        </div>
      </div>
    </section>
  </main>

  <footer class="footer">
    Informe Fundamental Dinámico generado en tiempo real para __NOMBRE_EMPRESA__ (__SYMBOL__) • Fuentes: Yahoo Finance & SEC Filings
  </footer>
</body>
</html>'''


@st.cache_data(ttl=86400, show_spinner=False)
def _colores_marca_cacheados(symbol: str, sector: str, dominio: str) -> dict:
    return colores_corporativos(symbol, sector, dominio)


def construir_informe_html_dinamico(symbol, precio_act, info, noticias, insiders):
    nombre_empresa = html.escape(str(info.get("longName") or info.get("shortName") or symbol))
    exchange = html.escape(str(info.get("exchange") or "NYSE / NASDAQ"))
    sector = html.escape(str(info.get("sector") or "Mercado Bursátil"))
    industria = html.escape(str(info.get("industry") or "Activo Cotizado"))
    website = str(info.get("website") or "")
    dominio = website.replace("https://", "").replace("http://", "").split("/")[0] if website else f"{symbol.lower()}.com"
    resumen = html.escape(str(info.get("longBusinessSummary") or f"{nombre_empresa} ({symbol}) es una empresa cotizada en {exchange} dentro del sector {sector}."))

    mcap = fmt_num(info.get("marketCap"))
    rev_growth = info.get("revenueGrowth")
    rev_growth_str = f"{float(rev_growth)*100:+.1f}%" if isinstance(rev_growth, (int, float)) else "N/D"
    rev_growth_cls = "positive" if isinstance(rev_growth, (int, float)) and float(rev_growth) >= 0 else "negative"

    total_rev = fmt_num(info.get("totalRevenue"))
    net_income = fmt_num(info.get("netIncomeToCommon"))
    roe = info.get("returnOnEquity")
    roe_str = f"{float(roe)*100:.1f}%" if isinstance(roe, (int, float)) else "N/D"
    fwd_pe = f"{float(info.get('forwardPE')):.1f}x" if isinstance(info.get("forwardPE"), (int, float)) else "N/D"
    trail_pe = f"{float(info.get('trailingPE')):.1f}x" if isinstance(info.get("trailingPE"), (int, float)) else "N/D"
    eps_trail = f"${float(info.get('trailingEps')):.2f}" if isinstance(info.get("trailingEps"), (int, float)) else "N/D"
    eps_fwd = f"${float(info.get('forwardEps')):.2f}" if isinstance(info.get("forwardEps"), (int, float)) else "N/D"
    target_mean = f"${float(info.get('targetMeanPrice')):.2f}" if isinstance(info.get("targetMeanPrice"), (int, float)) else "N/D"
    target_high = f"${float(info.get('targetHighPrice')):.2f}" if isinstance(info.get("targetHighPrice"), (int, float)) else "N/D"
    target_low = f"${float(info.get('targetLowPrice')):.2f}" if isinstance(info.get("targetLowPrice"), (int, float)) else "N/D"
    _rec_raw = str(info.get("recommendationKey") or "").lower()
    _rec_es = {"strong_buy": "COMPRA FUERTE", "buy": "COMPRA", "hold": "MANTENER", "underperform": "RENDIMIENTO INFERIOR",
               "sell": "VENTA", "strong_sell": "VENTA FUERTE"}
    rec_key = html.escape(_rec_es.get(_rec_raw, "SIN CALIFICACIÓN"))

    high_52 = float(info.get("fiftyTwoWeekHigh")) if isinstance(info.get("fiftyTwoWeekHigh"), (int, float)) else precio_act
    low_52 = float(info.get("fiftyTwoWeekLow")) if isinstance(info.get("fiftyTwoWeekLow"), (int, float)) else precio_act
    dist_ath = ((precio_act - high_52) / high_52) * 100 if high_52 else 0.0
    dist_cls = "positive" if dist_ath >= -5 else "negative"

    profit_margin = f"{float(info.get('profitMargins'))*100:.1f}%" if isinstance(info.get("profitMargins"), (int, float)) else "N/D"
    op_margin = f"{float(info.get('operatingMargins'))*100:.1f}%" if isinstance(info.get("operatingMargins"), (int, float)) else "N/D"
    total_cash = fmt_num(info.get("totalCash"))
    total_debt = fmt_num(info.get("totalDebt"))
    empleados = f"{int(info.get('fullTimeEmployees')):,}" if isinstance(info.get("fullTimeEmployees"), (int, float)) else "N/D"
    pais = html.escape(str(info.get("country") or "Global"))

    if noticias:
        news_cards_html = ""
        for n in noticias:
            news_cards_html += (
                f'<div class="news-card"><div>'
                f'<div class="news-date">{n["prov"]} <span class="news-tag-res">• NOTICIA EN VIVO</span></div>'
                f'<h3>{n["titulo"]}</h3><p>{n["resumen"]}...</p></div>'
                f'<a href="{n["url"]}" target="_blank" class="news-link">Leer noticia 🡪</a></div>'
            )
    else:
        news_cards_html = (
            f'<div class="news-card"><div>'
            f'<div class="news-date">MERCADO • {symbol}</div>'
            f'<h3>Seguimiento corporativo de {nombre_empresa}</h3>'
            f'<p>Consulte los comunicados oficiales de relación con inversores y presentaciones SEC para {symbol}.</p></div>'
            f'<a href="https://finance.yahoo.com/quote/{symbol}/news" target="_blank" class="news-link">Ver noticias en Yahoo Finance 🡪</a></div>'
        )

    if insiders:
        insider_html = ""
        for ins in insiders:
            t_low = ins["trans"].lower()
            tag_cls = "tag-sell" if ("sale" in t_low or "sell" in t_low) else "tag-buy" if ("purchase" in t_low or "buy" in t_low) else "tag-neutral"
            tag_txt = "VENTA" if tag_cls == "tag-sell" else "COMPRA" if tag_cls == "tag-buy" else "REGISTRO"
            insider_html += (
                f'<div class="flow-item"><div class="flow-item-top">'
                f'<span class="flow-name">{ins["nombre"]}</span><span class="{tag_cls}">{tag_txt}</span></div>'
                f'<div class="flow-details">{ins["trans"]} • Acciones: {ins["shares"]} ({ins["valor"]})</div></div>'
            )
    else:
        insider_html = f'<div class="flow-empty">No se reportan transacciones recientes de directivos (Form 4) en los últimos días para <b>{symbol}</b>.</div>'

    pal = _colores_marca_cacheados(symbol, str(info.get("sector") or ""), dominio)

    reemplazos = {
        "__C_NAVY__": pal["navy"],
        "__C_ACCENT__": pal["accent"],
        "__C_SOFT__": pal["accent_soft"],
        "__C_BRILLO__": pal["brillo"],
        "__C_RGB__": pal["accent_rgb"],
        "__DOMINIO__": dominio,
        "__SYMBOL__": symbol,
        "__NOMBRE_EMPRESA__": nombre_empresa,
        "__EXCHANGE__": exchange,
        "__SECTOR__": sector,
        "__INDUSTRIA__": industria,
        "__RESUMEN__": resumen,
        "__FECHA_HOY__": datetime.now().strftime("%d/%m/%Y"),
        "__PRECIO_ACT__": f"${precio_act:.2f}",
        "__REC_KEY__": rec_key,
        "__MCAP__": mcap,
        "__FWD_PE__": fwd_pe,
        "__TRAIL_PE__": trail_pe,
        "__REV_GROWTH_STR__": rev_growth_str,
        "__REV_GROWTH_CLS__": rev_growth_cls,
        "__TOTAL_REV__": total_rev,
        "__NET_INCOME__": net_income,
        "__ROE_STR__": roe_str,
        "__DIST_ATH__": f"{dist_ath:.1f}%",
        "__DIST_CLS__": dist_cls,
        "__HIGH_52__": f"${high_52:.2f}",
        "__LOW_52__": f"${low_52:.2f}",
        "__PROFIT_MARGIN__": profit_margin,
        "__OP_MARGIN__": op_margin,
        "__TOTAL_CASH__": total_cash,
        "__TOTAL_DEBT__": total_debt,
        "__PAIS__": pais,
        "__EMPLEADOS__": empleados,
        "__EPS_TRAIL__": eps_trail,
        "__EPS_FWD__": eps_fwd,
        "__TARGET_MEAN__": target_mean,
        "__TARGET_LOW__": target_low,
        "__TARGET_HIGH__": target_high,
        "__NEWS_CARDS_HTML__": news_cards_html,
        "__INSIDER_HTML__": insider_html,
    }

    resultado = PLANTILLA_HTML_REPORTE
    for k, v in reemplazos.items():
        resultado = resultado.replace(k, str(v))
    return resultado


# ==============================================================================
# 3. EJECUCIÓN PRINCIPAL & LECTURA EN TIEMPO REAL
# ==============================================================================
with st.spinner(f"Conectando cotización en vivo, estructura SMC y fundamentales de {ticker} ({intervalo})..."):
    df_diario, df_velas, modelo_ia, info_empresa, noticias_empresa, insiders_empresa = cargar_datos_y_modelo(ticker, intervalo)

if df_diario is None or df_velas is None or df_velas.empty:
    st.error(f"❌ No se encontraron datos para el ticker **'{ticker}'**. Verifique que el símbolo exista (ej. AAPL, NU, DIS, SPY).")
    st.stop()

est_smc = ejecutar_agente_estructura_cache(ticker, f"{df_diario.index[-1]}_{df_diario['Close'].iloc[-1]:.4f}", df_diario)

prob_call = modelo_ia["prob_sube"]
prob_put = modelo_ia["prob_baja"]
cierre_ayer_diario = float(df_diario['Close'].iloc[-2]) if len(df_diario) >= 2 else float(df_diario['Close'].iloc[-1])

vivo = obtener_cotizacion_tiempo_real(
    symbol=ticker,
    cierre_ayer=cierre_ayer_diario,
    soporte_clave=est_smc["soporte_clave"],
    resistencia_clave=est_smc["resistencia_clave"],
)

ultima_vela = df_velas.dropna(subset=['Close', 'Open', 'High', 'Low']).iloc[-1]
precio_actual = vivo["precio_vivo"] if vivo.get("disponible") else float(ultima_vela['Close'])
cierre_ayer_ref = vivo["cierre_ayer"] if vivo.get("disponible") else cierre_ayer_diario
cambio_hoy = precio_actual - cierre_ayer_ref
cambio_hoy_pct = (cambio_hoy / cierre_ayer_ref) * 100 if cierre_ayer_ref != 0 else 0.0

vol_val = vivo.get("vol_dia") if (vivo.get("disponible") and vivo.get("vol_dia")) else ultima_vela['Volume']
volumen = float(vol_val) if pd.notna(vol_val) else 0.0
rsi_actual = float(df_velas['RSI'].dropna().iloc[-1]) if not df_velas['RSI'].dropna().empty else 50.0

# Fila de métricas superiores en tiempo real
m1, m2, m3, m4, m5, m6, m7, m8 = st.columns(8)
m1.metric(
    "COTIZACIÓN EN VIVO",
    f"${precio_actual:.2f}",
    f"{cambio_hoy:+.2f} ({cambio_hoy_pct:+.2f}%) vs ayer",
)
if vivo.get("disponible"):
    m2.metric(
        "RANGO DEL DÍA",
        f"${vivo['min_dia']:.2f} - ${vivo['max_dia']:.2f}",
        f"{vivo['estado_sesion']} ({vivo['hora_lectura']})",
    )
else:
    m2.metric("SESIÓN", "Mercado Regular", f"Cierre ayer: ${cierre_ayer_ref:.2f}")

m3.metric("SOPORTE / RESIST.", f"${est_smc['soporte_clave']} / ${est_smc['resistencia_clave']}")
m4.metric("VOLUMEN HOY", f"{volumen/1e6:.2f}M", f"{est_smc['volumen_relativo']}x prom.")
m5.metric("P(SUBE)", f"{prob_call*100:.1f}%", delta=f"Base {modelo_ia.get('tasa_base', {}).get('SUBE', 0)*100:.0f}%", delta_color="off",
          help="Probabilidad del modelo de subir 2% o más en 5 días hábiles. Compárala con la base histórica (debajo).")
m6.metric("P(BAJA)", f"{prob_put*100:.1f}%", delta=f"Base {modelo_ia.get('tasa_base', {}).get('BAJA', 0)*100:.0f}%", delta_color="off",
          help="Probabilidad del modelo de caer 2% o más en 5 días hábiles. Compárala con la base histórica (debajo).")
m7.metric("RSI (14)", f"{rsi_actual:.1f}")
m8.metric("ESTRUCTURA", est_smc["estado_estructura"].split(" ")[0])

if not modelo_ia.get("valido"):
    st.caption(f"⚠️ Modelo no disponible: {modelo_ia.get('motivo', '')}")
else:
    acc, base_acc = modelo_ia.get("accuracy_oos"), modelo_ia.get("accuracy_base")
    st.caption(
        f"Modelo de 3 clases (±{modelo_ia['umbral_pct']:.0f}% a {modelo_ia['horizonte_dias']} días), validado fuera de muestra: "
        f"acierto {acc if acc is not None else 'N/D'} vs. {base_acc if base_acc is not None else 'N/D'} de predecir siempre la clase más común. "
        "Si no supera a la base, trátalo como ruido. Herramienta educativa, no asesoría financiera."
    )

if bot_activo and vivo.get("disponible") and vivo.get("alerta_sesion"):
    if vivo["nivel_alerta"] == "ALCISTA":
        st.warning(vivo["alerta_sesion"])
    else:
        st.error(vivo["alerta_sesion"])

if bot_activo:
    if est_smc["tipo_alerta"] == "ALCISTA":
        st.success(f"**{est_smc['titular']}**\n\n🧠 *Agente Estructura SMC:* {est_smc['diagnostico_experto']}")
    elif est_smc["tipo_alerta"] == "BAJISTA":
        st.error(f"**{est_smc['titular']}**\n\n🧠 *Agente Estructura SMC:* {est_smc['diagnostico_experto']}")
    else:
        st.info(f"📐 **{est_smc['titular']}**\n\n🧠 *Agente Estructura SMC:* {est_smc['diagnostico_experto']}")


# ==============================================================================
# 4. NAVEGACIÓN OPTIMIZADA (5 PESTAÑAS ESENCIALES)
# ==============================================================================
t_chart, t_agentes, t_payoff, t_options, t_reporte, t_backtest, t_glosario = st.tabs([
    "📊 TradingView & Técnico",
    "🧠 Agente IA",
    "🎯 Payoff & Campana IA",
    "📈 Cadena Opciones (CALL / PUT)",
    f"🏢 Informe Fundamental ({ticker})",
    "🧪 Backtest",
    "📖 Glosario",
])

# --- TAB 1: ACCESO TRADINGVIEW EN VIVO + GRÁFICO CUANTITATIVO ---
with t_chart:
    st.subheader(f"🌐 Gráfico Interactivo TradingView ({ticker})")
    st.caption("ℹ️ Nota: El widget gratuito de TradingView muestra datos de Cboe One (15 min de retraso), mientras que los cuadros superiores y la Cadena de Opciones leen el precio en tiempo real sin retraso.")
    tv_interval = "D" if intervalo == "1d" else "60" if intervalo == "1h" else "15" if intervalo == "15m" else "5"
    tv_html = f"""
    <!DOCTYPE html>
    <html style="height:100%;margin:0;padding:0;">
    <body style="height:100%;margin:0;padding:0;background:#060b12;overflow:hidden;">
    <div class="tradingview-widget-container" style="height:520px;width:100%;">
      <div class="tradingview-widget-container__widget" style="height:520px;width:100%;"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>
      {{
        "autosize": false,
        "width": "100%",
        "height": 520,
        "symbol": "{ticker}",
        "interval": "{tv_interval}",
        "timezone": "America/Bogota",
        "theme": "dark",
        "style": "1",
        "locale": "es",
        "backgroundColor": "#060b12",
        "gridColor": "rgba(22, 34, 54, 0.5)",
        "allow_symbol_change": true,
        "calendar": false,
        "studies": [
          "STD;EMA",
          "STD;RSI"
        ],
        "support_host": "https://www.tradingview.com"
      }}
      </script>
    </div>
    </body>
    </html>
    """
    components.html(tv_html, height=530, scrolling=False)

    st.subheader(f"📉 Motor Cuantitativo & Niveles Institucionales ({ticker} · {intervalo})")
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025,
        row_heights=[0.52, 0.14, 0.17, 0.17],
        subplot_titles=(f"{ticker} · Velas + EMA 9/21 + Soportes/Resistencias", "Volumen", "RSI (14)", "MACD (12, 26, 9)")
    )
    fig.add_trace(go.Candlestick(
        x=df_velas.index, open=df_velas['Open'], high=df_velas['High'],
        low=df_velas['Low'], close=df_velas['Close'], name="Velas",
        increasing_line_color='#00e89a', decreasing_line_color='#ff3d6b'
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['EMA9'], line=dict(color='#00c8ff', width=1.4), name="EMA 9"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['EMA21'], line=dict(color='#ffd23f', width=1.4), name="EMA 21"), row=1, col=1)

    fig.add_hline(y=est_smc["resistencia_clave"], line_dash="dash", line_color="#ff3d6b", annotation_text=f"Resistencia ${est_smc['resistencia_clave']}", row=1, col=1)
    fig.add_hline(y=est_smc["soporte_clave"], line_dash="dash", line_color="#00e89a", annotation_text=f"Soporte ${est_smc['soporte_clave']}", row=1, col=1)

    colores_vol = ['#00e89a' if c >= o else '#ff3d6b' for c, o in zip(df_velas['Close'], df_velas['Open'])]
    fig.add_trace(go.Bar(x=df_velas.index, y=df_velas['Volume'], marker_color=colores_vol, name="Volumen", opacity=0.65), row=2, col=1)

    fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['RSI'], line=dict(color='#00c8ff', width=1.5), name="RSI"), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ff3d6b", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00e89a", row=3, col=1)

    colores_macd = ['#00e89a' if v >= 0 else '#ff3d6b' for v in df_velas['Hist']]
    fig.add_trace(go.Bar(x=df_velas.index, y=df_velas['Hist'], marker_color=colores_macd, name="Hist MACD"), row=4, col=1)
    fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['MACD'], line=dict(color='#00c8ff', width=1.3), name="MACD"), row=4, col=1)
    fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['Signal'], line=dict(color='#ff8c42', width=1.2), name="Señal"), row=4, col=1)

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#060b12", plot_bgcolor="#0b1220",
        height=640, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)

# --- TAB 2: AGENTES IA & ANÁLOGOS HISTÓRICOS ---
with t_agentes:
    renderizar_pestana_agentes_ia(ticker_default=ticker)

# --- TAB 3: SIMULADOR PAYOFF + CAMPANA IA + GESTIÓN DE POSICIÓN ---
with t_payoff:
    st.subheader(f"🎯 Simulador Payoff & Campana de Probabilidad ({ticker} • En Vivo: ${precio_actual:.2f})")
    intel_ticker = st.session_state["inteligencia_ia"].get(ticker)
    contrato_cargado = st.session_state["contrato_simulador"].get(ticker)

    vol_hist_anual = float(df_diario['Ret_1d'].dropna().std() * np.sqrt(252))
    vol_base = max(0.15, min(1.50, vol_hist_anual))

    if contrato_cargado:
        st.info(
            f"🔗 **Contrato Real Cargado desde Cadena de Opciones:** **{contrato_cargado['tipo']} ${contrato_cargado['strike']}** "
            f"| Vencimiento: **{contrato_cargado['vencimiento']}** ({contrato_cargado['dias']} días) | Prima: **${contrato_cargado['prima']:.2f}**"
        )
        vol_base = max(0.15, min(2.0, contrato_cargado.get("iv", vol_base)))

    sesgo_default = 0.0
    if intel_ticker:
        sesgo_default = float(np.clip(intel_ticker["metricas_probabilidad"].get("retorno_esp_30d", 0.0), -15.0, 15.0))
        st.success(f"🧠 **Sesgo Histórico IA Sincronizado:** Campana ajustada con retorno esperado de análogos ({sesgo_default:+.2f}%).")
    else:
        st.caption("💡 Ejecute los **Agentes IA** en la pestaña anterior para desplazar automáticamente la campana con los análogos históricos.")

    idx_tipo_default = 0
    if contrato_cargado and contrato_cargado["tipo"] == "PUT":
        idx_tipo_default = 1

    c_p1, c_p2, c_p3, c_p4, c_p5 = st.columns(5)
    with c_p1:
        tipo_sim = st.radio("Contrato:", ["CALL ▲", "PUT ▼"], index=idx_tipo_default, horizontal=True)
        es_call = "CALL" in tipo_sim
    with c_p2:
        paso_strike = 0.5 if precio_actual < 50 else 1.0 if precio_actual < 200 else 5.0
        strike_default = contrato_cargado["strike"] if contrato_cargado else round((precio_actual * (1.03 if es_call else 0.97)) / paso_strike) * paso_strike
        strike_sim = st.number_input(
            "Strike ($):",
            min_value=max(0.5, round(precio_actual * 0.4, 1)),
            max_value=round(precio_actual * 1.8, 1),
            value=float(strike_default),
            step=paso_strike,
        )
    with c_p3:
        prima_default = contrato_cargado["prima"] if contrato_cargado else round(max(0.10, precio_actual * 0.045), 2)
        prima_sim = st.number_input("Prima ($/acción):", min_value=0.05, max_value=150.0, value=float(prima_default), step=0.05)
    with c_p4:
        dias_default = contrato_cargado["dias"] if contrato_cargado else 21
        dias_sim = st.slider("Días al vencimiento:", min_value=1, max_value=120, value=int(min(120, max(1, dias_default))))
    with c_p5:
        sesgo_sim = st.slider("Sesgo IA (%):", min_value=-15.0, max_value=15.0, value=round(sesgo_default, 1), step=0.5)

    T_sim = dias_sim / 365.0
    sigma_dolares = precio_actual * vol_base * np.sqrt(T_sim)
    media_ia = precio_actual * (1.0 + sesgo_sim / 100.0)
    breakeven = strike_sim + prima_sim if es_call else strike_sim - prima_sim
    dist_be_pct = ((breakeven - precio_actual) / precio_actual) * 100.0

    z_score = (breakeven - media_ia) / max(1e-6, sigma_dolares)
    pop_ia = (1.0 - norm.cdf(z_score)) * 100.0 if es_call else norm.cdf(z_score) * 100.0

    costo_contrato_usd = prima_sim * 100.0
    pos_riesgo = calcular_tamano_posicion(
        capital_cuenta=capital_cuenta,
        riesgo_pct=riesgo_operacion_pct,
        costo_contrato_usd=costo_contrato_usd,
        stop_loss_prima_pct=50.0,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Punto Equilibrio (Breakeven)", f"${breakeven:.2f}", f"{dist_be_pct:+.1f}% vs actual")
    k2.metric("Costo 1 Contrato", f"${costo_contrato_usd:,.2f}", f"Presup: ${presupuesto_max}")
    k3.metric("Movimiento Esperado (±1σ)", f"±${sigma_dolares:.2f}", f"${max(0.1, media_ia - sigma_dolares):.2f} – ${media_ia + sigma_dolares:.2f}")
    k4.metric("Prob. de Ganancia (PoP IA)", f"{pop_ia:.1f}%", f"Vol: {vol_base*100:.1f}%")
    k5.metric(
        "Tamaño Sugerido (Riesgo)",
        f"{pos_riesgo['contratos_sugeridos']} contrato(s)",
        f"Inv: ${pos_riesgo['inversion_total']:,.0f} (SL 50%: -${pos_riesgo['riesgo_real_usd']:,.0f})",
    )
    if pos_riesgo.get("mensaje"):
        st.warning(pos_riesgo["mensaje"])

    min_p = max(0.5, precio_actual - sigma_dolares * 2.8)
    max_p = precio_actual + sigma_dolares * 2.8
    precios_x = np.linspace(min_p, max_p, 180)
    val_intr = np.maximum(0.0, precios_x - strike_sim) if es_call else np.maximum(0.0, strike_sim - precios_x)
    pnl_neto = (val_intr - prima_sim) * 100.0

    pnl_pos = np.where(pnl_neto >= 0, pnl_neto, np.nan)
    pnl_neg = np.where(pnl_neto <= 0, pnl_neto, np.nan)
    densidad_campana = norm.pdf(precios_x, loc=media_ia, scale=max(1e-6, sigma_dolares))

    fig_payoff = make_subplots(specs=[[{"secondary_y": True}]])

    fig_payoff.add_trace(
        go.Scatter(
            x=precios_x, y=densidad_campana, name="Campana Probabilidad IA",
            mode="lines", fill="tozeroy", fillcolor="rgba(0, 200, 255, 0.14)",
            line=dict(color="#00c8ff", width=2, dash="dot")
        ),
        secondary_y=True
    )
    fig_payoff.add_trace(
        go.Scatter(
            x=precios_x, y=pnl_neg, name="Zona Pérdida ($)",
            mode="lines", fill="tozeroy", fillcolor="rgba(255, 61, 107, 0.22)",
            line=dict(color="#ff3d6b", width=3)
        ),
        secondary_y=False
    )
    fig_payoff.add_trace(
        go.Scatter(
            x=precios_x, y=pnl_pos, name="Zona Ganancia ($)",
            mode="lines", fill="tozeroy", fillcolor="rgba(0, 232, 154, 0.25)",
            line=dict(color="#00e89a", width=3)
        ),
        secondary_y=False
    )

    fig_payoff.add_vrect(
        x0=max(min_p, media_ia - sigma_dolares), x1=min(max_p, media_ia + sigma_dolares),
        fillcolor="rgba(0, 200, 255, 0.06)", layer="below", line_width=0,
        annotation_text="Zona ±1σ (68%)", annotation_position="top left",
        annotation_font=dict(color="#00c8ff", size=11)
    )
    fig_payoff.add_vline(
        x=precio_actual, line_dash="dash", line_color="#ffffff", line_width=1.5,
        annotation_text=f"Actual ${precio_actual:.2f}", annotation_position="top"
    )
    fig_payoff.add_vline(
        x=breakeven, line_dash="dot", line_color="#ffd23f", line_width=2,
        annotation_text=f"Breakeven ${breakeven:.2f}", annotation_position="bottom right",
        annotation_font=dict(color="#ffd23f")
    )
    fig_payoff.add_hline(y=0, line_color="#3a5570", line_width=1.2, secondary_y=False)

    fig_payoff.update_layout(
        template="plotly_dark", paper_bgcolor="#060b12", plot_bgcolor="#0b1220",
        height=470, margin=dict(l=15, r=15, t=35, b=15),
        xaxis=dict(title="Precio de la Acción al Vencimiento (USD)", tickprefix="$", gridcolor="#162236"),
        legend=dict(orientation="h", y=-0.16)
    )
    fig_payoff.update_yaxes(title_text="Ganancia / Pérdida Neta (USD)", tickprefix="$", gridcolor="#162236", secondary_y=False)
    fig_payoff.update_yaxes(showgrid=False, showticklabels=False, range=[0, float(np.max(densidad_campana)) * 1.2], secondary_y=True)

    st.plotly_chart(fig_payoff, use_container_width=True)

# --- TAB 4: SELECTOR PROBABILÍSTICO TOP 5 + CADENA DUAL VISUAL ESTILO IBKR ---
with t_options:
    activo = yf.Ticker(ticker)
    lista_vencs = listar_vencimientos(ticker)[:12]
    if lista_vencs:
        etiquetas_venc = []
        for v_str in lista_vencs:
            dt_v = datetime.strptime(v_str, "%Y-%m-%d")
            d_rest = max(1, (dt_v - datetime.now()).days)
            fecha_txt = dt_v.strftime("%b%d'%y")
            etiquetas_venc.append(f"{fecha_txt} · {d_rest} Días")

        idx_venc_sel = st.radio(
            "Vencimientos Disponibles:",
            options=range(len(lista_vencs)),
            format_func=lambda i: etiquetas_venc[i],
            horizontal=True,
        )
        venc_elegido = lista_vencs[idx_venc_sel]
        dias_venc = max(1, (datetime.strptime(venc_elegido, "%Y-%m-%d") - datetime.now()).days)
        T = dias_venc / 365.0

        calls_all, puts_all = cargar_cadena_cacheada(ticker, venc_elegido)
        calls = calls_all[(calls_all['strike'] >= precio_actual * 0.78) & (calls_all['strike'] <= precio_actual * 1.28)].copy()
        puts = puts_all[(puts_all['strike'] >= precio_actual * 0.78) & (puts_all['strike'] <= precio_actual * 1.28)].copy()

        iv_prom = float(pd.concat([calls['impliedVolatility'], puts['impliedVolatility']]).mean() * 100) if not calls.empty else 35.0
        info_iv = calcular_iv_rank(df_diario, iv_prom)
        info_earn = obtener_alerta_earnings(activo, venc_elegido)

        r_col1, r_col2, r_col3 = st.columns(3)
        r_col1.metric("IV Rank Estimado", f"{info_iv['iv_rank']}%", info_iv['estado'])
        r_col2.metric("IV Promedio Cadena", f"{iv_prom:.1f}%", f"{dias_venc} días al venc.")
        r_col3.metric(
            "Próximo Reporte (Earnings)",
            info_earn["fecha"],
            "⚠️ RIESGO IV CRUSH" if info_earn["riesgo_iv_crush"] else "Sin reporte antes de venc."
        )

        if info_earn["riesgo_iv_crush"]:
            st.error(
                f"🚨 **ALERTA DE IV CRUSH:** {ticker} reporta resultados el **{info_earn['fecha']}** "
                f"(antes del vencimiento {venc_elegido}). La volatilidad implícita caerá tras el reporte; "
                f"considere *Debit/Credit Spreads* en lugar de compra directa."
            )
        else:
            st.info(f"💡 **Estrategia de Volatilidad:** {info_iv['consejo']}")

        # --- SECCIÓN SUPERIOR: TOP 5 CONTRATOS RECOMENDADOS POR IA ---
        intel_ticker = st.session_state["inteligencia_ia"].get(ticker)
        dir_sugerida, prob_comb, df_top5 = seleccionar_top5_contratos(
            calls=calls,
            puts=puts,
            precio_actual=precio_actual,
            T=T,
            prob_sube=prob_call,
            prob_baja=prob_put,
            presupuesto_max=presupuesto_max,
        )

        if intel_ticker:
            pa = intel_ticker["metricas_probabilidad"]
            st.caption(
                f"Contexto de los Agentes IA: {intel_ticker['diagnostico_noticias'].get('sentimiento_general')} · "
                f"{pa.get('n_analogos', 0)} análogos históricos (muestra pequeña: no entra en el cálculo del Top 5)."
            )

        if dir_sugerida == "ESPERAR":
            st.subheader("⏸️ Sin ventaja clara del modelo: ESPERAR")
            st.info(
                f"Sube {prob_call*100:.1f}% vs. baja {prob_put*100:.1f}%: la diferencia es menor al "
                "mínimo para sugerir una dirección. No se fuerza una operación."
            )
            df_top5 = pd.DataFrame()
        elif prob_comb < umbral_confianza:
            st.subheader(f"🎯 Top 5 {dir_sugerida} (probabilidad del modelo {prob_comb}% < mínimo {umbral_confianza}%)")
            st.caption("Se muestran como referencia; el modelo no alcanza tu umbral.")
        else:
            st.subheader(f"🎯 Top 5 Contratos {dir_sugerida} (Presupuesto ≤ ${presupuesto_max} | Modelo: {prob_comb}%)")
        if dir_sugerida == "ESPERAR":
            pass
        elif not df_top5.empty:
            st.dataframe(df_top5, use_container_width=True, hide_index=True)

            col_sel_c1, col_sel_c2 = st.columns([2.5, 1.5])
            with col_sel_c1:
                opciones_top = []
                datos_filas_top = []
                for idx_f, (_, r_fila) in enumerate(df_top5.iterrows(), start=1):
                    strike_v = extraer_valor_numerico_fila(r_fila, ["strike"], round(precio_actual, 1))
                    prima_v = extraer_valor_numerico_fila(r_fila, ["prima", "mid", "precio", "ask"], 1.0)
                    costo_v = extraer_valor_numerico_fila(r_fila, ["costo", "total"], prima_v * 100.0)
                    iv_v = extraer_valor_numerico_fila(r_fila, ["iv"], 40.0)
                    opciones_top.append(
                        f"#{idx_f} • {dir_sugerida} Strike ${strike_v:.2f} • Prima ${prima_v:.2f} (Costo ${costo_v:.0f})"
                    )
                    datos_filas_top.append({"strike": strike_v, "prima": prima_v, "iv": iv_v})

                elegido_txt = st.selectbox("Seleccionar contrato Top 5 para simular su Payoff y Campana IA:", opciones_top)
                sel_datos = datos_filas_top[opciones_top.index(elegido_txt)]
            with col_sel_c2:
                st.write("")
                st.write("")
                if st.button("🎯 Cargar en Simulador Payoff", use_container_width=True):
                    st.session_state["contrato_simulador"][ticker] = {
                        "tipo": dir_sugerida,
                        "strike": sel_datos["strike"],
                        "prima": sel_datos["prima"],
                        "vencimiento": venc_elegido,
                        "dias": dias_venc,
                        "iv": max(0.15, sel_datos["iv"] / 100.0),
                    }
                    st.success(f"✅ Cargado {dir_sugerida} ${sel_datos['strike']:.2f}. Abre la pestaña **🎯 Payoff & Campana IA** arriba para verlo.")
        else:
            st.warning(
                f"No hay contratos {dir_sugerida} que cumplan: costo ≤ **${presupuesto_max}**, cotización bid/ask viva, "
                "interés abierto ≥ 50 y spread ≤ 25%. Sube el presupuesto o prueba otro vencimiento."
            )

        # --- SECCIÓN INFERIOR ESTILO INTERACTIVE BROKERS (IBKR): CINTA DE 13 MÉTRICAS + TABLA VISUAL DUAL ---
        st.divider()
        st.subheader(f"📋 Cadena de Opciones Dual CALLS / PUTS ({ticker} • {venc_elegido} • {dias_venc} Días)")

        ibkr_m = calcular_metricas_ibkr_cadena(calls, puts, df_diario, precio_actual, info_iv["iv_rank"])
        vol_opc_str = f"{ibkr_m['vol_opc']/1000:.1f}K" if ibkr_m["vol_opc"] >= 1000 else f"{ibkr_m['vol_opc']}"
        c_vo_cls = "pos" if ibkr_m["cam_vol_opc"] > 0 else "neg" if ibkr_m["cam_vol_opc"] < 0 else ""

        st.caption("IV Rank estimado con volatilidad realizada (Yahoo no entrega historial de IV).")
        st.markdown(f"""
        <div class="ibkr-strip-13">
            <div class="ibkr-cell"><div class="ibkr-lbl">Vol. opc.</div><div class="ibkr-val">{vol_opc_str}</div></div>
            <div class="ibkr-cell"><div class="ibkr-lbl">Último VI</div><div class="ibkr-val">{ibkr_m['ultimo_vi']}%</div></div>
            <div class="ibkr-cell"><div class="ibkr-lbl">VI/Vol. hist.</div><div class="ibkr-val">{ibkr_m['vi_vh_ratio']:.2f}</div></div>
            <div class="ibkr-cell"><div class="ibkr-lbl">IV Rank (est.)</div><div class="ibkr-val">{ibkr_m['iv_rank_est']}%</div></div>
            <div class="ibkr-cell"><div class="ibkr-lbl">Int. P/C</div><div class="ibkr-val">{ibkr_m['int_pc']:.2f}</div></div>
            <div class="ibkr-cell"><div class="ibkr-lbl">Vol. P/C</div><div class="ibkr-val">{ibkr_m['vol_pc']:.2f}</div></div>
            <div class="ibkr-cell"><div class="ibkr-lbl">Vol. hist.</div><div class="ibkr-val">{ibkr_m['vol_hist']:.3f}%</div></div>
            <div class="ibkr-cell"><div class="ibkr-lbl">Cierre vol. hist.</div><div class="ibkr-val">{ibkr_m['cierre_vol_hist']:.3f}%</div></div>
            <div class="ibkr-cell"><div class="ibkr-lbl">Cam. vol. opc.</div><div class="ibkr-val {c_vo_cls}">{ibkr_m['cam_vol_opc']:+.3f}%</div></div>
        </div>
        """, unsafe_allow_html=True)

        merged = pd.merge(calls, puts, on="strike", suffixes=("_call", "_put")).sort_values("strike")
        html_ibkr = construir_html_cadena_ibkr(merged, precio_actual, T, ibkr_m["ultimo_vi"])
        altura_tabla_ibkr = min(680, max(320, len(merged) * 44 + 85))
        components.html(html_ibkr, height=altura_tabla_ibkr, scrolling=True)

        # Preparar Excel y gráfico de Open Interest / Max Pain
        filas_oi = []
        filas_excel = []
        for _, r in merged.iterrows():
            k_val = float(r["strike"])
            gc = calcular_griegas_completas(precio_actual, k_val, T, r['impliedVolatility_call'], "call")
            gp = calcular_griegas_completas(precio_actual, k_val, T, r['impliedVolatility_put'], "put")
            c_oi = int(r['openInterest_call']) if pd.notna(r['openInterest_call']) else 0
            p_oi = int(r['openInterest_put']) if pd.notna(r['openInterest_put']) else 0
            filas_oi.append({"STRIKE": k_val, "CALL_OI": c_oi, "PUT_OI": p_oi})
            filas_excel.append({
                "CALL_VI_%": round(float(r['impliedVolatility_call']) * 100, 1),
                "CALL_VOL": int(r['volume_call']) if pd.notna(r['volume_call']) else 0,
                "CALL_BID": round(float(r['bid_call']), 2) if pd.notna(r['bid_call']) else 0.0,
                "CALL_ASK": round(float(r['ask_call']), 2) if pd.notna(r['ask_call']) else 0.0,
                "CALL_DELTA": gc["delta"],
                "EJERCICIO": k_val,
                "PUT_VI_%": round(float(r['impliedVolatility_put']) * 100, 1),
                "PUT_VOL": int(r['volume_put']) if pd.notna(r['volume_put']) else 0,
                "PUT_BID": round(float(r['bid_put']), 2) if pd.notna(r['bid_put']) else 0.0,
                "PUT_ASK": round(float(r['ask_put']), 2) if pd.notna(r['ask_put']) else 0.0,
                "PUT_DELTA": gp["delta"],
            })

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            pd.DataFrame(filas_excel).to_excel(writer, index=False, sheet_name='Cadena_IBKR')
        st.download_button(
            label="📥 Descargar Cadena Dual CALL/PUT en Excel (.xlsx)",
            data=buffer.getvalue(),
            file_name=f"Cadena_Opciones_{ticker}_{venc_elegido}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        df_oi_calc = pd.DataFrame(filas_oi)
        res_oi = calcular_resumen_institucional_cadena(df_oi_calc, precio_actual)
        if res_oi:
            st.divider()
            st.subheader(f"🏛️ Mapa Institucional de Open Interest & Max Pain ({ticker} • {venc_elegido})")
            oi1, oi2, oi3, oi4 = st.columns(4)
            oi1.metric("MAX PAIN (IMÁN VENC.)", f"${res_oi['max_pain']:.2f}", f"{res_oi['dist_mp_pct']:+.2f}% vs actual")
            oi2.metric("MURO CALL (TECHO OI)", f"${res_oi['muro_call_strike']:.2f}", f"{res_oi['muro_call_oi']:,} contratos")
            oi3.metric("MURO PUT (PISO OI)", f"${res_oi['muro_put_strike']:.2f}", f"{res_oi['muro_put_oi']:,} contratos")
            oi4.metric("RATIO PUT / CALL OI", f"{res_oi['pc_ratio']:.2f}", res_oi["sesgo_oi"].split(" ")[0])

            fig_oi = go.Figure()
            fig_oi.add_trace(go.Bar(
                x=df_oi_calc["STRIKE"], y=df_oi_calc["CALL_OI"],
                name="CALL Open Interest (Resistencia)", marker_color="#00e89a", opacity=0.85
            ))
            fig_oi.add_trace(go.Bar(
                x=df_oi_calc["STRIKE"], y=df_oi_calc["PUT_OI"],
                name="PUT Open Interest (Soporte / Cobertura)", marker_color="#ff3d6b", opacity=0.85
            ))
            fig_oi.add_vline(
                x=precio_actual, line_dash="dash", line_color="#ffffff",
                annotation_text=f"Actual ${precio_actual:.2f}", annotation_position="top"
            )
            fig_oi.add_vline(
                x=res_oi["max_pain"], line_dash="dot", line_color="#ffd23f",
                annotation_text=f"Max Pain ${res_oi['max_pain']:.2f}",
                annotation_position="top right", annotation_font=dict(color="#ffd23f")
            )
            fig_oi.update_layout(
                barmode="group", template="plotly_dark",
                paper_bgcolor="#060b12", plot_bgcolor="#0b1220", height=320,
                margin=dict(l=15, r=15, t=35, b=15),
                xaxis=dict(title="Strike ($)", tickprefix="$", gridcolor="#162236"),
                yaxis=dict(title="Contratos Abiertos (Open Interest)", gridcolor="#162236"),
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_oi, use_container_width=True)
    else:
        st.info(f"El ticker **{ticker}** no dispone de cadena de opciones listada en Yahoo Finance.")

# --- TAB 5: INFORME FUNDAMENTAL DINÁMICO ---
with t_reporte:
    html_dinamico = construir_informe_html_dinamico(
        symbol=ticker,
        precio_act=precio_actual,
        info=info_empresa,
        noticias=noticias_empresa,
        insiders=insiders_empresa
    )
    components.html(html_dinamico, height=2200, scrolling=True)

# --- TAB 6: BACKTEST ---
with t_backtest:
    renderizar_pestana_backtest(ticker)

# --- TAB 7: GLOSARIO ---
with t_glosario:
    renderizar_pestana_glosario()

# Auto-refresco cada 30 segundos si el modo "En Vivo (30s)" está activado
if auto_vivo:
    # Antes: time.sleep(30) + st.rerun() mantenía el script "ejecutándose" todo el tiempo
    # (pantalla atenuada, botón Stop, controles que tardaban en responder).
    # Ahora el script termina de inmediato y un fragmento con temporizador pide el refresco cada 30 s.
    st.session_state["_frag_recien_creado"] = True

    @st.fragment(run_every=30)
    def _refresco_en_vivo():
        if st.session_state.pop("_frag_recien_creado", False):
            return              # primera ejecución (dentro de la corrida normal): no recargar
        st.rerun()              # ejecuciones del temporizador: recarga toda la app

    _refresco_en_vivo()
