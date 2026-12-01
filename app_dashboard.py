import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from datetime import datetime
import time
import html
import io
import os
import json
import base64
import hashlib
import urllib.request
from vista_agentes_ia import renderizar_pestana_agentes_ia
from selector_opciones import (
obtener_alerta_earnings,
calcular_iv_rank,
seleccionar_top5_contratos,
)
from agente_estructura import AgenteEstructuraMercado, calcular_tamano_posicion
==============================================================================
IDENTIDAD CROMÁTICA CORPORATIVA DINÁMICA POR TICKER
==============================================================================
PALETAS_CORPORATIVAS = {
"NU": {"nombre": "Nubank Violet", "primario": "#820AD1", "secundario": "#A855F7", "texto_contraste": "#FFFFFF"},
"AAPL": {"nombre": "Apple Titanium", "primario": "#A2AAAD", "secundario": "#E2E8F0", "texto_contraste": "#060B12"},
"MSFT": {"nombre": "Microsoft Azure", "primario": "#00A4EF", "secundario": "#7FBA00", "texto_contraste": "#060B12"},
"NVDA": {"nombre": "NVIDIA Green", "primario": "#76B900", "secundario": "#A3E635", "texto_contraste": "#060B12"},
"TSLA": {"nombre": "Tesla Crimson", "primario": "#E82127", "secundario": "#FF5A5F", "texto_contraste": "#FFFFFF"},
"AMZN": {"nombre": "Amazon Prime Orange", "primario": "#FF9900", "secundario": "#FBBF24", "texto_contraste": "#060B12"},
"GOOGL": {"nombre": "Google Blue", "primario": "#4285F4", "secundario": "#34A853", "texto_contraste": "#FFFFFF"},
"GOOG": {"nombre": "Google Blue", "primario": "#4285F4", "secundario": "#34A853", "texto_contraste": "#FFFFFF"},
"META": {"nombre": "Meta Horizon Blue", "primario": "#0668E1", "secundario": "#38BDF8", "texto_contraste": "#FFFFFF"},
"NFLX": {"nombre": "Netflix Red", "primario": "#E50914", "secundario": "#F87171", "texto_contraste": "#FFFFFF"},
"DIS": {"nombre": "Disney Royal Blue", "primario": "#006E99", "secundario": "#38BDF8", "texto_contraste": "#FFFFFF"},
"MELI": {"nombre": "Mercado Libre Gold", "primario": "#FFE600", "secundario": "#3483FA", "texto_contraste": "#060B12"},
"AMD": {"nombre": "AMD Radeon Red", "primario": "#ED1C24", "secundario": "#00C8FF", "texto_contraste": "#FFFFFF"},
"INTC": {"nombre": "Intel Classic Blue", "primario": "#0071C5", "secundario": "#38BDF8", "texto_contraste": "#FFFFFF"},
"PLTR": {"nombre": "Palantir Obsidian Cyan", "primario": "#00C8FF", "secundario": "#94A3B8", "texto_contraste": "#060B12"},
"COIN": {"nombre": "Coinbase Blue", "primario": "#0052FF", "secundario": "#60A5FA", "texto_contraste": "#FFFFFF"},
"PYPL": {"nombre": "PayPal Indigo", "primario": "#0070BA", "secundario": "#003087", "texto_contraste": "#FFFFFF"},
"SQ": {"nombre": "Block Cash Green", "primario": "#00D632", "secundario": "#4ADE80", "texto_contraste": "#060B12"},
"XYZ": {"nombre": "Block Cash Green", "primario": "#00D632", "secundario": "#4ADE80", "texto_contraste": "#060B12"},
"SHOP": {"nombre": "Shopify Emerald", "primario": "#95BF47", "secundario": "#BEF264", "texto_contraste": "#060B12"},
"SPOT": {"nombre": "Spotify Green", "primario": "#1DB954", "secundario": "#4ADE80", "texto_contraste": "#060B12"},
"UBER": {"nombre": "Uber Monochrome", "primario": "#E2E8F0", "secundario": "#38BDF8", "texto_contraste": "#060B12"},
"ABNB": {"nombre": "Airbnb Rausch", "primario": "#FF5A5F", "secundario": "#FDA4AF", "texto_contraste": "#FFFFFF"},
"BA": {"nombre": "Boeing Aerospace Blue", "primario": "#0039A6", "secundario": "#60A5FA", "texto_contraste": "#FFFFFF"},
"JPM": {"nombre": "JPMorgan Chase Blue", "primario": "#117ACA", "secundario": "#60A5FA", "texto_contraste": "#FFFFFF"},
"BAC": {"nombre": "Bank of America Red", "primario": "#E31837", "secundario": "#3B82F6", "texto_contraste": "#FFFFFF"},
"V": {"nombre": "Visa Gold & Blue", "primario": "#1A1F71", "secundario": "#F7B600", "texto_contraste": "#FFFFFF"},
"MA": {"nombre": "Mastercard Orange", "primario": "#EB001B", "secundario": "#F79E1B", "texto_contraste": "#FFFFFF"},
"KO": {"nombre": "Coca-Cola Red", "primario": "#F40009", "secundario": "#FCA5A5", "texto_contraste": "#FFFFFF"},
"PEP": {"nombre": "Pepsi Electric Blue", "primario": "#004B93", "secundario": "#E32934", "texto_contraste": "#FFFFFF"},
"MCD": {"nombre": "McDonald's Golden Arches", "primario": "#FFC72C", "secundario": "#DA291C", "texto_contraste": "#060B12"},
"SBUX": {"nombre": "Starbucks Siren Green", "primario": "#00704A", "secundario": "#34D399", "texto_contraste": "#FFFFFF"},
"NKE": {"nombre": "Nike Volt", "primario": "#CEFF00", "secundario": "#F8FAFC", "texto_contraste": "#060B12"},
"WMT": {"nombre": "Walmart Spark Blue", "primario": "#0071CE", "secundario": "#FFC220", "texto_contraste": "#FFFFFF"},
"COST": {"nombre": "Costco Wholesale Red", "primario": "#E31837", "secundario": "#005DAA", "texto_contraste": "#FFFFFF"},
"XOM": {"nombre": "ExxonMobil Red", "primario": "#ED1B2E", "secundario": "#94A3B8", "texto_contraste": "#FFFFFF"},
"CVX": {"nombre": "Chevron Blue", "primario": "#0054A4", "secundario": "#ED1C24", "texto_contraste": "#FFFFFF"},
"BABA": {"nombre": "Alibaba Orange", "primario": "#FF6A00", "secundario": "#FDBA74", "texto_contraste": "#060B12"},
"PBR": {"nombre": "Petrobras Green & Gold", "primario": "#008542", "secundario": "#FDC82F", "texto_contraste": "#FFFFFF"},
"VALE": {"nombre": "Vale Teal", "primario": "#007E7A", "secundario": "#ECB11F", "texto_contraste": "#FFFFFF"},
"EC": {"nombre": "Ecopetrol Iguana Gold", "primario": "#C4D600", "secundario": "#006838", "texto_contraste": "#060B12"},
"CIB": {"nombre": "Bancolombia Yellow", "primario": "#FDDA24", "secundario": "#00C389", "texto_contraste": "#060B12"},
"SPY": {"nombre": "S&P 500 SPDR Emerald", "primario": "#00A86B", "secundario": "#34D399", "texto_contraste": "#FFFFFF"},
"QQQ": {"nombre": "Invesco Nasdaq Blue", "primario": "#0057B8", "secundario": "#00C8FF", "texto_contraste": "#FFFFFF"},
"IWM": {"nombre": "Russell 2000 Coral", "primario": "#FF6B6B", "secundario": "#FBBF24", "texto_contraste": "#060B12"},
}
def hex_a_rgba(hex_color: str, alpha: float) -> str:
h = hex_color.lstrip("#")
if len(h) != 6:
return f"rgba(0, 200, 255, {alpha})"
r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
return f"rgba({r}, {g}, {b}, {alpha})"
def hsl_a_hex(h: float, s: float, l: float) -> str:
c = (1.0 - abs(2.0 * l - 1.0)) * s
x = c * (1.0 - abs(((h / 60.0) % 2.0) - 1.0))
m = l - c / 2.0
if 0 <= h < 60:
r1, g1, b1 = c, x, 0
elif 60 <= h < 120:
r1, g1, b1 = x, c, 0
elif 120 <= h < 180:
r1, g1, b1 = 0, c, x
elif 180 <= h < 240:
r1, g1, b1 = 0, x, c
elif 240 <= h < 300:
r1, g1, b1 = x, 0, c
else:
r1, g1, b1 = c, 0, x
r, g, b = int((r1 + m) * 255), int((g1 + m) * 255), int((b1 + m) * 255)
return f"#{r:02X}{g:02X}{b:02X}"
def obtener_tema_corporativo(symbol: str) -> dict:
"""Devuelve el color corporativo oficial del ticker o genera una firma cromática única."""
sym = symbol.strip().upper()
if sym in PALETAS_CORPORATIVAS:
tema = dict(PALETAS_CORPORATIVAS[sym])
else:
digest = int(hashlib.md5(sym.encode("utf-8")).hexdigest()[:6], 16)
hue = digest % 360
primario = hsl_a_hex(hue, 0.78, 0.56)
secundario = hsl_a_hex((hue + 32) % 360, 0.82, 0.65)
tema = {
"nombre": f"Firma Corporativa {sym}",
"primario": primario,
"secundario": secundario,
"texto_contraste": "#060B12",
}
tema["rgba_suave"] = hex_a_rgba(tema["primario"], 0.14)
tema["rgba_borde"] = hex_a_rgba(tema["primario"], 0.55)
tema["rgba_glow"] = hex_a_rgba(tema["primario"], 0.28)
return tema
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
f"PERDIENDO A LA BAJA el soporte clave de {soporte_clave:.2f}. ¡Atento a señal PUT!"
)
elif abs(var_pct) >= 2.0:
nivel_alerta = "ALCISTA" if var_pct > 0 else "BAJISTA"
direccion = "IMPULSO ALCISTA" if var_pct > 0 else "CAÍDA FUERTE"
alerta_sesion = (
f"⚡ MOVIMIENTO FUERTE EN VIVO ({symbol}): {direccion} de {var_pct:+.2f}% ({var_usd:+.2f}) "
f"hasta {precio_vivo:.2f} (Ayer:{cierre_prev_real:.2f})."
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
"""Calcula las 13 métricas superiores estilo Interactive Brokers (IBKR)."""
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
cie_vi = round(iv_atm * 1.03, 3)
cambio_vi = round(iv_atm - cie_vi, 3)
ratio_vi_vh = round(iv_atm / max(1.0, vol_hist_30d), 2)
vwap_est = precio_actual
cam_vol_opc = 0.0
try:
v_dia = float(df_diario["Volume"].iloc[-1])
v_prom = float(df_diario["Volume"].tail(20).mean())
if v_prom > 0:
cam_vol_opc = round(((v_dia - v_prom) / v_prom) * 100.0, 3)
if v_dia > 0:
tp = (df_diario["High"].iloc[-1] + df_diario["Low"].iloc[-1] + df_diario["Close"].iloc[-1]) / 3.0
vwap_est = round(float(tp), 4)
except Exception:
pass
return {
"vwap": vwap_est,
"vol_opc": vol_opc_total,
"ultimo_vi": iv_atm,
"vi_vh_ratio": ratio_vi_vh,
"rango_iv_52s": int(round(iv_rank_val)),
"porc_vi_52s": int(round(iv_rank_val)),
"int_pc": int_pc,
"vol_pc": vol_pc,
"cie_vi": cie_vi,
"cambio_vi": cambio_vi,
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
color_corp: str = "#00c8ff",
) -> str:
"""Construye la tabla dual visual estilo Interactive Brokers (CALLS | EJERCICIO | PUTS) con acento corporativo."""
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
border-bottom: 2px solid {color_corp};
}}
th.strike-top-hdr {{
background-color: #070a10;
color: {color_corp};
font-size: 11px;
font-weight: 700;
padding: 8px 6px;
border-bottom: 2px solid {color_corp};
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
height: 2px;
background-color: {color_corp};
width: 100%;
}}
td.spot-badge-cell {{
text-align: center;
background-color: #06090f;
}}
.spot-pill {{
background-color: {color_corp};
color: #ffffff;
text-shadow: 0 1px 2px rgba(0,0,0,0.65);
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
==============================================================================
1. CONFIGURACIÓN DE PÁGINA & DETECCIÓN TEMPRANA DEL TICKER PARA COLOR CORPORATIVO
==============================================================================
st.set_page_config(page_title="OPTIONBOT PRO • Centro Cuantitativo", page_icon="⚡", layout="wide")
if "inteligencia_ia" not in st.session_state:
st.session_state["inteligencia_ia"] = {}
if "contrato_simulador" not in st.session_state:
st.session_state["contrato_simulador"] = {}
for clave_sec in ["GEMINI_API_KEY", "GROQ_API_KEY"]:
if clave_sec in st.secrets and not os.environ.get(clave_sec):
os.environ[clave_sec] = str(st.secrets[clave_sec])
def sincronizar_watchlist_github(lista_tickers: list[str]) -> bool:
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
--- BARRA LATERAL (PRIMERO PARA CAPTURAR EL TICKER Y APLICAR SU COLOR CORPORATIVO) ---
st.sidebar.header("⚙️ Control de Activo")
ticker_raw = st.sidebar.text_input("Buscar Ticker (ej. NU, DIS, TSLA, NVDA, AAPL, MELI):", value="NU", key="input_ticker_principal")
ticker = ticker_raw.strip().upper() if ticker_raw.strip() else "NU"
tema_corp = obtener_tema_corporativo(ticker)
--- INYECCIÓN DE CSS DINÁMICO CON EL COLOR CORPORATIVO DEL TICKER ---
st.markdown(f"""
<style>
:root {{
--corp-primary: {tema_corp['primario']};
--corp-secondary: {tema_corp['secundario']};
--corp-soft: {tema_corp['rgba_suave']};
--corp-border: {tema_corp['rgba_borde']};
--corp-glow: {tema_corp['rgba_glow']};
}}
.stApp {{ background-color: #060b12; color: #b8d0e8; font-family: 'Courier New', monospace; }}
div[data-testid="stMetric"] {{
background-color: #0b1220;
border: 1px solid #162236;
border-top: 3px solid {tema_corp['primario']};
padding: 8px 12px;
border-radius: 6px;
box-shadow: 0 2px 10px {tema_corp['rgba_suave']};
}}
div[data-testid="stMetricLabel"] {{ color: #6c88a6 !important; font-size: 11px !important; }}
div[data-testid="stMetricValue"] {{ color: #e8f4ff !important; font-size: 18px !important; }}
.stTabs [data-baseweb="tab-list"] {{
background-color: #0b1220;
border-bottom: 1px solid #162236;
gap: 6px;
flex-wrap: wrap;
}}
.stTabs [data-baseweb="tab"] {{
color: #8ab8d8;
font-family: 'Courier New', monospace;
padding: 8px 14px;
}}
.stTabs [aria-selected="true"] {{
color: {tema_corp['primario']} !important;
border-bottom: 3px solid {tema_corp['primario']} !important;
background-color: {tema_corp['rgba_suave']} !important;
font-weight: 700 !important;
}}
.corp-banner {{
display: flex;
align-items: center;
gap: 12px;
background: linear-gradient(90deg, {tema_corp['rgba_suave']} 0%, rgba(11,18,32,0.95) 75%);
border: 1px solid {tema_corp['rgba_borde']};
border-left: 6px solid {tema_corp['primario']};
border-radius: 8px;
padding: 8px 14px;
margin-bottom: 10px;
}}
.corp-dot {{
width: 14px;
height: 14px;
border-radius: 50%;
background-color: {tema_corp['primario']};
box-shadow: 0 0 12px {tema_corp['primario']};
flex-shrink: 0;
}}
.corp-pill {{
background-color: {tema_corp['primario']};
color: {tema_corp['texto_contraste']};
font-weight: 800;
font-size: 11px;
padding: 2px 9px;
border-radius: 12px;
letter-spacing: 0.5px;
}}
.ibkr-strip-13 {{
display: grid;
grid-template-columns: repeat(13, 1fr);
gap: 4px;
background-color: #0b0f17;
border: 1px solid {tema_corp['rgba_borde']};
border-top: 2px solid {tema_corp['primario']};
border-radius: 8px;
padding: 8px 10px;
margin-bottom: 10px;
}}
.ibkr-cell {{
text-align: center;
border-right: 1px solid #1a2230;
padding: 2px 3px;
}}
.ibkr-cell:last-child {{ border-right: none; }}
.ibkr-lbl {{ font-size: 10px; color: #7c8da6; white-space: nowrap; }}
.ibkr-val {{ font-size: 12.5px; font-weight: 700; color: #f0f6fc; margin-top: 2px; }}
.ibkr-val.pos {{ color: #00e89a; }}
.ibkr-val.neg {{ color: #ff4d6d; }}
@media (max-width: 1100px) {{
.ibkr-strip-13 {{ grid-template-columns: repeat(4, 1fr); }}
}}
</style>
""", unsafe_allow_html=True)
Indicador visual en sidebar del color corporativo activo
st.sidebar.markdown(
f"""
<div style="display:flex; align-items:center; gap:8px; background:{tema_corp['rgba_suave']};
border:1px solid {tema_corp['rgba_borde']}; padding:6px 10px; border-radius:6px; margin-bottom:8px;">
<span style="width:12px; height:12px; border-radius:50%; background:{tema_corp['primario']};
box-shadow:0 0 8px {tema_corp['primario']}; display:inline-block;"></span>
<span style="font-size:11px; color:#e8f4ff;"><b>{ticker}</b> • {tema_corp['nombre']} ({tema_corp['primario']})</span>
</div>
""",
unsafe_allow_html=True,
)
--- HEADER CON CONTROLES EN TIEMPO REAL ---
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
st.sidebar.caption(f"👁️ Vigilando 24/7: {', '.join(wl_guardada)}")
st.sidebar.divider()
intervalo = st.sidebar.selectbox("Temporalidad:", ["1d", "1h", "15m", "5m"], index=0)
presupuesto_max = st.sidebar.number_input("Presupuesto Máx. Contrato (USD):", min_value=50, max_value=10000, value=300, step=50)
st.sidebar.divider()
st.sidebar.subheader("🛡️ Gestión de Capital")
capital_cuenta = st.sidebar.number_input("Capital de Cuenta (USD):", min_value=500, max_value=1000000, value=5000, step=500)
riesgo_operacion_pct = st.sidebar.slider("Riesgo Máx. por Operación (%):", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
umbral_confianza = st.sidebar.slider("Confianza Mínima IA (%):", min_value=50, max_value=99, value=97)
==============================================================================
2. FUNCIONES AUXILIARES, CACHÉ CON RESPALDO Y MODELO CUANTITATIVO
==============================================================================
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
d1 = (np.log(S / K) + (r + 0.5 * sigma  2) * T) / (sigma * np.sqrt(T))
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
def _enriquecer_info_con_respaldo(activo: yf.Ticker, symbol: str, info_raw: dict, df_diario: pd.DataFrame) -> dict:
"""Completa campos fundamentales faltantes por rate-limit usando fast_info, histórico y balance."""
info = dict(info_raw) if isinstance(info_raw, dict) else {}
try:
fi = activo.fast_info
if fi:
if not info.get("marketCap") and fi.get("market_cap"):
info["marketCap"] = float(fi["market_cap"])
if not info.get("fiftyTwoWeekHigh") and fi.get("year_high"):
info["fiftyTwoWeekHigh"] = float(fi["year_high"])
if not info.get("fiftyTwoWeekLow") and fi.get("year_low"):
info["fiftyTwoWeekLow"] = float(fi["year_low"])
if not info.get("exchange") and fi.get("exchange"):
info["exchange"] = str(fi["exchange"])
except Exception:
pass
if not info.get("fiftyTwoWeekHigh") and not df_diario.empty:
info["fiftyTwoWeekHigh"] = float(df_diario["High"].tail(252).max())
if not info.get("fiftyTwoWeekLow") and not df_diario.empty:
info["fiftyTwoWeekLow"] = float(df_diario["Low"].tail(252).min())
if not info.get("totalRevenue") or not info.get("netIncomeToCommon"):
try:
inc = activo.income_stmt
if inc is not None and not inc.empty:
col0 = inc.columns[0]
for idx_lbl in inc.index:
lbl = str(idx_lbl).lower()
val = inc.loc[idx_lbl, col0]
if pd.notna(val):
if not info.get("totalRevenue") and ("total revenue" in lbl or "operating revenue" in lbl):
info["totalRevenue"] = float(val)
if not info.get("netIncomeToCommon") and "net income" in lbl and "common" not in lbl:
info["netIncomeToCommon"] = float(val)
except Exception:
pass
if not info.get("totalCash") or not info.get("totalDebt"):
try:
bal = activo.balance_sheet
if bal is not None and not bal.empty:
col0 = bal.columns[0]
for idx_lbl in bal.index:
lbl = str(idx_lbl).lower()
val = bal.loc[idx_lbl, col0]
if pd.notna(val):
if not info.get("totalCash") and ("cash and cash equivalents" in lbl or "cash cash equivalents" in lbl):
info["totalCash"] = float(val)
if not info.get("totalDebt") and "total debt" in lbl:
info["totalDebt"] = float(val)
except Exception:
pass
return info
@st.cache_data(ttl=90)
def cargar_datos_y_modelo(symbol, inter):
activo = yf.Ticker(symbol)
df_diario = pd.DataFrame()
for intento in range(2):
df_diario = activo.history(period="2y", interval="1d").dropna(subset=['Close', 'Open', 'High', 'Low'])
if not df_diario.empty and len(df_diario) >= 60:
break
time.sleep(0.6)
if df_diario.empty or len(df_diario) < 60:
return None, None, None, {}, [], []
df_diario['Ret_1d'] = df_diario['Close'].pct_change()
df_diario['EMA_21'] = df_diario['Close'].ewm(span=21, adjust=False).mean()
df_diario['Dist_EMA21'] = (df_diario['Close'] - df_diario['EMA_21']) / df_diario['EMA_21']
delta = df_diario['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
df_diario['RSI'] = 100 - (100 / (1 + (gain / loss)))
df_diario['Vol_20d'] = df_diario['Ret_1d'].rolling(20).std()
df_diario['Vol_Rel'] = df_diario['Volume'] / df_diario['Volume'].rolling(20).mean()
df_diario['Target'] = (df_diario['Close'].shift(-5) / df_diario['Close'] - 1 >= 0.02).astype(int)
features = ['Ret_1d', 'Dist_EMA21', 'RSI', 'Vol_20d', 'Vol_Rel']
df_feat = df_diario[features].replace([np.inf, -np.inf], np.nan).ffill().bfill()
df_clean = df_feat.copy()
df_clean['Target'] = df_diario['Target']
df_clean = df_clean.iloc[:-5].dropna()
corte = int(len(df_clean) * 0.8)
y_train = df_clean['Target'].iloc[:corte]
if len(df_clean) >= 30 and y_train.nunique() > 1:
modelo = CalibratedClassifierCV(RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42), method='isotonic', cv=3)
modelo.fit(df_clean[features].iloc[:corte], y_train)
prob_call = float(modelo.predict_proba(df_feat.iloc[[-1]])[:, 1][0])
else:
prob_call = 0.50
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
info_raw = {}
for _ in range(2):
try:
raw = activo.info
if isinstance(raw, dict) and len(raw) > 2:
info_raw = raw
break
except Exception:
pass
time.sleep(0.5)
info = _enriquecer_info_con_respaldo(activo, symbol, info_raw, df_diario)
noticias_limpias = []
try:
raw_news = activo.news or []
for n in raw_news[:3]:
c = n.get("content", n) if isinstance(n, dict) else {}
titulo = html.escape(str(c.get("title") or f"Actualización de mercado {symbol}"))
resumen = html.escape(str(c.get("summary") or c.get("description") or "Reporte corporativo reciente."))
prov_obj = c.get("provider")
prov = html.escape(str(prov_obj.get("displayName") if isinstance(prov_obj, dict) else "Mercado"))
link_obj = c.get("canonicalUrl") or c.get("clickThroughUrl")
url = link_obj.get("url") if isinstance(link_obj, dict) else f"https://finance.yahoo.com/quote/{symbol}"
noticias_limpias.append({"titulo": titulo, "resumen": resumen[:220], "prov": prov, "url": url})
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
return df_diario, df_velas, prob_call, info, noticias_limpias, insiders_limpios
@st.cache_data(ttl=120)
def obtener_vencimientos_y_cadena_cache(symbol: str, vencimiento: str | None = None):
"""Obtiene vencimientos y cadenas de opciones con reintento automático ante rate-limit de Yahoo Finance."""
for intento in range(3):
try:
activo = yf.Ticker(symbol)
vencs = list(activo.options or [])
if vencs:
v_obj = vencimiento if (vencimiento and vencimiento in vencs) else vencs[0]
chain = activo.option_chain(v_obj)
return vencs, v_obj, chain.calls.copy(), chain.puts.copy()
except Exception:
pass
time.sleep(0.5 * (intento + 1))
return [], None, pd.DataFrame(), pd.DataFrame()
@st.cache_data(ttl=120)
def ejecutar_agente_estructura_cache(symbol: str, df_base: pd.DataFrame) -> dict:
agente = AgenteEstructuraMercado()
return agente.analizar_estructura(symbol, df_base)
PLANTILLA_HTML_REPORTE = '''<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<style>
:root {
--navy: #0B1220; --accent: CORP_PRIMARY; --accent-soft: CORP_SOFT; --light: #F7F7F7;
--card-bg: #FFFFFF; --text-dark: #1A1A1A; --text-muted: #666666;
--green: #00875A; --green-bg: #E3FCEF; --red: #E53E3E; --red-bg: #FFEBE6;
--gray-tag: #718096; --gray-tag-bg: #EDF2F7; --border-color: #E2E8F0;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
background-color: var(--light); color: var(--text-dark); line-height: 1.5; padding-bottom: 40px;
}
.hero { background-color: var(--navy); color: #FFFFFF; border-left: 14px solid var(--accent); padding: 28px 24px; margin-bottom: 20px; }
.hero-container { max-width: 1200px; margin: 0 auto; }
.hero-header { display: flex; align-items: center; gap: 18px; margin-bottom: 18px; }
.logo-box {
width: 82px; height: 82px; background-color: #FFFFFF; border-radius: 14px;
display: flex; align-items: center; justify-content: center; flex-shrink: 0;
padding: 8px; font-weight: 800; color: var(--navy); font-size: 20px;
border: 2px solid var(--accent);
}
.logo-box img { max-width: 100%; max-height: 100%; object-fit: contain; }
.hero-title-row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.hero-title-area h1 { font-family: Georgia, serif; font-size: 32px; font-weight: 700; color: #FFFFFF; }
.ticker-badge {
border: 1.5px solid var(--accent); color: #FFFFFF; padding: 4px 12px;
border-radius: 20px; font-size: 14px; font-weight: 700; background: var(--accent-soft);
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
.highlight { color: var(--navy); font-weight: 700; background: var(--accent-soft); padding: 2px 8px; border-radius: 4px; border-left: 3px solid var(--accent); }
.grid-2x2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.comp-card { background: var(--light); border-left: 6px solid var(--accent); padding: 15px; border-radius: 8px; }
.comp-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; }
.comp-title { font-weight: 700; font-size: 15px; color: var(--navy); }
.comp-rank { background: var(--accent); color: CORP_CONTRAST; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 12px; }
.comp-share { font-size: 13px; color: var(--navy); font-weight: 700; margin-bottom: 5px; }
.comp-desc { font-size: 13px; color: var(--text-muted); }
.fund-top { display: flex; align-items: center; justify-content: space-between; background: var(--accent-soft); border-radius: 10px; padding: 16px; margin-bottom: 16px; border: 1px solid var(--accent); }
.mcap-large .val { font-family: Georgia, serif; font-size: 28px; font-weight: 700; color: var(--navy); display: block; }
.mcap-large .lbl { font-size: 11px; text-transform: uppercase; color: var(--text-muted); font-weight: 600; }
.fund-metrics-summary { display: flex; gap: 20px; }
.metric-item { text-align: right; }
.metric-item .v { font-size: 17px; font-weight: 700; color: var(--navy); }
.metric-item .l { font-size: 11px; color: var(--text-muted); }
.tables-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.fund-table { width: 100%; border-collapse: collapse; border-radius: 8px; overflow: hidden; }
.fund-table th { padding: 10px 12px; text-align: left; font-size: 13px; color: #FFFFFF; }
.fund-table.last th { background: var(--navy); }
.fund-table.next th { background: var(--accent); color: CORP_CONTRAST; }
.fund-table td { padding: 9px 12px; border-bottom: 1px solid var(--border-color); font-size: 13px; }
.tech-grid { display: grid; grid-template-columns: 240px 1fr; gap: 16px; }
.ath-box { background: var(--navy); color: #FFFFFF; border-radius: 10px; padding: 18px; display: flex; flex-direction: column; justify-content: center; text-align: center; border-bottom: 5px solid var(--accent); }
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
.news-tag-res { color: var(--navy); font-weight: 700; }
.news-card h3 { font-family: Georgia, serif; font-size: 14.5px; color: var(--navy); margin-bottom: 7px; line-height: 1.3; }
.news-card p { font-size: 12.5px; color: #4A5568; margin-bottom: 10px; }
.news-link { font-size: 12.5px; font-weight: 700; color: var(--navy); text-decoration: none; }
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
<img src="https://logo.clearbit.com/__DOMINIO__" alt="__SYMBOL__" onerror="this.style.display='none'; this.parentNode.innerText='__SYMBOL__';">
</div>
<div class="hero-title-area">
<div class="hero-title-row">
<h1>NOMBRE_EMPRESA</h1>
<span class="ticker-badge">EXCHANGE: SYMBOL</span>
</div>
<p class="hero-subtitle">Análisis fundamental y técnico en vivo • SECTOR • FECHA_HOY</p>
</div>
</div>
<div class="stat-strip">
<div class="stat-card">
<div class="stat-label">Precio Actual</div>
<div class="stat-value">PRECIO_ACT</div>
<div class="stat-sub positive">Consenso: REC_KEY</div>
</div>
<div class="stat-card">
<div class="stat-label">Market Cap</div>
<div class="stat-value">MCAP</div>
<div class="stat-sub">P/E Forward: FWD_PE</div>
</div>
<div class="stat-card">
<div class="stat-label">Crecimiento Ventas YoY</div>
<div class="stat-value">REV_GROWTH_STR</div>
<div class="stat-sub __REV_GROWTH_CLS__">Ingresos: TOTAL_REV</div>
</div>
<div class="stat-card">
<div class="stat-label">Beneficio Neto / ROE</div>
<div class="stat-value">NET_INCOME</div>
<div class="stat-sub positive">ROE: ROE_STR</div>
</div>
<div class="stat-card">
<div class="stat-label">Distancia a Máx 52s</div>
<div class="stat-value">DIST_ATH</div>
<div class="stat-sub __DIST_CLS__">Máx 52s: HIGH_52</div>
</div>
</div>
</div>
</header>
<main class="container">
<section class="dragsec">
<div class="dragsec-head">
<h2>¿A qué se dedica NOMBRE_EMPRESA?</h2>
<span class="drag-handle">Perfil Corporativo</span>
</div>
<div class="about-card">
<span class="highlight">SECTOR • INDUSTRIA</span> — RESUMEN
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
<div class="comp-share">Margen Neto: PROFIT_MARGIN • Operativo: OP_MARGIN</div>
<p class="comp-desc">Capacidad de conversión de ingresos (TOTAL_REV) en utilidad neta (NET_INCOME) con un retorno sobre el patrimonio (ROE) de ROE_STR.</p>
</div>
<div class="comp-card">
<div class="comp-header">
<span class="comp-title">Solidez de Caja vs Deuda</span>
<span class="comp-rank">Balance</span>
</div>
<div class="comp-share">Caja Total: TOTAL_CASH • Deuda Total: TOTAL_DEBT</div>
<p class="comp-desc">Posición de liquidez disponible para financiar crecimiento orgánico y operaciones globales (PAIS • EMPLEADOS empleados).</p>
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
<span class="lbl">Capitalización de Mercado (SYMBOL)</span>
<span class="val">MCAP USD</span>
</div>
<div class="fund-metrics-summary">
<div class="metric-item"><div class="v">TRAIL_PE</div><div class="l">Trailing P/E</div></div>
<div class="metric-item"><div class="v">FWD_PE</div><div class="l">Forward P/E</div></div>
<div class="metric-item"><div class="v">TARGET_MEAN</div><div class="l">Objetivo Analistas</div></div>
</div>
</div>
<div class="tables-grid">
<table class="fund-table last">
<thead><tr><th colspan="2">Métricas Actuales (TTM)</th></tr></thead>
<tbody>
<tr><td>Ingresos Totales (Revenue)</td><td><b>TOTAL_REV</b></td></tr>
<tr><td>Utilidad Neta (Net Income)</td><td><b>NET_INCOME</b></td></tr>
<tr><td>EPS (Últimos 12 meses)</td><td><b>EPS_TRAIL</b></td></tr>
<tr><td>Retorno sobre Patrimonio (ROE)</td><td><b>ROE_STR</b></td></tr>
</tbody>
</table>
<table class="fund-table next">
<thead><tr><th colspan="2">Consenso y Proyección de Analistas</th></tr></thead>
<tbody>
<tr><td>Recomendación Consenso</td><td><b>REC_KEY</b></td></tr>
<tr><td>EPS Estimado (Forward)</td><td><b>EPS_FWD</b></td></tr>
<tr><td>Precio Objetivo Medio</td><td><b>TARGET_MEAN</b></td></tr>
<tr><td>Rango Objetivos (Mín – Máx)</td><td><b>TARGET_LOW – TARGET_HIGH</b></td></tr>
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
<div class="ath-number">DIST_ATH</div>
<div class="ath-details">
Máximo 52 Semanas: <b>HIGH_52 USD</b>

Cotización Actual: <b>PRECIO_ACT USD</b>

Mínimo 52 Semanas: <b>LOW_52 USD</b>
</div>
</div>
<div class="tech-bullets-card">
<h3>Estructura de Precios (SYMBOL)</h3>
<ul>
<li><b>Rango anual:</b> El activo cotiza entre un soporte anual de <b>LOW_52</b> y una resistencia máxima de <b>HIGH_52</b>.</li>
<li><b>Objetivo institucional:</b> El consenso de analistas proyecta un valor razonable medio de <b>TARGET_MEAN</b> (máximo estimado en <b>TARGET_HIGH</b>).</li>
<li><b>Sincronización multi-pestaña:</b> Puede contrastar estos niveles fundamentales con el gráfico interactivo de TradingView (Pestaña 1), los Agentes IA (Pestaña 2) y el Simulador Payoff (Pestaña 3).</li>
</ul>
</div>
</div>
</section>
<section class="dragsec">
<div class="dragsec-head">
<h2>Últimas noticias (SYMBOL)</h2>
<span class="drag-handle">Noticias</span>
</div>
<div class="news-grid">NEWS_CARDS_HTML</div>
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
<div class="sub">Registros SEC Form 4 • SYMBOL</div>
</div>
INSIDER_HTML
</div>
<div class="flow-card">
<div class="flow-header">
<h3>Resumen de consenso institucional</h3>
<div class="sub">Valoración y cobertura</div>
</div>
<div class="flow-empty">
Calificación actual del consenso: <b>REC_KEY</b>


Precio Objetivo Medio: <b>TARGET_MEAN</b> vs Precio Actual: <b>PRECIO_ACT</b>
</div>
</div>
</div>
</section>
</main>
<footer class="footer">
Informe Fundamental Dinámico generado en tiempo real para NOMBRE_EMPRESA (SYMBOL) • Fuentes: Yahoo Finance & SEC Filings
</footer>
</body>
</html>'''
def construir_informe_html_dinamico(symbol, precio_act, info, noticias, insiders, tema_corp):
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
eps_trail = f"{float(info.get('trailingEps')):.2f}" if isinstance(info.get("trailingEps"), (int, float)) else "N/D"
eps_fwd = f"{float(info.get('forwardEps')):.2f}" if isinstance(info.get("forwardEps"), (int, float)) else "N/D"
target_mean = f"{float(info.get('targetMeanPrice')):.2f}" if isinstance(info.get("targetMeanPrice"), (int, float)) else "N/D"
target_high = f"{float(info.get('targetHighPrice')):.2f}" if isinstance(info.get("targetHighPrice"), (int, float)) else "N/D"
target_low = f"${float(info.get('targetLowPrice')):.2f}" if isinstance(info.get("targetLowPrice"), (int, float)) else "N/D"
rec_key = html.escape(str(info.get("recommendationKey") or "HOLD").upper().replace("_", " "))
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
reemplazos = {
"CORP_PRIMARY": tema_corp["primario"],
"CORP_SOFT": tema_corp["rgba_suave"],
"CORP_CONTRAST": tema_corp["texto_contraste"],
"DOMINIO": dominio,
"SYMBOL": symbol,
"NOMBRE_EMPRESA": nombre_empresa,
"EXCHANGE": exchange,
"SECTOR": sector,
"INDUSTRIA": industria,
"RESUMEN": resumen,
"FECHA_HOY": datetime.now().strftime("%d/%m/%Y"),
"PRECIO_ACT": f"{precio_act:.2f}",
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
"__HIGH_52__": f"{high_52:.2f}",
"LOW_52": f"${low_52:.2f}",
"PROFIT_MARGIN": profit_margin,
"OP_MARGIN": op_margin,
"TOTAL_CASH": total_cash,
"TOTAL_DEBT": total_debt,
"PAIS": pais,
"EMPLEADOS": empleados,
"EPS_TRAIL": eps_trail,
"EPS_FWD": eps_fwd,
"TARGET_MEAN": target_mean,
"TARGET_LOW": target_low,
"TARGET_HIGH": target_high,
"NEWS_CARDS_HTML": news_cards_html,
"INSIDER_HTML": insider_html,
}
resultado = PLANTILLA_HTML_REPORTE
for k, v in reemplazos.items():
resultado = resultado.replace(k, str(v))
return resultado
==============================================================================
3. CONTENEDOR DINÁMICO LIMPIO POR TICKER (EVITA NODOS FANTASMA ENTRE CAMBIOS)
==============================================================================
contenedor_ticker = st.empty()
with contenedor_ticker.container():
with st.spinner(f"Conectando cotización en vivo, estructura SMC y fundamentales de {ticker} ({intervalo})..."):
df_diario, df_velas, prob_call, info_empresa, noticias_empresa, insiders_empresa = cargar_datos_y_modelo(ticker, intervalo)
if df_diario is None or df_velas is None or df_velas.empty:
st.error(f"❌ No se encontraron datos para el ticker '{ticker}'. Verifique que el símbolo exista (ej. AAPL, NU, DIS, SPY).")
st.stop()
nombre_empresa_banner = html.escape(str(info_empresa.get("longName") or info_empresa.get("shortName") or ticker))
sector_banner = html.escape(str(info_empresa.get("sector") or "Activo Cotizado"))
st.markdown(
f"""
<div class="corp-banner">
<span class="corp-dot"></span>
<span class="corp-pill">{ticker}</span>
<span style="font-weight:700; color:#f0f6fc; font-size:14px;">{nombre_empresa_banner}</span>
<span style="color:#8ab8d8; font-size:12px;">• {sector_banner} • Paleta Corporativa: <b>{tema_corp['nombre']}</b></span>
</div>
""",
unsafe_allow_html=True,
)
est_smc = ejecutar_agente_estructura_cache(ticker, df_diario)
prob_put = 1.0 - prob_call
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
m1, m2, m3, m4, m5, m6, m7, m8 = st.columns(8)
m1.metric(
"COTIZACIÓN EN VIVO",
f"{precio_actual:.2f}",
f"{cambio_hoy:+.2f} ({cambio_hoy_pct:+.2f}%) vs ayer",
)
if vivo.get("disponible"):
m2.metric(
"RANGO DEL DÍA",
f"{vivo['min_dia']:.2f} - ${vivo['max_dia']:.2f}",
f"{vivo['estado_sesion']} ({vivo['hora_lectura']})",
)
else:
m2.metric("SESIÓN", "Mercado Regular", f"Cierre ayer: ${cierre_ayer_ref:.2f}")
m3.metric("SOPORTE / RESIST.", f"${est_smc['soporte_clave']} / ${est_smc['resistencia_clave']}")
m4.metric("VOLUMEN HOY", f"{volumen/1e6:.2f}M", f"{est_smc['volumen_relativo']}x prom.")
m5.metric("IA CALL", f"{prob_call100:.1f}%", delta=f"Meta ≥ {umbral_confianza}%")
m6.metric("IA PUT", f"{prob_put100:.1f}%", delta=f"Meta ≥ {umbral_confianza}%")
m7.metric("RSI (14)", f"{rsi_actual:.1f}")
m8.metric("ESTRUCTURA", est_smc["estado_estructura"].split(" ")[0])
if bot_activo and vivo.get("disponible") and vivo.get("alerta_sesion"):
if vivo["nivel_alerta"] == "ALCISTA":
st.warning(vivo["alerta_sesion"])
else:
st.error(vivo["alerta_sesion"])
if bot_activo:
if est_smc["tipo_alerta"] == "ALCISTA":
st.success(f"{est_smc['titular']}\n\n🧠 Agente Estructura SMC: {est_smc['diagnostico_experto']}")
elif est_smc["tipo_alerta"] == "BAJISTA":
st.error(f"{est_smc['titular']}\n\n🧠 Agente Estructura SMC: {est_smc['diagnostico_experto']}")
else:
st.info(f"📐 {est_smc['titular']} | {est_smc['ruptura_nivel']} — {est_smc['diagnostico_experto']}")
# ==========================================================================
# 4. NAVEGACIÓN OPTIMIZADA (5 PESTAÑAS AISLADAS POR TICKER)
# ==========================================================================
t_chart, t_agentes, t_payoff, t_options, t_reporte = st.tabs([
"📊 TradingView & Técnico",
f"🧠 Agentes IA ({ticker})",
"🎯 Payoff & Campana IA",
"📈 Cadena Opciones (CALL / PUT)",
f"🏢 Informe Fundamental ({ticker})",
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
fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['EMA9'], line=dict(color=tema_corp["primario"], width=1.6), name="EMA 9"), row=1, col=1)
fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['EMA21'], line=dict(color='#ffd23f', width=1.4), name="EMA 21"), row=1, col=1)
fig.add_hline(y=est_smc["resistencia_clave"], line_dash="dash", line_color="#ff3d6b", annotation_text=f"Resistencia ${est_smc['resistencia_clave']}", row=1, col=1)
fig.add_hline(y=est_smc["soporte_clave"], line_dash="dash", line_color="#00e89a", annotation_text=f"Soporte ${est_smc['soporte_clave']}", row=1, col=1)
colores_vol = ['#00e89a' if c >= o else '#ff3d6b' for c, o in zip(df_velas['Close'], df_velas['Open'])]
fig.add_trace(go.Bar(x=df_velas.index, y=df_velas['Volume'], marker_color=colores_vol, name="Volumen", opacity=0.65), row=2, col=1)
fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['RSI'], line=dict(color=tema_corp["primario"], width=1.5), name="RSI"), row=3, col=1)
fig.add_hline(y=70, line_dash="dot", line_color="#ff3d6b", row=3, col=1)
fig.add_hline(y=30, line_dash="dot", line_color="#00e89a", row=3, col=1)
colores_macd = ['#00e89a' if v >= 0 else '#ff3d6b' for v in df_velas['Hist']]
fig.add_trace(go.Bar(x=df_velas.index, y=df_velas['Hist'], marker_color=colores_macd, name="Hist MACD"), row=4, col=1)
fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['MACD'], line=dict(color=tema_corp["primario"], width=1.3), name="MACD"), row=4, col=1)
fig.add_trace(go.Scatter(x=df_velas.index, y=df_velas['Signal'], line=dict(color='#ff8c42', width=1.2), name="Señal"), row=4, col=1)
fig.update_layout(
template="plotly_dark", paper_bgcolor="#060b12", plot_bgcolor="#0b1220",
height=640, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10)
)
st.plotly_chart(fig, use_container_width=True, key=f"chart_tec_{ticker}_{intervalo}")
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
f"🔗 Contrato Real Cargado desde Cadena de Opciones: {contrato_cargado['tipo']} ${contrato_cargado['strike']} "
f"| Vencimiento: {contrato_cargado['vencimiento']} ({contrato_cargado['dias']} días) | Prima: ${contrato_cargado['prima']:.2f}"
)
vol_base = max(0.15, min(2.0, contrato_cargado.get("iv", vol_base)))
sesgo_default = 0.0
if intel_ticker:
sesgo_default = float(np.clip(intel_ticker["metricas_probabilidad"].get("retorno_esp_30d", 0.0), -15.0, 15.0))
st.success(f"🧠 Sesgo Histórico IA Sincronizado: Campana ajustada con retorno esperado de análogos ({sesgo_default:+.2f}%).")
else:
st.caption("💡 Ejecute los Agentes IA en la pestaña anterior para desplazar automáticamente la campana con los análogos históricos.")
idx_tipo_default = 0
if contrato_cargado and contrato_cargado["tipo"] == "PUT":
idx_tipo_default = 1
c_p1, c_p2, c_p3, c_p4, c_p5 = st.columns(5)
with c_p1:
tipo_sim = st.radio("Contrato:", ["CALL ▲", "PUT ▼"], index=idx_tipo_default, horizontal=True, key=f"tipo_sim_{ticker}")
es_call = "CALL" in tipo_sim
with c_p2:
paso_strike = 0.5 if precio_actual < 50 else 1.0 if precio_actual < 200 else 5.0
strike_default = contrato_cargado["strike"] if contrato_cargado else round((precio_actual * (1.03 if es_call else 0.97)) / paso_strike) * paso_strike
strike_sim = st.number_input(
"Strike ():",
min_value=max(0.5, round(precio_actual * 0.4, 1)),
max_value=round(precio_actual * 1.8, 1),
value=float(strike_default),
step=paso_strike,
key=f"strike_sim_{ticker}",
)
with c_p3:
prima_default = contrato_cargado["prima"] if contrato_cargado else round(max(0.10, precio_actual * 0.045), 2)
prima_sim = st.number_input("Prima (/acción):", min_value=0.05, max_value=150.0, value=float(prima_default), step=0.05, key=f"prima_sim_{ticker}")
with c_p4:
dias_default = contrato_cargado["dias"] if contrato_cargado else 21
dias_sim = st.slider("Días al vencimiento:", min_value=1, max_value=120, value=int(min(120, max(1, dias_default))), key=f"dias_sim_{ticker}")
with c_p5:
sesgo_sim = st.slider("Sesgo IA (%):", min_value=-15.0, max_value=15.0, value=round(sesgo_default, 1), step=0.5, key=f"sesgo_sim_{ticker}")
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
k1.metric("Punto Equilibrio (Breakeven)", f"{breakeven:.2f}", f"{dist_be_pct:+.1f}% vs actual")
k2.metric("Costo 1 Contrato", f"{costo_contrato_usd:,.2f}", f"Presup: {presupuesto_max}")
k3.metric("Movimiento Esperado (±1σ)", f"±{sigma_dolares:.2f}", f"${max(0.1, media_ia - sigma_dolares):.2f} – ${media_ia + sigma_dolares:.2f}")
k4.metric("Prob. de Ganancia (PoP IA)", f"{pop_ia:.1f}%", f"Vol: {vol_base*100:.1f}%")
k5.metric(
"Tamaño Sugerido (Riesgo)",
f"{pos_riesgo['contratos_sugeridos']} contrato(s)",
f"Inv: {pos_riesgo['inversion_total']:,.0f} (SL 50%: -{pos_riesgo['riesgo_real_usd']:,.0f})",
)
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
x=precios_x, y=densidad_campana, name=f"Campana IA ({ticker})",
mode="lines", fill="tozeroy", fillcolor=tema_corp["rgba_suave"],
line=dict(color=tema_corp["primario"], width=2.2, dash="dot")
),
secondary_y=True
)
fig_payoff.add_trace(
go.Scatter(
x=precios_x, y=pnl_neg, name="Zona Pérdida ()",
mode="lines", fill="tozeroy", fillcolor="rgba(255, 61, 107, 0.22)",
line=dict(color="#ff3d6b", width=3)
),
secondary_y=False
)
fig_payoff.add_trace(
go.Scatter(
x=precios_x, y=pnl_pos, name="Zona Ganancia ()",
mode="lines", fill="tozeroy", fillcolor="rgba(0, 232, 154, 0.25)",
line=dict(color="#00e89a", width=3)
),
secondary_y=False
)
fig_payoff.add_vrect(
x0=max(min_p, media_ia - sigma_dolares), x1=min(max_p, media_ia + sigma_dolares),
fillcolor=tema_corp["rgba_suave"], layer="below", line_width=0,
annotation_text="Zona ±1σ (68%)", annotation_position="top left",
annotation_font=dict(color=tema_corp["primario"], size=11)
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
xaxis=dict(title="Precio de la Acción al Vencimiento (USD)", tickprefix="", gridcolor="#162236"),
legend=dict(orientation="h", y=-0.16)
)
fig_payoff.update_yaxes(title_text="Ganancia / Pérdida Neta (USD)", tickprefix="", gridcolor="#162236", secondary_y=False)
fig_payoff.update_yaxes(showgrid=False, showticklabels=False, range=[0, float(np.max(densidad_campana)) * 1.2], secondary_y=True)
st.plotly_chart(fig_payoff, use_container_width=True, key=f"chart_payoff_{ticker}")
# --- TAB 4: SELECTOR PROBABILÍSTICO TOP 5 + CADENA DUAL VISUAL ESTILO IBKR ---
with t_options:
vencs_raw, venc_inicial, calls_raw, puts_raw = obtener_vencimientos_y_cadena_cache(ticker)
if vencs_raw:
lista_vencs = list(vencs_raw[:12])
etiquetas_venc = []
for v_str in lista_vencs:
dt_v = datetime.strptime(v_str, "%Y-%m-%d")
d_rest = max(1, (dt_v - datetime.now()).days)
etiquetas_venc.append(f"{dt_v.strftime('%b%d'%y')} · {d_rest} Días")
idx_venc_sel = st.radio(
"Vencimientos Disponibles:",
options=range(len(lista_vencs)),
format_func=lambda i: etiquetas_venc[i],
horizontal=True,
key=f"venc_radio_{ticker}",
)
venc_elegido = lista_vencs[idx_venc_sel]
dias_venc = max(1, (datetime.strptime(venc_elegido, "%Y-%m-%d") - datetime.now()).days)
T = dias_venc / 365.0
if venc_elegido == venc_inicial and not calls_raw.empty and not puts_raw.empty:
c_all, p_all = calls_raw, puts_raw
else:
_, _, c_all, p_all = obtener_vencimientos_y_cadena_cache(ticker, venc_elegido)
calls = c_all[(c_all['strike'] >= precio_actual * 0.78) & (c_all['strike'] <= precio_actual * 1.28)].copy() if not c_all.empty else pd.DataFrame()
puts = p_all[(p_all['strike'] >= precio_actual * 0.78) & (p_all['strike'] <= precio_actual * 1.28)].copy() if not p_all.empty else pd.DataFrame()
iv_prom = float(pd.concat([calls['impliedVolatility'], puts['impliedVolatility']]).mean() * 100) if not calls.empty else 35.0
info_iv = calcular_iv_rank(df_diario, iv_prom)
info_earn = obtener_alerta_earnings(yf.Ticker(ticker), venc_elegido)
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
f"🚨 ALERTA DE IV CRUSH: {ticker} reporta resultados el {info_earn['fecha']} "
f"(antes del vencimiento {venc_elegido}). La volatilidad implícita caerá tras el reporte; "
f"considere Debit/Credit Spreads en lugar de compra directa."
)
else:
st.info(f"💡 Estrategia de Volatilidad: {info_iv['consejo']}")
intel_ticker = st.session_state["inteligencia_ia"].get(ticker)
dir_sugerida, prob_comb, df_top5 = seleccionar_top5_contratos(
calls=calls,
puts=puts,
precio_actual=precio_actual,
T=T,
prob_call_rf=prob_call,
inteligencia_ia=intel_ticker,
presupuesto_max=presupuesto_max
)
st.subheader(f"🎯 Top 5 Contratos {dir_sugerida} Recomendados (Presupuesto ≤ ${presupuesto_max} | Confianza Combinada: {prob_comb}%)")
if not df_top5.empty:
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
elegido_txt = st.selectbox("Seleccionar contrato Top 5 para simular su Payoff y Campana IA:", opciones_top, key=f"sel_top5_{ticker}{venc_elegido}")
sel_datos = datos_filas_top[opciones_top.index(elegido_txt)]
with col_sel_c2:
st.write("")
st.write("")
if st.button("🎯 Cargar en Simulador Payoff", use_container_width=True, key=f"btn_cargar_sim{ticker}_{venc_elegido}"):
st.session_state["contrato_simulador"][ticker] = {
"tipo": dir_sugerida,
"strike": sel_datos["strike"],
"prima": sel_datos["prima"],
"vencimiento": venc_elegido,
"dias": dias_venc,
"iv": max(0.15, sel_datos["iv"] / 100.0),
}
st.success(f"✅ Cargado {dir_sugerida} {sel_datos['strike']:.2f}. Abre la pestaña **🎯 Payoff & Campana IA** arriba para verlo.")
else:
st.warning(f"No hay contratos {dir_sugerida} con costo total ≤ **{presupuesto_max} para este vencimiento. Aumente el presupuesto en la barra lateral o elija un vencimiento más cercano.")
st.divider()
st.subheader(f"📋 Cadena de Opciones Dual CALLS / PUTS ({ticker} • {venc_elegido} • {dias_venc} Días)")
ibkr_m = calcular_metricas_ibkr_cadena(calls, puts, df_diario, precio_actual, info_iv["iv_rank"])
vol_opc_str = f"{ibkr_m['vol_opc']/1000:.1f}K" if ibkr_m["vol_opc"] >= 1000 else f"{ibkr_m['vol_opc']}"
c_vi_cls = "pos" if ibkr_m["cambio_vi"] > 0 else "neg" if ibkr_m["cambio_vi"] < 0 else ""
c_vo_cls = "pos" if ibkr_m["cam_vol_opc"] > 0 else "neg" if ibkr_m["cam_vol_opc"] < 0 else ""
st.markdown(f"""
<div class="ibkr-strip-13">
<div class="ibkr-cell"><div class="ibkr-lbl">VWAP</div><div class="ibkr-val">{ibkr_m['vwap']:.4f}</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Vol. opc.</div><div class="ibkr-val">{vol_opc_str}</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Último VI</div><div class="ibkr-val">{ibkr_m['ultimo_vi']}%</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">VI/Vol. hist.</div><div class="ibkr-val">{ibkr_m['vi_vh_ratio']:.2f}</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Rango IV 52S</div><div class="ibkr-val">{ibkr_m['rango_iv_52s']}</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Porc. VI 52S</div><div class="ibkr-val">{ibkr_m['porc_vi_52s']}%</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Int. P/C</div><div class="ibkr-val">{ibkr_m['int_pc']:.2f}</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Vol. P/C</div><div class="ibkr-val">{ibkr_m['vol_pc']:.2f}</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Cie. VI</div><div class="ibkr-val">{ibkr_m['cie_vi']:.3f}%</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Cambio VI</div><div class="ibkr-val {c_vi_cls}">{ibkr_m['cambio_vi']:+.3f}</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Vol. hist.</div><div class="ibkr-val">{ibkr_m['vol_hist']:.3f}%</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Cierre vol. hist.</div><div class="ibkr-val">{ibkr_m['cierre_vol_hist']:.3f}%</div></div>
<div class="ibkr-cell"><div class="ibkr-lbl">Cam. vol. opc.</div><div class="ibkr-val {c_vo_cls}">{ibkr_m['cam_vol_opc']:+.3f}%</div></div>
</div>
""", unsafe_allow_html=True)
merged = pd.merge(calls, puts, on="strike", suffixes=("_call", "_put")).sort_values("strike")
html_ibkr = construir_html_cadena_ibkr(merged, precio_actual, T, ibkr_m["ultimo_vi"], color_corp=tema_corp["primario"])
altura_tabla_ibkr = min(680, max(320, len(merged) * 44 + 85))
components.html(html_ibkr, height=altura_tabla_ibkr, scrolling=True)
filas_oi = []
filas_excel = []
for , r in merged.iterrows():
k_val = float(r["strike"])
gc = calcular_griegas_completas(precio_actual, k_val, T, r['impliedVolatility_call'], "call")
gp = calcular_griegas_completas(precio_actual, k_val, T, r['impliedVolatility_put'], "put")
c_oi = int(r['openInterest_call']) if pd.notna(r['openInterest_call']) else 0
p_oi = int(r['openInterest_put']) if pd.notna(r['openInterest_put']) else 0
filas_oi.append({"STRIKE": k_val, "CALL_OI": c_oi, "PUT_OI": p_oi})
filas_excel.append({
"CALL_VI%": round(float(r['impliedVolatility_call']) * 100, 1),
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
file_name=f"Cadena_Opciones_{ticker}{venc_elegido}.xlsx",
mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
key=f"dl_excel{ticker}_{venc_elegido}",
)
df_oi_calc = pd.DataFrame(filas_oi)
res_oi = calcular_resumen_institucional_cadena(df_oi_calc, precio_actual)
if res_oi:
st.divider()
st.subheader(f"🏛️ Mapa Institucional de Open Interest & Max Pain ({ticker} • {venc_elegido})")
oi1, oi2, oi3, oi4 = st.columns(4)
oi1.metric("MAX PAIN (IMÁN VENC.)", f"{res_oi['max_pain']:.2f}", f"{res_oi['dist_mp_pct']:+.2f}% vs actual")
oi2.metric("MURO CALL (TECHO OI)", f"{res_oi['muro_call_strike']:.2f}", f"{res_oi['muro_call_oi']:,} contratos")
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
annotation_text=f"Actual {precio_actual:.2f}", annotation_position="top"
)
fig_oi.add_vline(
x=res_oi["max_pain"], line_dash="dot", line_color=tema_corp["primario"],
annotation_text=f"Max Pain ${res_oi['max_pain']:.2f}",
annotation_position="top right", annotation_font=dict(color=tema_corp["primario"])
)
fig_oi.update_layout(
barmode="group", template="plotly_dark",
paper_bgcolor="#060b12", plot_bgcolor="#0b1220", height=320,
margin=dict(l=15, r=15, t=35, b=15),
xaxis=dict(title="Strike ($)", tickprefix="", gridcolor="#162236"),
yaxis=dict(title="Contratos Abiertos (Open Interest)", gridcolor="#162236"),
legend=dict(orientation="h", y=-0.22),
)
st.plotly_chart(fig_oi, use_container_width=True, key=f"chart_oi_{ticker}_{venc_elegido}")
else:
st.info(f"El ticker {ticker} no dispone de cadena de opciones listada en Yahoo Finance o está limitado temporalmente.")
# --- TAB 5: INFORME FUNDAMENTAL DINÁMICO ---
with t_reporte:
html_dinamico = construir_informe_html_dinamico(
symbol=ticker,
precio_act=precio_actual,
info=info_empresa,
noticias=noticias_empresa,
insiders=insiders_empresa,
tema_corp=tema_corp,
)
components.html(html_dinamico, height=2200, scrolling=True)
if auto_vivo:
time.sleep(30)
st.rerun()
