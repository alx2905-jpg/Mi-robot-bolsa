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
import urllib.request
from vista_agentes_ia import renderizar_pestana_agentes_ia
from selector_opciones import (
    obtener_alerta_earnings,
    calcular_iv_rank,
    seleccionar_top5_contratos,
)
from agente_estructura import AgenteEstructuraMercado, calcular_tamano_posicion


def obtener_cotizacion_tiempo_real(symbol: str, cierre_ayer: float, soporte_clave: float, resistencia_clave: float) -> dict:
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
                f"hasta ${precio_vivo:.2f} (Ayer:${cierre_prev_real:.2f})."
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


# ==============================================================================
# 1. TEMA VISUAL OPTIONBOT PRO (DARK TERMINAL)
# ==============================================================================
st.set_page_config(page_title="OPTIONBOT PRO • Centro Cuantitativo", page_icon="⚡", layout="wide")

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
umbral_confianza = st.sidebar.slider("Confianza Mínima IA (%):", min_value=50, max_value=99, value=97)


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


@st.cache_data(ttl=60)
def cargar_datos_y_modelo(symbol, inter):
    activo = yf.Ticker(symbol)
    df_diario = activo.history(period="2y", interval="1d").dropna(subset=['Close', 'Open', 'High', 'Low'])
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
def ejecutar_agente_estructura_cache(symbol: str, df_base: pd.DataFrame) -> dict:
    agente = AgenteEstructuraMercado()
    return agente.analizar_estructura(symbol, df_base)


PLANTILLA_HTML_REPORTE = '''<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <style>
    :root {
      --navy: #11052C; --accent: #820AD1; --accent-soft: #F3E8FF; --light: #F7F7F7;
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
    }
    .logo-box img { max-width: 100%; max-height: 100%; object-fit: contain; }
    .hero-title-row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
    .hero-title-area h1 { font-family: Georgia, serif; font-size: 32px; font-weight: 700; color: #FFFFFF; }
    .ticker-badge {
      border: 1.5px solid var(--accent); color: var(--accent-soft); padding: 4px 12px;
      border-radius: 20px; font-size: 14px; font-weight: 700; background: rgba(130, 10, 209, 0.2);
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
          <img src="https://logo.clearbit.com/__DOMINIO__" alt="__SYMBOL__" onerror="this.style.display='none'; this.parentNode.innerText='__SYMBOL__';">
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
