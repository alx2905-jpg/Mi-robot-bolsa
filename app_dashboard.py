import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
from datetime import datetime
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
)
from vista_backtest import renderizar_pestana_backtest
from vista_alertas import renderizar_pestana_alertas
from vista_diario import renderizar_diario
from vista_analista import renderizar_analista, renderizar_multimarco
from vista_glosario import renderizar_pestana_glosario
from datos_mercado import (
    cargar_cadena_cacheada,
    listar_vencimientos,
    cargar_datos_y_modelo,
    ejecutar_agente_estructura_cache,
)
from informe_fundamental import construir_informe_html_dinamico
from calculos_opciones import (
    obtener_cotizacion_tiempo_real,
    calcular_metricas_ibkr_cadena,
    construir_html_cadena_ibkr,
    calcular_resumen_institucional_cadena,
    calcular_griegas_completas,
    extraer_valor_numerico_fila,
)
from agente_estructura import calcular_tamano_posicion
from registro import logger


def _verificar_versiones_modulos() -> None:
    """Si un archivo del repo quedó sin actualizar, lo dice con claridad en vez de fallar con un TypeError."""
    import inspect
    import calculos_opciones
    import selector_opciones
    esperado = {
        "selector_opciones.py": ("q" in inspect.signature(selector_opciones.seleccionar_top5_contratos).parameters),
        "calculos_opciones.py": ("div_q" in inspect.signature(calculos_opciones.construir_html_cadena_ibkr).parameters),
    }
    viejos = [n for n, ok in esperado.items() if not ok]
    if viejos:
        st.error("⚠️ Hay archivos desactualizados en el repositorio: **" + ", ".join(viejos) +
                 "**. Súbelos de nuevo (mismo nombre, en la raíz del repo), espera el redespliegue y recarga la app.")
        st.stop()




# ==============================================================================
# 1. TEMA VISUAL OPTIONBOT PRO (DARK TERMINAL)
# ==============================================================================
st.set_page_config(page_title="OPTIONBOT PRO • Centro Cuantitativo", page_icon="⚡", layout="wide")
_verificar_versiones_modulos()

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
except Exception as _e:
    logger.warning("(módulo): %s: %s", type(_e).__name__, _e)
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
st.sidebar.subheader("📐 Parámetros de valoración")
tasa_libre_pct = st.sidebar.number_input("Tasa libre de riesgo (%):", min_value=0.0, max_value=15.0, value=4.5, step=0.1,
    help="Úsala con la tasa de las letras del Tesoro de EE. UU. a plazo similar al vencimiento.")
div_yield_pct = st.sidebar.number_input("Rendimiento por dividendo (%):", min_value=0.0, max_value=15.0, value=0.0, step=0.1,
    help="Anual. Déjalo en 0 si la empresa no paga dividendos (ej. NU). Mejora delta/theta en acciones que sí pagan.")
TASA_R, DIV_Q = tasa_libre_pct / 100.0, div_yield_pct / 100.0
umbral_confianza = st.sidebar.slider("Probabilidad mínima del modelo (%):", min_value=34, max_value=80, value=45,
    help="Con 3 clases (sube/neutro/baja) una probabilidad >50% ya es una señal fuerte; 97% no ocurre.")


# ==============================================================================
# 2. FUNCIONES AUXILIARES Y MODELO CUANTITATIVO
# ==============================================================================
# ==============================================================================
# 3. EJECUCIÓN PRINCIPAL & LECTURA EN TIEMPO REAL
# ==============================================================================
with st.spinner(f"Conectando cotización en vivo, estructura SMC y fundamentales de {ticker} ({intervalo})..."):
    df_diario, df_velas, modelo_ia, info_empresa, noticias_empresa, insiders_empresa = cargar_datos_y_modelo(ticker, intervalo)

if not info_empresa:
    st.sidebar.warning("⚠️ Yahoo no devolvió la ficha de la empresa; el informe fundamental puede salir incompleto.")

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
st.caption("P(SUBE)/P(BAJA) vienen de un modelo estadístico sin ventaja demostrada en los backtests: úsalas solo como contexto. "
           "La guía de entrada, stop y objetivos está en el analista de gráfico (arriba) y en «Alertas y validación».")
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
t_chart, t_agentes, t_opc, t_operativa, t_reporte = st.tabs([
    "📊 Gráfico y análisis",
    "📰 Noticias y catalizadores",
    "📈 Opciones",
    "🧭 Mi operativa",
    f"🏢 Fundamental ({ticker})",
])
with t_opc:
    t_payoff, t_options = st.tabs(["🎯 Payoff", "⛓️ Cadena CALL / PUT"])
with t_operativa:
    t_alertas, t_backtest = st.tabs(["🔔 Alertas, diario y validación", "🧪 Backtest"])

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
    st.divider()
    renderizar_analista(ticker, df_diario)
    st.divider()
    renderizar_multimarco(ticker, df_diario, capital_cuenta, riesgo_operacion_pct)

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

    sesgo_default = 0.0          # campana centrada en el precio: los análogos (n≈4) no justifican desplazarla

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
        modo_dir = st.radio("Dirección de los contratos", ["Según el gráfico (recomendado)", "Según el modelo estadístico", "CALL", "PUT"],
                            horizontal=True, key="modo_dir_opciones",
                            help="El modelo estadístico no mostró ventaja en los backtests; el análisis de gráfico aplica tu metodología top-down.")
        dir_forzada, origen_dir = None, "modelo"
        if modo_dir.startswith("Según el gráfico"):
            origen_dir, dir_forzada = "gráfico", "ESPERAR"
            r_mm, r_ag = st.session_state.get("mm_result"), st.session_state.get("ag_result")
            if r_mm and r_mm.get("ticker") == ticker:
                import analista_multimarco as _mm
                _sint = _mm.sintetizar(r_mm["res"])
                dir_forzada = {"ALCISTA": "CALL", "BAJISTA": "PUT"}.get(_sint["sesgo"], "ESPERAR")
                st.caption(f"Sesgo del análisis multi-marco: **{_sint['sesgo'].lower()}** · {_sint['momento']}")
            elif r_ag and r_ag.get("ticker") == ticker and r_ag["a"].get("ok"):
                dir_forzada = {"COMPRAR": "CALL", "VENDER / REDUCIR": "PUT"}.get(r_ag["a"]["veredicto"], "ESPERAR")
                st.caption(f"Veredicto del analista D1: **{r_ag['a']['veredicto']}**")
            else:
                st.info("Para usar el gráfico como guía, pulsa «Analizar» (D1 o varios marcos) en la pestaña 📊 Gráfico y análisis.")
        elif modo_dir in ("CALL", "PUT"):
            origen_dir, dir_forzada = "manual", modo_dir
        dir_sugerida, prob_comb, df_top5 = seleccionar_top5_contratos(
            calls=calls,
            puts=puts,
            precio_actual=precio_actual,
            T=T,
            prob_sube=prob_call,
            prob_baja=prob_put,
            presupuesto_max=presupuesto_max,
            r=TASA_R,
            q=DIV_Q,
            direccion_forzada=dir_forzada,
        )

        if intel_ticker:
            pa = intel_ticker["metricas_probabilidad"]
            st.caption(
                f"Contexto de los Agentes IA: {intel_ticker['diagnostico_noticias'].get('sentimiento_general')} · "
                f"{pa.get('n_analogos', 0)} análogos históricos (muestra pequeña: no entra en el cálculo del Top 5)."
            )

        if dir_sugerida == "ESPERAR":
            st.subheader("⏸️ Sin dirección clara: ESPERAR")
            st.info("El gráfico no da una dirección operable ahora (o el modelo no ve ventaja). No se fuerza una operación."
                    if origen_dir != "modelo" else
                    f"Sube {prob_call*100:.1f}% vs. baja {prob_put*100:.1f}%: la diferencia es menor al mínimo para sugerir una dirección. No se fuerza una operación.")
            df_top5 = pd.DataFrame()
        elif origen_dir != "modelo":
            st.subheader(f"🎯 Top 5 Contratos {dir_sugerida} (dirección según {origen_dir} | Presupuesto ≤ ${presupuesto_max})")
            st.caption("Prioriza liquidez y delta; confirma el objetivo técnico y el vencimiento en el panel de opciones de la pestaña 📊 (el objetivo debe ser alcanzable antes de vencer).")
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
        html_ibkr = construir_html_cadena_ibkr(merged, precio_actual, T, ibkr_m["ultimo_vi"], TASA_R, DIV_Q)
        altura_tabla_ibkr = min(680, max(320, len(merged) * 44 + 85))
        components.html(html_ibkr, height=altura_tabla_ibkr, scrolling=True)

        # Preparar Excel y gráfico de Open Interest / Max Pain
        filas_oi = []
        filas_excel = []
        for _, r in merged.iterrows():
            k_val = float(r["strike"])
            gc = calcular_griegas_completas(precio_actual, k_val, T, r['impliedVolatility_call'], "call", TASA_R, DIV_Q)
            gp = calcular_griegas_completas(precio_actual, k_val, T, r['impliedVolatility_put'], "put", TASA_R, DIV_Q)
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
        st.info(f"No se obtuvo cadena de opciones para **{ticker}**: el activo puede no tener opciones listadas "
                "o Yahoo Finance no respondió (revisa Manage app → Logs).")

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

# --- TAB 7: ALERTAS Y VALIDACIÓN ---
with t_alertas:
    renderizar_pestana_alertas(ticker, df_diario, est_smc, capital_cuenta, riesgo_operacion_pct)
    renderizar_diario(ticker, df_diario)

# --- GLOSARIO (desplegable al final) ---
with st.expander("📖 Glosario"):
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
