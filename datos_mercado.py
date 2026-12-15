"""Carga de datos de mercado y modelo para el tablero (con caché de Streamlit).

Extraído de app_dashboard.py sin cambios de lógica.
"""
import html

import pandas as pd
import streamlit as st
import yfinance as yf

from agente_estructura import AgenteEstructuraMercado
from calculos_opciones import fmt_num
from indicadores import rsi_wilder
from modelo_probabilidad import entrenar_y_predecir
from registro import logger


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
    except Exception as _e:
        logger.warning("listar_vencimientos: %s: %s", type(_e).__name__, _e)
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

    df_velas['RSI'] = rsi_wilder(df_velas['Close'])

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
    except Exception as _e:
        logger.warning("cargar_datos_y_modelo: %s: %s", type(_e).__name__, _e)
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
    except Exception as _e:
        logger.warning("cargar_datos_y_modelo: %s: %s", type(_e).__name__, _e)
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
    except Exception as _e:
        logger.warning("cargar_datos_y_modelo: %s: %s", type(_e).__name__, _e)
        insiders_limpios = []

    return df_diario, df_velas, modelo, info, noticias_limpias, insiders_limpios


@st.cache_data(ttl=120, show_spinner=False)
def ejecutar_agente_estructura_cache(symbol: str, clave_ultima_fecha: str, _df_base: pd.DataFrame) -> dict:
    """Clave = ticker + fecha de la última vela (no se hashea el DataFrame completo). Solo velas cerradas."""
    agente = AgenteEstructuraMercado()
    return agente.analizar_estructura(symbol, _df_base, usar_ia=False, solo_velas_cerradas=True)
