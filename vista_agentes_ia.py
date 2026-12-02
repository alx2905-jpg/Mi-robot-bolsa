import os
import json
import urllib.request
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

try:
    from agente_arqueologo import AgenteArqueologo
    from agente_vigia import AgenteVigíaComparador
    AGENTES_EXTERNOS_DISPONIBLES = True
except ImportError:
    AGENTES_EXTERNOS_DISPONIBLES = False


def _to_float(val, default: float = 0.0) -> float:
    """Convierte de forma segura cualquier cadena, porcentaje o número a float."""
    if val is None:
        return default
    if isinstance(val, (int, float, np.number)):
        return float(val) if not np.isnan(val) else default
    txt = str(val).replace("%", "").replace("$", "").replace(",", "").strip()
    try:
        return float(txt)
    except Exception:
        return default


def _ejecutar_analisis_autonomo(ticker: str, anos: int = 12, top_n: int = 8) -> dict:
    """
    Motor de respaldo autónomo de 12 años: escanea choques históricos de volatilidad,
    calcula similitud con el contexto actual y evalúa noticias recientes.
    """
    tk = yf.Ticker(ticker)
    df = tk.history(period=f"{anos}y", interval="1d").dropna(subset=["Close", "Open", "High", "Low", "Volume"])
    if df.empty or len(df) < 60:
        raise ValueError(f"No hay suficiente historial para analizar {ticker}.")

    df["Ret_1d"] = df["Close"].pct_change() * 100.0
    df["Ret_5d_antes"] = df["Close"].pct_change(5) * 100.0
    df["Vol_20d"] = df["Ret_1d"].rolling(20).std()
    df["Vol_Rel"] = df["Volume"] / df["Volume"].rolling(20).mean()

    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / loss)))

    df["Fwd_5d"] = (df["Close"].shift(-5) / df["Close"] - 1.0) * 100.0
    df["Fwd_15d"] = (df["Close"].shift(-15) / df["Close"] - 1.0) * 100.0
    df["Fwd_30d"] = (df["Close"].shift(-30) / df["Close"] - 1.0) * 100.0

    # Estado actual
    act = df.iloc[-1]
    rsi_act = _to_float(act["RSI"], 50.0)
    ret5_act = _to_float(act["Ret_5d_antes"], 0.0)
    vol_act = _to_float(act["Vol_20d"], 2.0)

    # Historial válido (excluyendo últimos 35 días para tener retornos futuros completos)
    hist = df.iloc[30:-35].dropna(subset=["RSI", "Ret_5d_antes", "Vol_20d", "Fwd_5d", "Fwd_15d", "Fwd_30d"]).copy()

    # Calcular distancia euclidiana normalizada para encontrar análogos
    d_rsi = (hist["RSI"] - rsi_act) / 25.0
    d_ret = (hist["Ret_5d_antes"] - ret5_act) / max(1.5, hist["Ret_5d_antes"].std())
    d_vol = (hist["Vol_20d"] - vol_act) / max(0.5, hist["Vol_20d"].std())
    dist = np.sqrt(d_rsi**2 + d_ret**2 + d_vol**2)
    hist["Similitud"] = np.clip(100.0 * np.exp(-0.35 * dist), 40.0, 99.5)

    # Seleccionar eventos espaciados al menos 20 días hábiles entre sí
    candidatos = hist.sort_values("Similitud", ascending=False)
    seleccionados = []
    fechas_usadas = []

    for idx_dt, row in candidatos.iterrows():
        if any(abs((idx_dt - f).days) < 25 for f in fechas_usadas):
            continue
        fechas_usadas.append(idx_dt)
        r1 = _to_float(row["Ret_1d"], 0.0)
        cat = (
            f"Choque diario {r1:+.1f}% | RSI {row['RSI']:.0f} | "
            f"Impulso previo 5D: {row['Ret_5d_antes']:+.1f}%"
        )
        seleccionados.append({
            "fecha": str(idx_dt)[:10],
            "similitud_%": round(float(row["Similitud"]), 1),
            "retorno_5d_%": round(float(row["Fwd_5d"]), 2),
            "retorno_15d_%": round(float(row["Fwd_15d"]), 2),
            "retorno_30d_%": round(float(row["Fwd_30d"]), 2),
            "catalizador": cat,
        })
        if len(seleccionados) >= top_n:
            break

    df_sel = pd.DataFrame(seleccionados)
    prob_5d = float((df_sel["retorno_5d_%"] > 0).mean() * 100.0) if not df_sel.empty else 50.0
    prob_15d = float((df_sel["retorno_15d_%"] > 0).mean() * 100.0) if not df_sel.empty else 50.0
    prob_30d = float((df_sel["retorno_30d_%"] > 0).mean() * 100.0) if not df_sel.empty else 50.0

    esp_5d = float(df_sel["retorno_5d_%"].mean()) if not df_sel.empty else 0.0
    esp_15d = float(df_sel["retorno_15d_%"].mean()) if not df_sel.empty else 0.0
    esp_30d = float(df_sel["retorno_30d_%"].mean()) if not df_sel.empty else 0.0

    # Lectura de titulares recientes
    titulares = []
    try:
        for n in (tk.news or [])[:4]:
            c = n.get("content", n) if isinstance(n, dict) else {}
            if c.get("title"):
                titulares.append(str(c["title"]))
    except Exception:
        pass

    sentimiento = "ALCISTA" if esp_15d > 1.5 else "BAJISTA" if esp_15d < -1.5 else "NEUTRAL"
    resumen_ej = (
        f"Contexto actual de {ticker}: RSI en {rsi_act:.1f} y variación de 5 días de {ret5_act:+.2f}%. "
        + (f"Titular reciente: '{titulares[0]}'." if titulares else "Sin catalizadores extraordinarios en titulares.")
    )

    veredicto = (
        f"En los {len(seleccionados)} episodios históricos más parecidos de los últimos {anos} años, "
        f"{ticker} subió el {prob_15d:.1f}% de las veces a 15 días (retorno promedio {esp_15d:+.2f}%) "
        f"y el {prob_30d:.1f}% a 30 días (retorno promedio {esp_30d:+.2f}%)."
    )

    return {
        "macro": {
            "precio_actual": round(float(act["Close"]), 2),
            "variacion_1d_%": round(_to_float(act["Ret_1d"], 0.0), 2),
        },
        "diagnostico_noticias": {
            "sentimiento_general": sentimiento,
            "puntaje_impacto": round(min(9.5, max(3.5, 5.0 + abs(esp_15d) * 0.4)), 1),
            "resumen_ejecutivo": resumen_ej,
        },
        "metricas_probabilidad": {
            "prob_subida_5d": round(prob_5d, 1),
            "prob_subida_15d": round(prob_15d, 1),
            "prob_subida_30d": round(prob_30d, 1),
            "retorno_esp_5d": round(esp_5d, 2),
            "retorno_esp_15d": round(esp_15d, 2),
            "retorno_esp_30d": round(esp_30d, 2),
        },
        "top_analogos": seleccionados,
        "veredicto_vigia": veredicto,
    }


def renderizar_pestana_agentes_ia(ticker_default: str = "NU"):
    """
    Renderiza el ecosistema de Agentes IA (Arqueólogo Histórico + Vigía Comparador)
    y guarda la inteligencia generada en st.session_state['inteligencia_ia'] para
    sincronizarla con el Simulador Payoff y el Selector de Opciones.
    """
    st.subheader(f"🧠 Centro de Inteligencia Histórica & Macro ({ticker_default})")
    st.caption(
        "Combina 12 años de choques de volatilidad con el contexto técnico y noticias actuales "
        "para calcular probabilidades empíricas a 5, 15 y 30 días."
    )

    col_cfg1, col_cfg2, col_cfg3 = st.columns([1.2, 1.2, 1.6])
    with col_cfg1:
        anos_escaneo = st.selectbox("Profundidad Histórica:", [12, 10, 8, 5], index=0, key=f"anos_ia_{ticker_default}")
    with col_cfg2:
        top_analogos = st.selectbox("Análogos a Comparar:", [8, 6, 5], index=0, key=f"top_ia_{ticker_default}")
    with col_cfg3:
        st.write("")
        ejecutar = st.button(
            f"🚀 Ejecutar Análisis de Agentes IA para {ticker_default}",
            use_container_width=True,
            key=f"btn_ejecutar_ia_{ticker_default}",
        )

    if "inteligencia_ia" not in st.session_state:
        st.session_state["inteligencia_ia"] = {}

    if ejecutar:
        with st.spinner(f"Agentes IA analizando {anos_escaneo} años de historia para {ticker_default}..."):
            try:
                if AGENTES_EXTERNOS_DISPONIBLES:
                    arqueologo = AgenteArqueologo()
                    vigia = AgenteVigíaComparador()
                    df_choques, datos_completos = arqueologo.escanear_choques_historicos(
                        ticker=ticker_default, anos=anos_escaneo, top_n=top_analogos
                    )
                    base_historica = arqueologo.enriquecer_eventos_con_ia(
                        ticker=ticker_default, df_choques=df_choques, datos_completos=datos_completos
                    )
                    resultado = vigia.analizar_y_comparar(ticker_default, base_historica)
                else:
                    resultado = _ejecutar_analisis_autonomo(
                        ticker=ticker_default, anos=anos_escaneo, top_n=top_analogos
                    )
                st.session_state["inteligencia_ia"][ticker_default] = resultado
            except Exception as e:
                st.error(f"Error ejecutando los Agentes IA para {ticker_default}: {e}")
                return

    res = st.session_state["inteligencia_ia"].get(ticker_default)
    if not res:
        st.info(
            f"Haz clic en **🚀 Ejecutar Análisis de Agentes IA para {ticker_default}** para buscar "
            f"los episodios históricos más parecidos al momento actual y calcular el sesgo estadístico."
        )
        return

    diag = res.get("diagnostico_noticias", {})
    probs = res.get("metricas_probabilidad", {})
    analogos = res.get("top_analogos", [])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Sentimiento Noticias",
        str(diag.get("sentimiento_general", "NEUTRAL")),
        f"Impacto: {_to_float(diag.get('puntaje_impacto'), 5.0):.1f}/10",
    )
    k2.metric(
        "Prob. Subida 5 Días",
        f"{_to_float(probs.get('prob_subida_5d'), 50.0):.1f}%",
        f"Ret. Esp: {_to_float(probs.get('retorno_esp_5d'), 0.0):+.2f}%",
    )
    k3.metric(
        "Prob. Subida 15 Días",
        f"{_to_float(probs.get('prob_subida_15d'), 50.0):.1f}%",
        f"Ret. Esp: {_to_float(probs.get('retorno_esp_15d'), 0.0):+.2f}%",
    )
    k4.metric(
        "Prob. Subida 30 Días",
        f"{_to_float(probs.get('prob_subida_30d'), 50.0):.1f}%",
        f"Ret. Esp: {_to_float(probs.get('retorno_esp_30d'), 0.0):+.2f}%",
    )

    if diag.get("resumen_ejecutivo"):
        st.info(f"📰 **Diagnóstico Catalizador Actual ({ticker_default}):** {diag['resumen_ejecutivo']}")

    if res.get("veredicto_vigia"):
        st.success(f"⚖️ **Veredicto Agente Vigía:** {res['veredicto_vigia']}")

    if analogos:
        st.subheader(f"🕰️ Top {len(analogos)} Episodios Históricos Más Parecidos ({ticker_default})")
        filas_tabla = []
        fechas_graf = []
        ret_5d_graf = []
        ret_15d_graf = []
        ret_30d_graf = []

        for idx, a in enumerate(analogos, start=1):
            fecha_str = str(a.get("fecha", f"Evento #{idx}"))
            sim_val = _to_float(a.get("similitud_%"), 0.0)
            r5 = _to_float(a.get("retorno_5d_%") if "retorno_5d_%" in a else a.get("ret_5d"), 0.0)
            r15 = _to_float(a.get("retorno_15d_%") if "retorno_15d_%" in a else a.get("ret_15d"), 0.0)
            r30 = _to_float(a.get("retorno_30d_%") if "retorno_30d_%" in a else a.get("ret_30d"), 0.0)
            catalizador = str(a.get("catalizador") or a.get("contexto") or "Choque de volatilidad histórico")

            filas_tabla.append({
                "Rank": f"#{idx}",
                "Fecha": fecha_str,
                "Similitud": f"{sim_val:.1f}%",
                "Retorno +5D": f"{r5:+.2f}%",
                "Retorno +15D": f"{r15:+.2f}%",
                "Retorno +30D": f"{r30:+.2f}%",
                "Contexto / Catalizador": catalizador,
            })
            fechas_graf.append(fecha_str)
            ret_5d_graf.append(r5)
            ret_15d_graf.append(r15)
            ret_30d_graf.append(r30)

        st.dataframe(pd.DataFrame(filas_tabla), use_container_width=True, hide_index=True)

        fig_ana = go.Figure()
        fig_ana.add_trace(go.Bar(x=fechas_graf, y=ret_5d_graf, name="Retorno +5 Días (%)", marker_color="#38BDF8"))
        fig_ana.add_trace(go.Bar(x=fechas_graf, y=ret_15d_graf, name="Retorno +15 Días (%)", marker_color="#A855F7"))
        fig_ana.add_trace(go.Bar(x=fechas_graf, y=ret_30d_graf, name="Retorno +30 Días (%)", marker_color="#00E89A"))
        fig_ana.add_hline(y=0, line_color="#64748B", line_width=1)
        fig_ana.update_layout(
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#060b12",
            plot_bgcolor="#0b1220",
            height=340,
            margin=dict(l=15, r=15, t=30, b=15),
            yaxis=dict(title="Retorno Posterior (%)", ticksuffix="%", gridcolor="#162236"),
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_ana, use_container_width=True, key=f"chart_analogos_{ticker_default}")
