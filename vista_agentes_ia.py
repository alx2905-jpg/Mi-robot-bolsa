import os
import json
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from agente_arqueologo import AgenteArqueologo
from agente_vigia import AgenteVigíaComparador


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


def renderizar_pestana_agentes_ia(ticker_default: str = "NU"):
    """
    Renderiza el ecosistema de Agentes IA (Arqueólogo Histórico + Vigía Comparador)
    y guarda la inteligencia generada en st.session_state['inteligencia_ia'] para
    sincronizarla con el Simulador Payoff y el Selector de Opciones.
    """
    st.subheader(f"🧠 Centro de Inteligencia Histórica & Macro ({ticker_default})")
    st.caption(
        "Combina 12 años de choques de volatilidad (Agente Arqueólogo) con noticias y macroeconomía actual "
        "(Agente Vigía) para calcular probabilidades empíricas a 5, 15 y 30 días."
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
        with st.spinner(f"Agente Arqueólogo y Agente Vigía analizando {anos_escaneo} años de historia para {ticker_default}..."):
            try:
                arqueologo = AgenteArqueologo()
                vigia = AgenteVigíaComparador()

                df_choques, datos_completos = arqueologo.escanear_choques_historicos(
                    ticker=ticker_default, anos=anos_escaneo, top_n=top_analogos
                )
                base_historica = arqueologo.enriquecer_eventos_con_ia(
                    ticker=ticker_default, df_choques=df_choques, datos_completos=datos_completos
                )
                resultado = vigia.analizar_y_comparar(ticker_default, base_historica)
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

    macro = res.get("macro", {})
    diag = res.get("diagnostico_noticias", {})
    probs = res.get("metricas_probabilidad", {})
    analogos = res.get("top_analogos", [])

    # KPIs Principales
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

    # Tabla y Gráfico de Análogos Históricos (Conversión segura a float evitando TypeError)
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
