import streamlit as st
import pandas as pd
from agente_arqueologo import AgenteArqueologo
from agente_vigia import AgenteVigíaComparador


@st.cache_data(ttl=86400, show_spinner=False)
def obtener_memoria_historica_cacheada(ticker: str, anos: int = 12) -> list[dict]:
    """
    Guarda en caché por 24 horas la excavación histórica del ticker para que las
    consultas posteriores sean instantáneas y ahorren cuota de API.
    """
    arqueologo = AgenteArqueologo()
    df_choques = arqueologo.escanear_choques_historicos(ticker=ticker, anos=anos, top_n=8)
    return arqueologo.enriquecer_eventos_con_ia(ticker=ticker, df_choques=df_choques)


def renderizar_pestana_agentes_ia(ticker_default: str = "NVDA"):
    """
    Renderiza el panel completo del Sistema Multi-Agente dentro de Streamlit.
    """
    st.markdown("## 🧠 Centro de Inteligencia Multi-Agente: Análogos Históricos")
    st.caption(
        "Escanea choques extremos del pasado, los cruza con las noticias y el régimen macro actual "
        "mediante similitud vectorial y proyecta probabilidades empíricas."
    )

    col_inp1, col_inp2, col_btn = st.columns([2, 1, 1.5])
    with col_inp1:
        ticker = st.text_input(
            "Ticker a investigar:",
            value=ticker_default,
            key="ia_ticker_input"
        ).strip().upper()
    with col_inp2:
        anos_historia = st.selectbox(
            "Ventana histórica:",
            options=[5, 10, 12, 15],
            index=2,
            format_func=lambda x: f"{x} años",
            key="ia_anos_select"
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        ejecutar = st.button("🚀 Ejecutar Agentes IA", use_container_width=True, type="primary")

    if not ejecutar:
        st.info(
            "Presione **Ejecutar Agentes IA** para que el *Agente Arqueólogo* excave el historial "
            "de la acción y el *Agente Vigía* lo compare con las noticias de hoy."
        )
        return

    if not ticker:
        st.warning("Por favor ingrese un símbolo válido (ej. NVDA, NU, DIS).")
        return

    try:
        # FASE 1: Agente Arqueólogo
        with st.status(f"🕵️‍♂️ Agente Arqueólogo excavando {anos_historia} años de historia en {ticker}...", expanded=True) as status:
            st.write("Descargando series de precios, S&P 500, VIX y Bonos del Tesoro a 10 años...")
            base_historica = obtener_memoria_historica_cacheada(ticker, anos_historia)
            st.write(f"Se aislaron y vectorizaron **{len(base_historica)} choques estadísticos extremos**.")

            # FASE 2: Agente Vigía + Comparador + Estratega
            st.write("📡 Agente Vigía capturando titulares en vivo y filtrando catalizadores con Groq...")
            vigia = AgenteVigíaComparador()
            resultado = vigia.analizar_y_comparar(ticker, base_historica)
            status.update(label="✅ Análisis Multi-Agente completado con éxito", state="complete", expanded=False)

        macro = resultado["macro"]
        diag = resultado["diagnostico_noticias"]
        probs = resultado["metricas_probabilidad"]
        analogos = resultado["top_analogos"]

        st.divider()

        # BLOQUE 1: Contexto en Vivo (Agente Vigía)
        st.subheader(f"📡 Pulso Actual del Mercado: {ticker}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precio Actual", f"${macro['precio_actual']}", f"{macro['variacion_1d_%']}%")
        m2.metric("Sentimiento Noticias", diag.get("sentimiento_general", "N/A"), f"Impacto: {diag.get('puntaje_impacto', 0)}/10")
        m3.metric("VIX (Miedo)", f"{macro['vix_actual']}", f"SPY: {macro['spy_var_1d_%']}%")
        m4.metric("Bono 10Y (^TNX)", f"{macro['bono_10y_%']}%")

        st.info(f"**Resumen del Agente Vigía:** {diag.get('resumen_ejecutivo', '')}")

        with st.expander("📰 Ver titulares analizados y catalizadores detectados hoy"):
            c_cat, c_rie = st.columns(2)
            with c_cat:
                st.markdown("**Catalizadores Clave:**")
                for c in diag.get("catalizadores_clave", []):
                    st.markdown(f"- {c}")
            with c_rie:
                st.markdown("**Factores de Riesgo Macro:**")
                for r in diag.get("factores_riesgo_macro", []):
                    st.markdown(f"- {r}")
            st.markdown("**Titulares recientes procesados:**")
            for t in resultado["titulares"]:
                st.caption(f"• {t}")

        st.divider()

        # BLOQUE 2: Probabilidades Empíricas basadas en Análogos Históricos
        st.subheader("📊 Proyección Probabilística (Basada en los 4 Análogos Más Cercanos)")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Prob. Subida (5 Días)", f"{probs['prob_subida_5d']}%")
        p2.metric("Prob. Subida (15 Días)", f"{probs['prob_subida_15d']}%", f"Retorno prom: {probs['retorno_esp_15d']}%")
        p3.metric("Prob. Subida (30 Días)", f"{probs['prob_subida_30d']}%", f"Retorno prom: {probs['retorno_esp_30d']}%")
        p4.metric("Similitud Máxima", f"{analogos[0]['similitud_%']}%", f"Ref: {analogos[0]['fecha']}")

        # BLOQUE 3: Veredicto del Agente Estratega
        st.subheader("🎯 Tesis del Agente Estratega (Cruce Histórico vs. Actualidad)")
        st.markdown(resultado["tesis_final"])

        st.divider()

        # BLOQUE 4: Tabla Comparativa de Eventos Históricos Similares
        st.subheader("🏛️ Evidencia Histórica: Eventos Similares Detectados por el Agente Arqueólogo")
        df_tabla = pd.DataFrame(analogos)[[
            "fecha", "similitud_%", "categoria", "retorno_dia_%",
            "post_5d_%", "post_15d_%", "post_30d_%", "vix", "catalizador"
        ]]
        df_tabla.columns = [
            "Fecha", "Similitud %", "Categoría", "Choque Día %",
            "Post 5D %", "Post 15D %", "Post 30D %", "VIX", "Catalizador Histórico"
        ]
        st.dataframe(df_tabla, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Ocurrió un inconveniente durante la ejecución de los agentes: {e}")
        st.caption("Verifique que GEMINI_API_KEY y GROQ_API_KEY estén correctamente guardadas en Streamlit Secrets.")
