import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from agente_arqueologo import AgenteArqueologo
from agente_vigia import AgenteVigíaComparador
import catalizadores


@st.cache_data(ttl=86400, show_spinner=False)
def obtener_memoria_historica_cacheada(ticker: str, anos: int = 12) -> list[dict]:
    """
    Guarda en caché por 24 horas la excavación histórica del ticker para que las
    consultas posteriores sean instantáneas y ahorren cuota de API.
    """
    # Usa además la caché en disco (7 días) del Arqueólogo
    return AgenteArqueologo().obtener_base_historica(ticker, anos, 8)


def dibujar_grafico_trayectorias_analogas(ticker: str, precio_actual: float, analogos: list[dict]) -> go.Figure:
    """
    Proyecta las curvas reales de los 30 días posteriores a cada evento histórico
    normalizadas al precio actual de la acción, más la ruta promedio ponderada.
    """
    fig = go.Figure()
    colores = ["#00c8ff", "#ffd23f", "#ff8c42", "#b388ff"]
    matriz_curvas = []

    for idx, an in enumerate(analogos):
        curva_pct = an.get("curva_30d_%", [])
        if len(curva_pct) < 5:
            continue
        precios_proy = [round(precio_actual * (1 + pct / 100.0), 2) for pct in curva_pct]
        dias_x = list(range(len(precios_proy)))
        matriz_curvas.append(precios_proy[:31])

        fig.add_trace(go.Scatter(
            x=dias_x,
            y=precios_proy,
            mode="lines",
            line=dict(color=colores[idx % len(colores)], width=1.6, dash="dot"),
            name=f"{an['fecha']} (#{an.get('ranking_similitud', idx + 1)} en similitud)"
        ))

    # Calcular la ruta consenso (promedio de los análogos)
    if matriz_curvas:
        min_len = min(len(c) for c in matriz_curvas)
        recortadas = np.array([c[:min_len] for c in matriz_curvas])
        ruta_consenso = np.mean(recortadas, axis=0)
        fig.add_trace(go.Scatter(
            x=list(range(min_len)),
            y=ruta_consenso,
            mode="lines+markers",
            line=dict(color="#00e89a", width=3.5),
            marker=dict(size=4),
            name=f"Promedio de análogos (${ruta_consenso[-1]:.2f} a 30D)"
        ))

    fig.add_hline(
        y=precio_actual,
        line_dash="dash",
        line_color="rgba(255,255,255,0.4)",
        annotation_text=f"Precio Actual: ${precio_actual:.2f}"
    )

    fig.update_layout(
        title=dict(text=f"Trayectorias análogas a 30 días hábiles · {ticker}", x=0.01, xanchor="left"),
        template="plotly_dark",
        paper_bgcolor="#060b12",
        plot_bgcolor="#0b1220",
        xaxis_title="Días hábiles posteriores al evento",
        yaxis_title="Precio Proyectado (USD)",
        height=520,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0, font=dict(size=12))
    )
    return fig


def renderizar_pestana_agentes_ia(ticker_default: str = "NVDA"):
    """
    Renderiza el panel completo del Sistema Multi-Agente dentro de Streamlit y sincroniza
    sus conclusiones con st.session_state para el resto de la app.
    """
    st.markdown("## 📰 Noticias y catalizadores")
    st.caption(
        "Lee los titulares en vivo, detecta catalizadores y los cruza con el gráfico y el calendario. "
        "Los análogos históricos quedan abajo como contexto de muestra pequeña."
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

    if "inteligencia_ia" not in st.session_state:
        st.session_state["inteligencia_ia"] = {}

    if ejecutar:
        if not ticker:
            st.warning("Por favor ingrese un símbolo válido (ej. NVDA, NU, DIS).")
            return
        try:
            with st.status(f"🕵️‍♂️ Agente Arqueólogo excavando {anos_historia} años de historia en {ticker}...", expanded=True) as status:
                st.write("Descargando series históricas, S&P 500, VIX y Bonos del Tesoro a 10 años...")
                base_historica = obtener_memoria_historica_cacheada(ticker, anos_historia)
                st.write(f"Se aislaron y vectorizaron **{len(base_historica)} choques estadísticos extremos**.")

                st.write("📡 Agente Vigía capturando titulares en vivo y filtrando catalizadores con Groq...")
                vigia = AgenteVigíaComparador()
                resultado = vigia.analizar_y_comparar(ticker, base_historica)
                st.session_state["inteligencia_ia"][ticker] = resultado
                status.update(label="✅ Análisis Multi-Agente completado y sincronizado con Monte Carlo", state="complete", expanded=False)
        except Exception as e:
            st.error(f"Ocurrió un inconveniente durante la ejecución de los agentes: {e}")
            st.caption("Verifique que GEMINI_API_KEY y GROQ_API_KEY estén correctamente guardadas en Streamlit Secrets.")
            return

    resultado = st.session_state["inteligencia_ia"].get(ticker)
    if not resultado:
        st.info(
            "Presione **Ejecutar Agentes IA** para que el *Agente Arqueólogo* excave el historial "
            "de la acción, trace las curvas de análogos y sincronice el motor de Monte Carlo."
        )
        return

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
        detalle = resultado.get("noticias_detalle") or []
        if detalle:
            st.markdown(f"**Titulares procesados ({len(detalle)}) por fuente:**")
            por_fuente = {}
            for d in detalle:
                por_fuente.setdefault(d["fuente"], []).append(d)
            for fuente, items in por_fuente.items():
                st.markdown(f"**{fuente}** · {len(items)}")
                for d in items:
                    txt = f"[{d['titulo']}]({d['link']})" if d.get("link") else d["titulo"]
                    st.caption(f"• {txt}" + (f" — {d['fecha']}" if d.get("fecha") else ""))
        else:
            st.markdown("**Titulares recientes procesados:**")
            for t in resultado["titulares"]:
                st.caption(f"• {t}")
        st.caption("Fuentes consultadas: Yahoo Finance, Investing.com (EN/ES), Bloomberg Línea, "
                   "TradingView, NYSE, Reuters, CNBC y Google News. Las que no respondan simplemente no aparecen.")

    calendario = resultado.get("calendario") or []
    with st.expander(f"🗓️ Calendario económico y eventos próximos ({len(calendario)})"):
        if calendario:
            st.dataframe(pd.DataFrame(calendario).rename(columns={
                "fecha": "Fecha", "evento": "Evento", "impacto": "Impacto", "previo": "Previo", "pronostico": "Pronóstico"}),
                use_container_width=True, hide_index=True)
            st.caption("Eventos de EE. UU. de impacto alto o medio en los próximos 10 días y el próximo reporte de resultados. "
                       "El Agente Vigía los cruza con los titulares. Horas en la zona del servidor.")
        else:
            st.info("No se pudo leer el calendario económico (o no hay eventos de impacto alto/medio próximos).")

    st.divider()

    # BLOQUE: catalizadores (reglas) cruzados con el gráfico
    st.subheader(f"⚡ Catalizadores detectados en {ticker}")
    filas = []
    for d in (resultado.get("noticias_detalle") or []):
        c = catalizadores.clasificar_titular(d.get("titulo", ""), d.get("fuente", ""))
        if c["impacto"] >= 5:
            filas.append({"impacto": c["impacto"], "sesgo": {1: "🟢 alcista", -1: "🔴 bajista", 0: "⚪ evento"}[c["signo"]],
                          "titular": d["titulo"], "fuente": d["fuente"], "fecha": d.get("fecha", "")})
    if filas:
        filas.sort(key=lambda f: f["impacto"], reverse=True)
        st.dataframe(pd.DataFrame(filas[:10]), use_container_width=True, hide_index=True)
        top = max(filas, key=lambda f: f["impacto"])
        ag = st.session_state.get("ag_result")
        an = ag["a"] if ag and ag.get("ticker") == ticker and ag["a"].get("ok") else None
        cat = {"ticker": ticker, "signo": 1 if "alcista" in top["sesgo"] else -1 if "bajista" in top["sesgo"] else 0,
               "impacto": top["impacto"], "origen": "reglas", "sentimiento": "ALCISTA" if "alcista" in top["sesgo"] else "BAJISTA" if "bajista" in top["sesgo"] else "NEUTRAL",
               "nuevas": []}
        st.info("**Qué hacer con la noticia más fuerte según el gráfico:** " + catalizadores.lectura_tecnica(cat, an)
                + ("" if an else " (Pulsa «Analizar» en la pestaña 📊 para cruzarla con niveles reales.)"))
        st.caption("Clasificación por palabras clave, no por IA: sirve como filtro de riesgo (no entrar a ciegas ante una noticia fuerte), "
                   "no como señal de compra. El radar registra estos eventos para medir si anticipan movimientos.")
    else:
        st.info("Ningún titular reciente alcanza impacto 5/10 por reglas.")

    st.divider()
    with st.expander("🕰️ Análogos históricos (muestra pequeña, solo contexto)"):
        # BLOQUE 2: Probabilidades Empíricas
        st.subheader("📊 Qué pasó en los análogos más cercanos")
        st.warning(
            f"Solo {probs.get('n_analogos', len(analogos))} eventos: sirve como contexto histórico, "
            "NO como probabilidad real (con 4 casos los porcentajes solo pueden ser 0/25/50/75/100%)."
        )
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Análogos que subieron a 5D", f"{probs['suben_5d']} de {probs['n_analogos']}")
        p2.metric("Análogos que subieron a 15D", f"{probs['suben_15d']} de {probs['n_analogos']}", f"Retorno prom: {probs['retorno_esp_15d']}%")
        p3.metric("Análogos que subieron a 30D", f"{probs['suben_30d']} de {probs['n_analogos']}", f"Retorno prom: {probs['retorno_esp_30d']}%")
        p4.metric("Análogo más cercano", analogos[0]["fecha"], f"coseno {analogos[0]['similitud_cruda']:.2f}")

        # BLOQUE 3: Gráfico de Trayectorias Análogas Superpuestas
        fig_trayectorias = dibujar_grafico_trayectorias_analogas(ticker, macro["precio_actual"], analogos)
        st.plotly_chart(fig_trayectorias, use_container_width=True)

        # BLOQUE 4: Veredicto del Agente Estratega
        st.subheader("🎯 Tesis del Agente Estratega (Cruce Histórico vs. Actualidad)")
        st.markdown(resultado["tesis_final"])

        st.divider()

        # BLOQUE 5: Tabla Comparativa de Eventos Históricos Similares
        st.subheader("🏛️ Evidencia Histórica: Eventos Similares Detectados por el Agente Arqueólogo")
        df_tabla = pd.DataFrame(analogos)[[
            "fecha", "ranking_similitud", "categoria", "retorno_dia_%",
            "post_5d_%", "post_15d_%", "post_30d_%", "vix", "catalizador"
        ]]
        df_tabla.columns = [
            "Fecha", "Rango similitud", "Categoría", "Choque Día %",
            "Post 5D %", "Post 15D %", "Post 30D %", "VIX", "Catalizador Histórico"
        ]
        st.dataframe(df_tabla, use_container_width=True, hide_index=True)
