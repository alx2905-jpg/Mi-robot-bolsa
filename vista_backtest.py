"""Pestaña de Backtest para Streamlit (se usa desde iPad/móvil: todo corre en la nube, sin terminal)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import backtest as bt
import interpretacion_backtest as ib


COLOR_VEREDICTO = {"ventaja": "#00e89a", "peor que la base": "#ff4d6d",
                   "no distinguible de azar": "#8aa0bd", "insuficiente (n<30)": "#4a5a70"}


def _layout(fig, titulo, alto):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#060b12", plot_bgcolor="#0b1220",
                      title=titulo, height=alto, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def grafico_barras(res: pd.DataFrame, h: int) -> go.Figure:
    """Retorno medio de cada señal vs. su línea base, con n y veredicto. Una barra por señal."""
    d = res[res["horizonte"] == h].sort_values("ret_medio")
    etiquetas = [f"{g}<br><sup>n={n} · acierto {a*100:.0f}%</sup>" for g, n, a in zip(d["grupo"], d["n"], d["acierto"])]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=etiquetas, x=d["ret_medio"] * 100, orientation="h", name="Retorno medio de la señal",
        marker_color=[COLOR_VEREDICTO.get(v, "#8aa0bd") for v in d["veredicto"]],
        text=[f"{v*100:+.2f}%" for v in d["ret_medio"]], textposition="outside", cliponaxis=False,
        hovertext=d["veredicto"], hoverinfo="text+x",
    ))
    fig.add_trace(go.Scatter(
        y=etiquetas, x=d["ret_base"] * 100, mode="markers", name="Línea base (azar)",
        marker=dict(symbol="diamond", size=11, color="#ffd23f", line=dict(color="#000", width=1)),
    ))
    fig.add_vline(x=0, line_color="#3a5570")
    fig.update_xaxes(title="Retorno por operación (%)", gridcolor="#162236", ticksuffix="%")
    _layout(fig, f"Retorno por señal vs. azar · horizonte {h}d (color = veredicto)", max(360, 62 * len(d) + 150))
    fig.update_layout(margin=dict(l=10, r=70, t=50, b=70))
    return fig


def grafico_mapa(res: pd.DataFrame) -> go.Figure:
    """Mapa señal x horizonte con el exceso sobre la base; las celdas con n<30 se atenúan."""
    z = res.pivot(index="grupo", columns="horizonte", values="exceso") * 100
    n = res.pivot(index="grupo", columns="horizonte", values="n").reindex(index=z.index, columns=z.columns)
    t = res.pivot(index="grupo", columns="horizonte", values="t_vs_base").reindex(index=z.index, columns=z.columns)
    texto = [[("" if np.isnan(z.iat[i, j]) else f"{z.iat[i, j]:+.2f}%\nn={int(n.iat[i, j])}")
              for j in range(z.shape[1])] for i in range(z.shape[0])]
    lim = float(np.nanmax(np.abs(z.values))) or 1.0
    fig = go.Figure(go.Heatmap(
        z=z.values, x=[f"{h}d" for h in z.columns], y=list(z.index), text=texto, texttemplate="%{text}",
        colorscale=[[0, "#ff4d6d"], [0.5, "#0b1220"], [1, "#00e89a"]], zmin=-lim, zmax=lim,
        colorbar=dict(title="Exceso %"),
        customdata=t.values, hovertemplate="%{y} · %{x}<br>exceso %{z:.2f}%<br>t=%{customdata:.2f}<extra></extra>",
    ))
    _layout(fig, "Exceso sobre la línea base (verde = mejor que el azar, rojo = peor)", max(320, 48 * len(z) + 110))
    return fig


def grafico_velas(df: pd.DataFrame, senales: pd.DataFrame, h: int, costo: float,
                  tipos: list, ventana: int) -> go.Figure:
    """Velas del precio con cada señal marcada: triángulo verde = ganó a h días, rojo = perdió, gris = aún sin resultado.
    Panel inferior: retorno acumulado (suma) de seguir esas señales, sin solape."""
    fwd = bt.retornos_adelante(df)[h]
    s = senales[senales["evento"].isin(tipos)].copy() if tipos else senales.iloc[0:0].copy()
    s["ret"] = [d * fwd.iloc[i] - costo if not np.isnan(fwd.iloc[i]) else np.nan
                for i, d in zip(s["i"], s["direccion"])]
    d = df.tail(ventana)
    ini = d.index[0]
    s = s[s["fecha"] >= ini]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Precio",
        increasing_line_color="#00e89a", decreasing_line_color="#ff4d6d",
        increasing_fillcolor="#00e89a", decreasing_fillcolor="#ff4d6d",
    ), row=1, col=1)

    def marcar(mask, color, nombre):
        for dirc, simbolo, col_y, desp in ((1, "triangle-up", "Low", 0.985), (-1, "triangle-down", "High", 1.015)):
            m = s[mask(s) & (s["direccion"] == dirc)]
            if m.empty:
                continue
            y = [df[col_y].iloc[i] * desp for i in m["i"]]
            fig.add_trace(go.Scatter(
                x=m["fecha"], y=y, mode="markers", name=f"{nombre} · {'compra' if dirc == 1 else 'venta'}",
                marker=dict(symbol=simbolo, size=11, color=color, line=dict(color="#000", width=1)),
                text=[f"{e}<br>{'COMPRA' if dirc == 1 else 'VENTA'}<br>resultado {h}d: "
                      + ("pendiente" if np.isnan(r) else f"{r*100:+.2f}%") for e, r in zip(m["evento"], m["ret"])],
                hoverinfo="text+x", legendgroup=nombre,
            ), row=1, col=1)

    marcar(lambda x: x["ret"] > 0, "#00e89a", "Ganó")
    marcar(lambda x: x["ret"] <= 0, "#ff4d6d", "Perdió")
    marcar(lambda x: x["ret"].isna(), "#8aa0bd", "Pendiente")

    # Retorno acumulado de seguir las señales elegidas (sin solape)
    cerradas = s.dropna(subset=["ret"])
    elegidas = bt._sin_solape(list(cerradas["i"]), h)
    c = cerradas[cerradas["i"].isin(elegidas)].sort_values("fecha")
    if not c.empty:
        acum = (c["ret"] * 100).cumsum()
        fig.add_trace(go.Scatter(
            x=c["fecha"], y=acum, mode="lines+markers", name="Retorno acumulado (%)", line=dict(color="#00c8ff", width=2),
            marker=dict(size=5), fill="tozeroy", fillcolor="rgba(0,200,255,0.12)",
        ), row=2, col=1)
    fig.add_hline(y=0, line_color="#3a5570", row=2, col=1)

    fig.update_xaxes(rangeslider_visible=False, gridcolor="#162236", rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(gridcolor="#162236")
    fig.update_yaxes(title_text="Precio", row=1, col=1)
    fig.update_yaxes(title_text="Acum. %", ticksuffix="%", row=2, col=1)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#060b12", plot_bgcolor="#0b1220", height=680,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.08),
                      title=f"Velas con las señales del backtest · resultado a {h} días")
    return fig


@st.cache_data(ttl=3600, show_spinner=False)
def _correr(ticker: str, anos: int, costo_bps: float, con_modelo: bool):
    df = bt.descargar(ticker, anos)
    if len(df) < bt.CALENTAMIENTO + 20:
        return None, None, len(df), None, None
    res = bt.backtest_estructura(df, ticker, costo_bps)
    mod = bt.backtest_modelo(df, costo_bps) if con_modelo else None
    return res, mod, len(df), df, bt.generar_senales(df, ticker)


def renderizar_pestana_backtest(ticker_default: str = "NU"):
    st.markdown("## 🧪 Backtest de señales")
    st.caption("Módulo vista_backtest · versión 4 (diagnóstico + IA)")
    st.caption(
        "Prueba con historia real si las señales (CHoCH, BOS, rupturas, CRT) habrían superado al azar. "
        "Entra a la apertura del día siguiente, descuenta costos y compara con la línea base."
    )

    c1, c2 = st.columns([2, 1])
    ticker = c1.text_input("Ticker:", value=ticker_default, key="bt_ticker").strip().upper()
    anos = c2.selectbox("Años:", [3, 5, 8, 10], index=1, key="bt_anos")
    c3, c4 = st.columns(2)
    costo = c3.number_input("Costo por operación (pb):", 0.0, 100.0, 5.0, 1.0, key="bt_costo")
    con_modelo = c4.toggle("Incluir modelo de probabilidad (más lento)", value=False, key="bt_modelo")

    # El botón solo vale True en el clic; si no se guarda el estado, cualquier otro control
    # (ventana, señales, horizonte) vuelve a ejecutar el script y borra los resultados.
    if st.button("▶️ Ejecutar backtest", type="primary", use_container_width=True, key="bt_run"):
        if not ticker:
            st.warning("Escribe un ticker.")
            return
        st.session_state["bt_params"] = (ticker, anos, costo, con_modelo)

    params = st.session_state.get("bt_params")
    if not params:
        st.info("Pulsa **Ejecutar backtest**. Tarda unos segundos (más con el modelo).")
        return
    ticker, anos, costo, con_modelo = params   # se usan los parámetros con los que se ejecutó
    st.caption(f"Resultados de: {ticker} · {anos} años · costo {costo:g} pb"
               + (" · con modelo" if con_modelo else "") + "  (pulsa Ejecutar para actualizar)")

    with st.spinner(f"Calculando {ticker}…"):
        try:
            res, mod, n, df_px, senales = _correr(ticker, anos, costo, con_modelo)
        except Exception as e:
            st.error(f"No se pudo ejecutar el backtest: {e}")
            return

    if res is None:
        st.warning(f"Historial insuficiente para {ticker} ({n} velas).")
        return
    if res.empty:
        st.info("No hubo señales en el periodo.")
        return

    st.success(f"{ticker}: {n} velas analizadas.")
    h = st.radio("Horizonte (días):", bt.HORIZONTES, index=2, horizontal=True, key="bt_h")
    vista = bt.formatear(res[res["horizonte"] == h]).drop(columns=["h(d)"])
    st.dataframe(vista, use_container_width=True, hide_index=True)

    diag = ib.diagnosticar(res, h, anos)
    st.subheader("🧭 Diagnóstico automático")
    with st.expander("🎯 Metas para dar por válida una señal", expanded=False):
        for meta, expl in ib.METAS:
            st.markdown(f"- **{meta}:** {expl}")
    st.dataframe(diag, use_container_width=True, hide_index=True)
    st.markdown(ib.interpretacion_basica(diag, ticker, h, anos))

    st.subheader("📈 Velas y señales")
    st.caption("▲ verde/▼ rojo = el movimiento que sugería la señal ganó o perdió a los días elegidos; "
               "gris = todavía sin resultado. ▲ es señal de compra y ▼ de venta. Toca un triángulo para ver el detalle.")
    tipos_disp = sorted(senales["evento"].unique()) if senales is not None and not senales.empty else []
    tipos = st.multiselect("Señales a mostrar:", tipos_disp, default=tipos_disp, key="bt_tipos")
    ventana = st.radio("Ventana del gráfico:", [120, 250, 500, len(df_px)], index=1, horizontal=True,
                       format_func=lambda v: "Todo" if v == len(df_px) else f"Últimas {v} velas", key="bt_ventana")
    if senales is not None and not senales.empty:
        st.plotly_chart(grafico_velas(df_px, senales, h, costo / 10_000.0, tipos, ventana), use_container_width=True)
    with st.expander("🗺️ Mapa resumen: señal × horizonte"):
        st.plotly_chart(grafico_mapa(res), use_container_width=True)
        st.caption("Verde = mejor que el azar, rojo = peor. Las celdas con pocos casos (n) no son fiables.")

    ventajas = res[(res["horizonte"] == h) & (res["veredicto"] == "ventaja")]
    if ventajas.empty:
        st.warning("Ninguna señal muestra ventaja demostrable frente al azar en este horizonte.")
    else:
        st.success("Con ventaja: " + ", ".join(ventajas["grupo"]) + ". Confírmalo con otros tickers y más años.")

    if mod is not None:
        st.subheader("Modelo de probabilidad (walk-forward)")
        if mod.get("valido"):
            a, b = st.columns(2)
            a.metric("Acierto del modelo", mod["acierto_clase"], f"base {mod['acierto_base_clase_comun']}", delta_color="off")
            b.metric("Operaciones", mod["operaciones"], mod["veredicto"], delta_color="off")
            st.json(mod, expanded=False)
        else:
            st.warning(mod.get("motivo", "Sin datos suficientes."))

    st.subheader("🧠 Interpretación del agente IA")
    clave_ia = f"{ticker}|{anos}|{costo}|{con_modelo}|{h}"
    if "bt_ia" not in st.session_state:
        st.session_state["bt_ia"] = {}
    if st.button("🧠 Interpretar con IA", use_container_width=True, key="bt_ia_btn"):
        with st.spinner("El agente está analizando los resultados…"):
            try:
                prompt = ib.construir_prompt_ia(res, diag, ticker, h, anos, costo, mod)
                st.session_state["bt_ia"][clave_ia] = ib.interpretar_con_ia(prompt)
            except Exception as e:
                st.session_state["bt_ia"][clave_ia] = (
                    f"⚠️ No se pudo consultar la IA ({type(e).__name__}). Revisa GEMINI_API_KEY / GROQ_API_KEY en Secrets. "
                    "El diagnóstico automático de arriba sigue siendo válido.")
    if clave_ia in st.session_state["bt_ia"]:
        st.markdown(st.session_state["bt_ia"][clave_ia])
        st.caption("La IA solo redacta lo que muestran los números; el estado de cada señal lo deciden las metas.")
    else:
        st.caption("Pulsa el botón para una lectura en lenguaje claro de esta tabla (cambia con el horizonte elegido).")

    st.download_button("📥 Descargar resultados (CSV)", res.to_csv(index=False).encode("utf-8"),
                       file_name=f"backtest_{ticker}.csv", mime="text/csv")
    st.caption("n < 30 = insuficiente; |t| < 2 = indistinguible del azar. Resultados pasados no garantizan futuros. "
               "No es asesoría financiera.")
