"""Pestaña de Backtest para Streamlit (se usa desde iPad/móvil: todo corre en la nube, sin terminal)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt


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


@st.cache_data(ttl=3600, show_spinner=False)
def _correr(ticker: str, anos: int, costo_bps: float, con_modelo: bool):
    df = bt.descargar(ticker, anos)
    if len(df) < bt.CALENTAMIENTO + 20:
        return None, None, len(df)
    res = bt.backtest_estructura(df, ticker, costo_bps)
    mod = bt.backtest_modelo(df, costo_bps) if con_modelo else None
    return res, mod, len(df)


def renderizar_pestana_backtest(ticker_default: str = "NU"):
    st.markdown("## 🧪 Backtest de señales")
    st.caption("Módulo vista_backtest · versión 2 (con gráficos)")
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

    if not st.button("▶️ Ejecutar backtest", type="primary", use_container_width=True, key="bt_run"):
        st.info("Pulsa **Ejecutar backtest**. Tarda unos segundos (más con el modelo).")
        return
    if not ticker:
        st.warning("Escribe un ticker.")
        return

    with st.spinner(f"Calculando {ticker}…"):
        try:
            res, mod, n = _correr(ticker, anos, costo, con_modelo)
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

    st.plotly_chart(grafico_barras(res, h), use_container_width=True)
    st.plotly_chart(grafico_mapa(res), use_container_width=True)
    st.caption("Barras grises o apagadas = sin evidencia (n<30 o |t|<2). Solo las verdes superan al azar con respaldo estadístico.")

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

    st.download_button("📥 Descargar resultados (CSV)", res.to_csv(index=False).encode("utf-8"),
                       file_name=f"backtest_{ticker}.csv", mime="text/csv")
    st.caption("n < 30 = insuficiente; |t| < 2 = indistinguible del azar. Resultados pasados no garantizan futuros. "
               "No es asesoría financiera.")
