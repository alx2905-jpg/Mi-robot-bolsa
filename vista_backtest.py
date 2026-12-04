"""Pestaña de Backtest para Streamlit (se usa desde iPad/móvil: todo corre en la nube, sin terminal)."""
import pandas as pd
import streamlit as st

import backtest as bt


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
