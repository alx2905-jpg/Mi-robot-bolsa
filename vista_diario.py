"""Sección «Diario de operaciones» (dentro de la pestaña Alertas y validación)."""
import pandas as pd
import streamlit as st

import diario


def _token() -> str:
    try:
        return st.secrets.get("GITHUB_TOKEN", "")
    except Exception:
        return ""


def _estado() -> pd.DataFrame:
    if "diario_df" not in st.session_state:
        remoto = diario.cargar_remoto(_token()) if _token() else None
        st.session_state["diario_df"] = remoto if remoto is not None else diario.cargar()
    return st.session_state["diario_df"]


def _persistir(df: pd.DataFrame, mensaje: str) -> None:
    st.session_state["diario_df"] = df
    diario.guardar(df)
    if _token():
        if not diario.guardar_remoto(df, _token(), mensaje):
            st.warning("Se guardó solo en esta sesión: no se pudo escribir en GitHub (revisa GITHUB_TOKEN). Descarga el CSV para no perderlo.")
    else:
        st.info("Sin GITHUB_TOKEN el diario no persiste tras reiniciar la app ni lo ve el radar. Descarga el CSV como respaldo.")


def renderizar_diario(ticker: str, df_diario: pd.DataFrame) -> None:
    st.divider()
    st.subheader("📓 Diario de operaciones")
    st.caption("Registra lo que hiciste y por qué. El radar vigila tus posiciones abiertas y te avisa por WhatsApp si tocan el stop o el objetivo 1. "
               "Con el tiempo compara tus resultados cuando el sistema respaldaba la operación frente a cuando no.")
    df = _estado()
    ag = st.session_state.get("ag_result")
    sugerido = ag["a"] if ag and ag.get("ticker") == ticker and ag["a"].get("ok") else None

    with st.expander("➕ Registrar una operación", expanded=False):
        c1, c2, c3 = st.columns(3)
        tipo = c1.selectbox("Tipo", diario.TIPOS, key="dj_tipo")
        cantidad = c2.number_input("Acciones / contratos", min_value=1.0, value=1.0, step=1.0, key="dj_cant")
        es_op = tipo != "ACCION"
        entrada = c3.number_input("Prima pagada por unidad" if es_op else "Precio de entrada", min_value=0.0, value=0.0, step=0.01, key="dj_ent")
        eb = sugerido["escenario_b"] if sugerido else None
        c4, c5 = st.columns(2)
        stop = c4.number_input("Stop (precio de la ACCIÓN)", min_value=0.0, value=float(eb["stop"]) if eb else 0.0, step=0.01, key="dj_stop")
        tp1 = c5.number_input("Objetivo 1 (precio de la ACCIÓN)", min_value=0.0,
                              value=float(eb["objetivos"][0]) if eb and eb["objetivos"] else 0.0, step=0.01, key="dj_tp")
        veredicto = sugerido["veredicto"] if sugerido else ""
        st.caption(f"Veredicto del analista en pantalla para {ticker}: **{veredicto or 'sin análisis (pulsa Analizar en la pestaña 1)'}**. "
                   "Se guarda para comparar luego. El stop y el objetivo se sugieren del escenario B del analista; edítalos si usaste otros.")
        motivo = st.text_area("¿Por qué entras? (zona, vela, volumen, contexto…)", key="dj_motivo")
        if st.button("Guardar operación", type="primary", key="dj_guardar"):
            try:
                fila = diario.nueva_operacion(ticker, tipo, cantidad, entrada, stop, tp1 or None, motivo, veredicto)
                _persistir(diario.agregar(df, fila), f"Diario: abre {ticker} {tipo}")
                st.success("Operación registrada.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))

    abiertas = df[df["estado"] == "ABIERTA"]
    if len(abiertas):
        st.markdown("**Posiciones abiertas**")
        vista = abiertas[["id", "fecha", "ticker", "tipo", "cantidad", "entrada", "stop", "tp1", "veredicto_sistema", "motivo"]]
        st.dataframe(vista, use_container_width=True, hide_index=True)
        c1, c2, c3 = st.columns([2, 1, 1])
        elegida = c1.selectbox("Cerrar operación", abiertas["id"].tolist(), key="dj_cerrar_id",
                               format_func=lambda i: f"{abiertas.set_index('id').loc[i, 'ticker']} · {abiertas.set_index('id').loc[i, 'fecha']}")
        salida = c2.number_input("Precio de salida (prima en opciones)", min_value=0.0, value=0.0, step=0.01, key="dj_salida")
        notas = c3.text_input("Lección / notas", key="dj_notas")
        b1, b2 = st.columns(2)
        if b1.button("Cerrar con ese precio", key="dj_cerrar") and salida > 0:
            _persistir(diario.cerrar(df, elegida, salida, notas), f"Diario: cierra {elegida}")
            st.rerun()
        if b2.button("Eliminar (error de captura)", key="dj_elim"):
            _persistir(diario.eliminar(df, elegida), f"Diario: elimina {elegida}")
            st.rerun()

    cerradas = df[df["estado"] == "CERRADA"]
    if len(cerradas):
        r = diario.resumen(df)
        t = r["total"]
        a, b, c, d = st.columns(4)
        a.metric("Operaciones cerradas", t["n"])
        b.metric("Ganadoras", f"{t['ganadoras']:.0f}%" if t["ganadoras"] is not None else "—")
        c.metric("R medio", f"{t['r_medio']:+.2f}" if t["r_medio"] is not None else "—")
        d.metric("P&L total", f"${t['pnl_usd']:,.0f}")
        st.dataframe(pd.DataFrame([{"grupo": "Sistema a favor", **r["SI"]}, {"grupo": "Sistema no respaldaba", **r["NO"]}]),
                     use_container_width=True, hide_index=True)
        st.caption("R = resultado dividido por lo que arriesgabas (en opciones, la prima). " +
                   ("" if r["suficiente"] else "Con menos de 20 operaciones cerradas esto es anecdótico: no saques conclusiones todavía."))
        st.dataframe(cerradas[["fecha", "fecha_cierre", "ticker", "tipo", "entrada", "salida", "resultado_usd", "resultado_r",
                               "veredicto_sistema", "motivo", "notas"]], use_container_width=True, hide_index=True)
    if len(df):
        st.download_button("Descargar diario (CSV)", df[diario.COLUMNAS].to_csv(index=False).encode("utf-8"), "diario_operaciones.csv", "text/csv")
    elif not len(abiertas):
        st.info("Aún no hay operaciones. Registra la primera cuando entres en una.")
