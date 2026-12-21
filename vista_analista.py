"""Sección «Analista de gráfico» de la pestaña 1: gráfico anotado + escenarios + veredicto por reglas."""
import pandas as pd
import streamlit as st

import analista_grafico as ag
from vista_alertas import _contexto


def _tarjeta(titulo: str, color: str, lineas: list[str]) -> None:
    cuerpo = "<br>".join(lineas)
    st.markdown(f"<div style='border:1.5px solid {color};border-radius:8px;padding:10px 12px;font-size:0.9rem'>"
                f"<b style='color:{color}'>{titulo}</b><br>{cuerpo}</div>", unsafe_allow_html=True)


def renderizar_analista(ticker: str, df_diario: pd.DataFrame) -> None:
    st.markdown("### 🧠 Analista de gráfico (D1)")
    st.caption("Dibuja el análisis sobre el gráfico con los niveles reales calculados de los datos. "
               "Criterio técnico por reglas: no es una orden ni tiene ventaja estadística demostrada.")
    c1, c2 = st.columns([1, 1])
    usar_ia = c1.toggle("Redactar con IA", value=False, key=f"ag_ia_{ticker}",
                        help="Usa una llamada a Gemini/Groq solo para redactar; los números siempre son de los datos.")
    usar_ctx = c2.toggle("Considerar SPY y VIX", value=True, key=f"ag_ctx_{ticker}")
    if st.button(f"Analizar {ticker} en D1", type="primary", key=f"ag_run_{ticker}"):
        ctx = _contexto() if usar_ctx else None
        a = ag.analizar(df_diario, ctx)
        texto = None
        if a.get("ok"):
            texto = ag.redactar_con_ia(a, ticker) if usar_ia else None
        st.session_state["ag_result"] = {"ticker": ticker, "a": a, "texto": texto}

    r = st.session_state.get("ag_result")
    if not r or r["ticker"] != ticker:
        st.info("Pulsa el botón para generar el análisis.")
        return
    a = r["a"]
    if not a.get("ok"):
        st.warning(a.get("motivo", "No se pudo analizar."))
        return

    st.plotly_chart(ag.construir_figura(df_diario, a, ticker), use_container_width=True)
    ea, eb, ec = a["escenario_a"], a["escenario_b"], a["escenario_c"]
    col1, col2, col3 = st.columns(3)
    with col1:
        if ea:
            obj = " / ".join(str(o) for o in ea["objetivos"]) or "sin objetivo claro"
            _tarjeta("A) Compra por recuperación", "#26d07c",
                     [f"Gatillo: {ea['condicion']}", f"Stop: {ea['stop']}", f"Objetivos: {obj}", f"R:R al 1.º objetivo: {ea['rr'] or 'n/d'}"])
        else:
            _tarjeta("A) Compra por recuperación", "#26d07c", ["Sin gatillo claro por encima del precio."])
    with col2:
        if eb:
            obj = eb["objetivos"][0] if eb["objetivos"] else "sin objetivo claro"
            _tarjeta("B) Compra en soporte", "#4aa3ff",
                     [f"Condición: {eb['condicion']}", f"Entrada ≈ {eb['entrada']} · Stop: {eb['stop']}", f"Objetivo: {obj}", f"R:R: {eb['rr'] or 'n/d'}"])
        else:
            _tarjeta("B) Compra en soporte", "#4aa3ff", ["Sin zona de soporte clara debajo del precio."])
    with col3:
        if ec:
            prox = f"{ec['proxima_zona'][0]}–{ec['proxima_zona'][1]}" if ec["proxima_zona"] else "sin zona clara"
            _tarjeta("C) Ruptura bajista", "#ff5470",
                     [f"Gatillo: {ec['condicion']}", "Si ya tienes posición: salir o reducir", "Si no tienes: no operar", f"Próxima zona: {prox}"])
        else:
            _tarjeta("C) Ruptura bajista", "#ff5470", ["Sin soporte claro que vigilar."])

    st.markdown(f"**Confluencias técnicas · puntaje {a['puntaje']:+d} (convicción {a['conviccion']})**")
    icono = {1: "🟢 alcista", -1: "🔴 bajista", 0: "⚪ neutro"}
    st.dataframe(pd.DataFrame([{"factor": f["factor"], "lectura": icono[f["valor"]], "detalle": f["detalle"]} for f in a["factores"]]),
                 use_container_width=True, hide_index=True)
    zonas = [("Resistencia", z) for z in a["resistencias"]] + [("Soporte", z) for z in a["soportes"]]
    st.caption("Zonas: " + " · ".join(f"{t} {z['bajo']}–{z['alto']} ({z['fuerza']}, {z['toques']} toque(s)"
                                      + (f", {', '.join(z['confluencias'])}" if z.get("confluencias") else "") + ")" for t, z in zonas))
    st.markdown("**Por qué este veredicto**")
    st.markdown("\n".join(f"- {x}" for x in a["razones"]))
    if r["texto"]:
        st.markdown("**Redacción de la IA** (solo usa los datos de arriba)")
        st.write(r["texto"])
    elif usar_ia:
        st.caption("La IA no estuvo disponible; se muestran solo las reglas.")
    st.caption("Los veredictos COMPRAR / VENDER del radar se registran en «Evidencia hacia adelante» para medir si funcionan.")
