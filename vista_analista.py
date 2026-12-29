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

    st.markdown("**Método paso a paso**")
    marca = {True: "✅", False: "❌", None: "➖"}
    st.dataframe(pd.DataFrame([{"paso": c["paso"], "": marca[c["ok"]], "detalle": c["detalle"]} for c in a["checklist"]]),
                 use_container_width=True, hide_index=True)
    extras = []
    if a.get("quiebre"):
        q = a["quiebre"]
        extras.append(f"{q['tipo']} en {q['nivel']} ({'con' if q['con_volumen'] else 'SIN'} volumen)")
    if a.get("retest"):
        extras.append(f"ruptura y retesteo {a['retest']['direccion'].lower()}")
    if a.get("squeeze"):
        extras.append("compresión de volatilidad (squeeze)")
    if a.get("linea_tendencia"):
        extras.append(f"línea de tendencia ({a['linea_tendencia']['tipo']}, solo referencia)")
    rd = a.get("redondos")
    if rd:
        extras.append(f"redondos {rd['abajo']} / {rd['arriba']}")
    for t, k in (("Demanda", "demanda"), ("Oferta", "oferta")):
        if a.get(k):
            extras.append(t + " " + ", ".join(f"{z['bajo']}–{z['alto']}" for z in a[k]))
    if extras:
        st.caption("Elementos detectados: " + " · ".join(extras))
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
    st.caption("Los veredictos COMPRAR / VENDER del radar se registran en «Evidencia hacia adelante» para medir si funcionan. "
               "⚠️ En el backtest histórico (pestaña 🧭 Mi operativa) los veredictos y el puntaje NO superaron al azar: úsalos como lista de chequeo "
               "y plan de riesgo, no como predicción.")


# ----------------------------------------------------------------------- multi-marco
@st.cache_data(ttl=300, show_spinner=False)
def _descargar_cache(ticker: str, marco: str) -> pd.DataFrame:
    import analista_multimarco as mm
    return mm.descargar_marco(ticker, marco)


def renderizar_multimarco(ticker: str, df_diario: pd.DataFrame, capital: float, riesgo_pct: float) -> None:
    import analista_multimarco as mm
    st.markdown("### 🧭 Multi-marco: buscar el momento de entrada (1M · 1S · D1 · 4H · 1H · 15m)")
    st.caption("De arriba hacia abajo: 1S y D1 dan el sesgo (1M puede vetar), 4H busca el setup (zona o retesteo) y 1H/15m la vela de gatillo cerrada. "
               "Los marcos cortos tienen más ruido y costo; no hay evidencia de que den ventaja. Yahoo limita el 15m a los últimos 30 días.")
    elegidos = st.multiselect("Marcos a analizar", list(mm.MARCOS), default=list(mm.MARCOS), key=f"mm_marcos_{ticker}",
                              format_func=lambda m: ag.NOMBRE_MARCO[m])
    if st.button(f"Analizar {ticker} en varios marcos", key=f"mm_run_{ticker}") and elegidos:
        with st.spinner("Descargando y analizando los marcos…"):
            ctx = _contexto()
            res = mm.analizar_marcos(ticker, df_diario, ctx, marcos=elegidos, descargar=_descargar_cache)
        st.session_state["mm_result"] = {"ticker": ticker, "res": res}
    r = st.session_state.get("mm_result")
    if not r or r["ticker"] != ticker:
        st.info("Pulsa el botón para analizar los marcos temporales.")
        return
    res = r["res"]
    sint = mm.sintetizar(res)
    color = "success" if sint["momento"].startswith("ENTRADA") else "warning" if sint["momento"].startswith("VIGILAR") \
        else "error" if sint["momento"].startswith("NO COMPRAR") else "info"
    getattr(st, color)(f"**{sint['momento']}** · sesgo mayor {sint['sesgo'].lower()} · "
                       f"{sint['alineados']} de {sint['total']} marcos alineados con el sesgo")

    filas = []
    for m in mm.MARCOS:
        if m not in res:
            continue
        if "a" in res[m]:
            a = res[m]["a"]
            filas.append({"marco": ag.NOMBRE_MARCO[m], "última vela": a["fecha"], "tendencia": a["tendencia"].lower(),
                          "estructura": a["estructura"].lower(), "puntaje": a["puntaje"], "veredicto": a["veredicto"],
                          "cerca de": "soporte" if a["cerca_soporte"] else "resistencia" if a["cerca_resistencia"] else "—"})
        else:
            filas.append({"marco": ag.NOMBRE_MARCO[m], "última vela": "—", "tendencia": "—", "estructura": "—", "puntaje": None,
                          "veredicto": res[m]["error"], "cerca de": "—"})
    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

    plan = mm.plan_entrada(res, sint, capital, riesgo_pct)
    dias_venc = st.number_input("Días al vencimiento (opciones)", min_value=1, max_value=90, value=7, key=f"mm_dias_{ticker}")
    if plan:
        if plan.get("entrada") is None:
            st.warning(f"No se pudo armar el plan: {plan['motivo']}.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Entrada (último cierre)", f"${plan['entrada']}")
            c2.metric("Stop", f"${plan['stop']}")
            c3.metric("TP1 / TP2", f"${plan['tp1']}" if plan["tp1"] else "sin objetivo", f"R:R {plan['rr']}" if plan["rr"] else None)
            if plan["tp2"]:
                st.caption(f"TP2: ${plan['tp2']}. En TP1 asegura parciales o sube el stop a punto de equilibrio.")
            c4.metric("Tamaño", f"{plan['acciones']} acc", f"riesgo ${plan['riesgo_usd']:,.0f}")
            st.caption(f"Stop bajo el soporte {plan['soporte'][0]}–{plan['soporte'][1]}. "
                       + ("Plan válido (R:R ≥ 2 y tamaño ≥ 1 acción)." if plan["valido"] else f"Plan no válido: {plan['motivo']}."))
    op = mm.evaluar_opciones(res, sint, int(dias_venc), plan if plan and plan.get("entrada") else None)
    with st.expander(f"🎯 Opciones: {op['veredicto']}", expanded=op["veredicto"].endswith("CANDIDATA")):
        marca = {True: "✅", False: "❌", None: "➖"}
        st.dataframe(pd.DataFrame([{"paso": c["paso"], "": marca[c["ok"]], "detalle": c["detalle"]} for c in op["checklist"]]),
                     use_container_width=True, hide_index=True)
        if op.get("alcance"):
            al = op["alcance"]
            st.write(f"Objetivo técnico {al['objetivo']} (a {al['distancia']}). Como guía, el strike no debería quedar más lejos de {al['strike_max']} "
                     f"(heurística: la mitad de la distancia al objetivo) y el punto de equilibrio debe estar antes del objetivo.")
        if op.get("salida"):
            st.write(f"**Salida técnica:** {op['salida']}.  \n**Toma de ganancia:** {op['tp']['regla']}.")
        st.caption("Heurística de gráfico: no considera volatilidad implícita, prima ni liquidez de la cadena. Revísalas antes de operar.")
    st.caption("Es una ayuda para ubicar el momento, no una orden. Confirma siempre con tu propio análisis.")

    disponibles = [m for m in mm.MARCOS if m in res and "a" in res[m]]
    if disponibles:
        pestanas = st.tabs([ag.NOMBRE_MARCO[m] for m in disponibles])
        for tab, m in zip(pestanas, disponibles):
            with tab:
                st.plotly_chart(ag.construir_figura(res[m]["df"], res[m]["a"], ticker, marco=m, plan=plan if plan and plan.get("entrada") and m in ("1h", "15m", "4h") else None), use_container_width=True, key=f"mm_fig_{ticker}_{m}")
                with st.expander("Confluencias de este marco"):
                    st.dataframe(pd.DataFrame([{"factor": f["factor"], "lectura": {1: "🟢 alcista", -1: "🔴 bajista", 0: "⚪ neutro"}[f["valor"]],
                                                "detalle": f["detalle"]} for f in res[m]["a"]["factores"]]), use_container_width=True, hide_index=True)
