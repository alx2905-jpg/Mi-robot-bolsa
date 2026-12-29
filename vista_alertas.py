"""Pestaña «Alertas y validación»: plan de la acción actual + evidencia acumulada de las alertas del radar."""
import pandas as pd
import streamlit as st

import alertas
import registro_validacion as rv

COLOR_VEREDICTO = {"ventaja": "success", "peor que la base": "error",
                   "no distinguible de azar": "info", "insuficiente (n<30)": "warning"}


def _mostrar_veredicto(res: dict) -> None:
    v = res["veredicto"]
    texto = (f"**Veredicto: {v}** · n={res['n']} · acierto {res['acierto']*100:.0f}% · retorno medio {res['ret_medio']:+.2f}% "
             f"· base {res['base']:+.2f}% · exceso {res['exceso']:+.2f}% (t={res['t']:.2f})"
             if res["n"] else "**Veredicto: insuficiente (n<30)** · aún no hay alertas cerradas.")
    getattr(st, COLOR_VEREDICTO.get(v, "info"))(texto)


def renderizar_pestana_alertas(ticker: str, df_diario: pd.DataFrame, est_smc: dict, capital: float, riesgo_pct: float):
    st.subheader(f"Plan de operación — {ticker}")
    cand = alertas.evento_candidato(est_smc)
    if cand is None:
        st.info("Ahora mismo no hay un evento estructural con dirección (CHoCH, BOS, barrido CRT o ruptura). "
                "Sin evento no hay plan: esperar también es una decisión.")
    else:
        plan = alertas.plan_operacion(df_diario, cand["direccion"], est_smc["soporte_clave"], est_smc["resistencia_clave"],
                                      capital, riesgo_pct)
        st.markdown(f"**{cand['evento']}** · dirección **{cand['direccion']}**" + (" · confluencia SMC+CRT" if cand["confluencia"] else ""))
        if plan["stop"] is None:
            st.warning(f"No se pudo calcular el plan: {plan['motivo']}.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Entrada (último cierre)", f"${plan['entrada']}")
            c2.metric("Stop", f"${plan['stop']}")
            c3.metric("Objetivo", f"${plan['objetivo']}", f"R:R {plan['rr']}")
            c4.metric("Tamaño", f"{plan['acciones']} acc", f"riesgo ${plan['riesgo_usd']:,.0f}")
            st.caption(f"Objetivo: {plan.get('origen_objetivo', '')}. Posición ${plan['posicion_usd']:,.0f} de un capital de ${capital:,.0f} "
                       f"con riesgo máximo {riesgo_pct}% por operación.")
            if not plan["valido"]:
                st.warning(f"Plan no válido: {plan['motivo']}.")
        with st.spinner("Revisando contexto de mercado…"):
            ctx = _contexto()
            dias = alertas.dias_a_earnings(ticker)
        veredicto, notas = alertas.evaluar_veredicto(cand["direccion"], plan, ctx, dias)
        (st.success if veredicto == alertas.VEREDICTO_OK else st.info)(
            f"**{veredicto}** · SPY {ctx['spy'].lower()} · VIX {ctx['vix'] if ctx['vix'] is not None else 'N/D'}"
            + (f" · earnings en {dias} día(s)" if dias is not None else "")
            + (("\n\nReparos: " + "; ".join(notas)) if notas else ""))
        st.caption("Es una ayuda para revisar, no una orden de compra o venta. Confirme siempre con su propio análisis.")

    st.divider()
    _mostrar_canasta()
    _mostrar_backtest_analista()
    _mostrar_laboratorio()
    st.subheader("Evidencia hacia adelante (alertas reales del radar)")
    log = rv.cargar()
    res = rv.resumen(log)
    _mostrar_veredicto(res)
    st.caption(f"Alertas abiertas (aún sin resultado a 5 sesiones): {res['abiertas']}. "
               "Se considera evidencia solo con 30 o más alertas cerradas.")
    if res["por_evento"]:
        filas = [{"evento": k, "n": v["n"], "acierto %": round(v["acierto"] * 100, 0), "retorno medio %": round(v["ret_medio"], 2),
                  "exceso %": round(v["exceso"], 2), "veredicto": v["veredicto"]} for k, v in res["por_evento"].items()]
        st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)
    if log.empty:
        st.info("Todavía no hay alertas registradas. El radar las guarda en `datos/registro_alertas.csv` cuando detecta una nueva.")
    else:
        cols = ["fecha_senal", "ticker", "evento", "direccion", "veredicto", "entrada", "stop", "objetivo",
                "estado", "ret_1d", "ret_3d", "ret_5d", "r_multiple"]
        st.dataframe(log.sort_values("fecha_senal", ascending=False)[cols], use_container_width=True, hide_index=True)


def _mostrar_canasta() -> None:
    from pathlib import Path
    ruta = Path(rv.DIRECTORIO_DATOS) / "backtest_canasta.csv"
    st.subheader("Backtest de canasta (varios activos juntos)")
    if not ruta.exists():
        st.info("Aún no hay resultados. En GitHub: Actions → *Backtest de canasta (manual)* → Run workflow.")
        return
    try:
        res = pd.read_csv(ruta)
    except Exception as e:
        st.warning(f"No se pudo leer el resultado: {e}")
        return
    h = st.selectbox("Horizonte (días):", sorted(res["horizonte"].unique()), index=min(2, res["horizonte"].nunique() - 1),
                     key="canasta_h")
    v = res[res["horizonte"] == h].copy()
    for c in ("acierto", "ret_medio", "ret_base", "exceso"):
        v[c] = (v[c] * 100).round(2)
    v["t_vs_base"] = v["t_vs_base"].round(2)
    st.dataframe(v.drop(columns="horizonte"), use_container_width=True, hide_index=True)
    st.caption("Una señal solo merece confianza si dice «ventaja», con n ≥ 30 y exceso positivo en 3 o más activos. "
               "Los porcentajes están en %. El t real es algo menor porque los activos se mueven juntos.")
    st.divider()


def _mostrar_backtest_analista() -> None:
    from pathlib import Path
    ruta = Path(rv.DIRECTORIO_DATOS) / "backtest_analista.csv"
    st.subheader("Backtest del analista (¿sus veredictos anticipan algo?)")
    if not ruta.exists():
        st.info("Aún no hay resultados. En GitHub: Actions → *Backtest del analista (manual)* → Run workflow (tarda pocos minutos).")
        return
    try:
        res = pd.read_csv(ruta)
    except Exception as e:
        st.warning(f"No se pudo leer el resultado: {e}")
        return
    val = res[res["tramo"] == "validación"].copy()
    for c in ("acierto", "exceso"):
        val[c] = (val[c] * 100).round(2)
    val["t"] = val["t"].round(2)
    cols = ["grupo", "horizonte", "n", "activos", "activos_con_exceso", "acierto", "exceso", "t", "veredicto"]
    es_factor = val["grupo"].str.startswith("Factor ")
    st.caption("Tramo de VALIDACIÓN (años recientes). Exceso = retorno por operación sobre el retorno medio del mismo activo, descontando costos "
               "(un exceso NEGATIVO con t muy bajo significa que la señal rindió PEOR que un día cualquiera). "
               "Solo cuenta «VENTAJA en validación»; aun así debe confirmarse con la evidencia hacia adelante.")
    st.dataframe(val[~es_factor][cols], use_container_width=True, hide_index=True)
    if es_factor.any():
        with st.expander("Por factor del puntaje (qué parte del análisis ayuda y cuál estorba)"):
            st.dataframe(val[es_factor][cols], use_container_width=True, hide_index=True)
    st.divider()


def _mostrar_laboratorio() -> None:
    from pathlib import Path
    ruta = Path(rv.DIRECTORIO_DATOS) / "laboratorio.csv"
    st.subheader("Laboratorio de hipótesis (con validación fuera de muestra)")
    if not ruta.exists():
        st.info("Aún no hay resultados. En GitHub: Actions → *Laboratorio de hipótesis (manual)* → Run workflow.")
        return
    try:
        res = pd.read_csv(ruta)
    except Exception as e:
        st.warning(f"No se pudo leer el resultado: {e}")
        return
    val = res[res["tramo"] == "validación"].copy()
    for c in ("acierto", "ret_medio", "ret_base", "exceso"):
        val[c] = (val[c] * 100).round(2)
    val["t"] = val["t"].round(2)
    st.caption("Tramo de VALIDACIÓN (los años más recientes, que no se usaron para elegir las reglas). "
               "Solo cuenta «SUPERA la validación». Porcentajes en %.")
    st.dataframe(val[["hipotesis", "horizonte", "n", "activos", "activos_con_exceso", "acierto", "ret_medio", "ret_base",
                      "exceso", "t", "veredicto"]], use_container_width=True, hide_index=True)
    st.divider()


@st.cache_data(ttl=900, show_spinner=False)
def _contexto() -> dict:
    import yfinance as yf

    def bajar(t):
        return yf.Ticker(t).history(period="1y", interval="1d", auto_adjust=True).dropna(subset=["Close"])
    return alertas.obtener_contexto(bajar)
