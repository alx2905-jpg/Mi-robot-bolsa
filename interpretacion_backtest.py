"""Diagnóstico e interpretación del backtest: reglas objetivas + redacción opcional con IA.

Las reglas (metas) deciden el estado de cada señal; la IA solo explica lo que ya está en los números.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

META_N = 30            # casos mínimos por señal
MIN_N_OBSERVAR = 10    # por debajo de esto ni siquiera se vigila: demasiado pocos casos
META_T = 2.0           # |t| mínimo frente a la línea base
META_TICKERS = 3       # nº de activos distintos donde debe repetirse

METAS = [
    ("n ≥ 30", "Con menos casos no se puede concluir nada. Ideal: 50 o más."),
    ("t vs base ≥ 2", "La ventaja sobre el azar debe ser estadísticamente clara (no casualidad)."),
    ("Retorno medio > 0 tras costos", "La señal debe ganar dinero después de descontar el costo por operación."),
    ("Exceso > 0 en los 3 horizontes", "Debe superar a la línea base a 1, 3 y 5 días; no solo en uno."),
    (f"Se repite en ≥ {META_TICKERS} activos", "Pruébala con otros tickers y más años antes de confiar."),
    ("Retorno acumulado creciente", "En el gráfico, la línea inferior debe subir de forma sostenida, no por un solo salto."),
]


def diagnosticar(res: pd.DataFrame, h: int, anos: int) -> pd.DataFrame:
    """Una fila por señal con las comprobaciones de las metas y un estado."""
    filas = []
    for grupo, g in res.groupby("grupo", sort=False):
        fila = g[g["horizonte"] == h]
        if fila.empty:
            continue
        r = fila.iloc[0]
        n, t, exceso, ret = int(r["n"]), r["t_vs_base"], float(r["exceso"]), float(r["ret_medio"])
        excesos = g["exceso"].tolist()
        consistente = len(excesos) >= 3 and all(e > 0 for e in excesos)
        n_ok = n >= META_N
        t_ok = (not pd.isna(t)) and t >= META_T
        rent = ret > 0

        if n_ok and t_ok and exceso > 0 and rent and consistente:
            estado = "✅ CANDIDATA"
        elif n_ok and (not pd.isna(t)) and t <= -META_T and exceso < 0:
            estado = "⛔ CONTRAPRODUCENTE"
        elif n_ok:
            estado = "⚪ SIN EVIDENCIA"
        elif n >= MIN_N_OBSERVAR and exceso > 0 and rent and consistente:
            estado = "👀 EN OBSERVACIÓN (faltan datos)"
        elif n >= MIN_N_OBSERVAR and (not pd.isna(t)) and abs(t) >= META_T and exceso < 0:
            estado = "⚠️ NEGATIVA (pocos casos)"
        else:
            estado = "🚫 IGNORAR (n<30)"

        años_necesarios = math.ceil(anos * META_N / n) if (n > 0 and n < META_N) else None
        filas.append({
            "Señal": grupo, "n": n, "n ≥ 30": "✅" if n_ok else "❌",
            "t ≥ 2": "✅" if t_ok else "❌", "Ret > 0": "✅" if rent else "❌",
            "Exceso>0 (1/3/5d)": "✅" if consistente else "❌",
            "Años aprox. para n=30": str(años_necesarios) if años_necesarios else "—",
            "Estado": estado,
        })
    return pd.DataFrame(filas)


def interpretacion_basica(diag: pd.DataFrame, ticker: str, h: int, anos: int) -> str:
    """Lectura determinista (siempre disponible, sin IA)."""
    if diag.empty:
        return "Sin señales para interpretar."
    cand = diag[diag["Estado"].str.startswith("✅")]
    obs = diag[diag["Estado"].str.startswith("👀")]
    contra = diag[diag["Estado"].str.contains("CONTRAPRODUCENTE|NEGATIVA", regex=True)]
    con_n = diag[diag["n ≥ 30"] == "✅"]
    l = [f"**{ticker} · {anos} años · horizonte {h}d**"]
    l.append(f"- Señales con casos suficientes (n ≥ 30): **{len(con_n)} de {len(diag)}**"
             + (f" ({', '.join(con_n['Señal'])})." if len(con_n) else "."))
    if len(cand):
        l.append(f"- ✅ Candidatas: **{', '.join(cand['Señal'])}**. Falta confirmarlas en otros tickers.")
    else:
        l.append("- No hay ninguna señal que cumpla todas las metas: **no hay ventaja demostrada** frente al azar.")
    if len(obs):
        l.append(f"- 👀 En observación (se ven bien pero con pocos datos): {', '.join(obs['Señal'])}. "
                 "Amplía los años o prueba más tickers antes de decidir.")
    if len(contra):
        l.append(f"- ⚠️ Con resultado negativo: {', '.join(contra['Señal'])}. Cuidado: si se usaran, restarían.")
    l.append("- Esto describe el pasado de este activo; no garantiza resultados futuros ni es asesoría financiera.")
    return "\n".join(l)


def construir_prompt_ia(res: pd.DataFrame, diag: pd.DataFrame, ticker: str, h: int, anos: int,
                        costo_pb: float, mod: dict | None = None) -> str:
    tabla = res[res["horizonte"] == h].copy()
    lineas = ["señal | n | acierto% | ret_medio% | base% | exceso% | t"]
    for _, r in tabla.iterrows():
        t = "NA" if pd.isna(r["t_vs_base"]) else f"{r['t_vs_base']:.2f}"
        lineas.append(f"{r['grupo']} | {int(r['n'])} | {r['acierto']*100:.0f} | {r['ret_medio']*100:.2f} | "
                      f"{r['ret_base']*100:.2f} | {r['exceso']*100:.2f} | {t}")
    piv = res.pivot(index="grupo", columns="horizonte", values="exceso") * 100
    cons = "\n".join(f"{g}: " + ", ".join(f"{hh}d={v:+.2f}%" for hh, v in fila.items() if not np.isnan(v))
                     for g, fila in piv.iterrows())
    estados = "\n".join(f"{r['Señal']}: {r['Estado']}" for _, r in diag.iterrows())
    extra = ""
    if mod and mod.get("valido"):
        extra = (f"\nModelo de probabilidad (walk-forward): acierto {mod['acierto_clase']} vs base "
                 f"{mod['acierto_base_clase_comun']}, {mod['operaciones']} operaciones, veredicto {mod['veredicto']}.")
    return (
        f"Eres un analista cuantitativo prudente. Interpreta para un inversionista minorista este backtest de {ticker} "
        f"({anos} años, costo {costo_pb:g} pb por operación, entrada en la apertura siguiente, horizonte {h} días).\n\n"
        f"Metas para validar una señal: n>=30; t>=2 frente a la línea base; retorno medio>0 tras costos; "
        f"exceso>0 en 1/3/5 días; repetirse en >=3 activos.\n\n"
        f"TABLA ({h}d):\n" + "\n".join(lineas) +
        f"\n\nEXCESO POR HORIZONTE:\n{cons}\n\nESTADO SEGÚN LAS METAS (ya calculado, no lo cambies):\n{estados}{extra}\n\n"
        "Notas de lectura: 'base' es el retorno medio de operar TODOS los días en la misma dirección; si la base de las "
        "señales bajistas es negativa, significa que el activo tendió a subir y operar en corto partía en desventaja. "
        "'exceso' = retorno de la señal menos la base.\n\n"
        "Responde en español, máximo 300 palabras, con estas secciones en negrita: "
        "**Veredicto** (1-2 frases), **Qué sí se puede afirmar** (solo señales con n>=30), "
        "**Qué NO se puede afirmar** (n<30 aunque se vea bien o mal), **Señales a vigilar** (con cuántos datos más), "
        "**Qué hacer ahora** (2-3 pasos concretos: más años, otros tickers, costos). "
        "Usa SOLO los números dados; no inventes cifras ni recomiendes comprar o vender; aclara que no es asesoría financiera."
    )


def interpretar_con_ia(prompt: str) -> str:
    from ai_brain import CerebroFinanciero
    return CerebroFinanciero().analizar_profundo(prompt)
