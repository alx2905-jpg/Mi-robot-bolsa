"""Agente de catalizadores: detecta noticias NUEVAS de alto impacto, las cruza con el estado técnico y las registra hacia adelante.

Diseño honesto:
- La clasificación base es por REGLAS (palabras clave transparentes), sin IA, para que funcione siempre y sea auditable.
  Si el Agente Vigía ya calculó un diagnóstico con IA (sentimiento + impacto 1-10) se combina quedándose con el más severo.
- Su uso es de FILTRO DE RIESGO (no entrar a ciegas ante una noticia fuerte), no de señal de compra: el sentimiento de titulares
  no tiene ventaja demostrada. Por eso cada evento se registra (datos/registro_noticias.csv) y se mide a 1 y 5 días.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import alertas
from registro import logger

UMBRAL_IMPACTO = 6                 # impacto mínimo (1-10) para avisar de una noticia nueva
UMBRAL_FILTRO = 7                  # impacto mínimo para bajar un COMPRAR del analista a ESPERAR
RETENCION_DIAS = 14
ARCHIVO_ESTADO = "estado_noticias.json"
ARCHIVO_REGISTRO = "registro_noticias.csv"
MIN_MUESTRA = 30
COLUMNAS = ["id", "fecha", "ticker", "titulo", "signo", "impacto", "fuente", "precio_ref", "ret_1d", "ret_5d"]

# (patrón, impacto). Ingles + español. Se toma el patrón de mayor impacto que coincida.
BAJISTAS = [
    (r"bankrupt|chapter 11|quiebra|insolven", 10), (r"fraud|fraude|accounting (irregular|scandal)|restate", 9),
    (r"sec (charges|probe|investigation)|doj|subpoena|investigaci[oó]n|demanda colectiva|class action", 8),
    (r"cuts? (its )?(guidance|forecast|outlook)|lowers? (guidance|outlook)|profit warning|recorta (proyecci|gu[ií]a)", 8),
    (r"misses? (earnings|estimates|expectations)|falta de resultados|resultados (por debajo|decepcion)", 7),
    (r"downgrad|rebaja|recorta (precio|calificaci)", 7), (r"recall|retiro del mercado", 7),
    (r"plunge|tumble|sink|crater|se desploma|se hunde", 7), (r"layoffs?|despidos|cuts? jobs", 6),
    (r"lawsuit|sued|demanda|antitrust|ban(s|ned)? |prohib", 6), (r"halts? |suspende|suspends?", 6),
    (r"short report|short seller|vendedor en corto", 7), (r"ceo (resign|steps down|departs)|renuncia el ceo|cfo (resign|steps down)", 7),
]
ALCISTAS = [
    (r"raises? (its )?(guidance|forecast|outlook)|eleva (proyecci|gu[ií]a)", 8), (r"beats? (earnings|estimates|expectations)|supera (resultados|estimaciones)", 7),
    (r"fda approv|approval|aprobaci[oó]n", 7), (r"acquir|acquisition|takeover|buyout|adquiere|adquisici[oó]n|oferta de compra", 7),
    (r"upgrad|mejora (la )?calificaci|sube (precio|calificaci)", 6), (r"record (revenue|earnings|profit|ingresos|ganancias)", 6),
    (r"buyback|recompra de acciones", 6), (r"new contract|wins? contract|contrato|partnership|alianza", 5),
    (r"surge|soar|jump|rally|se dispara|salta", 6),
]
EVENTOS = [(r"\b8-?k\b", 5), (r"earnings|resultados trimestrales|quarterly results", 5), (r"fda|investor day|d[ií]a del inversor", 5)]


def clasificar_titular(titulo: str, fuente: str = "") -> dict:
    """{signo: -1|0|1, impacto: 0-10, tema}. Solo reglas; el impacto es el del patrón más severo que coincida."""
    t = (titulo or "").lower()
    mejor_baja = max((p for p in BAJISTAS if re.search(p[0], t)), key=lambda p: p[1], default=None)
    mejor_alza = max((p for p in ALCISTAS if re.search(p[0], t)), key=lambda p: p[1], default=None)
    if mejor_baja and (not mejor_alza or mejor_baja[1] >= mejor_alza[1]):
        return {"signo": -1, "impacto": mejor_baja[1], "tema": "negativo"}
    if mejor_alza:
        return {"signo": 1, "impacto": mejor_alza[1], "tema": "positivo"}
    ev = max((p for p in EVENTOS if re.search(p[0], t) or (p[0] == r"\b8-?k\b" and "sec" in fuente.lower())), key=lambda p: p[1], default=None)
    return {"signo": 0, "impacto": ev[1] if ev else 0, "tema": "evento" if ev else "sin relevancia"}


def _clave(titulo: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", "", (titulo or "").lower())[:80].encode()).hexdigest()[:12]


# ---------------------------------------------------------------- memoria
def _ruta(nombre: str, directorio=None) -> Path:
    return Path(directorio or alertas.DIRECTORIO_DATOS) / nombre


def cargar_estado(directorio=None) -> dict:
    try:
        return json.loads(_ruta(ARCHIVO_ESTADO, directorio).read_text(encoding="utf-8"))
    except Exception:
        return {}


def guardar_estado(estado: dict, directorio=None, hoy: date | None = None) -> None:
    hoy = hoy or date.today()
    corte = (hoy - timedelta(days=RETENCION_DIAS)).isoformat()
    podado = {tk: {k: f for k, f in v.items() if f >= corte} for tk, v in estado.items()}
    ruta = _ruta(ARCHIVO_ESTADO, directorio)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps({k: v for k, v in podado.items() if v}, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- detección
def evaluar(ticker: str, detalle: list[dict], estado: dict, diag_ia: dict | None = None, hoy: date | None = None,
            primera_vez_avisa: bool = False) -> dict:
    """Clasifica los titulares, devuelve los NUEVOS relevantes y el resumen de riesgo del ticker.

    La primera vez que se ve un ticker (estado vacío) todo es «nuevo»: se anota sin avisar (salvo `primera_vez_avisa`),
    para no inundar de noticias viejas. `diag_ia` = diagnóstico del Agente Vigía ({sentimiento_general, puntaje_impacto})."""
    hoy = (hoy or date.today()).isoformat()
    vistos = estado.setdefault(ticker, {})
    era_nuevo_ticker = not vistos
    nuevas = []
    for d in detalle or []:
        k = _clave(d.get("titulo", ""))
        if k in vistos:
            continue
        vistos[k] = hoy
        c = clasificar_titular(d.get("titulo", ""), d.get("fuente", ""))
        if c["impacto"] >= UMBRAL_IMPACTO or (c["tema"] == "evento" and "SEC" in d.get("fuente", "")):
            nuevas.append({**c, "titulo": d.get("titulo", ""), "fuente": d.get("fuente", ""), "link": d.get("link", "")})
    if era_nuevo_ticker and not primera_vez_avisa:
        nuevas = []
    nuevas.sort(key=lambda n: n["impacto"], reverse=True)

    signo, impacto, origen = 0, 0, "reglas"
    if nuevas:
        top = nuevas[0]
        signo, impacto = top["signo"], top["impacto"]
    if diag_ia:
        s_ia = {"ALCISTA": 1, "BAJISTA": -1}.get(str(diag_ia.get("sentimiento_general", "")).upper(), 0)
        try:
            i_ia = int(diag_ia.get("puntaje_impacto", 0))
        except (TypeError, ValueError):
            i_ia = 0
        if s_ia != 0 and i_ia > impacto:
            signo, impacto, origen = s_ia, i_ia, "IA"
    return {"ticker": ticker, "signo": signo, "impacto": impacto, "origen": origen, "nuevas": nuevas,
            "sentimiento": {1: "ALCISTA", -1: "BAJISTA", 0: "NEUTRAL"}[signo]}


def para_analista(cat: dict | None) -> dict | None:
    """Forma compacta que entiende analista_grafico.analizar (clave `noticia` del contexto)."""
    if not cat or cat["impacto"] == 0:
        return None
    return {"sentimiento": cat["sentimiento"], "impacto": cat["impacto"], "origen": cat["origen"],
            "titular": cat["nuevas"][0]["titulo"] if cat["nuevas"] else ""}


# ------------------------------------------------------------------ cruce
def lectura_tecnica(cat: dict, an: dict | None, dias_earn: int | None = None) -> str:
    """Qué hacer con la noticia según lo que dice el gráfico. Reglas fijas; no inventa niveles."""
    if not an or not an.get("ok"):
        return "Sin análisis técnico disponible: espera a ver la reacción del precio antes de decidir."
    s = cat["signo"]
    precio = an["precio"]
    sop = an["soportes"][0] if an["soportes"] else None
    gat = an.get("gatillo_up")
    partes = []
    if s < 0:
        if an["veredicto"] == "COMPRAR" or an["cerca_soporte"]:
            partes.append("No compres el rebote a ciegas: la noticia es negativa" + (f" y el precio está sobre el soporte {sop['bajo']}–{sop['alto']}" if sop else "")
                          + ". Espera una vela de gatillo CERRADA que respete la zona" + (f"; si cierra bajo {sop['bajo']}, el escenario C (ruptura) toma el mando" if sop else "") + ".")
        elif an["tendencia"] == "BAJISTA":
            partes.append("Confirma la tendencia bajista del gráfico: no hay nada que comprar. Si tienes posición, revisa tu stop.")
        else:
            partes.append("Noticia negativa con el gráfico sin zona clara: espera la reacción del precio, no anticipes.")
    elif s > 0:
        if an["cerca_resistencia"] or (gat and precio >= gat * 0.98):
            partes.append("Noticia positiva, pero el precio está cerca de una resistencia" + (f" ({gat})" if gat else "")
                          + ": espera una ruptura con volumen, no compres la euforia.")
        elif an["tendencia"] == "ALCISTA":
            partes.append("Noticia positiva a favor de la tendencia alcista: solo cuenta si el precio retrocede a una zona y da vela de gatillo con R:R ≥ 2.")
        else:
            partes.append("Noticia positiva contra una tendencia no alcista: el gráfico no la respalda todavía.")
    else:
        partes.append("Evento relevante sin sesgo claro: espera la reacción del precio.")
    if dias_earn is not None and dias_earn <= alertas.DIAS_BLACKOUT_EARNINGS:
        partes.append(f"Resultados en {dias_earn} día(s): para OPCIONES, la volatilidad implícita caerá después del reporte (IV crush).")
    return " ".join(partes)


def formatear(cat: dict, an: dict | None, dias_earn: int | None = None) -> str:
    top = cat["nuevas"][0] if cat["nuevas"] else None
    cab = f"NOTICIA {cat['ticker']} · {cat['sentimiento']} · impacto {cat['impacto']}/10 ({cat['origen']})"
    cuerpo = (f"\n\"{top['titulo'][:140]}\" [{top['fuente']}]" if top else "")
    veredicto = f"\nGráfico D1: {an['veredicto']}, tendencia {an['tendencia'].lower()}" if an and an.get("ok") else ""
    return f"{cab}{cuerpo}{veredicto}\n→ {lectura_tecnica(cat, an, dias_earn)}"


# ------------------------------------------------------- registro adelante
def cargar_registro(directorio=None) -> pd.DataFrame:
    ruta = _ruta(ARCHIVO_REGISTRO, directorio)
    if not ruta.exists():
        return pd.DataFrame(columns=COLUMNAS)
    try:
        df = pd.read_csv(ruta)
    except Exception:
        return pd.DataFrame(columns=COLUMNAS)
    for c in COLUMNAS:
        if c not in df.columns:
            df[c] = np.nan
    return df[COLUMNAS]


def registrar(cat: dict, precio_ref: float, ahora: datetime | None = None, directorio=None) -> int:
    """Anota las noticias nuevas relevantes (idempotente por id). Devuelve cuántas filas nuevas."""
    df = cargar_registro(directorio)
    ahora = ahora or datetime.now()
    nuevas = []
    for n in cat["nuevas"]:
        id_ = f"{cat['ticker']}-{_clave(n['titulo'])}"
        if id_ in set(df["id"]) or n["signo"] == 0:      # sin sesgo no hay hipótesis que medir
            continue
        nuevas.append({"id": id_, "fecha": ahora.date().isoformat(), "ticker": cat["ticker"], "titulo": n["titulo"][:200],
                       "signo": n["signo"], "impacto": n["impacto"], "fuente": n["fuente"], "precio_ref": round(float(precio_ref), 4),
                       "ret_1d": np.nan, "ret_5d": np.nan})
    if nuevas:
        df = pd.concat([df, pd.DataFrame(nuevas)], ignore_index=True)
        ruta = _ruta(ARCHIVO_REGISTRO, directorio)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        df[COLUMNAS].to_csv(ruta, index=False)
    return len(nuevas)


def actualizar_registro(descargar, directorio=None) -> int:
    """Completa ret_1d y ret_5d (cierre a 1 y 5 sesiones vs. precio de referencia) cuando ya hay velas suficientes."""
    df = cargar_registro(directorio)
    if df.empty:
        return 0
    cache, tocadas = {}, 0
    for i, f in df.iterrows():
        if pd.notna(f["ret_5d"]):
            continue
        try:
            tk = f["ticker"]
            if tk not in cache:
                cache[tk] = descargar(tk)
            h = cache[tk]
            idx = pd.DatetimeIndex(h.index)
            idx = idx.tz_localize(None) if idx.tz is not None else idx
            pos = int(np.searchsorted(idx.normalize().values, np.datetime64(pd.Timestamp(f["fecha"]).normalize()), side="right"))   # primera sesión posterior
            cierres = h["Close"].to_numpy(float)
            ref = float(f["precio_ref"])
            if pd.isna(f["ret_1d"]) and pos < len(cierres):
                df.loc[i, "ret_1d"] = round((cierres[pos] / ref - 1) * 100, 3)
                tocadas += 1
            if pos + 4 < len(cierres):
                df.loc[i, "ret_5d"] = round((cierres[pos + 4] / ref - 1) * 100, 3)
                tocadas += 1
        except Exception as e:
            logger.warning("registro noticias %s: %s", f["ticker"], type(e).__name__)
    if tocadas:
        df[COLUMNAS].to_csv(_ruta(ARCHIVO_REGISTRO, directorio), index=False)
    return tocadas


def resumen(directorio=None, df: pd.DataFrame | None = None) -> dict:
    """Retorno medio a 1 y 5 días tras noticias alcistas y bajistas. Con n < 30 por grupo: solo anecdótico."""
    df = cargar_registro(directorio) if df is None else df
    out = {}
    for nombre, signo in (("alcistas", 1), ("bajistas", -1)):
        g = df[(df["signo"] == signo) & df["ret_5d"].notna()]
        out[nombre] = {"n": int(len(g)), "ret_1d": round(float(g["ret_1d"].mean()), 2) if len(g) else None,
                       "ret_5d": round(float(g["ret_5d"].mean()), 2) if len(g) else None}
    out["total_registradas"] = int(len(df))
    out["suficiente"] = min(out["alcistas"]["n"], out["bajistas"]["n"]) >= MIN_MUESTRA
    return out
