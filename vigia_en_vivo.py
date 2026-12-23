"""Radar autónomo (GitHub Actions): estructura + análogos históricos + alerta WhatsApp.

Ejecutar: python vigia_en_vivo.py
Variables de entorno: GEMINI_API_KEY, GROQ_API_KEY, WHATSAPP_PHONE, WHATSAPP_APIKEY, MANUAL_TICKERS
"""
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime

import pandas as pd
import yfinance as yf

from agente_arqueologo import AgenteArqueologo
from agente_estructura import AgenteEstructuraMercado, hay_vela_en_formacion
from agente_vigia import AgenteVigíaComparador
from registro import logger
from indicadores import rsi_wilder
import alertas
import catalizadores
import diario
import analista_multimarco
import fuentes_datos
import analista_grafico
import registro_validacion as rv

ANOS_HISTORIA = 12
MAX_CARACTERES_WHATSAPP = 1500


def _numero_env(nombre: str, defecto: float) -> float:
    """Lee un número de una variable de entorno; vacío o inválido -> valor por defecto."""
    try:
        v = os.environ.get(nombre, "").strip()
        return float(v) if v else defecto
    except ValueError:
        return defecto


def debe_enviar_resumen() -> bool:
    """El resumen completo sale solo en la franja de apertura o en ejecución manual; el resto del día solo avisa si hay alerta nueva."""
    return os.environ.get("ENVIAR_RESUMEN", "") == "1" or os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch"


def cargar_watchlist_dinamica() -> list[str]:
    manual = os.environ.get("MANUAL_TICKERS", "").strip()
    if manual:
        return [t.strip().upper() for t in manual.split(",") if t.strip()]
    try:
        with open("watchlist.json", "r", encoding="utf-8") as f:
            return [t.strip().upper() for t in json.load(f).get("tickers", []) if t.strip()]
    except Exception as e:
        print(f"Error leyendo watchlist.json: {e}")
        return []


def enviar_whatsapp(mensaje: str) -> bool:
    telefono = os.environ.get("WHATSAPP_PHONE", "").strip()
    apikey = os.environ.get("WHATSAPP_APIKEY", "").strip()
    if not telefono or not apikey:
        print("Canal de WhatsApp sin configurar. Reporte generado:\n" + mensaje)
        return False
    try:
        url = (
            "https://api.callmebot.com/whatsapp.php?"
            f"phone={urllib.parse.quote(telefono)}&text={urllib.parse.quote(mensaje[:MAX_CARACTERES_WHATSAPP])}"
            f"&apikey={urllib.parse.quote(apikey)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"WhatsApp enviado: {resp.read().decode('utf-8', errors='ignore')[:100]}")
            return True
    except Exception as e:
        print(f"Error enviando WhatsApp: {type(e).__name__}")  # sin imprimir la URL (lleva la apikey)
        return False


def descargar_diario(ticker: str) -> pd.DataFrame:
    """Yahoo con respaldo opcional de Alpaca (si hay ALPACA_KEY_ID y ALPACA_SECRET_KEY)."""
    return fuentes_datos.descargar_diario(ticker)


def calcular_pulso_tecnico(df: pd.DataFrame) -> dict:
    if df.empty or len(df) < 35:
        return {"senal": "NEUTRAL", "rsi": 50.0}
    e9 = df["Close"].ewm(span=9, adjust=False).mean()
    e21 = df["Close"].ewm(span=21, adjust=False).mean()
    rsi = float(rsi_wilder(df["Close"]).iloc[-1])

    if e9.iloc[-2] <= e21.iloc[-2] and e9.iloc[-1] > e21.iloc[-1]:
        senal = "CRUCE ALCISTA (EMA9 > EMA21)"
    elif e9.iloc[-2] >= e21.iloc[-2] and e9.iloc[-1] < e21.iloc[-1]:
        senal = "CRUCE BAJISTA (EMA9 < EMA21)"
    elif e9.iloc[-1] > e21.iloc[-1]:
        senal = "TENDENCIA ALCISTA"
    else:
        senal = "TENDENCIA BAJISTA"
    return {"senal": senal, "rsi": round(rsi, 1)}


def obtener_pulso_premercado(ticker: str, cierre_ant: float, soporte: float, resistencia: float) -> str:
    try:
        df_ext = yf.Ticker(ticker).history(period="2d", interval="5m", prepost=True).dropna(subset=["Close"])
        if df_ext.empty or cierre_ant <= 0:
            return "Sin movimiento pre-market"
        precio = float(df_ext["Close"].iloc[-1])
        gap = (precio - cierre_ant) / cierre_ant * 100.0
        nota = f"${precio:.2f} ({gap:+.2f}%)"
        if resistencia and cierre_ant <= resistencia < precio:
            nota += f" ROMPE RESISTENCIA ${resistencia:.2f}"
        elif soporte and cierre_ant >= soporte > precio:
            nota += f" PIERDE SOPORTE ${soporte:.2f}"
        elif abs(gap) >= 1.5:
            nota += " GAP FUERTE"
        return nota
    except Exception as _e:
        logger.warning("obtener_pulso_premercado: %s: %s", type(_e).__name__, _e)
        return "N/D"


def ejecutar_barrido_autonomo():
    watchlist = cargar_watchlist_dinamica()
    if not watchlist:
        print("Watchlist vacía. Agrega tickers desde la app para iniciar la vigilancia.")
        return

    print(f"Vigilando: {watchlist}")
    arqueologo, vigia, experto = AgenteArqueologo(), AgenteVigíaComparador(), AgenteEstructuraMercado()
    lineas = ["OPTIONBOT PRO - RADAR", f"{datetime.now().strftime('%d/%m/%Y %H:%M')} | {', '.join(watchlist)}\n"]
    capital = _numero_env("CAPITAL_USD", 5000.0)
    riesgo_pct = _numero_env("RIESGO_PCT", 2.0)
    estado = alertas.podar_estado(alertas.cargar_estado(), datetime.now().date())
    contexto: dict | None = None
    alertas_nuevas: list[dict] = []
    filas_analista: list[dict] = []
    avisos_noticias: list[str] = []
    estado_noticias = catalizadores.cargar_estado()

    for ticker in watchlist:
        try:
            df = descargar_diario(ticker)
            pulso = calcular_pulso_tecnico(df)
            est = experto.analizar_estructura(ticker, df, usar_ia=False, solo_velas_cerradas=True)
            # Cierre anterior REAL: si hay vela en formación, la última fila es hoy (parcial) y el cierre es la previa
            en_formacion = hay_vela_en_formacion(df) and len(df) > 1
            cierre_ant = float(df["Close"].iloc[-2] if en_formacion else df["Close"].iloc[-1])
            pre = obtener_pulso_premercado(ticker, cierre_ant, est["soporte_clave"], est["resistencia_clave"])
            precio = float(df["Close"].iloc[-1])
            var_1d = (precio / float(df["Close"].iloc[-2]) - 1) * 100 if len(df) > 1 else 0.0
        except Exception as e:
            logger.warning("radar %s (técnico): %s: %s", ticker, type(e).__name__, e)
            lineas.append(f"* {ticker}: error en datos técnicos ({type(e).__name__}: {str(e)[:60]})\n")
            continue

        try:   # agente de alertas: determinístico, nunca debe romper el resto del radar
            if alertas.evento_candidato(est) is not None:
                if contexto is None:
                    contexto = alertas.obtener_contexto(descargar_diario)
                nueva = alertas.procesar_ticker(ticker, df, est, estado, contexto, capital, riesgo_pct)
                if nueva:
                    alertas_nuevas.append(nueva)
        except Exception as e:
            logger.warning("radar %s (alertas): %s: %s", ticker, type(e).__name__, e)

        detalle_noticias, diag_ia, cat = [], None, None
        try:   # titulares una sola vez por ticker: sirven al Vigía (IA) y al agente de catalizadores
            detalle_noticias = vigia.obtener_noticias_detalladas(ticker)
        except Exception as e:
            logger.warning("radar %s (noticias): %s: %s", ticker, type(e).__name__, e)
        bloque_ia = ""
        try:
            base = arqueologo.obtener_base_historica(ticker, ANOS_HISTORIA, 8)   # caché de 7 días
            res = vigia.analizar_y_comparar(ticker, base, generar_tesis=False, noticias_detalle=detalle_noticias)
            macro, diag = res["macro"], res["diagnostico_noticias"]
            diag_ia = diag
            probs, top1 = res["metricas_probabilidad"], res["top_analogos"][0]
            cal = res.get("calendario") or []
            agenda_txt = "; ".join(f"{e['fecha'][:10]} {e['evento']}" for e in cal[:2]) or "sin eventos de alto impacto"
            precio, var_1d = macro["precio_actual"], macro["variacion_1d_%"]
            bloque_ia = (
                f"  Noticias: {diag.get('sentimiento_general')} ({diag.get('puntaje_impacto')}/10)\n"
                f"  Agenda: {agenda_txt}\n"
                f"  Análogos (solo contexto): {probs['suben_15d']} de {probs['n_analogos']} subieron a 15D | "
                f"más cercano {top1['fecha']}\n"
            )
        except Exception as e:
            # La parte de IA (noticias, embeddings, análogos) depende de APIs externas: si falla, el reporte técnico sale igual
            logger.warning("radar %s (IA): %s: %s", ticker, type(e).__name__, e)
            bloque_ia = f"  IA no disponible hoy ({type(e).__name__}); se omiten noticias y análogos.\n"

        try:   # catalizadores: reglas + (si hay) diagnóstico de la IA; combina quedándose con lo más severo
            cat = catalizadores.evaluar(ticker, detalle_noticias, estado_noticias, diag_ia)
        except Exception as e:
            logger.warning("radar %s (catalizadores): %s: %s", ticker, type(e).__name__, e)
            cat = None
        noticia = catalizadores.para_analista(cat)
        linea_veredicto = ""
        an, an_ok, dias_earn_t, dias_earn = None, False, None, None
        try:   # veredicto del analista de gráfico (por reglas): se muestra y, si es COMPRAR/VENDER, se registra para medirlo
            ctx_t = {**(contexto or {}), **({"noticia": noticia} if noticia else {})} or None
            an = analista_grafico.analizar(df, ctx_t)
            if an.get("ok") and an["veredicto"] == "COMPRAR":
                if contexto is None:
                    contexto = alertas.obtener_contexto(descargar_diario)   # filtro SPY/VIX solo cuando importa
                dias_earn = alertas.dias_a_earnings(ticker)
                dias_earn_t = dias_earn
                ctx_t = {**contexto, "dias_earnings": dias_earn, **({"noticia": noticia} if noticia else {})}
                an = analista_grafico.analizar(df, ctx_t)
            if an.get("ok"):
                linea_veredicto = f"  Analista D1: {an['veredicto']} (tendencia {an['tendencia'].lower()})\n"
                fila = analista_grafico.fila_registro(ticker, df, an, estado, capital, riesgo_pct)
                if fila:
                    filas_analista.append(fila)
                if an["tendencia"] == "ALCISTA":     # el multi-marco solo puede dar entrada de compra con sesgo alcista: evita descargas inútiles
                    if contexto is None:
                        contexto = alertas.obtener_contexto(descargar_diario)
                    res_mm = analista_multimarco.analizar_marcos(ticker, df, contexto)
                    sint = analista_multimarco.sintetizar(res_mm)
                    plan_mm = analista_multimarco.plan_entrada(res_mm, sint, capital, riesgo_pct)
                    linea_veredicto += f"  Multi-marco: {sint['momento']}\n"
                    fila_mm = analista_multimarco.fila_registro(ticker, df, sint, plan_mm, estado)
                    if fila_mm:
                        filas_analista.append(fila_mm)
                        linea_veredicto += (f"  Plan: entrada ${plan_mm['entrada']} · stop ${plan_mm['stop']} · TP1 ${plan_mm['tp1']} "
                                            f"· R:R {plan_mm['rr']} · {plan_mm['acciones']} acc\n")
        except Exception as e:
            logger.warning("radar %s (analista): %s: %s", ticker, type(e).__name__, e)
        an_ok = bool(an and an.get('ok'))

        if cat and cat["nuevas"]:   # noticia nueva relevante: se cruza con el gráfico, se avisa y se registra para medirla
            try:
                catalizadores.registrar(cat, precio)
                avisos_noticias.append(catalizadores.formatear(cat, an if an_ok else None, dias_earn_t))
                linea_veredicto += f"  Noticia nueva: {cat['sentimiento']} {cat['impacto']}/10\n"
            except Exception as e:
                logger.warning("radar %s (aviso noticia): %s: %s", ticker, type(e).__name__, e)

        lineas.append(
            f"* {ticker} ${precio:.2f} ({var_1d:+.2f}%)\n"
            f"  Pre-mercado: {pre}\n"
            f"  Estructura: {est['estado_estructura']} | Evento: {est['evento_smc']} ({est['severidad']})\n"
            f"  Niveles: S ${est['soporte_clave']} / R ${est['resistencia_clave']}\n"
            f"  Técnico: {pulso['senal']} | RSI {pulso['rsi']}\n"
            + linea_veredicto
            + bloque_ia
        )

    mensaje = "\n".join(lineas)
    print(mensaje)

    # Memoria: registrar alertas nuevas, completar resultados de las anteriores y guardar el estado
    try:
        for a in alertas_nuevas:
            rv.registrar(a["fila"])
        for fila in filas_analista:
            rv.registrar(fila)
        rv.actualizar(descargar_diario)
        catalizadores.guardar_estado(estado_noticias)
        catalizadores.actualizar_registro(descargar_diario)
        alertas.guardar_estado(estado)
        resumen = rv.resumen()
    except Exception as e:
        logger.warning("radar (memoria): %s: %s", type(e).__name__, e)
        resumen = None

    if avisos_noticias:
        enviar_whatsapp("CATALIZADORES\n\n" + "\n\n".join(avisos_noticias))

    try:   # posiciones abiertas del diario: avisa una sola vez si tocan el stop o el objetivo 1
        d_df = diario.cargar()
        if (d_df["estado"] == "ABIERTA").any():
            d_df, avisos = diario.revisar_posiciones(d_df, descargar_diario)
            if avisos:                       # solo se reescribe el archivo si hay algo nuevo (evita choques con ediciones desde la app)
                diario.guardar(d_df)
                enviar_whatsapp("TUS POSICIONES\n\n" + "\n\n".join(avisos))
    except Exception as e:
        logger.warning("radar (diario): %s: %s", type(e).__name__, e)

    if alertas_nuevas:
        cuerpo = "\n\n".join(a["mensaje"] for a in alertas_nuevas)
        enviar_whatsapp(f"ALERTAS NUEVAS ({len(alertas_nuevas)})\n\n{cuerpo}\n\n{alertas.pie_evidencia(resumen)}")
    else:
        print("Sin alertas nuevas.")
    if debe_enviar_resumen():
        enviar_whatsapp(mensaje)


if __name__ == "__main__":
    ejecutar_barrido_autonomo()
