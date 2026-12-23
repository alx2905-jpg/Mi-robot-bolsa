import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import yfinance as yf

from ai_brain import CerebroFinanciero, limpiar_json
from registro import logger

MIN_ANALOGOS_PARA_PROBABILIDAD = 4


def _aplanar(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


# Fuentes de titulares. Google News RSS con filtro "site:" devuelve título + enlace de cada medio sin
# tener que raspar sus páginas (muchas tienen muro de pago o prohíben el scraping).
FUENTES_WEB = [
    # (nombre visible, dominio, idioma)
    ("Investing.com", "investing.com", "en"),
    ("Investing.com (ES)", "es.investing.com", "es"),
    ("Bloomberg Línea", "bloomberglinea.com", "es"),
    ("TradingView", "tradingview.com", "en"),
    ("NYSE", "nyse.com", "en"),
    ("Reuters", "reuters.com", "en"),
    ("CNBC", "cnbc.com", "en"),
]
MAX_POR_FUENTE = 3
MAX_TITULARES_TOTAL = 24
DIAS_NOTICIAS = 7
CALENDARIO_URLS = [
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
]
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "").strip()   # vacío = la SEC queda desactivada (opcional)


def _http_get(url: str, timeout: int = 7, user_agent: str = "Mozilla/5.0") -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class AgenteVigíaComparador:
    """
    Captura noticias (Yahoo + Google News RSS) y macro en vivo, y compara la situación
    de hoy contra los choques históricos del Arqueólogo por similitud de embeddings.
    """

    def __init__(self):
        self.cerebro = CerebroFinanciero()

    # ------------------------------------------------------------------ noticias
    @staticmethod
    def _nombre_empresa(ticker: str) -> str:
        try:
            info = yf.Ticker(ticker).info or {}
            return str(info.get("shortName") or info.get("longName") or "").strip()
        except Exception as _e:
            logger.warning("_nombre_empresa: %s: %s", type(_e).__name__, _e)
            return ""

    def _leer_google_news_rss(self, consulta: str, limite: int = 5, idioma: str = "en") -> list[dict]:
        """Devuelve [{titulo, fecha, link}]. Falla en silencio (lista vacía)."""
        try:
            q = urllib.parse.quote(consulta)
            region = "hl=es-419&gl=CO&ceid=CO:es-419" if idioma == "es" else "hl=en-US&gl=US&ceid=US:en"
            root = ET.fromstring(_http_get(f"https://news.google.com/rss/search?q={q}&{region}"))
            out = []
            for item in root.findall("./channel/item")[:limite]:
                t, p, l = item.find("title"), item.find("pubDate"), item.find("link")
                m = item.find("source")
                if t is not None and t.text:
                    out.append({
                        "medio": m.text.strip() if (m is not None and m.text) else "",
                        "titulo": t.text.strip(),
                        "fecha": p.text[:16] if (p is not None and p.text) else "",
                        "link": l.text.strip() if (l is not None and l.text) else "",
                    })
            return out
        except Exception as _e:
            logger.warning("_leer_google_news_rss: %s: %s", type(_e).__name__, _e)
            return []

    def _noticias_yahoo(self, ticker: str) -> list[dict]:
        out = []
        try:
            for item in (yf.Ticker(ticker).news or [])[:MAX_POR_FUENTE + 3]:
                c = item.get("content", item) if isinstance(item, dict) else {}
                titulo = c.get("title") or item.get("title")
                link = ""
                lo = c.get("canonicalUrl") or c.get("clickThroughUrl")
                if isinstance(lo, dict):
                    link = lo.get("url", "")
                fecha = str(c.get("pubDate") or "")[:10]
                if titulo:
                    out.append({"titulo": titulo.strip(), "fecha": fecha, "link": link})
        except Exception as _e:
            logger.warning("_noticias_yahoo: %s: %s", type(_e).__name__, _e)
            pass
        return out

    def _filings_sec(self, ticker: str) -> list[dict]:
        """Últimos reportes oficiales (8-K, 10-Q, 6-K, 20-F...) desde el feed Atom de EDGAR. Solo si SEC_USER_AGENT está definido."""
        if not SEC_USER_AGENT:
            return []
        try:
            url = (f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={urllib.parse.quote(ticker)}"
                   "&type=&dateb=&owner=include&count=8&output=atom")
            root = ET.fromstring(_http_get(url, user_agent=SEC_USER_AGENT))
            ns = {"a": "http://www.w3.org/2005/Atom"}
            out = []
            for e in root.findall("a:entry", ns)[:MAX_POR_FUENTE + 2]:
                t = e.find("a:title", ns)
                u = e.find("a:updated", ns)
                lk = e.find("a:link", ns)
                if t is not None and t.text:
                    out.append({"titulo": t.text.strip(), "fecha": (u.text[:10] if u is not None and u.text else ""),
                                "link": lk.get("href", "") if lk is not None else ""})
            return out
        except Exception as _e:
            logger.warning("_filings_sec: %s: %s", type(_e).__name__, _e)
            return []

    def obtener_noticias_detalladas(self, ticker: str) -> list[dict]:
        """Titulares de todas las fuentes en paralelo: [{fuente, titulo, fecha, link}] sin duplicados."""
        nombre = self._nombre_empresa(ticker)
        base = f'("{nombre}" OR {ticker})' if nombre else f"{ticker} stock"

        tareas = {"Yahoo Finance": lambda: self._noticias_yahoo(ticker)}
        if SEC_USER_AGENT:
            tareas["SEC (EDGAR)"] = lambda: self._filings_sec(ticker)
        for nombre_f, dominio, idioma in FUENTES_WEB:
            tareas[nombre_f] = (lambda d=dominio, i=idioma: self._leer_google_news_rss(
                f"{base} site:{d} when:{DIAS_NOTICIAS}d", MAX_POR_FUENTE + 2, i))
        # Genéricas al final: así un artículo de una fuente específica se atribuye a ella y no al buscador
        tareas["Otros medios"] = lambda: self._leer_google_news_rss(f"{base} stock when:{DIAS_NOTICIAS}d", MAX_POR_FUENTE + 3)
        tareas["Radar Macro Fed"] = lambda: self._leer_google_news_rss(
            f"Federal Reserve OR inflation OR \"stock market\" when:{DIAS_NOTICIAS}d", 3)

        resultados = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            futuros = {k: ex.submit(f) for k, f in tareas.items()}
            for k, fut in futuros.items():
                try:
                    resultados[k] = fut.result(timeout=15)
                except Exception as _e:
                    logger.warning("obtener_noticias_detalladas: %s: %s", type(_e).__name__, _e)
                    resultados[k] = []

        detalle, vistos = [], set()
        for fuente, items in resultados.items():
            n = 0
            for it in items:
                clave = re.sub(r"\W+", "", it["titulo"].lower())[:50]
                if clave in vistos:
                    continue
                vistos.add(clave)
                nombre_fuente = f"Otros medios · {it['medio']}" if (fuente == "Otros medios" and it.get("medio")) else fuente
                detalle.append({"fuente": nombre_fuente, **it})
                n += 1
                if n >= (MAX_POR_FUENTE + 2 if fuente == "SEC (EDGAR)" else MAX_POR_FUENTE):
                    break
        return detalle[:MAX_TITULARES_TOTAL]

    def obtener_noticias_en_vivo(self, ticker: str, detalle: list[dict] | None = None) -> list[str]:
        detalle = detalle if detalle is not None else self.obtener_noticias_detalladas(ticker)
        if not detalle:
            return [f"Sin titulares recientes para {ticker}; evaluar por precio y régimen VIX."]
        return [f"[{d['fuente']}] {d['titulo']}" + (f" ({d['fecha']})" if d.get("fecha") else "") for d in detalle]

    # ------------------------------------------------------------ calendario
    @staticmethod
    def _proximo_earnings(ticker: str) -> str | None:
        try:
            cal = yf.Ticker(ticker).calendar
            if isinstance(cal, dict) and cal.get("Earnings Date"):
                f = cal["Earnings Date"]
                f = f[0] if isinstance(f, (list, tuple)) else f
                if hasattr(f, "strftime"):
                    return f.strftime("%Y-%m-%d")
        except Exception as _e:
            logger.warning("_proximo_earnings: %s: %s", type(_e).__name__, _e)
            pass
        return None

    def obtener_calendario_economico(self, ticker: str, dias: int = 10) -> list[dict]:
        """Eventos macro de EE. UU. de impacto alto/medio en los próximos días + reporte de resultados del ticker."""
        eventos = []
        ahora = datetime.now().astimezone()
        limite = ahora + timedelta(days=dias)
        for url in CALENDARIO_URLS:
            try:
                for e in json.loads(_http_get(url)):
                    if e.get("country") != "USD" or e.get("impact") not in ("High", "Medium"):
                        continue
                    f = datetime.fromisoformat(str(e["date"]))
                    if ahora - timedelta(hours=12) <= f <= limite:
                        eventos.append({
                            "fecha": f.strftime("%Y-%m-%d %H:%M"), "evento": e.get("title", ""),
                            "impacto": "ALTO" if e["impact"] == "High" else "MEDIO",
                            "previo": e.get("previous", ""), "pronostico": e.get("forecast", ""),
                            "_orden": f,
                        })
            except Exception as _e:
                logger.warning("obtener_calendario_economico: %s: %s", type(_e).__name__, _e)
                continue
        eventos.sort(key=lambda x: x["_orden"])
        for e in eventos:
            e.pop("_orden", None)
        earn = self._proximo_earnings(ticker)
        if earn:
            eventos.insert(0, {"fecha": earn, "evento": f"Reporte de resultados de {ticker}", "impacto": "ALTO",
                               "previo": "", "pronostico": ""})
        return eventos[:20]

    def obtener_contexto_macro_actual(self, ticker: str) -> dict:
        def bajar(simbolo: str) -> pd.DataFrame:
            return _aplanar(yf.download(simbolo, period="10d", progress=False, auto_adjust=True)).dropna(subset=["Close"])

        df_stock, df_spy, df_vix, df_tnx = bajar(ticker), bajar("SPY"), bajar("^VIX"), bajar("^TNX")
        if len(df_stock) < 2 or len(df_spy) < 2 or df_vix.empty or df_tnx.empty:
            raise ValueError(f"Datos macro insuficientes para {ticker} (Yahoo no respondió).")

        return {
            "precio_actual": round(float(df_stock["Close"].iloc[-1]), 2),
            "variacion_1d_%": round(float((df_stock["Close"].iloc[-1] / df_stock["Close"].iloc[-2] - 1) * 100), 2),
            "spy_var_1d_%": round(float((df_spy["Close"].iloc[-1] / df_spy["Close"].iloc[-2] - 1) * 100), 2),
            "vix_actual": round(float(df_vix["Close"].iloc[-1]), 2),
            "bono_10y_%": round(float(df_tnx["Close"].iloc[-1]), 2),
        }

    @staticmethod
    def similitud_coseno(a, b) -> float:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / n) if n else 0.0

    def analizar_y_comparar(self, ticker: str, base_historica: list[dict], generar_tesis: bool = True,
                            noticias_detalle: list[dict] | None = None) -> dict:
        """`noticias_detalle` (opcional): titulares ya descargados, para no pedirlos dos veces."""
        if noticias_detalle is None:
            noticias_detalle = self.obtener_noticias_detalladas(ticker)
        titulares = self.obtener_noticias_en_vivo(ticker, noticias_detalle)
        calendario = self.obtener_calendario_economico(ticker)
        macro = self.obtener_contexto_macro_actual(ticker)
        agenda = "\n".join(
            f"- {e['fecha']} [{e['impacto']}] {e['evento']}" + (f" (previo {e['previo']}, pron. {e['pronostico']})" if e.get("previo") or e.get("pronostico") else "")
            for e in calendario) or "- Sin eventos de alto impacto detectados."

        prompt_vigia = (
            f"Eres el Agente Vigía de un fondo cuantitativo. Analiza estos titulares junto con los datos de hoy:\n"
            f"- Precio {ticker}: ${macro['precio_actual']} ({macro['variacion_1d_%']}%)\n"
            f"- SPY: {macro['spy_var_1d_%']}% | VIX: {macro['vix_actual']} | Bono 10Y: {macro['bono_10y_%']}%\n\n"
            "Titulares (de varias fuentes: Yahoo, Investing, Bloomberg Línea, TradingView, NYSE, Reuters, CNBC):\n"
            + "\n".join("- " + t for t in titulares) + "\n\n"
            "Agenda económica próxima (calendario):\n" + agenda + "\n\n"
            "Cruza los titulares con la agenda: indica si algún evento próximo puede cambiar el panorama. "
            "Devuelve ÚNICAMENTE un JSON con: "
            '"sentimiento_general" (ALCISTA | BAJISTA | NEUTRAL | VOLATIL_MIXTO), '
            '"puntaje_impacto" (entero 1 a 10), '
            '"catalizadores_clave" (lista de 2 a 3), "factores_riesgo_macro" (lista), '
            f'"resumen_ejecutivo" (2 frases sobre {ticker} y el entorno macro).'
        )
        diag = json.loads(limpiar_json(self.cerebro.filtrar_rapido(prompt_vigia)))
        diag.setdefault("sentimiento_general", "NEUTRAL")
        diag.setdefault("puntaje_impacto", 0)
        diag.setdefault("catalizadores_clave", [])
        diag.setdefault("factores_riesgo_macro", [])
        diag.setdefault("resumen_ejecutivo", "")

        firma = (
            f"Ticker: {ticker}. Sentimiento: {diag['sentimiento_general']}. "
            f"Situación: {diag['resumen_ejecutivo']} "
            f"Catalizadores: {', '.join(map(str, diag['catalizadores_clave']))}. "
            f"Riesgos macro: {', '.join(map(str, diag['factores_riesgo_macro']))}. "
            f"Contexto macro: SPY {macro['spy_var_1d_%']}%, VIX {macro['vix_actual']}, Bono 10Y {macro['bono_10y_%']}%."
        )
        vector_actual = self.cerebro.obtener_embedding(firma)

        comparaciones = []
        for ev in base_historica:
            sim = self.similitud_coseno(vector_actual, ev["embedding"])
            copia = {k: v for k, v in ev.items() if k != "embedding"}
            copia["similitud_cruda"] = round(sim, 4)
            comparaciones.append(copia)

        comparaciones.sort(key=lambda x: x["similitud_cruda"], reverse=True)
        n = len(comparaciones)
        # Los embeddings de texto casi nunca bajan de ~0.6: se reporta como RANGO relativo (1 = más cercano),
        # no como "% de similitud" literal.
        for i, e in enumerate(comparaciones):
            e["ranking_similitud"] = i + 1
            e["similitud_%"] = round(e["similitud_cruda"] * 100, 1)  # compatibilidad con la vista
        top = comparaciones[:4]

        if len(top) >= MIN_ANALOGOS_PARA_PROBABILIDAD:
            def p(c): return round(sum(1 for e in top if e[c] > 0) / len(top) * 100, 1)
            prob = {
                "prob_subida_5d": p("post_5d_%"),
                "prob_subida_15d": p("post_15d_%"),
                "prob_subida_30d": p("post_30d_%"),
                "retorno_esp_15d": round(float(np.mean([e["post_15d_%"] for e in top])), 2),
                "retorno_esp_30d": round(float(np.mean([e["post_30d_%"] for e in top])), 2),
                "n_analogos": len(top),
                # Con n=4 un porcentaje solo puede ser 0/25/50/75/100: se muestra "k de n" para no aparentar precisión
                "suben_5d": sum(1 for e in top if e["post_5d_%"] > 0),
                "suben_15d": sum(1 for e in top if e["post_15d_%"] > 0),
                "suben_30d": sum(1 for e in top if e["post_30d_%"] > 0),
                "confiable": False,  # n=4: solo contexto cualitativo, nunca probabilidad real
            }
        else:
            prob = {
                "prob_subida_5d": 50.0, "prob_subida_15d": 50.0, "prob_subida_30d": 50.0,
                "retorno_esp_15d": 0.0, "retorno_esp_30d": 0.0,
                "n_analogos": len(top), "suben_5d": 0, "suben_15d": 0, "suben_30d": 0, "confiable": False,
            }

        resumen = "\n".join(
            f"- {e['fecha']} (rango similitud #{e['ranking_similitud']} de {n} | {e['categoria']}): {e['catalizador']} "
            f"-> +5D {e['post_5d_%']}%, +15D {e['post_15d_%']}%, +30D {e['post_30d_%']}%"
            for e in top
        )
        prompt_estratega = (
            f"Eres un estratega de opciones prudente. Evalúa {ticker} (precio ${macro['precio_actual']}).\n\n"
            f"SITUACIÓN ACTUAL: {diag['resumen_ejecutivo']}\nRiesgos macro: {', '.join(map(str, diag['factores_riesgo_macro']))}\n\n"
            f"EVENTOS HISTÓRICOS MÁS PARECIDOS (solo {len(top)}, muestra pequeña):\n{resumen}\n\n"
            f"Resultado de los análogos: a 15D subieron {prob['suben_15d']} de {prob['n_analogos']} "
            f"(retorno medio {prob['retorno_esp_15d']}%); a 30D subieron {prob['suben_30d']} de {prob['n_analogos']} "
            f"(retorno medio {prob['retorno_esp_30d']}%).\n\n"
            "Redacta en español, máximo 3 párrafos cortos: 1) qué enseña la historia frente a hoy, "
            "2) sesgo (Alcista / Bajista / Esperar confirmación) y horizonte, 3) estructura de opciones posible "
            "y nivel de invalidación. Aclara que la muestra es pequeña y que no es asesoría financiera."
        )
        # El radar de GitHub Actions no usa la tesis: se omite para ahorrar una llamada a Gemini por ticker
        tesis = self.cerebro.analizar_profundo(prompt_estratega) if generar_tesis else ""

        return {
            "ticker": ticker,
            "macro": macro,
            "titulares": titulares,
            "noticias_detalle": noticias_detalle,
            "calendario": calendario,
            "diagnostico_noticias": diag,
            "top_analogos": top,
            "metricas_probabilidad": prob,
            "tesis_final": tesis,
        }
