import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import yfinance as yf

from ai_brain import CerebroFinanciero, limpiar_json

MIN_ANALOGOS_PARA_PROBABILIDAD = 4


def _aplanar(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


class AgenteVigíaComparador:
    """
    Captura noticias (Yahoo + Google News RSS) y macro en vivo, y compara la situación
    de hoy contra los choques históricos del Arqueólogo por similitud de embeddings.
    """

    def __init__(self):
        self.cerebro = CerebroFinanciero()

    def _leer_google_news_rss(self, consulta: str, limite: int = 5) -> list[str]:
        titulares = []
        try:
            q = urllib.parse.quote(consulta)
            url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                root = ET.fromstring(resp.read())
            for item in root.findall("./channel/item")[:limite]:
                t, p = item.find("title"), item.find("pubDate")
                if t is not None and t.text:
                    fecha = p.text[:16] if (p is not None and p.text) else "Hoy"
                    titulares.append(f"{t.text.strip()} ({fecha})")
        except Exception:
            pass
        return titulares

    def obtener_noticias_en_vivo(self, ticker: str) -> list[str]:
        unificados, vistos = [], set()

        def agregar(prefijo: str, titulo: str):
            clave = titulo.lower()[:45]
            if clave not in vistos:
                vistos.add(clave)
                unificados.append(f"[{prefijo}] {titulo}")

        try:
            for item in (yf.Ticker(ticker).news or [])[:6]:
                contenido = item.get("content", item) if isinstance(item, dict) else {}
                titulo = contenido.get("title") or item.get("title")
                if titulo:
                    agregar("Yahoo Finance", titulo.strip())
        except Exception:
            pass

        for t in self._leer_google_news_rss(f"{ticker} stock OR earnings OR analyst", 5):
            agregar(f"Google News • {ticker}", t)
        for t in self._leer_google_news_rss("Federal Reserve interest rates OR US stock market inflation", 3):
            agregar("Radar Macro Fed", t)

        if not unificados:
            unificados.append(f"Sin titulares recientes para {ticker}; evaluar por precio y régimen VIX.")
        return unificados[:12]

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

    def analizar_y_comparar(self, ticker: str, base_historica: list[dict]) -> dict:
        titulares = self.obtener_noticias_en_vivo(ticker)
        macro = self.obtener_contexto_macro_actual(ticker)

        prompt_vigia = (
            f"Eres el Agente Vigía de un fondo cuantitativo. Analiza estos titulares junto con los datos de hoy:\n"
            f"- Precio {ticker}: ${macro['precio_actual']} ({macro['variacion_1d_%']}%)\n"
            f"- SPY: {macro['spy_var_1d_%']}% | VIX: {macro['vix_actual']} | Bono 10Y: {macro['bono_10y_%']}%\n\n"
            "Titulares:\n" + "\n".join("- " + t for t in titulares) + "\n\n"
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
                "confiable": False,  # n=4: solo contexto cualitativo, nunca probabilidad real
            }
        else:
            prob = {
                "prob_subida_5d": 50.0, "prob_subida_15d": 50.0, "prob_subida_30d": 50.0,
                "retorno_esp_15d": 0.0, "retorno_esp_30d": 0.0,
                "n_analogos": len(top), "confiable": False,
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
            f"Resultado de los análogos: subida a 15D en {prob['prob_subida_15d']}% de los casos "
            f"(retorno medio {prob['retorno_esp_15d']}%), a 30D {prob['prob_subida_30d']}% "
            f"(retorno medio {prob['retorno_esp_30d']}%).\n\n"
            "Redacta en español, máximo 3 párrafos cortos: 1) qué enseña la historia frente a hoy, "
            "2) sesgo (Alcista / Bajista / Esperar confirmación) y horizonte, 3) estructura de opciones posible "
            "y nivel de invalidación. Aclara que la muestra es pequeña y que no es asesoría financiera."
        )
        tesis = self.cerebro.analizar_profundo(prompt_estratega)

        return {
            "ticker": ticker,
            "macro": macro,
            "titulares": titulares,
            "diagnostico_noticias": diag,
            "top_analogos": top,
            "metricas_probabilidad": prob,
            "tesis_final": tesis,
        }
