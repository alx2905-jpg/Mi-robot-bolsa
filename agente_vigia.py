import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import numpy as np
import yfinance as yf
from ai_brain import CerebroFinanciero


class AgenteVigíaComparador:
    """
    Captura noticias corporativas (Yahoo Finance + Google News RSS), pulso
    macroeconómico en vivo (Fed, tasas, inflación, SPY, VIX, Bono 10Y) y los
    compara por similitud vectorial contra los choques históricos del Arqueólogo.
    """

    def __init__(self):
        self.cerebro = CerebroFinanciero()

    def _leer_google_news_rss(self, consulta: str, limite: int = 5) -> list[str]:
        """
        Consulta el feed RSS público de Google News (sin API key ni suscripción)
        para capturar titulares de última hora de medios financieros globales.
        """
        titulares = []
        try:
            query_codificada = urllib.parse.quote(consulta)
            url = f"https://news.google.com/rss/search?q={query_codificada}&hl=en-US&gl=US&ceid=US:en"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            for item in root.findall("./channel/item")[:limite]:
                titulo_el = item.find("title")
                pub_el = item.find("pubDate")
                if titulo_el is not None and titulo_el.text:
                    fecha_corta = pub_el.text[:16] if (pub_el is not None and pub_el.text) else "Hoy"
                    titulares.append(f"{titulo_el.text.strip()} ({fecha_corta})")
        except Exception:
            pass
        return titulares

    def obtener_noticias_en_vivo(self, ticker: str) -> list[str]:
        """
        Fusión multi-fuente:
        1. Noticias directas del ticker en Yahoo Finance.
        2. Noticias de última hora del ticker en Google News RSS.
        3. Titulares macroeconómicos clave (Fed, inflación, aranceles) en Google News RSS.
        """
        titulares_unificados = []
        vistos = set()

        # Fuente 1: Yahoo Finance (corporativo directo)
        try:
            activo = yf.Ticker(ticker)
            noticias_raw = activo.news or []
            for item in noticias_raw[:6]:
                contenido = item.get("content", item) if isinstance(item, dict) else {}
                titulo = contenido.get("title") or item.get("title")
                if titulo:
                    limpio = titulo.strip()
                    clave = limpio.lower()[:45]
                    if clave not in vistos:
                        vistos.add(clave)
                        titulares_unificados.append(f"[Yahoo Finance] {limpio}")
        except Exception:
            pass

        # Fuente 2: Google News RSS específico del activo
        rss_ticker = self._leer_google_news_rss(f"{ticker} stock OR earnings OR analyst", limite=5)
        for t in rss_ticker:
            clave = t.lower()[:45]
            if clave not in vistos:
                vistos.add(clave)
                titulares_unificados.append(f"[Google News • {ticker}] {t}")

        # Fuente 3: Radar Macroeconómico (Fed / Tasas / Mercado USA)
        rss_macro = self._leer_google_news_rss("Federal Reserve interest rates OR US stock market inflation", limite=3)
        for t in rss_macro:
            clave = t.lower()[:45]
            if clave not in vistos:
                vistos.add(clave)
                titulares_unificados.append(f"[Radar Macro Fed] {t}")

        if not titulares_unificados:
            titulares_unificados.append(f"Sin titulares recientes disponibles para {ticker}; evaluar por acción de precio y régimen VIX.")

        return titulares_unificados[:12]

    def obtener_contexto_macro_actual(self, ticker: str) -> dict:
        """
        Descarga el estado actual de la acción y los indicadores macro clave.
        """
        df_stock = yf.download(ticker, period="5d", progress=False)
        df_spy = yf.download("SPY", period="5d", progress=False)
        df_vix = yf.download("^VIX", period="5d", progress=False)
        df_tnx = yf.download("^TNX", period="5d", progress=False)

        for df in [df_stock, df_spy, df_vix, df_tnx]:
            if isinstance(df.columns, type(df_stock.columns)) and getattr(df.columns, "nlevels", 1) > 1:
                df.columns = df.columns.get_level_values(0)

        ret_stock = (df_stock["Close"].iloc[-1] / df_stock["Close"].iloc[-2] - 1) * 100
        ret_spy = (df_spy["Close"].iloc[-1] / df_spy["Close"].iloc[-2] - 1) * 100
        vix_actual = float(df_vix["Close"].iloc[-1])
        tnx_actual = float(df_tnx["Close"].iloc[-1])
        precio_actual = float(df_stock["Close"].iloc[-1])

        return {
            "precio_actual": round(precio_actual, 2),
            "variacion_1d_%": round(float(ret_stock), 2),
            "spy_var_1d_%": round(float(ret_spy), 2),
            "vix_actual": round(vix_actual, 2),
            "bono_10y_%": round(tnx_actual, 2),
        }

    def similitud_coseno(self, vec_a: list[float], vec_b: list[float]) -> float:
        a = np.array(vec_a, dtype=float)
        b = np.array(vec_b, dtype=float)
        norma = np.linalg.norm(a) * np.linalg.norm(b)
        if norma == 0:
            return 0.0
        return float(np.dot(a, b) / norma)

    def analizar_y_comparar(self, ticker: str, base_historica: list[dict]) -> dict:
        """
        Ejecuta el flujo completo del Agente Vigía + Agente Estratega:
        1. Filtra noticias multi-fuente (Yahoo + Google News + Macro Fed) con Groq.
        2. Vectoriza la situación actual con Gemini Embeddings.
        3. Calcula similitud coseno contra todos los choques históricos.
        4. Proyecta probabilidades empíricas y emite tesis de trading en opciones.
        """
        titulares = self.obtener_noticias_en_vivo(ticker)
        macro = self.obtener_contexto_macro_actual(ticker)

        # Paso 1: Filtrado rápido de noticias con Groq
        prompt_vigia = f"""
        Eres el Agente Vigía de un fondo cuantitativo. Analiza estos titulares en vivo
        (corporativos de {ticker} y macroeconómicos de la Fed/mercado) junto con los datos de hoy:
        - Precio {ticker}: ${macro['precio_actual']} ({macro['variacion_1d_%']}%)
        - S&P 500 (SPY): {macro['spy_var_1d_%']}% | VIX: {macro['vix_actual']} | Bono 10Y: {macro['bono_10y_%']}%

        Titulares recopilados:
        {chr(10).join('- ' + t for t in titulares)}

        Devuelve ÚNICAMENTE un JSON válido con:
        {{
            "sentimiento_general": "ALCISTA | BAJISTA | NEUTRAL | VOLATIL_MIXTO",
            "puntaje_impacto": 1 a 10,
            "catalizadores_clave": ["lista corta de 2 a 3 catalizadores reales hoy"],
            "factores_riesgo_macro": ["lista de riesgos macro o sectoriales presentes hoy"],
            "resumen_ejecutivo": "Síntesis de 2 frases de la situación actual de {ticker} y el entorno macro"
        }}
        """
        res_vigia_raw = self.cerebro.filtrar_rapido(prompt_vigia)
        limpio_vigia = res_vigia_raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        diagnostico_actual = json.loads(limpio_vigia)

        # Paso 2: Crear firma semántica actual y vectorizar
        firma_actual = (
            f"Ticker: {ticker}. Sentimiento: {diagnostico_actual['sentimiento_general']}. "
            f"Situación: {diagnostico_actual['resumen_ejecutivo']} "
            f"Catalizadores: {', '.join(diagnostico_actual['catalizadores_clave'])}. "
            f"Riesgos macro: {', '.join(diagnostico_actual['factores_riesgo_macro'])}. "
            f"Contexto macro: SPY {macro['spy_var_1d_%']}%, VIX {macro['vix_actual']}, Bono 10Y {macro['bono_10y_%']}%."
        )
        vector_actual = self.cerebro.obtener_embedding(firma_actual)

        # Paso 3: Comparar contra los eventos históricos del Arqueólogo
        comparaciones = []
        for evento in base_historica:
            sim = self.similitud_coseno(vector_actual, evento["embedding"])
            copia = {k: v for k, v in evento.items() if k != "embedding"}
            copia["similitud_%"] = round(sim * 100, 1)
            comparaciones.append(copia)

        comparaciones.sort(key=lambda x: x["similitud_%"], reverse=True)
        top_analogos = comparaciones[:4]

        # Calcular métricas estadísticas empíricas de los 4 análogos más cercanos
        prob_subida_5d = round(sum(1 for e in top_analogos if e["post_5d_%"] > 0) / len(top_analogos) * 100, 1)
        prob_subida_15d = round(sum(1 for e in top_analogos if e["post_15d_%"] > 0) / len(top_analogos) * 100, 1)
        prob_subida_30d = round(sum(1 for e in top_analogos if e["post_30d_%"] > 0) / len(top_analogos) * 100, 1)
        retorno_esp_15d = round(float(np.mean([e["post_15d_%"] for e in top_analogos])), 2)
        retorno_esp_30d = round(float(np.mean([e["post_30d_%"] for e in top_analogos])), 2)

        # Paso 4: Síntesis final con el Agente Estratega (Gemini Pro/Flash)
        resumen_analogos = "\n".join([
            f"- {e['fecha']} (Similitud {e['similitud_%']}% | Cat: {e['categoria']}): {e['catalizador']} "
            f"-> Retornos posteriores: +5D: {e['post_5d_%']}%, +15D: {e['post_15d_%']}%, +30D: {e['post_30d_%']}%"
            for e in top_analogos
        ])

        prompt_estratega = f"""
        Eres el Agente Estratega Senior de Opciones. Evalúa la acción {ticker} (Precio: ${macro['precio_actual']}).

        SITUACIÓN ACTUAL (Agente Vigía):
        {diagnostico_actual['resumen_ejecutivo']}
        Riesgos macro: {', '.join(diagnostico_actual['factores_riesgo_macro'])}

        EVENTOS HISTÓRICOS MÁS SIMILARES (Agente Arqueólogo):
        {resumen_analogos}

        PROBABILIDADES EMPÍRICAS DE LOS ANÁLOGOS:
        - Probabilidad de rebote/subida a 5 días: {prob_subida_5d}%
        - Probabilidad de subida a 15 días: {prob_subida_15d}% (Retorno promedio: {retorno_esp_15d}%)
        - Probabilidad de subida a 30 días: {prob_subida_30d}% (Retorno promedio: {retorno_esp_30d}%)

        Redacta un veredicto ejecutivo claro, objetivo y accionable en español (máximo 3 párrafos cortos) con:
        1. Qué nos enseña la historia al compararla con las noticias y el entorno macro de hoy.
        2. Sesgo direccional sugerido (Alcista / Bajista / Esperar confirmación) y horizonte temporal ideal.
        3. Estructura de opciones recomendada (ej. Long Call, Long Put, Bull Call Spread o Bear Put Spread) y nivel clave de invalidación.
        """
        tesis_estratega = self.cerebro.analizar_profundo(prompt_estratega)

        return {
            "ticker": ticker,
            "macro": macro,
            "titulares": titulares,
            "diagnostico_noticias": diagnostico_actual,
            "top_analogos": top_analogos,
            "metricas_probabilidad": {
                "prob_subida_5d": prob_subida_5d,
                "prob_subida_15d": prob_subida_15d,
                "prob_subida_30d": prob_subida_30d,
                "retorno_esp_15d": retorno_esp_15d,
                "retorno_esp_30d": retorno_esp_30d,
            },
            "tesis_final": tesis_estratega,
        }
