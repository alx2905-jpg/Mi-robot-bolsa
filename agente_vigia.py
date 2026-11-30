import urllib.request
import xml.etree.ElementTree as ET
import yfinance as yf
import pandas as pd
from ai_brain import CerebroFinanciero


class AgenteVigíaComparador:
    """
    Captura noticias en vivo y el régimen macro actual, filtra el ruido con Groq
    y compara la situación presente contra los eventos históricos mediante similitud vectorial.
    """

    def __init__(self):
        self.cerebro = CerebroFinanciero()

    def obtener_noticias_en_vivo(self, ticker: str, limite: int = 15) -> list[str]:
        """
        Extrae titulares recientes usando yfinance (compatible con el formato nuevo de 2026)
        y complementa con feed RSS financiero gratuito.
        """
        titulares = []

        # 1. Fuente primaria: yfinance
        try:
            stock = yf.Ticker(ticker)
            noticias_yf = stock.news or []
            for item in noticias_yf[:limite]:
                # Compatibilidad con estructura anidada 'content' y estructura plana
                if "content" in item and isinstance(item["content"], dict):
                    titulo = item["content"].get("title", "")
                else:
                    titulo = item.get("title", "")
                if titulo and titulo not in titulares:
                    titulares.append(titulo)
        except Exception as e:
            print(f"[Aviso] Error leyendo noticias de yfinance para {ticker}: {e}")

        # 2. Fuente de respaldo/complemento: RSS de Google News Finanzas
        if len(titulares) < 6:
            try:
                url_rss = f"https://news.google.com/rss/search?q={ticker}+stock+market&hl=en-US&gl=US&ceid=US:en"
                req = urllib.request.Request(url_rss, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    xml_data = resp.read()
                root = ET.fromstring(xml_data)
                for item in root.findall(".//item")[:limite]:
                    titulo = item.findtext("title")
                    if titulo and titulo not in titulares:
                        titulares.append(titulo)
            except Exception as e:
                print(f"[Aviso] Error leyendo RSS para {ticker}: {e}")

        return titulares[:limite]

    def obtener_contexto_macro_actual(self, ticker: str) -> dict:
        """
        Obtiene los niveles actuales de precio, variación reciente, VIX, SPY y Bono 10Y.
        """
        def ultimo_dato(simbolo: str):
            df = yf.download(simbolo, period="5d", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty or len(df) < 2:
                return 0.0, 0.0
            cierre_hoy = float(df["Close"].iloc[-1])
            cierre_ayer = float(df["Close"].iloc[-2])
            var_1d = ((cierre_hoy / cierre_ayer) - 1) * 100
            return round(cierre_hoy, 2), round(var_1d, 2)

        precio_ticker, var_ticker = ultimo_dato(ticker)
        precio_spy, var_spy = ultimo_dato("SPY")
        nivel_vix, _ = ultimo_dato("^VIX")
        bono_10y, _ = ultimo_dato("^TNX")

        return {
            "ticker": ticker,
            "precio_actual": precio_ticker,
            "variacion_1d_%": var_ticker,
            "spy_var_1d_%": var_spy,
            "vix_actual": nivel_vix,
            "bono_10y_%": bono_10y,
        }

    def analizar_y_comparar(self, ticker: str, base_historica: list[dict]) -> dict:
        """
        Ejecuta el ciclo completo:
        1. Lee noticias y macro en vivo.
        2. Clasifica noticias con Groq.
        3. Calcula la similitud exacta (%) contra cada evento histórico del Arqueólogo.
        4. Redacta el veredicto probabilístico con Gemini.
        """
        titulares = self.obtener_noticias_en_vivo(ticker)
        macro = self.obtener_contexto_macro_actual(ticker)

        if not titulares:
            titulares = [f"Sin titulares recientes extraordinarios para {ticker}; movimiento guiado por flujo técnico y macro."]

        diagnostico_noticias = self.cerebro.filtrar_noticias_rapido(titulares, ticker)

        # Construir firma semántica del momento presente
        firma_actual = (
            f"Ticker: {ticker}. Sentimiento: {diagnostico_noticias.get('sentimiento_general')}. "
            f"Catalizadores actuales: {', '.join(diagnostico_noticias.get('catalizadores_clave', []))}. "
            f"Riesgos macro: {', '.join(diagnostico_noticias.get('factores_riesgo_macro', []))}. "
            f"Resumen: {diagnostico_noticias.get('resumen_ejecutivo', '')}. "
            f"Contexto macro: SPY {macro['spy_var_1d_%']}%, VIX {macro['vix_actual']}, "
            f"Bono 10Y {macro['bono_10y_%']}%."
        )
        vector_actual = self.cerebro.obtener_embedding(firma_actual)

        # Calcular similitud contra cada choque histórico
        analogos = []
        for evento in base_historica:
            similitud = self.cerebro.calcular_similitud(vector_actual, evento["embedding"])
            # Ajuste cuantitativo ligero por cercanía de régimen de volatilidad (VIX)
            diff_vix = abs(macro["vix_actual"] - evento["vix"])
            bonus_macro = max(0.0, 5.0 - (diff_vix * 0.4))
            similitud_total = round(min(99.9, similitud + bonus_macro), 2)

            copia_evento = {k: v for k, v in evento.items() if k != "embedding"}
            copia_evento["similitud_%"] = similitud_total
            analogos.append(copia_evento)

        # Ordenar de mayor a menor similitud
        analogos.sort(key=lambda x: x["similitud_%"], reverse=True)
        top_analogos = analogos[:4]

        # Calcular probabilidades empíricas basadas en el Top 4 de análogos históricos
        prob_subida_5d = round(sum(1 for a in top_analogos if a["post_5d_%"] > 0) / len(top_analogos) * 100, 1)
        prob_subida_15d = round(sum(1 for a in top_analogos if a["post_15d_%"] > 0) / len(top_analogos) * 100, 1)
        prob_subida_30d = round(sum(1 for a in top_analogos if a["post_30d_%"] > 0) / len(top_analogos) * 100, 1)

        retorno_esp_15d = round(sum(a["post_15d_%"] for a in top_analogos) / len(top_analogos), 2)
        retorno_esp_30d = round(sum(a["post_30d_%"] for a in top_analogos) / len(top_analogos), 2)

        # Redactar tesis estratégica final con Gemini
        resumen_analogos_txt = "\n".join([
            f"- {a['fecha']} (Similitud {a['similitud_%']}% | Categoría: {a['categoria']}): {a['catalizador']} "
            f"-> Retorno posterior real: +5D: {a['post_5d_%']}%, +15D: {a['post_15d_%']}%, +30D: {a['post_30d_%']}%"
            for a in top_analogos
        ])

        prompt_estratega = f"""
        Eres el Agente Estratega Cuantitativo de un desk de opciones.
        Analiza el cruce entre la situación ACTUAL de {ticker} (${macro['precio_actual']}, VIX {macro['vix_actual']}, Bono 10Y {macro['bono_10y_%']}%)
        y sus análogos históricos más cercanos:

        SITUACIÓN ACTUAL:
        {diagnostico_noticias.get('resumen_ejecutivo')}
        Catalizadores: {diagnostico_noticias.get('catalizadores_clave')}

        ANÁLOGOS HISTÓRICOS DETECTADOS:
        {resumen_analogos_txt}

        PROBABILIDAD EMPÍRICA DE REBOTE/SUBIDA:
        - A 5 días: {prob_subida_5d}%
        - A 15 días: {prob_subida_15d}% (Retorno promedio: {retorno_esp_15d}%)
        - A 30 días: {prob_subida_30d}% (Retorno promedio: {retorno_esp_30d}%)

        Entrega un informe ejecutivo breve y accionable en español con:
        1. **Paralelismo Histórico Clave:** Por qué el escenario actual se parece al análogo #1 y qué diferencia importante existe.
        2. **Escenario Probabilístico (5 a 30 días):** Qué esperar en términos de dirección y volatilidad.
        3. **Enfoque Sugerido para Opciones:** Si conviene más compra direccional (Calls/Puts), spreads o venta de prima dado el VIX actual ({macro['vix_actual']}).
        """

        tesis_final = self.cerebro.analizar_profundo(prompt_estratega)

        return {
            "macro": macro,
            "titulares": titulares,
            "diagnostico_noticias": diagnostico_noticias,
            "top_analogos": top_analogos,
            "metricas_probabilidad": {
                "prob_subida_5d": prob_subida_5d,
                "prob_subida_15d": prob_subida_15d,
                "prob_subida_30d": prob_subida_30d,
                "retorno_esp_15d": retorno_esp_15d,
                "retorno_esp_30d": retorno_esp_30d,
            },
            "tesis_final": tesis_final,
        }
