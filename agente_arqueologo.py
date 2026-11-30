import yfinance as yf
import pandas as pd
import numpy as np
import json
from ai_brain import CerebroFinanciero


class AgenteArqueologo:
    """
    Escanea el historial de precios y contexto macro (SPY, VIX, TNX) de un ticker,
    detecta anomalías extremas (>2.5 desviaciones estándar), reconstruye sus causas
    y extrae la trayectoria diaria completa de los 30 días posteriores.
    """

    def __init__(self):
        self.cerebro = CerebroFinanciero()

    def escanear_choques_historicos(self, ticker: str, anos: int = 12, top_n: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Identifica los eventos de mayor impacto en el historial del ticker y devuelve
        tanto el resumen de choques como la serie completa de precios para extraer curvas.
        """
        periodo = f"{anos}y"
        df_stock = yf.download(ticker, period=periodo, progress=False)
        df_spy = yf.download("SPY", period=periodo, progress=False)
        df_vix = yf.download("^VIX", period=periodo, progress=False)
        df_tnx = yf.download("^TNX", period=periodo, progress=False)

        if df_stock.empty:
            raise ValueError(f"No se encontraron datos históricos para {ticker}.")

        for df in [df_stock, df_spy, df_vix, df_tnx]:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

        datos = pd.DataFrame(index=df_stock.index)
        datos["Close"] = df_stock["Close"]
        datos["Retorno_1D_%"] = datos["Close"].pct_change() * 100
        datos["Volatilidad_20D"] = datos["Retorno_1D_%"].rolling(20).std()
        datos["Z_Score"] = datos["Retorno_1D_%"] / datos["Volatilidad_20D"]

        datos["Post_5D_%"] = (datos["Close"].shift(-5) / datos["Close"] - 1) * 100
        datos["Post_15D_%"] = (datos["Close"].shift(-15) / datos["Close"] - 1) * 100
        datos["Post_30D_%"] = (datos["Close"].shift(-30) / datos["Close"] - 1) * 100

        datos["SPY_1D_%"] = df_spy["Close"].pct_change() * 100
        datos["VIX_Nivel"] = df_vix["Close"]
        datos["Bono_10Y_%"] = df_tnx["Close"]

        choques = datos[datos["Z_Score"].abs() >= 2.5].dropna(subset=["Post_30D_%"]).copy()

        choques["Anio_Semana"] = choques.index.strftime("%Y-%U")
        choques["Abs_Z"] = choques["Z_Score"].abs()
        choques = choques.sort_values("Abs_Z", ascending=False).drop_duplicates("Anio_Semana")

        top_choques = choques.head(top_n).sort_index(ascending=False)
        return top_choques, datos

    def enriquecer_eventos_con_ia(self, ticker: str, df_choques: pd.DataFrame, datos_completos: pd.DataFrame) -> list[dict]:
        """
        Cruza las fechas y variables macro de cada choque con el conocimiento histórico
        del Cerebro IA, genera su embedding y extrae la curva diaria de los 30 días posteriores.
        """
        lista_fechas = []
        for fecha, fila in df_choques.iterrows():
            lista_fechas.append(
                f"- Fecha: {fecha.strftime('%Y-%m-%d')} | Movimiento {ticker}: {fila['Retorno_1D_%']:.2f}% | "
                f"SPY: {fila['SPY_1D_%']:.2f}% | VIX: {fila['VIX_Nivel']:.1f} | Bono 10Y: {fila['Bono_10Y_%']:.2f}%"
            )

        prompt = f"""
        Actúa como un historiador financiero cuantitativo. Para la acción {ticker}, se detectaron
        los siguientes choques estadísticos extremos en su historial:

        {chr(10).join(lista_fechas)}

        Para CADA fecha, identifica qué ocurrió exactamente con {ticker} o con la economía global/sectorial
        en esa fecha específica. Devuelve ÚNICAMENTE un arreglo JSON válido donde cada objeto tenga:
        {{
            "fecha": "YYYY-MM-DD",
            "categoria": "MACRO_RECESION | EARNINGS | REGULACION_GEOPOLITICA | SECTORIAL | TASAS_INFLACION",
            "catalizador_historico": "Explicación precisa de 1 a 2 frases del evento real ocurrido ese día",
            "perfil_riesgo": "Descripción técnica y macro del régimen de mercado en ese momento"
        }}
        """

        respuesta_raw = self.cerebro.analizar_profundo(prompt)
        limpio = respuesta_raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        eventos_ia = json.loads(limpio)

        mapa_ia = {item["fecha"]: item for item in eventos_ia}
        base_conocimiento = []

        for fecha, fila in df_choques.iterrows():
            f_str = fecha.strftime("%Y-%m-%d")
            info_ia = mapa_ia.get(f_str, {
                "categoria": "NO_CLASIFICADO",
                "catalizador_historico": "Movimiento anómalo de volatilidad sin etiqueta.",
                "perfil_riesgo": f"VIX en {fila['VIX_Nivel']:.1f}, Bono 10Y en {fila['Bono_10Y_%']:.2f}%"
            })

            # Extraer trayectoria diaria exacta de los 30 días posteriores (Día 0 a Día 30)
            pos_idx = datos_completos.index.get_loc(fecha)
            ventana_30d = datos_completos["Close"].iloc[pos_idx:pos_idx + 31].values
            if len(ventana_30d) > 1 and ventana_30d[0] != 0:
                curva_retorno_pct = [round(float((p / ventana_30d[0] - 1) * 100), 2) for p in ventana_30d]
            else:
                curva_retorno_pct = [0.0]

            firma_semantica = (
                f"Ticker: {ticker}. Categoría: {info_ia['categoria']}. "
                f"Evento: {info_ia['catalizador_historico']} "
                f"Contexto macro: SPY {fila['SPY_1D_%']:.2f}%, VIX {fila['VIX_Nivel']:.1f}, "
                f"Bono 10Y {fila['Bono_10Y_%']:.2f}%. Perfil: {info_ia['perfil_riesgo']}"
            )
            vector = self.cerebro.obtener_embedding(firma_semantica)

            base_conocimiento.append({
                "fecha": f_str,
                "retorno_dia_%": round(float(fila["Retorno_1D_%"]), 2),
                "vix": round(float(fila["VIX_Nivel"]), 2),
                "bono_10y_%": round(float(fila["Bono_10Y_%"]), 2),
                "post_5d_%": round(float(fila["Post_5D_%"]), 2),
                "post_15d_%": round(float(fila["Post_15D_%"]), 2),
                "post_30d_%": round(float(fila["Post_30D_%"]), 2),
                "curva_30d_%": curva_retorno_pct,
                "categoria": info_ia["categoria"],
                "catalizador": info_ia["catalizador_historico"],
                "embedding": vector
            })

        return base_conocimiento
