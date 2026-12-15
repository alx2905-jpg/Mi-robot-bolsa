import json
import os
import time

import numpy as np
import pandas as pd
import yfinance as yf

from ai_brain import CerebroFinanciero, limpiar_json
from registro import logger

CACHE_DIR = os.environ.get("ARQUEOLOGO_CACHE_DIR", "cache_arqueologo")
CACHE_TTL_DIAS = 7  # el historial no cambia a diario: se refresca una vez por semana


def _aplanar(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


class AgenteArqueologo:
    """
    Detecta choques extremos del ticker (|z| >= 2.5), explica sus causas con IA,
    los vectoriza y extrae la curva de 30 días posteriores.
    El resultado se guarda en disco (JSON) para no gastar cuota de API en cada corrida.
    """

    def __init__(self):
        self.cerebro = CerebroFinanciero()

    # ----------------------------------------------------------------- caché
    def _ruta_cache(self, ticker: str, anos: int) -> str:
        # El modelo de embedding va en el nombre: vectores de modelos distintos no son comparables entre sí
        modelo = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in self.cerebro.embedding_model)
        return os.path.join(CACHE_DIR, f"{ticker.upper()}_{anos}y_{modelo}.json")

    def cargar_cache(self, ticker: str, anos: int) -> list[dict] | None:
        ruta = self._ruta_cache(ticker, anos)
        try:
            if not os.path.exists(ruta):
                return None
            if (time.time() - os.path.getmtime(ruta)) > CACHE_TTL_DIAS * 86400:
                return None
            with open(ruta, "r", encoding="utf-8") as f:
                datos = json.load(f)
            for e in datos:
                e["embedding"] = np.array(e["embedding"], dtype=np.float32)
            return datos
        except Exception as _e:
            logger.warning("cargar_cache: %s: %s", type(_e).__name__, _e)
            return None

    def guardar_cache(self, ticker: str, anos: int, base: list[dict]) -> None:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            serializable = [
                {**e, "embedding": [float(x) for x in e["embedding"]]} for e in base
            ]
            with open(self._ruta_cache(ticker, anos), "w", encoding="utf-8") as f:
                json.dump(serializable, f)
        except Exception as e:
            print(f"[Aviso] No se pudo guardar caché del Arqueólogo: {e}")

    def obtener_base_historica(self, ticker: str, anos: int = 12, top_n: int = 8) -> list[dict]:
        """Punto de entrada recomendado: usa caché en disco y solo regenera si está vencida."""
        base = self.cargar_cache(ticker, anos)
        if base:
            return base
        df_choques, completos = self.escanear_choques_historicos(ticker, anos, top_n)
        base = self.enriquecer_eventos_con_ia(ticker, df_choques, completos)
        self.guardar_cache(ticker, anos, base)
        return base

    # ----------------------------------------------------------------- datos
    def escanear_choques_historicos(
        self, ticker: str, anos: int = 12, top_n: int = 8
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        periodo = f"{anos}y"
        df_stock = yf.download(ticker, period=periodo, progress=False, auto_adjust=True)
        df_spy = yf.download("SPY", period=periodo, progress=False, auto_adjust=True)
        df_vix = yf.download("^VIX", period=periodo, progress=False, auto_adjust=True)
        df_tnx = yf.download("^TNX", period=periodo, progress=False, auto_adjust=True)

        if df_stock.empty:
            raise ValueError(f"No se encontraron datos históricos para {ticker}.")

        df_stock, df_spy, df_vix, df_tnx = map(_aplanar, (df_stock, df_spy, df_vix, df_tnx))

        datos = pd.DataFrame(index=df_stock.index)
        datos["Close"] = df_stock["Close"]
        datos["Retorno_1D_%"] = datos["Close"].pct_change() * 100
        # Volatilidad de los 20 días PREVIOS (shift 1): el propio choque no infla su denominador
        datos["Volatilidad_20D"] = datos["Retorno_1D_%"].rolling(20).std().shift(1)
        datos["Z_Score"] = datos["Retorno_1D_%"] / datos["Volatilidad_20D"]

        datos["Post_5D_%"] = (datos["Close"].shift(-5) / datos["Close"] - 1) * 100
        datos["Post_15D_%"] = (datos["Close"].shift(-15) / datos["Close"] - 1) * 100
        datos["Post_30D_%"] = (datos["Close"].shift(-30) / datos["Close"] - 1) * 100

        datos["SPY_1D_%"] = df_spy["Close"].pct_change().reindex(datos.index) * 100
        datos["VIX_Nivel"] = df_vix["Close"].reindex(datos.index).ffill()
        datos["Bono_10Y_%"] = df_tnx["Close"].reindex(datos.index).ffill()

        choques = datos[datos["Z_Score"].abs() >= 2.5].dropna(subset=["Post_30D_%"]).copy()
        choques["Anio_Semana"] = choques.index.strftime("%Y-%U")
        choques["Abs_Z"] = choques["Z_Score"].abs()
        choques = choques.sort_values("Abs_Z", ascending=False).drop_duplicates("Anio_Semana")

        top = choques.head(top_n).sort_index(ascending=False)
        return top, datos

    def enriquecer_eventos_con_ia(
        self, ticker: str, df_choques: pd.DataFrame, datos_completos: pd.DataFrame
    ) -> list[dict]:
        lista = [
            f"- Fecha: {f.strftime('%Y-%m-%d')} | Movimiento {ticker}: {r['Retorno_1D_%']:.2f}% | "
            f"SPY: {r['SPY_1D_%']:.2f}% | VIX: {r['VIX_Nivel']:.1f} | Bono 10Y: {r['Bono_10Y_%']:.2f}%"
            for f, r in df_choques.iterrows()
        ]
        prompt = (
            f"Actúa como historiador financiero cuantitativo. Para {ticker} se detectaron estos choques:\n\n"
            + "\n".join(lista)
            + "\n\nPara CADA fecha indica qué ocurrió con la empresa o la economía en ese día. "
            "Si NO sabes con certeza qué pasó, responde 'sin catalizador identificado' en lugar de inventar. "
            "Devuelve ÚNICAMENTE un arreglo JSON, cada objeto con las claves: "
            '"fecha" (YYYY-MM-DD), "categoria" (MACRO_RECESION | EARNINGS | REGULACION_GEOPOLITICA | '
            'SECTORIAL | TASAS_INFLACION | SIN_CLASIFICAR), "catalizador_historico" (1-2 frases), '
            '"perfil_riesgo" (régimen de mercado de ese momento).'
        )

        try:
            eventos_ia = json.loads(limpiar_json(self.cerebro.analizar_profundo(prompt)))
            if isinstance(eventos_ia, dict):  # algunos modelos envuelven el arreglo
                eventos_ia = next((v for v in eventos_ia.values() if isinstance(v, list)), [])
        except Exception as e:
            print(f"[Aviso] El historiador IA falló ({e}); se usan etiquetas objetivas.")
            eventos_ia = []

        mapa = {item.get("fecha"): item for item in eventos_ia if isinstance(item, dict)}
        base = []

        for fecha, fila in df_choques.iterrows():
            f_str = fecha.strftime("%Y-%m-%d")
            info = mapa.get(f_str) or {
                "categoria": "SIN_CLASIFICAR",
                "catalizador_historico": "Movimiento anómalo sin catalizador identificado.",
                "perfil_riesgo": f"VIX {fila['VIX_Nivel']:.1f}, Bono 10Y {fila['Bono_10Y_%']:.2f}%",
            }

            pos = datos_completos.index.get_loc(fecha)
            ventana = datos_completos["Close"].iloc[pos:pos + 31].values
            if len(ventana) > 1 and ventana[0] != 0:
                curva = [round(float((p / ventana[0] - 1) * 100), 2) for p in ventana]
            else:
                curva = [0.0]

            firma = (
                f"Ticker: {ticker}. Categoría: {info.get('categoria')}. "
                f"Evento: {info.get('catalizador_historico')} "
                f"Contexto macro: SPY {fila['SPY_1D_%']:.2f}%, VIX {fila['VIX_Nivel']:.1f}, "
                f"Bono 10Y {fila['Bono_10Y_%']:.2f}%. Perfil: {info.get('perfil_riesgo')}"
            )

            base.append({
                "fecha": f_str,
                "retorno_dia_%": round(float(fila["Retorno_1D_%"]), 2),
                "z_score": round(float(fila["Z_Score"]), 2),
                "vix": round(float(fila["VIX_Nivel"]), 2),
                "bono_10y_%": round(float(fila["Bono_10Y_%"]), 2),
                "spy_1d_%": round(float(fila["SPY_1D_%"]), 2),
                "post_5d_%": round(float(fila["Post_5D_%"]), 2),
                "post_15d_%": round(float(fila["Post_15D_%"]), 2),
                "post_30d_%": round(float(fila["Post_30D_%"]), 2),
                "curva_30d_%": curva,
                "categoria": info.get("categoria", "SIN_CLASIFICAR"),
                "catalizador": info.get("catalizador_historico", ""),
                "embedding": self.cerebro.obtener_embedding(firma),
            })

        return base
