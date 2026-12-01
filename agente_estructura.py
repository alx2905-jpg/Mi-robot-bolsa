import os
import json
import urllib.request
import numpy as np
import pandas as pd


class AgenteEstructuraMercado:
    """
    Agente Cuantitativo e Institucional especializado en Acción del Precio (Price Action),
    Smart Money Concepts (CHoCH / BOS), Soportes/Resistencias dinámicos y Gestión de Riesgo.
    """

    def __init__(self):
        self.gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.groq_key = os.environ.get("GROQ_API_KEY", "").strip()

    def _detectar_pivotes(self, df: pd.DataFrame, ventana: int = 5) -> tuple[list[dict], list[dict]]:
        """Identifica Swing Highs y Swing Lows confirmados usando ventanas locales."""
        highs = df["High"].values
        lows = df["Low"].values
        fechas = [str(idx)[:10] for idx in df.index]

        swing_highs = []
        swing_lows = []

        for i in range(ventana, len(df) - ventana):
            rango_h = highs[i - ventana : i + ventana + 1]
            rango_l = lows[i - ventana : i + ventana + 1]

            if highs[i] == np.max(rango_h):
                swing_highs.append({"idx": i, "fecha": fechas[i], "precio": float(highs[i])})
            if lows[i] == np.min(rango_l):
                swing_lows.append({"idx": i, "fecha": fechas[i], "precio": float(lows[i])})

        return swing_highs, swing_lows

    def _agrupar_niveles_clave(self, pivotes: list[dict], tolerancia_pct: float = 0.015) -> list[dict]:
        """Agrupa pivotes cercanos en zonas institucionales de soporte/resistencia según toques."""
        if not pivotes:
            return []
        ordenados = sorted(pivotes, key=lambda x: x["precio"])
        zonas = []

        for p in ordenados:
            agregado = False
            for z in zonas:
                if abs(p["precio"] - z["nivel"]) / z["nivel"] <= tolerancia_pct:
                    z["precios"].append(p["precio"])
                    z["nivel"] = float(np.mean(z["precios"]))
                    z["toques"] += 1
                    z["ultima_fecha"] = p["fecha"]
                    agregado = True
                    break
            if not agregado:
                zonas.append({
                    "nivel": p["precio"],
                    "precios": [p["precio"]],
                    "toques": 1,
                    "ultima_fecha": p["fecha"],
                })

        return sorted(zonas, key=lambda x: x["toques"], reverse=True)

    def analizar_estructura(self, ticker: str, df: pd.DataFrame) -> dict:
        """
        Analiza cambios de estructura (CHoCH / BOS), fin de tendencia bajista/alcista
        y rupturas de soportes y resistencias con confirmación de volumen.
        """
        df_clean = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).tail(140).copy()
        if len(df_clean) < 35:
            return {
                "estado_estructura": "DATOS INSUFICIENTES",
                "tipo_alerta": "NEUTRAL",
                "severidad": "INFO",
                "titular": "Historial corto para análisis estructural",
                "soporte_clave": 0.0,
                "resistencia_clave": 0.0,
                "ruptura_nivel": "Sin ruptura",
                "volumen_relativo": 1.0,
                "diagnostico_experto": "Se requieren al menos 35 velas para trazar pivotes institucionales.",
            }

        precio_act = float(df_clean["Close"].iloc[-1])
        precio_prev = float(df_clean["Close"].iloc[-2])
        vol_act = float(df_clean["Volume"].iloc[-1])
        vol_prom20 = float(df_clean["Volume"].rolling(20).mean().iloc[-1])
        vol_rel = round(vol_act / vol_prom20, 2) if vol_prom20 > 0 else 1.0

        swing_highs, swing_lows = self._detectar_pivotes(df_clean, ventana=4)
        zonas_res = self._agrupar_niveles_clave([h for h in swing_highs if h["precio"] >= precio_act * 0.97])
        zonas_sup = self._agrupar_niveles_clave([l for l in swing_lows if l["precio"] <= precio_act * 1.03])

        resistencia_clave = round(zonas_res[0]["nivel"], 2) if zonas_res else round(float(df_clean["High"].tail(30).max()), 2)
        soporte_clave = round(zonas_sup[0]["nivel"], 2) if zonas_sup else round(float(df_clean["Low"].tail(30).min()), 2)

        estado_estructura = "CONSOLIDACIÓN / RANGO"
        tipo_alerta = "NEUTRAL"
        severidad = "INFO"
        titular = f"{ticker}: Estructura lateral entre soporte ${soporte_clave} y resistencia ${resistencia_clave}"

        if len(swing_highs) >= 2 and len(swing_lows) >= 2:
            sh1, sh2 = swing_highs[-2]["precio"], swing_highs[-1]["precio"]
            sl1, sl2 = swing_lows[-2]["precio"], swing_lows[-1]["precio"]

            if sh2 < sh1 and precio_act > sh2 and precio_prev <= sh2 * 1.005:
                estado_estructura = "CHoCH ALCISTA (FIN DE BAJADA)"
                tipo_alerta = "ALCISTA"
                severidad = "ALTA"
                titular = f"🔄 CAMBIO DE ESTRUCTURA ALCISTA ({ticker}): Ruptura del último máximo descendente (${sh2:.2f}) tras secuencia bajista."
            elif sh2 < sh1 and sl2 > sl1 and precio_act > sl2:
                estado_estructura = "TRANSICIÓN ALCISTA (HIGHER LOW)"
                tipo_alerta = "ALCISTA"
                severidad = "MEDIA"
                titular = f"📈 POSIBLE FIN DE BAJADA ({ticker}): Nuevo mínimo ascendente en ${sl2:.2f} (vs ${sl1:.2f}). Vigilar ruptura de ${sh2:.2f}."
            elif sl2 > sl1 and precio_act < sl2 and precio_prev >= sl2 * 0.995:
                estado_estructura = "CHoCH BAJISTA (FIN DE SUBIDA)"
                tipo_alerta = "BAJISTA"
                severidad = "ALTA"
                titular = f"🔄 CAMBIO DE ESTRUCTURA BAJISTA ({ticker}): Pérdida del último mínimo ascendente (${sl2:.2f}) tras tendencia alcista."
            elif sl2 > sl1 and sh2 < sh1 and precio_act < sh2:
                estado_estructura = "TRANSICIÓN BAJISTA (LOWER HIGH)"
                tipo_alerta = "BAJISTA"
                severidad = "MEDIA"
                titular = f"📉 POSIBLE FIN DE SUBIDA ({ticker}): Máximo descendente en ${sh2:.2f} (vs ${sh1:.2f}). Vigilar soporte en ${sl2:.2f}."
            elif sh2 > sh1 and sl2 > sl1:
                estado_estructura = "TENDENCIA ALCISTA (HH + HL)"
                if precio_act > sh2:
                    tipo_alerta = "ALCISTA"
                    severidad = "MEDIA"
                    titular = f"🚀 BOS ALCISTA ({ticker}): Ruptura al alza de máximo previo (${sh2:.2f}) confirmando tendencia."
            elif sh2 < sh1 and sl2 < sl1:
                estado_estructura = "TENDENCIA BAJISTA (LH + LL)"
                if precio_act < sl2:
                    tipo_alerta = "BAJISTA"
                    severidad = "MEDIA"
                    titular = f"🔻 BOS BAJISTA ({ticker}): Ruptura a la baja de mínimo previo (${sl2:.2f}) continuando caída."

        ruptura_nivel = "Dentro de rango clave"
        if precio_prev <= resistencia_clave and precio_act > resistencia_clave:
            ruptura_nivel = f"RUPTURA DE RESISTENCIA (${resistencia_clave:.2f}) • Vol: {vol_rel}x"
            if severidad == "INFO":
                tipo_alerta = "ALCISTA"
                severidad = "ALTA"
                titular = f"💥 RUPTURA DE RESISTENCIA ({ticker}): Supera techo clave de ${resistencia_clave:.2f} con volumen {vol_rel}x."
        elif precio_prev >= soporte_clave and precio_act < soporte_clave:
            ruptura_nivel = f"RUPTURA DE SOPORTE (${soporte_clave:.2f}) • Vol: {vol_rel}x"
            if severidad == "INFO":
                tipo_alerta = "BAJISTA"
                severidad = "ALTA"
                titular = f"💥 RUPTURA DE SOPORTE ({ticker}): Pierde piso clave de ${soporte_clave:.2f} con volumen {vol_rel}x."
        else:
            dist_r = ((resistencia_clave - precio_act) / precio_act) * 100
            dist_s = ((precio_act - soporte_clave) / precio_act) * 100
            if 0 <= dist_r <= 1.5:
                ruptura_nivel = f"Testeando Resistencia ${resistencia_clave:.2f} (a {dist_r:.1f}%)"
            elif 0 <= dist_s <= 1.5:
                ruptura_nivel = f"Testeando Soporte ${soporte_clave:.2f} (a {dist_s:.1f}%)"

        diagnostico = self._generar_lectura_institucional(
            ticker=ticker,
            precio=precio_act,
            estado=estado_estructura,
            ruptura=ruptura_nivel,
            soporte=soporte_clave,
            resistencia=resistencia_clave,
            vol_rel=vol_rel,
        )

        return {
            "estado_estructura": estado_estructura,
            "tipo_alerta": tipo_alerta,
            "severidad": severidad,
            "titular": titular,
            "soporte_clave": soporte_clave,
            "resistencia_clave": resistencia_clave,
            "ruptura_nivel": ruptura_nivel,
            "volumen_relativo": vol_rel,
            "diagnostico_experto": diagnostico,
        }

    def _generar_lectura_institucional(
        self,
        ticker: str,
        precio: float,
        estado: str,
        ruptura: str,
        soporte: float,
        resistencia: float,
        vol_rel: float,
    ) -> str:
        respaldo = (
            f"Estructura actual: {estado}. Nivel de soporte institucional en ${soporte:.2f} y "
            f"resistencia clave en ${resistencia:.2f} ({ruptura}). "
            f"{'El volumen relativo de ' + str(vol_rel) + 'x respalda convicción institucional.' if vol_rel >= 1.2 else 'Volumen moderado (' + str(vol_rel) + 'x); esperar confirmación de cierre.'}"
        )

        prompt = (
            f"Eres un trader institucional experto en Acción del Precio y Smart Money Concepts. "
            f"Analiza en máximo 2 oraciones directas en español qué significa esta lectura técnica para operar opciones en {ticker} (${precio:.2f}): "
            f"Estructura={estado}, Evento={ruptura}, Soporte=${soporte:.2f}, Resistencia=${resistencia:.2f}, VolumenRelativo={vol_rel}x. "
            f"Indica claramente si favorece CALL, PUT o esperar confirmación."
        )

        if self.groq_key:
            try:
                url = "https://api.groq.com/openai/v1/chat/completions"
                payload = json.dumps({
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 140,
                }).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {self.groq_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "OptionBotPro",
                    },
                )
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data["choices"][0]["message"]["content"].strip()
            except Exception:
                pass

        return respaldo


def calcular_tamano_posicion(capital_cuenta: float, riesgo_pct: float, costo_contrato_usd: float, stop_loss_prima_pct: float = 50.0) -> dict:
    """
    Calcula cuántos contratos comprar sin arriesgar más del % de capital definido.
    """
    riesgo_max_usd = capital_cuenta * (riesgo_pct / 100.0)
    perdida_por_contrato = max(1.0, costo_contrato_usd * (stop_loss_prima_pct / 100.0))
    contratos_sugeridos = int(riesgo_max_usd // perdida_por_contrato)
    inversion_total = contratos_sugeridos * costo_contrato_usd
    riesgo_real_usd = contratos_sugeridos * perdida_por_contrato

    return {
        "riesgo_max_usd": round(riesgo_max_usd, 2),
        "perdida_por_contrato": round(perdida_por_contrato, 2),
        "contratos_sugeridos": contratos_sugeridos,
        "inversion_total": round(inversion_total, 2),
        "riesgo_real_usd": round(riesgo_real_usd, 2),
    }
