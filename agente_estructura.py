import os
import json
import urllib.request
import numpy as np
import pandas as pd


class AgenteEstructuraMercado:
    """
    Agente Cuantitativo e Institucional especializado en Acción del Precio (Price Action),
    Smart Money Concepts (CHoCH / BOS), Candle Range Theory (CRT - Toma de Liquidez de Vela),
    Soportes/Resistencias dinámicos y Gestión de Riesgo.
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

    def _analizar_crt(self, df_clean: pd.DataFrame) -> dict:
        """
        Analiza Candle Range Theory (CRT):
        - Toma la vela de referencia anterior (vela CRT) y evalúa la vela actual/reciente.
        - Detecta Toma de Liquidez (Liquidity Sweep / Turtle Soup) cuando el precio barre el High o Low
          de la vela CRT pero cierra nuevamente dentro del rango de la vela CRT.
        - Detecta Expansión CRT cuando cierra con cuerpo sólido fuera del rango CRT.
        """
        vela_crt = df_clean.iloc[-2]
        vela_act = df_clean.iloc[-1]

        crt_high = round(float(vela_crt["High"]), 2)
        crt_low = round(float(vela_crt["Low"]), 2)
        crt_mid = round((crt_high + crt_low) / 2.0, 2)
        rango_crt = max(1e-6, crt_high - crt_low)

        act_high = float(vela_act["High"])
        act_low = float(vela_act["Low"])
        act_close = float(vela_act["Close"])

        sesgo_crt = "NEUTRAL"
        patron_crt = f"Dentro de Rango CRT (${crt_low:.2f} - ${crt_high:.2f})"
        detalle_crt = f"Rango CRT previo: Low ${crt_low:.2f} | 50% Eq. ${crt_mid:.2f} | High ${crt_high:.2f}."

        # 1. Sweep CRT Alcista (Turtle Soup en mínimo de vela CRT)
        if act_low < crt_low and act_close > crt_low:
            sesgo_crt = "ALCISTA"
            patron_crt = f"CRT SWEEP ALCISTA (Barrió Low ${crt_low:.2f} y cerró dentro en ${act_close:.2f})"
            detalle_crt = (
                f"Toma de liquidez bajista bajo CRT Low (${crt_low:.2f}, mínimo intradía ${act_low:.2f}) "
                f"con rechazo y cierre dentro del rango (${act_close:.2f}). Objetivo CRT High: ${crt_high:.2f}."
            )
        # 2. Sweep CRT Bajista (Turtle Soup en máximo de vela CRT)
        elif act_high > crt_high and act_close < crt_high:
            sesgo_crt = "BAJISTA"
            patron_crt = f"CRT SWEEP BAJISTA (Barrió High ${crt_high:.2f} y cerró dentro en ${act_close:.2f})"
            detalle_crt = (
                f"Toma de liquidez alcista sobre CRT High (${crt_high:.2f}, máximo intradía ${act_high:.2f}) "
                f"con rechazo y cierre dentro del rango (${act_close:.2f}). Objetivo CRT Low: ${crt_low:.2f}."
            )
        # 3. Expansión CRT Alcista (cierre confirmado arriba de CRT High)
        elif act_close > crt_high:
            sesgo_crt = "ALCISTA"
            patron_crt = f"CRT EXPANSIÓN ALCISTA (Cierre sobre CRT High ${crt_high:.2f})"
            detalle_crt = f"Expansión direccional confirmada por encima del máximo CRT (${crt_high:.2f})."
        # 4. Expansión CRT Bajista (cierre confirmado debajo de CRT Low)
        elif act_close < crt_low:
            sesgo_crt = "BAJISTA"
            patron_crt = f"CRT EXPANSIÓN BAJISTA (Cierre bajo CRT Low ${crt_low:.2f})"
            detalle_crt = f"Expansión direccional confirmada por debajo del mínimo CRT (${crt_low:.2f})."
        else:
            pos_rel = ((act_close - crt_low) / rango_crt) * 100.0
            zona_txt = "Zona Premium (>50%)" if act_close >= crt_mid else "Zona Discount (<50%)"
            patron_crt = f"CRT RANGO ({zona_txt} • {pos_rel:.0f}%)"

        return {
            "crt_high": crt_high,
            "crt_low": crt_low,
            "crt_mid": crt_mid,
            "sesgo_crt": sesgo_crt,
            "patron_crt": patron_crt,
            "detalle_crt": detalle_crt,
        }

    def analizar_estructura(self, ticker: str, df: pd.DataFrame) -> dict:
        """
        Analiza cambios de estructura SMC (CHoCH / BOS), Candle Range Theory (CRT)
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
                "patron_crt": "N/D",
                "crt_low": 0.0,
                "crt_high": 0.0,
                "diagnostico_experto": "Se requieren al menos 35 velas para trazar pivotes institucionales.",
            }

        precio_act = float(df_clean["Close"].iloc[-1])
        precio_prev = float(df_clean["Close"].iloc[-2])
        vol_act = float(df_clean["Volume"].iloc[-1])
        vol_prom20 = float(df_clean["Volume"].rolling(20).mean().iloc[-1])
        vol_rel = round(vol_act / vol_prom20, 2) if vol_prom20 > 0 else 1.0

        # 1. Análisis CRT (Candle Range Theory)
        info_crt = self._analizar_crt(df_clean)

        # 2. Pivotes Institucionales SMC
        swing_highs, swing_lows = self._detectar_pivotes(df_clean, ventana=4)
        zonas_res = self._agrupar_niveles_clave([h for h in swing_highs if h["precio"] >= precio_act * 0.97])
        zonas_sup = self._agrupar_niveles_clave([l for l in swing_lows if l["precio"] <= precio_act * 1.03])

        resistencia_clave = round(zonas_res[0]["nivel"], 2) if zonas_res else round(float(df_clean["High"].tail(30).max()), 2)
        soporte_clave = round(zonas_sup[0]["nivel"], 2) if zonas_sup else round(float(df_clean["Low"].tail(30).min()), 2)

        estado_estructura = "CONSOLIDACIÓN / RANGO"
        tipo_alerta = "NEUTRAL"
        severidad = "INFO"
        titular = f"{ticker}: Estructura lateral entre soporte ${soporte_clave} y resistencia ${resistencia_clave} | {info_crt['patron_crt']}"

        if len(swing_highs) >= 2 and len(swing_lows) >= 2:
            sh1, sh2 = swing_highs[-2]["precio"], swing_highs[-1]["precio"]
            sl1, sl2 = swing_lows[-2]["precio"], swing_lows[-1]["precio"]

            # Cambio de estructura Bajista -> Alcista (CHoCH Alcista)
            if sh2 < sh1 and precio_act > sh2 and precio_prev <= sh2 * 1.005:
                estado_estructura = "CHoCH ALCISTA (FIN DE BAJADA)"
                tipo_alerta = "ALCISTA"
                severidad = "ALTA"
                titular = f"🔄 CHoCH ALCISTA ({ticker}): Ruptura del último máximo descendente (${sh2:.2f}) | {info_crt['patron_crt']}"
            elif sh2 < sh1 and sl2 > sl1 and precio_act > sl2:
                estado_estructura = "TRANSICIÓN ALCISTA (HIGHER LOW)"
                tipo_alerta = "ALCISTA"
                severidad = "MEDIA"
                titular = f"📈 TRANSICIÓN ALCISTA ({ticker}): Mínimo ascendente en ${sl2:.2f} | {info_crt['patron_crt']}"

            # Cambio de estructura Alcista -> Bajista (CHoCH Bajista)
            elif sl2 > sl1 and precio_act < sl2 and precio_prev >= sl2 * 0.995:
                estado_estructura = "CHoCH BAJISTA (FIN DE SUBIDA)"
                tipo_alerta = "BAJISTA"
                severidad = "ALTA"
                titular = f"🔄 CHoCH BAJISTA ({ticker}): Pérdida del último mínimo ascendente (${sl2:.2f}) | {info_crt['patron_crt']}"
            elif sl2 > sl1 and sh2 < sh1 and precio_act < sh2:
                estado_estructura = "TRANSICIÓN BAJISTA (LOWER HIGH)"
                tipo_alerta = "BAJISTA"
                severidad = "MEDIA"
                titular = f"📉 TRANSICIÓN BAJISTA ({ticker}): Máximo descendente en ${sh2:.2f} | {info_crt['patron_crt']}"

            # Continuación de tendencia (BOS)
            elif sh2 > sh1 and sl2 > sl1:
                estado_estructura = "TENDENCIA ALCISTA (HH + HL)"
                if precio_act > sh2:
                    tipo_alerta = "ALCISTA"
                    severidad = "MEDIA"
                    titular = f"🚀 BOS ALCISTA ({ticker}): Ruptura al alza de máximo previo (${sh2:.2f}) | {info_crt['patron_crt']}"
            elif sh2 < sh1 and sl2 < sl1:
                estado_estructura = "TENDENCIA BAJISTA (LH + LL)"
                if precio_act < sl2:
                    tipo_alerta = "BAJISTA"
                    severidad = "MEDIA"
                    titular = f"🔻 BOS BAJISTA ({ticker}): Ruptura a la baja de mínimo previo (${sl2:.2f}) | {info_crt['patron_crt']}"

        # Evaluar Ruptura de Soporte/Resistencia + Confluencia CRT
        ruptura_nivel = f"Rango clave | {info_crt['patron_crt']}"
        if precio_prev <= resistencia_clave and precio_act > resistencia_clave:
            ruptura_nivel = f"RUPTURA RESISTENCIA (${resistencia_clave:.2f}) + {info_crt['patron_crt']} • Vol: {vol_rel}x"
            if severidad == "INFO":
                tipo_alerta = "ALCISTA"
                severidad = "ALTA"
                titular = f"💥 RUPTURA DE RESISTENCIA ({ticker}): Supera techo de ${resistencia_clave:.2f} con {info_crt['patron_crt']} (Vol {vol_rel}x)."
        elif precio_prev >= soporte_clave and precio_act < soporte_clave:
            ruptura_nivel = f"RUPTURA SOPORTE (${soporte_clave:.2f}) + {info_crt['patron_crt']} • Vol: {vol_rel}x"
            if severidad == "INFO":
                tipo_alerta = "BAJISTA"
                severidad = "ALTA"
                titular = f"💥 RUPTURA DE SOPORTE ({ticker}): Pierde piso de ${soporte_clave:.2f} con {info_crt['patron_crt']} (Vol {vol_rel}x)."
        elif "SWEEP" in info_crt["patron_crt"] and severidad == "INFO":
            tipo_alerta = info_crt["sesgo_crt"]
            severidad = "MEDIA"
            titular = f"🕯️ {info_crt['patron_crt']} en {ticker} (Soporte ${soporte_clave:.2f} / Resist. ${resistencia_clave:.2f})."
        else:
            dist_r = ((resistencia_clave - precio_act) / precio_act) * 100
            dist_s = ((precio_act - soporte_clave) / precio_act) * 100
            if 0 <= dist_r <= 1.5:
                ruptura_nivel = f"Testeando Resistencia ${resistencia_clave:.2f} (a {dist_r:.1f}%) | {info_crt['patron_crt']}"
            elif 0 <= dist_s <= 1.5:
                ruptura_nivel = f"Testeando Soporte ${soporte_clave:.2f} (a {dist_s:.1f}%) | {info_crt['patron_crt']}"

        # Potenciar alerta si hay doble confirmación SMC + CRT en la misma dirección
        if tipo_alerta != "NEUTRAL" and tipo_alerta == info_crt["sesgo_crt"]:
            titular = f"🔥 CONFLUENCIA SMC + CRT ({tipo_alerta}): " + titular.replace("🔥 CONFLUENCIA SMC + CRT: ", "")

        diagnostico = self._generar_lectura_institucional(
            ticker=ticker,
            precio=precio_act,
            estado=estado_estructura,
            ruptura=ruptura_nivel,
            soporte=soporte_clave,
            resistencia=resistencia_clave,
            vol_rel=vol_rel,
            info_crt=info_crt,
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
            "patron_crt": info_crt["patron_crt"],
            "crt_low": info_crt["crt_low"],
            "crt_high": info_crt["crt_high"],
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
        info_crt: dict,
    ) -> str:
        """Combina lectura SMC + Candle Range Theory (CRT) mediante IA o reglas determinísticas."""
        respaldo = (
            f"SMC: {estado} (Soporte ${soporte:.2f} | Resistencia ${resistencia:.2f}). "
            f"CRT: {info_crt['detalle_crt']} "
            f"{'Volumen institucional de ' + str(vol_rel) + 'x respalda el movimiento.' if vol_rel >= 1.2 else 'Volumen moderado (' + str(vol_rel) + 'x).'}"
        )

        prompt = (
            f"Eres un trader institucional experto en Smart Money Concepts (SMC) y Candle Range Theory (CRT). "
            f"Analiza en máximo 2 oraciones directas en español qué implica esta confluencia para operar opciones en {ticker} (${precio:.2f}): "
            f"SMC={estado}, CRT={info_crt['patron_crt']} (Rango CRT ${info_crt['crt_low']:.2f}-${info_crt['crt_high']:.2f}), "
            f"Soporte=${soporte:.2f}, Resistencia=${resistencia:.2f}, Volumen={vol_rel}x. "
            f"Indica claramente si favorece CALL, PUT o esperar confirmación."
        )

        if self.groq_key:
            try:
                url = "https://api.groq.com/openai/v1/chat/completions"
                payload = json.dumps({
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 150,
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
