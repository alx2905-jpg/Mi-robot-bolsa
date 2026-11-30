import os
import json
import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from groq import Groq


class CerebroFinanciero:
    """
    Motor Híbrido (Google Gemini + Groq) con tolerancia a fallos y cero costo.
    - Gemini: Análisis profundo de reportes SEC/históricos y Embeddings vectoriales.
    - Groq: Filtrado ultrarrápido de noticias en vivo y respaldo de razonamiento.
    """

    def __init__(self):
        gemini_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY"))
        groq_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))

        self.gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None
        self.groq_client = Groq(api_key=groq_key) if groq_key else None

        # Modelos vigentes y gratuitos
        self.gemini_model = "gemini-3.8-flash"
        self.embedding_model = "gemini-embedding-001"
        self.groq_fast_model = "openai/gpt-oss-20b"      # ~1,000 tokens/seg para filtrado rápido
        self.groq_deep_model = "openai/gpt-oss-120b"     # Razonamiento profundo de respaldo

    def analizar_profundo(self, prompt: str, contexto_sistema: str = "") -> str:
        """
        Usa Gemini 3.8 Flash como motor principal para cruces históricos y reportes densos.
        Si alcanza el límite por minuto (429) o falla, conmuta automáticamente a Groq 120B.
        """
        if self.gemini_client:
            try:
                config = types.GenerateContentConfig(
                    system_instruction=contexto_sistema if contexto_sistema else None,
                    temperature=0.2,
                )
                respuesta = self.gemini_client.models.generate_content(
                    model=self.gemini_model,
                    contents=prompt,
                    config=config,
                )
                return respuesta.text
            except Exception as e:
                print(f"[Aviso] Gemini no disponible ({e}), conmutando a Groq...")

        if self.groq_client:
            mensajes = []
            if contexto_sistema:
                mensajes.append({"role": "system", "content": contexto_sistema})
            mensajes.append({"role": "user", "content": prompt})

            respuesta = self.groq_client.chat.completions.create(
                model=self.groq_deep_model,
                messages=mensajes,
                temperature=0.2,
            )
            return respuesta.choices[0].message.content

        raise RuntimeError("No se encontraron llaves válidas para GEMINI_API_KEY ni GROQ_API_KEY.")

    def filtrar_noticias_rapido(self, titulares: list[str], ticker: str) -> dict:
        """
        Usa Groq para procesar decenas de titulares en segundos y extraer catalizadores,
        tono y nivel de impacto en formato JSON estructurado.
        """
        prompt = f"""
        Analiza los siguientes titulares recientes sobre {ticker}.
        Devuelve ÚNICAMENTE un JSON válido con esta estructura exacta:
        {{
            "sentimiento_general": "ALCISTA | BAJISTA | NEUTRAL",
            "puntaje_impacto": <entero de -10 a +10>,
            "catalizadores_clave": ["catalizador 1", "catalizador 2", "catalizador 3"],
            "factores_riesgo_macro": ["riesgo 1", "riesgo 2"],
            "resumen_ejecutivo": "Síntesis de 2 líneas sobre qué mueve hoy a {ticker}"
        }}

        Titulares:
        {chr(10).join(f"- {t}" for t in titulares)}
        """
        if self.groq_client:
            try:
                resp = self.groq_client.chat.completions.create(
                    model=self.groq_fast_model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )
                return json.loads(resp.choices[0].message.content)
            except Exception as e:
                print(f"[Aviso] Groq falló en filtrado rápido ({e}), usando Gemini...")

        resp = self.gemini_client.models.generate_content(
            model=self.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return json.loads(resp.text)

    def obtener_embedding(self, texto: str) -> np.ndarray:
        """
        Convierte una descripción de evento histórico o situación actual en un vector
        matemático (768 dimensiones) para medir similitud exacta entre épocas.
        """
        if not self.gemini_client:
            raise RuntimeError("Se requiere GEMINI_API_KEY para generar embeddings vectoriales.")

        resultado = self.gemini_client.models.embed_content(
            model=self.embedding_model,
            contents=texto,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        return np.array(resultado.embeddings[0].values, dtype=np.float32)

    @staticmethod
    def calcular_similitud(vector_actual: np.ndarray, vector_historico: np.ndarray) -> float:
        """
        Calcula la Similitud del Coseno entre el escenario actual y un evento pasado (0% a 100%).
        """
        norma_a = np.linalg.norm(vector_actual)
        norma_b = np.linalg.norm(vector_historico)
        if norma_a == 0 or norma_b == 0:
            return 0.0
        similitud = np.dot(vector_actual, vector_historico) / (norma_a * norma_b)
        return round(float(np.clip(similitud, 0.0, 1.0)) * 100, 2)
