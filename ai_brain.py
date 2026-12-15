"""Motor de IA híbrido (Gemini + Groq) sin dependencia de Streamlit.

Las llaves se leen de variables de entorno (GitHub Actions) y, si existen,
de st.secrets (Streamlit Cloud). Importar este módulo NO requiere streamlit.
"""
import json
import os
import time

import numpy as np
from google import genai
from google.genai import types
from groq import Groq


def _leer_secreto(nombre: str) -> str:
    """Prioriza variable de entorno; si no existe intenta st.secrets de forma segura."""
    valor = os.environ.get(nombre, "").strip()
    if valor:
        return valor
    try:
        import streamlit as st  # import perezoso: solo disponible en la app
        return str(st.secrets.get(nombre, "")).strip()
    except Exception:
        return ""


def limpiar_json(texto: str) -> str:
    """Quita cercas de código ```json ... ``` y espacios alrededor de una respuesta del LLM."""
    t = (texto or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


class CerebroFinanciero:
    """
    Motor híbrido (Google Gemini + Groq) con tolerancia a fallos.
    - Gemini: análisis profundo y embeddings.
    - Groq: filtrado rápido y respaldo de razonamiento.
    Los nombres de modelo se pueden sobreescribir con variables de entorno
    (GEMINI_MODEL, GEMINI_EMBEDDING_MODEL, GROQ_FAST_MODEL, GROQ_DEEP_MODEL).
    """

    def __init__(self):
        gemini_key = _leer_secreto("GEMINI_API_KEY")
        groq_key = _leer_secreto("GROQ_API_KEY")

        self.gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None
        self.groq_client = Groq(api_key=groq_key) if groq_key else None

        # Verifica que estos nombres existan en tu cuenta; si no, sobreescribe por entorno.
        self.gemini_model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
        self.embedding_model = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        self.groq_fast_model = os.environ.get("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
        self.groq_deep_model = os.environ.get("GROQ_DEEP_MODEL", "openai/gpt-oss-120b")

    # ------------------------------------------------------------------ texto
    def analizar_profundo(self, prompt: str, contexto_sistema: str = "") -> str:
        """Gemini como motor principal; si falla (429, modelo inexistente, etc.) conmuta a Groq."""
        if self.gemini_client:
            try:
                config = types.GenerateContentConfig(
                    system_instruction=contexto_sistema or None,
                    temperature=0.2,
                )
                r = self.gemini_client.models.generate_content(
                    model=self.gemini_model, contents=prompt, config=config
                )
                if r.text:
                    return r.text
            except Exception as e:
                print(f"[Aviso] Gemini no disponible ({e}); conmutando a Groq...")

        if self.groq_client:
            mensajes = []
            if contexto_sistema:
                mensajes.append({"role": "system", "content": contexto_sistema})
            mensajes.append({"role": "user", "content": prompt})
            r = self.groq_client.chat.completions.create(
                model=self.groq_deep_model, messages=mensajes, temperature=0.2
            )
            return r.choices[0].message.content

        raise RuntimeError("No hay llaves válidas para GEMINI_API_KEY ni GROQ_API_KEY.")

    def filtrar_rapido(self, prompt: str, json_mode: bool = True) -> str:
        """
        Respuesta rápida (texto) a partir de un prompt ya armado. Groq primero, Gemini de respaldo.
        Antes este método no existía y agente_vigia fallaba con AttributeError.
        """
        if self.groq_client:
            try:
                kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
                r = self.groq_client.chat.completions.create(
                    model=self.groq_fast_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    **kwargs,
                )
                contenido = r.choices[0].message.content
                if contenido:
                    return contenido
            except Exception as e:
                print(f"[Aviso] Groq falló en filtrado rápido ({e}); usando Gemini...")

        if self.gemini_client:
            cfg = types.GenerateContentConfig(
                response_mime_type="application/json" if json_mode else None,
                temperature=0.1,
            )
            r = self.gemini_client.models.generate_content(
                model=self.gemini_model, contents=prompt, config=cfg
            )
            return r.text

        raise RuntimeError("No hay llaves válidas para GEMINI_API_KEY ni GROQ_API_KEY.")

    def filtrar_noticias_rapido(self, titulares: list[str], ticker: str) -> dict:
        """Clasifica titulares y devuelve un dict estructurado."""
        lista = "\n".join(f"- {t}" for t in titulares)
        prompt = (
            f"Analiza los siguientes titulares recientes sobre {ticker}.\n"
            "Devuelve ÚNICAMENTE un JSON válido con esta estructura exacta:\n"
            '{"sentimiento_general": "ALCISTA | BAJISTA | NEUTRAL", '
            '"puntaje_impacto": <entero de 1 a 10, intensidad del impacto sin signo>, '
            '"catalizadores_clave": ["..."], "factores_riesgo_macro": ["..."], '
            f'"resumen_ejecutivo": "Síntesis de 2 líneas sobre qué mueve hoy a {ticker}"}}\n\n'
            f"Titulares:\n{lista}"
        )
        return json.loads(limpiar_json(self.filtrar_rapido(prompt)))

    # ------------------------------------------------------------- embeddings
    def obtener_embedding(self, texto: str) -> np.ndarray:
        """Vector de 768 dimensiones (normalizado) para medir similitud semántica."""
        if not self.gemini_client:
            raise RuntimeError("Se requiere GEMINI_API_KEY para generar embeddings.")
        ultimo_error = None
        for intento in range(3):
            try:
                r = self.gemini_client.models.embed_content(
                    model=self.embedding_model,
                    contents=texto,
                    config=types.EmbedContentConfig(output_dimensionality=768),
                )
                break
            except Exception as e:          # cuota (429) o fallo transitorio: espera y reintenta
                ultimo_error = e
                print(f"[Aviso] Embedding falló (intento {intento + 1}/3): {type(e).__name__}")
                time.sleep(2 * (intento + 1))
        else:
            raise RuntimeError(f"No se pudo generar el embedding tras 3 intentos: {type(ultimo_error).__name__}") from ultimo_error
        v = np.array(r.embeddings[0].values, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    @staticmethod
    def calcular_similitud(vector_actual: np.ndarray, vector_historico: np.ndarray) -> float:
        """Similitud coseno cruda en [-1, 1] (no se recorta ni se presenta como %)."""
        na, nb = np.linalg.norm(vector_actual), np.linalg.norm(vector_historico)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(vector_actual, vector_historico) / (na * nb))
