import pytest

pytest.importorskip("streamlit")
pytest.importorskip("google.genai")
pytest.importorskip("groq")


def _app():
    import streamlit as st
    from vista_agentes_ia import renderizar_pestana_agentes_ia
    analogos = [{"fecha": "2024-05-01", "ranking_similitud": 1, "categoria": "EARNINGS", "retorno_dia_%": -9.0, "post_5d_%": 1.0,
                 "post_15d_%": 2.0, "post_30d_%": 3.0, "vix": 20.0, "catalizador": "x", "similitud_cruda": 0.8, "trayectoria": [0.0, 1.0, 2.0]}]
    st.session_state["inteligencia_ia"] = {"NVDA": {
        "macro": {"precio_actual": 100.0, "variacion_1d_%": 1.0, "vix_actual": 15.0, "spy_var_1d_%": 0.2, "bono_10y_%": 4.2},
        "diagnostico_noticias": {"sentimiento_general": "BAJISTA", "puntaje_impacto": 8, "resumen_ejecutivo": "r",
                                 "catalizadores_clave": ["a"], "factores_riesgo_macro": ["b"]},
        "metricas_probabilidad": {"n_analogos": 1, "suben_5d": 1, "suben_15d": 1, "suben_30d": 1, "retorno_esp_15d": 2.0, "retorno_esp_30d": 3.0},
        "top_analogos": analogos, "titulares": ["t"], "calendario": [], "tesis_final": "",
        "noticias_detalle": [{"fuente": "Reuters", "titulo": "Nvidia cuts guidance after probe", "fecha": "", "link": ""},
                             {"fuente": "X", "titulo": "Nvidia at a conference", "fecha": "", "link": ""}]}}
    renderizar_pestana_agentes_ia("NVDA")


def test_pestana_noticias_muestra_catalizadores_y_lectura_tecnica():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_app, default_timeout=60).run()
    assert not at.exception, [str(e.value)[:200] for e in at.exception]
    assert any("Qué hacer con la noticia" in i.value for i in at.info)
    assert any("Catalizadores detectados" in s.value for s in at.subheader)
