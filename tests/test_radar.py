import json

import numpy as np
import pytest

pytest.importorskip("google.genai")
pytest.importorskip("groq")

import agente_vigia
import vigia_en_vivo as radar


class CerebroFalso:
    """Sustituye a Gemini/Groq: sin red ni llaves."""
    def __init__(self):
        self.llamadas_tesis = 0

    def filtrar_rapido(self, prompt, json_mode=True):
        return json.dumps({"sentimiento_general": "ALCISTA", "puntaje_impacto": 6, "catalizadores_clave": ["a"],
                           "factores_riesgo_macro": ["b"], "resumen_ejecutivo": "ok"})

    def obtener_embedding(self, texto):
        v = np.random.default_rng(len(texto)).normal(size=8)
        return v / np.linalg.norm(v)

    def analizar_profundo(self, prompt, contexto_sistema=""):
        self.llamadas_tesis += 1
        return "tesis"


def _vigia():
    v = object.__new__(agente_vigia.AgenteVigíaComparador)
    v.cerebro = CerebroFalso()
    v.obtener_noticias_detalladas = lambda t: []
    v.obtener_calendario_economico = lambda t, dias=10: []
    v.obtener_contexto_macro_actual = lambda t: {"precio_actual": 12.6, "variacion_1d_%": 1.0, "spy_var_1d_%": 0.1,
                                                 "vix_actual": 15.0, "bono_10y_%": 4.2}
    return v


def _base():
    rng = np.random.default_rng(0)
    return [{"fecha": f"2024-0{i+1}-01", "categoria": "EARNINGS", "catalizador": "x",
             "post_5d_%": 1.0, "post_15d_%": (1.0 if i < 3 else -2.0), "post_30d_%": -1.0,
             "embedding": rng.normal(size=8)} for i in range(6)]


def test_analogos_se_reportan_como_k_de_n_y_sin_tesis_no_llama_a_gemini():
    v = _vigia()
    res = v.analizar_y_comparar("NU", _base(), generar_tesis=False)
    p = res["metricas_probabilidad"]
    assert p["n_analogos"] == 4 and 0 <= p["suben_15d"] <= 4 and p["suben_30d"] == 0
    assert res["tesis_final"] == "" and v.cerebro.llamadas_tesis == 0
    assert _vigia().analizar_y_comparar("NU", _base())["tesis_final"] == "tesis"


@pytest.fixture
def radar_listo(monkeypatch, precios, tmp_path):
    import alertas
    import registro_validacion
    monkeypatch.setattr(alertas, "DIRECTORIO_DATOS", tmp_path)
    monkeypatch.setattr(registro_validacion, "DIRECTORIO_DATOS", tmp_path)
    monkeypatch.setattr(alertas, "dias_a_earnings", lambda t, h=None: None)
    monkeypatch.setenv("ENVIAR_RESUMEN", "1")
    monkeypatch.setenv("CAPITAL_USD", "")      # vacío (variable de Actions sin definir) -> valor por defecto
    monkeypatch.setattr(radar, "descargar_diario", lambda t: precios)
    monkeypatch.setattr(radar, "obtener_pulso_premercado", lambda *a: "N/D")
    monkeypatch.setattr(radar.analista_multimarco, "descargar_marco", lambda t, m: precios if m == "1d" else precios.iloc[0:0])   # sin red
    monkeypatch.setattr(radar.analista_multimarco.analizar_marcos, "__defaults__", (radar.analista_multimarco.MARCOS, lambda t, m: precios.iloc[0:0]))
    monkeypatch.setattr(radar, "cargar_watchlist_dinamica", lambda: ["NU"])
    enviados = []
    monkeypatch.setattr(radar, "enviar_whatsapp", lambda m: enviados.append(m) or True)
    return enviados


def test_radar_formato_k_de_n(monkeypatch, radar_listo):
    class Arq:
        def obtener_base_historica(self, *a): return []
    class Vig:
        def obtener_noticias_detalladas(self, t):
            return []

        def analizar_y_comparar(self, t, b, generar_tesis=True, noticias_detalle=None):
            return {"macro": {"precio_actual": 12.6, "variacion_1d_%": 1.2}, "calendario": [],
                    "diagnostico_noticias": {"sentimiento_general": "ALCISTA", "puntaje_impacto": 6},
                    "metricas_probabilidad": {"n_analogos": 4, "suben_15d": 3}, "top_analogos": [{"fecha": "2024-05-01"}]}
    monkeypatch.setattr(radar, "AgenteArqueologo", Arq)
    monkeypatch.setattr(radar, "AgenteVigíaComparador", Vig)
    radar.ejecutar_barrido_autonomo()
    assert "3 de 4 subieron a 15D" in radar_listo[-1] and "%" not in radar_listo[-1].split("Análogos")[1]


def test_radar_sigue_enviando_lo_tecnico_si_la_ia_falla(monkeypatch, radar_listo):
    class Arq:
        def obtener_base_historica(self, *a): raise RuntimeError("Gemini caído")
    monkeypatch.setattr(radar, "AgenteArqueologo", Arq)
    monkeypatch.setattr(radar, "AgenteVigíaComparador", object)
    radar.ejecutar_barrido_autonomo()
    msg = radar_listo[-1]
    assert "Estructura:" in msg and "RSI" in msg and "IA no disponible" in msg


def _experto_con_evento(evento="BOS_ALCISTA", alerta="ALCISTA"):
    from agente_estructura import AgenteEstructuraMercado as Real
    class Exp(Real):
        def analizar_estructura(self, ticker, df, usar_ia=False, solo_velas_cerradas=True):
            r = super().analizar_estructura(ticker, df, usar_ia, solo_velas_cerradas)
            r.update(evento_smc=evento, tipo_alerta=alerta, severidad="ALTA", confluencia=False)
            return r
    return Exp


def test_radar_alerta_nueva_se_avisa_una_sola_vez_y_se_registra(monkeypatch, radar_listo, tmp_path):
    import registro_validacion as rv
    monkeypatch.setattr(rv, "DIRECTORIO_DATOS", tmp_path)
    monkeypatch.setattr(radar, "AgenteEstructuraMercado", _experto_con_evento())
    class Arq:
        def obtener_base_historica(self, *a): raise RuntimeError("sin IA")
    monkeypatch.setattr(radar, "AgenteArqueologo", Arq)
    monkeypatch.setattr(radar, "AgenteVigíaComparador", object)
    monkeypatch.setenv("ENVIAR_RESUMEN", "0")
    radar.ejecutar_barrido_autonomo()
    assert len(radar_listo) == 1 and radar_listo[0].startswith("ALERTAS NUEVAS (1)") and "NU" in radar_listo[0]
    assert len(rv.cargar()) == 1 and (tmp_path / "estado_alertas.json").exists()
    radar.ejecutar_barrido_autonomo()                       # segunda corrida: misma señal, no se repite
    assert len(radar_listo) == 1 and len(rv.cargar()) == 1


def test_radar_sin_alerta_y_sin_franja_de_resumen_no_envia_nada(monkeypatch, radar_listo):
    class Arq:
        def obtener_base_historica(self, *a): raise RuntimeError("sin IA")
    monkeypatch.setattr(radar, "AgenteArqueologo", Arq)
    monkeypatch.setattr(radar, "AgenteVigíaComparador", object)
    monkeypatch.setattr(radar, "AgenteEstructuraMercado", _experto_con_evento("NINGUNO", "NEUTRAL"))
    monkeypatch.setenv("ENVIAR_RESUMEN", "0")
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    radar.ejecutar_barrido_autonomo()
    assert radar_listo == []
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")      # manual: siempre manda el resumen
    radar.ejecutar_barrido_autonomo()
    assert len(radar_listo) == 1 and "OPTIONBOT PRO - RADAR" in radar_listo[0]


def test_radar_avisa_catalizador_nuevo_cruzado_con_el_grafico(monkeypatch, radar_listo, tmp_path):
    """1.ª corrida: anota los titulares sin avisar. 2.ª: una noticia bajista nueva dispara «CATALIZADORES» con lectura técnica."""
    import catalizadores
    monkeypatch.setattr(catalizadores.alertas, "DIRECTORIO_DATOS", tmp_path)
    titulares = [{"titulo": "Nu at a conference", "fuente": "X", "fecha": "", "link": ""}]

    class Arq:
        def obtener_base_historica(self, *a): raise RuntimeError("sin IA")

    class Vig:
        def obtener_noticias_detalladas(self, t): return list(titulares)
    monkeypatch.setattr(radar, "AgenteArqueologo", Arq)
    monkeypatch.setattr(radar, "AgenteVigíaComparador", Vig)
    monkeypatch.setenv("ENVIAR_RESUMEN", "0")
    radar.ejecutar_barrido_autonomo()
    assert not any(m.startswith("CATALIZADORES") for m in radar_listo)
    titulares.append({"titulo": "Nu cuts guidance and faces class action", "fuente": "Reuters", "fecha": "", "link": ""})
    radar.ejecutar_barrido_autonomo()
    msgs = [m for m in radar_listo if m.startswith("CATALIZADORES")]
    assert len(msgs) == 1 and "BAJISTA" in msgs[0] and "NU" in msgs[0]
    radar.ejecutar_barrido_autonomo()                                               # no se repite
    assert len([m for m in radar_listo if m.startswith("CATALIZADORES")]) == 1
    assert len(catalizadores.cargar_registro(tmp_path)) == 1
