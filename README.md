# OptionBot Pro

Tablero Streamlit de seguimiento de acciones y opciones de EE. UU., más un radar automático (GitHub Actions) que envía un
resumen por WhatsApp. **Herramienta educativa y de monitoreo: no es asesoría financiera.** Ninguna señal tiene ventaja
demostrada hasta que el backtest lo confirme (ver más abajo).

## Estructura

| Archivo | Qué hace |
|---|---|
| `app_dashboard.py` | Interfaz Streamlit (pestañas, gráficos, barra lateral). Pide contraseña (`APP_PASSWORD`). |
| `calculos_opciones.py` | Cálculos puros del tablero: cotización en vivo, griegas Black-Scholes-Merton, métricas y tabla de la cadena. |
| `selector_opciones.py` | Top 5 de contratos con filtros de liquidez, IV rank estimado y alerta de IV crush. |
| `agente_estructura.py` | Señales determinísticas SMC (CHoCH/BOS), CRT, soportes/resistencias y tamaño de posición. |
| `modelo_probabilidad.py` | Modelo de 3 clases (sube/neutro/baja a 5 días) con validación temporal. |
| `indicadores.py` | Indicadores compartidos (RSI de Wilder). |
| `agente_arqueologo.py` / `agente_vigia.py` | Choques históricos, noticias, calendario y comparación por embeddings (IA). |
| `ai_brain.py` | Cliente Gemini + Groq con respaldo entre ambos. |
| `vigia_en_vivo.py` | Radar que corre en GitHub Actions y envía el reporte. |
| `guardia_horario.py` | Decide si una corrida programada debe ejecutarse (hora de Nueva York, feriados). |
| `backtest.py` | Backtest de las señales y del modelo sin mirar el futuro. |
| `registro.py` | Logger común (avisos visibles en Manage app → Logs y en GitHub Actions). |
| `watchlist.json` | Tickers que vigila el radar. |

## Secretos necesarios

- **Streamlit Cloud (Settings → Secrets):** `APP_PASSWORD`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `GITHUB_TOKEN`
  (fine-grained, solo este repo, permiso *Contents: read/write*).
- **GitHub (Settings → Secrets and variables → Actions):** `GEMINI_API_KEY`, `GROQ_API_KEY`, `WHATSAPP_PHONE`, `WHATSAPP_APIKEY`.
- Opcional: `SEC_USER_AGENT` (activa los reportes de la SEC), `GEMINI_MODEL`, `GROQ_FAST_MODEL`, `GROQ_DEEP_MODEL`.

## Uso local

```bash
pip install -r requirements.txt
streamlit run app_dashboard.py          # crea .streamlit/secrets.toml con las llaves
python vigia_en_vivo.py                 # radar (usa variables de entorno)
python backtest.py NVDA AAPL NU --anos 8 --modelo
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Cubren indicadores, griegas, selector de opciones (incluido el caso de `NaN` fuera de horario), señales sin mirar el futuro,
modelo, guardia horaria y una prueba de humo que abre la app completa con datos simulados. No usan la red.

## Radar automático

`.github/workflows/diario.yml` corre tres franjas por día hábil (9:45, 13:00 y 15:45, hora de Nueva York). Cada franja se
programa dos veces (verano e invierno) y una guardia descarta la corrida que no corresponde, los fines de semana y los
feriados NYSE. **La guardia está copiada dentro del workflow**: si cambias `guardia_horario.py`, actualiza también el YAML.

Mantenimiento periódico:
- Ampliar `FERIADOS_NYSE` cada año (verificar con el calendario oficial de NYSE).
- GitHub desactiva los workflows programados si el repo pasa 60 días sin actividad: revisa la pestaña Actions de vez en cuando.
- Si el radar no puede usar la IA (cuota o fallo de API), igual envía la parte técnica y avisa.

## Alertas con memoria y validación hacia adelante
- `alertas.py` (sin IA): detecta eventos (CHoCH, BOS, barrido CRT, ruptura), no repite la misma señal (memoria en `datos/estado_alertas.json`, enfriamiento de 5 días) y calcula el plan: entrada, stop, objetivo, R:R y tamaño según capital y riesgo. Etiqueta **PLAN CUMPLE REGLAS** (no implica ventaja: los backtests no la encontraron) solo si el plan es válido, SPY va a favor, VIX < 30 y no hay resultados trimestrales en 7 días; si no, **SOLO INFORMATIVA**.
- `registro_validacion.py`: guarda cada alerta en `datos/registro_alertas.csv` y días después anota qué pasó (entrada a la apertura siguiente, salida a 1/3/5 sesiones, costo 5 pb, múltiplo R). Resume con veredicto estadístico; con menos de 30 alertas cerradas dice «insuficiente».
- El radar solo envía WhatsApp si hay una alerta nueva; el resumen completo sale a las 9:45 ET o en ejecución manual.
- Variables opcionales de GitHub (Settings → Variables): `CAPITAL_USD` (def. 5000) y `RIESGO_PCT` (def. 2).
- El workflow guarda `datos/` en el repositorio (necesita `permissions: contents: write`).

## Límites conocidos

- Datos de Yahoo Finance (`yfinance`, no oficial): pueden fallar o venir incompletos, sobre todo fuera de horario.
- El IV Rank es una **estimación** con volatilidad realizada, no con IV histórica.
- Los análogos históricos son pocos (n=4) y su "causa" la redacta un LLM: úsalos solo como contexto.
- Antes de confiar en una señal, exige n ≥ 30, |t| ≥ 2 frente a la línea base y que se repita en varios tickers.

## Metodología del analista (top-down)
`metodologia.py` + `analista_grafico.py` + `analista_multimarco.py`: contexto 1S/D1 → estructura (HH/HL, rango, BOS/CHoCH con volumen) →
zonas (soporte/resistencia, oferta/demanda, retesteo) → volumen → EMA 20/50/200 y RSI (divergencias) → vela de gatillo cerrada y R:R ≥ 2.
Incluye guía técnica para opciones (dirección, catalizador, objetivo alcanzable antes del vencimiento, salida por cierre de vela).
El radar registra hacia adelante las entradas `MULTIMARCO_ENTRADA` para medir si funcionan.

## Respaldo de precios (opcional)
Si defines los secretos `ALPACA_KEY_ID` y `ALPACA_SECRET_KEY` (cuenta gratuita de datos de Alpaca), el radar usa Alpaca cuando Yahoo falla o devuelve pocos datos.
Sin los secretos todo funciona como antes. Es un respaldo de disponibilidad, no una fuente de ventaja.

## Diario de operaciones
Pestaña «Alertas y validación» → «Diario de operaciones». Registras entrada, stop, objetivo 1 (precios de la acción), motivo y el veredicto del analista;
se guarda en `datos/diario_operaciones.csv` (y en GitHub si hay `GITHUB_TOKEN`). El radar avisa por WhatsApp, una sola vez, si una posición abierta toca el stop o el objetivo 1.
Al cerrar, el resumen compara tus resultados (en R) cuando el sistema respaldaba la operación frente a cuando no.

## Noticias y catalizadores
`catalizadores.py`: clasifica titulares por reglas (transparentes) y, si existe, combina con el diagnóstico de la IA. El radar avisa por WhatsApp de
noticias NUEVAS de impacto ≥ 6 cruzadas con lo que dice el gráfico, y baja un COMPRAR del analista a ESPERAR si hay una noticia bajista de impacto ≥ 7
o resultados en 7 días o menos. Cada noticia con sesgo se registra en `datos/registro_noticias.csv` y se mide a 1 y 5 días (`catalizadores.resumen()`).
Es un filtro de riesgo, no una señal de compra.

## Pestañas
📊 Gráfico y análisis · 📰 Noticias y catalizadores · 📈 Opciones (Payoff · Cadena) · 🧭 Mi operativa (Alertas, diario y validación · Backtest) · 🏢 Fundamental.
El glosario es un desplegable al final. En Opciones, la dirección del Top 5 sale por defecto del análisis de gráfico.

## Backtest del analista
`backtest_analista.py` (workflow manual «Backtest del analista»): corre el analista día a día sobre la historia, sin mirar el futuro, y mide si sus veredictos
(COMPRAR, VENDER, ESPERAR, puntaje de confluencias) superan el retorno medio del mismo activo, con validación fuera de muestra. Resultado en `datos/backtest_analista.csv`
y en la pestaña «Mi operativa». No incluye SPY/VIX/noticias ni los marcos cortos.
