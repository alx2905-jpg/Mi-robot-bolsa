# Cumplimiento de la metodología

Cada punto del método, dónde vive en el código y qué prueba automática lo verifica
(`tests/test_cumple_metodologia.py`, que corre en GitHub Actions con cada cambio: workflow «Pruebas automáticas»).

| # | Punto del método | Dónde se implementa | Verificación |
|---|---|---|---|
| 1 | Top-down: 1S y D1 dan la dirección; 4H/1H/15m ejecutan a favor de ella | `analista_multimarco.sintetizar` (sesgo = 1S + D1, 1M puede vetar; setup en 4H; gatillo en 1H/15m) | `test_1_temporalidades_y_orden_top_down` |
| 2 | Estructura HH/HL, LH/LL, rango, BOS/CHoCH | `analista_grafico._estructura_hh_hl`, `metodologia.quiebre_estructura` | `test_2_estructura_...` |
| 3 | Zonas (no líneas): soportes/resistencias con 2+ toques, oferta/demanda por velas explosivas, retesteo | `agente_estructura.agrupar_niveles`, `metodologia.zonas_oferta_demanda`, `ruptura_y_retesteo`; las decisiones solo usan zonas con 2+ toques o demanda/oferta/retesteo | `test_3_las_decisiones_...` |
| 3 | Línea de tendencia solo como referencia | `analista_grafico._linea_tendencia` (se dibuja; no puntúa ni decide) | `test_3_linea_de_tendencia_es_solo_referencia` |
| 4 | Volumen confirma rupturas; sin volumen = posible falsa ruptura | `metodologia.volumen_relativo` (≥1,3 confirma), factor «Volumen» (subida/bajada 20 d) | `test_4_...` |
| 5 | Máximo 3 indicadores: EMA 20/50/200, RSI (divergencias), volumen | `analista_grafico.analizar` (sin ADX/MACD/etc.) | `test_5_solo_emas_rsi_y_volumen` |
| 6 | Vela de gatillo CERRADA en la zona; stop en la invalidación; R:R ≥ 2 al siguiente nivel de liquidez | `analista_grafico` (COMPRAR exige gatillo cerrado + R:R ≥ 2), `analista_multimarco.plan_entrada` | `test_6_...` |
| Op. | Opciones: dirección alineada, catalizador (squeeze/retesteo/redondo), no «tierra de nadie», objetivo alcanzable antes del vencimiento, volumen y RSI, salida por cierre de vela, TP escalonado | `analista_multimarco.evaluar_opciones` | `test_opciones_...` y `test_multimarco.py` |

## Límites conocidos (honestidad)
- «El volumen acompaña los impulsos y baja en los retrocesos» se aproxima con la razón de volumen en días de subida frente a bajada (20 días); no segmenta impulsos y retrocesos de forma explícita.
- Las zonas de 1S se calculan sobre velas semanales (visibles en la pestaña 1S del análisis multi-marco); el gráfico diario no las dibuja.
- Que el código cumpla el método NO significa que el método dé ventaja: ver el backtest del analista y la evidencia hacia adelante.
