"""Pestaña 📖 Glosario: qué muestra cada pestaña, cómo interpretarla y términos clave (A–Z)."""
import streamlit as st

AVISO = (
    "⚠️ **Herramienta educativa. No es asesoría financiera.** Los datos vienen de fuentes públicas (Yahoo Finance y otras) "
    "y pueden tener retraso o errores. Los modelos y backtests describen el pasado y no garantizan resultados futuros. "
    "Las opciones pueden perder el 100% de la prima. Decide con tu propio criterio y, si hace falta, con un asesor autorizado."
)

# ---------------------------------------------------------------------------------------------
# Guía por pestaña
# ---------------------------------------------------------------------------------------------
SECCIONES = [
    ("🧭 Cómo usar OptionBot Pro (flujo recomendado)", """
**Orden sugerido de lectura**
1. **Barra lateral:** elige el ticker, la temporalidad y tus límites de capital y riesgo.
2. **Fila de métricas superiores:** ¿cómo está el precio hoy, dónde están el soporte y la resistencia, y qué dice el modelo?
3. **📊 TradingView & Técnico:** confirma la tendencia y los niveles con el gráfico.
4. **🧠 Agente IA:** mira el contexto (noticias, calendario, eventos históricos parecidos). Es contexto, no una predicción.
5. **📈 Cadena Opciones:** solo si hay una idea, revisa qué contratos son líquidos y razonables.
6. **🎯 Payoff:** simula cuánto ganarías o perderías y cuánto arriesgas.
7. **🧪 Backtest:** comprueba si las señales que usas han funcionado mejor que el azar.

**Principios**
- Una sola señal no es una razón para operar: busca **coincidencia de varias fuentes** (estructura, volumen, contexto, riesgo).
- Si el sistema dice **ESPERAR** o "sin evidencia", esperar también es una decisión válida.
- **Primero el riesgo, luego el beneficio:** define cuánto estás dispuesto a perder antes de mirar cuánto podrías ganar.
- Los números sin muestra suficiente (pocos casos) no sirven: desconfía de porcentajes altos basados en 3 o 4 eventos.
"""),

    ("⚙️ Barra lateral y fila de métricas superiores", """
**Barra lateral**
- **Actualizar Ahora / En Vivo (30s):** vuelve a leer los datos. En vivo se refresca cada 30 segundos.
- **BOT MONITOR:** activa o desactiva los avisos (banners) de estructura y de sesión.
- **Ticker:** símbolo a analizar (NU, TSLA, SPY…). **Vigilar 24/7** lo añade a la lista que revisa el radar automático (alertas por WhatsApp).
- **Temporalidad (1d, 1h, 15m, 5m):** cambia las velas del gráfico técnico. El análisis de estructura y el modelo usan datos **diarios**.
- **Presupuesto máx. contrato (USD):** el selector de opciones descarta contratos cuyo costo total (prima × 100) supere este valor.
- **Capital de cuenta y Riesgo máx. por operación (%):** se usan para sugerir cuántos contratos caben sin pasarte de tu riesgo.
- **Probabilidad mínima del modelo (%):** umbral para decidir si la sugerencia del modelo es lo bastante fuerte. Con tres escenarios (sube, neutro, baja), 45–55% ya es una lectura marcada; 97% no ocurre.

**Fila de métricas**
| Métrica | Qué significa | Cómo leerla |
|---|---|---|
| Cotización en vivo | Último precio y cambio vs. el cierre de ayer | El cambio es del día; no indica tendencia por sí solo |
| Rango del día | Mínimo y máximo de hoy y estado de la sesión | Un precio cerca del máximo o del mínimo del día da contexto de fuerza o debilidad |
| Soporte / Resistencia | Niveles clave calculados por el Agente de Estructura | Zonas donde el precio ha reaccionado antes; no son muros |
| Volumen hoy (x prom.) | Volumen frente al promedio de 20 días | 1,2x o más suele confirmar un movimiento; menos de 1x es poca convicción |
| Modelo: sube ≥2%/5d | Probabilidad estimada de subir 2% o más en 5 días hábiles | Compárala con la "base histórica" que aparece debajo |
| Modelo: baja ≤-2%/5d | Probabilidad de caer 2% o más en 5 días hábiles | Igual que la anterior |
| RSI (14) | Fuerza relativa reciente | Más de 70: sobrecompra; menos de 30: sobreventa. No son órdenes de vender o comprar |
| Estructura | Estado de la estructura de precio (tendencia, rango, cambio de carácter) | Ver SMC en el glosario |

**Cómo interpretar el modelo (importante)**
- Las tres probabilidades (sube, neutro, baja) **suman 100%**.
- Lo que importa es la **diferencia con la "base histórica"**: si históricamente sube ≥2% en 5 días el 20% de las veces y el modelo dice 24%, la ventaja es mínima.
- Debajo de las métricas aparece el **acierto fuera de muestra frente a la línea base**. Si el modelo no supera esa línea base, trátalo como ruido.
"""),

    ("📊 Pestaña 1 · TradingView & Técnico", """
**Qué muestra**
- **Gráfico de TradingView** con EMA y RSI. Su dato gratuito tiene unos 15 minutos de retraso; los cuadros superiores leen el precio más reciente.
- **Motor cuantitativo (4 paneles):** velas con EMA 9 y EMA 21 y líneas de soporte/resistencia; volumen; RSI; MACD.

**Cómo interpretarlo**
- **Tendencia:** precio por encima de EMA 21 y EMA 9 por encima de EMA 21 sugiere tendencia alcista; lo contrario, bajista. Un cruce de medias es **retrasado**: confirma lo que ya ocurrió.
- **Soporte y resistencia:** observa cómo reacciona el precio al tocarlos. Una ruptura es más creíble si el **cierre** queda fuera de la zona y el **volumen es alto**.
- **Volumen:** barras verdes/rojas según la vela. Volumen alto en una ruptura aumenta la confianza; una ruptura con poco volumen es sospechosa.
- **RSI:** en tendencia fuerte puede quedarse por encima de 70 mucho tiempo. Úsalo para detectar **divergencias** (el precio sube pero el RSI no) más que como señal aislada.
- **MACD:** el histograma que se acorta indica pérdida de impulso; el cruce de la línea con su señal es una confirmación tardía.

**Errores comunes**
- Operar solo por un cruce de EMA o un RSI extremo.
- Comparar el gráfico de TradingView con el precio en vivo sin recordar el retraso.
- Mezclar temporalidades: una señal en 5 minutos no dice nada sobre la tendencia diaria.
"""),

    ("🧠 Pestaña 2 · Agente IA", """
**Qué hace** (se activa con el botón **Ejecutar Agentes IA**)
1. **Arqueólogo:** busca en el historial los días de movimientos extremos del ticker (≥2,5 desviaciones respecto a su volatilidad reciente) y guarda lo que pasó los 30 días siguientes.
2. **Vigía:** reúne titulares de varias fuentes (Yahoo Finance, Investing.com, Bloomberg Línea, TradingView, NYSE, Reuters, CNBC, otros medios), el contexto macro (SPY, VIX, bono a 10 años) y el **calendario económico**.
3. **Estratega:** compara hoy con los eventos históricos más parecidos y redacta una tesis.

**Qué verás**
- **Pulso actual:** precio, sentimiento de las noticias (alcista/bajista/neutral/mixto), VIX y bono 10Y.
- **Titulares y catalizadores:** agrupados por fuente, con enlace. Revisa los titulares originales, no solo el resumen.
- **Calendario económico:** eventos de EE. UU. de impacto alto/medio de los próximos días y el próximo reporte de resultados del ticker.
- **Qué pasó en los análogos:** cuántos de los eventos parecidos subieron a 5, 15 y 30 días.
- **Gráfico de trayectorias:** las curvas reales de los 30 días posteriores a cada evento parecido, ajustadas al precio actual, y su promedio.
- **Tesis del estratega** y **tabla de evidencia histórica.**

**Cómo interpretarlo**
- **Es contexto, no un pronóstico.** Con solo 4 análogos, los porcentajes solo pueden ser 0, 25, 50, 75 o 100%. No son probabilidades.
- **Ranking de similitud (#1, #2…):** ordena qué evento es más parecido. El número de "coseno" casi nunca baja de 0,6 aunque los eventos no se parezcan, así que mira el orden, no el porcentaje.
- **Dispersión de las curvas:** si las 4 trayectorias van en direcciones muy distintas, el pasado no da una pista clara. Eso también es información.
- **Catalizadores históricos:** la IA los redacta de memoria; si no sabe, debe decir "sin catalizador identificado". Verifica fechas importantes en fuentes oficiales.
- **Cruza noticias con calendario:** un evento macro próximo (inflación, decisión de la Fed, reporte de resultados) puede cambiar todo el panorama; el riesgo de **IV crush** aparece en reportes de resultados.

**Errores comunes**
- Leer "75% de subida" como una probabilidad real.
- Ignorar que la IA puede equivocarse o inventar causas.
- Olvidar que los titulares tienen fecha: una noticia de hace una semana puede estar ya descontada.
"""),

    ("🎯 Pestaña 3 · Payoff & Campana IA", """
**Qué muestra**
Un simulador de **una compra de opción** (CALL o PUT) al vencimiento: ganancia o pérdida en dólares según el precio final de la acción, con una **campana de probabilidad** encima.

**Datos que introduces**
- **Contrato** (CALL o PUT), **strike**, **prima** (por acción; el contrato cubre 100 acciones) y **días al vencimiento.**
- **Sesgo IA (%):** desplazamiento supuesto del precio esperado. Si ejecutaste los Agentes IA, se rellena con el retorno medio de los análogos a 30 días (**una muestra pequeña: trátalo como hipótesis**, puedes ponerlo en 0).
- Si cargas un contrato desde la cadena de opciones, los datos se llenan solos.

**Resultados**
- **Punto de equilibrio (breakeven):** precio al que no ganas ni pierdes. CALL: strike + prima. PUT: strike − prima.
- **Costo de 1 contrato:** prima × 100.
- **Movimiento esperado (±1σ):** rango típico del precio al vencimiento según la volatilidad.
- **PoP (probabilidad de ganancia):** probabilidad de que el precio final supere el breakeven según la campana.
- **Tamaño sugerido:** cuántos contratos caben según tu capital, tu riesgo máximo y una pérdida supuesta de 50% de la prima (stop). Si sale 0, se explica por qué.

**Cómo interpretarlo**
- La **zona verde** del gráfico es ganancia y la **roja** es pérdida; la pérdida máxima de comprar una opción es **toda la prima**.
- La campana es una **simplificación** (distribución normal): no recoge saltos bruscos (reportes, noticias) ni colas gruesas. Un PoP de 40% no es un pronóstico, es una estimación bajo supuestos.
- Compara el **breakeven** con el movimiento esperado: si hace falta un movimiento mayor que ±1σ, es una apuesta exigente.
- El **stop del 50% de la prima** no está garantizado: en un hueco (gap) o con spreads amplios, la pérdida real puede ser mayor.

**Errores comunes**
- Usar el sesgo IA como si fuera seguro.
- Ignorar el paso del tiempo: la opción pierde valor cada día (theta), incluso si el precio no se mueve.
- Dimensionar la posición por el potencial de ganancia y no por lo que puedes perder.
"""),

    ("📈 Pestaña 4 · Cadena de opciones (CALL / PUT)", """
**Qué muestra**
- **Vencimientos** disponibles y, para el elegido: **IV Rank estimado**, **IV promedio de la cadena** y **próximo reporte de resultados.**
- **Top 5 de contratos** de la dirección que sugiere el modelo (CALL, PUT o **ESPERAR**).
- **Cadena dual** CALLS | PUT con strikes, precios, volumen, interés abierto y Griegas; descarga en Excel.
- **Mapa de interés abierto** con **Max Pain** y muros de CALL y PUT.

**Cómo se elige el Top 5**
- **Dirección:** CALL si la probabilidad de subir supera a la de bajar por al menos 5 puntos porcentuales; PUT en el caso contrario; si no, **ESPERAR** (no se fuerza una operación).
- **Filtros de calidad:** cotización bid/ask viva, interés abierto de 50 contratos o más, spread (ask−bid) menor al 25% del precio medio, IV entre 5% y 300% y costo dentro de tu presupuesto.
- **Puntaje:** favorece delta cercano a 0,45, buena liquidez, breakeven cercano y spreads bajos.
- Las noticias y los análogos de la IA se muestran como contexto; **no entran en el cálculo** del Top 5.

**Cómo interpretar las columnas**
- **Prima / Costo total:** precio por acción y por contrato (×100). Se usa el punto medio entre bid y ask.
- **Breakeven y Dist. BE:** cuánto debe moverse la acción para empatar.
- **Delta:** sensibilidad al precio; también es una aproximación de la probabilidad de terminar en dinero. Delta 0,45 ≈ cerca del dinero.
- **Prob. ITM:** probabilidad teórica (modelo Black-Scholes) de terminar en dinero. No equivale a probabilidad de ganar: debes superar el breakeven.
- **Spread (%):** qué tan caro es entrar y salir. Más de 10% ya es un costo importante.
- **IV (%):** volatilidad implícita del contrato. **Open Int.:** contratos abiertos (liquidez).

**IV Rank (estimado) e IV crush**
- Yahoo no entrega el historial de IV, así que el IV Rank se **estima** comparando la IV actual con el rango de la volatilidad *realizada* del último año. Úsalo solo como referencia.
- Si hay **reporte de resultados antes del vencimiento**, la IV suele caer después de publicarse (**IV crush**) y la prima puede perder valor aunque el precio se mueva a tu favor.

**Mapa de interés abierto**
- **Muro CALL / PUT:** strikes con más contratos abiertos; pueden actuar como zonas de resistencia o soporte, sobre todo cerca del vencimiento.
- **Max Pain:** strike donde los compradores de opciones perderían más; hay quien lo ve como "imán", pero no es una regla.
- **Ratio Put/Call:** más puts que calls puede indicar cobertura o pesimismo; también puede ser simple protección de carteras.

**Errores comunes**
- Elegir por precio bajo sin mirar spread ni liquidez.
- Comprar opciones antes de un reporte sin considerar el IV crush.
- Leer la prob. ITM como prob. de ganar.
"""),

    ("🏢 Pestaña 5 · Informe fundamental", """
**Qué muestra**
Un informe de la empresa construido con datos de Yahoo Finance: a qué se dedica, **posición financiera y estructura**, **datos fundamentales y valoración** (métricas TTM y consenso de analistas), **distancia a máximos de 52 semanas**, **últimas noticias** y **movimientos de directivos (insiders).**

**Cómo interpretarlo**
- **Valoración (P/E, ventas, márgenes):** compáralas con empresas del mismo sector y con la propia historia; un P/E alto no es malo si el crecimiento lo justifica.
- **Consenso de analistas:** es una opinión promedio y suele ir con retraso; úsala como referencia, no como señal.
- **Distancia a máximos de 52 semanas:** cerca del máximo indica fuerza de precio; lejos, corrección o debilidad. No dice si está cara o barata.
- **Insiders:** compras de directivos con dinero propio pueden ser una señal positiva; las ventas son menos informativas (hay planes programados, impuestos, diversificación).
- **Noticias:** abre siempre la fuente original.

**Errores comunes**
- Tomar un dato aislado (un P/E, un precio objetivo) como conclusión.
- Pasar por alto la fecha de los datos: algunos campos se actualizan trimestralmente.
"""),

    ("🧪 Pestaña 6 · Backtest", """
**Qué responde**
*¿Las señales (CHoCH, BOS, rupturas, CRT sweep, confluencia) habrían superado al azar en el pasado, con costos?*

**Cómo se calcula**
- La señal se genera con datos **hasta el cierre** de cada día (sin mirar el futuro).
- Se entra en la **apertura del día siguiente** y se sale a **1, 3 o 5 días**.
- Se resta el **costo por operación (pb).** 5 pb = 0,05%; para opciones usa 30 pb o más.
- Se descartan señales solapadas del mismo tipo para no contar dos veces el mismo movimiento.
- Se compara con la **línea base**: operar todos los días en la misma dirección.

**Lectura de la tabla (en este orden)**
1. **n:** número de casos. Con **menos de 30, ignora la fila.**
2. **veredicto:** solo "ventaja" merece atención.
3. **exceso:** lo que gana la señal por encima de la línea base.
4. **t vs base:** debe ser mayor a 2 para que la diferencia no parezca casualidad.
5. **acierto:** míralo al final; manda el retorno medio.

**Diagnóstico automático — metas para dar por válida una señal**
- n ≥ 30 (ideal 50 o más).
- t ≥ 2 frente a la línea base.
- Retorno medio positivo después de costos.
- Exceso positivo en los **tres** horizontes (1, 3 y 5 días).
- Se repite en **3 o más activos.**
- La línea de retorno acumulado sube de forma sostenida, no por un solo salto.

**Estados:** ✅ Candidata · 👀 En observación (se ve bien pero faltan datos) · ⚪ Sin evidencia · ⚠️ Negativa · 🚫 Ignorar (n<30).

**Gráficos**
- **Velas con señales:** ▲ compra y ▼ venta. Verde = ganó a los días elegidos; rojo = perdió; gris = sin resultado aún.
- **Retorno acumulado:** suma de las operaciones (sin solape) a lo largo del tiempo.
- **Mapa señal × horizonte:** verde = mejor que el azar; rojo = peor; revisa el n de cada celda.

**Cómo intervenir**
- Repite con **más años** (8–10) y **otros tickers.**
- Sube el costo para ver si la ventaja sobrevive.
- Fija el criterio **antes** de mirar los resultados; si pruebas muchas combinaciones, alguna saldrá bien por casualidad.
- **Interpretar con IA** redacta la lectura en lenguaje claro; el estado de cada señal lo deciden las reglas.

**Limitaciones:** pocos activos y pocos años; resultados pasados no garantizan los futuros.
"""),
]

# ---------------------------------------------------------------------------------------------
# Glosario A–Z: (término, definición)
# ---------------------------------------------------------------------------------------------
TERMINOS = [
    ("Acierto (win rate)", "Porcentaje de operaciones que terminaron con ganancia. No basta por sí solo: un 60% de acierto con pérdidas grandes y ganancias pequeñas pierde dinero."),
    ("Acierto fuera de muestra", "Qué tan bien predice el modelo datos que no vio al entrenarse. Debe compararse con la línea base."),
    ("Análogos", "Eventos históricos del mismo activo con un movimiento extremo y un contexto parecido al de hoy. Con pocos casos, son contexto y no probabilidad."),
    ("ATR", "Rango verdadero promedio: mide cuánto se mueve el precio por vela. Se usa para fijar tolerancias de niveles."),
    ("Backtest", "Prueba de una estrategia o señal con datos históricos para ver cómo habría funcionado."),
    ("Base histórica / Línea base", "Resultado de operar todos los días sin ninguna señal. Una señal solo aporta si supera esta referencia."),
    ("Bid / Ask", "Precio al que alguien compra (bid) y al que alguien vende (ask). La diferencia es el spread."),
    ("Black-Scholes", "Modelo teórico para valorar opciones. Aquí se usa para calcular delta y probabilidad de terminar en dinero."),
    ("BOS (Break of Structure)", "Ruptura de un máximo o mínimo previo **a favor** de la tendencia vigente; sugiere continuación."),
    ("Breakeven (punto de equilibrio)", "Precio de la acción al vencimiento en el que no ganas ni pierdes. CALL: strike + prima. PUT: strike − prima."),
    ("CALL", "Opción que da derecho a comprar la acción al precio strike. Gana si el precio sube lo suficiente."),
    ("CHoCH (Change of Character)", "Primer quiebre de estructura en contra de la tendencia previa (por ejemplo, un máximo descendente que se rompe al alza). Sugiere posible cambio de tendencia, no lo garantiza."),
    ("Confluencia", "Coincidencia de dos fuentes distintas en la misma dirección (por ejemplo, un evento estructural más un sweep de CRT)."),
    ("Costo por operación (pb)", "Costo de entrar y salir, en puntos básicos (1 pb = 0,01%)."),
    ("CRT / Sweep", "Patrón de velas en el que el precio barre un extremo previo (toma liquidez) y vuelve a cerrar dentro del rango. Puede anticipar giro, pero genera muchas falsas señales."),
    ("Delta (Δ)", "Cuánto cambia el precio de la opción por cada dólar que se mueve la acción. Un CALL cerca del dinero ronda 0,5; un PUT, −0,5."),
    ("EMA", "Media móvil exponencial: promedio de precios que da más peso a los datos recientes (aquí, de 9 y 21 períodos)."),
    ("Exceso", "Retorno de una señal menos el de la línea base."),
    ("Exposición máxima", "Tope del capital que puedes invertir en una sola posición (25% por defecto)."),
    ("Gap", "Salto entre el cierre de un día y la apertura del siguiente. Puede saltarse tu stop."),
    ("Griegas", "Medidas de sensibilidad de una opción: delta (precio), gamma, theta (tiempo), vega (volatilidad)."),
    ("Horizonte", "Número de días que se mantiene la operación en el backtest (1, 3 o 5)."),
    ("In / At / Out of the money (ITM/ATM/OTM)", "Dentro, en o fuera del dinero. Un CALL está ITM si el precio supera el strike; un PUT, si está por debajo."),
    ("Interés abierto (Open Interest)", "Cantidad de contratos abiertos. Más interés abierto suele significar más liquidez."),
    ("IV (volatilidad implícita)", "Volatilidad que el mercado descuenta en el precio de la opción. Opciones con IV alta son más caras."),
    ("IV crush", "Caída fuerte de la IV después de un evento (por ejemplo, un reporte de resultados). La opción pierde valor aunque el precio se mueva a tu favor."),
    ("IV Rank (estimado)", "Posición de la IV actual dentro de su rango anual. Aquí se estima con volatilidad realizada porque Yahoo no entrega historial de IV."),
    ("Look-ahead (mirar el futuro)", "Error de usar datos que aún no existían al momento de decidir. El backtest está diseñado para evitarlo."),
    ("MACD", "Indicador de impulso basado en la diferencia de dos medias (12 y 26) y su línea de señal (9)."),
    ("Max Pain", "Strike donde los compradores de opciones perderían más al vencimiento. Algunos lo usan como referencia de 'imán'."),
    ("Modelo de 3 clases", "El modelo estima probabilidades de que la acción **suba** ≥2%, **baje** ≥2% o quede **neutra** en 5 días. Suman 100%."),
    ("n", "Número de casos en una muestra. A menor n, menos fiable el resultado."),
    ("Overfitting (sobreajuste)", "Ajustar una estrategia tanto al pasado que parece excelente allí y falla después. Se combate con muestras grandes y validación en otros activos."),
    ("PoP", "Probabilidad de ganancia estimada (superar el breakeven) bajo los supuestos del simulador."),
    ("Premercado", "Operaciones antes de la apertura regular; suele tener menos volumen y más saltos."),
    ("Prima", "Precio de la opción por acción. El contrato cubre 100 acciones, así que el costo es prima × 100."),
    ("PUT", "Opción que da derecho a vender la acción al strike. Gana si el precio baja lo suficiente."),
    ("Ratio Put/Call", "Proporción de puts frente a calls (en interés abierto o volumen). Más puts puede indicar cobertura o pesimismo."),
    ("Retorno acumulado", "Suma de los retornos de las operaciones a lo largo del tiempo."),
    ("RSI", "Índice de fuerza relativa (0–100). Por encima de 70, sobrecompra; por debajo de 30, sobreventa."),
    ("Similitud (ranking)", "Orden de parecido entre el contexto actual y cada evento histórico, calculado con vectores de texto. Interpreta el orden, no el porcentaje."),
    ("SMC (Smart Money Concepts)", "Enfoque que describe la estructura del precio con máximos/mínimos, cambios de carácter y rupturas."),
    ("Soporte / Resistencia", "Zonas de precio donde históricamente ha habido compras (soporte) o ventas (resistencia)."),
    ("Spread (%)", "Diferencia entre ask y bid como porcentaje del precio medio. Un spread amplio encarece entrar y salir."),
    ("Stop (stop-loss)", "Nivel de pérdida a partir del cual se cierra la operación. Aquí se supone 50% de la prima; no está garantizado."),
    ("Strike", "Precio de ejercicio de la opción."),
    ("t (estadístico t)", "Mide si la diferencia entre la señal y la línea base es grande frente al ruido. |t| mayor a 2 sugiere que no es casualidad."),
    ("Tamaño de posición", "Cuántos contratos operar según capital, riesgo máximo por operación y pérdida por contrato."),
    ("Theta (θ)", "Pérdida diaria de valor de una opción por el paso del tiempo."),
    ("Volumen relativo", "Volumen de la vela actual frente al promedio de las 20 anteriores. 1,2x o más suele confirmar un movimiento."),
    ("VIX", "Índice de volatilidad esperada del S&P 500, llamado 'índice del miedo'. Valores altos indican más incertidumbre."),
    ("Walk-forward", "Validación que reentrena el modelo avanzando en el tiempo y prueba siempre con datos posteriores."),
    ("σ (desviación estándar)", "Medida de dispersión. ±1σ cubre alrededor del 68% de los resultados en una distribución normal."),
]


def renderizar_pestana_glosario():
    st.markdown("## 📖 Glosario y guía de interpretación")
    st.warning(AVISO)
    st.caption("Qué muestra cada pestaña, cómo leerla correctamente y qué errores evitar. Abre cada sección.")

    for titulo, cuerpo in SECCIONES:
        with st.expander(titulo, expanded=False):
            st.markdown(cuerpo)

    st.markdown("### 🔤 Términos A–Z")
    q = st.text_input("Buscar término:", key="glosario_buscar", placeholder="ej. delta, IV crush, backtest…").strip().lower()
    items = [(t, d) for t, d in sorted(TERMINOS, key=lambda x: x[0].lower())
             if not q or q in t.lower() or q in d.lower()]
    if not items:
        st.info("Sin coincidencias.")
    for t, d in items:
        st.markdown(f"**{t}** — {d}")

    st.divider()
    st.caption(AVISO)
