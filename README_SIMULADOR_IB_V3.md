# Simulador IB v3 corregido

## Propósito de la aplicación

El programa genera la evidencia computacional utilizada en la monografía de Física del IB. No es un adorno visual: cada módulo produce variables, tablas y gráficas que responden a una parte concreta de la pregunta de investigación.

1. **Módulo orbital:** integra una órbita kepleriana con Euler explícito, RK4 y Velocity-Verlet; mide conservación, cierre orbital y reversibilidad numérica.
2. **Módulo de Ehrenfest:** simula una distribución de partículas entre dos compartimentos; calcula multiplicidad, entropía, relajación, fluctuaciones y probabilidad estacionaria de macroestados.
3. **Módulo JPL Horizons:** permite contrastar el modelo ideal de dos cuerpos con vectores cartesianos externos. Esta comparación evalúa los límites del modelo orbital, no demuestra directamente la segunda ley.

## Archivos principales

- `simulador_ib_v3_corregido.py`: aplicación gráfica, modo por lotes y pruebas automáticas.
- `requirements.txt`: dependencias compatibles.
- `run_windows_v3.bat`: instalación y apertura de la interfaz en Windows.
- `run_experimento_ib_v3.bat`: ejecución reproducible del experimento completo.
- `outputs_ib_v3/`: tablas, metadatos y figuras obtenidos con el modo por lotes.

## Instalación en Windows

### Opción automática

Coloca en la misma carpeta `simulador_ib_v3_corregido.py`, `requirements.txt` y `run_windows_v3.bat`. Haz doble clic en `run_windows_v3.bat`. El archivo crea un entorno virtual si no existe, instala las dependencias y abre la interfaz.

### Opción desde VS Code o PowerShell

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python simulador_ib_v3_corregido.py
```

## Verificación antes de obtener datos

Ejecuta primero:

```powershell
python simulador_ib_v3_corregido.py --self-test
```

El mensaje esperado es:

```text
Todas las pruebas automáticas se completaron correctamente.
```

Las pruebas comprueban, entre otros puntos, que la secuencia temporal termina exactamente en el tiempo solicitado, que la normalización de archivos externos funciona y que las métricas esenciales pueden calcularse.

## Experimento reproducible de la monografía

Para regenerar las tablas y figuras usadas en el documento:

```powershell
python simulador_ib_v3_corregido.py --batch --output outputs_ib_v3
```

También puede hacerse con doble clic en `run_experimento_ib_v3.bat`.

### Condiciones del experimento orbital

- Unidades normalizadas: `mu = 1`, `a = 1`, `e = 0.5`.
- Periodo teórico: `T = 2*pi`.
- Métodos: Euler explícito, RK4 y Velocity-Verlet.
- Refinamientos: 160, 320 y 640 pasos por periodo.
- Métricas: máxima deriva relativa de energía, máxima deriva relativa de momento angular, error de cierre al tiempo teórico, error de posición al invertir la velocidad y error de velocidad al regresar.

### Condiciones del experimento de Ehrenfest

- Tamaños: `N = 20, 100, 500`.
- Ensayos independientes: 200 por tamaño.
- Duración: `10N` pasos.
- Estado inicial: todas las partículas a la izquierda.
- Periodo de descarte para retornos desde equilibrio: `5N` pasos.
- Métricas: `S/kB`, `S/Smax`, media y desviación de `n`, RMSE frente a la solución analítica, probabilidad estacionaria del macroestado extremo y retornos observados tras el descarte.

## Relación entre los archivos de salida y la monografía

### `tabla_orbita_integradores.csv`

Esta tabla alimenta la sección de resultados orbitales.

- `method`: integrador utilizado.
- `steps_per_period`: resolución temporal.
- `dt_over_T`: paso normalizado.
- `max_abs_rel_energy_drift`: máximo de `|E(t)-E0|/|E0|`.
- `max_abs_rel_h_drift`: máximo de `|h(t)-h0|/|h0|`.
- `closure_error`: distancia entre la posición después de un periodo teórico y la posición inicial, normalizada por el semieje mayor.
- `dimensionless_reversibility_error`: error de retorno de posición después de integrar, invertir la velocidad e integrar la misma secuencia de pasos.
- `velocity_reversal_error`: error de la velocidad final respecto de `-v0`.

Interpretación conjunta:

- Un error energético pequeño no demuestra por sí solo reversibilidad.
- Un error de retorno pequeño no demuestra por sí solo exactitud respecto de la órbita verdadera.
- Euler funciona como control negativo porque introduce deriva sistemática.
- RK4 ofrece gran exactitud de trayectoria a corto plazo, pero no es un método simpléctico ni exactamente simétrico en el tiempo.
- Velocity-Verlet es de segundo orden, simpléctico y simétrico; puede deshacer su mapa discreto casi hasta el redondeo aunque mantenga un error de fase apreciable respecto del periodo exacto.

### `tabla_ehrenfest.csv`

Esta tabla alimenta la sección de resultados estadísticos.

- `N`: número de partículas.
- `S_max_over_kB`: máximo combinatorio de la entropía adimensional.
- `mean_final_S_over_Smax`: entropía media final normalizada.
- `mean_final_left`: media final de partículas a la izquierda.
- `std_final_left`: desviación estándar final.
- `theoretical_mean_left`: valor binomial esperado `N/2`.
- `theoretical_std_left`: valor binomial esperado `sqrt(N)/2`.
- `log10_P_all_left_equilibrium`: logaritmo decimal de la probabilidad estacionaria `2^-N`.
- `returns_after_burn_in`: retornos al estado inicial observados después de `5N` pasos.

La cantidad `2^-N` no es la probabilidad de volver en el siguiente paso. Es el peso estacionario del macroestado con todas las partículas a un lado. Desde el estado inicial existe, por ejemplo, un retorno temprano en dos pasos con probabilidad `1/N`; ese evento pertenece al transitorio y no representa una fluctuación desde equilibrio. La escala media de recurrencia estacionaria crece como `2^N`.

### Figuras

- `fig_1_orbitas_integradores.png`: diferencia visual entre los métodos.
- `fig_2_deriva_energia.png`: conservación de energía.
- `fig_3_convergencia_reversibilidad.png`: sensibilidad de los errores al refinamiento.
- `fig_4_relajacion_entropica.png`: aumento y fluctuaciones de `S/kB`.
- `fig_5_media_ehrenfest_teoria.png`: validación de la media simulada frente a la solución analítica.
- `fig_6_probabilidad_retorno.png`: caída exponencial del peso del macroestado extremo.
- `fig_7_distribucion_final.png`: aproximación a la distribución binomial.

Las animaciones de la interfaz tienen una función explicativa semejante a una simulación educativa. Para la evaluación deben citarse las tablas, figuras estáticas, parámetros, semillas y archivos CSV, porque estos son reproducibles y permiten análisis cuantitativo.

## Uso de JPL Horizons

En la pestaña orbital se puede cargar un CSV limpio o descargar vectores mediante la API. La aplicación solicita posición y velocidad con `VEC_TABLE=2`, en unidades km y s.

Procedimiento recomendado:

1. Define un caso sencillo, por ejemplo Tierra respecto del Sol.
2. Usa `COMMAND=399` y `CENTER=500@10`.
3. Elige fechas, intervalo y paso, y registra esos valores.
4. Usa el primer vector JPL como `r0` y `v0`.
5. Ajusta `mu` al cuerpo que ocupa el origen de `CENTER`: para una trayectoria heliocéntrica debe usarse el parámetro gravitacional del Sol, no el de la Tierra.
6. Ejecuta la comparación con al menos dos pasos de integración, `dt` y `dt/2`.
7. Conserva el CSV, el texto de respuesta y el JSON de metadatos.
8. Interpreta `delta_r(t)` y `delta_v(t)` junto con su valor relativo y su forma temporal.

Reglas de interpretación:

- El error inicial debe ser cercano a cero. De lo contrario, existe una desalineación de unidades, tiempos, centro o marco.
- Si al reducir `dt` el residual disminuye claramente, domina el error numérico.
- Si el residual cambia poco, dominan las simplificaciones físicas del modelo de dos cuerpos.
- Una curva suave creciente suele ser compatible con error de fase; una oscilación puede reflejar perturbaciones omitidas; una discontinuidad sugiere un problema de datos o referencia.
- La aplicación rechaza comparaciones fuera del intervalo integrado en lugar de extrapolar silenciosamente.

Los materiales revisados no incluían una consulta JPL ejecutada. Por ello, el documento presenta esta parte como protocolo pendiente y no como resultado ya obtenido.

## Correcciones incorporadas respecto de la versión 2

- Integración que llega exactamente al tiempo final, sin redondear el número de pasos y alterar la duración.
- Comparación externa sin extrapolación silenciosa.
- Consulta Horizons con la tabla de vectores mínima necesaria y registro de metadatos.
- Comprobación explícita entre `CENTER` y el parámetro gravitacional.
- Semillas independientes y reproducibles para los ensayos de Ehrenfest.
- Solución analítica de la media, validación binomial, tratamiento de la paridad y periodo de descarte.
- Diferenciación entre probabilidad estacionaria, retorno temprano y recurrencia.
- Experimento por lotes, pruebas automáticas y exportación de tablas listas para la monografía.
- Animación de la órbita y del modelo de partículas sin sustituir el análisis cuantitativo.

## Uso académico responsable

La aplicación genera evidencia; no reemplaza la interpretación del estudiante. Antes de entregar, conserva el código utilizado, las salidas originales y las decisiones metodológicas. Revisa que la redacción final refleje tu comprensión y que cualquier consulta JPL descrita haya sido realmente ejecutada.
