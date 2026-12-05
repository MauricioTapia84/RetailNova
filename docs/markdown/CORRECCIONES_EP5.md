# Registro de correcciones técnicas EP5

Fecha de revisión: 28 de octubre de 2026. Evidencia: contenido del ZIP proporcionado y ejecución local de la versión corregida. Este registro no representa el historial del tablero Jira ni acredita fechas anteriores de trabajo.

| Hallazgo | Corrección aplicada | Evidencia |
| --- | --- | --- |
| README y variables de telecomunicaciones | Contexto de retail, compras, promociones, devoluciones, reclamos y campañas | README y src/generate_data.py |
| Regiones genéricas | Metropolitana, Valparaíso y Biobío, con mayor representación metropolitana | data/raw/dataset.csv y outputs/graphs/resumen_regional.png |
| Tasa de abandono 2,14% sin alineación | Simulación probabilística calibrada a 24% esperado; 23,995% observado | Metadatos del dataset |
| Ausencia de nulos | 14.800 clientes (8%) con demografía incompleta | Metadatos y resumen_calidad.json |
| Generador en orden inverso | Flujo secuencial encapsulado en función reproducible | Notebook 01 y script generador |
| Historial de 36 meses declarado pero no materializado | Historial mensual sintético agregado desde abril de 2023 hasta marzo de 2026; resumen por cliente derivado de la actividad | data/raw/historial_mensual_36m.csv.gz, data/raw/dataset.csv y metadatos |
| Rutas de importación dependientes de scripts/ | Rutas centralizadas e importaciones desde src/ para scripts y notebooks | src/paths.py y notebooks/*.ipynb |
| Prioridad derivada de la etiqueta usada como predictor | Eliminación de prioridad y lista explícita de predictores anteriores al corte | FEATURES en src/analyze.py |
| Etiqueta sintética sin compras verificables | Cero compras en período posterior de seis meses, contrastable con última compra al cierre | CSV y verify_project.py |
| Comparación y ajuste sobre test | Selección de modelo y umbral en validación; test reservado | data/processed/train/comparacion_validacion.csv, outputs/model/metricas_test.json y data/processed/particiones.csv |
| Celdas sin resultados guardados | Ejecución de los notebooks con salidas y gráficos embebidos | notebooks/*.ipynb |
| Ruta absoluta a un computador | Rutas relativas a la raíz del proyecto | scripts y notebooks |
| Sin artefactos exportados para demostración | Modelo, clientes puntuados de test, métricas, gráficos y auditoría regional | outputs/model/, outputs/graphs/ y data/processed/ |

## Validación realizada

Se ejecutaron los notebooks en orden mediante el ejecutor en proceso de IPython. En este entorno no fue posible iniciar el kernel de Jupyter por una restricción de sockets; se utilizó ejecución en proceso sin modificar el cálculo, y se guardaron salidas de texto, tablas e imágenes en los archivos ipynb. La ejecución interactiva en la interfaz de Jupyter no se validó aquí.

El control src/verify_project.py pasó: tamaño de cohorte, unicidad, regiones, proporción de abandono, 8% de demografía incompleta, fechas, definición del objetivo, exclusión de fugas conocidas, particiones disjuntas, aislamiento del test y notebooks sin errores. No es una prueba exhaustiva de ausencia de sesgos o de fuga en datos reales.

## Resultados de test sintético

Regresión logística con pesos de clase seleccionada por Optuna en validación. El EDA reserva 20% (37.000 clientes) como holdout; la selección se hace con una validación interna del 80% restante y el modelo final se reajusta con todo train. En la última ejecución sintética: ROC-AUC 0,675; average precision 0,417; precision 0,324; recall 0,698; F1 0,443. Umbral elegido en validación: 0,453. K-Means con k=3 obtuvo el mayor silhouette (0,135) entre las técnicas evaluadas sobre una muestra común. Estos resultados no implican cumplimiento de criterios de aceptación de EP3; deben contrastarse con esos criterios y con una validación comercial. No se presentan como resultados reales ni como un modelo listo para producción.

El notebook EDA cubre diccionario y traducción, inspección, holdout estratificado, análisis de train, ingeniería de características, diagnósticos de selección, gráficos guardados y exportaciones para modelado y dashboard. El notebook de modelado carga primero solo train, compara estrategias de balanceo sin sobremuestreo por defecto, explora clustering con una muestra común, optimiza cuatro familias con Optuna, compara las métricas de los modelos optimizados y reporta curvas ROC/precision–recall, lift, ganancia acumulada y SHAP. Los splits CSV raw y procesados se organizan en subcarpetas `train/` y `test/`; la fuente sintética completa y el historial mensual de 36 meses permanecen en la raíz de `data/raw/`. Las figuras y artefactos del modelo están separados en `outputs/graphs/` y `outputs/model/`. La selección del modelo se realiza con validación interna y el holdout solo se carga para la evaluación final.

## Pendientes de gestión y entrega

El informe de EP3 se conserva en `docs/word/Encargo 2.docx` como línea base. No se alteraron sus compromisos. Se debe registrar en el tablero real el trabajo efectuado, responsables, fechas, esfuerzo, estado y desviaciones; adjuntar enlaces o capturas verificables y calcular el avance contra tareas ponderadas del plan. El enlace a Jira presente en el documento no fue consultado. No se inventaron responsables, costos, aprobaciones ni porcentajes de avance.

Se mantiene pendiente elaborar el dashboard comprometido, el informe de ejecución de 5–8 páginas y la presentación. El CSV de riesgo cubre solo clientes de test para demostración; no constituye despliegue comercial sobre todos los clientes.


## Actualización del 1 de noviembre de 2026

Se aplica calibración sigmoide mediante CV3 únicamente sobre 118.400 clientes de ajuste. Se mantiene validación de 29.600 para fijar umbral y comparar Brier y log loss. No se reajusta con todo desarrollo después de fijar el umbral. Test de 37.000 ya había sido observado en versiones previas; se reporta explícitamente como reevaluación, no como validación independiente nueva.

Los JSON de métricas y CSV de predicciones antiguos se sincronizan como alias de la salida final calibrada. La auditoría regional, las matrices y curvas se regeneran a partir de las mismas puntuaciones. La lista de predictores pasa a tener una única fuente de entrenamiento oficial en modeling.py; analyze.py no permite sobrescribirla con el protocolo anterior.

Se añade predict.py para inferencia sin etiquetas y top5_shap_final.csv para cubrir la visualización de cinco factores del plan EP3. SHAP describe el score base antes de calibración, no causalidad ni variación de la probabilidad calibrada. Se refuerzan verificaciones de igualdad entre alias, umbral, auditoría, Brier y predicción tras deserialización.

Evidencia de ejecución: notebook 03 reejecutado, controles del verificador y versiones de entorno fijadas. Los notebooks 01 y 02 y el historial sintético de 36 meses se conservan de la entrega del equipo y se verifican por sus contratos; no se declara una reejecución completa de generación en esta actualización.

Las métricas numéricas vigentes son exclusivamente las de outputs/model/metricas_modelado_avanzado_test.json. Las cifras de apartados anteriores documentan el historial de iteraciones y no deben copiarse al informe final. Falta incorporar la evidencia del dashboard y evidencias actuales de Jira. No se publicaron commits ni se modificó Jira desde esa sesión.

## Actualización del 5 de diciembre de 2026

La plataforma de visualización del proyecto se cambió de Power BI a Looker Studio (Google Data Studio). Se propone Google Sheets como puente manual para conectar los CSV, usando una cuenta estándar existente y el conector estándar sin costo incremental de licencia; el dashboard no se declara publicado ni validado hasta adjuntar evidencia. Los CSV disponibles son sintéticos y de demostración, no datos operacionales.

Se descartó la estimación posterior de costos de tres meses. La estimación original de EP1 se conserva como línea base de implementación para 16 semanas; los costos de operación se presentarán separadamente con un horizonte común de 12 meses para ambas alternativas. Aún se deben confirmar las horas y tarifas de mantenimiento, y cualquier infraestructura o servicio adicional; no se extrapola el costo de implementación como si fuera costo operativo.

El escenario de 2.220 clientes retenidos y CLP 1.332.000.000 corresponde únicamente a ventas brutas hipotéticas. No es utilidad, beneficio incremental comprobado ni ROI. Para estimar beneficio neto se requieren margen de contribución, costos de contacto e incentivos, retención atribuible y evidencia de un piloto controlado.
