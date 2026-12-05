# Guía de Looker Studio (Google Data Studio)

Esta guía define una conexión de demostración mediante el conector estándar de Google Sheets. La fuente de verdad son los CSV del repositorio; Google Sheets funciona como copia para visualización. Se asume una cuenta estándar existente y que no se usan conectores pagados. Esto no implica que el dashboard esté publicado ni que tenga actualización automática.

## Fuentes del proyecto

- `data/processed/test/clientes_riesgo_test.csv`: fuente principal para el dashboard de demostración. Contiene 37.000 filas sintéticas del conjunto de test.
- `data/processed/test/auditoria_regional.csv`: métricas agregadas por región.
- `data/processed/test/top5_shap_final.csv`: factores SHAP globales del score base. No son causales ni representan puntos porcentuales.
- `outputs/model/metricas_modelado_avanzado_test.json`: referencia para contrastar las métricas del modelo; no es una fuente tabular del dashboard.

No usar `data/processed/train/dashboard_train.csv` para mostrar el riesgo final: contiene train y no las puntuaciones finales del test. Los datos de test son sintéticos y no deben presentarse como una fuente operativa de clientes reales.

## Conexión inicial

1. En la cuenta de Google existente, crear un archivo de Sheets para la demostración, por ejemplo `RetailNova_Dashboard_Demo`.
2. Importar cada CSV a una pestaña independiente: `clientes_riesgo_test`, `auditoria_regional` y `top5_shap_final`. Mantener la primera fila como encabezados y no renombrar columnas.
3. En Looker Studio, crear una fuente de datos con el conector **Google Sheets**, elegir el archivo y la pestaña correspondiente, marcar que la primera fila contiene encabezados y conectar.
4. Añadir las fuentes al informe. Mantener SHAP como resumen global independiente: no combinarlo con la tabla de clientes ni afirmar que cambia al filtrar por región.
5. Configurar el acceso según las cuentas autorizadas del equipo. No incluir credenciales en el repositorio ni publicar datos distintos de los sintéticos aprobados.

## Campos y tipos

| Fuente y campo | Tipo en Looker Studio | Uso |
| --- | --- | --- |
| `clientes_riesgo_test.id_cliente` | Número, identificador | Conteo distinto de clientes; no sumar. |
| `clientes_riesgo_test.region` | Texto, dimensión | Filtro y desgloses regionales. |
| `clientes_riesgo_test.probabilidad_abandono` | Número decimal entre 0 y 1 | Promedio estimado; mostrar con formato porcentaje. |
| `clientes_riesgo_test.abandono_observado` | Entero 0/1 | Tasa observada del test sintético solamente. |
| `clientes_riesgo_test.prediccion` | Entero 0/1 | Conteo de alertas según el umbral seleccionado. |
| `clientes_riesgo_test.nivel_riesgo` | Texto, dimensión | Filtro y distribución Bajo/Medio/Alto. |
| `auditoria_regional.region` | Texto, dimensión | Región de la auditoría. |
| `auditoria_regional.clientes_test` | Entero | Tamaño del grupo regional en test. |
| `auditoria_regional.tasa_abandono`, `probabilidad_promedio`, `recall`, `precision` | Número decimal entre 0 y 1 | Formato porcentaje; conservar como métricas separadas. |
| `auditoria_regional.roc_auc`, `brier` | Número decimal | Métricas de evaluación; no formatear como porcentaje. |
| `top5_shap_final.variable`, `nombre_legible`, `interpretacion` | Texto | Etiquetas y explicación global. |
| `top5_shap_final.importancia_shap` | Número decimal | Importancia SHAP del score base. |

Si Sheets o Looker Studio interpreta un valor con tipo incorrecto, corregir el tipo en la fuente y volver a revisar los agregados; no editar los valores para que coincidan artificialmente con una tarjeta.

## Actualización de los datos

La actualización es manual:

1. Ejecutar el proceso del proyecto que produce las salidas actualizadas.
2. Importar el CSV nuevo en la pestaña existente correspondiente, reemplazando las filas anteriores y conservando exactamente los encabezados.
3. En Looker Studio, actualizar los datos de la fuente. Si cambió el esquema, actualizar también los campos antes de revisar el informe.
4. Registrar fecha, responsable y versión/commit de los archivos usados.

No afirmar actualización programada ni conexión directa al repositorio: la copia en Sheets no se sincroniza sola con los CSV.

## Filtros e indicadores

- Filtros disponibles en la fuente principal: `region` y `nivel_riesgo`. No hay campos de canal ni campaña en ese CSV.
- Clientes analizados: conteo distinto de `id_cliente`.
- Probabilidad promedio: promedio de `probabilidad_abandono`, presentado como estimación y no como tasa observada.
- Abandono observado: promedio de `abandono_observado`; usar solo para explicar la cohorte sintética de test.
- Clientes en alerta: conteo de filas con `prediccion = 1`.
- El resumen `top5_shap_final.csv` es global y no debe parecer filtrado por región.

## Validación y evidencia antes de presentar

Con filtros limpios, contrastar la fuente principal con el CSV:

- 37.000 filas e identificadores únicos.
- Probabilidad media: aproximadamente 23,99%.
- Abandono observado en el test sintético: aproximadamente 23,94%.
- Predicciones positivas (`prediccion = 1`): 19.196.
- Distribución de riesgo: Bajo 16.768, Medio 18.697, Alto 1.535.

Probar los filtros de región y nivel de riesgo; confirmar que los agregados se actualizan y que las tasas no se suman. Guardar capturas del informe, los filtros probados, los totales contrastados, la fecha de actualización y el responsable. Adjuntar el enlace accesible al dashboard cuando exista. Estos valores son controles de la versión actual del dataset y cambiarán si se reemplazan las salidas.

El supuesto informado para el cálculo financiero es Looker Studio estándar, cuenta existente y conector estándar de Google Sheets sin costo incremental de licencia. Los costos de horas de operación y cualquier infraestructura o servicio adicional deben estimarse aparte; no se consideran automáticamente cero.
