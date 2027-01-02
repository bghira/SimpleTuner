# Métricas locales de entrenamiento

SimpleTuner puede registrar métricas sin un servicio externo. Configura:

```json
{"report_to": "simpletuner"}
```

Usa valores separados por comas, como `report_to=simpletuner,wandb`, para activar el tracker local junto con uno externo. Funciona con todas las familias de modelos y, con DDP, solo escribe el proceso principal.

**Training Runs** también muestra el progreso que reportan los workers activos, incluso con `report_to: none`. Selecciona el trabajo para ver la pérdida, la tasa de aprendizaje o el rendimiento. El servidor conserva las muestras recientes con una resolución de cinco segundos cuando están disponibles y reduce la frecuencia de las muestras antiguas a medida que avanza el entrenamiento. Las muestras guardadas siguen disponibles al reiniciar el servidor. Los informes, los medios de validación y las distribuciones de timesteps se consultan desde la salida guardada del entorno.

## Combinar entornos

En **Environment → Model**, marca dos o más entornos guardados y pulsa **Merge**. Espera a que terminen los trabajos en cola y en ejecución. Elige el nombre que quieres conservar. Si incluyes `default`, se conserva ese nombre. Para cada diferencia se selecciona el valor del entorno modificado más recientemente, incluso **Not set**. Elige otro valor o usa **Edit**. Los ajustes idénticos no requieren revisión.

**Merge** guarda copias de las configuraciones originales en `environment-merges/` dentro del directorio de estado de la WebUI. Solo queda en la lista el entorno elegido. Los dataloaders conservan sus rutas. SimpleTuner combina los historiales locales en el `output_dir` elegido, copia los medios de validación indexados y regenera el informe. Las ejecuciones de tus workers aparecen bajo el entorno elegido y conservan los identificadores de trabajo.

Marca **Save each environment as a version** para ver el orden de creación. En **Version history**, cada entorno original aparece con su nombre y fecha de creación, del más reciente al más antiguo. Se incluye el entorno conservado antes de aplicar los ajustes de la fusión. Puedes comparar o restaurar cualquier versión. Conserva las copias locales de `environment-merges/` para poder acceder a ellas. Git y Git Mirror son opcionales. Los commits de Git existentes también aparecen en el historial.

Para reunir los checkpoints, selecciona un `output_dir` guardado y marca **Move outputs and checkpoints here**. De lo contrario, los demás archivos se quedan donde están. El traslado requiere directorios locales separados bajo la raíz de salida y en el mismo sistema de archivos. Los nombres duplicados reciben un sufijo. Las métricas y los medios de validación originales permanecen en su lugar.

## Archivos de salida

El directorio de salida contiene:

- `training_metrics.jsonl`: escalares por paso, en formato append-only.
- `training_metrics.json`: manifiesto atómico, estado y nombres de métricas.
- `validation_media.jsonl`: índice de imágenes, vídeo y audio de validación.
- `timestep_distribution.jsonl`: muestras de pasos de difusión agrupadas por paso global cuando se activa `log_timestep_distribution`.
- `training_report.html`: informe autónomo que abre sin servidor.

Una reanudación añade registros. Archiva el informe HTML junto con el directorio de salida porque usa rutas relativas para los medios.

Cuando un tracker no recopila telemetría del sistema de forma nativa, SimpleTuner registra métricas numéricas de CPU, memoria, disco, red y GPU para ese tracker. WandB se omite porque su cliente ya informa métricas del host.

## WebUI y API

Abre **Metrics** y **Training Runs** para elegir escalares por paso o minutos, ver la distribución de timesteps, revisar galerías de validación por paso y abrir el informe. En **System**, usa **Machine** para elegir el orquestador o un worker al que tengas acceso. Los workers actualizados envían lecturas de GPU y uso de CPU y RAM con sus heartbeats. El historial de GPU se mantiene por máquina. La página distingue las muestras antiguas de las que aún no se han recibido.

**Training timings** muestra la última duración real del paso, las tasas de pasos media y por ventana, la tasa de muestras y el tiempo restante estimado cuando están disponibles. La duración de los pasos, las tasas de pasos y el tiempo restante estimado excluyen el tiempo dedicado a generar muestras de validación y calcular la pérdida de validación. Cada valor indica el paso medido. Los trabajos locales usan el tracker de SimpleTuner. Los trabajos multinodo reciben las mediciones del rango 0, no de cada GPU. El panel usa la telemetría existente y no activa un perfilador.

Cuando la validación genera muestras en dos pasos de entrenamiento distintos, **Median validation interval** muestra la mediana del tiempo transcurrido entre rondas de muestreo consecutivas. Cada paso cuenta una sola vez, independientemente de la cantidad de prompts o resultados. El cálculo se reinicia al reanudar el entrenamiento.

En datasets remotos de Webshart con caché de shards de origen y una versión que admite estadísticas de descarga, abre **Dataset runtime** debajo de los tiempos. El rango 0 muestra los aciertos, fallos y expulsiones de caché de la sesión, el tiempo de llenado por motivo y los shards recientes con sus descargas totales. **carry over** identifica solicitudes del planificador de grupos por relación de aspecto. Un fallo de caché puede resolverse con una lectura de rango sin descargar todo el shard.

Para Prometheus, activa la categoría **Workers** en **Metrics → System**. `/api/metrics/prometheus` exporta las últimas muestras de hardware visibles y de entrenamiento activo. Las métricas usan `worker_id`, con `gpu_index` para dispositivos y `job_id` para entrenamiento. Las métricas de tiempo indican cuándo llegó la última muestra. Las lecturas de hardware antiguas se omiten.

```text
GET /api/metrics/training/runs
GET /api/metrics/training/jobs/{job_id}
GET /api/metrics/training/runs/{environment}?max_points=2000&metric=train_loss
GET /api/metrics/training/runs/{environment}/media/{path}
GET /api/metrics/training/runs/{environment}/report
```

Los endpoints de ejecuciones locales solo resuelven directorios de entornos configurados. Para ahorrar espacio usa `validation_image_format=webp` y `validation_image_quality=90`; PNG sigue siendo el valor predeterminado.

Configura `validation_image_format=jxl` para guardar en JPEG XL. Instala el extra `simpletuner[jxl]` y abre la galería o el informe en un navegador compatible con `image/jxl`.
