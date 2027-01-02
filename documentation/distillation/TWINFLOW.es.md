# Entrenamiento TwinFlow (RCGM) de pocos pasos

TwinFlow es una receta ligera y autónoma de pocos pasos basada en **recursive consistency gradient matching (RCGM)**. **No forma parte de las opciones principales de `distillation_method`**—se activa directamente con flags `twinflow_*`. El loader deja `twinflow_enabled` en `false` por defecto en configs obtenidas del hub para que las configs transformer vanilla queden intactas.

TwinFlow en SimpleTuner:
* Usa un modelo compatible de flow matching. En SimpleTuner 5.2.0, el puente Diff2Flow y la rama adversaria son internos y no se pueden activar desde la configuración del entrenador.
* Teacher EMA por defecto; captura/restauración de RNG **siempre activada** alrededor de pases teacher/CFG para reflejar la ejecución TwinFlow de referencia.
* Embeddings de signo opcionales para semántica de tiempo negativo están cableados en transformers pero solo se usan cuando `twinflow_enabled` es true; las configs HF sin flag evitan cambios de comportamiento.
* HDiT+ aprende la velocidad media de cada intervalo con RCGM y registra el error de velocidad instantánea en `twinflow_realvel`. Los demás modelos también optimizan la pérdida de velocidad real.
* El logging en W&B puede emitir un scatter experimental de trayectoria TwinFlow (teoría no verificada) para depuración.

---

## Configuración rápida (modelo flow-matching)

Añade los bits de TwinFlow a tu configuración habitual (deja `distillation_method` sin definir/nulo):

```json
{
  "model_family": "sd3",
  "model_type": "lora",
  "pretrained_model_name_or_path": "stabilityai/stable-diffusion-3.5-large",
  "output_dir": "output/sd3-twinflow",

  "distillation_method": null,
  "use_ema": true,

  "twinflow_enabled": true,
  "twinflow_target_step_count": 2,

  "learning_rate": 1e-4,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 4,
  "mixed_precision": "bf16",
  "validation_guidance": 0.0,
  "validation_num_inference_steps": 2
}
```

---

## Qué esperar (datos del paper)

De arXiv:2512.05150 (texto del PDF):
* Los benchmarks de inferencia se midieron en una **sola A100 (BF16)** con throughput (batch=10) y latencia (batch=1) a 1024×1024. No se incluyen números exactos en el texto, solo el hardware.
* Una **comparación de memoria GPU** (1024×1024) para Qwen-Image-20B (LoRA) y SANA-1.6B muestra que TwinFlow entra donde DMD2 / SANA-Sprint pueden hacer OOM.
* Las configs de entrenamiento (Tabla 6) listan **batch sizes 128/64/32/24** y **pasos de entrenamiento 30k–60k (o 7k–10k en ejecuciones más cortas)**; LR constante, decay de EMA a menudo 0.99.
* El PDF **no** reporta totales de GPU, layouts de nodo o tiempo de pared.

Trata esto como expectativas orientativas, no garantías. Para hardware/runtime exacto necesitarías confirmación del autor.

---

## Opciones clave

* Usa `twinflow_enabled=true` para activar RCGM. Deja `distillation_method` sin configurar y desactiva el muestreo programado.
* `twinflow_target_step_count` fija los pasos de validación (normalmente 1–4). El entrenamiento usa intervalos variados. La validación usa guidance `0.0`.
* Configura `use_ema: true` para que TwinFlow use los pesos EMA como modelo maestro.
* Captura/restauración de RNG: Siempre habilitado para reflejar la implementación TwinFlow de referencia en pases teacher/CFG consistentes. No hay opción para desactivarlo.
* Embeddings de signo: Cuando `twinflow_enabled` es true, los modelos pasan `twinflow_time_sign` a transformers que soportan `timestep_sign`; de lo contrario no se usa embedding extra.

---

## Flujo de entrenamiento y validación

1. Entrena como en una ejecución normal de flow matching. Activa `use_ema` y mantén desactivados el muestreo programado y la destilación.
2. La validación sustituye automáticamente el **scheduler TwinFlow/UCGM** y usa `twinflow_target_step_count` pasos con `guidance_scale=0.0`. En la validación de HDiT+ con uno o dos pasos, el modelo predice la imagen limpia y añade ruido para el siguiente paso. Con tres o más pasos predice directamente el siguiente punto. Usa `stochast_ratio=0.0` en el `TwinFlowScheduler` del pipeline exportado para reproducir este modo determinista.
3. Para pipelines exportados, adjunta el scheduler manualmente:

```python
from simpletuner.helpers.training.custom_schedule import TwinFlowScheduler

pipe = ...  # your loaded diffusers pipeline
pipe.scheduler = TwinFlowScheduler(num_train_timesteps=1000, prediction_type="flow_matching", shift=1.0)
pipe.scheduler.set_timesteps(num_inference_steps=2, device=pipe.device)
result = pipe(prompt="A cinematic portrait, 35mm", guidance_scale=0.0, num_inference_steps=2).images
```

---

## Logging

* Cuando `report_to=wandb` y `twinflow_enabled=true`, el trainer puede registrar un scatter experimental de trayectoria TwinFlow (σ vs tt vs sign). El gráfico es solo para depuración y se etiqueta en la UI como “experimental/theory unverified”.

---

## Solución de problemas

* Si el modelo da malos resultados en un paso, prueba un `twinflow_target_step_count` entre 2 y 4 y usa guidance `0.0`.
* HDiT+ usa tiempos positivos y no requiere `timestep_sign`. Inicia el entrenamiento completo con los pesos del transformer. La nueva representación del tiempo de destino produce ceros al inicio. Los estados del optimizador y de la EMA guardados sin ella tienen otra estructura de parámetros.
