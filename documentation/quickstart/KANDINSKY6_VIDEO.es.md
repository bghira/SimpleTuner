# Inicio rápido de Kandinsky 6 Video

Usa `kandinsky6_video` para Kandinsky 6 Pro. Es una familia de modelos distinta de Kandinsky 5 Video. El ejemplo siguiente usa el checkpoint [Kandinsky 6.0 Pro Distill 5s INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-INT8-ConvRot) de Kandinsky Lab para entrenar un adaptador PEFT LoRA.

Elige `pro-distill-5s-int8-convrot` con `model_type: lora`, `lora_type: standard`, `mixed_precision: bf16` y `base_model_precision: no_change`. SimpleTuner instala SDNQ como dependencia. El cargador lee directamente los tensores INT8 y las escalas por fila, sin descargar el transformer BF16 ni volver a cuantizar los pesos. Solo el transformer INT8 ocupa unos 35 GB en disco, sin contar los codificadores de texto, el VAE ni la memoria de entrenamiento.

[La configuración de ejemplo](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/kandinsky6_video/pro-distill-5s-int8-convrot/default/peft-lora) usa lotes de tamaño 1, checkpoints de gradiente y vídeos con descripciones. Adapta la fuente de datos a tus clips. Usa dimensiones divisibles por 16, un recuento de fotogramas `4n+1` y cachés nuevos de latentes y texto. Empieza con clips cortos para comprobar el consumo de memoria y la calidad de la validación.

La pérdida supervisa la velocidad al comienzo de cada segmento PiFlow. La validación sigue integrando toda la cuadrícula de la política mediante el planificador PiFlow del checkpoint, con un valor de guidance de `1.0`. Empieza con 10 pasos y compara con las muestras del modelo base antes de un entrenamiento largo. Es un ajuste supervisado con LoRA, no una repetición de la destilación original.

## Elegir una variante

| Variante | Entrenamiento | Validación |
| --- | --- | --- |
| `pro-distill-5s-int8-convrot` (predeterminada) | PEFT LoRA estándar | PiFlow, guía 1.0 |
| `pro-distill-5s` | PEFT LoRA estándar o ajuste fino completo | PiFlow, guía 1.0 |
| `pro-5s-int8-convrot` | PEFT LoRA estándar | Flow matching con guía sin clasificador |
| `pro-5s` | PEFT LoRA estándar o ajuste fino completo | Flow matching con guía sin clasificador |

Las variantes Pro sin destilar ejecutan pasadas con prompts positivos y negativos cuando la guía de validación supera 1. También admiten AnyFlow y TwinFlow para entrenar vídeo, al margen de la receta original de PiFlow. Usa el muestreador correspondiente al validar una ejecución de destilación.

## Condicionamiento y opciones de entrenamiento

- **De imagen a vídeo.** Configura `video.is_i2v: true` en el conjunto de vídeos para extraer automáticamente el primer fotograma. Para condicionar con el primero y el último, enlaza dos conjuntos `reference_strict` en ese orden. La parte del nombre sin extensión debe coincidir con la del vídeo. La validación por conjunto de datos usa las referencias emparejadas. Sin referencias, el modelo genera solo a partir de texto.
- **Audio y vídeo.** Configura `audio.auto_split: true` en el conjunto de vídeos para entrenar también con su banda sonora. Kandinsky 6 usa audio mono a 44,1 kHz. La validación genera el audio y lo incorpora al vídeo. Sin audio emparejado, la receta de vídeo no cambia y la validación es silenciosa. Se trata de generación conjunta, no de vídeo condicionado por audio. Recorta juntos los vídeos fuente y sus pistas de audio a la duración de entrenamiento y usa la frecuencia de fotogramas configurada.
- **Regularización y memoria.** Se admiten TREAD, LayerSync, CREPA, la selección de candidatos de ruido de XM, DiffusionBlocks, los controles de gradient checkpointing y el intercambio de bloques de Musubi. Usa `assistant_lora_path` para añadir un adaptador PEFT LoRA compatible y congelado durante el entrenamiento. No se incluye ningún adaptador auxiliar.
- **Descarga de activaciones.** Configura `gradient_checkpointing_offload_attention: true` para mover a la CPU los tensores de atención guardados en CUDA. Con `gradient_checkpointing: true`, elige `torch-ffn` para recalcular solo las capas feed-forward, o `unsloth-ffn` para descargar también las entradas de sus checkpoints. `unsloth` aplica el checkpointing a bloques completos y descarga sus entradas. Ambos backends Unsloth requieren CUDA.
- **Self-Flow.** Activa CREPA con `crepa_feature_source: self_flow`, `use_ema: true` y `crepa_teacher_block_index`. El vídeo usa tiempos de ruido por parche y el audio emparejado mantiene un paso temporal por clip.
- **Guía interna y sliders.** Activa `internal_guidance_enabled` y usa `validation_internal_guidance_scale` para guiar el vídeo durante la validación. Para un LoRA slider, configura `slider_lora_target: true` y valores `slider_strength` con signo en los conjuntos de datos. El slider no modifica la intensidad del adaptador auxiliar congelado.
- **MixFlow y muestreo programado.** Activa `mixflow_enabled` para compartir la interpolación de ruido entre audio y vídeo o define `scheduled_sampling_max_step_offset` para entrenar con trayectorias cortas del estudiante. En Pro Distill, la trayectoria usa la velocidad de origen y la validación sigue usando la cuadrícula de PiFlow.
- **Combinaciones.** MixFlow y el muestreo programado no se pueden combinar entre sí ni con CREPA Self-Flow. AnyFlow y TwinFlow no se pueden combinar con TREAD ni con audio emparejado. INT8 ConvRot solo admite LoRA. No se admite LyCORIS ni el ajuste fino de los codificadores de texto.
