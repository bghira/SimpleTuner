# Inicio rápido de HDiT+

HDiT+ es una implementación de investigación de código abierto para generar imágenes en el espacio de píxeles a partir de texto. Parte del **Hourglass Diffusion Transformer** de Katherine Crowson, Stefan Andreas Baumann, Alex Birch, Tanishq Mathew Abraham, Daniel Z. Kaplan y Enrico Shippole. Su arquitectura usa atención de vecindad para el detalle fino, fusiona tokens para aplicar atención global a menor resolución y recupera el detalle con un decodificador y una conexión de salto. El trabajo original estudió ImageNet condicionado por clase y FFHQ incondicional. [Artículo de HDiT](https://proceedings.mlr.press/v235/crowson24a.html) · [Implementación original](https://github.com/crowsonkb/k-diffusion)

El objetivo era ofrecer un modo abierto de entrenar desde cero un generador por texto con un presupuesto de investigación. Tras los ensayos a baja resolución, el entrenamiento principal pasó de 256 a 512 px y se amplió a 32 H200 en cuatro hosts. En un host con 8 L40S se estudió la edición con imágenes de referencia. La arquitectura de reloj de arena, la compilación regional y la caché local de Webshart ayudan a controlar el coste. [Checkpoint de texto a imagen](https://huggingface.co/SimpleTuner/hdit-plus-512px) · [Checkpoint de edición](https://huggingface.co/SimpleTuner/hdit-plus-512px-edit)

## Modelo y entrenamiento

- **Flow matching en RGB.** El modelo predice RGB limpio a partir de parches con ruido. Durante el entrenamiento, SimpleTuner convierte la predicción en velocidad para calcular la pérdida de flow matching. El muestreador Euler de Skrample usa directamente la predicción RGB limpia con guiado y los niveles de ruido desplazados. Las etapas finas usan parches de 4×4 y atención de vecindad. La fusión de 2×2 reduce a un cuarto los tokens de la etapa central. Usa dimensiones divisibles por 8.
- **Dos codificadores de texto congelados.** SigLIP 2 So400m Long y UMT5 Base aportan hasta 256 y 512 tokens. Las variantes actuales proyectan por separado las activaciones de la penúltima capa, concatenan los tokens enmascarados y aplican atención cruzada en todos los bloques. En captions JSON, SigLIP recibe `high_level_description` y UMT5 un objeto JSON que cabe en 512 tokens. Durante el entrenamiento se puede omitir una rama. La variante `256px` usa dropout del caption completo para CFG. [SigLIP Long](https://huggingface.co/fancyfeast/so400m-long) · [UMT5 Base](https://huggingface.co/google/umt5-base)
- **Bucles en la etapa central.** `hdit_coarse_loops: 2` ejecuta dos veces los mismos pesos. El decodificador compartido permite supervisar cada pasada durante el entrenamiento. El muestreo decodifica la última. Los bucles añaden cómputo y conservan el número de parámetros. [Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)
- **Atención al texto en H100 SXM.** En lotes BF16 compatibles de 32 imágenes por GPU con 768 posiciones de texto, `kohaku-fa-auto` agrupa los tokens visibles y omite los bloques completamente enmascarados. Un modelo profesor con dos iteraciones y 16 bloques en la etapa central puede reutilizar las claves y los valores del texto durante una misma pasada sin gradientes. Esto requiere 2,25 GiB adicionales de memoria de GPU. El modelo estudiante vuelve a calcular estas proyecciones en cada iteración.
- **iREPA.** Una proyección alinea espacialmente un bloque central con las características que DINOv2 congelado extrae del RGB limpio. [Artículo de iREPA](https://arxiv.org/abs/2512.10794) · [Guía](../experimental/IREPA.md)
- **Explorative Modeling (XM).** Los ensayos de edición usaron dos ruidos por imagen para un mismo timestep. Se selecciona el candidato de menor pérdida y se reutiliza esa selección para las pérdidas intermedias. El muestreo Euler se mantiene. [Artículo de XM](https://arxiv.org/abs/2607.27372) · [Guía](../experimental/EXPLORATION_MODELING.md)
- **Optimización y edición.** Se usan inicialización µP, AdamW BF16 compensado, EMA y compilación regional. La variante de edición añade una proyección inicialmente nula para una referencia RGB alineada. `128px-edit-dca` también mezcla actualizaciones recientes de capas en la atención de imagen. [DeepCrossAttention](https://arxiv.org/abs/2502.06785)

## Expertos de eliminación de ruido

El checkpoint MoE de 512px asigna cada imagen a uno de diez modelos HDiT+ completos. El enrutador parte de los nueve niveles de ruido de `expert_sigma_boundaries` y utiliza los embeddings de SigLIP y UMT5 con sus máscaras para elegir la banda actual o una adyacente. Durante el entrenamiento, un experto vecino también procesa la misma imagen ruidosa en el 5% de los ejemplos. Los errores de reconstrucción supervisan el enrutador. Las dos evaluaciones de CFG usan el experto elegido con el prompt positivo.

Este checkpoint fija `near_clean_probability` en 0.1. Con el muestreador de flujo predeterminado, el 10% de las muestras se extrae uniformemente del intervalo por debajo del primer límite (σ = 0.25). El siguiente ejemplo carga los pesos directos o EMA.

```python
import torch
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel

repo = "SimpleTuner/hdit-plus-512px-moe-10e"
denoiser = HDiTPlusTransformer2DModel.from_pretrained(repo, subfolder="transformer_ema", torch_dtype=torch.bfloat16)
```

**Inferencia en Apple silicon.** Usa `denoiser.eval().to("mps")`, mueve los tensores de entrada a `"mps"` y llama al modelo dentro de `torch.inference_mode()` o `torch.no_grad()`. HDiT+ usa Metal para la atención local y fusiona operaciones adicionales con tensores FP32 de dimensiones compatibles. El entrenamiento sigue requiriendo CUDA y KohakuFA-CuTe.

## Iniciar un entrenamiento completo

Usa una versión de SimpleTuner con HDiT+, un entorno CUDA compatible con la atención de vecindad KohakuFA-CuTe y Webshart 0.9.10 o posterior en cada worker. El ejemplo inicializa el denoiser desde cero y descarga los codificadores y DINOv2. Entrena la arquitectura `256px` a un área objetivo de 512 px. Ajusta `train_batch_size` y el número de procesos según el hardware. [Instalación](../INSTALL.md) · [Entrenamiento distribuido](../DISTRIBUTED.es.md#webshart-cache-and-startup)

```bash
python -m pip install "webshart[hub]>=0.9.10"
simpletuner train example=hdit_plus/256px/default/public-webshart-full
```

Para editar primero `config.json` y `multidatabackend.json`, ejecuta `simpletuner examples copy hdit_plus/256px/default/public-webshart-full --dest config`. Para un trabajo gestionado, registra los workers y selecciona el ejemplo en el orquestador. [API de entrenamiento](../api/TUTORIAL.md)

El ejemplo usa muestreo secuencial por shard y codifica texto en línea. Con un límite de pasos, los datasets compatibles preparan metadatos por ventanas. Activa dos bucles, iREPA y EMA. Valida cada 1.000 pasos y guarda cada 10.000. Para probar XM, configura `xm_enabled: true`, `xm_training_target: "noise"` y `xm_candidate_count: 2`, y ajusta el lote al coste adicional. Reserva 576 GiB de caché de shards por host y ajusta ese límite según tus shards. Solo LAION Aesthetics usa recorte cuadrado centrado.

Con `dataloader_prefetch` activado, HDiT+ prepara los píxeles RGB sin recorte en un hilo de CPU mientras el acelerador codifica los textos. Esto se aplica a conjuntos de imágenes que codifican los textos en cada lote y no usan imágenes de condicionamiento.

## Checkpoints para pixel art

Usa un checkpoint de texto a imagen entrenado con un entero positivo `pixel_size` en la configuración del transformer. Un valor de 4 representa celdas de 4×4 píxeles RGB. Incluye `pixel_size` en los metadatos de cada imagen. Si falta, el cargador puede inferirlo de una cuadrícula clara. Usa recortes a escala original o imágenes del tamaño de destino. Ambas dimensiones deben ser divisibles por 8 y por el tamaño de celda. Este modo excluye las referencias RGB.

El entrenamiento penaliza las variaciones de color dentro de cada celda y conserva la predicción original. Usa `"pipeline_options": {"pixel_size": 4}` en un prompt de validación para cambiar el valor predeterminado. El pipeline promedia cada celda al final del muestreo. Añade `"enforce_pixel_grid": false` en `pipeline_options` para ver el resultado sin promediar.

## Datasets

Las imágenes y los índices Webshart del ejemplo son públicos en Hugging Face. Consulta las condiciones de cada fuente.

| Dataset | Fuente de imágenes | Índice Webshart |
| --- | --- | --- |
| Midjourney V6 Recap | [Photoroom/midjourney-v6-recap](https://huggingface.co/datasets/Photoroom/midjourney-v6-recap) | [webshart/midjourney-v6-recap-metadata](https://huggingface.co/datasets/webshart/midjourney-v6-recap-metadata) |
| DALL·E 3 High Quality Captions | [ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions](https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions) | [webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata](https://huggingface.co/datasets/webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata) |
| CC12M structured captions | [laion/conceptual-captions-12m-webdataset](https://huggingface.co/datasets/laion/conceptual-captions-12m-webdataset) | [webshart/cc12m-structured-captions](https://huggingface.co/datasets/webshart/cc12m-structured-captions) |
| e621 2024 WebP | [NebulaeWis/e621-2024-webp-4Mpixel](https://huggingface.co/datasets/NebulaeWis/e621-2024-webp-4Mpixel) | [webshart/e621-2024-webp-4Mpixel-webshart-indices](https://huggingface.co/datasets/webshart/e621-2024-webp-4Mpixel-webshart-indices) |
| Terminus Photo Aesthetics | [webshart/terminusresearch-photo-aesthetics](https://huggingface.co/datasets/webshart/terminusresearch-photo-aesthetics) | Imágenes y metadatos |
| Terminus Photo Anatomy | [webshart/terminusresearch-photo-anatomy](https://huggingface.co/datasets/webshart/terminusresearch-photo-anatomy) | Imágenes y metadatos |
| LAION Aesthetics 512 | [limingcv/LAION_Aesthetics_512](https://huggingface.co/datasets/limingcv/LAION_Aesthetics_512) | [webshart/LAION_Aesthetics_512-metadata](https://huggingface.co/datasets/webshart/LAION_Aesthetics_512-metadata) |

El ensayo H200 también usó una captura de imágenes de [DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) recaptionado en S3 privado. El ejemplo público requiere shards de imágenes descargables y excluye DataComp. La edición usó pares de [ScaleEdit-12M](https://huggingface.co/datasets/InternVL-U/ScaleEdit-12M) con [metadatos](https://huggingface.co/datasets/webshart/ScaleEdit-12M-metadata), [MultiGen depth](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth), [DW Pose](https://huggingface.co/datasets/dimitribarbot/dw_pose_controlnet), [OpenPose](https://huggingface.co/datasets/raulc0399/open_pose_controlnet) y una conversión local de [Danbooru OpenPose](https://huggingface.co/datasets/heziiiii/danbooru_openpose). Esos datasets requieren una variante de edición y pares alineados.
