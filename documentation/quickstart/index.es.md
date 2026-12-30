# Guías de modelos

[Ejemplos de entrenamiento](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.es.md) — Los ejemplos se organizan como `model_family/model_flavour/vram/recipe`. Elige la familia, su variante y un nivel de memoria como `24g`, `48g` u `80g`. El nivel de VRAM `default` no especifica una capacidad; la variante `default` utiliza el valor predeterminado del modelo. Un nivel como `8x80g` requiere ocho GPU de 80 GB cada una.

En el creador de entornos y el asistente de configuración de la WebUI, selecciona primero la familia. El selector solo muestra recetas de esa familia. Cambiarla borra la selección anterior.


Guías paso a paso para entrenar cada arquitectura de modelo compatible.

## Modelos de lenguaje

- **[Qwen4-35B-A3B](QWEN4.es.md)** — Entrena una LoRA, evalúa texto reservado y ejecuta inferencia con el adaptador PEFT exportado · [Ajusta el rendimiento](QWEN4.es.md#performance-tuning) · [8K en H100 y H200](QWEN4.es.md#checkpointing-8k)

## Modelos de decisión

- **[Clef-2](CLEF2.es.md)** — Entrena la cabeza de decisión conjunta o adaptadores de Qwen4 y evalúa los registros reservados.

## Modelos de imagen

### Flow Matching

| Modelo | Parámetros | Licencia | Permite uso comercial | Guía |
| ------- | ------------ | --- | :---: | ------- |
| **MiniMax H3 Image** | 33.1B | [MiniMax H3 Image Community](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) | [License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) | [H3 Image](MINIMAX_H3.md) |
| **Flux.1** | 12B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Aplican condiciones<sup>3</sup> | [Guía de Flux.1](FLUX.md) |
| **Flux.2** | 32B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Aplican condiciones<sup>4</sup> | [Guía de Flux.2](FLUX2.md) |
| **FLUX.3 Image Klein** | 5.6B | [FLUX [Kom]munity](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE) | Aplican condiciones | [FLUX.3 Image Klein](FLUX3_IMAGE.es.md) |
| **HDiT+** | 141M (`256px`) | Consulta Hugging Face | Consulta la ficha | [HDiT+](HDIT_PLUS.es.md) |
| **MOSS-Image** | 5B | [Apache-2.0](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/LICENSE) | Sí | [MOSS-Image](MOSS_IMAGE.es.md) |
| **Flux Kontext** | 12B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) | No<sup>5</sup> | [Guía de Kontext](FLUX_KONTEXT.md) |
| **Chroma** | 8.9B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Chroma](CHROMA.md) |
| **Stable Diffusion 3** | 2-8B | [Stability AI Community](https://stability.ai/license) | Aplican condiciones<sup>2</sup> | [Guía de SD3](SD3.md) |
| **Auraflow** | 6.8B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) / [Pony License](https://huggingface.co/purplesmartai/pony-v7-base/blob/main/LICENSE) | Aplican condiciones<sup>8</sup> | [Guía de Auraflow](AURAFLOW.md) |
| **Sana** | 0.6-4.8B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Sana](SANA.md) |
| **Lumina2** | 2B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Lumina2](LUMINA2.md) |
| **HiDream** | 17B MoE | [MIT](https://opensource.org/license/mit) | Sí | [Guía de HiDream](HIDREAM.md) |
| **Z-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Z-Image](ZIMAGE.md) |
| **Krea2** | - | [Krea 2 Community](https://www.krea.ai/krea-2-licensing) | Sí<sup>6</sup> | [Guía de Krea2](KREA2.es.md) |
| **Mage-Flow** | 4B | [MIT](https://opensource.org/license/mit) | Sí | [Guía de Mage-Flow](MAGEFLOW.es.md) |
| **Boogu-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Boogu-Image](BOOGU_IMAGE.es.md) |
| **zlab i1** | 3B | [MIT](https://opensource.org/license/mit) | Sí | [Guía de zlab i1](ZLAB_i1.es.md) |
| **Solstice** | 62M | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Solstice](SOLSTICE.es.md) |
| **Ideogram 4.6** | 9B | [Ideogram 4.6 Non-Commercial](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) | No<sup>5</sup> | [Ideogram 4.6 Dev](IDEOGRAM4.es.md) |
| **Ideogram 4.0** | 9B | [Ideogram 4 Non-Commercial](https://huggingface.co/ideogram-ai/ideogram-4-nf4/blob/main/LICENSE.md) | No<sup>5</sup> | [Guía de Ideogram 4.0](IDEOGRAM4.es.md#ideogram-40) |
| **ERNIE-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de ERNIE](ERNIE.md) |

### DiT / Transformer

| Modelo | Parámetros | Licencia | Permite uso comercial | Guía |
| ------- | ------------ | --- | :---: | ------- |
| **PixArt Sigma** | 0.6-0.9B | [OpenRAIL++](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) | Aplican condiciones<sup>1</sup> | [Guía de Sigma](SIGMA.md) |
| **Cosmos2** | 2-14B | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | Sí<sup>9</sup> | [Guía de Cosmos2](COSMOS2IMAGE.md) |
| **Cosmos3** | 4-65B | [OpenMDW 1.1](https://github.com/OpenMDW/openmdw/blob/main/1.1/LICENSE.OpenMDW-1.1) | Sí | [Guía de Cosmos3](COSMOS3.es.md) |
| **OmniGen** | 3.8B | [MIT](https://opensource.org/license/mit) | Sí | [Guía de OmniGen](OMNIGEN.md) |
| **Qwen Image 2.1 / Qwen Image** | 7B / 20B | [Qwen Research](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) (2.1) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (anteriores) | 2.1: no comercial; anteriores: sí | [2.1](QWEN_IMAGE_2-1.es.md) · [v1.0 / v2.0](QWEN_IMAGE.es.md) |
| **LongCat Image** | 6B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de LongCat](LONGCAT_IMAGE.md) |
| **Kandinsky 5** | - | [MIT](https://opensource.org/license/mit) | Sí | [Guía de Kandinsky](KANDINSKY5_IMAGE.md) |

### U-Net

| Modelo | Parámetros | Licencia | Permite uso comercial | Guía |
| ------- | ------------ | --- | :---: | ------- |
| **Stable Diffusion XL** | 3.5B | [OpenRAIL++](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) | Aplican condiciones<sup>1</sup> | [Guía de SDXL](SDXL.md) |
| **Kolors** | 5B | [Kwai Kolors License](https://huggingface.co/terminusresearch/kwai-kolors-1.0/blob/main/MODEL_LICENSE) | Abandonware<sup>7</sup> | [Guía de Kolors](KOLORS.md) |
| **Stable Cascade** | - | [Stable Cascade NC Community](https://huggingface.co/stabilityai/stable-cascade/blob/main/LICENSE) | Abandonware<sup>7</sup> | [Guía de Cascade](STABLE_CASCADE_C.md) |

### Edición de imágenes

| Modelo | Licencia | Permite uso comercial | Guía |
| ------- | --- | :---: | ------- |
| **Qwen Edit** | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Qwen Edit](QWEN_EDIT.md) |
| **LongCat Edit** | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de LongCat Edit](LONGCAT_EDIT.md) |

## Modelos de video

| Modelo | Parámetros | Licencia | Permite uso comercial | Guía |
| ------- | ------------ | --- | :---: | ------- |
| **Wan Video** | 1.3-14B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Wan](WAN.es.md) · [Wan 2.2 S2V](WAN_S2V.es.md) |
| **InfiniteTalk** | 14B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de InfiniteTalk](INFINITETALK.es.md) |
| **LTX Video** | 5B | [LTX Video OpenRAIL-M](https://huggingface.co/Lightricks/LTX-Video-0.9.5/blob/main/ltx-video-2b-v0.9.5.license.txt) | Aplican condiciones<sup>10</sup> | [Guía de LTX](LTXVIDEO.md) |
| **LTX Video 2** | 19B | [LTX-2 Community](https://ltx.io/model/license) | Aplican condiciones<sup>10</sup> | [Guía de LTX Video 2](LTXVIDEO2.md) |
| **Cosmos3** | 4-65B | [OpenMDW 1.1](https://github.com/OpenMDW/openmdw/blob/main/1.1/LICENSE.OpenMDW-1.1) | Sí | [Guía de Cosmos3](COSMOS3.es.md) |
| **Hunyuan Video** | 8.3B | [Tencent Hunyuan Community](https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE) | Aplican condiciones<sup>11</sup> | [Guía de Hunyuan](HUNYUANVIDEO.md) |
| **MiniMax H3** | 33B | [MiniMax H3 Community](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) | Aplican condiciones<sup>12</sup> | [Guía de MiniMax H3](MINIMAX_H3.es.md) |
| **Sana Video** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sí | [Guía de Sana Video](SANAVIDEO.md) |
| **Kandinsky 5 Video** | - | [MIT](https://opensource.org/license/mit) | Sí | [Guía de Kandinsky Video](KANDINSKY5_VIDEO.md) |
| **LongCat Video** | - | [MIT](https://opensource.org/license/mit) | Sí | [Guía de LongCat Video](LONGCAT_VIDEO.md) |
| **LongCat Video Edit** | - | [MIT](https://opensource.org/license/mit) | Sí | [Guía de LongCat Video Edit](LONGCAT_VIDEO_EDIT.md) |

**Notas de licencia:** El estado de uso comercial cubre pesos del modelo, checkpoints derivados, fine-tunes y uso del modelo alojado. Los derechos sobre salidas generadas pueden diferir; lee el texto de licencia enlazado antes de un despliegue comercial.

<sup>1</sup> Las licencias estilo OpenRAIL suelen permitir uso comercial con restricciones de uso que siguen aplicando al modelo y sus derivados.

<sup>2</sup> La Stability AI Community License está disponible para usuarios que califican por debajo del umbral de ingresos; el uso comercial mayor requiere términos empresariales de Stability.

<sup>3</sup> Flux.1 varía por flavour: Schnell y LibreFlux son Apache-2.0, mientras que Dev, Krea y Kontext usan términos no comerciales de BFL; revisa los metadatos upstream de FluxBooru antes de uso comercial.

<sup>4</sup> Flux.2 varía por flavour: Klein 4B es Apache-2.0, mientras que Dev y Klein 9B usan términos no comerciales de BFL.

<sup>5</sup> Los términos públicos no comerciales no permiten uso comercial de pesos, checkpoints derivados o servicios alojados del modelo sin una licencia separada.

<sup>6</sup> La Krea 2 Community License permite uso comercial bajo su límite de ingresos (menos de $1M anuales) y sus requisitos de seguridad/filtrado; de lo contrario se requiere una licencia empresarial.

<sup>7</sup> Abandonware significa que el proveedor original dejó el modelo atrás y no hay una vía fiable para pedir permiso; cada usuario debe decidir si acepta ese riesgo.

<sup>8</sup> AuraFlow admite flavours upstream Apache-2.0 y un flavour Pony con una licencia personalizada separada; revisa el flavour seleccionado.

<sup>9</sup> La NVIDIA Open Model License permite uso comercial, pero incluye términos de acuerdo, uso aceptable y control de exportación.

<sup>10</sup> LTX Video 0.9.5 usa OpenRAIL-M; LTX Video 2 usa términos comunitarios de LTX con un umbral de ingresos para uso comercial.

<sup>11</sup> La Tencent Hunyuan Community License incluye exclusiones territoriales y un umbral comercial para servicios muy grandes.

<sup>12</sup> La MiniMax H3 Community License excluye a Estados Unidos, la Unión Europea, Reino Unido y Corea del Sur del territorio aplicable estándar; esos territorios requieren autorización separada.


## Modelos de audio

| Modelo | Tamaño / Versión | Guía |
|-------|-------------------|-------|
| **ACE-Step** | 3.5B / 1.5 | [Guía de ACE-Step](ACE_STEP.md) |
| **HeartMuLa** | 3B | [Guía de HeartMuLa](HEARTMULA.md) |

## Elegir un modelo

**Para principiantes:**

- Empieza con **Flux.1** para generación de imágenes de alta calidad
- Usa entrenamiento **LoRA** para reducir requisitos de memoria

**Para producción:**

- **SD3** o **SDXL** para compatibilidad amplia
- **Flux.2** para máxima calidad (requiere más VRAM)

**Para video:**

- **Wan Video** para el mejor equilibrio calidad/recursos
- **Hunyuan Video** para I2V con super-resolución

**Para casos de uso específicos:**

- **Flux Kontext** para edición/condicionamiento de imágenes
- **ACE-Step** para entrenamiento LoRA de texto a música (v1 y v1.5)
- **HeartMuLa** para texto-a-audio autoregresivo

Qwen Image 2.1: la [guía dedicada](QWEN_IMAGE_2-1.es.md) cubre presets con asistente y REPA, datos multiescala, auto shift y VAE corregido. Las [recetas para crear asistentes](QWEN_IMAGE_2-1.es.md#assistant-lora) son experimentos independientes.
