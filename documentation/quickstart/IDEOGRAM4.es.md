# Inicio rápido de Ideogram 4.6 Dev

Ideogram 4.6 Dev es el modelo predeterminado de `model_family=ideogram`. Si primero quieres comprobar que el modelo carga, prueba la LoRA de texto a imagen incluida. Si quieres aprender una edición, ve directamente al ejemplo de datos emparejados. El checkpoint es el mismo, pero cambian los textos y las entradas de validación.

## 1. Elegir un checkpoint

| Variante | Pesos publicados | Configuraciones LoRA incluidas |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | Copia la configuración inicial y cambia la variante |

Sigue la [guía de instalación](../INSTALL.es.md) para tu dispositivo. Solicita acceso al repositorio de Hugging Face de la variante elegida y ejecuta `hf auth login` en la máquina que descargará los pesos.

- Mantén `base_model_precision=no_change` y `mixed_precision=bf16`. No hace falta volver a cuantizar los pesos FP8 o NF4 publicados.
- Solo los pesos BF16 del transformer ocupan unos 18 GiB. También hace falta memoria para las activaciones, el codificador de texto, el VAE, el adaptador asistente y la validación. Empieza con lote 1 y gradient checkpointing. Los perfiles de VRAM son puntos de partida, no mínimos medidos.
- Si tienes poca VRAM en CUDA, prueba primero FP8 nativo y luego NF4. El cargador NF4 de SimpleTuner necesita CUDA y bitsandbytes. En Apple Silicon, empieza con BF16. En MPS los pesos FP8 se descuantizan y no ofrecen el mismo ahorro que en CUDA.
- Cada referencia alarga la secuencia. Empieza con una referencia y una resolución de 1024. Deja espacio en disco para las cachés del VAE y del texto.

## 2. Empezar con una configuración LoRA que funcione

**Interfaz web.** Ejecuta `simpletuner server`, abre `http://localhost:8001` y crea un entorno a partir del ejemplo PEFT LoRA de Ideogram 4.6. Elige la variante adecuada para tu dispositivo. Para entrenar ediciones tendrás que sustituir el conjunto de demostración y ajustar la validación en ese entorno.

**Línea de comandos.** Desde el repositorio, copia el ejemplo BF16 y su dataloader compartido. La demostración entrena con Domokun y genera imágenes de validación.

Con `simpletuner examples list` puedes localizar las otras configuraciones. Si ya tienes un `config/config.json`, guárdalo antes de copiar el ejemplo.

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

Los ejemplos usan `model_type=lora`, `lora_type=standard`, rango 32 y `lora_format=comfyui`. El formato exporta las claves fusionadas que espera ComfyUI y funciona con las tres variantes 4.6. Las LoRA PEFT estándar también cargan por defecto el [asistente congelado de Ostris](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors). La validación lo deja desactivado. Usa `disable_assistant_lora=true` para omitirlo o `assistant_lora_path` para elegir otro.

Para **texto a imagen**, apunta el dataloader a tus imágenes y escribe descripciones de la imagen completa. `ideogram_auto_json=true` convierte el texto simple al esquema de generación. Deja `validation_using_datasets` desactivado y prepara varios prompts de validación.

## 3. Preparar los pares para edición

Cada par tiene la **imagen original** que recibe el modelo, el **resultado editado** que debe producir y una **instrucción**. En este ejemplo, el envase original va en `before` y la etiqueta corregida, en `after`. El archivo de texto va junto al resultado en `after`, aunque la instrucción indique qué hacer con el original.

SimpleTuner codifica el original como referencia y aprende a predecir el objetivo editado en una salida aparte. No parte de la imagen original para el denoising ni congela los píxeles fuera de la edición.

```text
label-edits/
├── train/
│   ├── after/
│   │   ├── bottle-001.png
│   │   ├── bottle-001.txt
│   │   ├── bottle-002.png
│   │   └── bottle-002.txt
│   └── before/
│       ├── bottle-001.png
│       └── bottle-002.png
└── validation/
    ├── after/
    │   ├── bottle-051.png
    │   └── bottle-051.txt
    └── before/
        └── bottle-051.png
```

Los archivos de un par deben tener la misma ruta relativa, con el mismo nombre y la misma extensión. `after/bottle-001.png` se empareja con `before/bottle-001.png`, no con `before/bottle-001.jpg`. Reproduce también las subcarpetas. Reserva productos distintos para la validación si quieres medir si la edición generaliza.

### Elegir referencias estrictas o independientes

| Modo | Qué hace SimpleTuner | Cuándo usarlo |
| --- | --- | --- |
| `reference_strict` | Usa los metadatos de recorte y el bucket del objetivo para la referencia | Pares alineados para retoque, cambio de color, etiquetas o restauración |
| `reference_loose` | Procesa la referencia independientemente del recorte del objetivo | Referencias de estilo, producto o sujeto con otro encuadre |

El modo estricto mantiene alineado un par que **ya estaba alineado**. No registra dos fotos tomadas desde ángulos distintos. Para la primera prueba, usa las mismas dimensiones y el mismo encuadre en ambos archivos. Comprueba que el recorte no se lleva por delante el detalle que quieres editar. El ejemplo de 1024 × 1024 evita dimensiones incompatibles. Con otros buckets, cada lado de la referencia debe ser múltiplo de 32 **después** del preprocesado. [Campos de los datasets de condicionamiento](../DATALOADER.es.md#conditioning_type).

### Configurar las carpetas en el dataloader

Conserva los parámetros LoRA del ejemplo inicial e integra este bloque en `config/config.json`. Quita el `validation_prompt` de Domokun. Las instrucciones de validación vendrán del conjunto reservado.

```json
{
  "data_backend_config": "config/multidatabackend.json",
  "output_dir": "output/ideogram46-label-edits",
  "ideogram_validation": true,
  "validation_using_datasets": true,
  "eval_dataset_id": "validation-edits",
  "num_eval_images": 4,
  "validation_resolution": "1024x1024",
  "validation_num_inference_steps": 12,
  "validation_seed": 42
}
```

Guarda lo siguiente en `config/multidatabackend.json` y sustituye `/datasets/label-edits` por la ruta absoluta a tus datos. `conditioning_data` identifica la referencia desde el **objetivo**. `source_dataset_id` apunta en sentido contrario para recuperar el recorte y el texto del objetivo correcto. Deja `caption_strategy` en `null` en las referencias para usar las instrucciones de edición.

<details>
<summary>Dataloader completo con un conjunto de validación separado</summary>

```json
[
  {
    "id": "train-edits",
    "type": "local",
    "instance_data_dir": "/datasets/label-edits/train/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/after",
    "conditioning_data": [
      "train-references"
    ]
  },
  {
    "id": "train-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "train-edits",
    "instance_data_dir": "/datasets/label-edits/train/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/before"
  },
  {
    "id": "validation-edits",
    "type": "local",
    "dataset_type": "eval",
    "instance_data_dir": "/datasets/label-edits/validation/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/after",
    "conditioning_data": [
      "validation-references"
    ]
  },
  {
    "id": "validation-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "validation-edits",
    "instance_data_dir": "/datasets/label-edits/validation/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/before"
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/ideogram46/label-edits"
  }
]
```

</details>

El conjunto `eval` no se usa para entrenar. A diferencia de Kontext, aquí debes activar `validation_using_datasets` para validar con pares. En `eval_dataset_id` pon el ID de los **objetivos** de validación, no el de sus referencias. Para comprobar rápidamente el emparejamiento, puedes usar `train-edits` de forma provisional. Eso comprueba la conexión, no la generalización.

### Escribir la instrucción

Escribe una sola instrucción en una línea de `after/bottle-001.txt`. Por ejemplo, «Cambia la última línea de “250 ml” a “330 ml”. Conserva el tipo de letra, la posición, el diseño de la etiqueta y la botella». Si usas JSON, escribe el objeto `instruction_caption` en una sola línea y separa los cambios de lo que se debe conservar. 4.6 conserva las instrucciones de edición tal como las recibe. [Esquema oficial de instrucciones](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#instruction-caption-schema).

- **Edición precisa.** Usa pares que solo difieran en lo que pide la instrucción y sus efectos naturales, como una sombra. Evita recortes, cambios de exposición o compresión que aparezcan en solo uno de los archivos.
- **Varias referencias.** Incluye más IDs en `conditioning_data` y usa `conditioning_multidataset_sampling=combined` cuando deban verse juntas. Pon primero la imagen que vas a editar, usa archivos correspondientes en todas las carpetas y nombra cada referencia por su posición en la instrucción. Usa `reference_loose` para una referencia auxiliar con otro encuadre. En modo combinado, guarda las instrucciones en el objetivo.
- **Restauración.** Si solo tienes originales nítidos, integra este bloque en el objetivo de entrenamiento **en lugar de** enlazar una referencia ya preparada. SimpleTuner crea y guarda las copias borrosas al arrancar. Los originales son los objetivos. Usa una instrucción como «Elimina el desenfoque sin cambiar el contenido». Conserva pares distintos para validar. [Otros generadores de condicionamiento](../CONTROLNET.es.md).

```json
{
  "conditioning": [
    {
      "type": "superresolution",
      "blur_type": "gaussian",
      "blur_radius": 3.0,
      "add_noise": false
    }
  ]
}
```

## 4. Entrenar y revisar las muestras

```bash
simpletuner train
```

La primera ejecución prepara los metadatos, las latentes del VAE y los embeddings de texto antes de entrenar. Separa las cachés del antes y el después y las de ambos conjuntos. No reutilices cachés de 4.0 ni reanudes un checkpoint de 4.0 con 4.6. La normalización de los latentes ha cambiado.

En los modelos oficiales 4.6 de la rama `main`, SimpleTuner carga un componente de proyección independiente ([BF16](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-bf16) / [FP8](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-fp8) / [NF4](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-nf4)) antes de escribir la caché. Así puede proyectar las 13 capas de Qwen sin descargar un fragmento del transformer. Los checkpoints personalizados de 4.6 y las demás revisiones usan sus propios pesos de proyección.

La proyección reduce las características por token de 53 248 a 4608. En BF16, un texto de 512 tokens ocupa unos 4,5 MiB con proyección o 104 MiB sin ella. Usa `--text_embed_full_cache` para guardar las características originales. SimpleTuner también las conserva al entrenar el codificador de texto o aplicar LoRA a `llm_cond_norm` o `llm_cond_proj`.

La clave de caché incluye el origen y la revisión de la proyección. La primera ejecución tras actualizar vuelve a generar las entradas proyectadas anteriores de 4.6.

SimpleTuner usa 4.6 sin CFG. Empieza con 12 pasos de validación y no uses prompts negativos, el ampliador de prompts de 4.0 ni su transformer incondicional. Compara checkpoints con los mismos pares, la misma semilla y la misma resolución. Mira juntos el original, el objetivo y el resultado. Comprueba tanto el cambio pedido como lo que se debía mantener.

### Qué ajustar después de la primera prueba

Para la primera comparación, conserva el rango 32 y la tasa de aprendizaje del ejemplo. Guarda y revisa un checkpoint temprano antes de alargar el entrenamiento. Si el cambio apenas se aplica, revisa primero la alineación y las instrucciones. Si un checkpoint tardío edita más pero redibuja partes que debían mantenerse, compáralo con uno anterior en los mismos productos reservados antes de subir el rango o entrenar más.

### Snapback en inferencia

La validación de SimpleTuner muestra la salida directa del modelo. La implementación oficial y el flujo de edición de ComfyUI pueden usar **Snapback**, que compara la salida decodificada con la primera referencia y recupera píxeles originales donde apenas hubo cambios. Ayuda en cadenas de ediciones locales, pero puede deshacer un cambio de color sutil o un retoque global suave. Compara la base y la LoRA sin Snapback primero y prueba después con él. [Comportamiento oficial de Snapback](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md#keeping-unedited-pixels-exact-snapback).

## 5. Solución de problemas

| Síntoma | Qué revisar primero |
| --- | --- |
| No hay referencia o la muestra parece texto a imagen | Comprueba rutas relativas, extensiones, `conditioning_data`, `source_dataset_id` y los dos ajustes de validación del ejemplo. |
| La edición desplaza o reencuadra el sujeto | Revisa el alineamiento inicial y el recorte compartido. Usa referencias estrictas si el par ya está alineado. |
| Falta memoria antes del primer paso | Prueba `offload_during_startup=true`. Para falta de memoria durante el entrenamiento, reduce las referencias, baja la resolución o usa pesos cuantizados. |
| Desaparece un texto pequeño o un retoque fino | Comprueba que se ve después de recortar y redimensionar. Revisa la salida sin Snapback. |
| No hay validación | Activa `ideogram_validation=true`, configura un intervalo positivo en `validation_steps` y revisa cuántos pares se han recogido. |

## Ideogram 4.0

Selecciona `model_flavour=fp8` o `model_flavour=nf4` para seguir usando 4.0. Si no indicas variante, un repositorio oficial de 4.0 también selecciona la correspondiente. Para un checkpoint de 4.0 personalizado, especifica la variante. 4.0 solo admite texto a imagen, puede usar la caché de texto proyectado y no carga el asistente de 4.6. El ampliador de prompts y la CFG asimétrica solo se aplican a 4.0.
