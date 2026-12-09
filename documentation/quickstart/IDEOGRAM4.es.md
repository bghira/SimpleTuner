# Inicio rápido de Ideogram 4.6 Dev

Ideogram 4.6 Dev es el checkpoint predeterminado de `model_family=ideogram`. La versión BF16 (`model_flavour=4.6`) admite entrenamiento de texto a imagen y con referencias opcionales. Acepta el acceso al repositorio de Hugging Face de la variante que uses.

## Empezar a entrenar

Instala SimpleTuner con la [guía de instalación](../INSTALL.es.md). Desde un clon del repositorio, copia la configuración inicial BF16 y el dataloader compartido e inicia el entrenamiento. La configuración usa el conjunto de demostración de Domokun y activa la validación.

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

## Checkpoints y configuraciones incluidas

| Variante | Pesos publicados | Configuraciones LoRA incluidas |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | Usa la configuración inicial BF16 y cambia la variante |

Mantén `base_model_precision=no_change` para cargar los pesos publicados y `mixed_precision=bf16` para entrenar. Solo los pesos BF16 del transformer ocupan unos 18 GiB, sin contar activaciones, el asistente, la codificación de texto ni la validación. Empieza con un lote de 1 y checkpointing de gradientes. Los perfiles de VRAM son puntos de partida, no mínimos medidos para 4.6. En CUDA puedes usar FP8 o NF4 nativos para reducir memoria. NF4 requiere CUDA y bitsandbytes. En Apple Silicon usa BF16. En MPS, FP8 se descuantiza al cargar y no ahorra memoria del modelo.

## LoRA y validación

Los ejemplos usan PEFT LoRA estándar y exportan claves fusionadas para ComfyUI con `lora_format=comfyui`. Los objetivos incluyen QKV fusionado, la salida de atención y las proyecciones feed-forward. Las tres variantes 4.6 cargan [Ostris Ideogram 4.6](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) como asistente congelado durante el entrenamiento LoRA estándar. Usa `disable_assistant_lora=true` para no descargarlo ni cargarlo, o `assistant_lora_path` para elegir otro adaptador. Durante la validación está desactivado de forma predeterminada.

Activa `ideogram_validation=true` para generar muestras y empieza con `validation_num_inference_steps=12`. Ideogram 4.6 no usa CFG, prompts negativos ni un transformer incondicional separado. Deja desactivado el expansor de prompts de 4.0.

## Textos, imágenes de referencia y cachés

Para texto a imagen, utiliza tus propios textos o adapta el [dataloader incluido](https://github.com/bghira/SimpleTuner/blob/main/simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json). Con `ideogram_auto_json=true`, el texto plano se ajusta al esquema JSON de Ideogram. Los textos estructurados pueden definir `high_level_description`, `style_description` y `compositional_deconstruction` con un fondo y elementos. Sin conjuntos de referencia, el mismo modelo entrena de texto a imagen.

Para entrenar edición, vincula uno o más conjuntos de condicionamiento al conjunto objetivo mediante `conditioning_data` y empareja por nombre de archivo. Usa `reference_strict` para recortes alineados y `reference_loose` si las relaciones de aspecto son distintas. Tras el preprocesado, el ancho y el alto deben ser múltiplos de 32 píxeles. Escribe las instrucciones de edición en los textos objetivo. Se conservan tal cual, incluido el JSON con `instruction_caption`. Configura `validation_using_datasets=true` para validar referencias emparejadas o proporciona imágenes en la biblioteca de prompts. Consulta la [guía del dataloader](../DATALOADER.es.md).

Al pasar de 4.0 a 4.6, usa directorios nuevos de caché y de salida. Los latentes del VAE usan otra normalización. La caché de texto almacena las características sin proyectar de 13 capas de Qwen y sin relleno, alrededor de 104 MiB por texto de 512 tokens antes de serializar. Los ejemplos usan `cache/vae/ideogram46` y `cache/text/ideogram46`. Inicia un entrenamiento nuevo en lugar de reanudar con un checkpoint o adaptador de 4.0.

## Ideogram 4.0

Para seguir usando Ideogram 4.0, selecciona `model_flavour=fp8` o `model_flavour=nf4`. Un repositorio oficial de 4.0 también selecciona su variante si no se especifica ninguna. Para un checkpoint personalizado de 4.0, indica la variante. 4.0 solo admite texto a imagen, puede usar la caché de texto proyectada y no carga el asistente 4.6. Su CFG, `ideogram_load_unconditional_transformer` y su expansor de prompts son específicos de 4.0.
