# Guía rápida de Solstice

[Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) es un transformer de flujo de 62M de parámetros que dibuja sprites de pixel art de 32x32 con transparencia. Trabaja directamente con píxeles RGBA, sin VAE, y lee los prompts con un codificador de texto T5Gemma 2B. SimpleTuner entrena LoRAs estándar para este modelo.

## Requisitos

- Acceso al repositorio restringido [`google/t5gemma-2b-2b-ul2`](https://huggingface.co/google/t5gemma-2b-2b-ul2). Acepta sus condiciones y ejecuta `hf auth login`.
- Unos 5 GB de VRAM para el codificador de texto mientras se guardan las descripciones en caché. Se descarga antes de entrenar.

## Empezar a entrenar

El ejemplo entrena un estilo dorado con un conjunto público de sprites:

```bash
simpletuner train example=solstice/62m/default/peft-lora
```

## Tu propio conjunto de datos

Usa imágenes de 32x32. Conserva el fondo transparente: los píxeles con más de la mitad de alfa cuentan como opacos. Las imágenes mayores se redimensionan, lo que desenfoca el pixel art, así que redúcelas antes con un método pensado para sprites. Si quieres una palabra de activación, ponla al principio de cada descripción.

```json
[
  {
    "id": "my-sprites",
    "type": "local",
    "instance_data_dir": "/datasets/my-sprites",
    "caption_strategy": "textfile",
    "crop": false,
    "resolution": 32,
    "resolution_type": "pixel",
    "minimum_image_size": 32
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/solstice"
  }
]
```

Las descripciones y los prompts de validación reciben automáticamente el prefijo `pixel art, 32px, `, porque el modelo se entrenó con él. No lo añadas tú. El texto se corta a 64 tokens.

## Comportamiento

- La LoRA cubre todas las capas de atención y feed-forward de los bloques del transformer. Define `peft_lora_target_modules` para entrenar menos.
- La mitad de cada lote usa autocondicionamiento, y la pérdida da más peso al contorno del sprite que al fondo transparente, como en el entrenamiento del modelo base.
- El gradient checkpointing está desactivado, porque el modelo es demasiado pequeño para necesitarlo.
- La validación usa el método de Heun. 30 pasos con una guía de 4 equivalen a los ajustes de referencia del modelo base. Establece `disable_benchmark` en `true`: las etiquetas de la comparación con el modelo base tapan imágenes tan pequeñas.
- El entrenamiento usa solo el codificador de texto T5Gemma. Las LoRA de personajes con nombre y de algunos estilos pueden quedar débiles, o no tener efecto, con los codificadores de texto [Solstice Prism](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b), más pequeños. El entrenador del repositorio de Solstice mezcla los codificadores para evitarlo.

## Resultado

`pytorch_lora_weights.safetensors` usa el formato LoRA propio de Solstice: tensores `<module>.A` y `<module>.B`, con el rango y el alfa en los metadatos. Funciona con los scripts del repositorio de Solstice y con `init_lora`.
