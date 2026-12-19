# Entrena una LoRA de Qwen4 con texto y conversaciones

En esta guía [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) aprende a dirigir solicitudes a `billing` o `access`. En cuatro actualizaciones comprobarás los datos, evaluarás dos solicitudes nuevas, guardarás una LoRA y la cargarás para inferencia. Este conjunto pequeño sirve para probar el proceso. Usa más ejemplos para medir la calidad.

El **ajuste supervisado** entrena las respuestas y el **preentrenamiento continuado** usa texto sin formato. Ambos predicen el siguiente token. SimpleTuner actualiza adaptadores PEFT LoRA o LyCORIS LoKr y mantiene fija la base. Esta integración excluye el entrenamiento de todos los pesos y el preentrenamiento desde cero.

## 1. Calcula la memoria e instala

[Qwen4](https://huggingface.co/blog/qwen4) tiene unos 35 mil millones de parámetros principales y otros 20,5 mil millones en una tabla de n-gramas por capa. Solo los pesos BF16 ocupan unos 104 GiB. Reserva disco adicional para la descarga, los puntos de control y la caché, y VRAM para las activaciones. El ejemplo presupone una GPU BF16 grande como H200 o B200. Con menos memoria, lee la sección 7 antes de empezar.

Usa una versión con la validación de texto de [#3987](https://github.com/bghira/SimpleTuner/pull/3987). Si sigue abierta, después de clonar entra en el repositorio y ejecuta `git fetch origin pull/3987/head` y `git switch --detach FETCH_HEAD`. Estos comandos son para Linux con un controlador compatible con CUDA 13.2. Consulta la [instalación](../INSTALL.es.md) para otras plataformas. Trabaja desde la raíz del repositorio.

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

Revisa el código del modelo antes de activar `trust_remote_code`. La inspección también ejecuta el tokenizador y el procesador. El ID predeterminado de Hub usa la revisión fijada por SimpleTuner. Consérvala para inferencia.

## 2. Separa entrenamiento y evaluación

Usa carpetas nuevas. Los comandos crean o reemplazan dos archivos JSONL en UTF-8 con un registro completo por línea. La búsqueda es recursiva, así que deja la carpeta de evaluación fuera de la de entrenamiento.

```bash
mkdir -p config/qwen4 data/qwen4/train data/qwen4/dev
cat > data/qwen4/train/samples.jsonl <<'JSONL'
{"prompt":"Route: I was charged twice.","completion":"billing"}
{"prompt":"Route: Reset my password.","completion":"access"}
{"prompt":"Route: Change my card.","completion":"billing"}
{"prompt":"Route: My account is locked.","completion":"access"}
JSONL
cat > data/qwen4/dev/samples.jsonl <<'JSONL'
{"prompt":"Route: I cannot sign in.","completion":"access"}
{"prompt":"Route: I need a refund.","completion":"billing"}
JSONL
```

Antes de cargar los pesos, inspecciona ambas carpetas con el tokenizador y la plantilla de chat del entrenamiento.

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 2048
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 2048
```

Espera cuatro ejemplos con ocho tokens supervisados para entrenar y dos con cuatro para evaluar. Ningún registro debería superar el límite. La diferencia entre tokens totales y supervisados indica cuánto contexto lee el modelo para responder.

### Elige los tokens que se entrenan

Como alternativas puedes usar JSONL, matrices JSON, CSV con cabecera y campos de texto, o Parquet. Para seleccionar un solo archivo, indica su ruta relativa en `record_file`. Conserva la estructura de las conversaciones anidadas.

```jsonl
{"text":"Each dispatch begins with a station code and ends with a timestamp."}
{"prompt":"Route: Send another receipt.","completion":"billing"}
{"messages":[{"role":"system","content":"Reply with a category."},{"role":"user","content":"I lost my password."},{"role":"assistant","content":"access"}]}
{"instruction":"Route this request","input":"The charge is incorrect.","output":"billing"}
{"conversations":[{"from":"human","value":"My login expired."},{"from":"gpt","value":"access"}]}
```

- El **texto sin formato** entrena cada token siguiente, incluido el marcador final añadido. Divide documentos largos por límites naturales. Cada registro inicia un contexto nuevo.
- Los **pares de pregunta y respuesta**, Alpaca y ShareGPT entrenan la respuesta. Cuando `prompt` y `completion` son listas de mensajes, solo se puntúan los turnos del asistente de la segunda lista.
- El **chat** admite un mensaje de sistema inicial. Alterna usuario y asistente. El modelo aprende respuestas y llamadas a herramientas. Los resultados de herramientas aportan contexto. Consulta el [formato](../DATALOADER.es.md) para los ID y `reasoning_content`.

### Incluye imágenes y vídeo

Mantén `dataset_type` en `text` y usa rutas relativas a la raíz del conjunto. Por defecto los medios van en el primer turno del usuario. Para situarlos explícitamente, asocia cada marcador con un archivo del mismo tipo en orden.

```jsonl
{"prompt":"Which fruit is shown?","completion":"A pear.","images":["media/pear.jpg"]}
{"messages":[{"role":"user","content":[{"type":"video"},{"type":"text","text":"What happens?"}]},{"role":"assistant","content":"A train stops."}],"videos":["media/train.mp4"],"media_kwargs":{"num_frames":8}}
```

Elige `num_frames` o `fps` para vídeo. La expansión multimedia y la plantilla cuentan para `tokenizer_max_length`. El valor predeterminado es 16.384 y el rango va de 2 a 1.048.576. La inspección rechaza registros demasiado largos. La memoria y el cómputo pueden agotarse mucho antes.

### Importa datos de Hub

Este ejemplo opcional crea un archivo en otra carpeta. Cada correspondencia es `destino=origen`. Inspecciona el archivo, corrige los registros largos y cambia la carpeta de entrenamiento en el plan. Reserva datos comparables para evaluar.

```bash
simpletuner text import tatsu-lab/alpaca data/alpaca/train.jsonl \
    --split train --limit 100 --column instruction=instruction \
    --column input=input --column output=output
simpletuner text inspect data/alpaca --trust-remote-code --context-length 2048
```

## 3. Configura el muestreo

Guarda el plan en `config/qwen4/multidatabackend.json`. La configuración de la sección siguiente reserva `dev`.

```json
[
  {
    "id": "train",
    "type": "local",
    "dataset_type": "text",
    "instance_data_dir": "data/qwen4/train",
    "shuffle": true
  },
  {
    "id": "dev",
    "type": "local",
    "dataset_type": "text",
    "instance_data_dir": "data/qwen4/dev",
    "shuffle": false
  }
]
```

El muestreador mezcla los ID en cada época. Usa `shuffle` en `false` para conservar el orden. `repeats: 1` hace dos pasadas. Puede repetir registros al final para dar lotes completos a cada proceso. El relleno hasta la longitud máxima del lote se excluye de la pérdida.

Se evalúan en orden los primeros `num_eval_images` registros por conjunto, incluido el último lote parcial. Esta opción comparte nombre con los modelos de imagen. En Qwen4 cuenta registros. Los ID reservados quedan fuera del entrenamiento aun con la evaluación desactivada. Deja activo al menos un conjunto de entrenamiento.

En la WebUI elige **Qwen4** en Model. Añade cada carpeta con **Dataset → Add text dataset** y usa **Preview first record**. Elige `dev` en **Validation → Held-out text datasets**.

## 4. Configura la LoRA

Guarda el archivo en `config/qwen4/config.json`. Ambas rutas se interpretan desde la carpeta donde inicias SimpleTuner.

```json
{
  "model_family": "qwen4",
  "model_flavour": "35b-a3b",
  "pretrained_model_name_or_path": "Qwen/Qwen4-35B-A3B",
  "trust_remote_code": true,
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "data_backend_config": "config/qwen4/multidatabackend.json",
  "output_dir": "output/qwen4",
  "mixed_precision": "bf16",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 2048,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "optimizer": "torch-adamw",
  "learning_rate": 0.0001,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 0,
  "max_train_steps": 4,
  "checkpoint_step_interval": 2,
  "eval_dataset_id": ["dev"],
  "evaluation_type": "text",
  "eval_steps_interval": 2,
  "num_eval_images": 2,
  "validation_prompt": "Route: I forgot my login details.",
  "validation_step_interval": 2,
  "validation_num_inference_steps": 16,
  "validation_preview": true,
  "validation_preview_steps": 1,
  "seed": 42,
  "tracker_project_name": "qwen4-routing",
  "report_to": "none"
}
```

El rango y alfa de 16 se aplican a las proyecciones de atención del decodificador de lenguaje. El codificador visual queda congelado. Para LoKr consulta los [ajustes de LyCORIS](../OPTIONS.es.md) y usa su formato de pesos.

Para un entrenamiento real aumenta `max_train_steps` y espacia las evaluaciones y guardados. Para usar épocas, pon `max_train_steps` a 0 y `num_train_epochs` a un número positivo. Usa una carpeta de salida nueva en cada experimento.

## 5. Inicia y sigue el progreso

Inicia el servidor con el entorno indicado. El entrenamiento empieza automáticamente. Deja esta terminal abierta.

```bash
simpletuner server --port 8001 --env qwen4
```

Abre la [WebUI](http://127.0.0.1:8001) o consulta el progreso en otra terminal.

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

En los pasos 2 y 4 se guardan puntos de control y se evalúan los datos reservados. La pérdida mide la probabilidad del siguiente token correcto dado el prefijo de referencia. La respuesta generada muestra qué sucede cuando el modelo usa su propia salida.

| Métrica | Interpretación |
| --- | --- |
| `language/cross_entropy` | Entropía cruzada de los tokens supervisados de entrenamiento |
| `loss/val/dev` | Entropía cruzada media de evaluación ponderada por tokens supervisados |
| `eval/perplexity/dev` | Exponencial de la pérdida. Un valor menor es mejor con el mismo conjunto y tokenizador. |
| `eval/token_accuracy/dev` | Proporción de tokens supervisados en los que el más probable fue correcto |
| `eval/tokens/dev` | Tokens evaluados, incluidos los terminadores de respuesta |

Para varios conjuntos, lista sus ID en `eval_dataset_id`. En `pooled` cada token pesa igual. `evaluation_type: "none"` mantiene solo la pérdida programada. Para evaluar por épocas sustituye `eval_steps_interval` por `eval_epoch_interval`.

`validation_preview_steps: 1` transmite eventos `validation.text`. En `callback:validation` agrupa por `data.stream_id`, concatena `data.delta` y lee `data.text` al recibir `data.done` verdadero. Las respuestas quedan en `output/qwen4/validation_text/`. `validation_num_inference_steps` limita los tokens nuevos.

Para reanudar usa `resume_from_checkpoint` con `"latest"` y la misma carpeta de salida. Conserva datos, semilla, repeticiones, mezcla, lote, acumulación y topología. El punto de control incluye la posición del muestreador y el estado del optimizador.

## 6. Carga el adaptador y compara las respuestas

Mantén `adapter_config.json` y `adapter_model.safetensors` juntos en `output/qwen4/`. Cuando se libere la GPU, guarda este código en `infer_qwen4.py`. Usa la misma revisión, procesador y formato de chat que la validación. Carga el modelo BF16 completo en una GPU.

```python
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import Qwen4MoeForConditionalGeneration

from simpletuner.helpers.models.qwen4.model import REPO, REVISION, load_processor

source = Path(snapshot_download(REPO, revision=REVISION))
processor, encoder = load_processor(source)
tokenizer = processor.tokenizer
base = Qwen4MoeForConditionalGeneration.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
).to("cuda")
model = PeftModel.from_pretrained(base, "output/qwen4").eval()

prompt = "Route: I forgot my login details."
ids = encoder.render_tokens(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    reasoning_effort="off",
)
x = torch.tensor([ids], device=model.device)


@torch.inference_mode()
def reply():
    sequence = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=16,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(sequence[0, x.shape[1]:].tolist(), skip_special_tokens=True)


with model.disable_adapter():
    print("Base", reply())
print("LoRA", reply())
```

```bash
python infer_qwen4.py
```

La primera llamada desactiva el adaptador temporalmente. Ambas eligen el token más probable y muestran solo tokens nuevos. Tras cuatro pasos el texto puede ser idéntico. Compara varias solicitudes nuevas y la pérdida de evaluación antes de elegir un punto de control.

## 7. Amplía el entrenamiento

- **INT8 solo para pesos** admite `int8-quanto`, `int8-torchao` e `int8-sdnq` en `base_model_precision`. Usa `quantize_via` con `cpu` para evitar cargar primero la base densa en la GPU. También admite `pipeline` y `accelerator`.
- **Descarga a CPU** con `musubi_blocks_to_swap` (1–39) o `ramtorch` en CUDA/ROCm. Ambos mantienen la tabla de n-gramas en CPU. Musubi mueve bloques enteros. RamTorch transfiere proyecciones y deja los expertos empaquetados en el acelerador. Reserva RAM para la tabla y las transferencias.
- Las **secuencias largas** cuestan más incluso al dividir la atención. Empieza con lote de uno. `kohaku-fa-auto` selecciona kernels CuTe compatibles. Para formas repetidas prueba `dynamo_backend: "inductor"` con `dynamo_use_regional_compilation: true`. Mide después del calentamiento.
- El entrenamiento con **varias GPU y varios nodos** está incluido sin cargo. Tú aportas el cómputo. Consulta la [guía distribuida](../DISTRIBUTED.es.md) para paralelismo de datos. Cada réplica debe caber en su dispositivo con la descarga elegida. Qwen4 no admite FSDP.

## 8. Compara opciones de entrenamiento de Qwen4

Una H100 de 80 GB, las 40 capas, LoRA BF16 de rango 16, lote de uno, 8192 tokens de entrada, AdamW fusionado y tabla de n-gramas congelada en CPU. Se usaron las mismas secuencias pretokenizadas. Se indica la mediana de rendimiento de siete pasos tras dos de calentamiento y la memoria máxima asignada por PyTorch incluido el calentamiento (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| Entrenador | Flujo para Qwen4 | Tokens de entrada/s | Pico asignado |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA, LoKr, INT8, métricas de evaluación y respuestas en directo | 8056 | 77,73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | Kernels LoRA optimizados y un modelo de entrenamiento independiente de 4 bits | 8109 | 72,98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | Entrenadores Python para SFT y [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | Recetas YAML para QLoRA de texto y visión | — | — |

SimpleTuner usó compilación regional y selección automática de CuTe. Unsloth 2026.12.11 usó recálculo. En esta prueba corta Unsloth fue un 0,7 % más rápido y usó 4,75 GiB menos. Los tiempos excluyen carga, preparación, compilación inicial, guardado y evaluación. La raya indica que falta una medición equivalente. Los resultados no predicen la convergencia ni el tiempo total.

## 9. Resolución de problemas

| Síntoma | Qué revisar |
| --- | --- |
| Registro demasiado largo | Revisa la línea indicada. Acórtala o reduce los fotogramas antes de elevar el límite. |
| Sin tokens supervisados | Comprueba que haya una respuesta no vacía del asistente y que los turnos estén en orden. |
| Memoria insuficiente al inicio | Revisa la ubicación de los pesos. Reducir el contexto ahorra memoria de activaciones después de cargar. |
| Falla la carga del adaptador | Comprueba los dos archivos PEFT, la revisión base y el tipo de adaptador. LoKr usa otro cargador. |

[DATALOADER](../DATALOADER.es.md) · [OPTIONS](../OPTIONS.es.md) · [API](../api/TUTORIAL.es.md)
