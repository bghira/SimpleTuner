# Enseña a Qwen4 a continuar una escena

¿Qué haría un jugador si heredara la casa de empeños que guarda su reloj? Darás el mismo inicio a [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) antes y después de ajustar una LoRA con narrativa en inglés. También medirás cómo predice pasajes de una autora excluida del ajuste.

El **ajuste supervisado** entrena las respuestas y el **preentrenamiento continuado** usa texto sin formato. Ambos predicen el siguiente token. SimpleTuner actualiza adaptadores PEFT LoRA o LyCORIS LoKr y mantiene fija la base. Esta integración excluye el entrenamiento de todos los pesos y el preentrenamiento desde cero.

## 1. Calcula la memoria e instala

El [modelo](https://huggingface.co/blog/qwen4) tiene unos 35 mil millones de parámetros principales y otros 20,5 mil millones en una tabla de n-gramas. Reserva unos 106 GiB de disco para la revisión elegida, más espacio para cachés y puntos de control. Usamos una H100 de 80 GB con pesos BF16, la tabla congelada en la RAM del sistema e intercambio de un bloque del decodificador. Deja RAM suficiente para la carga. La sección 7 ofrece otras opciones. [Elige la configuración de una GPU según la VRAM](#vram-presets).

Estos comandos son para Linux con un controlador compatible con CUDA 13.2. Consulta la [instalación](../INSTALL.es.md) para otras plataformas. Trabaja desde la raíz del repositorio.

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

Revisa el código del modelo antes de activar `trust_remote_code`. La inspección también ejecuta el tokenizador y el procesador. El ID predeterminado de Hub usa la revisión fijada por SimpleTuner. Consérvala para inferencia.

## 2. Convierte capítulos en ejemplos de escritura

[Fundgrube](https://huggingface.co/datasets/schneewolflabs/fundgrube) reúne 884 capítulos de 25 obras de Project Gutenberg catalogadas como dominio público en EE. UU. Revisa las condiciones locales y comprueba si hay lenguaje anticuado o estereotipos. El script fija la revisión, baraja los capítulos con la semilla 42 y reserva a George Eliot para evaluar. Ejecútalo una vez en un directorio limpio.

```bash
mkdir -p config/qwen4
python scripts/datasets/qwen4_prose.py
```

En cada ejemplo corto la respuesta abarca las últimas 100–180 palabras en párrafos completos. Hasta dos párrafos anteriores sirven de contexto. Lee una línea de `scenes.jsonl` y comprueba si la continuación conserva la voz y hace avanzar la escena.

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 1024
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 1024
```

El recuento incluye la plantilla de chat y el marcador final. Solo la continuación y su terminador contribuyen a la pérdida. El conjunto largo se usa por separado en la sección 7.

| Conjunto | Escenas | Tokens totales | Supervisados | Máximo |
| --- | ---: | ---: | ---: | ---: |
| `train` | 128 | 47,381 | 21,448 | 605 |
| `dev` | 12 | 4,431 | 2,035 | 511 |
| `long` | 8 | 75,452 | 1,283 | 10,608 |

### Elige los tokens que se entrenan

Como alternativas puedes usar JSONL, matrices JSON, CSV con cabecera y campos de texto, o Parquet. Para seleccionar un solo archivo, indica su ruta relativa en `record_file`. Conserva la estructura de las conversaciones anidadas.

```jsonl
{"text":"By four o'clock there were three men in the queue, and none of them would admit to being first."}
{"prompt":"Give the dog a reason to distrust the postman.","completion":"The postman had been wearing Father's boots since Tuesday."}
{"messages":[{"role":"system","content":"Write in first person."},{"role":"user","content":"Open a story in a lost property office."},{"role":"assistant","content":"On my third day at the counter a woman came in to claim me."}]}
{"instruction":"Replace the abstract emotion with an action.","input":"He was nervous about the interview.","output":"He wiped his palm on his trousers before he shook her hand."}
{"conversations":[{"from":"human","value":"Cut the filler from 'It was at that moment that the bell rang.'"},{"from":"gpt","value":"The bell rang."}]}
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

### Crea un ejemplo de edición a partir de una revisión

Pide un borrador al modelo base, señala un fallo concreto, escribe una indicación editorial y guarda una revisión aprobada. El borrador nombra la emoción. La revisión muestra cómo actúa el tendero. Pon el diálogo hasta la petición de edición en `prompt` y solo la última respuesta en `completion`.

```jsonl
{"prompt": [{"role": "user", "content": "Show that the grocer knows Ada is short of money."}, {"role": "assistant", "content": "A wave of empathy washed over him as he sensed her unspoken struggle."}, {"role": "user", "content": "Keep the two people and the shop. Let him help without embarrassing her."}], "completion": [{"role": "assistant", "content": "Ada counted the coppers a third time. “You’ve forgotten the deposit on the jar,” said Mr Bell.\n\n“I didn’t bring a jar.”\n\nHe tipped his pencils onto the counter. “What do you call that, then?”"}]}
```

El inspector cuenta 128 tokens y supervisa 50. Con una sola lista `messages` también se aprendería el mal borrador. Separa estos registros del experimento con capítulos. Mantén juntas todas las revisiones de cada escena y excluye del entrenamiento las preguntas de evaluación.

Para crear más ejemplos, llama a `reply` de la sección 6 con otra apertura dentro de `model.disable_adapter()`. Conserva el borrador intacto. Pide a una persona que edite el texto y escriba la indicación y la versión definitiva. Guarda una línea JSONL por conversación e inspecciona la carpeta antes de entrenar.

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
  "attention_mechanism": "kohaku-fa-auto",
  "tokenizer_max_length": 1024,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "optimizer": "torch-adamw",
  "learning_rate": 0.00002,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 0,
  "max_train_steps": 128,
  "checkpoint_step_interval": 64,
  "eval_dataset_id": [
    "dev"
  ],
  "evaluation_type": "text",
  "eval_steps_interval": 64,
  "num_eval_images": 12,
  "validation_prompt": "Continue this scene in the same voice for about 120 words. Return only the continuation.\n\nWhen Aunt May died she left me the pawnshop, on condition that I should give up gambling. I went down on the Monday to see what the place was worth, and the first thing I saw in the window was my watch.",
  "validation_step_interval": 128,
  "validation_num_inference_steps": 256,
  "validation_preview": true,
  "validation_preview_steps": 1,
  "seed": 42,
  "tracker_project_name": "qwen4-prose",
  "report_to": "none",
  "musubi_blocks_to_swap": 1
}
```

El rango y alfa de 16 se aplican a las proyecciones de atención del decodificador de lenguaje. El codificador visual queda congelado. Para LoKr consulta los [ajustes de LyCORIS](../OPTIONS.es.md) y usa su formato de pesos.

Esta ejecución recorre las 128 escenas una vez en una GPU. Para entrenar por épocas pon `max_train_steps` a 0 y `num_train_epochs` en un valor positivo. Usa un directorio de salida nuevo por experimento.

El valor predeterminado `kohaku-fa-auto` usa KohakuFA-CuTe para las operaciones de entrenamiento compatibles en la H100 y SDPA nativa de PyTorch para las vistas previas de validación. Para exigir Kohaku en ambas fases, cambia `attention_mechanism` a `kohaku-fa`. El script independiente de la sección 6 usa SDPA nativa para ambos modelos.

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

Se guardan puntos de control y métricas en los pasos 64 y 128. La pérdida mide la predicción de la continuación de referencia token a token. La generación libre usa las propias palabras del modelo como contexto.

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

Mantén juntos los dos archivos PEFT en `output/qwen4/` (`adapter_config.json`, `adapter_model.safetensors`). Cuando se libere la GPU, guarda este código como `infer_qwen4.py`. La tabla permanece en CPU y los demás pesos en una GPU.

```python
import json
import math
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel

from simpletuner.helpers.data_backend.records import parse_record
from simpletuner.helpers.models.qwen4.memory import offload_ngram_tables
from simpletuner.helpers.models.qwen4.model import REPO, REVISION, encode_record, load_processor
from simpletuner.helpers.models.qwen4.training import Qwen4TrainingModel
from simpletuner.helpers.training.evaluation import TextModelEvaluator

source = Path(snapshot_download(REPO, revision=REVISION))
processor, encoder = load_processor(source)
tokenizer = processor.tokenizer
base = Qwen4TrainingModel.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
)
offload_ngram_tables(base.model.language_model.layers)
model = PeftModel.from_pretrained(base.to("cuda"), "output/qwen4").eval()

prompt = json.loads(Path("config/qwen4/config.json").read_text())["validation_prompt"]
instruction = prompt.split("\n\n", 1)[0]
prompts = [
    prompt,
    instruction + "\n\nThe ferry was a penny each way, a fact which Mr Bell explained to his passengers "
    "twice a day for thirty years. On Thursday a woman paid him a shilling and asked him to keep the "
    "change until she came back.",
    instruction + "\n\nBy the time the last train went through, Nell had darned the same sock twice. "
    "Across the table her brother was still reading the telegram upside down.",
]
dev = Path("data/qwen4/dev/scenes.jsonl")


@torch.inference_mode()
def evaluate():
    evaluator = TextModelEvaluator()
    loss_sum = count = correct = 0
    for line in dev.read_text(encoding="utf-8").splitlines():
        record = parse_record(line, kind="text", root=dev.parent)
        row = encode_record(record, encoder, processor, 1024)
        loss, hits = model(**{k: v.to("cuda") for k, v in row.items()}, evaluator=evaluator)
        loss_sum += loss.item()
        count += row["labels"][:, 1:].ne(-100).sum().item()
        correct += hits.item()
    print(count, loss_sum / count, math.exp(loss_sum / count), correct / count)


@torch.inference_mode()
def reply(text):
    ids = encoder.render_tokens(
        [{"role": "user", "content": text}], add_generation_prompt=True, reasoning_effort="off"
    )
    x = torch.tensor([ids], device="cuda")
    sequence = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=256,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(sequence[0, x.shape[1]:].tolist(), skip_special_tokens=True)


with model.disable_adapter():
    print("Base")
    evaluate()
    for opening in prompts:
        print(reply(opening))
print("LoRA")
evaluate()
for opening in prompts:
    print(reply(opening))
```

```bash
python infer_qwen4.py
```

La primera llamada desactiva el adaptador. Ambas usan decodificación voraz con un límite de 256 tokens. Cada línea indica tokens supervisados, pérdida, perplejidad y precisión. Contrasta el texto con `output/qwen4/validation_text/`.

Oculta las etiquetas y lee las respuestas en voz alta. ¿Sigue siendo la voz del narrador inicial? ¿Influyen el reloj y la condición de la herencia en lo que ocurre? Marca frases que encajarían sin cambios en cualquier otra historia. Una pérdida menor en Eliot mide el ajuste a esos pasajes. No decide qué final funciona.

### Qué cambió en una H100

Fijamos tres inicios antes de entrenar. Este es el primer par completo, con el texto de la configuración. Las cifras corresponden al adaptador exportado y al mismo modelo congelado con el adaptador desactivado.

| Modelo | Pérdida | Perplejidad | Acierto por token |
| --- | ---: | ---: | ---: |
| Base | 3.3727 | 29.16 | 40.20% |
| 64 × `1e-4` | 2.7464 | 15.59 | 43.10% |
| 128 × `1e-4` | 2.7089 | 15.01 | 43.69% |
| 128 × `2e-5` | 2.8416 | 17.14 | 42.16% |

Excluimos a Eliot del ajuste, aunque Qwen4 pudo ver los libros en el preentrenamiento. El resultado corresponde a una semilla y a un estilo concreto de prosa inglesa.

**Base**

> It was the one I'd wagered to Joe Bonnington in January and lost, and I stood there a moment, feeling the old heat crawl up the back of my neck. The ticket in the glass said it had been pawned that same morning. Which meant either Bonnington had moved fast, or— I turned the idea over carefully, the way you do when you don't want to look a gift horse in the mouth. Maybe somebody had found it fair and square. Maybe Aunt May had known. I bought it back for eleven shillings, which was robbery, and walked out with it ticking against my palm like a second heart. Outside, the street smelled of wet stone and coal smoke. I had a shop now, and a watch, and no intention of giving up gambling.

**Tras 128 pasos · `2e-5`**

> I hadn't seen it in three years. I'd pawned it in Atlantic City, the night I'd lost the car and the ring and the coat off my back. It was a good watch, too—Elgin, gold-filled, worth more than anything else in the window by a long shot. I stood there on the sidewalk and stared at it through the glass, and a man on a bench beside me lighting a cigarette said, "You want it, son?" I said I did. He said, "Then go in and buy it." I said I had no money. He said, "Then you'd better go in and sell something." I had nothing to sell. He looked at me a long time, and then he reached into his pocket and put a dollar on the ledge between us, and walked away before I could say a word.

Prefiero el diálogo de la LoRA sobre comprar y vender. «Elgin, gold-filled» describe lo que vería un prestamista. La base usa un símil conocido, «ticking against my palm like a second heart», aunque su última frase retoma mejor la promesa a la tía May. Con `1e-4` ambos checkpoints puntuaron mejor en Eliot y cayeron en repeticiones en los tres inicios con decodificación voraz. Con `2e-5` la escena del reloj mantuvo la coherencia. Tenlo en cuenta al elegir el checkpoint.

Cada fila indica pasos y tasa de aprendizaje. Recargamos los adaptadores en una H100 con BF16, Transformers 5.27.1, Flash Linear Attention 0.6.2 y causal-conv1d 1.7.0 compilado para Hopper. Las muestras del entrenador con precisión mixta difirieron de la generación independiente. Compara ambas versiones en el mismo proceso. Con la tasa menor los otros dos casos evitaron los bucles, pero el del telegrama copió el inicio y confundió quién tenía el calcetín.

Repetimos el entrenamiento de `2e-5` en la H100 con `kohaku-fa`. Los 200 tensores LoRA exportados coincidieron bit a bit con los del modo automático, aunque el entrenador generó vistas previas distintas de la escena de la casa de empeños. Mantén fijo el motor de inferencia para comparar la escritura.

Para comparar ambos modelos con KohakuFA-CuTe en modo estricto, inserta este bloque justo antes de `with model.disable_adapter():` en `infer_qwen4.py`. Ejecuta el script en un proceso nuevo. El ajuste se aplica a ambas pasadas.

```python
from types import SimpleNamespace

from simpletuner.helpers.training.attention_backend import AttentionBackendController, AttentionPhase

cfg = SimpleNamespace(attention_mechanism="kohaku-fa", model_family="qwen4")
AttentionBackendController.apply(cfg, AttentionPhase.EVAL)
```

Con Kohaku en ambos casos, la perplejidad bajó de 29,25 a 17,13. Esta vez preferí la escena del modelo base. El narrador encontró 43 entradas en el libro de cuentas de la tía May. Con la LoRA, el narrador se declaró muerto y el relato terminó con una nota de la tía May que decía que seguía viva. La pérdida bajó con ambos motores, pero cambió mi preferencia por la continuación.

## 7. Amplía el entrenamiento

### Prueba con un capítulo entero

Subir el límite por sí solo deja los ejemplos intactos. Aquí cada entrada contiene el capítulo completo salvo el final reservado. Siete registros superan los 8192 tokens y los ocho caben en 16 384. El máximo es 10 608. Solo 1283 de los 75 452 tokens son objetivos, así que cuenta también el coste de leer el contexto.

```bash
simpletuner text inspect data/qwen4/long --trust-remote-code --context-length 16384
```

Detén el primer servidor al terminar el entrenamiento. Ejecuta esto una vez desde la raíz del repositorio para crear un plan y una salida separados. Empieza con el modelo base sin reanudar la ejecución corta. Mantén el lote en uno y la recomputación de activaciones habilitada.

```bash
python - <<'PY'
import json
from pathlib import Path

src = Path("config/qwen4")
dst = Path("config/qwen4-long")
dst.mkdir()
plan = json.loads((src / "multidatabackend.json").read_text())
plan[0]["instance_data_dir"] = "data/qwen4/long"
(dst / "multidatabackend.json").write_text(json.dumps(plan, indent=2))

cfg = json.loads((src / "config.json").read_text())
cfg.update(
    data_backend_config="config/qwen4-long/multidatabackend.json",
    output_dir="output/qwen4-long",
    tokenizer_max_length=16384,
    musubi_blocks_to_swap=12,
    learning_rate=0.0001,
    max_train_steps=8,
    checkpoint_step_interval=8,
    eval_steps_interval=8,
    validation_step_interval=8,
)
del cfg["validation_prompt"]
cfg["validation_preview"] = False
(dst / "config.json").write_text(json.dumps(cfg, indent=2))
PY
simpletuner server --port 8001 --env qwen4-long
```

Probamos los ocho ejemplos en una H100 de 80 GB con intercambio de 12 bloques y `learning_rate` en `0.0001`. Se guardó `checkpoint-8` y se evaluaron 2035 tokens con una perplejidad de 23,52.

La evaluación sigue usando contextos cortos. Para medir la memoria a distancia, reserva otros capítulos, introduce un dato al principio y escribe un final que dependa de él. Puntúa el mismo final con todo el contexto y solo con los dos últimos párrafos. Para 32K une capítulos consecutivos del mismo libro en orden antes de separar el final, usa `--context-length 32768` y ajusta `tokenizer_max_length` al mismo valor. Comprueba la memoria con la entrada más larga.

### Otras opciones de memoria y rendimiento

- **INT8 solo para pesos** admite `int8-quanto`, `int8-torchao` e `int8-sdnq` en `base_model_precision`. Usa `quantize_via` con `cpu` para evitar cargar primero la base densa en la GPU. También admite `pipeline` y `accelerator`.
- **Descarga a CPU** con `musubi_blocks_to_swap` (1–39) o `ramtorch` en CUDA/ROCm. Ambos mantienen la tabla de n-gramas en CPU. Musubi mueve bloques enteros. RamTorch transfiere proyecciones y deja los expertos empaquetados en el acelerador. Reserva RAM para la tabla y las transferencias.
- Las **secuencias largas** cuestan más incluso al dividir la atención. Empieza con lote de uno. `kohaku-fa-auto` selecciona kernels CuTe compatibles. Para formas repetidas prueba `dynamo_backend: "inductor"` con `dynamo_use_regional_compilation: true`. Mide después del calentamiento.
- El entrenamiento con **varias GPU y varios nodos** está incluido sin cargo. Tú aportas el cómputo. Consulta la [guía distribuida](../DISTRIBUTED.es.md) para paralelismo de datos. Cada réplica debe caber en su dispositivo con la descarga elegida. Qwen4 no admite FSDP.

El **paralelismo de contexto** divide un registro largo entre varias GPU. En Hardware, configura **Context Parallel Size** en `2` para dos GPU y deja **Context Parallel Rotation** en `allgather`. Cuatro GPU con tamaño `2` entrenan dos lotes independientes. Usa `4` para dividir cada registro en cuatro. El tamaño debe dividir el número de procesos y los recuentos de cabezas de clave y de valor de la atención recurrente.

```json
{
  "context_parallel_size": 2,
  "context_parallel_comm_strategy": "allgather"
}
```

Mantén `attention_mechanism` en `kohaku-fa-auto`, que usa SDPA nativo en este modo. Los pesos del modelo siguen replicados. La evaluación y la generación se ejecutan en una sola GPU, así que comprueba que el ejemplo de validación más largo quepa en ella. Conserva la misma topología al reanudar.

Durante el entrenamiento, incluso con una sola GPU, Qwen4 acumula en precisión completa sin split-K las multiplicaciones de matrices BF16 en CUDA. Esto reduce los cambios en la selección de expertos al variar la longitud de secuencia entre dispositivos. Cambiar la topología aún puede afectar a los expertos que procesan cada token y a las actualizaciones del adaptador.

<a id="performance-tuning"></a>

## 8. Ajuste del rendimiento

**Empieza con el ejemplo de entrenamiento más largo y un lote de tamaño uno.** Si cabe en una GPU, usa paralelismo de datos (DDP) para procesar más ejemplos. Si una secuencia necesita más memoria, divídela con paralelismo de contexto (CP). Prueba la compilación regional cuando las dimensiones sean estables.

<a id="vram-presets"></a>

<details markdown="1">
<summary>Elige una GPU para las 128 escenas (24–141 GB)</summary>

Usa la configuración original de la sección 4 con lote de 1, rango 16, cálculo en BF16 y límite de 1024 tokens. La escena más larga tiene 605 tokens. Para capítulos completos, consulta la sección 7.

- **24 y 32 GB** · Empieza con `24g` o `32g`. En las RTX 3090, 4090 y 5090, con un consumo de VRAM similar, BF16 con intercambio de bloques fue unas cuatro veces más rápido que INT8 con menos intercambios.
- **48 GB** · Usa `48g` para conservar los pesos BF16. Con `48g-int8`, el decodificador se mantuvo en la GPU. Las actualizaciones tardaron la mitad en la L40S y un tercio en la RTX A6000. Comprueba la pérdida de evaluación antes de elegir la precisión.
- **80 y 141 GB** · `80g` deja la tabla de n-gramas en la CPU y mantiene la recomputación de activaciones. En la H200, `141g` aloja todo el modelo en la GPU y desactiva la recomputación.

Reserva **RAM del sistema** para los pesos y los búferes de transferencia. En la 4090, solo la memoria anónima y compartida del contenedor llegó a 93 GiB con `24g` y 74 GiB con `24g-int8`. Añade espacio para la caché de archivos y el sistema operativo. Ambos descargan los 106 GiB del checkpoint.

Elige una opción en `profile`. Ejecuta el comando una vez desde la raíz del repositorio para crear una configuración aparte. Reutiliza el archivo de datos de la sección 3. Hasta 48 GB, conserva la evaluación con datos reservados y omite la vista previa de 256 tokens. Intercambiar pesos por cada token generado puede consumir la mayor parte del tiempo. El script de inferencia de la sección 6 sigue necesitando espacio para el decodificador BF16.

```bash
profile=48g-int8
python - "$profile" <<'PY' &&
from pathlib import Path
import json
import sys

profile = sys.argv[1]
table = dict(musubi_blocks_to_swap=0, ramtorch=True, ramtorch_transformer_percent=0)
int8 = dict(base_model_precision="int8-torchao", quantize_via="pipeline")
profiles = {
    "24g": dict(musubi_blocks_to_swap=32),
    "24g-int8": dict(musubi_blocks_to_swap=28, **int8),
    "32g": dict(musubi_blocks_to_swap=27),
    "32g-int8": dict(musubi_blocks_to_swap=18, **int8),
    "48g": dict(musubi_blocks_to_swap=18),
    "48g-int8": {**table, **int8},
    "80g": table,
    "141g": dict(musubi_blocks_to_swap=0, gradient_checkpointing=False),
}
cfg = json.loads(Path("config/qwen4/config.json").read_text())
cfg.update(profiles[profile])
if profile.startswith(("24g", "32g", "48g")):
    cfg.pop("validation_prompt")
    cfg["validation_preview"] = False
cfg["output_dir"] = "output/qwen4-" + profile
dest = Path("config/qwen4-" + profile)
dest.mkdir()
(dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
simpletuner server --port 8001 --env "qwen4-$profile"
```

En la sección 6, cambia solo la ruta del adaptador de `PeftModel.from_pretrained` a `output/qwen4-<profile>`. Conserva el archivo original del prompt.

</details>

<details markdown="1">
<summary>Compara tiempos y memoria en una GPU</summary>

Medimos las actualizaciones 3–12 del optimizador con las mismas escenas barajadas y `kohaku-fa-auto`. Menos tiempo es mejor. Muestreamos la VRAM cada 0,5 s durante cada ejecución. Los picos breves pueden ser mayores. Compara filas de una misma GPU porque varían la RAM y la velocidad de PCIe. Las pruebas de 12 pasos miden capacidad y velocidad. Solo la H100 y la H200 completaron aquí el tutorial de 128 escenas.

El número tras la precisión es `musubi_blocks_to_swap`. Intercambiar un solo bloque también mueve la tabla de n-gramas de 38,15 GiB a la RAM del sistema. **†** marca las pruebas con `gradient_checkpointing: false`. Las demás mantuvieron la recomputación activada.

En las filas **CPU**, solo la tabla de n-gramas se mueve a la CPU (`ramtorch: true`, `ramtorch_transformer_percent: 0`, cero bloques intercambiados). INT8 usa `int8-torchao` y `quantize_via: "pipeline"`. Qwen4 admite BF16 e INT8 solo para pesos. FP8 y NVFP4 no están disponibles aunque la GPU los admita.

| GPU | Base · bloques | s/actualización | Pico en GiB |
| --- | --- | ---: | ---: |
| 3090 · 24 GB | BF16 · 32 | 16,696 | 18,61 |
| 3090 · 24 GB | INT8 · 28 | 63,266 | 18,67 |
| 4090 · 24 GB | BF16 · 32 | 10,365 | 18,76 |
| 4090 · 24 GB | BF16 · 30 | 9,839 | 21,92 |
| 4090 · 24 GB | INT8 · 28 | 39,739 | 18,82 |
| 5090 · 32 GB | BF16 · 32 | 5,437 | 19,02 |
| 5090 · 32 GB | BF16 · 27 | 4,752 | 26,93 |
| 5090 · 32 GB | BF16 · 25 | 4,499 | 30,10 |
| 5090 · 32 GB | INT8 · 18 | 18,958 | 27,04 |
| RTX A6000 · 48 GB | BF16 · 18 | 14,875 | 40,75 |
| RTX A6000 · 48 GB | BF16 · 23 | 18,594 | 32,84 |
| RTX A6000 · 48 GB | INT8 · 0 (CPU) | 4,927 | 40,17 |
| L40S · 48 GB | BF16 · 18 | 5,823 | 40,93 |
| L40S · 48 GB | INT8 · 9 | 11,482 | 33,98 |
| L40S · 48 GB | INT8 · 4 | 6,731 | 37,96 |
| L40S · 48 GB | INT8 · 0 (CPU) | 2,904 | 40,35 |
| A100 PCIe · 80 GB | BF16 · 1 | 1,798 | 67,64 |
| A100 PCIe · 80 GB | BF16 · 0 (CPU) | 1,263 | 67,78 |
| A100 PCIe · 80 GB | BF16 · 0 (CPU) † | 0,804 | 79,17 |
| H100 · 80 GB | BF16 · 1 | 0,732 | 67,95 |
| H100 · 80 GB | BF16 · 0 (CPU) | 0,580 | 68,01 |
| H100 · 80 GB | BF16 · 0 (CPU) † | 0,356 | 79,17 |
| H200 · 141 GB | BF16 · 0 | 0,517 | 106,15 |
| H200 · 141 GB | BF16 · 0 † | 0,334 | 117,56 |

Los ajustes BF16 dejan unos 5 GiB libres en tarjetas de 24 y 32 GB. Si caben tanto la escena más larga como la evaluación, prueba a bajar `musubi_blocks_to_swap` a 30 en una 4090 o a 25 en una 5090. Ahorramos cerca del 5 % por actualización, pero solo quedaron unos 2 GiB libres.

INT8 tiene un coste inicial. En la RTX A6000, las 12 actualizaciones, con carga, cuantización, guardado y evaluación, tardaron **393 s** con `48g-int8` y **381 s** con `48g`. Las actualizaciones más rápidas de INT8 aportan más en entrenamientos largos.

**Mantén la recomputación con 80 GB.** Sin ella, las pruebas cortas en A100 y H100 llegaron a 79,17 GiB. El intento completo en H100 se detuvo tras dos actualizaciones con un error de cuBLASLt. Con recomputación y solo la tabla de n-gramas en la CPU, `80g` terminó en 162 s, con una media de 0,550 s por actualización y un pico de 68,13 GiB.

En la H200 con todos los pesos en la GPU, desactivar la recomputación redujo el tiempo de la prueba de 12 pasos de 0,517 a 0,334 s por actualización. Las 128 actualizaciones, evaluación y vistas previas tardaron 135 s incluido el arranque del servidor, con los pesos ya descargados. El pico fue de 118,90 GiB. En tarjetas más grandes prueba esta configuración y vuelve a medir al alargar el contexto. Aquí no probamos B200 ni B300.

</details>

<details markdown="1">
<summary>Compara ejecuciones completas en la misma H100</summary>

Repetimos las secciones 4 y 7 en una H100 de 80 GB antes y después de las mejoras. Usamos la semilla 42, rango 16, `kohaku-fa-auto` y los pesos fijados. Omitimos las dos primeras actualizaciones y la 65, que sigue al guardado y la evaluación intermedios. El entrenador calculó la perplejidad sobre los mismos 2035 tokens reservados.

[`bf967fa3f`](https://github.com/bghira/SimpleTuner/commit/bf967fa3fcca3593d9ae91c9564bf8d4e7fcd0c9) → [`b2cb9c84e`](https://github.com/bghira/SimpleTuner/commit/b2cb9c84ebdf294124787e34f06d46e191f50008) · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · TorchAO 0.18.0 · Triton 3.9.0

| Ejecución | Actualizaciones | s/actualización | Pico en GiB | Perplejidad en dev |
| --- | --- | ---: | ---: | ---: |
| Escenas · Antes | 128 | 0,889 | 67,98 | 17,14 |
| Escenas · Después | 128 | 0,702 | 67,95 | 17,07 |
| Capítulos · Antes | 8 | 12,998 | 69,88 | 22,95 |
| Capítulos · Después | 8 | 5,800 | 69,63 | 23,15 |

Desde el arranque del servidor hasta el final, con guardados, evaluación y vistas previas, las escenas tardaron 265 s antes y 230 s después. Repetir el código anterior con la caché caliente llevó 247 s. Los capítulos tardaron 197 s antes y 140 s después. Los totales excluyen la descarga del modelo.

En las 128 escenas, cada actualización tardó **un 21 % menos**. Con los ocho capítulos completos, la misma GPU fue **2,24 veces más rápida**. La perplejidad cambió en sentidos opuestos. Una sola semilla y un conjunto de evaluación pequeño no bastan para afirmar que la escritura mejoró.

También recargamos los dos adaptadores de escenas con el script SDPA de la sección 6. Las respuestas del modelo base coincidieron en los tres prompts. En la escena del telegrama, el adaptador anterior copió el inicio. El nuevo empezó con diálogo. Al recargarlos, la perplejidad de evaluación fue de 17,21 y 17,05, respectivamente. Mantén los mismos ajustes de inferencia al comparar checkpoints.

</details>

<a id="checkpointing-8k"></a>

**8K en BF16 con una GPU.** En una H100 de 80 GB, ahorra VRAM guardando en la CPU las entradas que necesita el checkpointing. En una H200 de 141 GB, aplicar checkpointing a tres de cada ocho capas aumentó el rendimiento un **19,2%** frente a hacerlo en todas las capas. El pico de memoria asignada subió **53,29 GiB**.

<details markdown="1">
<summary>Elige una estrategia de checkpointing para 8192 tokens</summary>

Medimos directamente el modelo de entrenamiento de Qwen4 con un pasaje de [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) de 8192 tokens por actualización. Usamos LoRA en BF16 (rango y alfa 8), AdamW fusionado y compilación regional con Inductor y `kohaku-fa-auto`. Tras tres actualizaciones de calentamiento, medimos 16 consecutivas con pasajes distintos. Las tablas muestran el tiempo medio por actualización, el total de tokens de entrada dividido por el tiempo transcurrido y los picos de memoria de PyTorch. Se excluyen la carga, la compilación, la evaluación y el guardado.

| GPU y checkpointing | ms/actualización | Tokens de entrada/s | Asignada (GiB) | Reservada (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · `unsloth`, todas las capas | 1321,4 | 6199 | 70,72 | 71,90 |
| H200 · `torch`, todas las capas | 1012,8 | 8088 | 79,43 | 79,77 |
| H200 · `torch`, las 3 primeras de cada 8 capas | 849,7 | 9641 | 132,72 | 132,99 |

Para **una H200**, incorpora estos campos a la configuración de la sección 4. Usa un directorio de salida nuevo y ejemplos lo bastante largos para llenar el contexto.

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "tokenizer_max_length": 8192,
  "attention_mechanism": "kohaku-fa-auto",
  "ramtorch": true,
  "ramtorch_target_modules": "model.language_model.layers.*",
  "ramtorch_transformer_percent": 0,
  "musubi_blocks_to_swap": 0,
  "gradient_checkpointing": true,
  "gradient_checkpointing_backend": "torch",
  "gradient_checkpointing_interval": 3,
  "gradient_checkpointing_segment_stride": 8,
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

Para **una H100**, cambia `gradient_checkpointing_backend` a `unsloth` y elimina `gradient_checkpointing_interval` y `gradient_checkpointing_segment_stride`. Así usas el mecanismo de SimpleTuner para transferir activaciones a la CPU. Si la estrategia de 3 de cada 8 capas agota la memoria de la H200, elimina esos dos campos y mantén `torch`.

**¿Por qué tres de cada ocho?** Qwen4 usa atención indexada cada cuatro capas. Al aplicar checkpointing a las capas 1–3, 9–11 y así sucesivamente, se recalculan 15 de las 40 capas y se conservan las activaciones de todas las capas de atención indexada. En una traza aparte, el número de lanzamientos de kernels se mantuvo en 4558 en la pasada hacia delante y bajó de 7572 a 4507 en la retropropagación.

**¿Cuánto se ganó con la compilación regional?** En otra prueba en H200 con los pesos del adaptador fijos y checkpointing en todas las capas, la mediana de ocho actualizaciones bajó de 1863 ms en modo eager a 1005 ms con compilación regional. La estrategia de 3 de cada 8 capas agotó la memoria en modo eager. Consulta [otras estrategias probadas con SDPA nativo](../experimental/SEGMENTED_CHECKPOINTING.es.md#qwen4).

**¿Qué tensores se transfieren?** La tabla congelada de n-gramas de 38,15 GiB permanece en la CPU. A 8K, la capa 2 lee 32 MiB de filas en la pasada hacia delante y vuelve a leerlas al recalcularla. Los demás pesos del decodificador permanecen en la GPU. Las transferencias de mayor tamaño en la H100 recuperan las entradas de capa guardadas para la retropropagación. Dynamo no registró interrupciones del grafo en las regiones compiladas del decodificador, incluida la consulta en la CPU.

Usamos PyTorch 2.15.0+cu132, Transformers 5.27.1 y PEFT 0.22.0 con `TORCH_BLAS_PREFER_CUBLASLT=1` y `PYTORCH_ALLOC_CONF=expandable_segments:True`.

</details>

<details markdown="1">
<summary>Probar la precarga, el recálculo selectivo o la descarga de activaciones intermedias</summary>

**Ajustes del entrenador.** Estas opciones requieren los [cambios para las activaciones de Qwen4](https://github.com/bghira/SimpleTuner/pull/4035). Parte de la configuración anterior para tu GPU. Con el código integrado en el modelo, cronometramos otras 16 actualizaciones por configuración. Al inicio, el entrenador prueba la precarga y la mantiene si el tiempo conjunto de las pasadas hacia delante y hacia atrás baja más de un 2 %.

- **H100.** Activa `gradient_checkpointing_offload_prefetch` con `true`. El rendimiento subió de 6126 a 7179 tokens de entrada/s con 70,72 GiB asignados. Si tienes VRAM suficiente, prueba `qwen4_keep_indexed_layers` con `4`. Con `5` alcanzamos 7285 tokens/s y 77,27 GiB reservados, con poco margen libre.
- **H200, máximo rendimiento.** Elimina `gradient_checkpointing_interval` y `gradient_checkpointing_segment_stride`. Asigna `false` a `gradient_checkpointing`, `20` a `qwen4_gdn_budget_layers` y `0.60` a `qwen4_gdn_memory_budget`. Medimos 10 041 tokens/s con 133,11 GiB asignados, frente a 9666 tokens/s al guardar puntos de control en 3 de cada 8 capas.
- **H200, menor consumo de VRAM.** Mantén el esquema de 3 de cada 8 capas. Asigna `36` a `qwen4_offload_intermediate_layers` y `true` a `gradient_checkpointing_offload_prefetch`. Mover a la CPU algunas activaciones entre segmentos redujo el pico de memoria asignada de 132,72 a 124,47 GiB con 9538 tokens/s.

**Experimentos originales.** La tabla muestra las 16 actualizaciones medidas con cada prototipo original. Ahora el entrenador deja que PyTorch reutilice memoria en el flujo CUDA que consume los datos para que los búferes de restauración puedan cambiar de tamaño.

| GPU y prototipo | ms/actualización | Tokens de entrada/s | Asignada (GiB) | Reservada (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · Precarga de entradas de checkpointing | 1143,2 | 7166 | 70,72 | 73,93 |
| H100 · Precarga y activaciones guardadas de 4 capas | 1109,0 | 7387 | 74,96 | 77,84 |
| H100 · Dos búferes de recuperación y activaciones guardadas de 5 capas | 1094,4 | 7485 | 76,81 | 77,86 |
| H200 · Presupuesto de memoria en 20 capas de Gated DeltaNet | 818,6 | 10 007 | 133,11 | 133,40 |

**H100.** Asignar una etiqueta estable a cada punto de control permitió a SimpleTuner aprender qué entrada precargar a continuación. En otra traza, el **93,3%** del tiempo de las 38 transferencias de vuelta a la GPU de 256 MiB cada una (9,5 GiB) coincidió con el cómputo en la GPU, frente al 0% inicial. Ambas ejecuciones lanzaron 12 132 kernels. Solo la precarga aumentó el rendimiento un **15,6%** con el mismo pico de memoria asignada.

Conservamos las activaciones de las capas de atención indexada 28, 32, 36 y 40. Otro prototipo añadió la capa 24 y alternó entre dos búferes de GPU para recuperar las entradas. Esta versión superó en un **20,7%** el rendimiento de referencia de la H100. En ocho actualizaciones en las mismas condiciones, reutilizar los búferes eliminó 16 reintentos de asignación de memoria. Al añadir una sexta capa se agotó la memoria.

**H200.** Desactivamos el checkpointing de capas completas y dejamos que Inductor eligiera qué tensores intermedios recalcular en 20 capas de Gated DeltaNet. Con un [presupuesto regional de memoria para activaciones](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/graph.py#L574-L644) de `0.60`, los tensores intermedios guardados por capa afectada pasaron de 3105 a 671 MiB. El rendimiento subió un **3,8%** frente a la estrategia de 3 de cada 8 capas.

Otro prototipo para H200 mantuvo la estrategia de 3 de cada 8 capas y transfirió a la CPU algunas activaciones de MoE y Gated DeltaNet. Al comparar las mismas ocho entradas, el pico de memoria asignada bajó **8,06 GiB** y la mediana del tiempo por actualización subió de 841 a 849 ms.

Fijamos los pesos del adaptador y comparamos cada variante con el checkpointing en todas las capas en la misma GPU. Las pérdidas coincidieron en las ocho entradas. Los gradientes variaron ligeramente. Antes de un entrenamiento largo, compara la pérdida en datos reservados y los textos generados con tus propios ejemplos.

</details>

**Pruebas de contexto largo.** Las tablas indican **tokens de entrada/s entre todas las GPU** y **pico de memoria en GiB en la GPU con mayor uso**. Estas pruebas breves de LoRA de rango 8 usaron texto sintético repetido. Úsalas para elegir un punto de partida y mide la velocidad y la pérdida en datos reservados de tu conjunto. La sección 9 usa otra prueba de rango 16.

<details markdown="1">
<summary>Entrena con secuencias de 32K a 128K tokens en H200</summary>

Para 32K en cuatro H200, combina estos campos con la configuración de la sección 4. Usa un directorio de salida nuevo y ejemplos de esa longitud. Aumentar `tokenizer_max_length` solo eleva el límite. Para 64K o 128K, usa `65536` o `131072`. Comprueba la validación por separado porque se ejecuta en una sola GPU.

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "attention_mechanism": "diffusers",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 32768,
  "num_processes": 4,
  "context_parallel_size": 4,
  "context_parallel_comm_strategy": "allgather",
  "musubi_blocks_to_swap": 1
}
```

Ambas columnas usan ejecución directa (eager), el cálculo recurrente fusionado de Gated DeltaNet y un bloque intercambiado. La tabla de n-gramas permanece en la RAM del sistema. La última columna muestra el pico con la carga equilibrada.

| Contexto | GPU | Orden inicial | Equilibrado | Mejora | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 1 | 1915 | — | — | 127,48 |
| 32K | 2 | 3014 | 3638 | +20,7% | 98,73 |
| 32K | 4 | 5283 | 6608 | +25,1% | 84,05 |
| 64K | 4 | 3415 | 4881 | +42,9% | 100,01 |
| 128K | 4 | 1990 | 3072 | +54,4% | 131,89 |

Con 32K, cuatro GPU procesan una secuencia **3,45 veces** más rápido que una. SimpleTuner empareja automáticamente consultas iniciales y finales cuando el dropout de atención es cero y cada mitad del fragmento de CP contiene bloques completos de 512 tokens. En otra medición de 32K con todos los pesos en GPU, los tiempos de atención de los cuatro procesos pasaron de 0,55–3,20 s a 1,87 s cada uno. El proceso 0 pasó de 2,97 a 0,10 s en NCCL.

</details>

<details markdown="1">
<summary>Elige entre más ejemplos y un contexto más largo</summary>

Con cuatro GPU, un ejemplo por réplica y sin acumulación, pon `context_parallel_size` en `1` para cuatro ejemplos independientes, en `2` para dos ejemplos o en `4` para un ejemplo. Ten en cuenta el lote global al comparar actualizaciones.

| 4 × H200, 32K | Ejemplos/paso | Bloques intercambiados | Tokens/s | GiB |
| --- | ---: | ---: | ---: | ---: |
| DDP | 4 | 1 | 7640 | 128,34 |
| CP4 | 1 | 1 | 6608 | 84,05 |
| 2 × CP2 | 2 | 0 | 6072 | 138,96 |
| División secuencial (prototipo) | 2 | 0 | 3862 | 114,69 |

DDP alcanzó 3,99 veces el rendimiento de una GPU procesando cuatro veces más ejemplos. Las dos últimas filas usan el mismo lote global, todos los pesos en GPU y el orden inicial de consultas. El prototipo repartió 20 capas por GPU en cada pareja. Transfirió 1 GiB de activaciones entre etapas y devolvió los gradientes. Solo ejecutó una etapa a la vez. Esta distribución no está disponible en el entrenador.

</details>

<details markdown="1">
<summary>Elige qué descargar a la CPU en una H100 de 80 GB</summary>

Para 8K en BF16, prueba a mantener en la CPU solo la tabla de n-gramas congelada (38,15 GiB). Incorpora estos ajustes a la sección 4. El backend de checkpointing `unsloth` lleva a la CPU las activaciones guardadas. El entrenamiento sigue en SimpleTuner.

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "attention_mechanism": "diffusers",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 8192,
  "gradient_checkpointing_backend": "unsloth",
  "musubi_blocks_to_swap": 0,
  "ramtorch": true,
  "ramtorch_target_modules": "model.language_model.layers.*",
  "ramtorch_transformer_percent": 0
}
```

Usa `100` en `ramtorch_transformer_percent` para transferir las 602 proyecciones compatibles (3,32 GiB). Los expertos BF16 empaquetados siguen ocupando unos 60 GiB en la GPU. Para mover bloques completos, desactiva `ramtorch` y pon `musubi_blocks_to_swap` en `4`.

| Contexto | Pesos | En CPU | Checkpointing | Tokens/s | GiB |
| --- | --- | --- | --- | ---: | ---: |
| 4K | BF16 | Solo tabla | torch | 1231 | 74,76 |
| 4K | BF16 | Musubi × 4 | torch | 1062 | 70,02 |
| 8K | BF16 | RamTorch 100% | torch | Sin memoria | — |
| 8K | BF16 | Musubi × 4 | torch | 899 | 77,89 |
| 8K | BF16 | Solo tabla | unsloth | 941 | 74,54 |
| 8K | BF16 | RamTorch 100% | unsloth | 894 | 74,49 |
| 8K | BF16 | Musubi × 4 | unsloth | 876 | 68,85 |
| 12K | BF16 | RamTorch 100% | unsloth | 738 | 78,17 |
| 8K | INT8 | RamTorch 100% | torch | 815 | 53,90 |
| 8K | INT8 | Musubi × 4 | torch | 604 | 52,23 |

Las pruebas INT8 usaron `base_model_precision` = `int8-torchao` y `quantize_via` = `pipeline`. Ambas guardaron adaptadores. El redondeo durante la descuantización puede cambiar las actualizaciones. Comprueba la pérdida en datos reservados antes de un entrenamiento largo.

En ocho pasos a 4K, aprender el orden de ejecución del decodificador redujo las precargas sin usar de 1,91 a 0,18 GiB y las transferencias bajo demanda del pase hacia delante de 7,52 a 3,69 GiB. Con varias GPU, revisa el espacio libre en `/dev/shm`. Si falta espacio, amplíalo o usa `SIMPLETUNER_RAMTORCH_SHARED_PARAMETERS=0` para mantener una copia en CPU por proceso. En una prueba de RamTorch a 8K en dos H200, desactivar los pesos compartidos permitió usar CP2 a 1398 tokens/s (pico de 76,92 GiB) en un contenedor con solo 64 MiB de memoria compartida.

</details>

<details markdown="1">
<summary>Decide cuándo compensa la compilación regional</summary>

Mide el primer paso por separado. Si las secuencias tienen longitudes repetidas, incorpora estos ajustes a una configuración que ya funcione en modo eager. Cambia `dynamo_wrapper` a `python` para comparar los wrappers.

```json
{
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

| Equipo a 32K | Modo | Paso 1 (s) | Pasos siguientes (s) | Tokens/s | GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 × H100 | Eager | 42,84 | 18,98 | 1727 | 40,2 |
| 2 × H100 | Python | 48,20 | 16,06 | 2041 | 45,3 |
| 2 × H100 | C++ | 48,22 | 15,92 | 2058 | 40,2 |
| 4 × H200 | Eager | 6,85 | 4,71 | 6957 | 123,8 |
| 4 × H200 | C++ | 108,88 | 3,36 | 9761 | 124,2 |

Compara filas del mismo hardware. Las H100 usaron caché caliente, CP2, 39 bloques intercambiados y el orden inicial de consultas. Las H200 usaron caché fría, CP4, consultas equilibradas y todos los pesos en GPU. C++ ahorró unos 1,35 s por paso posterior en H200. A ese ritmo hacen falta unos 76 pasos más para recuperar los 102 s adicionales del primero.

Para reproducir las filas de H200 con el compilador, pon `musubi_blocks_to_swap` en `0` y deja `ramtorch` desactivado. El ejemplo anterior de 32K intercambia un bloque y ahorra unos 40 GiB por GPU en modo eager.

Ningún wrapper registró interrupciones del grafo. Tras cuatro actualizaciones en H200, la similitud coseno entre las matrices B de LoRA en modo eager y en C++ fue de 0,788. Los pesos finitos por sí solos no demuestran que la convergencia sea equivalente. Compara la pérdida en datos reservados y las generaciones con el mismo número de tokens de entrenamiento.

</details>

<details markdown="1">
<summary>Compara H100 y H200 con la misma descarga a CPU</summary>

Estas mediciones de referencia usaron la implementación inicial de CP, ejecución eager y 39 bloques intercambiados. En cada fila todas las GPU procesan una sola secuencia. Las cifras incluyen la transferencia de pesos. Una H100 se quedó sin memoria a 64K y dos a 128K.

| Contexto | GPU | H100 tokens/s | H200 tokens/s | Mejora en H200 |
| --- | ---: | ---: | ---: | ---: |
| 32K | 1 | 370 | 466 | +26,2% |
| 32K | 2 | 568 | 710 | +24,8% |
| 32K | 4 | 835 | 1000 | +19,8% |
| 64K | 4 | 589 | 751 | +27,5% |
| 128K | 4 | 375 | 482 | +28,4% |

Dos H100 alcanzaron 376 tokens/s a 64K (71,88 GiB por GPU). A 128K, cuatro H100 llegaron a un pico de 73,67 GiB por GPU.

A 32K en cuatro H100, reducir a 12 los bloques intercambiados subió el rendimiento de 835 a 918 tokens/s y el pico de 25,85 a 68,57 GiB. Con 39 bloques, intervalo de checkpointing 7 y paso de segmento 8, se usaron 42,47 GiB a 829 tokens/s. Con intervalo 2 y paso 4 se agotó la memoria. Usa primero la VRAM libre para mantener más pesos en GPU.

En cuatro H200 a 32K con 39 bloques intercambiados, la operación recurrente fusionada por sí sola elevó el rendimiento de 1000 a 2887 tokens/s. Mantener todos los pesos en GPU lo elevó a 5546 antes de equilibrar las consultas. Una sola H200 necesitó descargar pesos a la CPU incluso a 32K.

</details>

<details markdown="1">
<summary>Por qué Gated DeltaNet conserva el estado recurrente en FP32</summary>

En una H100 con 32K y 39 bloques intercambiados, la operación recurrente fusionada subió el rendimiento del entrenamiento de 370 a 1334 tokens/s. La tabla aísla una operación de Gated DeltaNet con ocho cabezas de valor, incluidos los pases hacia delante y hacia atrás. La salida en modo eager y los cinco gradientes de entrada coincidieron bit a bit con Transformers.

| Contexto | Transformers (ms) | Fusionada (ms) | Aceleración |
| --- | ---: | ---: | ---: |
| 8K | 96,33 | 5,25 | 18,4× |
| 32K | 658,16 | 19,04 | 34,6× |
| 64K | 2193,11 | 37,28 | 58,8× |
| 128K | 7946,59 | 73,56 | 108,0× |

Con una entrada de 32K, la operación fusionada redujo el grafo de cómputo recurrente de 8269 nodos a 79. Con Inductor y C++, la operación aislada a 128K tardó 49,66 ms.

El kernel usa productos de matrices en BF16 y estado en FP32. Simulamos el redondeo del estado cada 64 tokens con activaciones reales de la primera capa a 32K y un gradiente entrante fijo. Se muestran errores L2 relativos respecto a FP32. La última columna indica el mayor de los cinco errores de gradiente de entrada.

| Estado | Error de salida | Error máximo de gradiente |
| --- | ---: | ---: |
| FP32 | 0% | 0% |
| BF16, al más cercano | 3,99% | 5,39% |
| BF16, estocástico | 0,81% | 4,99% |
| BF16, compensación de Kahan | 0,21% | 1,28% |
| INT8, por columna | 8,55% | 30,40% |

El entrenamiento siempre usa el estado en FP32. Cuantizar solo los pesos a INT8 conserva ese estado.

</details>

<details markdown="1">
<summary>Cómo reproducir las pruebas de contexto largo con SDPA nativo</summary>

Las pruebas usaron `Qwen/Qwen4-35B-A3B`, cálculo BF16, LoRA de rango y alfa 8, AdamW, SDPA nativo de PyTorch, un ejemplo por réplica y un paso de acumulación. Salvo indicación contraria, se aplicó checkpointing completo de activaciones. Los ejemplos repiten un pasaje corto hasta alcanzar la longitud exacta. 32K equivale a 32 768 tokens, incluida la instrucción.

**Hardware y software de las pruebas de contexto largo** · H100 80 GB · H200 141 GB · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · PEFT 0.22.0

Los ejemplos de contexto largo usan `diffusers` en `attention_mechanism` para medir siempre SDPA nativo. Con CP, `kohaku-fa-auto` también selecciona SDPA nativo. La comparación de entrenadores a 8K de la sección 9 usa selección automática de CuTe.

Descarta el primer paso y divide los tokens de entrada totales por el tiempo total de los pasos medidos. Cuenta cada secuencia una sola vez entre los procesos de CP. Medimos dos o tres pasos más y muestreamos la memoria cada uno o dos segundos. Los picos breves pueden ser mayores. Se excluyen la carga, el guardado y la evaluación. Repite con ejemplos reales porque el texto influye en la selección de expertos.

</details>

<a id="8-compara-opciones-de-entrenamiento-de-qwen4"></a>

## 9. Compara opciones de entrenamiento de Qwen4

Una H100 de 80 GB, las 40 capas, LoRA BF16 de rango 16, lote de uno, 8192 tokens de entrada, AdamW fusionado y tabla de n-gramas congelada en CPU. Se usaron las mismas secuencias pretokenizadas. Se indica la mediana de rendimiento de siete pasos tras dos de calentamiento y la memoria máxima asignada por PyTorch incluido el calentamiento (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| Entrenador | Flujo para Qwen4 | Tokens de entrada/s | Pico asignado |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA, LoKr, INT8, métricas de evaluación y respuestas en directo | 8056 | 77,73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | Kernels LoRA optimizados y un modelo de entrenamiento independiente de 4 bits | 8109 | 72,98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | Entrenadores Python para SFT y [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | Recetas YAML para QLoRA de texto y visión | — | — |

SimpleTuner usó compilación regional y selección automática de CuTe. Unsloth 2026.12.11 usó recálculo. En esta prueba corta Unsloth fue un 0,7 % más rápido y usó 4,75 GiB menos. Los tiempos excluyen carga, preparación, compilación inicial, guardado y evaluación. La raya indica que falta una medición equivalente. Los resultados no predicen la convergencia ni el tiempo total.

<a id="9-resolucion-de-problemas"></a>

## 10. Resolución de problemas

| Síntoma | Qué revisar |
| --- | --- |
| Registro demasiado largo | Revisa la línea indicada. Acórtala o reduce los fotogramas antes de elevar el límite. |
| Sin tokens supervisados | Comprueba que haya una respuesta no vacía del asistente y que los turnos estén en orden. |
| Memoria insuficiente al inicio | Revisa la ubicación de los pesos. Reducir el contexto ahorra memoria de activaciones después de cargar. |
| Falla la carga del adaptador | Comprueba los dos archivos PEFT, la revisión base y el tipo de adaptador. LoKr usa otro cargador. |

[DATALOADER](../DATALOADER.es.md) · [OPTIONS](../OPTIONS.es.md) · [API](../api/TUTORIAL.es.md)
