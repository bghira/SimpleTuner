# Enseña a Qwen4 a continuar una escena

¿Qué haría un jugador si heredara la casa de empeños que guarda su reloj? Darás el mismo inicio a [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) antes y después de ajustar una LoRA con narrativa en inglés. También medirás cómo predice pasajes de una autora excluida del ajuste.

El **ajuste supervisado** entrena las respuestas y el **preentrenamiento continuado** usa texto sin formato. Ambos predicen el siguiente token. SimpleTuner actualiza adaptadores PEFT LoRA o LyCORIS LoKr y mantiene fija la base. Esta integración excluye el entrenamiento de todos los pesos y el preentrenamiento desde cero.

## 1. Calcula la memoria e instala

El [modelo](https://huggingface.co/blog/qwen4) tiene unos 35 mil millones de parámetros principales y otros 20,5 mil millones en una tabla de n-gramas. Reserva unos 106 GiB de disco para la revisión elegida, más espacio para cachés y puntos de control. Usamos una H100 de 80 GB con pesos BF16, la tabla congelada en la RAM del sistema e intercambio de un bloque del decodificador. Deja RAM suficiente para la carga. La sección 7 ofrece otras opciones.

Usa la versión con el [script de preparación](https://github.com/bghira/SimpleTuner/pull/3989). Si sigue en revisión, ejecuta `git fetch origin pull/3989/head` y `git switch --detach FETCH_HEAD` justo después de `cd SimpleTuner`. Estos comandos son para Linux con un controlador compatible con CUDA 13.2. Consulta la [instalación](../INSTALL.es.md) para otras plataformas. Trabaja desde la raíz del repositorio.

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
