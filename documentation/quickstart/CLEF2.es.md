# Clasifica solicitudes de soporte con Clef-2

[Cloudflare/clef-2](https://huggingface.co/Cloudflare/clef-2) puntúa las opciones de todas las preguntas en una sola pasada. Este ejemplo asigna un equipo de soporte y marca las solicitudes urgentes. Los dos registros de entrenamiento y uno de evaluación permiten comprobar la configuración. Usa más ejemplos para medir la calidad.

Tras la [instalación](../INSTALL.es.md), reserva unos 106 GiB de disco para la versión BF16 y espacio adicional para los puntos de control. Ambos modos cargan la base Qwen4-35B-A3B MoE y la cabeza conjunta de 109 millones de parámetros. El intercambio de bloques mantiene la tabla de n-gramas en la RAM del equipo. Revisa el código de la versión fijada antes de activar `trust_remote_code`.

## 1. Prepara los registros

En la raíz del repositorio, crea `config/clef2` y las dos carpetas de datos. Guarda las líneas siguientes en los archivos indicados. La búsqueda de JSONL es recursiva, así que deja la carpeta de evaluación fuera de la de entrenamiento.

`data/clef2/train/tickets.jsonl`

```jsonl
{"state":"Please send a copy of my invoice.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
{"state":"Our service is down for everyone.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"support","urgent":true}}
```

`data/clef2/dev/tickets.jsonl`

```jsonl
{"state":"Can I get the invoice for July?","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
```

Usa un ID de opción para `choice`, un booleano para `noul` y un índice desde cero para `score`. Etiqueta al menos una pregunta por fila. Las demás aportan contexto. Consulta [registros de decisión](../DATALOADER.es.md#decision) para imágenes, vídeos y etiquetas parciales.

## 2. Elige qué entrenar

Guarda estos dos archivos. En la WebUI, elige **Clef-2 → Decision head only**, añade ambos conjuntos de decisiones y selecciona `dev` en **Validation → Held-out decision datasets**.

`config/clef2/multidatabackend.json`

```json
[
  {
    "id": "train",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/clef2/train"
  },
  {
    "id": "dev",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/clef2/dev"
  }
]
```

`config/clef2/config.json`

```json
{
  "model_family": "clef2",
  "model_flavour": "base",
  "pretrained_model_name_or_path": "Cloudflare/clef-2",
  "trust_remote_code": true,
  "model_type": "full",
  "data_backend_config": "config/clef2/multidatabackend.json",
  "output_dir": "output/clef2",
  "mixed_precision": "bf16",
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "gradient_checkpointing": true,
  "musubi_blocks_to_swap": 1,
  "tokenizer_max_length": 512,
  "optimizer": "torch-adamw",
  "learning_rate": 0.00002,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 1,
  "max_train_steps": 0,
  "checkpoint_step_interval": 2,
  "eval_dataset_id": [
    "dev"
  ],
  "eval_steps_interval": 1,
  "num_eval_images": 1,
  "tracker_project_name": "clef2-tickets",
  "report_to": "none",
  "seed": 42
}
```

`full` solo actualiza la cabeza conjunta. Para **Qwen4 backbone adapters**, cambia las claves siguientes y usa otra carpeta de salida. La cabeza queda congelada. También se aplican los [ajustes de memoria de Qwen4](QWEN4.es.md#performance-tuning). Para entrenar LoKr, define `lora_type` como `lycoris` e indica el archivo JSON de LoKr en `lycoris_config`.

```json
{
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "output_dir": "output/clef2-lora"
}
```

## 3. Ejecuta y evalúa

Inicia el servidor desde la raíz del repositorio. Consulta el progreso en la WebUI o realiza las dos peticiones en otra terminal.

```bash
simpletuner server --port 8001 --env clef2
```

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

`loss/val/dev` y `eval/decision_accuracy/dev` promedian las preguntas etiquetadas de cada registro y después dan el mismo peso a cada registro. Para reanudar, conserva el modo, los datos, el muestreo y la distribución de procesos y establece `resume_from_checkpoint` en `latest`.

## 4. Vuelve a cargar el resultado

Si `load_release_model` de Cloudflare indica que falta `xgrammar`, ejecuta `python -m pip install xgrammar` en tu entorno de inferencia. El cargador de Qwen4 de SimpleTuner permite entrenar sin este paquete.

Usa la misma [versión y el mismo cargador](https://huggingface.co/Cloudflare/clef-2#usage) para obtener `model` y `processor`. Para la cabeza, carga los pesos exportados en `model.head`. El archivo `joint_head_config.json` se encuentra en la misma carpeta.

```python
from safetensors.torch import load_file

model.head.load_state_dict(load_file("output/clef2/pipeline/joint_head.safetensors"), strict=True)
```

Para PEFT LoRA, conserva la cabeza original y aplica el adaptador a la base. Para LoKr, consulta el README exportado y `lycoris_config.json`.

```python
model.language_model.load_adapter("output/clef2-lora")
```
