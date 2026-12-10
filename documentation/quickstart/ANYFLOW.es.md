# Guía rápida de continuación AnyFlow

Esta guía muestra cómo continuar el objetivo de entrenamiento AnyFlow en un dataset Wan downstream. Para la explicación general, consulta [AnyFlow](../experimental/ANYFLOW.es.md).

Los checkpoints públicos de NVIDIA AnyFlow son pipelines Diffusers completos con pesos completos del transformer, no adaptadores LoRA. No apuntes `init_lora` a esos repositorios. Usa `init_lora` solo cuando tengas un archivo o repositorio LoRA compatible con SimpleTuner.

## Qué checkpoint usar

Usa los checkpoints AnyFlow T2V bidireccionales como transformer preentrenado:

- `nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers`
- `nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers`

Mantén el checkpoint Wan original para text encoder, tokenizer, VAE y scheduler:

- `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`
- `Wan-AI/Wan2.1-T2V-14B-Diffusers`

Los checkpoints FAR (`nvidia/AnyFlow-FAR-*`) usan una arquitectura causal AnyFlow y no son el objetivo de esta guía de SimpleTuner.

## Config de ejemplo

Empieza con la configuración normal de Wan y cambia los campos de modelo y destilación:

```json
{
  "model_family": "wan",
  "model_type": "lora",
  "pretrained_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_t5_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_vae_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_transformer_model_name_or_path": "nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_transformer_subfolder": "transformer",
  "data_backend_config": "config/wan/multidatabackend.json",
  "output_dir": "output/wan-anyflow-lora",
  "lora_rank": 32,
  "lora_alpha": 32,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "learning_rate": 0.0001,
  "max_train_steps": 1000,
  "distillation_method": "anyflow",
  "distillation_config": {
    "anyflow": {
      "stage": "forward",
      "diffusion_ratio": 0.5,
      "consistency_ratio": 0.25,
      "central_difference_epsilon": 0.005,
      "gate_value": 0.25,
      "deltatime_type": "r",
      "loss_weight": 1.0
    }
  }
}
```

Ejecuta el entrenamiento desde el directorio de SimpleTuner:

```bash
simpletuner train
```

El LoRA resultante continúa desde el transformer AnyFlow destilado y mantiene activo el objetivo AnyFlow durante el fine-tuning.

## Si tienes un LoRA AnyFlow

Si se publica por separado un LoRA AnyFlow extraído, usa el checkpoint Wan original y carga el adaptador con `init_lora`:

```json
{
  "model_family": "wan",
  "model_type": "lora",
  "pretrained_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_t5_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_vae_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "init_lora": "your-org/anyflow-wan21-1.3b-lora",
  "lora_rank": 32,
  "lora_alpha": 32,
  "distillation_method": "anyflow"
}
```

El rank y los módulos target deben coincidir con el adaptador publicado. Un checkpoint transformer completo no es un valor válido para `init_lora`.

## Sobre extraer un LoRA

Extraer un LoRA desde un transformer AnyFlow completo es posible en principio, pero es un proyecto de conversión. SimpleTuner incluye scripts experimentales:

```bash
python scripts/extract_peft_lora.py \
  Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers \
  output/anyflow-wan21-1.3b-r32.safetensors \
  --rank 32
```

Para LyCORIS/LoCon, usa `scripts/extract_lycoris_adapter.py` con los mismos argumentos y `--algo locon`.

La conversión carga el transformer Wan base y el AnyFlow, calcula deltas de pesos compatibles, factoriza esos deltas en matrices LoRA de bajo rango, guarda un adaptador compatible y valida el resultado.

Es una aproximación dependiente del rank. El target por defecto coincide con los defaults PEFT de Wan en SimpleTuner (`to_q,to_k,to_v,to_out.0`). Usa `--target-modules all-linear` solo si la configuración downstream apunta a los mismos módulos.

## Límites actuales

- La licencia pública de los modelos NVIDIA AnyFlow es no comercial; revisa la model card antes de publicar adaptadores derivados.
- La validación AnyFlow está conectada mediante el hook de scheduler del distiller para pipelines registrados con soporte FlowMap. Las rutas de validación custom o externas aún deben pasar `r_timestep` o `timestep_r` al componente del modelo.
- La etapa on-policy actualmente requiere un LoRA PEFT estándar para que su discriminador pueda compartir el transformer base congelado.

## AnyFlow 2 · Destilación de trayectorias

Parte de una configuración de imagen, vídeo o audio que funcione con tu modelo y variante. Selecciona `distillation_method=anyflow2` y elimina las opciones `stage` y `deltatime_type` de v1. Conserva el cargador de datos nativo con sus referencias, máscaras de edición, fotogramas clave y condiciones de voz o música. Omite `data_free_latent_shape` para estos modelos.

```json
{
  "distillation_method": "anyflow2",
  "validation_guidance": 1.0,
  "validation_num_inference_steps": 4,
  "distillation_config": {
    "anyflow2": {"rollout_step_choices": [4], "guidance_scale": 1.0}
  }
}
```

La validación de SimpleTuner activa automáticamente el cabezal de intervalo. Si llamas directamente a un pipeline nativo con el cabezal entrenado y el planificador instalados, ejecuta la llamada dentro de `with pipe.scheduler.prediction_context():`.

### Wan T2V / Anima

La receta de Wan usa un lote global de 16, guía del profesor 5 y cuatro pasos de inferencia con guía 1. Convierte el checkpoint EMA publicado y usa el archivo resultante como `init_lora` con la base 14B original. Anima comienza con sus propios pesos.

```bash
python scripts/convert_anyflow2_wan.py AnyFlow2-Wan2.1-T2V-14B-4step.pt wan-anyflow2.safetensors
```

Usa el ejemplo de tu familia de modelos. Los adaptadores exportados guardan el número de bases, el desplazamiento y la escala del último paso.

- `wan/t2v-480p-14b-2.1/default/anyflow2.peft-lora`
- `anima/base-v1.0/default/anyflow2.peft-lora`

Apunta `data_backend_config` al archivo `dataloader.json` copiado y configura `instance_data_dir` con la ruta de tus subtítulos. Los cuatro textos JSONL incluidos sirven para probar la configuración. El ejemplo de Wan usa una muestra por rol y por proceso. Para el lote global de referencia de 16, usa 16 procesos de paralelismo de datos o ajusta el lote local y la acumulación. Cada optimizador consume su propio lote.
