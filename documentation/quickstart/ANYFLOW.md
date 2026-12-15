# AnyFlow Continuation Quickstart

This guide is for continuing the AnyFlow training objective on a downstream Wan dataset. For the implementation overview, see [AnyFlow](../experimental/ANYFLOW.md).

The public NVIDIA AnyFlow checkpoints are full Diffusers pipelines with full transformer weights, not LoRA adapters. Do not point `init_lora` at those repositories. Use `init_lora` only when you have an actual SimpleTuner-compatible LoRA file or repository.

## Which Checkpoint To Use

Use the bidirectional T2V AnyFlow checkpoints as the pretrained transformer:

- `nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers`
- `nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers`

Keep the original Wan checkpoint as the source for the text encoder, tokenizer, VAE, and scheduler:

- `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`
- `Wan-AI/Wan2.1-T2V-14B-Diffusers`

The FAR checkpoints (`nvidia/AnyFlow-FAR-*`) use a causal AnyFlow transformer architecture and are not the target of this SimpleTuner quickstart.

## Example Config

Start from the normal Wan quickstart config, then change the model and distillation fields:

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

Run training from the SimpleTuner directory:

```bash
simpletuner train
```

The resulting LoRA continues from the AnyFlow distilled transformer while keeping the AnyFlow objective active during downstream fine-tuning.

## If You Have An AnyFlow LoRA

If an AnyFlow LoRA has been extracted and published separately, then use the original Wan base checkpoint and load the adapter with `init_lora`:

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

The LoRA rank and target modules must match the published adapter. A full transformer checkpoint is not a valid `init_lora` value.

## About Extracting A LoRA

Extracting a LoRA from a full AnyFlow transformer is possible in principle, but it is a conversion project rather than a training option. SimpleTuner includes experimental extraction scripts:

```bash
python scripts/extract_peft_lora.py \
  Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers \
  output/anyflow-wan21-1.3b-r32.safetensors \
  --rank 32
```

For a LyCORIS/LoCon adapter, use `scripts/extract_lycoris_adapter.py` with the same arguments plus `--algo locon`.

The conversion does this:

1. Load the matching Wan base transformer and the AnyFlow transformer.
2. Diff matching linear-layer weights.
3. Factorize each delta into low-rank LoRA matrices.
4. Save a PEFT-compatible adapter with the exact target module list and rank.
5. Validate that generation and downstream continuation still behave like the full AnyFlow checkpoint.

This is approximate and rank-dependent. The default script target set matches SimpleTuner's Wan PEFT defaults (`to_q,to_k,to_v,to_out.0`). Use `--target-modules all-linear` only if the downstream config also targets the same modules.

## Current Limits

- The public NVIDIA AnyFlow model license is noncommercial; check the upstream model card before publishing derived adapters.
- AnyFlow validation is wired through the distiller scheduler hook for registered FlowMap-capable pipelines. Custom or external validation paths still need to pass `r_timestep` or `timestep_r` into the model component.
- The on-policy stage currently requires a standard PEFT LoRA so its discriminator can share the frozen base transformer.

## AnyFlow 2 · Trajectory distillation

Start with the working image, video or audio config for your model and flavour. Set `distillation_method` to `anyflow2` and remove the v1 `stage` and `deltatime_type` options. Keep the native dataloader, including reference images, edit masks, keyframes, speech or music conditioning. Omit `data_free_latent_shape` for these models.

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

SimpleTuner validation activates the interval head automatically. When calling a native pipeline directly with the trained head and scheduler installed, wrap the pipeline call in `with pipe.scheduler.prediction_context():`.

### Wan T2V / Anima

The Wan reference uses 16 examples per global optimizer batch, teacher guidance 5 and four inference steps at guidance 1. Convert the released Wan EMA snapshot, then use the resulting file as `init_lora` on the original 14B base. The Anima preset starts from native Anima weights.

```bash
python scripts/convert_anyflow2_wan.py AnyFlow2-Wan2.1-T2V-14B-4step.pt wan-anyflow2.safetensors
```

Use the family’s caption-backed example. The basis count, shift and final raw step scale are stored in exported adapters.

- `wan/t2v-480p-14b-2.1/default/anyflow2.peft-lora`
- `anima/base-v1.0/default/anyflow2.peft-lora`

Point `data_backend_config` at the copied `dataloader.json` and set its `instance_data_dir` to your caption corpus. The four bundled JSONL prompts are for smoke testing. The Wan preset uses one example per role per rank. For the reference global batch of 16, use 16 data-parallel ranks, or adjust the per-rank batch size and accumulation for your hardware. Each optimizer consumes its own batch of prompts.
