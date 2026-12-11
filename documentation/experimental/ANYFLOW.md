# AnyFlow

SimpleTuner implements NVIDIA AnyFlow as two explicit training stages for flow-matching models. Both stages train a
model that receives the current flow time `t` and an interval endpoint `r`.

- `stage=forward` implements NVIDIA's forward MeanFlow objective.
- `stage=onpolicy` implements Flow Map Backward Simulation and on-policy DMD while co-training the forward objective.

The removed `online_teacher` and `linear` target modes were SimpleTuner-specific objectives and are no longer
accepted.

For a Wan continuation example using NVIDIA's released checkpoints, see
[AnyFlow Continuation Quickstart](../quickstart/ANYFLOW.md).


Qwen Image 2.1 supports FlowMap interval conditioning. The [three-stage Qwen pilot](../quickstart/QWEN_IMAGE_2-1.md#experimental-anyflow-pilot) combines CC12M long captions, e621 and sparse Domokun examples, then a short refinement with regularisation. Its base-prediction anchor tests preservation; it does not establish that Qwen was guidance-distilled.

Compiled AnyFlow training temporarily allows at least 32 Dynamo variants per frame for the teacher, generator and discriminator, their gradient modes, padding and batch sizes. Larger user limits are preserved, and the previous limit is restored after the run. On Torch 2.11, exhausting the default eight variants can switch checkpoint recomputation to eager execution and fail its saved-tensor metadata check. Use `dynamo_dynamic: true` with variable caption lengths; the Qwen pilot enables it.

AnyFlow checkpoints include `anyflow_rng_state_<rank>.pt` for each process. This preserves the private random streams used for interval sampling and on-policy rollouts. Resume requires the same stage, seed, dataset settings and distributed topology. Older checkpoints without this state cannot provide exact continuation and are rejected; use `init_lora` with a fresh optimizer to start a new run from their adapter.

`init_lora` reads the adapter’s saved step by default. Set `init_lora_step: 0` when starting a new stage so its step budget and scheduler begin at zero.

Adapter exports remove regional compiler wrappers from tensor names and preserve the interval-embedding tensors. Both plain and compiled models can reload them. When `diffusion_ratio: 1.0`, all intervals have `r=t`, so target preparation skips the two finite-difference predictions whose contribution is zero.

## Forward Stage

```json
{
  "model_type": "lora",
  "distillation_method": "anyflow",
  "distillation_config": {
    "anyflow": {
      "stage": "forward",
      "diffusion_ratio": 0.5,
      "consistency_ratio": 0.25,
      "central_difference_epsilon": 0.005,
      "fuse_guidance_scale": 3.0,
      "meanflow_weight_type": "beta08",
      "meanflow_adaptive_weighting": true,
      "gate_value": 0.25,
      "deltatime_type": "r",
      "loss_weight": 1.0
    }
  }
}
```

For each global batch, the forward stage:

1. Samples two uniform flow times and sorts them into `t >= r`.
2. Assigns 50% of samples to diffusion intervals (`r=t`), 25% to endpoint intervals (`r=0`), and the remainder to
   arbitrary intervals.
3. Applies the model scheduler's flow shift to both endpoints.
4. Evaluates a central difference along the straight latent flow path.
5. Fuses the trainable conditional prediction with a detached unconditional pass at `fuse_guidance_scale`, while
   retaining the raw flow velocity as the MeanFlow target.
6. Builds the MeanFlow tangent target and applies NVIDIA's normalized `beta08` timestep weighting.
7. Balances each non-diffusion sample against the global diffusion-branch loss mean.

Guidance fusion requires cached unconditional text embeddings. SimpleTuner loads the caption-dropout embedding for
each sample and uses the same image context. Set `fuse_guidance_scale=1.0` when the student should retain external CFG
or the base model's conditional path already contains guidance distillation.

### Guidance-Distilled Base Models

MiniMax-H3's conditional prediction already contains its distilled guidance field and does not have a calibrated
unconditional branch for AnyFlow to fuse. Its forward-stage configuration should therefore use:

```json
{
  "fuse_guidance_scale": 1.0,
  "diffusion_target": "base_prediction"
}
```

`fuse_guidance_scale=1.0` disables the unconditional pass, but by itself it leaves the `r=t` branch targeting the raw
sample velocity. That branch can train a guidance-distilled base away from its useful conditional field. With
`diffusion_target=base_prediction`, SimpleTuner instead evaluates the same noisy latent at `r=t` with the adapter
disabled and uses that frozen-base prediction only for diffusion samples. Consistency and arbitrary intervals retain
the AnyFlow tangent target.

The frozen-base/raw-flow residual supplies the adaptive-weighting reference when the anchored diffusion loss starts at
zero. This prevents adaptive weighting from zeroing every interval loss at adapter initialization. No second
transformer is allocated, but the frozen-base evaluation adds one no-grad forward per training step.

## On-Policy Stage

Start this stage from a forward-stage AnyFlow adapter with `init_lora` and fresh optimizer state. Resume a training-state checkpoint only within the same stage, dataset configuration and distributed topology:

```json
{
  "model_type": "lora",
  "lora_type": "standard",
  "init_lora": "path-or-repo-to-forward-anyflow-adapter",
  "init_lora_step": 0,
  "learning_rate": 0.000002,
  "optimizer_beta1": 0.0,
  "optimizer_beta2": 0.999,
  "optimizer_config": "weight_decay=0.0",
  "distillation_method": "anyflow",
  "distillation_config": {
    "anyflow": {
      "stage": "onpolicy",
      "cotrain_forward": true,
      "rollout_step_counts": [2, 4, 8, 16, 50],
      "dmd_weight": 1.0,
      "dmd_batch_size": 1,
      "real_score_guidance_scale": 0.0,
      "discriminator_lr": 0.000002,
      "discriminator_betas": [0.0, 0.999],
      "discriminator_weight_decay": 0.0,
      "discriminator_grad_clip": 1.0
    }
  }
}
```

The on-policy stage uses three score roles. Standard LoRA training shares one frozen base transformer between them:

- The loaded AnyFlow adapter is the generator.
- The base model with adapters disabled is the frozen real score.
- A separately optimized `anyflow_discriminator` adapter is the fake score.

Each generator update selects a rollout budget and one gradient grid index. It then performs at most three FlowMap
jumps: start to the selected index, one fine grid step, and the following index to the endpoint. The generated latent is
noised at a shifted uniform time before applying NVIDIA's normalized DMD gradient. Each discriminator
update performs a no-grad student rollout, samples a logit-normal shifted time, and trains the fake score on the normal
flow target. The discriminator adapter and optimizer are saved beside every SimpleTuner checkpoint as
`anyflow_discriminator.safetensors` and `anyflow_discriminator_optim.pt`.

MiniMax-H3 already contains CFG distillation, so its on-policy runs should normally keep
`real_score_guidance_scale=0`. Models that require an external real-score CFG pass must cache negative text embeddings
and can set the scale explicitly.

When `--seed` is set, AnyFlow samples MeanFlow intervals, rollout schedules, rollout latents, DMD noise, and DMD sigmas
from an isolated per-device Torch generator. This keeps AnyFlow samples stable when unrelated training code consumes the
global Torch RNG. It does not make CUDA attention backward bit-stable.

## Shared Configuration

- `stage`: `forward` or `onpolicy`. Default: `forward`.
- `diffusion_ratio`: global batch fraction using `r=t`. Default: `0.5`.
- `consistency_ratio`: global batch fraction using `r=0`. Default: `0.25`.
- `central_difference_epsilon`: normalized shifted-time offset. Default: `0.005`, matching NVIDIA's `5/1000`.
- `fuse_guidance_scale`: guidance scale distilled into the conditional student prediction. Default: `3.0`.
- `meanflow_weight_type`: `beta08` or `uniform`. Default: `beta08`.
- `meanflow_adaptive_weighting`: balance non-diffusion samples against the diffusion branch. Default: `true`.
- `diffusion_target`: `flow` for NVIDIA's raw-flow objective or `base_prediction` for an already guidance-distilled
  conditional field. Default: `flow`. `base_prediction` requires adapter training and `fuse_guidance_scale=1.0`.
- `gate_value`: FlowMap delta-timestep embedding blend. Default: `0.25`.
- `deltatime_type`: `r` or `t-r`. Default: `r`.
- `loss_weight`: forward MeanFlow loss multiplier. Default: `1.0`.

## Limits

- AnyFlow requires a flow-matching model with model-specific FlowMap interval conditioning.
- AnyFlow adapter training requires `lora_dropout=0`. Independent dropout masks in the two finite-difference forwards
  are divided by the small central-difference interval and corrupt the derivative target. SimpleTuner overrides the
  general LoRA default for distillation unless the user explicitly forces a different value, and AnyFlow rejects a
  nonzero value during model preparation.
- On-policy training currently requires standard PEFT LoRA. Sharing the base avoids allocating generator, real-score,
  and discriminator copies of a large transformer on every DDP rank.
- Joint MiniMax-H3 audio-video training is rejected. Video uses schedule shift 12 while audio uses shift 3; native
  dual-schedule MeanFlow targets and rollouts need to be implemented before AV training is valid.
- Text encoder training is disabled for all SimpleTuner distillation methods. Guidance fusion loads cached
  unconditional embeddings and does not run the text encoder in the training loop.
- Validation uses `AnyFlowValidationScheduler`, which supplies the next interval endpoint to registered FlowMap model
  components.

## Logs

Forward training adds `anyflow_forward_loss`, `anyflow_fuse_guidance_scale`, timestep and interval values, and global
branch fractions. On-policy
training also adds `anyflow_dmd_loss`, `anyflow_dmd_gradient_norm`, `anyflow_dmd_sigma`, and
`anyflow_rollout_steps` and `anyflow_rollout_grad_timestep`.

## AnyFlow 2 · Trajectory distillation

AnyFlow 2 trains a standard PEFT LoRA on flow-matching models with AnyFlow v1 interval support. Bidirectional Wan text-to-video and Anima also accept caption-only datasets.

Start with the working image, video or audio config for your model and flavour. Set `distillation_method` to `anyflow2` and remove the v1 `stage` and `deltatime_type` options. Keep the native dataloader, including reference images, edit masks, keyframes, speech or music conditioning. Omit `data_free_latent_shape` for these models.

The native path takes the latent shape and conditioning from each batch. The two optimizers share that conditioning and draw independent trajectories. Each horizon query runs a model forward during training. Validation uses one forward per Euler step at guidance 1. Use a single target modality per batch.

### Wan T2V / Anima

Each sampler batch supplies separate prompts for the generator and fake-score adapter. Set the batch size per optimizer. Supply prompt records in the caption backend and bind a text embedding cache. Preserve the dataset, topology, accumulation and rollout settings when resuming a full checkpoint.

```json
{
  "distillation_method": "anyflow2",
  "distillation_config": {
    "anyflow2": {
      "num_horizon_basis": 128, "shift": 10.0, "final_step_size_scale": 0.3,
      "rollout_step_choices": [4], "data_free_latent_shape": [16, 21, 60, 104],
      "regression_mirror_raw": true, "guidance_scale": 5.0, "teacher_guidance_skip_layers": [12],
      "trajectory_loss_weight": 1.0, "distribution_loss_weight": 1.0, "dm_warmup_iters": 200
    }
  }
}
```

Training supports one device, data-parallel replicas, and FSDP2 with a complete patch sequence on each rank. For a local mirror, set `model_card_base_model` to the public Hub ID to record the base in exported adapter metadata.
