# Stable Cascade Stage C Quickstart

This guide walks through configuring SimpleTuner to fine-tune the **Stable Cascade Stage C prior**. Stage C learns the text-to-image prior that feeds the Stage B/C decoder stack, so good training hygiene here directly improves the downstream decoder outputs. We'll focus on LoRA training, but the same steps apply to full fine-tunes if you have the VRAM to spare.

> **Heads-up:** Stage C uses the 1B+ parameter CLIP-G/14 text encoder and an EfficientNet-based autoencoder. Make sure torchvision is installed and expect large text-embed caches (roughly 5–6× larger per prompt than SDXL).

## Hardware Requirements

- **LoRA training:** 20–24 GB VRAM (RTX 3090/4090, A6000, etc.)
- **Full-model training:** 48 GB+ VRAM recommended (A6000, A100, H100). DeepSpeed/FSDP2 offload can lower the requirement but introduces complexity.
- **System RAM:** 32 GB recommended so the CLIP-G text encoder and caching threads do not starve.
- **Disk:** Allocate at least ~50 GB for prompt-cache files. The Stage C CLIP-G embeddings are ~4–6 MB each.

## Prerequisites

1. Python 3.13 (matching the project `.venv`).
2. For GPU acceleration, use the [installation guide](../INSTALL.md) to select the packages for your hardware. Stage C is primarily tested on CUDA.
3. `torchvision` (required for the Stable Cascade autoencoder) and `accelerate` for launching training.

Check your Python version:

```bash
python --version
```

Install missing packages (Ubuntu example):

```bash
sudo apt update && sudo apt install -y python3.13 python3.13-venv
```

## Installation

Follow the standard SimpleTuner installation (pip or source). For a typical CUDA workstation:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132

# CUDA 13 / Blackwell users (NVIDIA B-series GPUs)
pip install 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
```

For contributors or anyone hacking on the repo directly, install from source and then run `pip install -e .[cuda,dev] --extra-index-url https://download.pytorch.org/whl/cu132`.

## Environment Setup

### 1. Copy the base config

```bash
cp config/config.json.example config/config.json
```

Set the following keys (values shown are a good baseline for Stage C):

| Key | Recommendation | Notes |
| --- | -------------- | ----- |
| `model_family` | `"stable_cascade"` | Required to load Stage C components |
| `model_flavour` | `"stage-c"` (or `"stage-c-lite"`) | Lite flavour trims parameters if you only have ~18 GB VRAM |
| `model_type` | `"lora"` | Full fine-tune works but requires substantially more memory |
| `mixed_precision` | `"no"` | Stage C refuses to run mixed precision unless you set `i_know_what_i_am_doing=true`; fp32 is the safe choice |
| `gradient_checkpointing` | `true` | Saves 3–4 GB of VRAM |
| `vae_batch_size` | `1` | The Stage C autoencoder is heavy; keep it small |
| `validation_resolution` | `"1024x1024"` | Matches the downstream decoder expectations |

#### Example `config/config.json`

<details>
<summary>View example config</summary>

```json
{
  "base_model_precision": "no_change",
  "checkpoint_step_interval": 100,
  "data_backend_config": "config/stable_cascade/multidatabackend.json",
  "gradient_accumulation_steps": 2,
  "gradient_checkpointing": true,
  "hub_model_id": "stable-cascade-stage-c-lora",
  "learning_rate": 1e-4,
  "lora_alpha": 16,
  "lora_rank": 16,
  "lora_type": "standard",
  "lr_scheduler": "cosine",
  "max_train_steps": 30000,
  "num_train_epochs": 0,
  "mixed_precision": "no",
  "model_family": "stable_cascade",
  "model_flavour": "stage-c",
  "model_type": "lora",
  "optimizer": "torch-adamw",
  "output_dir": "output/stable_cascade_stage_c",
  "report_to": "wandb",
  "seed": 42,
  "train_batch_size": 4,
  "use_ema": true,
  "vae_batch_size": 1,
  "validation_guidance": 3.5,
  "validation_negative_prompt": "ugly, blurry, low-res",
  "validation_num_inference_steps": 30,
  "validation_prompt": "a cinematic photo of a shiba inu astronaut",
  "validation_resolution": "1024x1024"
}
```
</details>

Key takeaways:

- `model_flavour` accepts `stage-c` and `stage-c-lite`. Use lite if you're short on VRAM or prefer the distilled prior.
- Keep `mixed_precision` at `"no"`. If you override it, set `i_know_what_i_am_doing=true` and be ready for NaNs.

### 2. Configure the data backend

Create `config/stable_cascade/multidatabackend.json`:

<details>
<summary>View example config</summary>

```json
[
  {
    "id": "primary",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/stable-cascade",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop_aspect": "closest",
    "crop_aspect_buckets": [0.78, 1.0, 1.29],
    "crop": true,
    "crop_style": "random",
    "minimum_image_size": 768,
    "maximum_image_size": 1536,
    "target_downsample_size": 1024,
    "caption_strategy": "filename",
    "prepend_instance_prompt": false,
    "repeats": 1
  },
  {
    "id": "stable-cascade-text-cache",
    "type": "local",
    "dataset_type": "text_embeds",
    "cache_dir": "/data/cache/stable-cascade/text",
    "default": true
  }
]
```
</details>

> See caption_strategy options and requirements in [DATALOADER.md](../DATALOADER.md#caption_strategy).

The `pixel_area` setting targets the area of a 1024×1024 image. With `crop_aspect: "closest"`, the three aspect ratios allow square, portrait, and landscape crops at about that area.

Tips:

- Always configure a dedicated text-embed cache. Without one, every run will spend 30–60 minutes re-embedding captions with CLIP-G.

### 3. Prompt library (optional)

Create `config/stable_cascade/prompt_library.json`:

<details>
<summary>View example config</summary>

```json
{
  "portrait": "a cinematic portrait photograph lit by studio strobes",
  "landscape": "a sweeping ultra wide landscape with volumetric lighting",
  "product": "a product render on a seamless background, dramatic reflections",
  "stylized": "digital illustration in the style of a retro sci-fi book cover"
}
```
</details>

Enable it in your config by adding `"user_prompt_library": "config/stable_cascade/prompt_library.json"`.

## Training

1. Activate your environment and launch Accelerate configuration if you have not already:

```bash
source .venv/bin/activate
accelerate config
```

2. Start training:

```bash
simpletuner train
```

During the first epoch, monitor:

- **Text cache throughput** – Stage C will log cache progress. Expect ~8–12 prompts/sec on high-end GPUs.
- **VRAM usage** – Aim for <95% utilization to avoid OOMs when validation runs.
- **Validation outputs** – The combined pipeline should emit full-resolution PNGs into `output/<run>/validation/`.

## Validation & Inference Notes

The Stage C prior produces image embeddings. SimpleTuner 5.2.0 automatically feeds them into the default Stable Cascade decoder for validation. The prior uses 20 steps and `validation_num_inference_steps` controls the decoder. Both stages use `validation_guidance`. Separate guidance values and custom decoder weights are unavailable through trainer configuration in this release.

For quicker previews, reduce `validation_num_inference_steps` from 30 to 20.

## Advanced Experimental Features

<details>
<summary>Show advanced experimental details</summary>


SimpleTuner includes experimental features that can significantly improve training stability and performance.

*   **[Scheduled Sampling (Rollout)](../experimental/SCHEDULED_SAMPLING.md):** reduces exposure bias and improves output quality by letting the model generate its own inputs during training.
*   **[Diff2Flow](../experimental/DIFF2FLOW.md):** allows training Stable Cascade with a Flow Matching objective.

> ⚠️ These features increase the computational overhead of training.

</details>

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Stable Cascade Stage C requires --mixed_precision=no" | Set `"mixed_precision": "no"` or add `"i_know_what_i_am_doing": true` (not recommended) |
| Text embed caching takes hours | Use SSD/NVMe for the cache directory and avoid network mounts. Consider pruning prompts or pre-computing with `simpletuner-text-cache` CLI |
| Autoencoder import error | Stage C needs torchvision for its EfficientNet autoencoder. Follow the [installation guide](../INSTALL.md) to install matching PyTorch and torchvision builds. |

## Next Steps

- Experiment with `lora_rank` (8–32) and `learning_rate` (5e-5 to 2e-4) depending on subject complexity.
- Attach ControlNet/conditioning adapters to Stage B after training the prior.
- For faster iteration, train the `stage-c-lite` flavour.

Happy tuning!
