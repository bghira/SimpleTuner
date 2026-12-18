# Ideogram 4.6 Dev Quickstart

Ideogram 4.6 Dev is the default for `model_family=ideogram`. Start with the bundled text-to-image LoRA if you want to make sure the model loads. If you're training an edit, start with the paired dataset walkthrough below. The same checkpoint does both jobs, but the captions and validation inputs are different.

## 1. Pick a checkpoint

| Flavour | Published weights | Bundled LoRA presets |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | Copy the starter and change its flavour |

Install SimpleTuner for your device using the [installation guide](../INSTALL.md). Accept the Hugging Face access gate for the flavour you choose and log in on the machine that will download it with `hf auth login`.

- Keep `base_model_precision=no_change` to use the published weights and `mixed_precision=bf16` for training. You don't need to add a second quantizer to use the FP8 or NF4 checkpoint.
- The BF16 transformer weights alone take about 18 GiB. Activations, the text encoder, the VAE, the assistant adapter, and validation have their own memory costs. Start with batch size 1 and gradient checkpointing. The VRAM tiers are starting presets, not measured minimums for 4.6.
- Try native FP8 for a tighter CUDA budget, then NF4 if needed. SimpleTuner's NF4 loader requires CUDA and bitsandbytes. On Apple Silicon, start with BF16. The native FP8 weights dequantize on MPS, so don't choose FP8 expecting the same memory savings as CUDA.
- References make the sequence longer. Start with one reference per edit and 1024-scale images. Add more references or raise the resolution after the first run is working. Allow room on disk for both VAE latents and text embeddings.

## 2. Start with a working LoRA config

**WebUI.** Run `simpletuner server`, open `http://localhost:8001`, and create an environment from the Ideogram 4.6 PEFT LoRA example. Choose the flavour that fits your device. The demo dataset is for text-to-image. For editing, replace it with the datasets below and set the validation options in the same environment.

**Command line.** From the checkout, copy the BF16 starter and its shared dataloader. This demo trains on Domokun and generates validation images along the way.

Use `simpletuner examples list` to find the other presets. Copy the one you want in place of the BF16 starter. If you already have a `config/config.json`, save it before copying.

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

The examples use `model_type=lora`, `lora_type=standard`, rank 32, and `lora_format=comfyui`. The last setting writes the fused transformer keys ComfyUI expects. It works for all three 4.6 flavours. Standard PEFT LoRA training also loads [Ostris's frozen training assistant](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) by default. Validation leaves it off by default. Set `disable_assistant_lora=true` to skip it, or set `assistant_lora_path` to use a different adapter. Neither setting is needed to train plain 4.0.

For your own **text-to-image** data, point the dataloader at your images and use captions that describe the finished image. `ideogram_auto_json=true` wraps plain captions in the generation schema. Keep `validation_using_datasets` off and choose a few validation prompts that cover the subject or style you want to learn.

## 3. Set up an edit dataset

An edit pair consists of the **original image** the model sees, the **edited image** it should produce, and an **instruction** that explains what should change. In this example, the original package goes in `before` and the corrected label goes in `after`. The caption lives next to the target in `after`, even though it tells the model what to do to the original.

SimpleTuner encodes the original as reference conditioning and learns to denoise a separate set of output latents toward the edited target. It doesn't start denoising from the original image or freeze the pixels outside the edit.

```text
label-edits/
├── train/
│   ├── after/
│   │   ├── bottle-001.png
│   │   ├── bottle-001.txt
│   │   ├── bottle-002.png
│   │   └── bottle-002.txt
│   └── before/
│       ├── bottle-001.png
│       └── bottle-002.png
└── validation/
    ├── after/
    │   ├── bottle-051.png
    │   └── bottle-051.txt
    └── before/
        └── bottle-051.png
```

Pair files by the same relative path, including filename and extension. `after/bottle-001.png` goes with `before/bottle-001.png`, not `before/bottle-001.jpg`. If the files are in subfolders, mirror those subfolders. Keep the validation products out of the training split if you want to measure how well the edit transfers to a new product.

### Choose strict or loose references

| Mode | What SimpleTuner does | Use it for |
| --- | --- | --- |
| `reference_strict` | Uses the target's crop and aspect-bucket metadata for the reference | Aligned before/after pairs, such as retouching, recoloring, label fixes, or restoration |
| `reference_loose` | Processes the reference independently of the target crop | Subject, product, or style references photographed or framed differently |

Strict mode keeps an **already aligned** pair aligned. It doesn't register two photos taken from different angles. For a first run, use matching image sizes and framing, and inspect the crops to make sure the edit stays in frame. The 1024-square example below avoids odd reference dimensions. With other buckets, each reference side must be a multiple of 32 pixels **after** preprocessing. See [conditioning dataset fields](../DATALOADER.md#conditioning_type).

### Add the before and after folders to the dataloader

Keep the LoRA settings from the starter. Merge this block into `config/config.json` for your edit run. Remove the starter's Domokun `validation_prompt`, since the instructions now come from the held-out set.

```json
{
  "data_backend_config": "config/multidatabackend.json",
  "output_dir": "output/ideogram46-label-edits",
  "ideogram_validation": true,
  "validation_using_datasets": true,
  "eval_dataset_id": "validation-edits",
  "num_eval_images": 4,
  "validation_resolution": "1024x1024",
  "validation_num_inference_steps": 12,
  "validation_seed": 42
}
```

Save the next block as `config/multidatabackend.json`. Replace `/datasets/label-edits` with the absolute path to your data. `conditioning_data` on each **target** names its reference dataset. `source_dataset_id` on each **reference** points back to that target so the strict crop and caption lookup use the right split. Leave the reference's `caption_strategy` as `null` to use the edit captions.

<details>
<summary>Full dataloader with a held-out split</summary>

```json
[
  {
    "id": "train-edits",
    "type": "local",
    "instance_data_dir": "/datasets/label-edits/train/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/after",
    "conditioning_data": [
      "train-references"
    ]
  },
  {
    "id": "train-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "train-edits",
    "instance_data_dir": "/datasets/label-edits/train/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/before"
  },
  {
    "id": "validation-edits",
    "type": "local",
    "dataset_type": "eval",
    "instance_data_dir": "/datasets/label-edits/validation/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/after",
    "conditioning_data": [
      "validation-references"
    ]
  },
  {
    "id": "validation-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "validation-edits",
    "instance_data_dir": "/datasets/label-edits/validation/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/before"
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/ideogram46/label-edits"
  }
]
```

</details>

The `eval` dataset stays out of training. Unlike the Kontext guide, enable `validation_using_datasets` here to run paired image validation. `eval_dataset_id` names the held-out **target** dataset, not its reference dataset. For a quick wiring check before you have a holdout, temporarily select `train-edits`. Training pairs can show whether conditioning works, but not whether it generalizes.

### Write the edit instruction

In `after/bottle-001.txt`, put one instruction on one line. For example, “Change the bottom line from ‘250 ml’ to ‘330 ml’. Keep the font, line position, label artwork, and bottle unchanged.” Avoid describing the entire finished photo. For native structured prompts, put a one-line JSON `instruction_caption` in the text file, with separate change and preservation instructions. 4.6 preserves edit captions as supplied. [Upstream edit-caption schema](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#instruction-caption-schema).

- **Precise edits** benefit from pairs where only the requested change and its natural consequences differ. Avoid incidental crops, exposure adjustments, or recompression in just one half of the pair.
- **Multiple references** can be supplied by adding more dataset IDs to `conditioning_data`. Use `conditioning_multidataset_sampling=combined` when the instruction needs them together. Start with the image being edited first, add matching files in every reference folder, and name the references by position in the caption. Use `reference_loose` for a supplementary reference with a different framing. In combined mode, keep the instructions on the target.
- **Restoration** is a good fit for automatic pairs. If you only have sharp originals, merge this block into the training target entry **instead of** linking a pre-made reference for it. Keep the sharp original as the target and use a caption such as “Deblur the image without changing its contents.” SimpleTuner generates and stores the blurry reference at startup. Keep distinct held-out pairs for validation. See [automatic conditioning](../CONTROLNET.md) for other generators.

```json
{
  "conditioning": [
    {
      "type": "superresolution",
      "blur_type": "gaussian",
      "blur_radius": 3.0,
      "add_noise": false
    }
  ]
}
```

## 4. Run training and inspect validation

```bash
simpletuner train
```

The first run builds the metadata, VAE latent caches, and text embed cache before the first training step. Keep separate cache directories for the before and after inputs and for each split. Don't reuse 4.0 caches or resume a 4.0 run with 4.6. The latent normalization changed.

For official 4.6 models on `main`, SimpleTuner loads a separate text projection ([BF16](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-bf16) / [FP8](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-fp8) / [NF4](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-nf4)) before writing the cache. This avoids downloading a transformer shard just to project the 13 layers of Qwen features. Custom 4.6 checkpoints and other revisions use their own projection weights.

Projection reduces each token from 53,248 features to 4,608. A 512-token BF16 caption takes about 4.5 MiB projected or 104 MiB raw. Use `--text_embed_full_cache` to keep raw features. SimpleTuner also keeps them when training the text encoder or targeting `llm_cond_norm` or `llm_cond_proj` with LoRA.

SimpleTuner keys projected caches by projection source and revision. The first run after this update rebuilds older projected 4.6 entries.

4.6 uses CFG-free sampling in SimpleTuner. Start with 12 validation steps and leave the 4.0 upsampler, negative prompts, and separate unconditional transformer off. Compare checkpoints with the same held-out pairs, seed, and resolution. Look at the reference, the training target, and the generated edit side by side. Ask whether the requested detail changed, and then check whether the rest of the image drifted. A pretty sample that ignores the instruction isn't a useful edit.

### What to change after the first run

Keep rank 32 and the starter's learning rate for an initial comparison. Save and inspect an early checkpoint before extending the run. If the edits are weak, first check the pair alignment and captions. If a late checkpoint edits stronger but redraws unrelated details, compare it with an earlier one on the same held-out products before raising rank or training longer.

### Snapback and inference

SimpleTuner validation shows the raw model output. Upstream Ideogram 4.6 and the ComfyUI edit workflow can also use **Snapback**, which compares the decoded output with the first reference and blends original pixels back into areas with little change. It's useful for preserving a label's surroundings over several edits, but it can undo a subtle recolor or a gentle whole-image restyle. Compare base and LoRA outputs without Snapback first. Then try the same outputs with it for the workflow you'll actually use. [Upstream Snapback behavior](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md#keeping-unedited-pixels-exact-snapback).

## 5. Troubleshooting

| Symptom | Check first |
| --- | --- |
| Missing reference, or previews look like text-to-image | Check the same relative filename and extension in both folders. Check `conditioning_data`, `source_dataset_id`, `validation_using_datasets`, and that `eval_dataset_id` points to the held-out targets. |
| The edit moves or re-frames the subject | Check original pair alignment and inspect the shared crop. Use strict mode for aligned pairs and keep unintended global differences out of the targets. |
| Out of memory before the first step | Try `offload_during_startup=true` for the cache-building phase. If the run still runs out during training, try one reference, lower resolution, or a native quantized flavour. |
| Fine text or a small repair keeps disappearing | Check that it survives the training crop and is visible at training resolution. Compare the raw output before deciding the LoRA failed. Snapback can erase small or low-contrast changes. |
| Validation is skipped | Set `ideogram_validation=true` and a positive `validation_steps` interval. For paired validation, check the logs for how many edit-validation samples were collected. |

## Ideogram 4.0

Use `model_flavour=fp8` or `model_flavour=nf4` to keep training Ideogram 4.0. An explicit official 4.0 repository also selects its legacy flavour if none is set. For a custom 4.0 checkpoint, set the flavour explicitly. 4.0 is text-to-image only, uses its own projected text cache component, and does not load the 4.6 assistant. The old prompt upsampler and asymmetric CFG options apply to 4.0 only.
