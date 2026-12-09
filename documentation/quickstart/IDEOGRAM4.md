# Ideogram 4.6 Dev Quickstart

Ideogram 4.6 Dev is the default checkpoint for `model_family=ideogram`. The BF16 release (`model_flavour=4.6`) supports text-to-image and optional reference-image training. Accept access to the Hugging Face repository for the flavour you use.

## Start training

Install SimpleTuner using the [installation guide](../INSTALL.md). From a checkout, copy the BF16 starter and its shared dataloader, then start training. The preset uses the Domokun demo dataset and enables validation.

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

## Checkpoints and bundled presets

| Flavour | Published weights | Bundled LoRA presets |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | Use the BF16 starter and change the flavour |

Keep `base_model_precision=no_change` to load the published weights and `mixed_precision=bf16` for training. The BF16 transformer weights alone are about 18 GiB, before activations, the assistant, text encoding, or validation. Start with batch size 1 and gradient checkpointing. The VRAM tiers are starting points, not measured minimums for 4.6. If you need lower memory on CUDA, try native FP8 or NF4. NF4 requires CUDA and bitsandbytes. On Apple Silicon, use BF16. FP8 is dequantized on load on MPS and does not save model memory there.

## LoRA and validation

The presets use standard PEFT LoRA and export fused ComfyUI keys with `lora_format=comfyui`. Target modules include fused QKV, attention output, and feed-forward projections. Standard LoRA training on all three 4.6 flavours loads [Ostris Ideogram 4.6](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) as a frozen assistant by default. To skip the download and loading, set `disable_assistant_lora=true`. To use another adapter, set `assistant_lora_path`. Validation leaves the assistant off by default.

Set `ideogram_validation=true` to generate samples and start with `validation_num_inference_steps=12`. Ideogram 4.6 does not use classifier-free guidance, a negative prompt, or a separate unconditional transformer. Leave the 4.0 prompt upsampler disabled.

## Captions, references, and caches

For text-to-image, use your own captions or adapt the [bundled dataloader](https://github.com/bghira/SimpleTuner/blob/main/simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json). With `ideogram_auto_json=true`, plain text is wrapped into the Ideogram JSON caption schema. Structured captions can specify `high_level_description`, `style_description`, and `compositional_deconstruction` with a background and elements. Without reference datasets, the same model trains on text-to-image data.

For edit training, link one or more conditioning datasets to the target dataset via `conditioning_data` and pair images by filename. Use `reference_strict` for aligned crops and `reference_loose` for different aspect ratios. Reference dimensions must be multiples of 32 pixels after preprocessing. Put edit instructions in the target captions. They are preserved as supplied, including JSON with an `instruction_caption` field. Use `validation_using_datasets=true` to validate paired references, or provide references in your prompt library. See the [dataloader guide](../DATALOADER.md) for configuration examples.

Use separate cache and output directories when moving from 4.0. The 4.6 VAE latents use different normalization. The text cache stores the raw 13-layer Qwen features without padding, about 104 MiB for a 512-token caption before serialization overhead. The presets use `cache/vae/ideogram46` and `cache/text/ideogram46`. Start a new run instead of resuming with a 4.0 checkpoint or adapter.

## Ideogram 4.0

Use `model_flavour=fp8` or `model_flavour=nf4` to keep training Ideogram 4.0. An explicit official 4.0 repository also selects its legacy flavour if none is set. For a custom 4.0 checkpoint, set the flavour explicitly. 4.0 is text-to-image only, can use the projected text cache, and does not use the 4.6 assistant. Its CFG path, `ideogram_load_unconditional_transformer`, and prompt upsampler are specific to 4.0.
