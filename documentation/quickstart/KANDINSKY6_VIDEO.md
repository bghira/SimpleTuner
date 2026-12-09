# Kandinsky 6 Video Quickstart

Use `kandinsky6_video` for Kandinsky 6 Pro. It is a separate model family from Kandinsky 5 Video. The example below uses Kandinsky Lab's [Kandinsky 6.0 Pro Distill 5s INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-INT8-ConvRot) checkpoint for PEFT LoRA training.

Use the `pro-distill-5s-int8-convrot` flavour with `model_type: lora`, `lora_type: standard`, `mixed_precision: bf16`, and `base_model_precision: no_change`. SimpleTuner installs SDNQ as a dependency. The loader reads the published INT8 tensors and row scales directly. It does not download the BF16 transformer or quantize the INT8 weights again. The INT8 transformer alone is about 35 GB on disk, before the text encoders, VAE, and training memory.

The [example config](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/kandinsky6_video/pro-distill-5s-int8-convrot/default/peft-lora) uses batch size 1, gradient checkpointing, and a captioned video dataset. Adapt its data backend to your clips. Use dimensions divisible by 16, frame counts of `4n+1`, and a fresh latent and text cache for this model. Start with short clips while checking memory usage and validation quality.

The training loss supervises the velocity at the source point of each PiFlow segment. Validation still integrates the full policy grid with the checkpoint's PiFlow scheduler at guidance `1.0`. Start with the recipe's 10 steps and compare with baseline samples before committing to a long run. This is supervised LoRA fine-tuning, not a rerun of the original distillation procedure.

## Choose a flavour

| Flavour | Training | Validation |
| --- | --- | --- |
| `pro-distill-5s-int8-convrot` (default) | Standard PEFT LoRA | PiFlow, guidance 1.0 |
| `pro-distill-5s` | Standard PEFT LoRA or full fine-tuning | PiFlow, guidance 1.0 |
| `pro-5s-int8-convrot` | Standard PEFT LoRA | Flow matching with classifier-free guidance |
| `pro-5s` | Standard PEFT LoRA or full fine-tuning | Flow matching with classifier-free guidance |

The non-distilled Pro flavours use positive and negative prompt passes when validation guidance is above 1. They also support AnyFlow and TwinFlow for video training, separately from the original PiFlow recipe. Use the corresponding sampler when validating a distillation run.

## Conditioning and training options

- **Image-to-video.** Set `video.is_i2v: true` on a video dataset to extract the first frame automatically. For first-and-last conditioning, link two `reference_strict` conditioning datasets in that order, matching the video filenames by stem. Dataset validation uses the paired references. Without a reference the model generates from text alone.
- **Audio and video.** Set `audio.auto_split: true` on the video dataset to train on its soundtrack as well. Kandinsky 6 uses mono audio at 44.1 kHz. Validation renders and muxes generated audio. Without paired audio the video recipe is unchanged and validation is silent. This is joint generation, not audio-to-video conditioning. Trim the source videos and their soundtracks together to the training clip length, and use the configured frame rate.
- **Regularization and memory.** TREAD, LayerSync, CREPA, XM noise-candidate selection, DiffusionBlocks, gradient checkpointing controls, and Musubi block swapping are available. Use `assistant_lora_path` to add a frozen, compatible PEFT LoRA during training. There is no bundled assistant LoRA.
- **Activation offload.** Set `gradient_checkpointing_offload_attention: true` to move saved attention tensors from CUDA to CPU. With `gradient_checkpointing: true`, choose `torch-ffn` to recompute only the feed-forward layers, or `unsloth-ffn` to also offload their checkpoint inputs. The `unsloth` backend instead checkpoints whole blocks and offloads their inputs. Both Unsloth backends require CUDA.
- **Self-Flow.** Enable CREPA with `crepa_feature_source: self_flow`, `use_ema: true`, and `crepa_teacher_block_index`. Video gets patch-level noise timing and paired audio keeps one timestep per clip.
- **Internal Guidance and sliders.** Enable `internal_guidance_enabled` and use `validation_internal_guidance_scale` to guide video during validation. For slider LoRAs, set `slider_lora_target: true` and configure signed `slider_strength` values on the datasets. A frozen assistant adapter is not scaled by the slider.
- **MixFlow and scheduled sampling.** Enable `mixflow_enabled` for shared audio/video noise interpolation or set `scheduled_sampling_max_step_offset` to train on short student rollouts. For Pro Distill, the rollout uses the source velocity and validation still uses the PiFlow grid.
- **Combinations.** MixFlow and scheduled sampling cannot be combined with each other or with CREPA Self-Flow. AnyFlow or TwinFlow cannot be combined with TREAD or paired audio. INT8 ConvRot is LoRA-only, and LyCORIS and text encoder fine-tuning are not supported.
