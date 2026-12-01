# SimpleTuner Training Script Options

## Overview

This guide provides a user-friendly breakdown of the command-line options available in SimpleTuner's `train.py` script. These options offer a high degree of customization, allowing you to train your model to suit your specific requirements.

### Kubeflow single-GPU server options

The optional Kubeflow integration delegates GPU admission to Kueue and creates one-shot Workers through Kubeflow Trainer. Install it with `pip install 'simpletuner[kubernetes]'`, then run the Server in-cluster:

```bash
simpletuner server --mode trainer --kubeflow \
  --kubeflow-namespace training \
  --kubeflow-runtime simpletuner-worker \
  --kubeflow-queue gpu-training \
  --kubeflow-worker-image registry.example.com/simpletuner:latest \
  --kubeflow-orchestrator-url http://simpletuner-server.training.svc:8001
```

`--kubeflow-poll-interval` controls TrainJob reconciliation and defaults to five seconds. The cluster administrator supplies the TrainingRuntime, Kueue queue, ServiceAccount permissions, image pull configuration, and shared model/data storage.

### JSON Configuration file format

The JSON filename expected is `config.json` and the key names are the same as the below `--arguments`. The leading `--` is not required for the JSON file, but it can be left in as well.

Looking for ready-to-run examples? See the curated presets in [simpletuner/examples/README.md](/simpletuner/examples/README.md).

### Easy configure script (***RECOMMENDED***)

The `simpletuner configure` command can be used to set up a `config.json` file with mostly-ideal default settings.

#### Modifying existing configurations

The `configure` command is capable of accepting a single argument, a compatible `config.json`, allowing interactive modification of your training setup:

```bash
simpletuner configure config/foo/config.json
```

Where `foo` is your config environment - or just use `config/config.json` if you're not using config environments.

<img width="1484" height="560" alt="image" src="https://github.com/user-attachments/assets/67dec8d8-3e41-42df-96e6-f95892d2814c" />

> ⚠️ For users located in countries where Hugging Face Hub is not readily accessible, you should add `HF_ENDPOINT=https://hf-mirror.com` to your `~/.bashrc` or `~/.zshrc` depending on which `$SHELL` your system uses.

---

## 🌟 Core Model Configuration

### `--model_type`

- **What**: Select whether a LoRA or full fine-tune are created.
- **Choices**: lora, full.
- **Default**: lora
  - If lora is used, `--lora_type` dictates whether PEFT or LyCORIS are in use. Some models (PixArt) work only with LyCORIS adapters.

### `--model_family`

- **What**: Determines which model architecture is being trained.
- **Choices**: pixart_sigma, flux, flux3_image, sd3, sdxl, kolors, legacy

### `--model_flavour`

Select a checkpoint variant within `--model_family`. For `qwen_image`, the default is `v2.1` (`Qwen/Qwen-Image-2.1`). Set `v1.0`, `v2.0`, or an existing `edit-*` flavour explicitly to train an earlier architecture; adapters and embedding/latent caches are not interchangeable with 2.1. See the [Qwen Image quickstart](quickstart/QWEN_IMAGE_2-1.md).

For `hdit_plus`, select `128px-edit-dca` to enable DeepCrossAttention in the image transformer. Each resolution stage learns separate mixtures of earlier residual updates for its queries, keys, and values. The `128px-edit` flavour uses standard residual connections. Resuming an existing run with DCA requires migrating the model, optimizer, and EMA checkpoint state.

Use `model_family: "flux3_image"` for the 5.6B image transformer. The default `klein-base` flavour loads `black-forest-labs/flux-3-image-klein-base`; `klein` loads the distilled `black-forest-labs/flux-3-image-klein`. Accept access to the selected repository before downloading. See the [FLUX [Kom]munity license](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE).

For `moss_image`, the default `sft` flavour loads `OpenMOSS-Team/MOSS-Image-SFT`. Set `model_flavour: "base"` for `OpenMOSS-Team/MOSS-Image-Base`. The training examples use 512×512 equivalent image area. See the [MOSS-Image quickstart](quickstart/MOSS_IMAGE.md).

Choose `model_flavour: "sft-edit"` or `"base-edit"` to train with reference images. These flavours start from the corresponding SFT or Base checkpoint and learn reference conditioning through your adapter. Start with `simpletuner/examples/moss_image/sft-edit/default/peft-lora` or `moss_image/base-edit/default/peft-lora`; each uses one target per batch, 512-scale training, REPA, and dataset validation.

### `--hdit_coarse_loops`

Set `hdit_coarse_loops: 2` to run the entire coarse stage twice per denoising step with shared weights. A new model defaults to one pass. Omitting the option retains the checkpoint setting. Multiple passes enable exclusive image self-attention in the bottleneck. Training adds the mean flow loss of the intermediate RGB predictions to the final loss. Sampling decodes only the last pass. Pass `coarse_loops=1` to the pipeline to evaluate an early exit from a loop-trained checkpoint.

### `--lora_format`

- **What**: Select the LoRA checkpoint key format for load/save.
- **Choices**: `diffusers` (default), `comfyui`
- **Notes**:
  - `diffusers` is the standard PEFT/Diffusers layout.
  - `comfyui` converts to/from ComfyUI-style keys (`diffusion_model.*` with `lora_A/lora_B` and `.alpha` tensors). Flux, Flux2, Lumina2, and Z-Image will auto-detect ComfyUI inputs even if this is left at `diffusers`, but set it to `comfyui` to force ComfyUI output when saving.

### `--minimax_music_train_component`

- **What**: Selects which MiniMax Music 3 component receives training.
- **Choices**: `transformer` (default), `language_model`
- **Notes**:
  - `transformer` trains the flow-matching music DiT on cached Flow-VAE latents (the standard path).
  - `language_model` trains the Qwen3 autoregressive stage with next-token cross-entropy on RVQ semantic codes. For `dataset_type=audio`, SimpleTuner encodes raw waveforms through the MiniMax Music DAV and the default v4 RVQ encoder at VAE-cache time. Datasets may still provide precomputed raw per-codebook audio tokens (`audio_tokens` or `audio_tokens_path`, shaped `[frames, codebooks]`) alongside `prompt` (or `tags`) and `lyrics`. Only standard PEFT LoRA is supported, `--lora_format comfyui` is rejected, and in-trainer validation audio is disabled — render from saved checkpoints instead.

### `--minimax_music_lm_max_frames`

- **What**: For `--minimax_music_train_component=language_model`, caps `prefix` and isolated `random` windows in 25Hz audio frames.
- **Default**: `0` (train on full tracks)
- **Notes**:
  - One frame is 40ms; 7500 frames is five minutes.
  - `continuation` mode uses its separate target-frame and duration settings below.
  - Truncated samples do not receive an end-of-audio target, so the model is not taught to stop early.

### `--minimax_music_lm_window_mode`

- **What**: Chooses how the language-model training sequence is constructed.
- **Choices**: `prefix` (default), `random`, `continuation`
- **Notes**:
  - `prefix` takes the start of the track. This keeps full-track lyrics most plausible, but short caps mostly teach intros.
  - `random` samples a contiguous RVQ window during collate, adds start/end/duration text to the prompt, and omits full-track lyrics for cropped windows unless the sample provides `lyrics_window`.
  - `continuation` samples a bounded visible span and applies loss only to its final target frames. Use the continuation options below to control its context geometry.
  - Isolated `random` requires a positive `--minimax_music_lm_max_frames`; `continuation` does not use that option.

### `--minimax_music_lm_target_frames`

- **What**: In `continuation` mode, sets how many final 25Hz frames in each visible span receive next-token loss.
- **Default**: `128` (one native RVQ segment, or 5.12 seconds)
- **Notes**: Earlier visible frames remain causal context and are masked from cross-entropy.

### `--minimax_music_lm_continuation_crop_mode`

- **What**: Chooses where a `continuation` visible span starts.
- **Choices**: `full` (default), `random`
- **Notes**:
  - `full` always starts at song frame zero. It preserves the opening and samples an endpoint between the configured duration bounds.
  - `random` may omit the beginning of the song. It retains at least one native 128-frame segment of context before the supervised target and adds the span position to the prompt.
  - Positioned random spans omit full-track lyrics unless the sample provides `lyrics_window`. Tracks too short for both one context segment and the target fall back to a full prefix.

### `--minimax_music_lm_min_duration_seconds`

- **What**: Sets the minimum model-visible span duration in `continuation` mode.
- **Default**: `5.12`
- **Notes**: The minimum rounds up in native 128-frame (5.12-second) intervals. Random continuation spans may be longer because they must also contain one native context segment before the target.

### `--minimax_music_lm_max_duration_seconds`

- **What**: Caps the model-visible span duration in `continuation` mode without changing the cached RVQ track.
- **Default**: `0` (use the available track length)
- **Notes**:
  - Positive limits round down in native 128-frame (5.12-second) intervals.
  - For `random`, the cap must fit the supervised target plus at least one native context segment.
  - A sample receives an end-of-audio target only when its sampled span reaches the real track end.
  - When both terminal and non-terminal spans are available, 25% of continuation samples explicitly select the real track end. The other 75% remain uniform over valid non-terminal endpoints or offsets, so EOS supervision does not become rarer on longer tracks.

### `--minimax_music_rvq_encoder_model_name_or_path`

- **What**: MiniMax Music `language_model` training only: Hub repository or local directory containing the RVQ encoder used to turn cached DAV audio latents into per-codebook audio codes.
- **Default**: `SimpleTuner/open-rvq-encoder-minimax-music3-169m-v4`
- **Related**: `--minimax_music_rvq_encoder_subfolder` defaults to `final`; `--minimax_music_rvq_encoder_revision` optionally pins a Hub revision.
- **Notes**: The default package includes `rvq_encoder_config.json`, `rvq_encoder.safetensors`, and muP base-shape metadata. Change this only when using a compatible RVQ encoder trained for MiniMax Music 3 codebooks.

### `--minimax_music_rvq_encoder_subfolder`

- **What**: Subfolder inside the RVQ encoder repository or local directory.
- **Default**: `final`
- **Notes**: The selected folder must contain `rvq_encoder_config.json`, `rvq_encoder.safetensors`, and any required muP base-shape metadata.

### `--minimax_music_rvq_encoder_revision`

- **What**: Optional Hub revision for `--minimax_music_rvq_encoder_model_name_or_path`.
- **Default**: unset; the main `--revision` value is used when provided.
- **Notes**: Use this when the RVQ encoder should be pinned separately from the MiniMax Music 3 base checkpoint.

### `--minimax_music_rvq_vae_model_name_or_path`

- **What**: MiniMax Music `language_model` training only: DAV/audio VAE repository, local directory, or `dav.pth` file used before the RVQ encoder during VAE caching.
- **Default**: unset; `--pretrained_vae_model_name_or_path` is used first, then `SimpleTuner/MiniMax-Music-3-Encoder`.
- **Notes**: This is the waveform-to-DAV-latent encoder stage. The RVQ encoder then converts those DAV latents into the code tensor the global LM learns to predict.

### `--minimax_music_lm_adapter`

- **What**: Path to a language-model LoRA (`pytorch_lora_weights.safetensors` with `language_model.`-prefixed keys, as produced by `--minimax_music_train_component=language_model`) applied to the Qwen3 planner while pre-caching DiT conditioning.
- **Related**: `--minimax_music_lm_adapter_strength` (default `1.0`) scales the adapter delta.
- **Notes**: Use a fresh text-embed cache directory when changing the adapter or its strength; cached embeddings are not invalidated automatically.

### `--minimax_music_lm_precache_mode`

- **What**: How the Qwen3 planner produces the cached conditioning for DiT training.
- **Choices**: `text-only` (default), `audio-only`, `audio+text`
- **Notes**:
  - `text-only` samples an autoregressive rollout from the caption and lyrics (the stock behaviour). The hidden states describe the planner's own imagined track, not the training audio.
  - `audio-only` teacher-forces the sample's ground-truth RVQ codes (`audio_tokens_path` metadata, raw per-codebook indices) through the planner with no text prefix; `audio+text` prepends the caption and lyrics. Both align the per-frame hidden states one-to-one with the DAV latents and truncate the codes to the audio window the VAE cache covers.
  - Use a fresh text-embed cache directory when changing modes.

### `--minimax_h3_target_mode`

- **What**: Controls whether MiniMax-H3 includes target audio rows.
- **Choices**: `auto`, `video`, `av`
- **Default**: `auto`
- **Notes**:
  - `auto` resolves to `av` when enabled audio data is detected and to `video` otherwise. Validation uses the same detected-data default.
  - Set `minimax_h3_target_mode` or `h3_target_mode` to `av` in a data backend entry to opt an auto-split or explicit audio backend into joint audio-video training.

### `--minimax_h3_sparse_attention`

- **What**: Enables experimental train-aware 3D block sparse attention for MiniMax-H3 target-video tokens.
- **Choices**: `disabled`, `moba3d`
- **Default**: `disabled`
- **Related options**:
  - `minimax_h3_sparse_block_shape`: comma- or `x`-separated `(T,H,W)` dimensions whose product is 128. Default: `1,8,16`.
  - `minimax_h3_sparse_video_kv_fraction`: fraction of target-video KV blocks selected per target-video query block. Default: `0.5`.
  - `minimax_h3_sparse_share_heads`: share routes across attention heads. Default: `false`.
  - `minimax_h3_sparse_start_layer`: keep earlier transformer layers dense. Default: `0`.
- **Notes**:
  - Text, audio, reference context, and non-target queries remain dense.
  - Requires CUDA FlexAttention. Ulysses context parallelism is supported with `context_parallel_strategy=alltoall`; ring context parallelism and TREAD are incompatible.
  - MiniMax has not released its exact H3 sparse routing configuration. This approximation is intended for controlled fine-tuning experiments and is not a guaranteed performance optimization.

### `--fuse_qkv_projections`

- **What**: Fuses the QKV projections in the model's attention blocks to make more efficient use of hardware.
- **Note**: Only available with NVIDIA H100 or H200 with Flash Attention 3 installed manually.

### `--offload_during_startup`

- **What**: Offloads text encoder weights to CPU when VAE caching is going.
- **Why**: This is useful for large models like HiDream and Wan 2.1, which can OOM when loading the VAE cache. This option does not impact quality of training, but for very large text encoders or slow CPUs, it can extend startup time substantially with many datasets. This is disabled by default due to this reason.

### `--offload_during_save`

- **What**: Temporarily move the entire pipeline to CPU while `save_hooks.py` prepares checkpoints so that all FP8/quantized weights are written off-device.
- **Why**: Saving fp8-quanto weights can spike VRAM usage (for example, during `state_dict()` serialization). This option keeps the model on the accelerator for training but offloads it briefly when a save is triggered to avoid CUDA OOMs.
- **Tip**: Enable this only when saving fails with OOM errors; the loader moves the model back afterward so training resumes seamlessly.

### `--delete_model_after_load`

- **What**: Deletes model files from the HuggingFace cache after they are loaded into memory.
- **Why**: Reduces disk usage for budget-constrained setups that bill by gigabyte used. After models are loaded into VRAM/RAM, the on-disk cache is no longer needed until the next run. This shifts burden from storage to network bandwidth on subsequent runs.
- **Notes**:
  - The VAE is **not** deleted if validation is enabled, as it's needed for generating validation images.
  - Text encoders are deleted after the data backend factory completes startup (after embed caching).
  - Transformer/UNet models are deleted immediately after loading.
  - On multi-node setups, only local-rank 0 on each node performs the deletion. Deletion failures are silently ignored to handle race conditions on shared network storage.
  - This does **not** affect saved training checkpoints — only the pre-trained base model cache.

### `--text_embed_full_cache`

- **What**: Stores the full raw text encoder output in the text embed cache.
- **Default**: `False`
- **Why**: The default allows model-specific compact cache layouts. For example, Ideogram 4 projects its 13-layer Qwen hidden-state stack through the transformer's frozen `llm_cond_norm` and `llm_cond_proj` layers before writing cache files; those layers stay frozen for both LoRA and full transformer training.
- **When to use**: Enable this for cache compatibility debugging, when you intentionally need raw unprojected text encoder features, or when adapting an Ideogram-style architecture for scratch training where the text projection is not a fixed pretrained component.

### `--text_cache_ondemand`

- **What**: Skips full text-cache pre-computation and encodes missing prompt embeddings when training or validation requests them.
- **Default**: `False`
- **Behavior**: Existing cache entries are still read and newly encoded misses are written. Text encoders remain loaded because they are needed after startup.
- **Dataloader override**: A `text_embeds` backend can enable this independently with `"text_cache_ondemand": true`.

### `--cosmos3_reasoner_component`

- **What**: Hugging Face repo id or local path for the frozen Cosmos3 reasoner component.
- **Default**: `auto`
- **Use**: Cosmos3 text cache uses this component to write per-layer reasoner K/V entries.
- **Auto choices**: `SimpleTuner/cosmos3-component-reasoning-layers-bf16-edge`, `SimpleTuner/cosmos3-component-reasoning-layers-bf16-nano`, `SimpleTuner/cosmos3-component-reasoning-layers-bf16-super`, `SimpleTuner/cosmos3-component-reasoning-layers-bf16-super-i2v`, `SimpleTuner/cosmos3-component-reasoning-layers-bf16-super-t2i`.
- **Note**: Cosmos3 forces on-demand text cache because reasoner cache keys include sample geometry.

### `--cosmos3_generator_component`

- **What**: Hugging Face repo id or local path for the Cosmos3 generation-only transformer component.
- **Default**: `auto`
- **Use**: `auto` selects the matching Edge, Nano, Super, Super-I2V, or Super-T2I component.
- **Auto choices**: `SimpleTuner/cosmos3-component-generation-layers-bf16-edge`, `SimpleTuner/cosmos3-component-generation-layers-bf16-nano`, `SimpleTuner/cosmos3-component-generation-layers-bf16-super`, `SimpleTuner/cosmos3-component-generation-layers-bf16-super-i2v`, `SimpleTuner/cosmos3-component-generation-layers-bf16-super-t2i`.
- **Note**: The component omits the in-transformer reasoner weights and requires reasoner K/V entries.

### `--text_cache_disable`

- **What**: Disables writes to every text embedding cache while retaining reads from existing entries.
- **Default**: `False`
- **Behavior**: Implies `--text_cache_ondemand`; missing embeddings are encoded when requested but are not stored.
- **Dataloader override**: When the global option is false, individual `text_embeds` backends can enable this with `"text_cache_disable": true`.

### `--trust_remote_code`

- **What**: Allows Transformers and tokenizers to execute custom Python code from the model repository when a checkpoint depends on upstream custom classes.
- **Default**: `False`
- **Why**: Required for ACE-Step v1.5 checkpoints, which ship custom `AutoModel` and tokenizer code in the upstream repository.
- **Warning**: Enable this only for model repositories you trust.

### `--diffusion_blocks_config`

- **What**: JSON object or JSON file path enabling block-wise diffusion-transformer training.
- **Required key**: `layers_per_block` sets the maximum consecutive denoiser layers executed for one noise range.
- **Optional keys**: `overlap` (default `0.05`), `blocks_to_train`, `block_paths`, and `timestep_boundaries`.
- **Behavior**: Samples one noise-range block per batch, executes only its layer group, and automatically enables unused-parameter detection for DDP.
- **Limits**: Transformer denoisers only. See [DiffusionBlocks](experimental/DIFFUSION_BLOCKS.md) for compatibility and inference requirements.

### `--musubi_blocks_to_swap`

- **What**: Musubi block swap for LongCat-Video, Wan, LTXVideo, Kandinsky5-Video, Qwen-Image, Flux, Flux.2, zlab i1, Cosmos2Image, HunyuanVideo, and Krea 2 — keep the last N transformer blocks on CPU and stream weights per block during forward.
- **Default**: `0` (disabled)
- **Notes**: Musubi-style weight offload; reduces VRAM at a throughput cost and is skipped when gradients are enabled.

### `--musubi_block_swap_device`

- **What**: Device string for storing swapped transformer blocks (e.g., `cpu`, `cuda:0`).
- **Default**: `cpu`
- **Notes**: Only used when `--musubi_blocks_to_swap` > 0.

### `--ramtorch`

- **What**: Replaces `nn.Linear` layers with RamTorch CPU-streamed implementations.
- **Why**: Shares Linear weights in CPU memory and streams them to the accelerator to reduce VRAM pressure.
- **Notes**:
  - Requires CUDA or ROCm (not supported on Apple/MPS).
  - Automatically enables `--set_grads_to_none`.

### `--ramtorch_target_modules`

- **What**: Comma-separated glob patterns limiting which Linear modules are converted to RamTorch.
- **Default**: All Linear layers are converted when no pattern is provided.
- **Notes**:
  - Matches fully qualified module names or class names using `fnmatch` glob syntax.
  - Patterns must include a trailing `.*` wildcard to match layers inside a block. For example, `transformer_blocks.0.*` matches all layers inside block 0, while `transformer_blocks.*` matches all transformer blocks. A bare name like `transformer_blocks.0` without `.*` will also work (it is expanded automatically), but the explicit wildcard form is recommended for clarity.
  - Example: `"transformer_blocks.*,single_transformer_blocks.0.*,single_transformer_blocks.1.*"`

### `--ramtorch_text_encoder`

- **What**: Applies RamTorch replacements to all text encoder Linear layers.
- **Default**: `False`

### `--ramtorch_vae`

- **What**: Experimental RamTorch conversion for the VAE mid-block Linear layers only.
- **Default**: `False`
- **Notes**: VAE up/down convolutional blocks are left unchanged.

### `--ramtorch_controlnet`

- **What**: Applies RamTorch replacements to ControlNet Linear layers when training a ControlNet.
- **Default**: `False`

### `--ramtorch_transformer_percent`

- **What**: Percentage (0-100) of transformer Linear layers to offload with RamTorch.
- **Default**: `100` (all eligible layers)
- **Why**: Allows partial offloading to balance VRAM savings against performance. Lower values keep more layers on GPU for faster training while still reducing memory usage.
- **Notes**: Layers are selected from the beginning of module traversal order. Can be combined with `--ramtorch_target_modules`.

### `--ramtorch_text_encoder_percent`

- **What**: Percentage (0-100) of text encoder Linear layers to offload with RamTorch.
- **Default**: `100` (all eligible layers)
- **Why**: Allows partial offloading of text encoders when `--ramtorch_text_encoder` is enabled.
- **Notes**: Only applies when `--ramtorch_text_encoder` is enabled.

### `--ramtorch_disable_sync_hooks`

- **What**: Disable CUDA synchronization hooks that are added after RamTorch layers.
- **Default**: `False` (sync hooks enabled)
- **Why**: Sync hooks fix race conditions in RamTorch's ping-pong buffering system that can cause non-deterministic outputs. Disabling may improve performance but risks incorrect results.
- **Notes**: Only disable if you experience issues with sync hooks or want to test without them.

### `--ramtorch_disable_extensions`

- **What**: Only apply RamTorch to Linear layers, skip Embedding/RMSNorm/LayerNorm/Conv.
- **Default**: `True` (extensions disabled)
- **Why**: SimpleTuner extends RamTorch beyond Linear layers to include Embedding, RMSNorm, LayerNorm, and Conv layers. Use this to disable those extensions and only offload Linear layers.
- **Notes**: May reduce VRAM savings but can help debug issues with the extended layer types.

### `--pretrained_model_name_or_path`

- **What**: Path to the pretrained model or its identifier from <https://huggingface.co/models>.
- **Why**: To specify the base model you'll start training from. Use `--revision` and `--variant` to specify specific versions from a repository. This also supports single-file `.safetensors` paths for SDXL, Flux, and SD3.x.

### `--pretrained_transformer_model_name_or_path`

- **What**: Optional path to pretrained transformer weights or their identifier from <https://huggingface.co/models>.
- **Default**: `None` (the transformer source stays tied to `--pretrained_model_name_or_path` for loaders that support this override)
- **Why**: Use this when the transformer component lives in a separate repository, local folder, or checkpoint from the base model package.
- **Notes**: Pair with `--pretrained_transformer_subfolder` when the transformer weights are inside a subfolder of that path.

### `--pretrained_t5_model_name_or_path`

- **What**: Path to the pretrained T5 model or its identifier from <https://huggingface.co/models>.
- **Why**: When training PixArt, you might want to use a specific source for your T5 weights so that you can avoid downloading them multiple times when switching the base model you train from.

### `--pretrained_gemma_model_name_or_path`

- **What**: Path to the pretrained Gemma model or its identifier from <https://huggingface.co/models>.
- **Why**: When training Gemma-based models (for example LTX-2, Sana, or Lumina2), you can point at a shared Gemma checkpoint without changing the base diffusion model path.

### `--qwen_text_encoder_model_name_or_path`

- **What**: Path to a pretrained Qwen text encoder model or its identifier from <https://huggingface.co/models>.
- **Default**: `None` (use the Qwen text encoder source defined by the selected model).
- **Why**: Use this to share or replace the Qwen text encoder used by Qwen-based model families without editing the Hugging Face cache.
- **Notes**: This applies to model families with one Qwen text encoder. If a model family defines multiple Qwen text encoders, the option is ignored and SimpleTuner logs a warning.

### `--max_grounding_entities`

- **What**: Maximum number of grounding entities per image for GLIGEN-style spatial annotations.
- **Default**: `0` (disabled)
- **Why**: When set to a value greater than 0, the grounding pipeline is enabled. Each sample is padded to this number of entity slots. Typical values are 4-16.
- **Notes**: Requires `.bbox` sidecar files alongside images or a `bbox_column` in parquet/HuggingFace datasets. See [DATALOADER.md](DATALOADER.md#grounding-spatial-annotations) for details.

### `--pretrained_grounding_model_name_or_path`

- **What**: Optional pretrained model for per-entity image feature extraction (e.g., `facebook/dinov2-large`).
- **Default**: None (disabled)
- **Why**: When set, entity crops are encoded through the specified vision model to produce per-entity image features alongside text embeddings and bounding box coordinates.

### `--custom_text_encoder_intermediary_layers`

- **What**: Override which hidden state layers to extract from the text encoder for FLUX.2 models.
- **Format**: JSON array of layer indices, e.g., `[10, 20, 30]`
- **Default**: Model-specific defaults are used when not set:
  - FLUX.2-dev (Mistral-3): `[10, 20, 30]`
  - FLUX.2-klein (Qwen3): `[9, 18, 27]`
- **Why**: Allows experimentation with different text encoder hidden state combinations for custom alignment or research purposes.
- **Note**: This option is experimental and only applies to FLUX.2 models. Changing layer indices will invalidate cached text embeddings and require regenerating them. The number of layers must match the model's expected input (3 layers).

### `--gradient_checkpointing`

- **What**: During training, gradients will be calculated layerwise and accumulated to save on peak VRAM requirements at the cost of slower training.

### `--gradient_checkpointing_interval`

- **What**: Model-dependent interval for transformer block checkpointing. A value of 1 is effectively the same as leaving `--gradient_checkpointing` enabled.
- **Note**: Flux, Flux.2, Flux.3 Image Klein, Krea 2, LTXVideo2, MageFlow, Qwen Image 2.1, Z-Image, and Wan use contiguous chunks of *n* blocks on whole-block paths. Other families that expose this option may use the older "checkpoint every *n*-th block" behavior. Larger contiguous groups save fewer boundary states but still recompute the checkpointed blocks. Measure the speed and peak-memory tradeoff; see [Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md#qwen-image-21).

### `--gradient_checkpointing_segment_stride`

- **What**: Start a checkpointed segment every *n* blocks on supported segmented whole-block paths.
- **Example**: With `--gradient_checkpointing_interval=2` and `--gradient_checkpointing_segment_stride=4`, SimpleTuner checkpoints two blocks, runs the next two blocks normally, and repeats.
- **Note**: Only takes effect on model families that expose segmented whole-block support in the installed SimpleTuner version. Unsupported families log a warning and ignore the value. The stride must be at least the interval. See [Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md).

### `--gradient_checkpointing_backend`

- **Choices**: `torch`, `torch-ffn`, `unsloth`, `unsloth-ffn`
- **What**: Select the implementation and scope for gradient checkpointing.
  - `torch` (default): checkpoint the whole supported block and recompute activations during backward.
  - `torch-ffn`: checkpoint only the feed-forward side on models that expose a clean FFN boundary.
  - `unsloth`: checkpoint the whole supported block and offload saved tensors to CPU.
  - `unsloth-ffn`: checkpoint only the feed-forward side and offload its saved tensors to CPU.
- **Note**: Only effective when `--gradient_checkpointing` is enabled. The `unsloth` variants require CUDA. FFN-only variants currently support Chroma, Flux, Krea 2, LTXVideo2, MageFlow, Wan, and Z-Image, and fail loudly when the model does not expose that scope. See [Unsloth-style checkpointing](experimental/UNSLOTH_CHECKPOINTING.md) for measured tradeoffs.

### `--gradient_checkpointing_offload_attention`

- **What**: Offload attention-side saved activations to CPU on models with a clean attention/FFN boundary.
- **Why**: When transfer is cheaper than recomputing attention, this can reduce VRAM without paying the full attention rematerialization cost.
- **Note**: This can be enabled by itself. It can also be combined with any checkpoint backend that the model supports. It only takes effect on model families that expose a clean attention/FFN boundary in the installed SimpleTuner version; unsupported model families fail loudly.

### `--gradient_checkpointing_offload_pin_memory_max_buckets`

- **Default**: `12`
- **What**: Maximum number of distinct pinned CPU tensor buckets used by activation offload.
- **Why**: Pinned memory improves CPU/GPU transfer behavior, but variable resolutions and text lengths can create rare tensor shapes. Once this cap is reached, new bucket shapes use normal CPU memory instead.
- **Note**: Set `0` to disable pinned-memory pooling for activation offload.

### `--gradient_checkpointing_offload_prefetch`

- **Default**: `false`
- **What**: Learn the backward restore order for labeled offloaded activations and prefetch likely next tensors back to GPU.
- **Why**: JIT H2D restore usually cannot overlap much. Prefetch can hide some transfer behind backward compute after the order stabilizes.
- **Note**: Experimental and only active with `--gradient_checkpointing_offload_attention`.

### `--refiner_training`

- **What**: Enables training a custom mixture-of-experts model series. See [Mixture-of-Experts](MIXTURE_OF_EXPERTS.md) for more information on these options.

## Precision

### `--quantize_via`

- **Choices**: `cpu`, `accelerator`, `pipeline`
  - On `accelerator`, it may work moderately faster at the risk of possibly OOM'ing on 24G cards for a model as large as Flux.
  - On `cpu`, quantisation takes about 30 seconds. (**Default**)
  - `pipeline` delegates quantization to Diffusers using `--quantization_config` or pipeline-capable presets (e.g., `nf4-bnb`, `int8-torchao`, `fp8-torchao`, `int8-quanto`, or `.gguf` checkpoints).

### `--adapter_model_precision`

- **Choices**: `no_change` (default), `fp32`.
- `no_change` preserves existing adapter precision behavior. `fp32` stores trainable LoRA/LyCORIS parameters and auxiliary trainable modules in FP32 while frozen base weights retain their configured precision. Enabled text encoder adapters are also upcast.
- FP32 can preserve updates that would round away in BF16. It increases adapter, gradient, and optimizer-state memory; mixed-precision forward computation remains controlled by `--mixed_precision`.
- Requires `--model_type=lora` and an optimizer that supports FP32 parameters, such as `torch-adamw` or `optimi-adamw`. `adamw_bf16` is incompatible. This option does not quantize adapters.

### `--base_model_precision`

- **What**: Reduce model precision and train using less memory. There are three supported quantisation backends: BitsAndBytes (pipeline), TorchAO (pipeline or manual), and Optimum Quanto (pipeline or manual).

#### Diffusers pipeline presets

- `nf4-bnb` loads through Diffusers with a 4-bit NF4 BitsAndBytes config (CUDA only). Requires `bitsandbytes` and a diffusers build with BnB support.
- `int4-torchao`, `int8-torchao`, `fp8-torchao`, and `fp8wo-torchao` use a TorchAoConfig via Diffusers (CUDA). Requires `torchao` and a recent diffusers/transformers build.
- `int8-quanto`, `int4-quanto`, `int2-quanto`, `fp8-quanto`, and `fp8uz-quanto` use QuantoConfig via Diffusers. Diffusers maps FP8-NUZ to float8 weights; use manual quanto quantization if you need the NUZ variant.
- `.gguf` checkpoints are auto-detected and loaded with `GGUFQuantizationConfig` when available. Install recent diffusers/transformers for GGUF support.

#### Optimum Quanto

Provided by Hugging Face, the optimum-quanto library has robust support across all supported platforms.

- `int8-quanto` is the most broadly compatible and probably produces the best results
  - fastest training for RTX4090 and probably other GPUs
  - uses hardware-accelerated matmul on CUDA devices for int8, int4
    - int4 is still abysmally slow
  - works with `TRAINING_DYNAMO_BACKEND=inductor` (`torch.compile()`)
- `fp8uz-quanto` is an experimental fp8 variant for CUDA and ROCm devices.
  - better-supported on AMD silicon such as Instinct or newer architecture
  - can be slightly faster than `int8-quanto` on a 4090 for training, but not inference (1 second slower)
  - works with `TRAINING_DYNAMO_BACKEND=inductor` (`torch.compile()`)
- `fp8-quanto` will not (currently) use fp8 matmul, does not work on Apple systems.
  - does not have hardware fp8 matmul yet on CUDA or ROCm devices, so it will possibly be noticeably slower than int8
    - uses MARLIN kernel for fp8 GEMM
  - incompatible with dynamo, will automatically disable dynamo if the combination is attempted.

#### TorchAO

A newer library from Pytorch, AO allows us to replace the linears and 2D convolutions (eg. unet style models) with quantised counterparts.
<!-- Additionally, it provides an experimental CPU offload optimiser that essentially provides a simpler reimplementation of DeepSpeed. -->

- `int8-torchao` will reduce memory consumption to the same level as any of Quanto's precision levels
  - at the time of writing, runs slightly slower (11s/iter) than Quanto does (9s/iter) on Apple MPS
  - When not using `torch.compile`, same speed and memory use as `int8-quanto` on CUDA devices, unknown speed profile on ROCm
  - When using `torch.compile`, slower than `int8-quanto`
- `fp8-native` and `fp8-torchao` require Ada Lovelace (RTX 40/L40S), Hopper (H100/H200), or newer accelerators with FP8 scaled matmul support
- `fp8-transformerengine` replaces eligible Linear layers with TransformerEngine FP8 modules and wraps the model forward with TE FP8 autocast. Install with `pip install 'simpletuner[transformerengine]'`; this preset is intended for Ada Lovelace, Hopper, or newer CUDA accelerators.

##### Optimisers

TorchAO includes generally-available 4bit and 8bit optimisers: `ao-adamw8bit`, `ao-adamw4bit`

It also provides two optimisers that are directed toward Hopper (H100 or better) users: `ao-adamfp8`, and `ao-adamwfp8`

#### SDNQ (SD.Next Quantization Engine)

[SDNQ](https://github.com/disty0/sdnq) is a quantization library optimized for training that works across all platforms: AMD (ROCm), Apple (MPS), and NVIDIA (CUDA). It provides quantized training with stochastic rounding and quantized optimizer states for memory efficiency.

##### Recommended Precision Levels

**For full finetuning** (model weights are updated):
- `uint8-sdnq` - Best balance of memory savings and training quality
- `uint16-sdnq` - Higher precision for maximum quality (e.g., Stable Cascade)
- `int16-sdnq` - Signed 16-bit alternative
- `fp16-sdnq` - Quantized FP16, maximum precision with SDNQ benefits
- `fp8-sdnq` - FP8 weights with SDNQ native FP8 matmul, intended for H100/H200-class accelerators

**For LoRA training** (frozen base model weights):
- `int8-sdnq` - Signed 8-bit, good general purpose choice
- `int6-sdnq`, `int5-sdnq` - Lower precision, smaller memory
- `uint5-sdnq`, `uint4-sdnq`, `uint3-sdnq`, `uint2-sdnq` - Aggressive compression

**Note:** `int7-sdnq` is available but not recommended (slow and not much smaller than int8).

**Important:** Below 5-bit precision, SDNQ automatically enables SVD (Singular Value Decomposition) with 8 steps to maintain quality. SVD takes longer to quantize and is non-deterministic, which is why Disty0 provides pre-quantized SVD models on HuggingFace. SVD adds compute overhead during training, so avoid for full finetuning where weights are actively updated.

**Key features:**
- Cross-platform: Works identically on AMD, Apple, and NVIDIA hardware
- Training-optimized: Uses stochastic rounding to reduce quantization error accumulation
- Memory efficient: Supports quantized optimizer state buffers
- Decoupled matmul: Weight precision and matmul precision are independent (INT8/FP8/FP16 matmul available)

##### SDNQ Native Matmul Options

- `--sdnq_weights_dtype` - Override the SDNQ storage dtype, e.g. `float8_e4m3fn`, `int8`, or `uint4`.
- `--sdnq_quantized_matmul_dtype` - Matmul dtype: `auto`, `int8`, `float8_e4m3fn`, `fp8`, `float16`, or `fp16`.
- `--sdnq_group_size` - Quantization group size. Use `-1` for whole-tensor/static matmul; `fp8-sdnq` defaults to `-1`, older SDNQ presets default to `32`.
- `--sdnq_use_quantized_matmul` - Enable or disable SDNQ quantized matmul. If unset, `fp8-sdnq` uses native FP8 matmul only when SDNQ compile mode and FP8 matmul support are both available; other presets follow SDNQ compile availability.
- `--sdnq_compile_mode` - `auto`, `compile`, or `eager`. Controls SDNQ's internal `torch.compile` use. SDNQ currently requires compile mode for quantized matmul; eager mode uses dequantized matmul.
- `--sdnq_use_static_quantization`, `--sdnq_use_stochastic_rounding`, `--sdnq_dequantize_fp32` - Override SDNQ training quantization defaults.
- `--sdnq_use_svd`, `--sdnq_svd_rank`, `--sdnq_svd_steps` - Override SVDQuant behavior for low-bit SDNQ presets.
- `--sdnq_use_hadamard`, `--sdnq_hadamard_group_size` - Enable and configure SDNQ Hadamard rotation.
- `--sdnq_modules_to_not_convert`, `--sdnq_modules_to_not_use_matmul` - JSON array, file path, or comma-separated module patterns.
- `--sdnq_modules_dtype_dict`, `--sdnq_modules_quant_config` - JSON objects or file paths for SDNQ per-module dtype and quantization overrides.

##### SDNQ Optimisers

SDNQ includes optimizers with optional quantized state buffers for additional memory savings:

- `sdnq-adamw` - AdamW with quantized state buffers (uint8, group_size=32)
- `sdnq-adamw+no_quant` - AdamW without quantized states (for comparison)
- `sdnq-adafactor` - Adafactor with quantized state buffers
- `sdnq-came` - CAME optimizer with quantized state buffers
- `sdnq-lion` - Lion optimizer with quantized state buffers
- `sdnq-muon` - Muon optimizer with quantized state buffers
- `sdnq-muon+quantized_matmul` - Muon with INT8 matmul in zeropower computation

All SDNQ optimizers use stochastic rounding by default and can be configured with `--optimizer_config` for custom settings like `use_quantized_buffers=false` to disable state quantization.

**Muon-specific options:**
- `use_quantized_matmul` - Enable INT8/FP8/FP16 matmul in zeropower_via_newtonschulz5
- `quantized_matmul_dtype` - Matmul precision: `int8` (consumer GPUs), `fp8` (datacenter), `fp16`
- `zeropower_dtype` - Precision for zeropower computation (ignored when `use_quantized_matmul=True`)
- Prefix args with `muon_` or `adamw_` to set different values for Muon vs AdamW fallback

**Pre-quantized models:** Disty0 provides pre-quantized uint4 SVD models at [huggingface.co/collections/Disty0/sdnq](https://huggingface.co/collections/Disty0/sdnq). Load these normally, then convert with `convert_sdnq_model_to_training()` after importing SDNQ (SDNQ must be imported before loading to register with Diffusers).

**Note on checkpointing:** SDNQ training models are saved in both native PyTorch format (`.pt`) for training resumption and safetensors format for inference. The native format is required for proper training resumption as SDNQ's `SDNQTensor` class uses custom serialization.

**Disk space tip:** To save disk space, you can keep only the quantized weights and use SDNQ's [dequantize_sdnq_training.py](https://github.com/Disty0/sdnq/blob/main/scripts/dequantize_sdnq_training.py) script to dequantize when needed for inference.

### `--quantization_config`

- **What**: JSON object or file path describing Diffusers `quantization_config` overrides when using `--quantize_via=pipeline`.
- **How**: Accepts inline JSON (or a file) with per-component entries. Keys may include `unet`, `transformer`, `text_encoder`, or `default`.
- **Examples**:

```json
{
  "unet": {"load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "bfloat16"},
  "text_encoder": {"quant_type": {"group_size": 128}}
}
```

This example enables 4-bit NF4 BnB on the UNet and TorchAO int4 on the text encoder.

#### Torch Dynamo

Enable `torch.compile()` from the WebUI by visiting **Hardware → Accelerate (advanced)** and setting **Torch Dynamo Backend** to your preferred compiler (for example, *inductor*). Additional toggles let you pick an optimisation **mode**, enable **dynamic shape** guards, or opt into **regional compilation** to speed up cold starts on very deep transformer models.

The same configuration can be expressed in `config/config.env`:

```bash
TRAINING_DYNAMO_BACKEND=inductor
```

You can optionally pair this with `--dynamo_mode=max-autotune` or the other Dynamo flags exposed in the UI for finer control.

Note that the first several steps of training will be slower than usual because of compilation occuring in the background.

To persist the settings in `config.json`, add the equivalent keys:

```json
{
  "dynamo_backend": "inductor",
  "dynamo_mode": "max-autotune",
  "dynamo_fullgraph": false,
  "dynamo_dynamic": false,
  "dynamo_use_regional_compilation": true
}
```

Omit any entries you want to inherit from Accelerate’s defaults (for example, leave out `dynamo_mode` to use automatic selection).

### `--dynamo_wrapper`

Select the host-side wrapper used by TorchInductor. `cpp` is the default and reduces Python dispatch overhead for large compiled regions. Set `python` to retain the wrapper behavior used by earlier SimpleTuner releases. SimpleTuner applies the selection before loading or compiling graphs and includes it in generated Mega-Cache names and manifests.

### `--dynamo_cache_export`

Optional path for a cumulative PyTorch `torch.compile` Mega-Cache blob. At startup, SimpleTuner loads a compatible blob from this path before any model compilation. After the first successful optimizer step it exports the compiled AOTAutograd, Inductor, Triton, autotuning, and PGO artifacts so a later training failure does not discard the cold compile. At normal shutdown it re-exports only when PyTorch reports additional artifact keys, such as those generated for a newly encountered latent shape.

When the value ends in a path separator, identifies an existing directory, or has no filename suffix, SimpleTuner generates a stable filename in that directory. The generated name includes the model family and flavour, accelerator, PyTorch runtime digest, and a digest of graph-relevant configuration such as precision, attention, checkpointing, and LoRA layout. Supplying an explicit filename such as `ltx25-h100.ptcache` uses that name unchanged.

SimpleTuner writes a compatibility manifest beside the blob as `<path>.manifest.json`. The manifest records the exact PyTorch, Triton, CUDA/ROCm, Python, platform, and accelerator identity plus advisory model and compilation configuration signatures. An obvious runtime mismatch is rejected before loading; PyTorch's own cache keys and guards remain authoritative for graph, dtype, stride, and shape compatibility. If no entry covers a batch, training continues with normal runtime compilation and the new artifacts are merged into the next export.

Use runtime-specific paths to avoid replacing a useful cache when changing compiler or hardware versions, for example:

```json
{
  "dynamo_backend": "inductor",
  "dynamo_wrapper": "cpp",
  "dynamo_use_regional_compilation": true,
  "dynamo_cache_export": "compiler-caches/ltx25-h100-torch2.11-cu128.ptcache"
}
```

Compiler cache blobs contain generated executable code. Load them only from paths and repositories you trust.

### `--dynamo_cache_export_after_first_step`

When `true` (the default), export the Dynamo Mega-Cache immediately after the first successful optimizer step. This protects the expensive initial compile if training later fails. SimpleTuner also checks for new compiler artifact keys after every successful scheduled, manual, rolling, or epoch checkpoint and at normal training completion. Set this option to `false` to skip only the first-step export.

### `--dynamo_hub_repo_id`

Optional Hugging Face model repository used with `--dynamo_cache_export`. SimpleTuner checks the configured relative blob path in this repository before falling back to the local path. If compilation adds artifacts, the blob and manifest are written locally and published together in one Hub commit. A missing repository is created as private. Existing repositories retain their current visibility.

Absolute local export paths use only their filename on the Hub. Relative paths are preserved, so `compiler-caches/ltx25.ptcache` is stored under the same repository subdirectory. For a directory value, SimpleTuner looks for the same generated standard filename locally and on the Hub. Authentication uses `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or the standard Hugging Face token cache. Hub failures never abort training; the local cache remains available for a later upload attempt.

### `--attention_mechanism`

Alternative attention mechanisms are supported, with varying levels of compatibility or other trade-offs:

- `diffusers` uses PyTorch’s native SDPA kernels.
- `xformers` enables Meta’s [xformers](https://github.com/facebookresearch/xformers) attention kernel (training + inference) when the underlying model exposes `enable_xformers_memory_efficient_attention`.
- `flash-attn`, `flash-attn-2`, `flash-attn-3`, and `flash-attn-3-varlen` hook into Diffusers’ new `attention_backend` helper to route attention through FlashAttention v1/2/3 kernels. Install the corresponding `flash-attn` / `flash-attn-interface` wheels and note that FA3 currently requires Hopper GPUs.
- `flex` selects PyTorch 2.5’s FlexAttention backend (FP16/BF16 on CUDA). You must compile/install the Flex kernels separately — see [documentation/attention/FLEX.md](attention/FLEX.md).
- `kohaku-fa` uses vendored CuTe kernels on A100 (sm_80), SM86 Ampere (RTX 30 series/A40), Ada (RTX 40 series/L40S, sm_89), Hopper (sm_90), RTX Blackwell (sm_120), and GB10 (DGX / RTX Spark, sm_121). B200/B300 (sm_100/sm_103) retain the vendored [KohakuFA](https://github.com/KohakuBlueleaf/KohakuFA) backend. The `cuda` and `cuda13` extras include the standard CuTe dependencies: PyTorch >= 2.11, CUTLASS DSL >= 4.8, TVM FFI >= 0.1.14, Ninja >= 1.11 and a C++17 compiler; the native extension builds on first use. B200/B300 require PyTorch >= 2.9 and Triton >= 3.7. Supported calls use FP16/BF16 Q/K/V, boolean masks, head dimensions 1..512 and grouped-query attention. CuTe preserves separate unscaled score maxima and logarithmic normalization, rounds P and dS once to the input dtype, accumulates products in FP32, and applies dQ/dK scaling after accumulation. The backward delta uses the actual rounded forward output. Large batch/head products above 65,535 use flattened launch grids. Selected schedules respect PyTorch's live deterministic policy; unordered atomic backward raises in strict mode and warns in warning-only mode. GB10 on Linux ARM64 needs CUDA-enabled ARM64 PyTorch, `python -m pip install 'nvidia-cutlass-dsl[cu13]>=4.8,<4.9'`, and `export CUTE_DSL_ARCH=sm_121a`. Optional bounded FA4 schedules require the exact [qualified upstream installation](https://github.com/SimpleTuner-io/KohakuFA-CuTe#install); the standard CuTe path requires no external attention package.
- `kohaku-fa-auto` is the default training policy. Compatible calls on sm_80/sm_86/sm_89/sm_90/sm_120/sm_121 use CuTe when its dependencies are installed. CPU/MPS, unsupported GPUs, B200/B300, FP32 inputs, dropout, additive masks, unsupported shapes, context parallelism and MiniMax-H3 sparse attention use native SDPA. Evaluation also uses native attention. Selected kernel import, build and execution errors propagate. Use `diffusers` to select native SDPA explicitly. Attention-call benchmarks do not establish a full training speedup.
- `metal-flash-attention` wraps the Universal Metal Flash Attention PyTorch custom-op backend on Apple Silicon. Install the UMFA `examples/pytorch-custom-op-ffi` package first; SimpleTuner routes attention through PyTorch's MPS SDPA dispatcher, which current UMFA builds register. Eligible MPS FP32/FP16/BF16 4D SDPA calls — any head count including single-head, any sequence length, transposed FLUX-style layouts, bool/additive masks up to 4D, and causal calls (training included — causal backward passes exact gradient parity) — encode directly into the PyTorch MPS command stream with no per-call synchronization, and FP16/BF16 inputs run native low-precision kernels with no FP32 promotion. Calls with dropout or `enable_gqa` fall back to PyTorch SDPA; older `PrivateUse1` builds are bypassed by `torch.device("mps")` tensors. SimpleTuner runs startup FP32/FP16/BF16 forward and autograd parity checks, plus causal forward parity, and rejects UMFA builds that do not match numerically or do not expose `get_dispatch_stats()`. `metal-flash-attention-int8` and `metal-flash-attention-int4` set UMFA's global blockwise quantization mode with `set_quantization_mode(ext.QUANT_INT8, ext.QUANT_BLOCK_WISE)` or `set_quantization_mode(ext.QUANT_INT4, ext.QUANT_BLOCK_WISE)`, clear it when switching backends, and require an additional startup check for attached autograd outputs, finite multi-head gradients, dispatcher-level bool/additive mask support, and no PyTorch fallback. Use `metal_sdpa_extension.get_dispatch_stats()` during a run to confirm `fp32_instream` (or `quantized_autograd` for the quantized aliases) increases and `pytorch_fallback` stays at `0`; all-true bool masks also increase `mask_all_true_skipped`. The extension additionally exposes `rope_scaled_dot_product_attention`, a fused RoPE+SDPA entry point matching the interleaved-pair rotary convention of FLUX.1/FLUX.2/Krea2/Z-Image; training flows through a fused autograd (inverse rotation on dQ/dK in backward); masked and GQA gradient calls fall back to eager rotation.
- `native-efficient`, `native-flash`, `native-math`, `native-npu`, and `native-xla` select the matching native attention backend. cuDNN SDPA is disabled for training and inference because it can return NaN gradients from finite inputs, including in cuDNN 9.27. The `cudnn` and `native-cudnn` selections are rejected; use `kohaku-fa-auto` or `native` instead.
- `sla` enables [Sparse–Linear Attention (SLA)](https://github.com/thu-ml/SLA), providing a fine-tunable sparse/linear hybrid kernel that can be used for both training and validation without additional gating.
  - Install the SLA package (for example via `pip install -e ~/src/SLA`) before selecting this backend.
  - SimpleTuner saves SLA’s learned projection weights into `sla_attention.pt` inside every checkpoint; keep this file with the rest of the checkpoint so resumes and inference retain the trained SLA state.
  - Because the backbone is tuned around SLA’s mixed sparse/linear behaviour, SLA will be required at inference time as well. See `documentation/attention/SLA.md` for a focused guide.
  - Use `--sla_config '{"topk":0.15,"blkq":32,"tie_feature_map_qk":false}'` (JSON or Python dict syntax) to override SLA runtime defaults if you need to experiment.
- `sageattention`, `sageattention-int8-fp16-triton`, `sageattention-int8-fp16-cuda`, and `sageattention-int8-fp8-cuda` wrap the corresponding [SageAttention](https://github.com/thu-ml/SageAttention) kernels. These are inference-oriented and must be used with `--sageattention_usage` to guard against accidental training.
  - In simplest terms, SageAttention reduces compute requirement for inference

The vendored CuTe package also exports `neighborhood_attention(q, k, v, spatial_shape=(height, width), window_size=(window_h, window_w), scale=None)` for explicit 2D neighborhood attention without NATTEN. It requires matching FP16/BF16 CUDA tensors shaped `[batch, heads, height*width, 64]`, stride and dilation one, and windows that fit the spatial shape. Boundary windows shift inward, including even windows. The default scale is `0.125`; autograd and `torch.compile` are supported. This API is separate from the SDPA backend selection and the LTX decoder’s 3D neighborhood kernels.

> ℹ️ The Flash/Flex/PyTorch backend selectors rely on Diffusers’ `attention_backend` dispatcher, so they currently benefit transformer-style models that already opt into that code path (Flux, Wan 2.x, LTXVideo, QwenImage, etc.). Classic SD/SDXL UNets still use PyTorch SDPA directly.

Using `--sageattention_usage` to enable training with SageAttention should be enabled with care, as it does not track or propagate gradients from its custom CUDA implementations for the QKV linears.

- This results in these layers being completely untrained, which might cause model collapse or slight improvements in short training runs.

---

## 📰 Publishing


### `--hf_dataset_token_names`

Dataset download seats. An ordered JSON array of Hugging Face seat names for round-robin Webshart and Hugging Face dataset reads. In Publishing → Authentication, save a read token for each name. Managed jobs receive the selected credentials at launch. CLI jobs read each token from the corresponding worker environment variable, for example `SIMPLETUNER_HF_TOKEN_TRANSFER2`. Each distributed rank starts at its own offset. An explicit per-dataset Webshart token takes precedence. Checkpoint uploads use the publishing login.

```json
{"hf_dataset_token_names": ["transfer", "transfer2", "transfer3"]}
```

### `--push_to_hub`

- **What**: If provided, your model will be uploaded to [Huggingface Hub](https://huggingface.co) once training completes. Using `--push_checkpoints_to_hub` will additionally push every intermediary checkpoint.

### `--push_to_hub_background`

- **What**: Uploads to Hugging Face Hub from a background worker so checkpoint pushes do not pause the training loop.
- **Why**: Keeps training and validation running while Hub uploads proceed asynchronously. Final uploads are still awaited before the run exits so failures surface.

### `--webhook_config`

- **What**: Configuration for webhook targets (e.g., Discord, custom endpoints) to receive real-time training events.
- **Why**: Allows you to monitor training runs with external tools and dashboards, receiving notifications at key training stages.
- **Notes**: The `job_id` field in webhook payloads can be populated by setting the `SIMPLETUNER_JOB_ID` environment variable before training:
  ```bash
  export SIMPLETUNER_JOB_ID="my-training-run-name"
  python train.py
  ```
This is useful for monitoring tools receiving webhooks from multiple training runs to identify which config sent each event. If SIMPLETUNER_JOB_ID is not set, job_id will be null in webhook payloads.

### `--publishing_config`

- **What**: Optional JSON/dict/file path describing non-Hugging Face publishing targets (S3-compatible storage, Backblaze B2, Azure Blob Storage, Dropbox).
- **Why**: Mirrors `--webhook_config` parsing so you can fan out artifacts beyond the Hub. Publishing runs on the main process after validation using the current `output_dir`.
- **Notes**: Providers are additive to `--push_to_hub`. Install provider SDKs (e.g., `boto3`, `azure-storage-blob`, `dropbox`) inside your `.venv` when you enable them. See `documentation/publishing/README.md` for complete examples.

### `--hub_model_id`

- **What**: The name of the Huggingface Hub model and local results directory.
- **Why**: This value is used as the directory name under the location specified as `--output_dir`. If `--push_to_hub` is provided, this will become the name of the model on Huggingface Hub.

### `--model_card_base_model`

- **What**: Hugging Face base repository ID to use in the generated model card and generic LoRA inference example.
- **Default**: Unset; uses `--pretrained_model_name_or_path` when it is a Hub ID. Local paths are replaced with `<model_family>/unknown-model`.
- **When**: Set this when training from a local or baked checkpoint whose original repository is known. It changes published metadata, not the weights loaded for training. Use a repository ID such as `black-forest-labs/flux-3-image-klein-base`, not a filesystem path or URL.

### `--modelspec_comment`

- **What**: Text embedded in safetensors file metadata as `modelspec.comment`
- **Default**: None (disabled)
- **Notes**:
  - Visible in external model viewers (ComfyUI, model info tools)
  - Accepts a string or array of strings (joined with newlines)
  - Supports `{env:VAR_NAME}` placeholders for environment variable substitution
  - Supports `{current_step}`, `{current_epoch}`, and `{timestamp}` placeholders when metadata is written
  - `{timestamp}` uses a UTC ISO 8601 value
  - Each checkpoint uses the current config value at save time

**Example (string)**:
```json
"modelspec_comment": "Trained on my custom dataset v2.1"
```

**Example (array for multi-line)**:
```json
"modelspec_comment": [
  "Training run: experiment-42",
  "Dataset: custom-portraits-v2",
  "Notes: {env:TRAINING_NOTES}"
]
```

### `--disable_benchmark`

- **What**: Disable the startup validation/benchmark that occurs at step 0 on the base model. These outputs are stitchd to the left side of your trained model validation images.

## 📂 Data Storage and Management

### `--data_backend_config`

- **What**: Path to your SimpleTuner dataset configuration.
- **Why**: Multiple datasets on different storage medium may be combined into a single training session.
- **Notes**:
  - String values loaded from `config.json` and `config.toml` support `{env:VAR_NAME}`
  - String values inside the referenced `multidatabackend.json` also support `{env:VAR_NAME}`
- **Example**: See [multidatabackend.json.example](/multidatabackend.json.example) for an example configuration, and [this document](DATALOADER.md) for more information on configuring the data loader.

### `--override_dataset_config`

- **What**: When provided, will allow SimpleTuner to ignore differences between the cached config inside the dataset and the current values.
- **Why**: When SimplerTuner is run for the first time on a dataset, it will create a cache document containing information about everything in that dataset. This includes the dataset config, including its "crop" and "resolution" related configuration values. Changing these arbitrarily or by accident could result in your training jobs crashing randomly, so it's highly recommended to not use this parameter, and instead resolve the differences you'd like to apply in your dataset some other way.

### `--data_backend_sampling`

- **What**: When using multiple data backends, sampling can be done using different strategies.
- **Options**:
  - `round-robin` - Take one batch from each active dataset in configuration order. The first enabled dataset must stay active and sets the epoch length. Shorter datasets repeat as needed. Use probability 1 to enable a dataset or 0 to skip it. Slider groups and probability decay are unsupported.
  - `uniform` - the previous behaviour from v0.9.8.1 and earlier where dataset length was not considered, only manual probability weightings.
  - `auto-weighting` - the default behaviour where dataset length is used to equally sample all datasets, maintaining a uniform sampling of the entire data distribution.
    - This is required if you have differently-sized datasets that you want the model to learn equally.
    - But adjusting `repeats` manually is **required** to properly sample Dreambooth images against your regularisation set

### `--vae_enable_tiling`

Enable VAE tiling from startup with `--vae_enable_tiling=true`. Even when this option is false, an untiled CUDA VAE that supports tiling automatically enables it after an out-of-memory error during encoding or decoding, then retries that call once. Tiling remains enabled for subsequent calls. If tiling is already active, unsupported, or the retry fails, the error is propagated. Other errors and non-CUDA out-of-memory errors are not retried.

### `--vae_cache_scan_behaviour`

- **What**: Configure the behaviour of the integrity scan check.
- **Why**: A dataset could have incorrect settings applied at multiple points of training, eg. if you accidentally delete the `.json` cache files from your dataset and switch the data backend config to use square images rather than aspect-crops. This will result in an inconsistent data cache, which can be corrected by setting `scan_for_errors` to `true` in your `multidatabackend.json` configuration file. When this scan runs, it relies on the setting of `--vae_cache_scan_behaviour` to determine how to resolve the inconsistency: `recreate` (the default) will remove the offending cache entry so that it can be recreated, and `sync` will update the bucket metadata to reflect the reality of the real training sample. Recommended value: `recreate`.

### `--enable_nsfw_check`

- **What**: Enable NSFW classifier enforcement during VAE cache preprocessing.
- **Default**: `false`.
- **Notes**: Only uncached samples that the VAE cache is about to process are scanned. Existing VAE caches and `skip_file_discovery=vae` are trusted and not rescanned.
- **More info**: See [NSFW.md](NSFW.md) for privacy and responsibility notes, and [DATALOADER.md#nsfw-classifier-checks-during-vae-caching](DATALOADER.md#nsfw-classifier-checks-during-vae-caching) for VAE cache details.

### `--nsfw_check_models`

- **What**: CSV list of Hugging Face Transformers image-classification models. A per-model threshold may be attached with `:threshold=0.5`.
- **Default**: `Falconsai/nsfw_image_detection:threshold=0.5,AdamCodd/vit-base-nsfw-detector:threshold=0.5`.
- **Notes**: Only standard Transformers models are supported. `trust_remote_code` is not enabled, and `timm`-based classifiers are not loaded.

### `--nsfw_check_min_votes`

- **What**: Number of configured classifier models that must return an NSFW verdict before a frame is rejected.
- **Default**: `2`.
- **Notes**: Must be at least `1` and no larger than the number of configured classifier models.

### `--nsfw_check_backend_types`

- **What**: CSV list of data backend `type` values that should be scanned.
- **Default**: `all`.
- **Example**: `local,huggingface,csv,aws`.

### `--nsfw_check_sample_types`

- **What**: CSV list of dataset `dataset_type` values that should be scanned.
- **Default**: `image,conditioning`.
- **Notes**: Evaluation datasets are not scanned.

### `--delete_nsfw_images`

- **What**: Delete NSFW-rejected samples from the source backend when deletion is supported.
- **Default**: `false`.
- **Notes**: When disabled, rejected samples are removed from metadata for the current run but left in the source dataset.

### `--nsfw_check_video_frame_count`

- **What**: Number of frames sampled from video or multi-frame conditioning inputs.
- **Default**: `3`.

### `--nsfw_check_video_frame_selection`

- **What**: Frame selection mode for video NSFW checks.
- **Default**: `uniform`.
- **Options**: `uniform`, `first`, `middle`.

### `--nsfw_check_video_min_flagged_frames`

- **What**: Number of checked video frames that must be rejected before rejecting the whole sample.
- **Default**: `1`.

### `--dataloader_prefetch`

- **What**: Retrieve batches ahead-of-time.
- **Why**: Especially when using large batch sizes, training will "pause" while samples are retrieved from disk (even NVMe), impacting GPU utilisation metrics. Enabling dataloader prefetch will keep a buffer full of entire batches, so that they can be loaded instantly.

> ⚠️ This is really only relevant for H100 or better at a low resolution where I/O becomes the bottleneck. For most other use cases, it is an unnecessary complexity.

### `--dataloader_prefetch_qlen`

- **What**: Increase or reduce the number of batches held in memory.
- **Why**: When using dataloader prefetch, a default of 10 entries are kept in memory per GPU/process. This may be too much or too little. This value can be adjusted to increase the number of batches prepared in advance.

### `--dataloader_prefetch_device_threshold_mb`

- **What**: Minimum unique CPU batch payload, in MiB, that is page-locked and transferred on a dedicated CUDA stream by dataloader prefetch. `0` disables device staging.
- **Why**: Very large cached embeddings can otherwise serialize host-to-device transfer with model work. This option overlaps the transfer with GPU compute.
- **Memory**: Every staged queue entry consumes both pinned host memory and accelerator memory. Start with `dataloader_prefetch_qlen: 2` and profile before increasing it.
- **Compatibility**: Requires `dataloader_prefetch: true` and CUDA. It is not supported with context parallelism.

### `--compress_disk_cache`

- **What**: Compress the VAE and text embed caches on-disk.
- **Why**: The T5 encoder used by DeepFloyd, SD3, and PixArt, produces very-large text embeds that end up being mostly empty space for shorter or redundant captions. Enabling `--compress_disk_cache` can reduce space consumed by up to 75%, with average savings of 40%.

> ⚠️ You will need to manually remove the existing cache directories so they can be recreated with compression by the trainer.

---

## 🌈 Image and Text Processing

A lot of settings are instead set through the [dataloader config](DATALOADER.md), but these will apply globally.

### `--resolution_type`

- **What**: This tells SimpleTuner whether to use `area` size calculations or `pixel` edge calculations. A hybrid approach of `pixel_area` is also supported, which allows using pixel instead of megapixel for `area` measurements.
- **Options**:
  - `resolution_type=pixel_area`
    - A `resolution` value of 1024 will be internally mapped to an accurate area measurement for efficient aspect bucketing.
    - Example resulting sizes for `1024`: 1024x1024, 1216x832, 832x1216
  - `resolution_type=pixel`
    - All images in the dataset will have their smaller edge resized to this resolution for training, which could result in a lot of VRAM use due to the size of the resulting images.
    - Example resulting sizes for `1024`: 1024x1024, 1766x1024, 1024x1766
  - `resolution_type=area`
    - **Deprecated**. Use `pixel_area` instead.

### `--resolution`

- **What**: Input image resolution expressed in pixel edge length
- **Default**: 1024
- **Note**: This is the global default, if a dataset does not have a resolution set.

### `--validation_resolution`

- **What**: Output image resolution, measured in pixels, or, formatted as: `widthxheight`, as in `1024x1024`. Multiple resolutions can be defined, separated by commas.
- **Why**: All images generated during validation will be this resolution. Useful if the model is being trained with a different resolution.

### `--validation_method`

- **What**: Choose how validation runs are executed.
- **Options**: `simpletuner-local` (default) runs the built-in pipeline; `external-script` runs a user-provided executable instead.
- **Why**: Lets you hand off validation to an external system without pausing training for local pipeline work.

### `--validation_external_script`

- **What**: Executable to run when `--validation_method=external-script`. Uses shell-style splitting, so quote the command string accordingly.
- **Placeholders**: You can embed these tokens (formatted with `.format`) to pass training context. Missing values are replaced with an empty string unless noted:
  - `{local_checkpoint_path}` → latest checkpoint directory under `output_dir` (requires at least one checkpoint).
  - `{global_step}` → current global step.
  - `{tracker_run_name}` → value of `--tracker_run_name`.
  - `{tracker_project_name}` → value of `--tracker_project_name`.
  - `{model_family}` → value of `--model_family`.
  - `{model_type}` / `{lora_type}` → model type and LoRA flavour.
  - `{huggingface_path}` → value of `--hub_model_id` (if set).
  - `{remote_checkpoint_path}` → remote URL of your last upload (empty for validation hook).
  - Any `validation_*` config value (e.g., `validation_num_inference_steps`, `validation_guidance`, `validation_noise_scheduler`).
- **Example**: `--validation_external_script="/opt/tools/validate.sh {local_checkpoint_path} {global_step}"`

### `--validation_external_background`

- **What**: When set, `--validation_external_script` is launched in the background (fire-and-forget).
- **Why**: Keep training moving without waiting for the external script; exit codes are not checked in this mode.

### `--post_upload_script`

- After each completed built-in validation (manual WebUI, scheduled, or base-model benchmark), the script also runs when no publishing provider is configured. In this case, `{local_checkpoint_path}` is `output_dir` (no checkpoint is required), and `{remote_checkpoint_path}` is empty. Configured providers retain one hook per successful upload, with their returned paths; failed uploads do not trigger a local hook. Skipped, failed, or aborted validation and external-script launches do not trigger this completion hook.
- **What**: Optional executable run after each publishing provider and Hugging Face Hub upload finishes (final model and checkpoint uploads). Runs asynchronously so training doesn't block.
- **Placeholders**: Same replacements as `--validation_external_script`, plus `{remote_checkpoint_path}` (URI returned by the provider) so you can forward the published URL to downstream systems.
- **Notes**:
  - Scripts run per provider/upload; errors are logged but do not halt training.
  - Scripts are also invoked when no remote upload occurs, so you can use them for local automation (e.g., running inference on another GPU).
  - SimpleTuner does not ingest results from your script—log to your tracker directly if you want metrics or images recorded.
- **Example**:
  ```bash
  --post_upload_script='/opt/hooks/notify.sh {remote_checkpoint_path} {tracker_project_name} {tracker_run_name}'
  ```
  Where `/opt/hooks/notify.sh` might post to your tracking system:
  ```bash
  #!/usr/bin/env bash
  REMOTE="$1"
  PROJECT="$2"
  RUN="$3"
  curl -X POST "https://tracker.internal/api/runs/${PROJECT}/${RUN}/artifacts" \
       -H "Content-Type: application/json" \
       -d "{\"remote_uri\":\"${REMOTE}\"}"
  ```
- **Working samples**:
  - `simpletuner/examples/_shared/external-validation/replicate_post_upload.py` shows a Replicate hook that consumes `{remote_checkpoint_path}`, `{model_family}`, `{model_type}`, `{lora_type}`, and `{huggingface_path}` to trigger inference after uploads.
  - `simpletuner/examples/_shared/external-validation/wavespeed_post_upload.py` shows a WaveSpeed hook using the same placeholders plus WaveSpeed's async polling.
  - `simpletuner/examples/_shared/external-validation/fal_post_upload.py` shows a fal.ai Flux LoRA hook (requires `FAL_KEY`).
  - `simpletuner/examples/_shared/external-validation/use_second_gpu.py` runs Flux LoRA inference on a secondary GPU and works even without remote uploads.

### `--post_checkpoint_script`

- **What**: Executable to run immediately after each checkpoint directory is written to disk (before any uploads kick off). Runs asynchronously on the main process.
- **Placeholders**: Same replacements as `--validation_external_script`, including `{local_checkpoint_path}`, `{global_step}`, `{tracker_run_name}`, `{tracker_project_name}`, `{model_family}`, `{model_type}`, `{lora_type}`, `{huggingface_path}`, and any `validation_*` config value. `{remote_checkpoint_path}` resolves to empty for this hook.
- **Notes**:
  - Fires for scheduled, manual, and rolling checkpoints as soon as they finish saving locally.
  - Useful for triggering local automation (copying to another volume, running eval jobs) without waiting for uploads to finish.
- **Example**:
  ```bash
  --post_checkpoint_script='/opt/hooks/run_eval.sh {local_checkpoint_path} {global_step}'
  ```

### `--deepfloyd_validation_pipeline_mode`

- **What**: Controls DeepFloyd validation stage chaining.
- **Choices**: `auto`, `trained-stage`, `full-pipeline`
- **Default**: `auto`
- **Why**: `auto` runs the full DeepFloyd stage I → stage II pipeline for prompt validation, while explicit dataset validation keeps using the trained stage directly. Use `trained-stage` to preserve single-stage validation, or `full-pipeline` to force peer-stage loading.

### `--deepfloyd_validation_stage1_model`

- **What**: Fixed DeepFloyd stage I model used when validating a trained stage II model through the full pipeline.
- **Default**: `DeepFloyd/IF-I-XL-v1.0`

### `--deepfloyd_validation_stage2_model`

- **What**: Fixed DeepFloyd stage II model used when validating a trained stage I model through the full pipeline.
- **Default**: `DeepFloyd/IF-II-M-v1.0`

### `--deepfloyd_validation_stage3_mode`

- **What**: Optional terminal upscaler after DeepFloyd stage II validation.
- **Choices**: `none`, `sd-x4-upscaler`
- **Default**: `none`
- **Why**: DeepFloyd's unreleased third stage was effectively a 4x upscaler. `sd-x4-upscaler` uses `stabilityai/stable-diffusion-x4-upscaler` for that role.

### `--deepfloyd_validation_stage3_model`

- **What**: Model repository used when `--deepfloyd_validation_stage3_mode=sd-x4-upscaler`.
- **Default**: `stabilityai/stable-diffusion-x4-upscaler`

### `--deepfloyd_validation_stage1_num_inference_steps`

- **What**: Optional stage I validation step override.
- **Default**: Uses `--validation_num_inference_steps`, capped to 30 for stage I.

### `--deepfloyd_validation_stage2_num_inference_steps`

- **What**: Optional stage II validation step override.
- **Default**: Uses `--validation_num_inference_steps`.

### `--deepfloyd_validation_stage1_guidance`

- **What**: Optional stage I validation guidance override.
- **Default**: Uses `--validation_guidance`.

### `--deepfloyd_validation_stage2_guidance`

- **What**: Optional stage II validation guidance override.
- **Default**: Uses `--validation_guidance`.

### `--deepfloyd_validation_stage3_guidance`

- **What**: Optional SD x4 upscaler guidance override.
- **Default**: Uses `--validation_guidance`.

### `--deepfloyd_validation_stage3_noise_level`

- **What**: Noise level passed to the SD x4 upscaler.
- **Default**: `100`

### `--wan_validation_load_other_stage`

- **What**: Load the opposite Wan 2.2 stage during validation.
- **Default**: `false`
- **Why**: Wan 2.2 and compatible staged flavours such as AnimeGen can train either stage independently. Enabling this loads the fixed peer stage so validation uses the full paired-stage pipeline and switches denoisers at the configured boundary.

### `--sdxl_validation_pipeline_mode`

- **Choices**: `trained-stage`, `full-pipeline`
- **Default**: `trained-stage`
- **What**: Choose whether SDXL validation runs only the trained stage or the split base/refiner pipeline.
- **Why**: `full-pipeline` runs stage 1 to `1 - refiner_training_strength` with latent output, then resumes through stage 2 from the same schedule boundary.

### `--sdxl_validation_stage1_model`

- **What**: Fixed SDXL stage 1/base model used when full-pipeline validation is refining with a trained stage 2 model.
- **Default**: inferred from the selected SDXL version, usually `stabilityai/stable-diffusion-xl-base-1.0`

### `--sdxl_validation_stage2_model`

- **What**: Fixed SDXL stage 2/refiner model used when full-pipeline validation is running a trained stage 1 model first.
- **Default**: inferred from the selected SDXL version, usually `stabilityai/stable-diffusion-xl-refiner-1.0`

### `--pixart_validation_pipeline_mode`

- **Choices**: `trained-stage`, `full-pipeline`
- **Default**: `trained-stage`
- **What**: Choose whether PixArt validation runs only the trained stage or the v0.7 split pipeline.
- **Why**: `full-pipeline` runs stage 1 to `1 - refiner_training_strength` with latent output, then resumes through stage 2 from the same schedule boundary.

### `--pixart_validation_stage1_model`

- **What**: Fixed PixArt stage 1 model used when full-pipeline validation is refining with a trained stage 2 model.
- **Default**: `terminusresearch/pixart-900m-1024-ft-v0.7-stage1`

### `--pixart_validation_stage2_model`

- **What**: Fixed PixArt stage 2 model used when full-pipeline validation is running a trained stage 1 model first.
- **Default**: `terminusresearch/pixart-900m-1024-ft-v0.7-stage2`

### `--validation_adapter_path`

- **What**: Temporarily loads a single LoRA adapter when running scheduled validations.
- **Formats**:
  - Hugging Face repo: `org/repo` or `org/repo:weight_name.safetensors` (defaults to `pytorch_lora_weights.safetensors`).
  - Local file or directory path pointing to a safetensors adapter.
- **Notes**:
  - Mutually exclusive with `--validation_adapter_config`; supplying both raises an error.
  - The adapter is only attached for validation runs (baseline training weights remain untouched).

### `--validation_adapter_name`

- **What**: Optional identifier to apply to the temporary adapter loaded via `--validation_adapter_path`.
- **Why**: Controls how the adapter run is labelled in logs/web UI and ensures predictable adapter names when multiple adapters are tested sequentially.

### `--validation_adapter_strength`

- **What**: Strength multiplier applied when enabling the temporary adapter (defaults to `1.0`).
- **Why**: Lets you sweep lighter/heavier LoRA scaling during validation without altering training state; accepts any value greater than zero.

### `--validation_adapter_mode`

- **Choices**: `adapter_only`, `comparison`, `none`
- **What**:
  - `adapter_only`: run validations only with the temporary adapter attached.
  - `comparison`: generate both base-model and adapter-enabled samples for side-by-side review.
  - `none`: skip attaching the adapter (useful for disabling the feature without deleting CLI flags).

### `--validation_adapter_config`

- **What**: JSON file or inline JSON that describes multiple validation adapter combinations to iterate over.
- **Format**: Either an array of entries or an object with a `runs` array. Each entry may include:
  - `label`: Friendly name shown in logs/UI.
  - `path`: Hugging Face repo ID or local path (same formats as `--validation_adapter_path`).
  - `adapter_name`: Optional identifier per adapter.
  - `strength`: Optional scalar override.
  - `target_stage`: Optional multi-stage validation target for this adapter. Supported aliases depend on the model; common values include `one`, `two`, `stage1`, `stage2`, and Wan `high`/`low`.
  - `adapters`/`paths`: Array of objects/strings to load multiple adapters in a single run.
- **Notes**:
  - When provided, the single-adapter options (`--validation_adapter_path`, `--validation_adapter_name`, `--validation_adapter_strength`, `--validation_adapter_mode`) are ignored/disabled in the UI.
  - Each run is loaded one at a time and fully detached before the next run begins.

### `--validation_preview`

- **What**: Stream intermediate validation images to configured raw webhooks during sampling.
- **Default**: False
- **Why**: HDiT+ sends its guided clean RGB estimate. DeepFloyd IF stages I and II send the current denoising image. The optional stage III upscaler is excluded.
- **Notes**:
  - Latent models such as Cosmos2, Flux, SDXL, and SD3 use their registered Tiny AutoEncoder.
  - Requires webhook configuration to receive preview images
  - Use `--validation_preview_steps` to control how frequently previews are decoded

### `--validation_preview_steps`

- **What**: Interval for decoding and streaming validation previews
- **Default**: 1
- **Why**: Controls how often intermediate latents are decoded during validation sampling. Setting this to a higher value (e.g., 3) reduces the overhead of running the Tiny AutoEncoder by only decoding every N sampling steps.
- **Example**: With 20 sampling steps and an interval of 5, previews are sent at steps 1, 5, 10, 15, and 20.

### `--evaluation_type`

- **What**: Enable CLIP evaluation of generated images during validations.
- **Why**: CLIP scores calculate the distance of the generated image features to the provided validation prompt. This can give an idea of whether prompt adherence is improving, though it requires a large number of validation prompts to have any meaningful value.
- **Options**: "none" or "clip"
- **Scheduling**: Use `--eval_steps_interval` for step-based scheduling or `--eval_epoch_interval` for epoch-based scheduling (fractions like `0.5` run multiple times per epoch). If both are set, the trainer logs a warning and runs both schedules.

### `--eval_loss_disable`

- **What**: Disable evaluation loss calculation during validation.
- **Why**: When an eval dataset is configured, loss will automatically be calculated. If CLIP evaluation is also enabled, they will both run. This flag will allow you to selectively disable eval loss while keeping CLIP evaluation enabled.

### `--validation_using_datasets`

- **What**: Use images from training datasets for validation instead of pure text-to-image generation.
- **Why**: Enables image-to-image (img2img) or image-to-video (i2v) validation mode where the model uses training images as conditioning inputs. This is useful for:
  - Testing edit/inpainting models that require input images
  - Evaluating how well the model preserves image structure
  - Models that support dual text-to-image AND image-to-image workflows (e.g., Flux2, LTXVideo2)
  - **I2V video models** (HunyuanVideo, WAN, Kandinsky5Video): Use images from an image dataset as the first-frame conditioning input for video generation validation
- **Notes**:
  - Requires the model to have an `IMG2IMG` or `IMG2VIDEO` pipeline registered
  - Can be combined with `--eval_dataset_id` to source images from a specific dataset
  - For i2v models, this allows using a simple image dataset for validation without requiring the complex conditioning dataset pairing setup used during training
  - Flux Kontext does not use this flag for validation; leave it disabled and use `--eval_dataset_id` to pick the edit dataset while Kontext loads its paired reference dataset automatically
  - The denoising strength is controlled by the normal validation timestep settings

### `--validation_input`

- **What**: JSON list of standalone validation input images and prompts, for example `[{"path": "/data/val/frame.png", "prompt": "a slow push-in shot"}]`.
- **Why**: Allows image-conditioned validation without creating a validation dataset.
- **Notes**:
  - Each entry must include `path` and `prompt`; optional `shortname` or `name` controls the output label.
  - The image path must exist locally when validation prompts are prepared.
  - When set, these entries are used as validation image inputs instead of discovering validation samples from datasets.

### `--eval_dataset_id`

- **What**: Specific dataset ID to use for evaluation/validation image sourcing.
- **Why**: When using `--validation_using_datasets` or conditioning-based validation, this controls which dataset provides the input images:
  - Without this option, images are randomly selected from all training datasets
  - With this option, only the specified dataset is used for validation inputs
- **Notes**:
  - The dataset ID must match a configured dataset in your dataloader config
  - Useful for keeping evaluation consistent by using a dedicated eval dataset
  - For conditioning models, the dataset's conditioning data (if any) will also be used
  - For Flux Kontext, this is the correct way to select the validation dataset; do not enable `--validation_using_datasets`

---

## Understanding Conditioning and Validation Modes

SimpleTuner supports three main paradigms for models that use conditioning inputs (reference images, control signals, etc.):

### 1. Models that REQUIRE Conditioning

Some models cannot function without conditioning inputs:

- **Flux Kontext**: Always needs reference images for edit-style training
- **ControlNet training**: Requires control signal images

For these models, a conditioning dataset is mandatory. The WebUI will show conditioning options as required, and training will fail without them.
Flux Kontext validation also stays in this conditioning-based path. Use `--eval_dataset_id` to choose the edit dataset for validation, and leave `--validation_using_datasets` disabled.

### 2. Models that SUPPORT Optional Conditioning

Some models can operate in both text-to-image AND image-to-image modes:

- **Flux2**: Supports dual T2I/I2I training with optional reference images
- **LTXVideo2**: Supports both T2V and I2V (image-to-video) with optional first-frame conditioning
- **LongCat-Video**: Supports optional frame conditioning
- **HunyuanVideo i2v**: Supports I2V with first-frame conditioning (flavours: `i2v-480p`, `i2v-720p`, etc.)
- **WAN i2v**: Supports I2V with first-frame conditioning
- **Kandinsky5Video i2v**: Supports I2V with first-frame conditioning

For these models, you CAN add conditioning datasets but don't have to. The WebUI will show conditioning options as optional.

**I2V Validation Shortcut**: For i2v video models, you can use `--validation_using_datasets` with an image dataset (specified via `--eval_dataset_id`) to source validation conditioning images directly, without needing to set up the full conditioning dataset pairing used during training.

### 3. Validation Modes

| Mode | Flag | Behavior |
|------|------|----------|
| **Text-to-Image/Video** | (default) | Generate from text prompts only |
| **Dataset-based (img2img)** | `--validation_using_datasets` | Partially denoise images from datasets |
| **Dataset-based (i2v)** | `--validation_using_datasets` | For i2v video models, use images as first-frame conditioning |
| **Conditioning-based** | (auto when conditioning configured) | Use conditioning inputs during validation |

**Combining modes**: When a model supports conditioning AND `--validation_using_datasets` is enabled:
- The validation system sources images from datasets
- If those datasets have conditioning data, it's used automatically
- Use `--eval_dataset_id` to control which dataset provides inputs

**I2V models with `--validation_using_datasets`**: For i2v video models (HunyuanVideo, WAN, Kandinsky5Video), enabling this flag allows you to use a simple image dataset for validation. The images are used as first-frame conditioning inputs to generate validation videos, without requiring the complex conditioning dataset pairing setup.

**Flux Kontext with `--validation_using_datasets`**: Do not enable this flag. Kontext is edit-only and validates through its normal paired image + conditioning datasets. Use `--eval_dataset_id` to select the edit dataset instead.

### Conditioning Data Types

Different models expect different conditioning data:

| Type | Models | Dataset Setting |
|------|--------|-----------------|
| `conditioning` | ControlNet, Control | `type: conditioning` in dataset config |
| `image` | Flux Kontext | `type: image` (standard image dataset) |
| `latents` | Flux, Flux2 | Conditioning is VAE-encoded automatically |

---

### `--caption_strategy`

- **What**: Strategy for deriving image captions. **Choices**: `textfile`, `filename`, `parquet`, `instanceprompt`
- **Why**: Determines how captions are generated for training images.
  - `textfile` will use the contents of a `.txt` file with the same filename as the image
  - `filename` will apply some cleanup to the filename before using it as the caption.
  - `parquet` requires a parquet file to be present in the dataset, and will use the `caption` column as the caption unless `parquet_caption_column` is provided. All captions must be present unless a `parquet_fallback_caption_column` is provided.
  - `instanceprompt` will use the value for `instance_prompt` in the dataset config as the prompt for every image in the dataset.

### `--conditioning_multidataset_sampling` {#--conditioning_multidataset_sampling}

- **What**: How to sample from multiple conditioning datasets. **Choices**: `combined`, `random`
- **Why**: When training with multiple conditioning datasets (e.g., multiple reference images or control signals), this determines how they are used:
  - `combined` stitches conditioning inputs together, showing them simultaneously during training. Useful for multi-image compositing tasks.
  - `random` randomly selects one conditioning dataset per sample, switching between conditions during training.
- **Note**: When using `combined`, you cannot define separate `captions` on conditioning datasets; the source dataset's captions are used instead.
- **See also**: [DATALOADER.md](DATALOADER.md#conditioning_data) for configuring multiple conditioning datasets.

### `--flux3_prompt_upsample` {#--flux3_prompt_upsample}

**Default:** `false`

Upsampling is off by default. When enabled, SimpleTuner downloads the separate Qwen3.5-9B model (about 19 GB of weights) and rewrites positive prompts before caching their text embeddings. It uses your paired reference images for edit requests. Negative prompts and empty dropout captions are kept unchanged. Your original caption files are preserved.

Allow extra system RAM and preprocessing time. The upsampler and text encoder take turns on the GPU, and the resulting embeddings are reused during training. SimpleTuner keeps expanded and original prompt embeddings separate, and reuses cached results when the same references are selected again.

### `--moss_image_auto_json` {#--moss_image_auto_json}

Encode positive captions using MOSS-Image’s native `summary`/`items` JSON layout schema. Default: **false**. Plain captions are wrapped without inventing object positions; existing layouts are validated and serialized. Empty and negative prompts are preserved.

### `--moss_image_prompt_upsample` {#--moss_image_prompt_upsample}

Use a vision-language model to expand positive captions into detailed native JSON layouts before caching text embeddings. Default: **false**. Training images ground the captions and bounding boxes, which use the actual bucket dimensions. Validation prompts are expanded as well. This also enables native JSON conversion.

### `--moss_image_prompt_upsampler_model_id` {#--moss_image_prompt_upsampler_model_id}

Captioning model repository or local path. Default: **Qwen/Qwen3.5-27B**. Used with `moss_image_prompt_upsample`. The default model needs an 80 GB GPU and additional system RAM; it takes turns with the text encoder on the GPU. Changing this model or enabling JSON captions uses a separate embedding cache.

### `--moss_image_validation_shift` {#--moss_image_validation_shift}

Inference flow shift for MOSS-Image validation. Default: **5.0**. The shift is applied once to an evenly spaced grid from noise to zero; four steps at shift 1 use `[1, 0.75, 0.5, 0.25, 0]`, matching AnyFlow training rollouts. Training uses an unshifted 1,000-point grid with the native truncated, rescaled logit-normal distribution and a 1% uniform mixture from the [technical report, Appendix A.2](https://github.com/OpenMOSS/MOSS-Image/blob/main/paper/MOSS_Image_Technical_Report.pdf). `flow_sigmoid_scale` multiplies the native standard deviation of 0.95; zero selects a point mass plus the uniform mixture. Explicit uniform, beta, cubic, and custom timestep schedules remain available.

### `--moss_image_uncond_skip_layers` {#--moss_image_uncond_skip_layers}

JSON list of zero-based transformer layers skipped in MOSS-Image’s negative CFG branch. Default: **[22]**, following the project’s sampling recipe. Set `[]` for standard CFG. Layer indices range from 0 to 41. Positive-branch skip-layer guidance is configured separately with `validation_guidance_skip_layers` and `validation_guidance_skip_scale`.

### `--krea2_reference_latents` {#--krea2_reference_latents}

- **What**: Enable Krea 2 reference-dataset training.
- **Why**: When enabled, Krea 2 uses the paired conditioning image while caching Qwen3VL prompt embeddings, and appends the clean VAE latents from that conditioning image to the transformer token stream during training.
- **Dataset setup**: Configure the main image dataset with `conditioning_data` pointing at a paired conditioning dataset. Filenames must match between target and reference images.
- **Scope**: This is a Krea 2 model-side option. It does not generate conditioning datasets; use the normal dataloader reference-dataset settings for that.

### LTX-2 validation options

- **`--ltx2_validation_pipeline_mode`**: Choose whether LTX-2 validation runs only the trained model (`trained-stage`) or runs a two-stage spatial upscaler validation pipeline (`spatial-upscale`).
- **`--ltx2_validation_spatial_upsampler_model`**: Hugging Face repo, local directory, or local `.safetensors` file for the LTX-2 spatial latent upsampler. Defaults to `Lightricks/LTX-2.3`.
- **`--ltx2_validation_spatial_upsampler_filename`**: Upsampler filename when the model option points at a repo or directory. Defaults to `ltx-2.3-spatial-upscaler-x2-1.1.safetensors`.
- **`--ltx2_validation_audio_guidance`**: Optional separate CFG guidance scale for LTX-2 audio latents during validation. Leave unset to reuse `--validation_guidance`; set it when you want Comfy-style dual CFG with separate video and audio scales.
- **What spatial-upscale does**: Stage 1 generates video latents at half the requested validation resolution, the spatial upsampler doubles those latents, and stage 2 re-denoises at the requested resolution with the LTX-2 stage-2 sigma schedule.
- **Limit**: Spatial-upscale validation is video-only; `--validation_audio_only` keeps the normal single-stage validation path.

### LTX-2 conditioning options

These are optional advanced settings for LTX-2 training. Set them in JSON/TOML config files with the names below, or pass the matching CLI flags such as `--ltx2_first_frame_conditioning_probability`.

- **Intrinsic target-token conditioning**: selected target video tokens are copied from the clean latents, their timesteps are set to `0`, and they are excluded from video loss.
  - `ltx2_intrinsic_conditioning`: JSON array of condition objects, for example `[{"type":"first_frame","probability":1.0}]`. Supported `type` values are `first_frame`, `prefix`, `suffix`, `spatial_crop`, and `mask`.
  - Shorthand keys: `ltx2_first_frame_conditioning_probability`, `ltx2_prefix_conditioning_probability`, `ltx2_prefix_conditioning_frames`, `ltx2_suffix_conditioning_probability`, `ltx2_suffix_conditioning_frames`, and `ltx2_mask_conditioning_probability`.
  - For `mask`, value `1` means clean conditioning/no loss; value `0` means normal noisy training.
- **IC-LoRA reference scaling**: `ltx2_reference_spatial_scale_factor` and `ltx2_reference_temporal_scale_factor` adjust reference-token coordinates. Spatial scale is inferred from reference/target latent sizes when unset.
- **IC-LoRA validation reference**: `validation_ltx2_video_conditioning` is a JSON list of local reference videos for validation, for example `[{"path":"data/reference.mp4","strength":1.0}]`.
- **Scope**: These settings only control model-side LTX-2 conditioning behavior. Dataset pairing, mask files, reference datasets, WebUI controls, and dataset templates are configured separately.

---

## 🎛 Training Parameters

### `--num_train_epochs`

- **What**: Number of training epochs (the number of times that all images are seen). Setting this to 0 will allow `--max_train_steps` to take precedence.
- **Why**: Determines the number of image repeats, which impacts the duration of the training process. More epochs tends to result in overfitting, but might be required to pick up the concepts you wish to train in. A reasonable value might be from 5 to 50.

### `--max_train_steps`

- **What**: Number of training steps to exit training after. If set to 0, will allow `--num_train_epochs` to take priority.
- **Why**: Useful for shortening the length of training.

### `--strict_epoch_limit`

- **What**: Stop training when the epoch counter reaches `--num_train_epochs`, even if `--max_train_steps` has not been reached.
- **Why**: Disable this for explicit `--max_train_steps` runs that should continue through extra epoch passes until the step limit is reached. Runs with `--max_train_steps=0` are always epoch-driven and use a strict epoch limit.

### `--learning_rate`

- **What**: Initial learning rate after potential warmup.
- **Why**: The learning rate behaves as a sort of "step size" for gradient updates - too high, and we overstep the solution. Too low, and we never reach the ideal solution. A minimal value for a `full` tune might be as low as `1e-7` to a max of `1e-6` while for `lora` tuning a minimal value might be `1e-5` with a maximal value as high as `1e-3`. When a higher learning rate is used, it's advantageous to use an EMA network with a learning rate warmup - see `--use_ema`, `--lr_warmup_steps`, and `--lr_scheduler`.

### `--lr_scheduler`

- **What**: How to scale the learning rate over time.
- **Choices**: constant, constant_with_warmup, cosine, cosine_with_restarts, **polynomial** (recommended), linear
- **Why**: Models benefit from continual learning rate adjustments to further explore the loss landscape. A cosine schedule is used as the default; this allows the training to smoothly transition between two extremes. If using a constant learning rate, it is common to select a too-high or too-low value, causing divergence (too high) or getting stuck in a local minima (too low). A polynomial schedule is best paired with a warmup, where it will gradually approach the `learning_rate` value before then slowing down and approaching `--lr_end` by the end.

### `--optimizer`

- **What**: The optimizer to use for training.
- **Choices**: adamw_bf16, ao-adamw8bit, ao-adamw4bit, ao-adamfp8, ao-adamwfp8, adamw_schedulefree, adamw_schedulefree+aggressive, adamw_schedulefree+no_kahan, optimi-stableadamw, optimi-adamw, optimi-lion, optimi-radam, optimi-ranger, optimi-adan, optimi-adam, optimi-sgd, soap, bnb-adagrad, bnb-adagrad8bit, bnb-adam, bnb-adam8bit, bnb-adamw, bnb-adamw8bit, bnb-adamw-paged, bnb-adamw8bit-paged, bnb-lion, bnb-lion8bit, bnb-lion-paged, bnb-lion8bit-paged, bnb-ademamix, bnb-ademamix8bit, bnb-ademamix-paged, bnb-ademamix8bit-paged, prodigy

> Note: Some optimisers may not be available on non-NVIDIA hardware.

For BF16 models with µP base shapes, use `--optimizer=adamw_bf16 --optimizer_config=mup=true` for width-scaled updates with stochastic rounding and compensated summation. For PyTorch AdamW with µP scaling, select `--optimizer=mup-adamw`.

### `--optimizer_config`

- **What**: Tweak optimizer settings.
- **Why**: Because optimizers have so many different settings, it's not feasible to provide a command-line argument for each one. Instead, you can provide a comma-separated list of values to override any of the default settings.
- **Example**: You may wish to set the `d_coef` for the **prodigy** optimizer: `--optimizer_config=d_coef=0.1`

> Note: Optimizer betas are overridden using dedicated parameters, `--optimizer_beta1`, `--optimizer_beta2`.

### `--train_batch_size`

- **What**: Global default batch size for the training data loader. A primary dataset can override its own sampler microbatch size with `train_batch_size`; datasets without an override use this value.
- **Why**: Affects the model's memory consumption, convergence quality, and training speed. The higher the batch size, the better the results will be, but a very high batch size might result in overfitting or destabilized training, as well as increasing the duration of the training session unnecessarily. Experimentation is warranted, but in general, you want to try to max out your video memory while not decreasing the training speed.
- **Static configuration**: Trainer-level learning-rate scaling and other configuration or reporting that require one fixed batch size use this global value, even when datasets override their microbatch sizes.
- **Gradient accumulation**: When selected datasets have different resolved microbatch sizes, the optimizer update's global sample total is the sum of the actual local microbatch sizes across every accumulation microstep and data-parallel rank. A selected dataset without an override uses this global default on that rank. The usual global/effective batch-size formula remains a configured reference rather than an exact per-update sample count. Gradient checkpointing does not change this arithmetic.

### `--gradient_accumulation_steps`

- **What**: Number of update steps to accumulate before performing a backward/update pass, essentially splitting the work over multiple batches to save memory at the cost of a higher training runtime.
- **Why**: Useful for handling larger models or datasets.

> Note: Do not enable fused backward pass for any optimizers when using gradient accumulation steps.

### `--allow_dataset_oversubscription` {#--allow_dataset_oversubscription}

- **What**: Automatically adjusts dataset `repeats` when an aspect bucket is smaller than that dataset's bucket-sizing requirement.
- **Why**: Prevents training failures when your dataset size doesn't meet the minimum requirements for your multi-GPU configuration.
- **How it works**:
  - Calculates each dataset's bucket-sizing requirement: `resolved dataset train_batch_size × num_gpus × gradient_accumulation_steps`
  - If any aspect bucket has fewer samples than that dataset's bucket-sizing requirement, automatically increases `repeats`
  - Only applies when `repeats` is not explicitly configured in your dataset config
  - Logs a warning showing the adjustment and reasoning
- **Use cases**:
  - Small datasets (< 100 images) with multiple GPUs
  - Experimenting with different batch sizes without reconfiguring datasets
  - Prototyping before collecting a full dataset
- **Example**: With 25 images, 8 GPUs, and `train_batch_size=4`, the dataset's bucket-sizing requirement is 32. This flag would automatically set `repeats=1` to provide 50 samples (25 × 2).
- **Note**: This will **not** override manually-set `repeats` values in your dataloader configuration. Similar to `--disable_bucket_pruning`, this flag provides convenience without surprising behavior.

See the [DATALOADER.md](DATALOADER.md#automatic-dataset-oversubscription) guide for more details on dataset sizing for multi-GPU training.

---

## 🛠 Advanced Optimizations

### `--use_ema`

- **What**: Keeping an exponential moving average of your weights over the models' training lifetime is like periodically back-merging the model into itself.
- **Why**: It can improve training stability at the cost of more system resources, and a slight increase in training runtime.

### `--ema_device`

- **Choices**: `cpu`, `accelerator`; default: `cpu`
- **What**: Chooses where the EMA weights live between updates.
- **Why**: Keeping the EMA on the accelerator gives the fastest updates but costs VRAM. Keeping it on CPU reduces memory pressure but requires shuttling weights unless `--ema_cpu_only` is set.

### `--ema_cpu_only`

- **What**: Prevents the EMA weights from being moved back to the accelerator for updates when `--ema_device=cpu`.
- **Why**: Saves the host-to-device transfer time and VRAM usage for large EMAs. Has no effect if `--ema_device=accelerator` because the weights already reside on the accelerator.

### `--ema_foreach_disable`

- **What**: Disables the use of `torch._foreach_*` kernels for EMA updates.
- **Why**: Some back-ends or hardware combinations have issues with foreach ops. Disabling them falls back to the scalar implementation at the cost of slightly slower updates.

### `--ema_update_interval`

- **What**: Reduces how often the EMA shadow parameters are updated.
- **Why**: Updating every step is unnecessary for many workflows. For example, `--ema_update_interval=100` only performs an EMA update once every 100 optimizer steps, reducing overhead when `--ema_device=cpu` or `--ema_cpu_only` is enabled.

### `--ema_decay`

- **What**: Controls the smoothing factor used when applying EMA updates.
- **Why**: Higher values (e.g. `0.999`) make the EMA respond slowly but produce very stable weights. Lower values (e.g. `0.99`) adapt faster to new training signals.

### `--ema_warmup_steps`

- **What**: Copies current weights into EMA before the configured optimizer step, then switches directly to `--ema_decay`.
- **Why**: Matches training recipes that defer EMA smoothing without leaving the EMA frozen at initialization. The default `0` preserves SimpleTuner's existing EMA decay ramp.

### `--snr_gamma`

- **What**: Utilising min-SNR weighted loss factor.
- **Why**: Minimum SNR gamma weights the loss factor of a timestep by its position in the schedule. Overly noisy timesteps have their contributions reduced, and less-noisy timesteps have it increased. Value recommended by the original paper is **5** but you can use values as low as **1** or as high as **20**, typically seen as the maximum value - beyond a value of 20, the math does not change things much. A value of **1** is the strongest.

### `--use_soft_min_snr`

- **What**: Train a model using a more gradual weighting on the loss landscape.
- **Why**: When training pixel diffusion models, they will simply degrade without using a specific loss weighting schedule. This is the case with DeepFloyd, where soft-min-snr-gamma was found to essentially be mandatory for good results. You may find success with latent diffusion model training, but in small experiments, it was found to potentially produce blurry results.

### `--flow_cubic_schedule_weights`

- **What**: Samples flow-matching timesteps from a density defined by non-negative weights at equally spaced points from 0 to 1. Use a JSON array or comma-separated values. Zero or one weight selects a uniform distribution, two weights define a linear density, and three or more use monotone cubic-Hermite interpolation.
- **Why**: Concentrates training on selected noise regions without reducing the schedule to discrete timesteps. Native model timestep conventions and configured flow schedule shifting still apply.
- **Conflicts**: Cannot be combined with `--flow_use_uniform_schedule`, `--flow_use_beta_schedule`, `--flux_fast_schedule`, or `--flow_custom_timesteps`.
- **Example**: `"flow_cubic_schedule_weights": [0.1, 1.0, 0.3, 2.0]`

### `--diff2flow_enabled`

- **What**: Enable the Diffusion-to-Flow bridge for epsilon or v-prediction models.
- **Why**: Allows models trained with standard diffusion objectives to use flow-matching targets (noise - latents) without changing the model architecture.
- **Note**: Experimental feature.

### `--diff2flow_loss`

- **What**: Train with Flow Matching loss instead of the native prediction loss.
- **Why**: When enabled alongside `--diff2flow_enabled`, this calculates the loss against the flow target (noise - latents) instead of the model's native target (epsilon or velocity).
- **Note**: Requires `--diff2flow_enabled`.

### `--mixflow_enabled`

- **What**: Enables MixFlow slowed-interpolation post-training for flow-matching models.
- **Why**: Changes timestep sampling and interpolation speed without changing the model architecture.
- **Note**: Cannot be combined with competing timestep schedules. See the [MixFlow guide](experimental/MIXFLOW.md).

### `--mixflow_gamma`

- **What**: Controls the MixFlow slowed-interpolation range.
- **Range**: `0.0` to `1.0`; default: `0.8`.
- **Note**: `0.0` preserves standard interpolation while retaining MixFlow timestep sampling.

### `--scheduled_sampling_max_step_offset`

- **What**: Maximum number of steps to "roll out" during training.
- **Why**: Enables Scheduled Sampling (Rollout), where the model generates its own inputs for a few steps during training. This helps the model learn to correct its own errors and reduces exposure bias.
- **Default**: 0 (disabled). Set to a positive integer (e.g., 5 or 10) to enable.

### `--scheduled_sampling_strategy`

- **What**: Strategy for choosing the rollout offset.
- **Choices**: `uniform`, `biased_early`, `biased_late`.
- **Default**: `uniform`.
- **Why**: Controls the distribution of rollout lengths. `uniform` samples evenly; `biased_early` favors shorter rollouts; `biased_late` favors longer rollouts.

### `--scheduled_sampling_probability`

- **What**: Probability of applying a non-zero rollout offset for a given sample.
- **Default**: 0.0.
- **Why**: Controls how often scheduled sampling is applied. A value of 0.0 disables it even if `max_step_offset` is > 0. A value of 1.0 applies it to every sample.

### `--scheduled_sampling_prob_start`

- **What**: Initial probability for scheduled sampling at the start of the ramp.
- **Default**: 0.0.

### `--scheduled_sampling_prob_end`

- **What**: Final probability for scheduled sampling at the end of the ramp.
- **Default**: 0.5.

### `--scheduled_sampling_ramp_steps`

- **What**: Number of steps to ramp the probability from `prob_start` to `prob_end`.
- **Default**: 0 (no ramp).

### `--scheduled_sampling_start_step`

- **What**: Global step to start the scheduled sampling ramp.
- **Default**: 0.0.

### `--scheduled_sampling_ramp_shape`

- **What**: Shape of the probability ramp.
- **Choices**: `linear`, `cosine`.
- **Default**: `linear`.

### `--scheduled_sampling_sampler`

- **What**: The solver used for the rollout generation steps.
- **Choices**: `unipc`, `euler`, `dpm`.
- **Default**: `unipc`.

### `--scheduled_sampling_order`

- **What**: The order of the solver used for rollout.
- **Default**: 2.

### `--scheduled_sampling_reflexflow`

- **What**: Enable ReflexFlow-style enhancements (anti-drift + frequency-compensated weighting) during scheduled sampling for flow-matching models.
- **Why**: Reduces exposure bias when rolling out flow-matching models by adding directional regularization and bias-aware loss weighting.
- **Default**: Auto-enable for flow-matching models when `--scheduled_sampling_max_step_offset` > 0; override with `--scheduled_sampling_reflexflow=false`.

### `--scheduled_sampling_reflexflow_alpha`

- **What**: Scaling factor for the frequency-compensation weight derived from exposure bias.
- **Default**: 1.0.
- **Why**: Higher values up-weight regions with larger exposure bias during rollout for flow-matching models.

### `--scheduled_sampling_reflexflow_beta1`

- **What**: Weight for the ReflexFlow anti-drift (directional) regularizer.
- **Default**: 10.0.
- **Why**: Controls how strongly the model is encouraged to align its predicted direction with the target clean sample when using scheduled sampling on flow-matching models.

### `--scheduled_sampling_reflexflow_beta2`

- **What**: Weight for the ReflexFlow frequency-compensation (loss reweighting) term.
- **Default**: 1.0.
- **Why**: Scales the reweighted flow-matching loss, matching the β₂ knob described in the ReflexFlow paper.

---

## 🎯 iREPA (Improved Representation Alignment)

iREPA preserves spatial structure during representation alignment with a convolutional projector and per-frame spatial normalization. It upgrades CREPA for transformers and U-REPA for UNets. See [the iREPA guide](experimental/IREPA.md).

### `--irepa_enabled`

- **Type**: Boolean flag
- **Default**: `false`
- **What**: Upgrades an enabled CREPA or U-REPA path with iREPA spatial operations.
- **Note**: Also enable `crepa_enabled` for transformer models or `urepa_enabled` for UNet models.
- **Training mode**: Full-model or standard PEFT LoRA. LyCORIS is not supported because it cannot save the auxiliary projector.

### `--irepa_spatial_norm_alpha`

- **Type**: Float
- **Default**: `0.6`
- **What**: Scales teacher-feature mean subtraction before division by the spatial standard deviation.
- **Note**: `0.6` is the latent-diffusion reference setting; `1.0` fully centers every channel.

### `--irepa_projector_kernel_size`

- **Type**: Integer (`1`, `3`, `5`, or `7`)
- **Default**: `3`
- **What**: Sets the spatial convolution kernel used by the alignment projector.
- **Note**: `3` matches the published iREPA architecture.

---

## 🎯 CREPA (Cross-frame Representation Alignment)

CREPA is a regularization technique for fine-tuning video diffusion models that improves temporal consistency by aligning hidden states with pretrained visual features from adjacent frames. Based on the paper ["Cross-Frame Representation Alignment for Fine-Tuning Video Diffusion Models"](https://arxiv.org/abs/2506.09229).

### `--crepa_enabled`

- **What**: Enable CREPA regularization during training.
- **Why**: Improves semantic consistency across video frames by aligning DiT hidden states with DINOv2 features from neighboring frames.
- **Default**: `false`
- **Note**: Only applies to transformer-based diffusion models (DiT-style). For UNet models (SDXL, SD1.5, Kolors), use U-REPA.

### `--crepa_block_index`

- **What**: Which transformer block's hidden states to use for alignment.
- **Why**: The paper recommends block 8 for CogVideoX and block 10 for Hunyuan Video. Earlier blocks tend to work better as they act as the "encoder" portion of the DiT.
- **Required**: Yes, when CREPA is enabled.

### `--crepa_lambda`

- **What**: Weight of the CREPA alignment loss relative to the main training loss.
- **Why**: Controls how strongly the alignment regularization influences training. The paper uses 0.5 for CogVideoX and 1.0 for Hunyuan Video.
- **Default**: `0.5`

### `--crepa_adjacent_distance`

- **What**: Distance `d` for neighbor frame alignment.
- **Why**: Per the paper's Equation 6, $K = \{f-d, f+d\}$ defines which neighboring frames to align with. With `d=1`, each frame aligns with its immediate neighbors.
- **Default**: `1`

### `--crepa_adjacent_tau`

- **What**: Temperature coefficient for the exponential distance weighting.
- **Why**: Controls how quickly alignment weight decays with frame distance via $e^{-|k-f|/\tau}$. Lower values focus more strongly on immediate neighbors.
- **Default**: `1.0`

### `--crepa_cumulative_neighbors`

- **What**: Use cumulative mode instead of adjacent mode.
- **Why**:
  - **Adjacent mode (default)**: Only aligns with frames at exact distance `d` (matches paper's $K = \{f-d, f+d\}$)
  - **Cumulative mode**: Aligns with all frames from distance 1 to `d`, providing smoother gradients
- **Default**: `false`

### `--crepa_normalize_neighbour_sum`

- **What**: Normalize the neighbour-sum alignment by the per-frame weight sum.
- **Why**: Keeps `crepa_alignment_score` within [-1, 1] and makes the loss scale more literal. This is an experimental deviation from the paper's Eq. (6).
- **Default**: `false`

### `--crepa_normalize_by_frames`

- **What**: Normalize the alignment loss by the number of frames.
- **Why**: Ensures consistent loss scale regardless of video length. Disable to give longer videos stronger alignment signal.
- **Default**: `true`

### `--crepa_spatial_align`

- **What**: Use spatial interpolation when token counts differ between DiT and encoder.
- **Why**: DiT hidden states and DINOv2 features may have different spatial resolutions. When enabled, bilinear interpolation aligns them spatially. When disabled, falls back to global pooling.
- **Default**: `true`

### `--crepa_model`

- **What**: Which pretrained encoder to use for feature extraction.
- **Why**: The paper uses DINOv2-g (ViT-Giant). Smaller DINO variants use less memory, while Qwen-VL teachers can provide stronger semantic visual features.
- **Default**: `dinov2_vitg14`
- **Choices**: `dinov2_vitg14`, `dinov2_vitb14`, `dinov2_vits14`, `qwen3-vl-4b`, `qwen2.5-vl-7b`, or a Hugging Face Qwen-VL model id.

### `--crepa_encoder_frames_batch_size`

- **What**: How many frames the external feature encoder processes in parallel. Zero or negative for all frames of the whole batch simultaneously. If the number is not a divisor, the remainder will still be handled as a smaller batch.
- **Why**: External vision encoders can process frames in sliced batches for lower VRAM usage at cost of speed.
- **Default**: `-1`

### `--crepa_use_backbone_features`

- **What**: Skip the external encoder and align a student block to a teacher block inside the diffusion model.
- **Why**: Avoids loading DINOv2 when the backbone already has a stronger semantic layer to supervise from.
- **Default**: `false`

### `--crepa_feature_source`

- **What**: Selects where CREPA gets its teacher signal from.
- **Why**: Use `encoder` for the classic external-encoder path, `backbone` for internal block-to-block alignment, or `self_flow` for the EMA cleaner-view teacher used by Self-Flow.
- **Choices**: `encoder`, `backbone`, `self_flow`
- **Default**: `encoder`

### `--crepa_self_flow`

- **What**: Legacy boolean alias that enables Self-Flow mode.
- **Why**: Older configs may still use it, but new configs should prefer `crepa_feature_source=self_flow`.
- **Default**: `false`
- **Note**: Conflicts with `crepa_use_backbone_features` and with `crepa_feature_source` set to a different mode.

### `--crepa_self_flow_mask_ratio`

- **What**: Fraction of tokens that receive the alternate timestep in Self-Flow.
- **Why**: Controls how much information asymmetry is introduced between cleaner and noisier tokens. Higher values strengthen the self-supervised signal but can destabilize training.
- **Default**: `0.1`
- **Range**: `0.0` to `0.5`

### `--crepa_teacher_block_index`

- **What**: Teacher block index when using backbone features or Self-Flow.
- **Why**: Lets you align an earlier student block to a later teacher block without an external encoder. Self-Flow requires it explicitly so the EMA teacher reads from a deeper semantic layer.
- **Default**: Uses `crepa_block_index` if not provided in backbone mode; required in Self-Flow mode.

### `--crepa_encoder_image_size`

- **What**: Input resolution for the encoder.
- **Why**: DINOv2 models work best at their training resolution. The giant model uses 518x518.
- **Default**: `518`

### `--crepa_scheduler`

- **What**: Schedule for CREPA coefficient decay over training.
- **Why**: Allows reducing CREPA regularization strength as training progresses, preventing overfitting on deep encoder features.
- **Options**: `constant`, `linear`, `cosine`, `polynomial`
- **Default**: `constant`

### `--crepa_warmup_steps`

- **What**: Number of steps to linearly ramp CREPA weight from 0 to `crepa_lambda`.
- **Why**: Gradual warmup can help stabilize early training before CREPA regularization kicks in.
- **Default**: `0`

### `--crepa_decay_steps`

- **What**: Total steps for decay (after warmup). Set to 0 to decay over entire training run.
- **Why**: Controls the duration of the decay phase. Decay starts after warmup completes.
- **Default**: `0` (uses `max_train_steps`)

### `--crepa_lambda_end`

- **What**: Final CREPA weight after decay completes.
- **Why**: Setting to 0 effectively disables CREPA at end of training, useful for text2video where CREPA may cause artifacts.
- **Default**: `0.0`

### `--crepa_power`

- **What**: Power factor for polynomial decay. 1.0 = linear, 2.0 = quadratic, etc.
- **Why**: Higher values cause faster initial decay that slows down towards the end.
- **Default**: `1.0`

### `--crepa_cutoff_step`

- **What**: Hard cutoff step after which CREPA is disabled.
- **Why**: Useful for disabling CREPA after model has converged on temporal alignment.
- **Default**: `0` (no step-based cutoff)

### `--crepa_similarity_threshold`

- **What**: Similarity EMA threshold at which CREPA cutoff triggers.
- **Why**: When the exponential moving average of the alignment score (`crepa_alignment_score`) reaches this value, CREPA is disabled to prevent overfitting on deep encoder features. This is particularly useful for text2video training. The alignment score can exceed 1.0 unless `crepa_normalize_neighbour_sum` is enabled.
- **Default**: None (disabled)

### `--crepa_similarity_ema_decay`

- **What**: Exponential moving average decay factor for similarity tracking.
- **Why**: Higher values provide smoother tracking (0.99 ≈ 100-step window), lower values react faster to changes.
- **Default**: `0.99`

### `--crepa_threshold_mode`

- **What**: Behavior when similarity threshold is reached.
- **Options**: `permanent` (CREPA stays off once threshold is hit), `recoverable` (CREPA re-enables if similarity drops)
- **Default**: `permanent`

### Example Configuration

```toml
# Enable CREPA for video fine-tuning
crepa_enabled = true
crepa_block_index = 8          # Adjust based on your model
crepa_lambda = 0.5
crepa_adjacent_distance = 1
crepa_adjacent_tau = 1.0
crepa_cumulative_neighbors = false
crepa_normalize_neighbour_sum = false
crepa_normalize_by_frames = true
crepa_spatial_align = true
crepa_model = "dinov2_vitg14"  # or "qwen3-vl-4b" for Qwen-VL visual features
crepa_encoder_frames_batch_size = -1
crepa_use_backbone_features = false
# crepa_teacher_block_index = 16
crepa_encoder_image_size = 518

# CREPA Scheduling (optional)
# crepa_scheduler = "cosine"           # Decay type: constant, linear, cosine, polynomial
# crepa_warmup_steps = 100             # Warmup before CREPA kicks in
# crepa_decay_steps = 1000             # Steps for decay (0 = entire training)
# crepa_lambda_end = 0.0               # Final weight after decay
# crepa_cutoff_step = 5000             # Hard cutoff step (0 = disabled)
# crepa_similarity_threshold = 0.9    # Similarity-based cutoff
# crepa_threshold_mode = "permanent"   # permanent or recoverable
```

---

## 🎯 U-REPA (UNet Representation Alignment)

U-REPA is a regularization technique for UNet-based diffusion models (SDXL, SD1.5, Kolors). It aligns UNet mid-block features with pretrained vision features and adds a manifold loss to preserve relative similarity structure.

### `--urepa_enabled`

- **What**: Enable U-REPA regularization during training.
- **Why**: Adds representation alignment for UNet mid-block features using a frozen vision encoder.
- **Default**: `false`
- **Note**: Only applies to UNet models (SDXL, SD1.5, Kolors).

### `--urepa_lambda`

- **What**: Weight of the U-REPA alignment loss relative to the main training loss.
- **Why**: Controls how strongly alignment regularization influences training.
- **Default**: `0.5`

### `--urepa_manifold_weight`

- **What**: Weight of the manifold loss relative to the alignment loss.
- **Why**: Emphasizes matching the relative similarity structure of features (paper default is 3.0).
- **Default**: `3.0`

### `--urepa_model`

- **What**: Torch hub identifier for the frozen vision encoder.
- **Why**: Defaults to DINOv2 ViT-G/14; smaller encoders (e.g., `dinov2_vits14`) are faster.
- **Default**: `dinov2_vitg14`

### `--urepa_encoder_image_size`

- **What**: Input resolution for the vision encoder preprocessing.
- **Why**: Use the encoder’s native resolution (518 for DINOv2 ViT-G/14, 224 for ViT-S/14).
- **Default**: `518`

### `--urepa_use_tae`

- **What**: Use Tiny AutoEncoder instead of full VAE for decoding.
- **Why**: Faster and uses less VRAM, but lower quality decoded images.
- **Default**: `false`

### `--urepa_scheduler`

- **What**: Schedule for U-REPA coefficient decay over training.
- **Why**: Allows reducing U-REPA regularization strength as training progresses.
- **Options**: `constant`, `linear`, `cosine`, `polynomial`
- **Default**: `constant`

### `--urepa_warmup_steps`

- **What**: Number of steps to linearly ramp U-REPA weight from 0 to `urepa_lambda`.
- **Why**: Gradual warmup can help stabilize early training.
- **Default**: `0`

### `--urepa_decay_steps`

- **What**: Total steps for decay (after warmup). Set to 0 to decay over entire training run.
- **Why**: Controls the duration of the decay phase. Decay starts after warmup completes.
- **Default**: `0` (uses `max_train_steps`)

### `--urepa_lambda_end`

- **What**: Final U-REPA weight after decay completes.
- **Why**: Setting to 0 effectively disables U-REPA at end of training.
- **Default**: `0.0`

### `--urepa_power`

- **What**: Power factor for polynomial decay. 1.0 = linear, 2.0 = quadratic, etc.
- **Why**: Higher values cause faster initial decay that slows down towards the end.
- **Default**: `1.0`

### `--urepa_cutoff_step`

- **What**: Hard cutoff step after which U-REPA is disabled.
- **Why**: Useful for disabling U-REPA after the model has converged on alignment.
- **Default**: `0` (no step-based cutoff)

### `--urepa_similarity_threshold`

- **What**: Similarity EMA threshold at which U-REPA cutoff triggers.
- **Why**: When the exponential moving average of the similarity (`urepa_similarity`) reaches this value, U-REPA is disabled to prevent overfitting.
- **Default**: None (disabled)

### `--urepa_similarity_ema_decay`

- **What**: Exponential moving average decay factor for similarity tracking.
- **Why**: Higher values provide smoother tracking (0.99 ≈ 100-step window), lower values react faster to changes.
- **Default**: `0.99`

### `--urepa_threshold_mode`

- **What**: Behavior when similarity threshold is reached.
- **Options**: `permanent` (U-REPA stays off once threshold is hit), `recoverable` (U-REPA re-enables if similarity drops)
- **Default**: `permanent`

### Example Configuration

```toml
# Enable U-REPA for UNet fine-tuning (SDXL, SD1.5, Kolors)
urepa_enabled = true
urepa_lambda = 0.5
urepa_manifold_weight = 3.0
urepa_model = "dinov2_vitg14"
urepa_encoder_image_size = 518
urepa_use_tae = false

# U-REPA Scheduling (optional)
# urepa_scheduler = "cosine"           # Decay type: constant, linear, cosine, polynomial
# urepa_warmup_steps = 100             # Warmup before U-REPA kicks in
# urepa_decay_steps = 1000             # Steps for decay (0 = entire training)
# urepa_lambda_end = 0.0               # Final weight after decay
# urepa_cutoff_step = 5000             # Hard cutoff step (0 = disabled)
# urepa_similarity_threshold = 0.9     # Similarity-based cutoff
# urepa_threshold_mode = "permanent"   # permanent or recoverable
```

---

## 🔄 Checkpointing and Resumption

### `--checkpoint_step_interval` (alias: `--checkpointing_steps`)

- **What**: Interval at which training state checkpoints are saved (in steps).
- **Why**: Useful for resuming training and for inference. Every *n* iterations, a partial checkpoint will be saved in the `.safetensors` format, via the Diffusers filesystem layout.

---

## Internal Guidance

Internal Guidance supervises an early diffusion-transformer block with the same denoising target as the final output head. See [Internal Guidance](experimental/INTERNAL_GUIDANCE.md).

### `--internal_guidance_enabled`

- **What**: Enable the auxiliary denoising head and loss.
- **Support**: Diffusion transformers with standard PEFT LoRA or full-model training. UNet, autoregressive, and LyCORIS training are rejected.
- **Default**: `false`

### `--internal_guidance_loss_weight`

- **What**: Multiplier for the intermediate denoising loss.
- **Default**: `0.5`; must be greater than zero.

### `--internal_guidance_block_index`

- **What**: Zero-based transformer block used by the auxiliary head.
- **Default**: One quarter of the transformer depth.

### `--validation_internal_guidance_scale`

- **What**: Apply `intermediate + scale * (final - intermediate)` during validation sampling.
- **Default**: `1.0` (disabled). The reference implementation uses `1.4` for its primary result.

---

## Explorative Modeling (XM)

XM scores multiple training candidates and backpropagates only the candidate that best explains each supervised sample or token block. Model families must implement support for the selected target before this option has any effect. See [Explorative Modeling](experimental/EXPLORATION_MODELING.md) for the user guide.

### `--xm_enabled`

- **What**: Enable XM candidate selection.
- **Default**: `false`

### `--xm_candidate_count`

- **What**: Number of candidate noises or route latents to score for each sample.
- **Default**: `1`; must be at least `2` when XM is enabled.

### `--xm_training_target`

- **What**: Candidate type. Use `noise` for diffusion/flow models and `route` for AR/RVQ planners.
- **Choices**: `noise`, `route`
- **Default**: `noise`

### `--xm_selection_scope`

- **What**: Select winners over each `sample` or over token/frame `block`s.
- **Default**: `sample`

### `--xm_block_size`

- **What**: Token or frame span used by block-level XM. `0` means the full supervised sequence.
- **Default**: `0`

---

## NextLat

NextLat adds a small auxiliary predictor that maps each captured hidden token to the next hidden token. It requires a transformer family that exposes hidden states through SimpleTuner's hidden-state buffer. See [NextLat](experimental/NEXTLAT.md) for the user guide.

### `--nextlat_enabled`

- **What**: Enable NextLat hidden-state prediction.
- **Default**: `false`

### `--nextlat_block_index`

- **What**: Zero-based transformer block to capture.
- **Default**: `-1`, meaning the final supported block.

### `--nextlat_weight`

- **What**: Multiplier for the NextLat auxiliary loss.
- **Default**: `0.0`; must be greater than zero when NextLat is enabled.

### `--nextlat_state_loss`

- **What**: Distance function for next hidden-state prediction.
- **Choices**: `smooth_l1`, `mse`
- **Default**: `smooth_l1`

### `--nextlat_kl_weight`

- **What**: Optional KL agreement weight when a model family provides a logits head for predicted hidden states.
- **Default**: `0.0`

---

## 🔁 LayerSync (Hidden State Self-Alignment)

LayerSync encourages a "student" layer to match a stronger "teacher" layer inside the same transformer, using cosine similarity over hidden tokens.

### `--layersync_enabled`

- **What**: Enable LayerSync hidden-state alignment between two transformer blocks inside the same model.
- **Notes**: Allocates a hidden-state buffer; raises at startup if required flags are missing.
- **Default**: `false`

### `--layersync_student_block`

- **What**: Transformer block index to treat as the student anchor.
- **Indexing**: Accepts LayerSync paper-style 1-based depths or 0-based layer ids; the implementation tries `idx-1` first, then `idx`.
- **Required**: Yes when LayerSync is enabled.

### `--layersync_teacher_block`

- **What**: Transformer block index to treat as the teacher target (can be deeper than the student).
- **Indexing**: Same 1-based-first, then 0-based fallback as the student block.
- **Default**: Uses the student block when omitted so the loss becomes self-similarity.

### `--layersync_lambda`

- **What**: Weight for the LayerSync cosine alignment loss between the student and teacher hidden states (negative cosine similarity).
- **Effect**: Scales the auxiliary regularizer added on top of the base loss; higher values push the student tokens to align more strongly with the teacher tokens.
- **Upstream name**: `--reg-weight` in the original LayerSync codebase.
- **Required**: Must be > 0 when LayerSync is enabled (otherwise training aborts).
- **Default**: `0.2` when LayerSync is enabled (matches the reference repo), `0.0` otherwise.

Upstream option mapping (LayerSync → SimpleTuner):
- `--encoder-depth` → `--layersync_student_block` (accepts 1-based depth as in upstream, or 0-based layer index)
- `--gt-encoder-depth` → `--layersync_teacher_block` (1-based preferred; defaults to student when omitted)
- `--reg-weight` → `--layersync_lambda`

> Notes: LayerSync always detaches the teacher hidden state before similarity, matching the reference implementation. It relies on models that expose transformer hidden states (most transformer backbones in SimpleTuner) and adds per-step memory for the hidden-state buffer; disable if VRAM is tight.

### `--checkpoint_epoch_interval`

- **What**: Run checkpointing every N completed epochs.
- **Why**: Complements step-based checkpoints by ensuring you always capture the state at epoch boundaries, even when step counts vary with multi-dataset sampling.

### `--resume_from_checkpoint`

- **What**: Specifies if and from where to resume training. Accepts `latest`, a local checkpoint name/path, or an S3/R2 URI.
- **Why**: Allows you to continue training from a saved state, either manually specified or the latest available.
- **Remote resume**: Provide a full URI (`s3://bucket/jobs/.../checkpoint-100`) or a bucket-relative key (`jobs/.../checkpoint-100`). `latest` only works for local `output_dir`.
- **Requirements**: Remote resume needs an S3 publishing_config entry (bucket + credentials) that can read the checkpoint.
- **Notes**: Remote checkpoints must include `checkpoint_manifest.json` (generated by recent SimpleTuner runs). A checkpoint is composed of a `unet` and optionally, a `unet_ema` subfolder. The `unet` may be dropped into any Diffusers layout SDXL model, allowing it to be used as a normal model would.

> ℹ️ Transformer models such as PixArt, SD3, or Hunyuan, use the `transformer` and `transformer_ema` subfolder names.

### `--init_lora_step`

- **What**: Continue global-step accounting from the model-only adapter loaded by `--init_lora`.
- **When**: Use this only when the full trainer checkpoint is unavailable but its LoRA weights survived.
- **Automatic inference**: When this option is omitted, SimpleTuner uses the `global_step` metadata from a local `--init_lora` safetensors file when present. An explicit value, including `0`, overrides the metadata.
- **Requirements**: Must be non-negative and smaller than `--max_train_steps`; requires `--init_lora` and cannot be combined with `--resume_from_checkpoint`.
- **State**: Checkpoint and validation cadence continue from this step, but optimizer, sampler, and RNG state start fresh. `constant` and `constant_with_warmup` learning-rate schedules are restored to the corresponding step.

### `--init_lora_ema`

- **What**: Load the raw SimpleTuner `ema_model.pt` state associated with `--init_lora`.
- **Requirements**: Requires both `--init_lora` and `--use_ema=true`.
- **Note**: This expects the raw EMA state saved with the checkpoint, not an exported EMA LoRA safetensors file.

### `--delete_invalid_checkpoints`

- **What**: Delete local checkpoints that cannot be loaded while resuming.
- **Behavior**: With `--resume_from_checkpoint=latest`, SimpleTuner removes invalid local checkpoints and retries the next latest checkpoint. New checkpoints write a `.guard` file after the required resume files are saved, so a newer checkpoint missing that guard can be discarded when an older guarded checkpoint exists.
- **Safety**: Only local checkpoint directories under `output_dir` are deleted. Explicit checkpoint paths still raise the original load failure after deletion.
- **Default**: `false`

### `--disk_low_threshold`

- **What**: Minimum free disk space required before checkpoint saves and TorchInductor graph compilation (including recompilation).
- **Why**: Detects low space early and applies the configured action to the checkpoint or compiler cache filesystem.
- **Format**: Size string like `100G`, `50M`, `1T`, `500K`, or plain bytes.
- **Default**: None (feature disabled)
- **Scope**: Compilation checks use `TORCHINDUCTOR_CACHE_DIR` (or PyTorch’s default) and a separate `TRITON_CACHE_DIR` when configured, on every compiling process. This is a preflight check, not a space reservation: compilation can still exhaust disk space after it starts, and backend initialization may write before the check. Choose a threshold large enough for compilation. Disk checks do not recover CUDA out-of-memory errors or retry failed compilation.

### `--disk_low_action`

- **What**: Action to take when disk space is below threshold.
- **Choices**: `stop`, `wait`, `script`
- **Default**: `stop`
- **Behavior**:
  - `stop`: Ends training immediately with an error message.
  - `wait`: Loops every 30 seconds until space becomes available. May wait indefinitely.
  - `script`: Runs the script specified by `--disk_low_script` to free up space.

### `--disk_low_script`

- **What**: Path to a cleanup script to run when disk space is low.
- **Why**: Allows automated cleanup (e.g., removing old checkpoints, clearing cache) when disk space runs low.
- **Notes**: Only used when `--disk_low_action=script`. The script must be executable. If the script fails or doesn't free enough space, training will stop with an error.
- **Default**: None

---

## 📊 Logging and Monitoring

### `--logging_dir`

- **What**: Directory for TensorBoard logs.
- **Why**: Allows you to monitor training progress and performance metrics.

### `--report_to`

- **What**: Specifies the platform for reporting results and logs.
- **Why**: Enables local or external monitoring. `simpletuner` writes raw JSONL, a manifest, validation media metadata, and a self-contained HTML report to `output_dir`. Use comma-separated values for multiple trackers.
- **Choices**: simpletuner, wandb, tensorboard, swanlab, comet_ml, custom-tracker, none

### `--log_timestep_distribution`

Enable the timestep scatter plot with W&B or the SimpleTuner local tracker. By default, training skips the host copy of per-sample timesteps. When enabled, only the main process records samples.

### `--validation_image_format`

- **What**: Format for validation images saved in `output_dir/validation_images`.
- **Choices**: png, webp, jpeg, jxl
- **Default**: png

JPEG XL requires the `simpletuner[jxl]` extra and a browser that supports `image/jxl`.

### `--validation_image_quality`

- **What**: Encoding quality for WebP, JPEG, and JPEG XL validation images.
- **Range**: 1 to 100
- **Default**: 90. Ignored for PNG.

## Environment configuration variables

The above options apply for the most part, to `config.json` - but some entries must be set inside `config.env` instead.

- `TRAINING_NUM_PROCESSES` should be set to the number of GPUs in the system. For most use-cases, this is enough to enable DistributedDataParallel (DDP) training. Use `num_processes` inside `config.json` if you prefer to not use `config.env`.
- In the WebUI, **Hardware → Training GPUs (process count)** controls how many GPUs a single host uses. Keep **Use global defaults** selected to inherit the local GPU selection from UI Settings. Clear it to set this environment’s count or pin specific local GPU IDs. A worker group derives its topology from its workers. An explicit Accelerate config file takes precedence.
- `TRAINING_DYNAMO_BACKEND` defaults to `no` but can be set to any supported torch.compile backend (e.g. `inductor`, `aot_eager`, `cudagraphs`) and combined with `--dynamo_mode`, `--dynamo_fullgraph`, or `--dynamo_use_regional_compilation` for finer tuning
- `SIMPLETUNER_LOG_LEVEL` defaults to `INFO` but can be set to `DEBUG` to add more information for issue reports into `debug.log`
- `SIMPLETUNER_ALLOW_MODIFYING_BSZ=1` bypasses the sampler batch-size mismatch check when resuming from a checkpoint. Use this only if you intentionally changed `train_batch_size` between runs and accept the risk of inconsistent sampler state. Equivalent to passing `--i_know_what_i_am_doing`.
- `VENV_PATH` can be set to the location of your python virtual env, if it is not in the typical `.venv` location
- `ACCELERATE_EXTRA_ARGS` can be left unset, or, contain extra arguments to add like `--multi_gpu` or FSDP-specific flags

---

This is a basic overview meant to help you get started. For a complete list of options and more detailed explanations, please refer to the full specification:

## Command-line reference

### Usage

```text
usage: train.py [-h] --model_family
                {kolors,auraflow,omnigen,flux,deepfloyd,cosmos2image,sana,qwen_image,pixart_sigma,sdxl,sd1x,sd2x,wan,hidream,sd3,lumina2,ltxvideo}
                [--model_flavour MODEL_FLAVOUR] [--controlnet [CONTROLNET]]
                [--pretrained_model_name_or_path PRETRAINED_MODEL_NAME_OR_PATH]
                --output_dir OUTPUT_DIR [--logging_dir LOGGING_DIR]
                --model_type {full,lora} [--seed SEED]
                [--resolution RESOLUTION]
                [--resume_from_checkpoint RESUME_FROM_CHECKPOINT]
                [--prediction_type {epsilon,v_prediction,sample,flow_matching,flow_map}]
                [--pretrained_vae_model_name_or_path PRETRAINED_VAE_MODEL_NAME_OR_PATH]
                [--vae_dtype {default,fp32,fp16,bf16}]
                [--vae_cache_ondemand [VAE_CACHE_ONDEMAND]]
                [--accelerator_cache_clear_interval ACCELERATOR_CACHE_CLEAR_INTERVAL]
                [--aspect_bucket_rounding {1,2,3,4,5,6,7,8,9}]
                [--base_model_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}]
                [--text_encoder_1_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}]
                [--text_encoder_2_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}]
                [--text_encoder_3_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}]
                [--text_encoder_4_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}]
                [--gradient_checkpointing_interval GRADIENT_CHECKPOINTING_INTERVAL]
                [--gradient_checkpointing_segment_stride GRADIENT_CHECKPOINTING_SEGMENT_STRIDE]
                [--offload_during_startup [OFFLOAD_DURING_STARTUP]]
                [--quantize_via {cpu,accelerator,pipeline}]
                [--quantization_config QUANTIZATION_CONFIG]
                [--fuse_qkv_projections [FUSE_QKV_PROJECTIONS]]
                [--control [CONTROL]]
                [--controlnet_custom_config CONTROLNET_CUSTOM_CONFIG]
                [--controlnet_model_name_or_path CONTROLNET_MODEL_NAME_OR_PATH]
                [--tread_config TREAD_CONFIG]
                [--pretrained_transformer_model_name_or_path PRETRAINED_TRANSFORMER_MODEL_NAME_OR_PATH]
                [--pretrained_transformer_subfolder PRETRAINED_TRANSFORMER_SUBFOLDER]
                [--pretrained_unet_model_name_or_path PRETRAINED_UNET_MODEL_NAME_OR_PATH]
                [--pretrained_unet_subfolder PRETRAINED_UNET_SUBFOLDER]
                [--pretrained_t5_model_name_or_path PRETRAINED_T5_MODEL_NAME_OR_PATH]
                [--pretrained_gemma_model_name_or_path PRETRAINED_GEMMA_MODEL_NAME_OR_PATH]
                [--qwen_text_encoder_model_name_or_path QWEN_TEXT_ENCODER_MODEL_NAME_OR_PATH]
                [--revision REVISION] [--variant VARIANT]
                [--base_model_default_dtype {bf16,fp32}]
                [--unet_attention_slice [UNET_ATTENTION_SLICE]]
                [--num_train_epochs NUM_TRAIN_EPOCHS]
                [--max_train_steps MAX_TRAIN_STEPS]
                [--train_batch_size TRAIN_BATCH_SIZE]
                [--learning_rate LEARNING_RATE] --optimizer
                {adamw_bf16,ao-adamw8bit,ao-adamw4bit,ao-adamfp8,ao-adamwfp8,adamw_schedulefree,adamw_schedulefree+aggressive,adamw_schedulefree+no_kahan,optimi-stableadamw,optimi-adamw,optimi-lion,optimi-radam,optimi-ranger,optimi-adan,optimi-adam,optimi-sgd,soap,prodigy}
                [--optimizer_config OPTIMIZER_CONFIG]
                [--lr_scheduler {linear,sine,cosine,cosine_with_restarts,polynomial,constant,constant_with_warmup}]
                [--gradient_accumulation_steps GRADIENT_ACCUMULATION_STEPS]
                [--lr_warmup_steps LR_WARMUP_STEPS]
                [--checkpoints_total_limit CHECKPOINTS_TOTAL_LIMIT]
                [--gradient_checkpointing [GRADIENT_CHECKPOINTING]]
                [--train_text_encoder [TRAIN_TEXT_ENCODER]]
                [--text_encoder_lr TEXT_ENCODER_LR]
                [--lr_num_cycles LR_NUM_CYCLES] [--lr_power LR_POWER]
                [--use_soft_min_snr [USE_SOFT_MIN_SNR]] [--use_ema [USE_EMA]]
                [--ema_device {accelerator,cpu}]
                [--ema_cpu_only [EMA_CPU_ONLY]]
                [--ema_update_interval EMA_UPDATE_INTERVAL]
                [--ema_foreach_disable [EMA_FOREACH_DISABLE]]
                [--ema_decay EMA_DECAY] [--lora_rank LORA_RANK]
                [--lora_alpha LORA_ALPHA] [--lora_type {standard,lycoris}]
                [--lora_dropout LORA_DROPOUT]
                [--lora_init_type {default,gaussian,loftq,olora,pissa}]
                [--peft_lora_mode {standard,singlora}]
                [--peft_lora_target_modules PEFT_LORA_TARGET_MODULES]
                [--singlora_ramp_up_steps SINGLORA_RAMP_UP_STEPS]
                [--init_lora INIT_LORA] [--init_lora_step INIT_LORA_STEP]
                [--init_lora_ema INIT_LORA_EMA]
                [--lycoris_config LYCORIS_CONFIG]
                [--init_lokr_norm INIT_LOKR_NORM]
                [--flux_lora_target {mmdit,context,context+ffs,all,all+ffs,ai-toolkit,tiny,nano,controlnet,all+ffs+embedder,all+ffs+embedder+controlnet}]
                [--use_dora [USE_DORA]]
                [--resolution_type {pixel,area,pixel_area}]
                --data_backend_config DATA_BACKEND_CONFIG
                [--caption_strategy {filename,textfile,instance_prompt,parquet}]
                [--conditioning_multidataset_sampling {combined,random}]
                [--instance_prompt INSTANCE_PROMPT]
                [--parquet_caption_column PARQUET_CAPTION_COLUMN]
                [--parquet_filename_column PARQUET_FILENAME_COLUMN]
                [--ignore_missing_files [IGNORE_MISSING_FILES]]
                [--vae_cache_scan_behaviour {recreate,sync}]
                [--vae_enable_slicing [VAE_ENABLE_SLICING]]
                [--vae_enable_tiling [VAE_ENABLE_TILING]]
                [--vae_enable_patch_conv [VAE_ENABLE_PATCH_CONV]]
                [--vae_batch_size VAE_BATCH_SIZE]
                [--caption_dropout_probability CAPTION_DROPOUT_PROBABILITY]
                [--tokenizer_max_length TOKENIZER_MAX_LENGTH]
                [--validation_step_interval VALIDATION_STEP_INTERVAL]
                [--validation_epoch_interval VALIDATION_EPOCH_INTERVAL]
                [--validate_after_step VALIDATE_AFTER_STEP]
                [--validate_after_epoch VALIDATE_AFTER_EPOCH]
                [--disable_benchmark [DISABLE_BENCHMARK]]
                [--validation_prompt VALIDATION_PROMPT]
                [--validation_input VALIDATION_INPUT]
                [--num_validation_images NUM_VALIDATION_IMAGES]
                [--num_eval_images NUM_EVAL_IMAGES]
                [--eval_steps_interval EVAL_STEPS_INTERVAL]
                [--eval_epoch_interval EVAL_EPOCH_INTERVAL]
                [--eval_timesteps EVAL_TIMESTEPS]
                [--eval_dataset_pooling [EVAL_DATASET_POOLING]]
                [--evaluation_type {none,clip}]
                [--pretrained_evaluation_model_name_or_path PRETRAINED_EVALUATION_MODEL_NAME_OR_PATH]
                [--validation_guidance VALIDATION_GUIDANCE]
                [--validation_num_inference_steps VALIDATION_NUM_INFERENCE_STEPS]
                [--validation_on_startup [VALIDATION_ON_STARTUP]]
                [--validation_using_datasets [VALIDATION_USING_DATASETS]]
                [--validation_torch_compile [VALIDATION_TORCH_COMPILE]]
                [--validation_guidance_real VALIDATION_GUIDANCE_REAL]
                [--validation_no_cfg_until_timestep VALIDATION_NO_CFG_UNTIL_TIMESTEP]
                [--validation_negative_prompt VALIDATION_NEGATIVE_PROMPT]
                [--validation_randomize [VALIDATION_RANDOMIZE]]
                [--validation_seed VALIDATION_SEED]
                [--validation_disable [VALIDATION_DISABLE]]
                [--validation_prompt_library [VALIDATION_PROMPT_LIBRARY]]
                [--user_prompt_library USER_PROMPT_LIBRARY]
                [--eval_dataset_id EVAL_DATASET_ID]
                [--validation_stitch_input_location {left,right}]
                [--validation_guidance_rescale VALIDATION_GUIDANCE_RESCALE]
                [--validation_disable_unconditional [VALIDATION_DISABLE_UNCONDITIONAL]]
                [--validation_guidance_skip_layers VALIDATION_GUIDANCE_SKIP_LAYERS]
                [--validation_guidance_skip_layers_start VALIDATION_GUIDANCE_SKIP_LAYERS_START]
                [--validation_guidance_skip_layers_stop VALIDATION_GUIDANCE_SKIP_LAYERS_STOP]
                [--validation_guidance_skip_scale VALIDATION_GUIDANCE_SKIP_SCALE]
                [--validation_lycoris_strength VALIDATION_LYCORIS_STRENGTH]
                [--validation_noise_scheduler {ddim,ddpm,euler,euler-a,unipc,dpm++,perflow}]
                [--validation_num_video_frames VALIDATION_NUM_VIDEO_FRAMES]
                [--validation_audio_only [VALIDATION_AUDIO_ONLY]]
                [--validation_resolution VALIDATION_RESOLUTION]
                [--validation_seed_source {cpu,gpu}]
                [--i_know_what_i_am_doing [I_KNOW_WHAT_I_AM_DOING]]
                [--flow_sigmoid_scale FLOW_SIGMOID_SCALE]
                [--flux_fast_schedule [FLUX_FAST_SCHEDULE]]
                [--flow_use_uniform_schedule [FLOW_USE_UNIFORM_SCHEDULE]]
                [--flow_use_beta_schedule [FLOW_USE_BETA_SCHEDULE]]
                [--flow_beta_schedule_alpha FLOW_BETA_SCHEDULE_ALPHA]
                [--flow_beta_schedule_beta FLOW_BETA_SCHEDULE_BETA]
                [--flow_cubic_schedule_weights FLOW_CUBIC_SCHEDULE_WEIGHTS]
                [--flow_schedule_shift FLOW_SCHEDULE_SHIFT]
                [--flow_schedule_auto_shift [FLOW_SCHEDULE_AUTO_SHIFT]]
                [--mixflow_enabled [MIXFLOW_ENABLED]]
                [--mixflow_gamma MIXFLOW_GAMMA]
                [--audio_flow_schedule_shift AUDIO_FLOW_SCHEDULE_SHIFT]
                [--flow_custom_timesteps FLOW_CUSTOM_TIMESTEPS]
                [--flow_timesteps_mode {fixed-list,round-robin}]
                [--flux_guidance_mode {constant,random-range}]
                [--flux_attention_masked_training [FLUX_ATTENTION_MASKED_TRAINING]]
                [--flux_guidance_value FLUX_GUIDANCE_VALUE]
                [--flux_guidance_min FLUX_GUIDANCE_MIN]
                [--flux_guidance_max FLUX_GUIDANCE_MAX]
                [--t5_padding {zero,unmodified}]
                [--sd3_clip_uncond_behaviour {empty_string,zero}]
                [--sd3_t5_uncond_behaviour {empty_string,zero}]
                [--soft_min_snr_sigma_data SOFT_MIN_SNR_SIGMA_DATA]
                [--mixed_precision {no,fp16,bf16,fp8}]
                [--attention_mechanism {diffusers,xformers,flash-attn,flash-attn-2,flash-attn-3,flash-attn-3-varlen,flex,kohaku-fa,kohaku-fa-auto,metal-flash-attention,metal-flash-attention-int8,metal-flash-attention-int4,native-efficient,native-flash,native-math,native-npu,native-xla,sla,sageattention,sageattention-int8-fp16-triton,sageattention-int8-fp16-cuda,sageattention-int8-fp8-cuda}]
                [--sageattention_usage {training,inference,training+inference}]
                [--disable_tf32 [DISABLE_TF32]]
                [--set_grads_to_none [SET_GRADS_TO_NONE]]
                [--noise_offset NOISE_OFFSET]
                [--noise_offset_probability NOISE_OFFSET_PROBABILITY]
                [--input_perturbation INPUT_PERTURBATION]
                [--input_perturbation_steps INPUT_PERTURBATION_STEPS]
                [--lr_end LR_END] [--lr_scale [LR_SCALE]]
                [--lr_scale_sqrt [LR_SCALE_SQRT]]
                [--strict_epoch_limit [STRICT_EPOCH_LIMIT]]
                [--freeze_encoder_before FREEZE_ENCODER_BEFORE]
                [--freeze_encoder_after FREEZE_ENCODER_AFTER]
                [--freeze_encoder_strategy {before,between,after}]
                [--layer_freeze_strategy {none,bitfit}]
                [--fully_unload_text_encoder [FULLY_UNLOAD_TEXT_ENCODER]]
                [--save_text_encoder [SAVE_TEXT_ENCODER]]
                [--text_encoder_limit TEXT_ENCODER_LIMIT]
                [--prepend_instance_prompt [PREPEND_INSTANCE_PROMPT]]
                [--only_instance_prompt [ONLY_INSTANCE_PROMPT]]
                [--data_aesthetic_score DATA_AESTHETIC_SCORE]
                [--delete_unwanted_images [DELETE_UNWANTED_IMAGES]]
                [--delete_problematic_images [DELETE_PROBLEMATIC_IMAGES]]
                [--disable_bucket_pruning [DISABLE_BUCKET_PRUNING]]
                [--disable_segmented_timestep_sampling [DISABLE_SEGMENTED_TIMESTEP_SAMPLING]]
                [--preserve_data_backend_cache [PRESERVE_DATA_BACKEND_CACHE]]
                [--override_dataset_config [OVERRIDE_DATASET_CONFIG]]
                [--cache_dir CACHE_DIR] [--cache_dir_text CACHE_DIR_TEXT]
                [--text_cache_ondemand [TEXT_CACHE_ONDEMAND]]
                [--text_cache_disable [TEXT_CACHE_DISABLE]]
                [--cache_dir_vae CACHE_DIR_VAE]
                [--compress_disk_cache [COMPRESS_DISK_CACHE]]
                [--aspect_bucket_disable_rebuild [ASPECT_BUCKET_DISABLE_REBUILD]]
                [--keep_vae_loaded [KEEP_VAE_LOADED]]
                [--skip_file_discovery SKIP_FILE_DISCOVERY]
                [--data_backend_sampling {uniform,auto-weighting,round-robin}]
                [--image_processing_batch_size IMAGE_PROCESSING_BATCH_SIZE]
                [--write_batch_size WRITE_BATCH_SIZE]
                [--read_batch_size READ_BATCH_SIZE]
                [--text_encoder_batch_size TEXT_ENCODER_BATCH_SIZE]
                [--enable_multiprocessing [ENABLE_MULTIPROCESSING]]
                [--max_workers MAX_WORKERS]
                [--aws_max_pool_connections AWS_MAX_POOL_CONNECTIONS]
                [--torch_num_threads TORCH_NUM_THREADS]
                [--dataloader_prefetch [DATALOADER_PREFETCH]]
                [--dataloader_prefetch_qlen DATALOADER_PREFETCH_QLEN]
                [--dataloader_prefetch_device_threshold_mb DATALOADER_PREFETCH_DEVICE_THRESHOLD_MB]
                [--aspect_bucket_worker_count ASPECT_BUCKET_WORKER_COUNT]
                [--aspect_bucket_alignment {8,16,24,32,64}]
                [--minimum_image_size MINIMUM_IMAGE_SIZE]
                [--maximum_image_size MAXIMUM_IMAGE_SIZE]
                [--target_downsample_size TARGET_DOWNSAMPLE_SIZE]
                [--max_upscale_threshold MAX_UPSCALE_THRESHOLD]
                [--metadata_update_interval METADATA_UPDATE_INTERVAL]
                [--debug_aspect_buckets [DEBUG_ASPECT_BUCKETS]]
                [--debug_dataset_loader [DEBUG_DATASET_LOADER]]
                [--print_filenames [PRINT_FILENAMES]]
                [--print_sampler_statistics [PRINT_SAMPLER_STATISTICS]]
                [--timestep_bias_strategy {earlier,later,range,none}]
                [--timestep_bias_begin TIMESTEP_BIAS_BEGIN]
                [--timestep_bias_end TIMESTEP_BIAS_END]
                [--timestep_bias_multiplier TIMESTEP_BIAS_MULTIPLIER]
                [--timestep_bias_portion TIMESTEP_BIAS_PORTION]
                [--training_scheduler_timestep_spacing {leading,linspace,trailing}]
                [--inference_scheduler_timestep_spacing {leading,linspace,trailing}]
                [--loss_type {l2,huber,smooth_l1}]
                [--huber_schedule {snr,exponential,constant}]
                [--huber_c HUBER_C] [--snr_gamma SNR_GAMMA]
                [--masked_loss_probability MASKED_LOSS_PROBABILITY]
                [--hidream_use_load_balancing_loss [HIDREAM_USE_LOAD_BALANCING_LOSS]]
                [--hidream_load_balancing_loss_weight HIDREAM_LOAD_BALANCING_LOSS_WEIGHT]
                [--adam_beta1 ADAM_BETA1] [--adam_beta2 ADAM_BETA2]
                [--optimizer_beta1 OPTIMIZER_BETA1]
                [--optimizer_beta2 OPTIMIZER_BETA2]
                [--optimizer_cpu_offload_method {none}]
                [--gradient_precision {unmodified,fp32}]
                [--adam_weight_decay ADAM_WEIGHT_DECAY]
                [--adam_epsilon ADAM_EPSILON] [--prodigy_steps PRODIGY_STEPS]
                [--max_grad_norm MAX_GRAD_NORM]
                [--grad_clip_method {value,norm}]
                [--optimizer_offload_gradients [OPTIMIZER_OFFLOAD_GRADIENTS]]
                [--fuse_optimizer [FUSE_OPTIMIZER]]
                [--optimizer_release_gradients [OPTIMIZER_RELEASE_GRADIENTS]]
                [--push_to_hub [PUSH_TO_HUB]]
                [--push_to_hub_background [PUSH_TO_HUB_BACKGROUND]]
                [--push_checkpoints_to_hub [PUSH_CHECKPOINTS_TO_HUB]]
                [--publishing_config PUBLISHING_CONFIG]
                [--hub_model_id HUB_MODEL_ID]
                [--model_card_private [MODEL_CARD_PRIVATE]]
                [--model_card_safe_for_work [MODEL_CARD_SAFE_FOR_WORK]]
                [--model_card_note MODEL_CARD_NOTE]
                [--model_card_base_model MODEL_CARD_BASE_MODEL]
                [--modelspec_comment MODELSPEC_COMMENT]
                [--report_to {simpletuner,tensorboard,wandb,swanlab,comet_ml,custom-tracker,none}]
                [--checkpoint_step_interval CHECKPOINT_STEP_INTERVAL]
                [--checkpoint_epoch_interval CHECKPOINT_EPOCH_INTERVAL]
                [--checkpointing_rolling_steps CHECKPOINTING_ROLLING_STEPS]
                [--checkpointing_use_tempdir [CHECKPOINTING_USE_TEMPDIR]]
                [--delete_invalid_checkpoints [DELETE_INVALID_CHECKPOINTS]]
                [--checkpoints_rolling_total_limit CHECKPOINTS_ROLLING_TOTAL_LIMIT]
                [--tracker_run_name TRACKER_RUN_NAME]
                [--tracker_project_name TRACKER_PROJECT_NAME]
                [--tracker_image_layout {gallery,table}]
                [--enable_watermark [ENABLE_WATERMARK]]
                [--framerate FRAMERATE]
                [--seed_for_each_device [SEED_FOR_EACH_DEVICE]]
                [--snr_weight SNR_WEIGHT]
                [--rescale_betas_zero_snr [RESCALE_BETAS_ZERO_SNR]]
                [--webhook_config WEBHOOK_CONFIG]
                [--webhook_reporting_interval WEBHOOK_REPORTING_INTERVAL]
                [--distillation_method {lcm,dcm,dmd,perflow,flow_dpo,anyflow,assistant_lora,h3_drift,self_transcendence}]
                [--distillation_config DISTILLATION_CONFIG]
                [--ema_validation {none,ema_only,comparison}]
                [--local_rank LOCAL_RANK] [--ltx_train_mode {t2v,i2v}]
                [--ltx_i2v_prob LTX_I2V_PROB]
                [--ltx_partial_noise_fraction LTX_PARTIAL_NOISE_FRACTION]
                [--ltx_protect_first_frame [LTX_PROTECT_FIRST_FRAME]]
                [--offload_param_path OFFLOAD_PARAM_PATH]
                [--offset_noise [OFFSET_NOISE]]
                [--quantize_activations [QUANTIZE_ACTIVATIONS]]
                [--refiner_training [REFINER_TRAINING]]
                [--refiner_training_invert_schedule [REFINER_TRAINING_INVERT_SCHEDULE]]
                [--refiner_training_strength REFINER_TRAINING_STRENGTH]
                [--sdxl_refiner_uses_full_range [SDXL_REFINER_USES_FULL_RANGE]]
                [--sana_complex_human_instruction SANA_COMPLEX_HUMAN_INSTRUCTION]

The following SimpleTuner command-line options are available:

```

### Arguments

```text
options:
  -h, --help            show this help message and exit
  --model_family {kolors,auraflow,omnigen,flux,deepfloyd,cosmos2image,sana,qwen_image,pixart_sigma,sdxl,sd1x,sd2x,wan,hidream,sd3,lumina2,ltxvideo,ace_step,heartmula}
                        The base model architecture family to train
  --model_flavour MODEL_FLAVOUR
                        Specific variant of the selected model family.
                        ACE-Step flavours are `base`, `v15-turbo`,
                        `v15-base`, and `v15-sft`. The v1.5 flavours support
                        training and built-in validation audio generation, and
                        require `--trust_remote_code` for the upstream
                        repository.
  --controlnet [CONTROLNET]
                        Train ControlNet (full or LoRA) branches alongside the
                        primary network.
  --pretrained_model_name_or_path PRETRAINED_MODEL_NAME_OR_PATH
                        Optional override of the model checkpoint. Leave blank
                        to use the default path for the selected model
                        flavour.
  --output_dir OUTPUT_DIR
                        Directory where model checkpoints and logs will be
                        saved
  --logging_dir LOGGING_DIR
                        Directory for TensorBoard logs
  --model_type {full,lora}
                        Choose between full model training or LoRA adapter
                        training
  --seed SEED           Seed used for deterministic training behaviour
  --resolution RESOLUTION
                        Resolution for training images
  --resume_from_checkpoint RESUME_FROM_CHECKPOINT
                        Select checkpoint to resume training from
  --prediction_type {epsilon,v_prediction,sample,flow_matching,flow_map}
                        The parameterization type for the diffusion model
  --pretrained_vae_model_name_or_path PRETRAINED_VAE_MODEL_NAME_OR_PATH
                        Path to pretrained VAE model
  --vae_dtype {default,fp32,fp16,bf16}
                        Precision for VAE encoding/decoding. Lower precision
                        saves memory.
  --vae_cache_ondemand [VAE_CACHE_ONDEMAND]
                        Process VAE latents during training instead of
                        precomputing them
  --vae_cache_disable [VAE_CACHE_DISABLE]
                        Implicitly enables on-demand caching and disables
                        writing embeddings to disk.
  --accelerator_cache_clear_interval ACCELERATOR_CACHE_CLEAR_INTERVAL
                        Clear the cache from VRAM every X steps to prevent
                        memory leaks
  --aspect_bucket_rounding {1,2,3,4,5,6,7,8,9}
                        Number of decimal places to round aspect ratios to for
                        bucket creation
  --base_model_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}
                        Precision for loading the base model. Lower precision
                        saves memory.
  --text_encoder_1_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}
                        Precision for text encoders. Lower precision saves
                        memory.
  --text_encoder_2_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}
                        Precision for text encoders. Lower precision saves
                        memory.
  --text_encoder_3_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}
                        Precision for text encoders. Lower precision saves
                        memory.
  --text_encoder_4_precision {no_change,int8-quanto,int4-quanto,int2-quanto,int8-torchao,int8dq-torchao,int8dq-int4-torchao,nf4-bnb,int4-torchao,fp8-quanto,fp8uz-quanto,fp8-native,fp8-torchao,fp8wo-torchao,fp8-int4-torchao,fp8-transformerengine}
                        Precision for text encoders. Lower precision saves
                        memory.
  --gradient_checkpointing_interval GRADIENT_CHECKPOINTING_INTERVAL
                        Checkpoint every N transformer blocks
  --gradient_checkpointing_segment_stride GRADIENT_CHECKPOINTING_SEGMENT_STRIDE
                        Start a checkpointed segment every N transformer blocks
  --offload_during_startup [OFFLOAD_DURING_STARTUP]
                        Offload text encoders to CPU during VAE caching
  --quantize_via {cpu,accelerator,pipeline}
                        Where to perform model quantization
  --quantization_config QUANTIZATION_CONFIG
                        JSON or file path describing Diffusers quantization
                        config for pipeline quantization
  --fuse_qkv_projections [FUSE_QKV_PROJECTIONS]
                        Enables Flash Attention 3 when supported; otherwise
                        falls back to PyTorch SDPA.
  --control [CONTROL]   Enable channel-wise control style training
  --controlnet_custom_config CONTROLNET_CUSTOM_CONFIG
                        Custom configuration for ControlNet models
  --controlnet_model_name_or_path CONTROLNET_MODEL_NAME_OR_PATH
                        Path to ControlNet model weights to preload
  --tread_config TREAD_CONFIG
                        Configuration for TREAD training method
  --diffusion_blocks_config DIFFUSION_BLOCKS_CONFIG
                        Configuration for DiffusionBlocks training
  --pretrained_transformer_model_name_or_path PRETRAINED_TRANSFORMER_MODEL_NAME_OR_PATH
                        Path to pretrained transformer model
  --pretrained_transformer_subfolder PRETRAINED_TRANSFORMER_SUBFOLDER
                        Subfolder containing transformer model weights
  --pretrained_unet_model_name_or_path PRETRAINED_UNET_MODEL_NAME_OR_PATH
                        Path to pretrained UNet model
  --pretrained_unet_subfolder PRETRAINED_UNET_SUBFOLDER
                        Subfolder containing UNet model weights
  --pretrained_t5_model_name_or_path PRETRAINED_T5_MODEL_NAME_OR_PATH
                        Path to pretrained T5 model
  --pretrained_gemma_model_name_or_path PRETRAINED_GEMMA_MODEL_NAME_OR_PATH
                        Path to pretrained Gemma model
  --qwen_text_encoder_model_name_or_path QWEN_TEXT_ENCODER_MODEL_NAME_OR_PATH
                        Path to pretrained Qwen text encoder model
  --revision REVISION   Git branch/tag/commit for model version
  --variant VARIANT     Model variant (e.g., fp16, bf16)
  --base_model_default_dtype {bf16,fp32}
                        Default precision for quantized base model weights
  --unet_attention_slice [UNET_ATTENTION_SLICE]
                        Enable attention slicing for SDXL UNet
  --num_train_epochs NUM_TRAIN_EPOCHS
                        Number of times to iterate through the entire dataset
  --max_train_steps MAX_TRAIN_STEPS
                        Maximum number of training steps (0 = use epochs
                        instead)
  --train_batch_size TRAIN_BATCH_SIZE
                        Number of samples processed per forward/backward pass
                        (per device).
  --learning_rate LEARNING_RATE
                        Base learning rate for training
  --optimizer {adamw_bf16,ao-adamw8bit,ao-adamw4bit,ao-adamfp8,ao-adamwfp8,adamw_schedulefree,adamw_schedulefree+aggressive,adamw_schedulefree+no_kahan,optimi-stableadamw,optimi-adamw,optimi-lion,optimi-radam,optimi-ranger,optimi-adan,optimi-adam,optimi-sgd,soap,prodigy}
                        Optimization algorithm for training
  --optimizer_config OPTIMIZER_CONFIG
                        Comma-separated key=value pairs forwarded to the
                        selected optimizer
  --lr_scheduler {linear,sine,cosine,cosine_with_restarts,polynomial,constant,constant_with_warmup}
                        How learning rate changes during training
  --gradient_accumulation_steps GRADIENT_ACCUMULATION_STEPS
                        Number of steps to accumulate gradients
  --lr_warmup_steps LR_WARMUP_STEPS
                        Number of steps to gradually increase LR from 0
  --checkpoints_total_limit CHECKPOINTS_TOTAL_LIMIT
                        Maximum number of checkpoints to keep on disk
  --gradient_checkpointing [GRADIENT_CHECKPOINTING]
                        Trade compute for memory during training
  --train_text_encoder [TRAIN_TEXT_ENCODER]
                        Also train the text encoder (CLIP) model
  --text_encoder_lr TEXT_ENCODER_LR
                        Separate learning rate for text encoder
  --lr_num_cycles LR_NUM_CYCLES
                        Number of cosine annealing cycles
  --lr_power LR_POWER   Power for polynomial decay scheduler
  --use_soft_min_snr [USE_SOFT_MIN_SNR]
                        Use soft clamping instead of hard clamping for Min-SNR
  --use_ema [USE_EMA]   Maintain an exponential moving average copy of the
                        model during training.
  --ema_device {accelerator,cpu}
                        Where to keep the EMA weights in-between updates.
  --ema_cpu_only [EMA_CPU_ONLY]
                        Keep EMA weights exclusively on CPU even when
                        ema_device would normally move them.
  --ema_update_interval EMA_UPDATE_INTERVAL
                        Update EMA weights every N optimizer steps
  --ema_foreach_disable [EMA_FOREACH_DISABLE]
                        Fallback to standard tensor ops instead of
                        torch.foreach updates.
  --ema_decay EMA_DECAY
                        Smoothing factor for EMA updates (closer to 1.0 =
                        slower drift).
  --lora_rank LORA_RANK
                        Dimension of LoRA update matrices
  --lora_alpha LORA_ALPHA
                        Scaling factor for LoRA updates
  --lora_type {standard,lycoris}
                        LoRA implementation type
  --lora_dropout LORA_DROPOUT
                        LoRA dropout randomly ignores neurons during training.
                        This can help prevent overfitting.
  --lora_init_type {default,gaussian,loftq,olora,pissa}
                        The initialization type for the LoRA model
  --peft_lora_mode {standard,singlora}
                        PEFT LoRA training mode
  --peft_lora_target_modules PEFT_LORA_TARGET_MODULES
                        JSON array (or path to a JSON file) listing PEFT
                        LoRA target module names. Overrides preset targets.
  --singlora_ramp_up_steps SINGLORA_RAMP_UP_STEPS
                        Number of ramp-up steps for SingLoRA
  --slider_lora_target [SLIDER_LORA_TARGET]
                        Route LoRA training to slider-friendly targets
                        (self-attn + conv/time embeddings). Only affects
                        standard PEFT LoRA.
  --init_lora INIT_LORA
                        Specify an existing LoRA or LyCORIS safetensors file
                        to initialize the adapter
  --init_lora_step INIT_LORA_STEP
                        Continue global-step accounting from a model-only LoRA
                        checkpoint without optimizer state
  --init_lora_ema INIT_LORA_EMA
                        Load a raw SimpleTuner EMA state alongside init_lora
  --lycoris_config LYCORIS_CONFIG
                        Path to LyCORIS configuration JSON file
  --init_lokr_norm INIT_LOKR_NORM
                        Perturbed normal initialization for LyCORIS LoKr
                        layers
  --flux_lora_target {mmdit,context,context+ffs,all,all+ffs,ai-toolkit,tiny,nano,controlnet,all+ffs+embedder,all+ffs+embedder+controlnet}
                        Which layers to train in Flux models
  --use_dora [USE_DORA]
                        Enable DoRA (Weight-Decomposed LoRA)
  --resolution_type {pixel,area,pixel_area}
                        How to interpret the resolution value
  --data_backend_config DATA_BACKEND_CONFIG
                        Select a saved dataset configuration (managed in
                        Datasets & Environments tabs)
  --caption_strategy {filename,textfile,instance_prompt,parquet}
                        How to load captions for images
  --conditioning_multidataset_sampling {combined,random}
                        How to sample from multiple conditioning datasets
  --instance_prompt INSTANCE_PROMPT
                        Instance prompt for training
  --parquet_caption_column PARQUET_CAPTION_COLUMN
                        Column name containing captions in parquet files
  --parquet_filename_column PARQUET_FILENAME_COLUMN
                        Column name containing image paths in parquet files
  --ignore_missing_files [IGNORE_MISSING_FILES]
                        Continue training even if some files are missing
  --vae_cache_scan_behaviour {recreate,sync}
                        How to scan VAE cache for missing files
  --vae_enable_slicing [VAE_ENABLE_SLICING]
                        Enable VAE attention slicing for memory efficiency
  --vae_enable_tiling [VAE_ENABLE_TILING]
                        Enable VAE tiling for large images
  --vae_enable_patch_conv [VAE_ENABLE_PATCH_CONV]
                        Enable patch-based 3D conv for HunyuanVideo VAE to
                        reduce peak VRAM (slight slowdown)
  --vae_batch_size VAE_BATCH_SIZE
                        Batch size for VAE encoding during caching
  --caption_dropout_probability CAPTION_DROPOUT_PROBABILITY
                        Caption dropout will randomly drop captions and, for
                        SDXL, size conditioning inputs based on this
                        probability
  --tokenizer_max_length TOKENIZER_MAX_LENGTH
                        Override the tokenizer sequence length (advanced).
  --validation_step_interval VALIDATION_STEP_INTERVAL
                        Run validation every N training steps (deprecated alias: --validation_steps)
  --validation_epoch_interval VALIDATION_EPOCH_INTERVAL
                        Run validation every N training epochs
  --validate_after_step VALIDATE_AFTER_STEP
                        Skip scheduled validation until the global training
                        step reaches this value
  --validate_after_epoch VALIDATE_AFTER_EPOCH
                        Skip scheduled validation until the training epoch
                        reaches this value
  --disable_benchmark [DISABLE_BENCHMARK]
                        Skip generating baseline comparison images before
                        training starts
  --validation_prompt VALIDATION_PROMPT
                        Prompt to use for validation images
  --validation_input VALIDATION_INPUT
                        JSON list of validation input image paths and prompts
  --num_validation_images NUM_VALIDATION_IMAGES
                        Number of images to generate per validation
  --num_eval_images NUM_EVAL_IMAGES
                        Number of images to generate for evaluation metrics
  --eval_steps_interval EVAL_STEPS_INTERVAL
                        Run evaluation every N training steps
  --eval_epoch_interval EVAL_EPOCH_INTERVAL
                        Run evaluation every N training epochs (decimals run
                        multiple times per epoch)
  --eval_timesteps EVAL_TIMESTEPS
                        Number of timesteps for evaluation
  --eval_dataset_pooling [EVAL_DATASET_POOLING]
                        Combine evaluation metrics from all datasets into a
                        single chart
  --evaluation_type {none,clip}
                        Type of evaluation metrics to compute
  --pretrained_evaluation_model_name_or_path PRETRAINED_EVALUATION_MODEL_NAME_OR_PATH
                        Path to pretrained model for evaluation metrics
  --validation_guidance VALIDATION_GUIDANCE
                        CFG guidance scale for validation images
  --validation_num_inference_steps VALIDATION_NUM_INFERENCE_STEPS
                        Number of diffusion steps for validation renders
  --validation_on_startup [VALIDATION_ON_STARTUP]
                        Run validation on the base model before training
                        starts
  --validation_using_datasets [VALIDATION_USING_DATASETS]
                        Use random images from training datasets for
                        validation
  --validation_torch_compile [VALIDATION_TORCH_COMPILE]
                        Use torch.compile() on validation pipeline for speed
  --validation_guidance_real VALIDATION_GUIDANCE_REAL
                        CFG value for distilled models (e.g., FLUX schnell)
  --validation_no_cfg_until_timestep VALIDATION_NO_CFG_UNTIL_TIMESTEP
                        Skip CFG for initial timesteps (Flux only)
  --validation_negative_prompt VALIDATION_NEGATIVE_PROMPT
                        Negative prompt for validation images
  --validation_randomize [VALIDATION_RANDOMIZE]
                        Use random seeds for each validation
  --validation_seed VALIDATION_SEED
                        Fixed seed for reproducible validation images
  --validation_disable [VALIDATION_DISABLE]
                        Completely disable validation image generation
  --validation_prompt_library [VALIDATION_PROMPT_LIBRARY]
                        Use SimpleTuner's built-in prompt library. Use "audio"
                        for music/audio caption + lyrics prompts.
  --user_prompt_library USER_PROMPT_LIBRARY
                        Path to custom JSON prompt library. Entries may use
                        prompt or caption, plus optional lyrics.
  --eval_dataset_id EVAL_DATASET_ID
                        Specific dataset to use for evaluation metrics
  --validation_stitch_input_location {left,right}
                        Where to place input image in img2img validations
  --validation_guidance_rescale VALIDATION_GUIDANCE_RESCALE
                        CFG rescale value for validation
  --validation_disable_unconditional [VALIDATION_DISABLE_UNCONDITIONAL]
                        Disable unconditional image generation during
                        validation
  --validation_guidance_skip_layers VALIDATION_GUIDANCE_SKIP_LAYERS
                        JSON list of transformer layers to skip during
                        classifier-free guidance
  --validation_guidance_skip_layers_start VALIDATION_GUIDANCE_SKIP_LAYERS_START
                        Starting layer index to skip guidance
  --validation_guidance_skip_layers_stop VALIDATION_GUIDANCE_SKIP_LAYERS_STOP
                        Ending layer index to skip guidance
  --validation_guidance_skip_scale VALIDATION_GUIDANCE_SKIP_SCALE
                        Scale guidance strength when applying layer skipping
  --validation_lycoris_strength VALIDATION_LYCORIS_STRENGTH
                        Strength multiplier for LyCORIS validation
  --validation_noise_scheduler {ddim,ddpm,euler,euler-a,unipc,dpm++,perflow}
                        Noise scheduler for validation
  --validation_num_video_frames VALIDATION_NUM_VIDEO_FRAMES
                        Number of frames for video validation
  --validation_audio_only [VALIDATION_AUDIO_ONLY]
                        Disable video generation during validation and emit
                        audio only
  --validation_resolution VALIDATION_RESOLUTION
                        Override resolution for validation images (pixels or
                        megapixels)
  --validation_seed_source {cpu,gpu}
                        Source device used to generate validation seeds
  --i_know_what_i_am_doing [I_KNOW_WHAT_I_AM_DOING]
                        Unlock experimental overrides and bypass built-in
                        safety limits. Also bypasses the sampler batch-size
                        mismatch check on resume (same effect as
                        SIMPLETUNER_ALLOW_MODIFYING_BSZ=1).
  --flow_sigmoid_scale FLOW_SIGMOID_SCALE
                        Scale factor for sigmoid timestep sampling for flow-
                        matching models.
  --flux_fast_schedule [FLUX_FAST_SCHEDULE]
                        Use experimental fast schedule for Flux training
  --flow_use_uniform_schedule [FLOW_USE_UNIFORM_SCHEDULE]
                        Use uniform schedule instead of sigmoid for flow-
                        matching
  --flow_use_beta_schedule [FLOW_USE_BETA_SCHEDULE]
                        Use beta schedule instead of sigmoid for flow-matching
  --flow_beta_schedule_alpha FLOW_BETA_SCHEDULE_ALPHA
                        Alpha value for beta schedule (default: 2.0)
  --flow_beta_schedule_beta FLOW_BETA_SCHEDULE_BETA
                        Beta value for beta schedule (default: 2.0)
  --flow_cubic_schedule_weights FLOW_CUBIC_SCHEDULE_WEIGHTS
                        Sample flow timesteps from a smooth density through
                        equally spaced non-negative weights. Use a JSON array
                        or comma-separated values; zero or one weight produces
                        a uniform distribution.
  --flow_schedule_shift FLOW_SCHEDULE_SHIFT
                        Shift the noise schedule for flow-matching models
  --flow_schedule_auto_shift [FLOW_SCHEDULE_AUTO_SHIFT]
                        Auto-adjust schedule shift based on image resolution
  --mixflow_enabled [MIXFLOW_ENABLED]
                        Enable MixFlow slowed-interpolation post-training for
                        flow-matching models.
  --mixflow_gamma MIXFLOW_GAMMA
                        Set the MixFlow slowed-interpolation range coefficient
                        (default: 0.8).
  --audio_flow_schedule_shift AUDIO_FLOW_SCHEDULE_SHIFT
                        Shift the audio noise schedule for flow-matching
                        models with audio latents
  --flow_custom_timesteps FLOW_CUSTOM_TIMESTEPS
                        Override flow-matching timestep sampling with a fixed
                        comma-separated list. The list is interpreted as
                        sigmas only when every value is in [0,1]; otherwise
                        all values are interpreted as timesteps [0,1000].
  --flow_timesteps_mode {fixed-list,round-robin}
                        Select how flow_custom_timesteps values are assigned
                        to samples.
  --flux_guidance_mode {constant,random-range}
                        Guidance mode for Flux training
  --flux_attention_masked_training [FLUX_ATTENTION_MASKED_TRAINING]
                        Enable attention masked training for Flux models
  --flux_guidance_value FLUX_GUIDANCE_VALUE
                        Guidance value for constant mode
  --flux_guidance_min FLUX_GUIDANCE_MIN
                        Minimum guidance value for random-range mode
  --flux_guidance_max FLUX_GUIDANCE_MAX
                        Maximum guidance value for random-range mode
  --t5_padding {zero,unmodified}
                        Padding behavior for T5 text encoder
  --sd3_clip_uncond_behaviour {empty_string,zero}
                        How SD3 handles unconditional prompts
  --sd3_t5_uncond_behaviour {empty_string,zero}
                        How SD3 T5 handles unconditional prompts
  --soft_min_snr_sigma_data SOFT_MIN_SNR_SIGMA_DATA
                        Sigma data for soft min SNR weighting
  --mixed_precision {no,fp16,bf16,fp8}
                        Precision for training computations
  --attention_mechanism {diffusers,xformers,flash-attn,flash-attn-2,flash-attn-3,flash-attn-3-varlen,flex,kohaku-fa,kohaku-fa-auto,metal-flash-attention,metal-flash-attention-int8,metal-flash-attention-int4,native-efficient,native-flash,native-math,native-npu,native-xla,sla,sageattention,sageattention-int8-fp16-triton,sageattention-int8-fp16-cuda,sageattention-int8-fp8-cuda}
                        Attention computation backend
  --sageattention_usage {training,inference,training+inference}
                        When to use SageAttention
  --disable_tf32 [DISABLE_TF32]
                        Force IEEE FP32 precision (disables TF32) using
                        PyTorch's fp32_precision controls when available
  --set_grads_to_none [SET_GRADS_TO_NONE]
                        Set gradients to None instead of zero
  --noise_offset NOISE_OFFSET
                        Add noise offset to training
  --noise_offset_probability NOISE_OFFSET_PROBABILITY
                        Probability of applying noise offset
  --input_perturbation INPUT_PERTURBATION
                        Add additional noise only to the inputs fed to the
                        model during training
  --input_perturbation_steps INPUT_PERTURBATION_STEPS
                        Only apply input perturbation over the first N steps
                        with linear decay
  --lr_end LR_END       A polynomial learning rate will end up at this value
                        after the specified number of warmup steps
  --lr_scale [LR_SCALE]
                        Scale the learning rate by the number of GPUs,
                        gradient accumulation steps, and batch size
  --lr_scale_sqrt [LR_SCALE_SQRT]
                        If using --lr_scale, use the square root of (number of
                        GPUs * gradient accumulation steps * batch size)
  --strict_epoch_limit [STRICT_EPOCH_LIMIT]
                        Stop training when the epoch counter reaches
                        --num_train_epochs, even if --max_train_steps
                        has not been reached
  --freeze_encoder_before FREEZE_ENCODER_BEFORE
                        When using 'before' strategy, we will freeze layers
                        earlier than this
  --freeze_encoder_after FREEZE_ENCODER_AFTER
                        When using 'after' strategy, we will freeze layers
                        later than this
  --freeze_encoder_strategy {before,between,after}
                        When freezing the text encoder, we can use the
                        'before', 'between', or 'after' strategy
  --layer_freeze_strategy {none,bitfit}
                        When freezing parameters, we can use the 'none' or
                        'bitfit' strategy
  --fully_unload_text_encoder [FULLY_UNLOAD_TEXT_ENCODER]
                        If set, will fully unload the text_encoder from memory
                        when not in use
  --save_text_encoder [SAVE_TEXT_ENCODER]
                        If set, will save the text encoder after training
  --text_encoder_limit TEXT_ENCODER_LIMIT
                        When training the text encoder, we want to limit how
                        long it trains for to avoid catastrophic loss
  --prepend_instance_prompt [PREPEND_INSTANCE_PROMPT]
                        When determining the captions from the filename,
                        prepend the instance prompt as an enforced keyword
  --only_instance_prompt [ONLY_INSTANCE_PROMPT]
                        Use the instance prompt instead of the caption from
                        filename
  --data_aesthetic_score DATA_AESTHETIC_SCORE
                        Since currently we do not calculate aesthetic scores
                        for data, we will statically set it to one value. This
                        is only used by the SDXL Refiner
  --delete_unwanted_images [DELETE_UNWANTED_IMAGES]
                        If set, will delete images that are not of a minimum
                        size to save on disk space for large training runs
  --delete_problematic_images [DELETE_PROBLEMATIC_IMAGES]
                        If set, any images that error out during load will be
                        removed from the underlying storage medium
  --disable_bucket_pruning [DISABLE_BUCKET_PRUNING]
                        When training on very small datasets, you might not
                        care that the batch sizes will outpace your image
                        count. Setting this option will prevent SimpleTuner
                        from deleting your bucket lists that do not meet the
                        minimum image count requirements. Use at your own
                        risk, it may end up throwing off your statistics or
                        epoch tracking
  --disable_segmented_timestep_sampling [DISABLE_SEGMENTED_TIMESTEP_SAMPLING]
                        By default, the timestep schedule is divided into
                        roughly `train_batch_size` number of segments, and
                        then each of those are sampled from separately. This
                        improves the selection distribution, but may not be
                        desired in certain training scenarios, eg. when
                        limiting the timestep selection range
  --preserve_data_backend_cache [PRESERVE_DATA_BACKEND_CACHE]
                        For very large cloud storage buckets that will never
                        change, enabling this option will prevent the trainer
                        from scanning it at startup, by preserving the cache
                        files that we generate. Be careful when using this,
                        as, switching datasets can result in the preserved
                        cache being used, which would be problematic.
                        Currently, cache is not stored in the dataset itself
                        but rather, locally. This may change in a future
                        release
  --override_dataset_config [OVERRIDE_DATASET_CONFIG]
                        When provided, the dataset's config will not be
                        checked against the live backend config
  --cache_dir CACHE_DIR
                        The directory where the downloaded models and datasets
                        will be stored
  --cache_dir_text CACHE_DIR_TEXT
                        This is the path to a local directory that will
                        contain your text embed cache
  --text_cache_ondemand [TEXT_CACHE_ONDEMAND]
                        Encode missing text embeddings during training instead
                        of pre-computing the full text cache. Existing entries
                        are reused and newly encoded misses are cached.
  --text_cache_disable [TEXT_CACHE_DISABLE]
                        Disable text cache writes and encode missing embeddings
                        on demand. Existing cache entries are still read. This
                        option implies --text_cache_ondemand.
  --text_embed_full_cache [TEXT_EMBED_FULL_CACHE]
                        Store full raw text encoder outputs in the text embed
                        cache. This opts out of model-specific cache size
                        optimisations, such as Ideogram 4's frozen text
                        projection cache.
  --cache_dir_vae CACHE_DIR_VAE
                        This is the path to a local directory that will
                        contain your VAE outputs
  --compress_disk_cache [COMPRESS_DISK_CACHE]
                        If set, will gzip-compress the disk cache for Pytorch
                        files. This will save substantial disk space, but may
                        slow down the training process
  --aspect_bucket_disable_rebuild [ASPECT_BUCKET_DISABLE_REBUILD]
                        Skip random aspect bucket rebuilding for datasets
                        with vae_cache_clear_each_epoch enabled. The VAE
                        cache still refreshes each epoch for those datasets.
  --keep_vae_loaded [KEEP_VAE_LOADED]
                        If set, will keep the VAE loaded in memory. This can
                        reduce disk churn, but consumes VRAM during the
                        forward pass
  --skip_file_discovery SKIP_FILE_DISCOVERY
                        Comma-separated values of which stages to skip
                        discovery for. Skipping any stage will speed up
                        resumption, but will increase the risk of errors, as
                        missing images or incorrectly bucketed images may not
                        be caught. Valid options: aspect, vae, text, metadata
  --data_backend_sampling {uniform,auto-weighting,round-robin}
                        Choose how training selects batches across datasets.
  --image_processing_batch_size IMAGE_PROCESSING_BATCH_SIZE
                        When resizing and cropping images, we do it in
                        parallel using processes or threads. This defines how
                        many images will be read into the queue before they
                        are processed
  --write_batch_size WRITE_BATCH_SIZE
                        When using certain storage backends, it is better to
                        batch smaller writes rather than continuous
                        dispatching. In SimpleTuner, write batching is
                        currently applied during VAE caching, when many small
                        objects are written. This mostly applies to S3, but
                        some shared server filesystems may benefit as well.
                        Default: 64
  --read_batch_size READ_BATCH_SIZE
                        Used by the VAE cache to prefetch image data. This is
                        the number of images to read ahead
  --text_encoder_batch_size TEXT_ENCODER_BATCH_SIZE
                        Batch size used when precomputing uncached text
                        embeddings. A value of 1 preserves the original one-
                        caption-per-forward behavior.
  --enable_multiprocessing [ENABLE_MULTIPROCESSING]
                        If set, will use processes instead of threads during
                        metadata caching operations
  --max_workers MAX_WORKERS
                        How many active threads or processes to run during VAE
                        caching
  --aws_max_pool_connections AWS_MAX_POOL_CONNECTIONS
                        When using AWS backends, the maximum number of
                        connections to keep open to the S3 bucket at a single
                        time
  --torch_num_threads TORCH_NUM_THREADS
                        The number of threads to use for PyTorch operations.
                        This is not the same as the number of workers
  --dataloader_prefetch [DATALOADER_PREFETCH]
                        When provided, the dataloader will read-ahead and
                        attempt to retrieve latents, text embeds, and other
                        metadata ahead of the time when the batch is required,
                        so that it can be immediately available
  --dataloader_prefetch_qlen DATALOADER_PREFETCH_QLEN
                        Set the number of prefetched batches
  --dataloader_prefetch_device_threshold_mb DATALOADER_PREFETCH_DEVICE_THRESHOLD_MB
                        Minimum CPU batch payload in MiB to page-lock and
                        transfer on a dedicated CUDA stream during dataloader
                        prefetch; 0 disables device staging
  --aspect_bucket_worker_count ASPECT_BUCKET_WORKER_COUNT
                        The number of workers to use for aspect bucketing.
                        This is a CPU-bound task, so the number of workers
                        should be set to the number of CPU threads available.
                        If you use an I/O bound backend, an even higher value
                        may make sense. Default: 12
  --aspect_bucket_alignment {8,16,24,32,64}
                        When training diffusion models, the image sizes
                        generally must align to a 64 pixel interval
  --minimum_image_size MINIMUM_IMAGE_SIZE
                        The minimum resolution for both sides of input images
  --maximum_image_size MAXIMUM_IMAGE_SIZE
                        When cropping images that are excessively large, the
                        entire scene context may be lost, eg. the crop might
                        just end up being a portion of the background. To
                        avoid this, a maximum image size may be provided,
                        which will result in very-large images being
                        downsampled before cropping them. This value uses
                        --resolution_type to determine whether it is a pixel
                        edge or megapixel value
  --target_downsample_size TARGET_DOWNSAMPLE_SIZE
                        When using --maximum_image_size, very-large images
                        exceeding that value will be downsampled to this
                        target size before cropping
  --max_upscale_threshold MAX_UPSCALE_THRESHOLD
                        Limit upscaling of small images to prevent quality
                        degradation (opt-in). When set, filters out aspect
                        buckets requiring upscaling beyond this threshold.
                        For example, 0.2 allows up to 20% upscaling. Default
                        (None) allows unlimited upscaling. Must be between 0
                        and 1.
  --metadata_update_interval METADATA_UPDATE_INTERVAL
                        When generating the aspect bucket indicies, we want to
                        save it every X seconds
  --debug_aspect_buckets [DEBUG_ASPECT_BUCKETS]
                        If set, will print excessive debugging for aspect
                        bucket operations
  --debug_dataset_loader [DEBUG_DATASET_LOADER]
                        If set, will print excessive debugging for data loader
                        operations
  --print_filenames [PRINT_FILENAMES]
                        If any image files are stopping the process eg. due to
                        corruption or truncation, this will help identify
                        which is at fault
  --print_sampler_statistics [PRINT_SAMPLER_STATISTICS]
                        If provided, will print statistics about the dataset
                        sampler. This is useful for debugging
  --timestep_bias_strategy {earlier,later,range,none}
                        Strategy for biasing timestep sampling
  --timestep_bias_begin TIMESTEP_BIAS_BEGIN
                        Beginning of timestep bias range
  --timestep_bias_end TIMESTEP_BIAS_END
                        End of timestep bias range
  --timestep_bias_multiplier TIMESTEP_BIAS_MULTIPLIER
                        Multiplier for timestep bias probability
  --timestep_bias_portion TIMESTEP_BIAS_PORTION
                        Portion of training steps to apply timestep bias
  --training_scheduler_timestep_spacing {leading,linspace,trailing}
                        Timestep spacing for training scheduler
  --inference_scheduler_timestep_spacing {leading,linspace,trailing}
                        Timestep spacing for inference scheduler
  --loss_type {l2,huber,smooth_l1}
                        Loss function for training
  --huber_schedule {snr,exponential,constant}
                        Schedule for Huber loss transition threshold
  --huber_c HUBER_C     Transition point between L2 and L1 regions for Huber
                        loss
  --snr_gamma SNR_GAMMA
                        SNR weighting gamma value (0 = disabled)
  --masked_loss_probability MASKED_LOSS_PROBABILITY
                        Probability of applying masked loss weighting per
                        batch
  --hidream_use_load_balancing_loss [HIDREAM_USE_LOAD_BALANCING_LOSS]
                        Apply experimental load balancing loss when training
                        HiDream models.
  --hidream_load_balancing_loss_weight HIDREAM_LOAD_BALANCING_LOSS_WEIGHT
                        Strength multiplier for HiDream load balancing loss.
  --adam_beta1 ADAM_BETA1
                        First moment decay rate for Adam optimizers
  --adam_beta2 ADAM_BETA2
                        Second moment decay rate for Adam optimizers
  --optimizer_beta1 OPTIMIZER_BETA1
                        First moment decay rate for optimizers
  --optimizer_beta2 OPTIMIZER_BETA2
                        Second moment decay rate for optimizers
  --optimizer_cpu_offload_method {none}
                        Method for CPU offloading optimizer states
  --gradient_precision {unmodified,fp32}
                        Precision for gradient computation
  --adam_weight_decay ADAM_WEIGHT_DECAY
                        L2 regularisation strength for Adam-family optimizers.
  --adam_epsilon ADAM_EPSILON
                        Small constant added for numerical stability.
  --prodigy_steps PRODIGY_STEPS
                        Number of steps Prodigy should spend adapting its
                        learning rate.
  --max_grad_norm MAX_GRAD_NORM
                        Gradient clipping threshold to prevent exploding
                        gradients.
  --grad_clip_method {value,norm}
                        Strategy for applying max_grad_norm during clipping.
  --optimizer_offload_gradients [OPTIMIZER_OFFLOAD_GRADIENTS]
                        Move optimizer gradients to CPU to save GPU memory.
  --fuse_optimizer [FUSE_OPTIMIZER]
                        Enable fused kernels when offloading to reduce memory
                        overhead.
  --optimizer_release_gradients [OPTIMIZER_RELEASE_GRADIENTS]
                        Free gradient tensors immediately after optimizer step
                        when using Optimi optimizers.
  --push_to_hub [PUSH_TO_HUB]
                        Automatically upload the trained model to your Hugging
                        Face Hub repository.
  --push_to_hub_background [PUSH_TO_HUB_BACKGROUND]
                        Run Hub uploads in a background worker so training is
                        not blocked while pushing.
  --push_checkpoints_to_hub [PUSH_CHECKPOINTS_TO_HUB]
                        Upload intermediate checkpoints to the same Hugging
                        Face repository during training.
  --publishing_config PUBLISHING_CONFIG
                        Optional JSON/file path describing additional
                        publishing targets (S3/Backblaze B2/Azure Blob/Dropbox).
  --hub_model_id HUB_MODEL_ID
                        If left blank, SimpleTuner derives a name from the
                        project settings when pushing to Hub.
  --model_card_private [MODEL_CARD_PRIVATE]
                        Create the Hugging Face repository as private instead
                        of public.
  --model_card_safe_for_work [MODEL_CARD_SAFE_FOR_WORK]
                        Remove the default NSFW warning from the generated
                        model card on Hugging Face Hub.
  --model_card_base_model MODEL_CARD_BASE_MODEL
                        Base repository for model-card metadata when training from a local checkpoint.
  --model_card_note MODEL_CARD_NOTE
                        Optional note that appears at the top of the generated
                        model card.
  --modelspec_comment MODELSPEC_COMMENT
                        Text embedded in safetensors file metadata as
                        modelspec.comment, visible in external model viewers.
  --report_to {simpletuner,tensorboard,wandb,swanlab,comet_ml,custom-tracker,none}
                        Where to log training metrics
  --checkpoint_step_interval CHECKPOINT_STEP_INTERVAL
                        Save model checkpoint every N steps (deprecated alias: --checkpointing_steps)
  --checkpoint_epoch_interval CHECKPOINT_EPOCH_INTERVAL
                        Save model checkpoint every N epochs
  --checkpointing_rolling_steps CHECKPOINTING_ROLLING_STEPS
                        Rolling checkpoint window size for continuous
                        checkpointing
  --checkpointing_use_tempdir [CHECKPOINTING_USE_TEMPDIR]
                        Use temporary directory for checkpoint files before
                        final save
  --delete_invalid_checkpoints [DELETE_INVALID_CHECKPOINTS]
                        Delete local checkpoints that cannot be loaded while
                        resuming.
  --checkpoints_rolling_total_limit CHECKPOINTS_ROLLING_TOTAL_LIMIT
                        Maximum number of rolling checkpoints to keep
  --tracker_run_name TRACKER_RUN_NAME
                        Name for this training run in tracking platforms
  --tracker_project_name TRACKER_PROJECT_NAME
                        Project name in tracking platforms
  --tracker_image_layout {gallery,table}
                        How validation images are displayed in trackers
  --enable_watermark [ENABLE_WATERMARK]
                        Add invisible watermark to generated images
  --framerate FRAMERATE
                        Framerate for video model training
  --seed_for_each_device [SEED_FOR_EACH_DEVICE]
                        Use a unique deterministic seed per GPU instead of
                        sharing one seed across devices.
  --snr_weight SNR_WEIGHT
                        Weight factor for SNR-based loss scaling
  --rescale_betas_zero_snr [RESCALE_BETAS_ZERO_SNR]
                        Rescale betas for zero terminal SNR
  --webhook_config WEBHOOK_CONFIG
                        Path to webhook configuration file
  --webhook_reporting_interval WEBHOOK_REPORTING_INTERVAL
                        Interval for webhook reports (seconds)
  --distillation_method {lcm,dcm,dmd,perflow,flow_dpo,anyflow,assistant_lora,h3_drift,self_transcendence}
                        Method for model distillation
                        Distillation methods cannot be combined with
                        --train_text_encoder.
  --distillation_config DISTILLATION_CONFIG
                        Path to distillation configuration file
  --ema_validation {none,ema_only,comparison}
                        Control how EMA weights are used during validation
                        runs.
  --local_rank LOCAL_RANK
                        Local rank for distributed training
  --ltx_train_mode {t2v,i2v}
                        Training mode for LTX models
  --ltx_i2v_prob LTX_I2V_PROB
                        Probability of using image-to-video training for LTX
  --ltx_partial_noise_fraction LTX_PARTIAL_NOISE_FRACTION
                        Fraction of noise to add for LTX partial training
  --ltx_protect_first_frame [LTX_PROTECT_FIRST_FRAME]
                        Protect the first frame from noise in LTX training
  --offload_param_path OFFLOAD_PARAM_PATH
                        Path to offloaded parameter files
  --offset_noise [OFFSET_NOISE]
                        Enable offset-noise training
  --quantize_activations [QUANTIZE_ACTIVATIONS]
                        Quantize model activations during training
  --refiner_training [REFINER_TRAINING]
                        Enable refiner model training mode
  --refiner_training_invert_schedule [REFINER_TRAINING_INVERT_SCHEDULE]
                        Invert the noise schedule for refiner training
  --refiner_training_strength REFINER_TRAINING_STRENGTH
                        Strength of refiner training
  --sdxl_refiner_uses_full_range [SDXL_REFINER_USES_FULL_RANGE]
                        Use full timestep range for SDXL refiner
  --sana_complex_human_instruction SANA_COMPLEX_HUMAN_INSTRUCTION
                        Complex human instruction for Sana model training
```

### `--distillation_method=assistant_lora`

Select `--distillation_method=assistant_lora` to train a positive assistant adapter on fresh, adapter-disabled base-model generations from caption datasets. Initial support is Qwen Image 2.1. `distillation_config.assistant_lora` accepts `num_inference_steps` (40), `resolutions` (`[[1024, 1024]]`, width then height; multiples of 32) and `seed` (42). Cached text embeddings are required; terminal latents are not cached. See the [Qwen guide](quickstart/QWEN_IMAGE_2-1.md).

Caption datasets support `dataloader_prefetch: true` when every training dataset checkpoints its consumed position. This includes caption datasets, native Webshart schedules, and legacy image, video, and audio samplers that save consumed progress. Resume rejects changes to caption identities/text, batch size, repeats, shuffle, seed, accumulation or distributed layout. Assistant checkpoints also reject changes to the generation seed, resolution list or teacher inference-step count.

Assistant LoRA and AnyFlow temporarily raise Dynamo’s per-code compile-cache limit to at least 32 for teacher, training and validation variants. A higher user limit is preserved; the original limit is restored on exit, including errors.

### `--minimax_h3_prompt_expander_url`

Optionally set `minimax_h3_prompt_expander_url` to an OpenAI-compatible server hosting `MiniMaxAI/MiniMax-H3-Image-PE`. The released text-to-image/editing prompts expand positive captions before caching; reference images are included for edits. Set `MINIMAX_H3_PROMPT_EXPANDER_API_KEY` in the environment if authentication is required. Leave the URL empty to preserve dataset captions. `h3_image` LoRA training automatically loads the frozen assistant from `SimpleTuner/minimax-h3-image-training-assistant` (`pytorch_lora_weights.safetensors`). Override it with `assistant_lora_path` or opt out with `disable_assistant_lora=true`.
