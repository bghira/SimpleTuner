# Dataloader configuration file

Here is the most basic example of a dataloader configuration file, as `multidatabackend.example.json`.

```json
[
  {
    "id": "something-special-to-remember-by",
    "type": "local",
    "instance_data_dir": "/path/to/data/tree",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "resolution": 1024,
    "minimum_image_size": 768,
    "maximum_image_size": 2048,
    "minimum_aspect_ratio": 0.50,
    "maximum_aspect_ratio": 3.00,
    "target_downsample_size": 1024,
    "resolution_type": "pixel_area",
    "prepend_instance_prompt": false,
    "instance_prompt": "something to label every image",
    "only_instance_prompt": false,
    "caption_strategy": "textfile",
    "cache_dir_vae": "/path/to/vaecache",
    "repeats": 0
  },
  {
    "id": "an example backend for text embeds.",
    "dataset_type": "text_embeds",
    "default": true,
    "type": "aws",
    "aws_bucket_name": "textembeds-something-yummy",
    "aws_region_name": null,
    "aws_endpoint_url": "https://foo.bar/",
    "aws_access_key_id": "wpz-764e9734523434",
    "aws_secret_access_key": "xyz-sdajkhfhakhfjd",
    "aws_data_prefix": "",
    "cache_dir": ""
  }
]
```

Where an example shows only the settings being discussed, merge those keys into the corresponding dataset object in your configuration array.

Use **Dataset Plan** in `simpletuner config [CONFIG_FILE]` to add, edit, or remove datasets. Save the dataset plan, then use **Review & Save** to write its `data_backend_config` reference to the model configuration. Relative dataset plan paths are interpreted from the working directory.

## Configuration Options

### `id`

- **Description:** Unique identifier for the dataset. It should remain constant once set, as it links the dataset to its state tracking entries.

### `disabled`

- **Values:** `true` | `false`
- **Description:** When set to `true`, this dataset is skipped entirely during training. Useful for temporarily excluding a dataset without removing its configuration.
- **Note:** Also accepts the spelling `disable`.

### `dataset_type`

- **Values:** `image` | `video` | `audio` | `caption` | `text` | `decision` | `text_embeds` | `image_embeds` | `conditioning_image_embeds` | `conditioning`
- **Description:** `image`, `video`, and `audio` datasets contain primary training samples. `text_embeds` contain the outputs of the text encoder cache, `image_embeds` contain the VAE latents (when a model uses one), and `conditioning_image_embeds` store cached conditioning image embeddings (such as CLIP vision features). When a dataset is marked as `conditioning`, it is possible to pair it to your `image` dataset via [the conditioning_data option](#conditioning_data)
- **Note:** Text and image embed datasets are defined differently than image datasets are. A text embed dataset stores ONLY the text embed objects. An image dataset stores the training data.
- **Note:** Don't combine images and video in a **single** dataset. Split them out.

### `text`

In Dataset, select **Add text dataset**, choose a local folder and use **Preview first record**. Each line in its .jsonl files is one training example. Subfolders are included. Set `shuffle` to `false` to preserve order. Use the same files and sampling settings to resume.

```json
[
  {"id":"chat","type":"local","dataset_type":"text","instance_data_dir":"data/chat","train_batch_size":1,"shuffle":true},
  {"id":"dev","type":"local","dataset_type":"text","instance_data_dir":"data/dev","train_batch_size":1,"shuffle":false}
]
```

Use separate folders or separate `record_file` values for training and evaluation. In **Validation → Held-out text datasets**, select the evaluation IDs and set a step or epoch interval. The training config below scores up to 64 records from `dev` every 100 steps.

```json
{"eval_dataset_id":"dev","evaluation_type":"text","eval_steps_interval":100,"num_eval_images":64}
```

Set `record_file` (Record file) to read one relative path, such as `train.parquet`, instead of scanning the folder. Supported files include JSONL, JSON arrays, CSV with headers and Parquet. CSV works with string columns. Table rows use temporary disk space for random access. The loader detects Alpaca (`instruction`, optional `input`, `output`), ShareGPT (`conversations` with `from` and `value`), and `messages` records. For message lists in `prompt` and `completion`, only assistant turns in the completion are training targets.

Plain text trains all next tokens. For pairs and chats only assistant responses contribute to the loss. After an optional system message, alternate user and assistant turns. An assistant can include `reasoning_content`. Choose `fps` or `num_frames` for video. Records exceeding `--tokenizer_max_length` (default 16,384 including media) are rejected.

User turns can contain `text`, `image` and `video` blocks. Use local paths relative to the dataset folder. Top-level `images` and `videos` go on the first user turn unless you place matching placeholders in the messages. Tool conversations accept `tools`, assistant `tool_calls` and `tool` responses with matching IDs. The model learns calls and assistant replies. Tool results provide context.

```jsonl
{"text":"A robin is a bird."}
{"prompt":"What is on the table?","completion":"A pear.","images":["photo.jpg"]}
{"messages":[{"role":"user","content":"What moves?"},{"role":"assistant","content":"A train."}],"videos":["clip.mp4"],"media_kwargs":{"num_frames":8}}
{"instruction":"Summarize","input":"A train stops.","output":"The train halted."}
{"conversations":[{"from":"human","value":"Name a color."},{"from":"gpt","value":"Blue."}]}
{"messages":[{"role":"user","content":[{"type":"image","image":"photo.jpg"},{"type":"text","text":"What fruit?"}]},{"role":"assistant","content":"A pear."}]}
```

Import a Hub split once and check the token budget before training. Each `--column TARGET=SOURCE` selects a column. Omit the mappings to keep all columns. Use `--subset`, `--split`, `--revision` or `--limit` to narrow the import. Inspection executes trusted Qwen4 processor code without loading model weights and returns a nonzero status for oversized records. Use `--record-file` for a single file.

```bash
simpletuner text import tatsu-lab/alpaca data/chat/train.jsonl --column instruction=instruction --column input=input --column output=output --limit 100
simpletuner text inspect data/chat --trust-remote-code --context-length 16384
```

### `decision`

On the Dataset page, choose **Add decision dataset**. Select a local folder and use **Preview first record** to check the question IDs and labels. SimpleTuner reads all `.jsonl` files recursively. To read a single file, set `record_file` to the relative path of a JSONL file, a JSON array or a Parquet file with nested questions. Keep separate media datasets disabled. No embedding cache is needed.

```json
[
  {
    "id": "tickets",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/tickets",
    "train_batch_size": 1,
    "shuffle": true
  }
]
```

Each line holds one text or JSON state. Questions can include `instructions`. Supply at least one target per line. Use a criterion ID for `choice`, a boolean for `noul`, and a zero-based integer for `score`. Unlabelled questions stay in the input. The loss averages labelled questions within each record, then averages records.

```jsonl
{"state":{"error":"GPU out of memory"},"questions":{"route":{"type":"choice","criteria":{"compute":"GPU issue","storage":"Disk issue"}},"urgent":{"type":"noul","instructions":"Is the job blocked?"}},"targets":{"route":"compute","urgent":true}}
{"state":"Feature request","questions":{"priority":{"type":"score","criteria":["Low","Medium","High"]}},"targets":{"priority":0}}
```

Set `shuffle` to `false` to preserve order. The default is `true`. The model truncates the state to fit `--tokenizer_max_length` (default 16,384) and rejects a schema that cannot fit. Keep the files and sampler settings unchanged when resuming.

Reserve a separate decision dataset with `eval_dataset_id`. Only labelled questions contribute to loss and accuracy. The selected dataset stays out of training even when evaluation is off. [Clef-2](quickstart/CLEF2.md)

Add `images` and `videos` as lists of local paths relative to `instance_data_dir`, even in nested JSONL files. Use visible files inside that folder. URLs, symbolic links and parent paths are rejected. The preview checks paths and shows counts. A batch can mix visual and text-only records. Worker copies include the JSONL files and their referenced media.

```jsonl
{"state":"Inspect the delivery","images":["photos/box.jpg"],"videos":["clips/drop.mp4"],"media_kwargs":{"fps":2},"questions":{"damaged":{"type":"noul"}},"targets":{"damaged":true}}
```

Use `media_kwargs.fps` or `media_kwargs.num_frames` to limit video sampling. Set `do_sample_frames` to `false` to use all frames. `images_kwargs` and `videos_kwargs` support `size` and `do_resize` inside `media_kwargs`. Video decoding requires TorchCodec and compatible FFmpeg libraries. Media and questions must fit `--tokenizer_max_length` together. Keep referenced files unchanged when resuming.

### `caption_file_extensions`

Caption discovery accepts this optional non-empty list of filename extensions, for example `["jsonl"]`. The default is `["txt", "json", "jsonl"]`. The backend’s own metadata and bucket-cache JSON files are always excluded, including when restarting from an existing caption-file listing.

### `data_generator`

Only valid for `dataset_type: "caption"` (singular). This optional object generates one PNG and matching text caption for every caption at **each** listed resolution before image, text-embedding, and VAE caching. The resulting datasets use normal image training; no distiller is required. Without this object, caption datasets still require a distiller that consumes captions.

- `resolutions` (required): a non-empty list of `WIDTHxHEIGHT` strings, with dimensions that are multiples of 32. Each bucket becomes `<id>-generated-<resolution>`, uses its native short-edge pixel resolution, and disables cropping. The source dataset's `probability` is divided across its buckets.
- `batch_size` (default `1`): generation batch size, independent of training batch size. Accelerator OOMs halve the failed batch size for that resolution and retry the same samples with the same seeds. Successful limits are remembered in the generation manifest. An OOM at batch size one, or any unrelated error, stops generation.
- `num_inference_steps` (default `40`), `guidance_scale` (default `1.0`), and `seed` (default `0`) configure inference. Qwen Image maps guidance to `true_cfg_scale`; values above one use an empty negative prompt. Validation guidance settings do not override this value.
- `output_dir` (optional): defaults to `cache_dir/generated-captions/<id>`. Outputs are stored under a recipe fingerprint and reused on restart. The fingerprint includes captions, inference settings, resolved Hub revisions, and local weight file sizes/modification times. Keep local model files immutable while generating. Changing captions, model identity, or inference settings creates a separate cache; changing batch size does not.

Generation uses the base model with adapters disabled and releases only a transformer it loaded for preprocessing. Source captions are not modified. Generation requires a single-process preparation run; multi-process runs with `data_generator` are rejected before caption ingestion. For distributed training, use the generated directories as ordinary `image` datasets with `caption_strategy: "textfile"`, one dataset per resolution, `crop: false`, `resolution_type: "pixel"`, and `resolution` set to that bucket's shorter edge. Caption datasets support `dataloader_prefetch: true` when every training dataset checkpoints its consumed position. This includes caption datasets, native Webshart schedules, and legacy image, video, and audio samplers that save consumed progress. Changing caption lists, resolution buckets, or dataset topology requires a fresh training run; generation-cache reuse does not make such checkpoint resumes compatible.

For local caption discovery, the generated output directory must be outside the source `instance_data_dir`; overlapping directories are rejected before scanning.

```json
{
  "id": "assistant-images",
  "type": "local",
  "dataset_type": "caption",
  "instance_data_dir": "data/prompts",
  "caption_strategy": "textfile",
  "data_generator": {
    "batch_size": 2,
    "resolutions": ["512x512", "768x1024"],
    "num_inference_steps": 40,
    "guidance_scale": 1.0,
    "seed": 42
  }
}
```

### `default`

- **Only applies to `dataset_type=text_embeds`**
- If set `true`, this text embed dataset will be where SimpleTuner stores the text embed cache for eg. validation prompt embeds. As they do not pair to image data, there needs to be a specific location for them to end up.

### `cache_dir`

- **Only applies to `dataset_type=text_embeds` and `dataset_type=image_embeds`**
- **Description:** Specifies where embed cache files are stored for this dataset. For `text_embeds`, this is where text encoder outputs are written. For `image_embeds`, this is where VAE latents are stored.
- **Note:** Different from `cache_dir_vae` which is set on primary image/video datasets to specify where their VAE cache goes.

### `train_batch_size`

For image and video datasets, a single positive integer applies to every resolution. To use a smaller batch at higher resolutions, pair `"resolution": [512, 1024]` with `"train_batch_size": [8, 2]`. This gives 8 samples at 512 and 2 at 1024. The lists must have the same length and order. Count repeated resolutions before deduplication and give them the same batch size. In the WebUI, enter `8, 2` under **Sampling → Batch Size**.

- **Training behavior:** Independently sampled primary datasets (`image`, `video`, `audio`, `caption`, `text`, `decision`) use the resolved value as their training microbatch size. `conditioning` is paired auxiliary data; its resolved value can still size metadata buckets, but it does not create an independent training microbatch or contribute separately to optimizer-update sample accounting.
- **Description:** Overrides the global `--train_batch_size` for this dataset. For primary datasets, the resolved value controls sampler microbatch size, bucket sizing, and instantaneous sample count whenever selected. For `conditioning`, it only affects metadata and bucket preparation. Leave unset to use the global value.
- **Gradient accumulation:** An accumulation window can select datasets with different resolved microbatch sizes. The optimizer update's global sample total is the sum of the actual local microbatch sizes across every accumulation microstep and data-parallel rank; a selected dataset without an override uses the global default on that rank.
- **Global reference:** Trainer-level learning-rate scaling and other static configuration or reporting that require one fixed batch size continue to use the global `--train_batch_size`. Therefore, the usual global/effective batch-size formula is a configured reference when dataset overrides are mixed, not an exact sample count for every optimizer update.
- **Gradient checkpointing:** Gradient checkpointing does not change batch-size arithmetic.
- **Default:** Falls back to the trainer's `--train_batch_size` argument.

### `write_batch_size`

- **Only applies to `dataset_type=text_embeds`**
- **Description:** Number of text embeds to write in a single batch operation. Higher values can improve write throughput but use more memory.
- **Default:** Falls back to the trainer's `--write_batch_size` argument (typically 128).

### `text_encoder_batch_size`

- **Only applies to `dataset_type=text_embeds`**
- **Description:** Number of captions to encode in one text encoder forward while precomputing uncached text embeddings. Higher values can improve throughput but use more VRAM.
- **Default:** Falls back to the trainer's `--text_encoder_batch_size` argument (default 1).

### `text_cache_ondemand`

- **Only applies to `dataset_type=text_embeds`**
- **Values:** `true` | `false`
- **Description:** Skips full text-embedding pre-computation. Existing entries are read from this cache, while missing embeddings are encoded during training or validation and then written to the cache.
- **Note:** Every image or video dataset assigned to this `text_embeds` backend inherits this behavior. To use different cache behavior for selected source datasets, create another `text_embeds` backend and assign it with the source dataset's `text_embeds` field.

### `text_cache_encode_only`

Set this boolean on a `text_embeds` backend to encode each training batch online. The encoder skips embedding file reads and writes, including existing entries. The default is `false`. To precompute embeddings, use a separate writable Local or AWS text-embedding backend.

### `text_cache_use_listing`

On an AWS `text_embeds` backend, set `text_cache_use_listing` to `true` to index existing objects under the cache prefix before offline preparation. This is useful when the cache is mostly populated. The index streams the listing to a temporary SQLite file in the run output directory. Workers with a shared output directory reuse one index for the store. A direct object lookup checks keys missing from the listing. Keep existing objects under that prefix in place until preparation completes. The default is `false`.

### `text_cache_disable`

- **Only applies to `dataset_type=text_embeds`**
- **Values:** `true` | `false`
- **Description:** Reads existing text embeddings but does not write newly encoded embeddings. Missing entries are encoded during training or validation, so this option implies `text_cache_ondemand`.
- **Note:** The global `--text_cache_disable` option applies to every text cache. Use this backend option when the global option is false and only selected `text_embeds` backends should avoid writes.

### `text_embeds`

Set this on a source dataset to the `id` of its `text_embeds` store. Omitting the field selects the default store. Image, video, audio, caption and conditioning datasets can use this binding when their model encodes text.

### `image_embeds`

- **Only applies to `dataset_type=image`**
- If unset, the VAE outputs will be stored on the image backend. Otherwise, you may set this to the `id` of an `image_embeds` dataset, and the VAE outputs will be stored there instead. Allows associating the image_embed dataset to the image data.

### `conditioning_image_embeds`

- **Applies to `dataset_type=image` and `dataset_type=video`**
- When a model reports `requires_conditioning_image_embeds`, set this to the `id` of a `conditioning_image_embeds` dataset to store cached conditioning image embeddings (for example, CLIP vision features for Wan 2.2 I2V). If unset, SimpleTuner writes the cache to `cache/conditioning_image_embeds/<dataset_id>` by default, guaranteeing it no longer collides with the VAE cache.
- Models that need these embeds must expose an image encoder through their primary pipeline. If the model cannot supply the encoder, preprocessing will fail early instead of silently generating empty files.

#### `cache_dir_conditioning_image_embeds`

- **Optional override for the conditioning image embed cache destination.**
- Set this when you want to pin the cache to a specific filesystem location or have a dedicated remote backend (`dataset_type=conditioning_image_embeds`). When omitted, the cache path described above is used automatically.

#### `conditioning_image_embed_batch_size`

- **Optional override for the batch size used while generating conditioning image embeds.**
- Defaults to the `conditioning_image_embed_batch_size` trainer argument or the VAE batch size when not explicitly provided.

### Audio dataset configuration (`dataset_type=audio`)

Audio backends support a dedicated `audio` block so metadata and bucket math stays duration-aware. Example:

```json
{
  "audio": {
    "max_duration_seconds": 90,
    "channels": 2,
    "bucket_strategy": "duration",
    "duration_interval": 15,
    "truncation_mode": "beginning"
  }
}
```

When every enabled media dataset has `dataset_type: "audio"`, video model families with
`SUPPORTS_FAKE_VIDEO_STREAM` automatically enter audio-only training. LTX-2 uses its native audio-only transformer
branch. MiniMax-H3 keeps one fake spatial video token per latent frame in its packed sequence and masks the video
loss. Standard LoRA training automatically selects the family-defined `AUDIO_LORA_TARGET`; an explicit
`peft_lora_target_modules` list still takes precedence. No video dataset or fake-stream command-line option is needed.

- **`bucket_strategy`** – currently `duration` is the default and truncates clips into evenly spaced buckets so per-GPU sampling respects batch math.
- **`duration_interval`** – bucket rounding in seconds (defaults to **3** when unset). With `15`, a 77 s clip is bucketed at 75 s. This prevents single long clips from starving other ranks and forces truncation to the same interval.
- **`max_duration_seconds`** – clips longer than this are skipped entirely during metadata discovery so exceptionally long tracks don't consume buckets unexpectedly.
- **`truncation_mode`** – determines which portion of the clip is retained when we snap to the bucket interval. Options: `beginning`, `end`, or `random` (default: `beginning`).
- Standard audio settings (channel count, cache directory) map directly to the runtime audio backend created by `simpletuner.helpers.data_backend.factory`. Padding is intentionally avoided—clips are truncated instead of extended to keep behaviour consistent with diffusion trainers like ACE-Step.

#### Audio configuration for S2V training

The `audio` block can be placed on **video** datasets to automatically extract audio from video files. For models
that require S2V (Sound-to-Video) training (e.g. Wan S2V), this block is auto-injected. For models that support
but do not require audio (e.g. LTX-2), you must add an `audio` section explicitly to opt in — without it, only
video is trained and audio loss is masked automatically.

```json
{
  "id": "my-videos",
  "type": "local",
  "dataset_type": "video",
  "instance_data_dir": "datasets/videos",
  "cache_dir_vae": "cache/vae/videos",
  "audio": {
    "auto_split": true,
    "sample_rate": 16000,
    "channels": 1,
    "allow_zero_audio": false
  }
}
```

This automatically creates a `my-videos_audio` dataset and links it via `s2v_datasets`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `audio.auto_split` | bool | true | Auto-generate audio dataset from video files. Defaults to true when an `audio` section is present. For S2V-required models, defaults to true even without an `audio` section. |
| `audio.source_from_video` | bool | false | (Auto-set) Indicates audio is extracted from video |
| `audio.sidecar_match` | `stem` / `relative_path` | `stem` | Match the video filename stem in the audio root or match its path relative to the video root. Applies to standalone sidecar audio. |
| `audio.allow_zero_audio` | bool | false | Generate zero-filled audio for videos without audio streams |
| `audio.audio_only` | bool | false | Compatibility override for audio-only training; all-audio dataset configurations enable it automatically on LTX-2 and MiniMax-H3 |
| `audio.target_resolution` | int | null | Legacy target resolution override; automatic fake streams use the model family's minimal token geometry |
| `audio.sample_rate` | int | 16000 | Target sample rate for audio extraction |
| `audio.channels` | int | 1 | Number of audio channels (1=mono, 2=stereo) |
| `audio.bucket_strategy` | string | "duration" | Bucketing strategy for audio samples |
| `audio.duration_interval` | float | 3.0 | Duration interval for bucket grouping (seconds) |
| `audio.max_duration_seconds` | float | null | Maximum audio duration (longer files skipped) |
| `audio.truncation_mode` | string | "beginning" | How to truncate long audio: "beginning", "end", "random" |

### Audio Captions (Hugging Face)
For Hugging Face audio datasets, you can specify which columns form the caption (prompt) and which column contains the lyrics:
```json
{
  "config": {
      "audio_caption_fields": ["prompt", "tags"],
      "lyrics_column": "lyrics"
  }
}
```
*   `audio_caption_fields`: Joins multiple columns to form the text prompt (used by the text encoder).
*   `lyrics_column`: Specifies the column for lyrics (used by the lyric encoder).

During metadata discovery the loader records `sample_rate`, `num_samples`, `num_channels`, and `duration_seconds` for each file. Bucket reports in the CLI now speak in **samples** rather than **images**, and empty-dataset diagnostics will list the active `bucket_strategy`/`duration_interval` (plus any `max_duration_seconds` limit) so you can tune intervals without diving into logs.

### `type`

- **Values:** `aws` | `local` | `memory` | `csv` | `huggingface` | `webshart`
- **Description:** Determines the storage backend (local, memory, csv or cloud) used for this dataset.

### Memory (tmpfs and RAM disk) backends

`type: "memory"` uses `MemoryDataBackend`, a `LocalDataBackend` subclass backed by Linux tmpfs or a native macOS RAM disk. It is available only for cache-storage entries with `dataset_type: "text_embeds"` or `dataset_type: "image_embeds"`; primary image, video, audio, conditioning, and evaluation datasets cannot use it. SimpleTuner mounts a separate empty filesystem and copies the configured `cache_dir` into it when that source directory exists. Reads and writes during the run use the memory-resident copy, and changes are discarded when it is released; they are not synchronized back to `cache_dir`.

```json
{
  "id": "memory-vae-cache",
  "type": "memory",
  "dataset_type": "image_embeds",
  "cache_dir": "/cache/vae",
  "memory_filesystem_path": "/tmp/simpletuner-memory/vae",
  "memory_filesystem_size": "512G",
  "memory_filesystem_sudo": false
}
```

- `memory_filesystem_path`: Optional empty mount directory. The default is the operating system temporary directory under `simpletuner-memory/<dataset id>`. It and `cache_dir` must not overlap or contain one another.
- `memory_filesystem_size`: Memory filesystem capacity, such as `512G`. It is optional on Linux, where the system tmpfs default applies and percentages such as `80%` are accepted. It is required on macOS and must be a byte size rather than a percentage; SimpleTuner converts it to the 512-byte sector count required by `hdiutil`.
- `memory_filesystem_sudo`: Linux only. When `true`, runs `mount` and `umount` through `sudo -n`. Leave it `false` when running as root, as is common in containers. Passwordless non-interactive sudo must already be configured when enabled. macOS RAM disks use `hdiutil` and `diskutil` without this option.

Memory backends require Linux or macOS and enough RAM or swap for the existing cache plus all embeddings written during training. They are useful for large latent or text-embedding caches on high-memory systems when repeated filesystem reads are the bottleneck. Preloading an existing cache increases startup time; use an empty or absent `cache_dir` when the cache should start empty.

### `conditioning_type`

- **Values:** `controlnet` | `mask` | `reference_strict` | `reference_loose`
- **Description:** Specifies the type of conditioning for a `conditioning` dataset.
  - **controlnet**: ControlNet conditioning inputs for control signal training.
  - **mask**: Binary masks for inpainting training.
  - **reference_strict**: Reference images with strict pixel alignment (for edit models like Qwen Edit).
  - **reference_loose**: Reference images with loose alignment.
- **Flow-DPO note:** `reference_strict` is also used by [Flow-DPO](experimental/FLOW_DPO.md) to provide the rejected/lose image latents for each preferred training sample.

### `source_dataset_id`

- **Only applies to `dataset_type=conditioning`** with `conditioning_type` of `reference_strict`, `reference_loose`, or `mask`
- **Description:** Links a conditioning dataset to its source image/video dataset for pixel alignment. When set, SimpleTuner duplicates metadata from the source dataset to ensure conditioning images align with their targets.
- **Note:** Required for strict alignment modes; optional for loose alignment.

### `conditioning_data`

- **Values:** `id` value of conditioning dataset or an array of `id` values
- **Description:** As described in [the ControlNet guide](CONTROLNET.md), an `image` dataset can be paired to its ControlNet or image mask data via this option.
- **Note:** If you have multiple conditioning datasets, you can specify them as an array of `id` values. When training Flux Kontext, this allows switching between conditions randomly or stitching inputs together to train in more advanced multi-image compositing tasks.
- **Flow-DPO:** Pair a `reference_strict` conditioning dataset here when using [`--distillation_method=flow_dpo`](experimental/FLOW_DPO.md).

### `data_transforms`

- **Values:** a transform object or an array of transform objects
- **Description:** Expands a source dataset into one or more generated training datasets before normal dataloader setup begins. Generated datasets are treated as regular primary datasets unless the transform explicitly asks to clone metadata.
- **Audio identity transfer:** `{"task": "identity_transfer", "method": "rvc"}` is available for `dataset_type: "audio"` backends. It prepares a generated audio split for voice identity transfer and uses the output directory for cached voice artifacts and generated files. See [Voice Cloning Data Transforms](experimental/VOICE_CLONING.md).
- **Identity data:** Put the music to be converted in the audio backend's `instance_data_dir`, put the target voice examples in `model.identity_data_dir`, and put the generated split path in `target.instance_data_dir`.
- **Stem debugging:** Set `model.identity_stem_debug_dir` to preserve the separated identity `vocals.wav` and `no_vocals.wav` previews used by RVC training. This is useful when outputs sound like instruments were learned as part of the voice.
- **Status:** The experimental implementation includes cache manifest checks, Hub artifact reuse/push through the `huggingface-hub-rvc` artifact layout, DDP-aware startup sharding, local RVC logs, and a compact SimpleTuner voice-transfer trainer/converter. Full-song remix mode uses Demucs for vocal separation; vocal-stem mode does not need separation.

### `instance_data_dir` / `aws_data_prefix`

- **Local:** Path to the data on the filesystem.
- **AWS:** S3 prefix for the data in the bucket. Set `aws_data_prefix` to a string for one prefix, or to a list of strings to scan multiple prefixes in the same bucket.

### `caption_strategy`

- **textfile** requires your image.png be next to an image.txt that contains one or more captions, separated by newlines. These image+text pairs **must be in the same directory**.
- **instanceprompt** requires a value for `instance_prompt` also be provided, and will use **only** this value for the caption of every image in the set.
- **filename** will use a converted and cleaned-up version of the filename as its caption, eg. after swapping underscores for spaces.
- **parquet** will pull captions from the parquet table that contains the rest of the image metadata. use the `parquet` field to configure this. See [Parquet caption strategy](#parquet-caption-strategy-json-lines-datasets).
- **webshart** pulls captions from Webshart shard metadata and requires `type: "webshart"` with `metadata_backend: "webshart"`.

Both `textfile` and `parquet` support multi-captions:
- textfiles are split by newlines. Each new line will be its own separate caption.
- parquet tables can have an iterable type in the field.

**Structured JSON captions.** If the entire caption is a JSON object with a string field named `high_level_description`, SimpleTuner fits it to the input limit of supported T5 XXL, UMT5, Qwen, Gemma and Mistral encoders. The limit includes special tokens and any prompt template. Captions that fit keep their original formatting. For longer captions, SimpleTuner removes whitespace, then drops metadata, style details and whole scene elements as needed. It shortens the description only as a last step. If even the empty description and its JSON wrapper cannot fit, encoding raises an error. CLIP inputs keep their usual handling, including on models that also use T5 or Qwen.

### `disable_multiline_split`

- When set to `true`, prevents caption text files from being split by newlines into multiple caption variants.
- Useful when your captions contain intentional line breaks that should be preserved as a single caption.
- Default: `false` (captions are split by newlines)

### `caption_shuffle`

Generates deterministic shuffled variants of tag-based captions for data augmentation. This helps the model learn that tag order doesn't matter and reduces overfitting to specific tag sequences.

**Configuration:**

```json
{
  "caption_shuffle": {
    "enable": true,
    "count": 3,
    "seed": 42,
    "split_on": "comma",
    "position_start": 1,
    "include_original": true
  }
}
```

**Parameters:**

- `enable` (bool): Whether to enable caption shuffling. Default: `false`
- `count` (int): Number of shuffled variants to generate per caption. Default: `1`
- `seed` (int): Seed for deterministic shuffling. If not specified, uses the global `--seed` value.
- `split_on` (string): Delimiter for splitting captions into tags. Options: `comma`, `space`, `period`. Default: `comma`
- `position_start` (int): Keep the first N tags in their original position (useful for keeping subject/style tags first). Default: `0`
- `include_original` (bool): Whether to include the unshuffled original caption alongside shuffled variants. Default: `true`

**Example:**

With `split_on: "comma"`, `position_start: 1`, `count: 2`:

- Original: `"dog, running, park, sunny day"`
- Result: `["dog, running, park, sunny day", "dog, park, sunny day, running", "dog, sunny day, running, park"]`

The first tag "dog" stays fixed while the remaining tags are shuffled.

**Notes:**

- Shuffling is applied during text embed pre-caching, so all variants are computed once upfront.
- During training, one variant is randomly selected per sample.
- If a caption has fewer tags than `position_start + 2`, shuffling is skipped (nothing meaningful to shuffle).
- When `include_original: false` but shuffling isn't possible, the original is included anyway with a warning.

### `metadata_backend`

- **Values:** `discovery` | `parquet` | `huggingface` | `webshart`
- **Description:** Controls how SimpleTuner discovers image dimensions and other metadata during dataset preparation.
  - **discovery** (default): Scans actual image files to read dimensions. Works with any storage backend but can be slow for large datasets.
  - **parquet**: Reads dimensions from `width_column` and `height_column` in a parquet/JSONL file, skipping file access. See [Parquet caption strategy](#parquet-caption-strategy-json-lines-datasets).
  - **huggingface**: Uses metadata from Hugging Face datasets. See [Hugging Face Datasets Support](#hugging-face-datasets-support).
  - **webshart**: Uses Webshart shard metadata, including logical-sample aspect buckets and captions, without scanning image bytes.
- **Note:** When using `parquet`, you must also configure the `parquet` block with `width_column` and `height_column`. This dramatically speeds up startup for large datasets.

### `metadata_update_interval`

- **Values:** Integer (seconds)
- **Description:** How often (in seconds) to refresh dataset metadata during training. Useful for datasets that may change during a long training run.
- **Default:** Falls back to the trainer's `--metadata_update_interval` argument.

### Cropping Options

Both source pixel options default to `false` and require TrainingSample 0.5 or newer. Rebuild existing discovery metadata when changing either option. In the dataset viewer, open an image and select **Inspect pixels** to check its original grid, solid color and near-white or near-black fractions.

- `align_pixel_grid` keeps whole cells at native resolution before pixel training or VAE encoding. Supply `pixel_size` in sample metadata or use images with repeated, exact color boundaries on both axes. Use center or random crops with target dimensions divisible by the cell size. Resizing, ambiguous grids and partial cells cannot be aligned. References must share the source canvas.
- `exclude_uniform_images` skips exact single-color RGB targets without deleting files. Discovery checks decoded pixels. Webshart requires an explicit `sampling_policy` and replaces rejected rows during batch loading on the same rank. A batch can repeat eligible samples. Existing white and black fraction limits are separate.
- For HDiT+ with pixel-size conditioning, set `pixel_size` to a positive integer on an image dataset. Sample labels take priority. Use `1` for ordinary images to allow normal resizing with no within-cell penalty. Larger values specify the width of a square cell in source pixels and require native crops. Omit the setting to detect the grid on unlabelled images.
- `crop`: Enables or disables image cropping.
- `crop_style`: Selects the cropping style (`random`, `center`, `corner`, `face`).
- `crop_aspect`: Chooses the cropping aspect (`closest`, `random`, `square` or `preserve`).
- `crop_aspect_buckets`: When `crop_aspect` is set to `closest` or `random`, a bucket from this list will be selected. By default, all buckets are available (allowing unlimited upscaling). Only `random` selection from a list of floating-point ratios uses `max_upscale_threshold` to filter candidates.

### `resolution`

Use a single number or numeric string to keep the original dataset ID. To train the same source at several sizes, set `resolution` to a non-empty list. In the WebUI, enter comma-separated values such as `768, 1024`. All sizes use the same `resolution_type`, for example `[0.5, 1.0]` for `area`.

```json
{
  "id": "photos",
  "type": "local",
  "instance_data_dir": "data/photos",
  "resolution_type": "pixel_area",
  "resolution": [768, 1024, 768],
  "cache_dir_vae": "cache/vae/photos"
}
```

This creates `photos-768` and `photos-1024` in order, with the same settings and separate VAE directories `cache/vae/photos/768` and `cache/vae/photos/1024`. Equal values count once. Even in a one-item list the ID gets a suffix. To choose where the size appears, use a path such as `cache/vae/{resolution}/photos`. Keep `text_embeds` and `image_embeds` shared. For paired conditioning data, give both entries the same list and reference the original conditioning ID.

In this example, a custom `cache_file_suffix` of `buckets` becomes `buckets-768` and `buckets-1024`. Use `{resolution}` to control where the size appears in the suffix. For S3, set `cache_dir_vae` to a prefix relative to the bucket. If `aws_data_prefix` lists several source prefixes, the first holds the bucket indices and metadata. VAE keys keep each source prefix so files with the same name stay separate.

- **resolution_type=area:** The final image size is determined by megapixel count - a value of 1.05 here will correspond to aspect buckets around 1024^2 (1024x1024) total pixel area, ~1_050_000 pixels.
- **resolution_type=pixel_area:** Like `area`, the final image size is by its area, but measures in pixels rather than megapixels. A value of 1024 here will generate aspect buckets around 1024^2 (1024x1024) total pixel area, ~1_050_000 pixels.
- **resolution_type=pixel:** The final image size will be determined by the smaller edge being this value.

> **NOTE**: Whether images are upscaled, downscaled, or cropped, rely on the values of `minimum_image_size`, `maximum_target_size`, `target_downsample_size`, `crop`, and `crop_aspect`.

### `minimum_image_size`

- Any images whose size ends up falling underneath this value will be **excluded** from training.
- When `resolution` is measured in megapixels (`resolution_type=area`), this should be in megapixels too (eg. `1.05` megapixels to exclude images under 1024x1024 **area**)
- When `resolution` is measured in pixels, you should use the same unit here (eg. `1024` to exclude images under 1024px **shorter edge length**)
- **Recommendation**: Keep `minimum_image_size` equal to `resolution` unless you want to risk training on poorly-upsized images.

### `minimum_aspect_ratio`

- **Description:** The minimum aspect ratio of the image. If the image's aspect ratio is less than this value, it will be excluded from training.
- **Note**: If the number of images qualifying for exclusion is excessive, this might waste time at startup as the trainer will try to scan them and bucket if they are missing from the bucket lists.

> **Note**: Once the aspect and metadata lists are built for your dataset, using `skip_file_discovery="vae aspect metadata"` will prevent the trainer from scanning the dataset on startup, saving a lot of time.

### `maximum_aspect_ratio`

- **Description:** The maximum aspect ratio of the image. If the image's aspect ratio is greater than this value, it will be excluded from training.
- **Note**: If the number of images qualifying for exclusion is excessive, this might waste time at startup as the trainer will try to scan them and bucket if they are missing from the bucket lists.

> **Note**: Once the aspect and metadata lists are built for your dataset, using `skip_file_discovery="vae aspect metadata"` will prevent the trainer from scanning the dataset on startup, saving a lot of time.

### `conditioning`

- **Values:** Array of conditioning configuration objects
- **Description:** Automatically generates conditioning datasets from your source images. Each conditioning type creates a separate dataset that can be used for ControlNet training or other conditioning tasks.
- **Note:** When specified, SimpleTuner will automatically create conditioning datasets with IDs like `{source_id}_conditioning_{type}`

Each conditioning object can contain:
- `type`: The type of conditioning to generate (required)
- `params`: Type-specific parameters (optional)
- `captions`: Caption strategy for the generated dataset (optional)
  - Can be `false` (no captions)
  - A single string (used as instance prompt for all images)
  - An array of strings (randomly selected for each image)
  - If omitted, captions from the source dataset are used

#### Available Conditioning Types

##### `superresolution`
Generates low-quality versions of images for super-resolution training:
```json
{
  "type": "superresolution",
  "blur_radius": 2.5,
  "blur_type": "gaussian",
  "add_noise": true,
  "noise_level": 0.03,
  "jpeg_quality": 85,
  "downscale_factor": 2
}
```

##### `sdr` / `logc3_sdr`
Generates SDR/reference conditioning images for paired conditioning datasets. The default `rec709` transform normalizes and clamps already-SDR Rec.709 inputs, matching the LTX-2 HDR IC-LoRA reference-conditioning path:
```json
{
  "type": "sdr",
  "conditioning_type": "reference_strict",
  "transform": "rec709",
  "input_scale": 1.0,
  "exposure": 0.0,
  "captions": false
}
```
Use `transform: "srgb"` when your decoded source values are linear and you want a display SDR proxy. Use `transform: "logc3"` (or the `logc3_sdr` alias) only when you intentionally want LogC3-encoded samples. `input_scale` is applied before exposure and is useful when decoded values need normalization. This generator currently operates on image samples that the SimpleTuner image backend can decode.

##### `jpeg_artifacts`
Creates JPEG compression artifacts for artifact removal training:
```json
{
  "type": "jpeg_artifacts",
  "quality_mode": "range",
  "quality_range": [10, 30],
  "compression_rounds": 1,
  "enhance_blocks": false
}
```

##### `depth` / `depth_midas`
Generates depth maps using DPT models:
```json
{
  "type": "depth_midas",
  "model_type": "DPT"
}
```
**Note:** Depth generation requires GPU and runs in the main process, which may be slower than CPU-based generators.

##### `random_masks` / `inpainting`
Creates random masks for inpainting training:
```json
{
  "type": "random_masks",
  "mask_types": ["rectangle", "circle", "brush", "irregular"],
  "min_coverage": 0.1,
  "max_coverage": 0.5,
  "output_mode": "mask"
}
```

##### `canny` / `edges`
Generates Canny edge detection maps:
```json
{
  "type": "canny",
  "low_threshold": 100,
  "high_threshold": 200
}
```

See [the ControlNet guide](CONTROLNET.md) for more details on how to use these conditioning datasets.

#### Examples

##### Video dataset

A video dataset should be a folder of (eg. mp4) video files and the usual methods of storing captions.

```json
[
  {
    "id": "disney-black-and-white",
    "type": "local",
    "dataset_type": "video",
    "crop": false,
    "resolution": 480,
    "minimum_image_size": 480,
    "maximum_image_size": 480,
    "target_downsample_size": 480,
    "resolution_type": "pixel_area",
    "cache_dir_vae": "cache/vae/ltxvideo/disney-black-and-white",
    "instance_data_dir": "datasets/disney-black-and-white",
    "disabled": false,
    "caption_strategy": "textfile",
    "metadata_backend": "discovery",
    "repeats": 0,
    "video": {
        "num_frames": 125,
        "min_frames": 125
    }
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/ltxvideo",
    "disabled": false,
    "write_batch_size": 128
  }
]
```

- In the `video` subsection, we have the following keys we can set:
  - `num_frames` (optional, int) is how many frames of data we'll train on.
    - At 25 fps, 125 frames is 5 seconds of video, standard output. This should be your target.
  - `min_frames` (optional, int) determines the minimum length of a video that will be considered for training.
    - This should be at least equal to `num_frames`. Not setting it ensures it'll be equal.
  - `max_frames` (optional, int) determines the maximum length of a video that will be considered for training.
  - `is_i2v` (optional, bool) determines whether i2v training will be done on a dataset.
    - This is set to True by default for LTX. You can disable it, however.
  - `bucket_strategy` (optional, string) determines how videos are grouped into buckets:
    - `aspect_ratio` (default): Bucket by spatial aspect ratio only (e.g., `1.78`, `0.75`). Same behavior as image datasets.
    - `resolution_frames`: Bucket by resolution and frame count in `WxH@F` format (e.g., `1920x1080@125`). Useful for training on datasets with varying resolutions and durations.
  - `frame_interval` (optional, int) when using `bucket_strategy: "resolution_frames"`, frame counts are rounded down to the nearest multiple of this value. Set this to your model's required frame count factor (some models require `num_frames - 1` to be divisible by a certain value).

**Automatic Frame Count Adjustment:** SimpleTuner automatically adjusts video frame counts to satisfy model-specific constraints. For example, LTX-2 requires frame counts that satisfy `frames % 8 == 1` (e.g., 49, 57, 65, 73, 81, etc.). If your videos have different frame counts (e.g., 119 frames), they are automatically trimmed down to the nearest valid frame count (e.g., 113 frames). Videos that become shorter than `min_frames` after adjustment are skipped with a warning message. This automatic adjustment prevents training errors and requires no configuration on your part.

**Note:** When using `bucket_strategy: "resolution_frames"` with `num_frames` set, you'll get a single frame bucket and videos shorter than `num_frames` will be discarded. Unset `num_frames` if you want multiple frame buckets with fewer discards.

Example using `resolution_frames` bucketing for mixed-resolution video datasets:

```json
{
  "id": "mixed-resolution-videos",
  "type": "local",
  "dataset_type": "video",
  "resolution": 720,
  "resolution_type": "pixel_area",
  "instance_data_dir": "datasets/videos",
  "video": {
      "bucket_strategy": "resolution_frames",
      "frame_interval": 25,
      "min_frames": 25,
      "max_frames": 250
  }
}
```

This configuration will create buckets like `1280x720@100`, `1920x1080@125`, `640x480@75`, etc. Videos are grouped by their training resolution and frame count (rounded to nearest 25 frames).


##### Configuration
```json
{
    "minimum_image_size": 1024,
    "resolution": 1024,
    "resolution_type": "pixel"
}
```
##### Outcome
- Any images with a shorter edge less than **1024px** will be completely excluded from training.
- Images like `768x1024` or `1280x768` would be excluded, but `1760x1024` and `1024x1024` would not.
- No image will be upsampled, because `minimum_image_size` is equal to `resolution`

##### Configuration
```json
{
    "minimum_image_size": 1024,
    "resolution": 1024,
    "resolution_type": "pixel_area"
}
```
##### Outcome
- The image's total area (width * height) being less than the minimum area (1024 * 1024) will result in it being excluded from training.
- Images like `1280x960` would **not** be excluded because `(1280 * 960)` is greater than `(1024 * 1024)`
- No image will be upsampled, because `minimum_image_size` is equal to `resolution`

##### Configuration
```json
{
    "minimum_image_size": 0,
    "resolution": 1024,
    "resolution_type": "pixel",
    "crop": false
}
```

You can also leave `minimum_image_size` unset.

##### Outcome
- Images will be resized so their shorter edge is 1024px while maintaining their aspect ratio
- No images will be excluded based on size
- Small images will be upscaled using naive `PIL.resize` methods that do not look good
  - Upscaling is recommended to avoid unless done by hand using an upscaler of your choice before beginning training

### `maximum_image_size` and `target_downsample_size`

Images are not resized before cropping **unless** `maximum_image_size` and `target_downsample_size` are both set. In other words, a `4096x4096` image will be directly cropped to a `1024x1024` target, which may be undesirable.

- `maximum_image_size` specifies the threshold at which the resizing will begin. It will downsample images before cropping if they are larger than this.
- `target_downsample_size` specifies how large the image will be after resample and before it is cropped.

#### Examples

##### Configuration
```json
{
    "resolution_type": "pixel_area",
    "resolution": 1024,
    "maximum_image_size": 1536,
    "target_downsample_size": 1280,
    "crop": true,
    "crop_aspect": "square"
}
```

##### Outcome
- Any images with a pixel area greater than `(1536 * 1536)` will be resized so that its pixel area is roughly `(1280 * 1280)` while maintaining its original aspect ratio
- Final image size will be random-cropped to a pixel area of `(1024 * 1024)`
- Useful for training on eg. 20 megapixel datasets that need to be resized substantially before cropping to avoid massive loss of scene context in the image (like cropping a picture of a person to just a tile wall or a blurry section of the background)

### `max_upscale_threshold`

When `crop` is enabled and `crop_aspect` is `random` with a list of floating-point ratios, SimpleTuner filters the candidate buckets. It keeps a bucket if both target dimensions are at most the corresponding original dimensions multiplied by `1 + max_upscale_threshold`. Use `0.2` to allow up to 20% growth on each axis. The default, `null`, leaves every candidate available.

Weighted random buckets, `closest` and other crop modes skip this filter. When valid crop metadata is available, SimpleTuner reuses it. If the filter removes every candidate, SimpleTuner uses a square crop, which can still exceed the threshold.

#### Examples

##### Configuration
```json
{
    "resolution": 1024,
    "resolution_type": "pixel",
    "crop": true,
    "crop_aspect": "random",
    "crop_aspect_buckets": [1.0, 0.5, 2.0],
    "max_upscale_threshold": null
}
```

##### Outcome
- All three configured buckets are available. If the square bucket is selected, a 256×256 image scales to 1024×1024.

##### Configuration
```json
{
    "resolution": 1024,
    "resolution_type": "pixel",
    "crop": true,
    "crop_aspect": "random",
    "crop_aspect_buckets": [1.0, 0.5, 2.0],
    "max_upscale_threshold": 0.2
}
```

##### Outcome
- For an 850×850 image, each target edge can be at most 1020 pixels. All three buckets require a height of 1024, so SimpleTuner uses the square fallback at 1024×1024.
- For an 854×854 image, each target edge can be at most 1024.8 pixels. The `1.0` (1024×1024) and `0.5` (512×1024) buckets pass. The `2.0` bucket (2048×1024) exceeds the width limit.

---

### `prepend_instance_prompt`

- When enabled, all captions will include the `instance_prompt` value at the beginning.

### `only_instance_prompt`

- In addition to `prepend_instance_prompt`, replaces all captions in the dataset with a single phrase or trigger word.

### `timestep_sampling_offset`

- Shifts this dataset's flow-matching timestep sampling toward higher or lower noise levels. Applies to the default logit-normal (sigmoid) schedule.
- A **negative** value biases sampling toward lower-noise timesteps, focusing training on fine detail (e.g. close-up or texture-heavy data). A **positive** value biases toward higher-noise timesteps, focusing on overall structure (e.g. full-body or composition-heavy data).
- The value is added to the pre-sigmoid normal sample; useful magnitudes are typically around `-1.0` to `1.0`. Defaults to `0.0` (no bias, identical to stock behaviour).
- Because each batch is drawn from a single dataset, group images by semantic granularity into separate datasets and set a per-dataset `timestep_sampling_offset` on each.

### `repeats`

- Specifies the number of times all samples in the dataset are seen during an epoch. Useful for giving more impact to smaller datasets or maximizing the usage of VAE cache objects.
- If you have a dataset of 1000 images vs one with 100 images, you would likely want to give the lesser dataset a repeats of `9` **or greater** to bring it to 1000 total images sampled.

> ℹ️ This value behaves differently to the same option in Kohya's scripts, where a value of 1 means no repeats. **For SimpleTuner, a value of 0 means no repeats**. Subtract one from your Kohya config value to obtain the equivalent for SimpleTuner, hence a value of **9** resulting from the calculation `(dataset_length + repeats * dataset_length)` .

#### Multi-GPU Training and Dataset Sizing

When training with multiple GPUs, your dataset must be large enough to accommodate the **effective batch size**, calculated as:

```
effective_batch_size = dataset train_batch_size × num_gpus × gradient_accumulation_steps
```

This is a per-dataset bucket-sizing requirement. It does not mean every configured dataset is selected in an accumulation window, and it does not describe the exact sample count of a mixed-size optimizer update.

For example, with 4 GPUs, dataset `train_batch_size=4`, and `gradient_accumulation_steps=1`, you need at least **16 samples** (after applying repeats) in each aspect bucket.

**Important:** SimpleTuner will raise an error if your dataset configuration produces zero usable batches. The error message will show:
- Current configuration values (batch size, GPU count, repeats)
- Which aspect buckets have insufficient samples
- Exact minimum repeats required for each bucket
- Suggested solutions

##### Automatic Dataset Oversubscription

To automatically adjust `repeats` when your dataset is smaller than the effective batch size, use the `--allow_dataset_oversubscription` flag (documented in [OPTIONS.md](OPTIONS.md#--allow_dataset_oversubscription)).

When enabled, SimpleTuner will:
- Calculate the minimum repeats needed for each undersized aspect bucket
- Pad only those buckets to meet the effective batch size
- Log a warning showing the adjustment
- **Respect manually-set repeats values** - if you explicitly configure `repeats` in your dataset config, the automatic adjustment will be skipped

This is particularly useful when:
- Training small datasets (< 100 images)
- Using high GPU counts with small datasets
- Experimenting with different batch sizes without reconfiguring datasets

**Example scenario:**
- Dataset: 25 images
- Configuration: 8 GPUs, `train_batch_size=4`, `gradient_accumulation_steps=1`
- Effective batch size: 32 samples needed
- Without oversubscription: Error raised
- With `--allow_dataset_oversubscription`: Repeats automatically set to 1 (25 × 2 = 50 samples)

### `max_num_samples`

- **Description:** Limits the dataset to a maximum number of samples. When set, a deterministic random subset of the specified size is selected from the full dataset.
- **Use case:** Useful for large regularization datasets where you want to use only a portion of the data to avoid overpowering smaller training sets.
- **Deterministic selection:** The random selection uses the dataset `id` as a seed, ensuring the same subset is selected across training sessions for reproducibility.
- **Default:** `null` (no limit, all samples are used)

#### Example
```json
{
  "id": "regularization-data",
  "max_num_samples": 1000
}
```

This will deterministically select 1000 samples from the dataset, with the same selection used every time training is run.

### `start_epoch` / `start_step`

- Schedule when a dataset begins sampling.
- `start_epoch` (default: `1`) gates by epoch number; `start_step` (default: `0`) gates by optimizer step (after gradient accumulation). Both conditions must be satisfied before samples are drawn.
- At least one dataset must have `start_epoch<=1` **and** `start_step<=1`; otherwise training will error because no data is available at startup.
- Datasets that never meet their start condition (for example, `start_epoch` beyond `--num_train_epochs`) will be skipped and noted in the model card.
- Progress-bar step estimates are approximate when scheduled datasets activate mid-run because epoch length can increase once new data comes online.

### `end_epoch` / `end_step`

- Schedule when a dataset **stops** sampling (complementing `start_epoch`/`start_step`).
- `end_epoch` (default: `null` = no limit) stops sampling after this epoch; `end_step` (default: `null` = no limit) stops sampling after this optimizer step.
- Either condition ending will stop the dataset; they work independently.
- Useful for **curriculum learning** workflows where you want to:
  - Train on lower-resolution data early, then switch to higher-resolution data.
  - Phase out regularisation data after a certain point.
  - Create multi-stage training within a single config file.

**Example: Curriculum Learning**
```json
[
  {
    "id": "lowres-512",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/512",
    "end_step": 300
  },
  {
    "id": "highres-1024",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/1024",
    "start_step": 301
  }
]
```

In this example, the 512px dataset is used for steps 1-300, then the 1024px dataset takes over from step 301 onward.

### `is_regularisation_data`

- Also may be spelt `is_regularization_data`
- Enables parent-teacher training so that the prediction target prefers the frozen base model's result for a given dataset.
  - Most diffusion families currently require LyCORIS adapters.

### `delete_unwanted_images`

- **Values:** `true` | `false`
- **Description:** When enabled, images that fail size or aspect ratio filters (e.g., below `minimum_image_size` or outside `minimum_aspect_ratio`/`maximum_aspect_ratio`) are permanently deleted from the dataset directory.
- **Warning:** This is destructive and cannot be undone. Use with caution.
- **Default:** Falls back to the trainer's `--delete_unwanted_images` argument (default: `false`).

### `delete_problematic_images`

- **Values:** `true` | `false`
- **Description:** When enabled, images that fail during VAE encoding (corrupted files, unsupported formats, etc.) are permanently deleted from the dataset directory.
- **Warning:** This is destructive and cannot be undone. Use with caution.
- **Default:** Falls back to the trainer's `--delete_problematic_images` argument (default: `false`).

Native Webshart keeps source shards intact. In streaming Parquet training, the sampler records unreadable rows in the metadata cache for that shard revision and fills their slots from the same aspect bucket. If needed, it repeats a readable row to keep each rank’s batch full. All ranks skip a bucket with no readable rows. Indexed datasets record exclusions during preparation.

### `delete_nsfw_images`

- **Values:** `true` | `false`
- **Description:** When `--enable_nsfw_check` is enabled, samples rejected by the NSFW classifier are deleted from this backend if the backend supports deletion.
- **Warning:** This is destructive and cannot be undone. Hugging Face datasets are read-only and will only be removed from metadata for the current run.
- **Default:** Falls back to the trainer's `--delete_nsfw_images` argument (default: `false`).

<a id="nsfw-classifier-checks-during-vae-caching"></a>

### NSFW classifier checks during VAE caching

SimpleTuner can scan training samples with Hugging Face Transformers image classifiers during VAE cache preprocessing by setting `--enable_nsfw_check=true`. The scan happens after bucket discovery and before VAE encoding, so rejected samples are removed from the current metadata buckets before latents are written.

For privacy, responsibility, and legal-context notes, see [NSFW.md](NSFW.md).

The scan only applies to uncached samples that the VAE cache is about to process. Existing VAE cache entries are trusted, and `skip_file_discovery=vae` bypasses NSFW enforcement because the trainer is assuming the dataset has already been prepared under the user's own policy. Evaluation datasets are not scanned.

Classifier configuration:
- `--nsfw_check_models` accepts a CSV list of standard Hugging Face Transformers image-classification models. Attach per-model thresholds with `model/repo:threshold=0.5`.
- The default is `Falconsai/nsfw_image_detection:threshold=0.5,AdamCodd/vit-base-nsfw-detector:threshold=0.5`.
- `trust_remote_code` is not enabled, and classifiers that require `timm` or custom model code are not supported.
- `--nsfw_check_min_votes` controls how many configured models must return an NSFW verdict for a frame to be rejected.

Scope controls:
- `--nsfw_check_backend_types` accepts backend `type` values such as `all`, `local`, `huggingface`, `csv`, or `aws`.
- `--nsfw_check_sample_types` accepts dataset `dataset_type` values. The default is `image,conditioning`; add `video` to scan video datasets.
- `--delete_nsfw_images=true` deletes rejected samples from mutable backends. When disabled, rejected samples are only removed from metadata for the current run.

Video and multi-frame samples:
- `--nsfw_check_video_frame_count` controls how many frames are checked.
- `--nsfw_check_video_frame_selection` may be `uniform`, `first`, or `middle`.
- `--nsfw_check_video_min_flagged_frames` controls how many checked frames must be rejected before the whole sample is rejected.

Each VAE cache process writes a report named `nsfw_classifier_report_rank*.json` in the VAE cache directory when samples are scanned. Reports include model thresholds, aggregate classifier verdict counts, rejected sample paths, and deletion counts.

Per-backend deletion can be enabled in `multidatabackend.json`:

```json
{
  "id": "train",
  "type": "local",
  "dataset_type": "image",
  "instance_data_dir": "/data/training/images",
  "delete_nsfw_images": true
}
```

### Viewing Filtering Statistics

When SimpleTuner processes your dataset, it tracks how many files were filtered out and why. These statistics are stored in the dataset's cache file (`aspect_ratio_bucket_indices_*.json`) and can be viewed in the WebUI.

For Discovery and Parquet visual datasets, the bucket index also identifies the published transform recipe. Each recipe directory under `aspect_ratio_bucket_metadata_<id>.transforms/` holds the measured metadata JSON and a SQLite store for the aspect ratios, sizes, and crop coordinates used by those buckets. On S3, the files are uploaded before the index is updated so other ranks open the same recipe.

An existing JSON cache with complete geometry migrates with its original crops. An incomplete cache is bucketed again. Forced scans and epoch recropping publish new recipes and retain earlier snapshots. Crop edits in the file-backed dataset viewer update the published transform store.

**Statistics tracked:**
- **total_processed**: Number of files that were processed
- **too_small**: Files filtered because they were below `minimum_image_size`
- **too_long**: Files filtered for exceeding duration limits (audio/video)
- **metadata_missing**: Files skipped due to missing metadata
- **not_found**: Files that couldn't be located
- **already_exists**: Files already in the cache (not reprocessed)
- **nsfw**: Files rejected by the NSFW classifier during VAE cache preprocessing
- **other**: Files filtered for other reasons

**Viewing in the WebUI:**

When browsing datasets in the WebUI file browser, selecting a directory with an existing dataset will display filtering statistics if available. This helps diagnose why your dataset may have fewer usable samples than expected.

**Troubleshooting filtered files:**

If many files are being filtered as `too_small`:
1. Check your `minimum_image_size` setting - it should match your `resolution` and `resolution_type`
2. For `resolution_type=pixel`, `minimum_image_size` is the minimum shorter edge length
3. For `resolution_type=area` or `pixel_area`, `minimum_image_size` is the minimum total area

See the [Troubleshooting](#troubleshooting-filtered-datasets) section below for more details.

### `slider_strength`

- **Values:** Any float value (positive, negative, or zero)
- **Description:** Marks a dataset for slider LoRA training, which learns contrastive "opposites" to create controllable concept adapters.
  - **Positive values** (e.g., `0.5`): "More of the concept" — brighter eyes, stronger smile, etc.
  - **Negative values** (e.g., `-0.5`): "Less of the concept" — dimmer eyes, neutral expression, etc.
  - **Zero or omitted**: Neutral examples that don't push the concept in either direction.
- **Note:** When datasets have `slider_strength` values, SimpleTuner rotates batches in a fixed cycle: positive → negative → neutral. Within each group, standard backend probabilities still apply.
- **See also:** [SLIDER_LORA.md](SLIDER_LORA.md) for a complete guide on setting up slider LoRA training.

### `vae_cache_clear_each_epoch`

- Enable this option to rebuild the VAE cache at the start of each subsequent training epoch. With `crop: true` and `crop_style: random`, mutable datasets also refresh their random crops.
- With this option disabled, training reuses the same crops and cached latents across epochs, including when random cropping is configured. Dataset repeats reuse cached latents within the same epoch in either mode.
- Native Webshart Parquet image datasets with fixed target shapes and no paired conditioning inputs reuse the prepared view. The provider chooses new crop offsets as rows are read and encodes the corresponding VAE latents on demand. Epoch rollover deletes the previous epoch’s latents from this run’s cache.
- When a mutable source recrops, conditioning datasets that copy its metadata inherit the new crop coordinates. Their cached latents are refreshed to match.

### `vae_cache_ondemand`

- **Values:** `true` | `false`
- **Description:** When enabled on a dataset, missing VAE latents are encoded during training and written to that dataset's VAE cache instead of being precomputed at startup.
- **Note:** The global `--vae_cache_ondemand` option still applies to every dataset. Use this dataset option when the global option is false and only selected datasets should encode VAE latents on demand.

### `disable_validation`

Set `disable_validation: true` to exclude this dataset as a source of validation samples while continuing to use it for training.

### `compress_cache`

Use `compress_cache: true` to compress this dataset's disk cache, or `false` to disable compression for it. Omit the key to inherit `--compress_disk_cache`.

### `vae_cache_disable`

- **Values:** `true` | `false`
- **Description:** When enabled on a dataset, that dataset encodes VAE latents on demand and does not write newly generated latents to disk. This is useful for large datasets where disk space is a concern or writing is impractical.
- **Note:** The global `--vae_cache_disable` option still applies to every dataset. Use this dataset option to disable VAE cache writes only for selected datasets when the global option is false. The removed `disable_vae_cache` spelling is rejected; use `vae_cache_disable`.

### Choosing a VAE cache strategy

`vae_cache_ondemand` trades startup time for work during training; it is not a VRAM optimization. Choose the strategy per dataset based on expected cache reuse and whether the VAE can remain available during training:

1. **Extremely large, reusable dataset:** Set `vae_cache_ondemand=true` when a complete precache pass would delay training for too long. Training begins without waiting for every image, and each missing latent is written to the cache so later visits can reuse it.
2. **Very high-resolution dataset:** Leave `vae_cache_ondemand=false` (and keep the global option false) when VAE encoding could OOM with the training model loaded. The default startup precache allows the VAE to be unloaded before training. Neither on-demand mode nor `vae_cache_disable` solves this memory constraint because both require VAE encoding during training. VAE tiling or slicing may reduce peak memory during the startup precache.
3. **Web-scale dataset with little expected reuse:** Set `vae_cache_disable=true` when the dataset contains millions or billions of images and the planned run is unlikely to approach one epoch. This still encodes sampled images on demand, but avoids cache writes and storage growth when most latents would never be read again. It has the same training-time VAE memory requirement as on-demand caching.

### `skip_file_discovery`

- You probably don't want to ever set this - it is useful only for very large datasets.
- This parameter accepts a comma or space separated list of values, eg. `vae metadata aspect text` to skip file discovery for one or more stages of the loader configuration.
- This is equivalent to the commandline option `--skip_file_discovery`
- This is helpful if you have datasets you don't need the trainer to scan on every startup, eg. their latents/embeds are already cached fully. This allows quicker startup and resumption of training.

### `preserve_data_backend_cache`

- You probably don't want to ever set this - it is useful only for very large AWS datasets.
- Like `skip_file_discovery`, this option can be set to prevent unnecessary, lengthy and costly filesystem scans at startup.
- It takes a boolean value, and if set to be `true`, the generated filesystem list cache file will not be removed at launch.
- This is helpful for very large and slow storage systems such as S3 or local SMR spinning hard drives that have extremely slow response times.
- Additionally, on S3, backend listing can add up in cost and should be avoided.

> ⚠️ **Unfortunately, this cannot be set if the data is actively being changed.** The trainer will not see any new data that is added to the pool, it will have to do another full scan.

### `hash_filenames`

- VAE cache entries' filenames are always hashed. This is not user-configurable and ensures datasets with very long filenames can be easily used without path length issues. Any `hash_filenames` setting in your configuration will be ignored.

## Grounding (Spatial Annotations)

The grounding pipeline enables per-entity bounding box and mask annotations for training-time spatial grounding. This is useful for preventing subject bleeding during multi-subject fine-tuning.

### Enabling grounding

Add a `grounding` block to any image or video dataset:

```json
{
    "id": "my-images",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/images",
    "grounding": {
        "enabled": true
    }
}
```

You must also set `--max_grounding_entities` to a value greater than 0 (e.g., 8) to enable the grounding pipeline.

### Auto-detecting bounding boxes

If you don't have pre-existing `.bbox` annotations you can let SimpleTuner generate them automatically using [Florence-2](https://huggingface.co/florence-community/Florence-2-large). Add an `auto_detect` block inside the `grounding` config:

```json
{
    "id": "my-images",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/images",
    "grounding": {
        "enabled": true,
        "auto_detect": {
            "enabled": true,
            "model": "florence-community/Florence-2-large",
            "labels": ["person", "dog", "cat"],
            "batch_size": 4
        }
    }
}
```

| Key | Default | Description |
|-----|---------|-------------|
| `enabled` | `false` | Enable auto-detection. |
| `model` | `florence-community/Florence-2-large` | HuggingFace Florence-2 model ID. |
| `labels` | `[]` | Optional list of entity labels for guided detection (uses `<OPEN_VOCABULARY_DETECTION>`). When empty, Florence-2 automatically captions each image and grounds the phrases it finds (uses `<CAPTION>` + `<CAPTION_TO_PHRASE_GROUNDING>`). |
| `batch_size` | `4` | Number of images per inference batch. |

Auto-detection runs once during dataset setup. Images that already have a `.bbox` sidecar file are skipped, so you can safely resume after an interruption. The model is loaded on the accelerator device and freed immediately after detection completes.

> **Note:** Auto-detection only supports `type: "local"` backends.

### `.bbox` sidecar files

Place a `.bbox` file alongside each image with the same base name:

```
/data/images/photo001.jpg
/data/images/photo001.bbox
```

The `.bbox` file supports three formats:

**JSON array:**
```json
[
    {"label": "woman in red dress", "bbox": [0.1, 0.2, 0.5, 0.8], "mask": "masks/woman.png"},
    {"label": "man in blue suit", "bbox": [0.5, 0.1, 0.9, 0.9]}
]
```

**JSON lines (one object per line):**
```jsonl
{"label": "woman in red dress", "bbox": [0.1, 0.2, 0.5, 0.8]}
{"label": "man in blue suit", "bbox": [0.5, 0.1, 0.9, 0.9]}
```

**YOLO txt format:**
```
0 0.3 0.5 0.4 0.6
1 0.7 0.5 0.4 0.8
```

Bounding box coordinates are normalised to [0, 1] in XYXY format (x1, y1, x2, y2). YOLO format uses centre-based XYWH and is converted automatically. The `mask` field is optional and points to a per-entity mask image.

### Parquet / HuggingFace bbox column

For parquet or HuggingFace datasets, specify a `bbox_column` in the backend config:

```json
{
    "id": "my-parquet-data",
    "type": "local",
    "dataset_type": "image",
    "caption_strategy": "parquet",
    "parquet": {
        "bbox_column": "bounding_boxes"
    },
    "grounding": {
        "enabled": true
    }
}
```

The column value is parsed using the same formats as `.bbox` files (JSON array or JSON lines).

---

## Filtering samples

### `filter_func`

`filter_func` may be set at the top level of any dataset backend to skip samples before metadata buckets and VAE caches are built. Hugging Face backends still accept the older nested `huggingface.filter_func` location, but the top-level value takes precedence when both are present.

Supported filters:

- `collection`: exact-match whitelist for a row's `collection` field. This is available when the backend has row metadata, such as Hugging Face datasets.
- `quality_thresholds`: minimum numeric values inside `quality_column` (default: `quality_assessment`). This is available when the backend has row metadata.
- `min_width` / `min_height`: minimum row dimensions when width and height fields are available.
- `path_include` / `path_exclude`: filename/path filtering for local, AWS, CSV, Hugging Face, parquet, and Webshart datasets. Includes are a whitelist and excludes are a blacklist. Excludes win if both match.
- `path_match`: path match mode. `auto` (default for flat keys) uses fast substring matching for plain text, glob matching for `*` and `?`, and regex matching for patterns prefixed with `re:`. You can also set `contains`, `glob`, `regex`, or `exact`.

Example:

```json
{
  "id": "regularisation-512",
  "type": "local",
  "instance_data_dir": "/data/reg",
  "caption_strategy": "textfile",
  "metadata_backend": "discovery",
  "filter_func": {
    "path_include": ["clothing", "notable", "*/curated/*.jpg"],
    "path_exclude": ["watermark", "bad"],
    "path_match": "auto"
  }
}
```

The older nested `filter_func.path.include` / `exclude` / `mode` form is still accepted for existing configs, but new configs should use the flat keys above.

---

## Filtering captions

### `caption_filter_list`

- **For text embed datasets only.** This may be a JSON list, a path to a txt file, or a path to a JSON document. Filter strings can be simple terms to remove from all captions, or they can be regular expressions. Additionally, sed-style `s/search/replace/` entries may be used to _replace_ strings in the caption rather than simply remove it.

Filter files are read when the text embedding cache opens. Filtered cache keys use the text sent to the encoder. After upgrading, regenerate embeddings for caches configured with caption filters. If you disable filters on a cache populated by an earlier release, regenerate that cache as well.

#### Example filter list

A complete example list can be found [here](/config/caption_filter_list.txt.example). It contains common repetitive and negative strings that would be returned by BLIP (all common variety), LLaVA, and CogVLM.

This is a shortened example, which will be explained below:

```
arafed
this .* has a
^this is the beginning of the string
s/this/will be found and replaced/
```

In order, the lines behave as follows:

- `arafed ` (with a space at the end) will be removed from any caption it is found in. Including a space at the end means the caption will look nicer, as double-spaces won't remain. This is unnecessary, but it looks nice.
- `this .* has a` is a regular expression that will remove anything that contains "this ... has a", including any random text in between those two strings; `.*` is a regular expression that means "everything we find" until it finds the "has a" string, when it stops matching.
- `^this is the beginning of the string` will remove the phrase "this is the beginning of the string" from any caption, but only when it appears at the start of the caption.
- `s/this/will be found and replaced/` will result in the first instance of the term "this" in any caption being replaced with "will be found and replaced".

> ❗Use [regex 101](https://regex101.com) for help debugging and testing regular expressions.

# Advanced techniques

## Advanced Example Configuration

```json
[
  {
    "id": "something-special-to-remember-by",
    "type": "local",
    "instance_data_dir": "/path/to/data/tree",
    "crop": false,
    "crop_style": "random|center|corner|face",
    "crop_aspect": "square|preserve|closest|random",
    "crop_aspect_buckets": [0.33, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
    "resolution": 1.0,
    "resolution_type": "area|pixel",
    "minimum_image_size": 1.0,
    "prepend_instance_prompt": false,
    "instance_prompt": "something to label every image",
    "only_instance_prompt": false,
    "caption_strategy": "filename|instanceprompt|parquet|textfile|webshart",
    "disable_multiline_split": false,
    "cache_dir_vae": "/path/to/vaecache",
    "vae_cache_clear_each_epoch": true,
    "probability": 1.0,
    "repeats": 0,
    "start_epoch": 1,
    "start_step": 0,
    "text_embeds": "alt-embed-cache",
    "image_embeds": "vae-embeds-example",
    "conditioning_image_embeds": "conditioning-embeds-example"
  },
  {
    "id": "another-special-name-for-another-backend",
    "type": "aws",
    "aws_bucket_name": "something-yummy",
    "aws_region_name": null,
    "aws_endpoint_url": "https://foo.bar/",
    "aws_access_key_id": "wpz-764e9734523434",
    "aws_secret_access_key": "xyz-sdajkhfhakhfjd",
    "aws_data_prefix": "",
    "cache_dir_vae": "s3prefix/for/vaecache",
    "vae_cache_clear_each_epoch": true,
    "repeats": 0
  },
  {
      "id": "vae-embeds-example",
      "type": "local",
      "dataset_type": "image_embeds",
      "disabled": false
  },
  {
      "id": "conditioning-embeds-example",
      "type": "local",
      "dataset_type": "conditioning_image_embeds",
      "disabled": false
  },
  {
    "id": "an example backend for text embeds.",
    "dataset_type": "text_embeds",
    "default": true,
    "type": "aws",
    "aws_bucket_name": "textembeds-something-yummy",
    "aws_region_name": null,
    "aws_endpoint_url": "https://foo.bar/",
    "aws_access_key_id": "wpz-764e9734523434",
    "aws_secret_access_key": "xyz-sdajkhfhakhfjd",
    "aws_data_prefix": "",
    "cache_dir": ""
  },
  {
    "id": "alt-embed-cache",
    "dataset_type": "text_embeds",
    "default": false,
    "type": "local",
    "cache_dir": "/path/to/textembed_cache"
  }
]
```

<a id="csv-datasets"></a>

## Train directly from CSV URL list

**Note: Your CSV must contain the captions for your images.**

> ⚠️ This is an advanced **and** experimental feature, and you may run into problems. If you do, please open an [issue](https://github.com/bghira/simpletuner/issues)!

Instead of manually downloading your data from a URL list, you might wish to plug them in directly to the trainer.

**Note:** It's always better to manually download the image data. Another strategy to save local disk space might be to try [using cloud storage with local encoder caches](#local-cache-with-cloud-dataset) instead.

### Advantages

- No need to directly download the data
- Can make use of SimpleTuner's caption toolkit to directly caption the URL list
- Saves on disk space, since only the image embeds (if applicable) and text embeds are stored

### Disadvantages

- Requires a costly and potentially slow aspect bucket scan where each image is downloaded and its metadata collected
- The downloaded images are cached on-disk, which can grow to be very large. This is an area of improvement to work on, as the cache management in this version is very basic, write-only/delete-never
- If your dataset has a large number of invalid URLs, these might waste time on resumption as, currently, bad samples are **never** removed from the URL list
  - **Suggestion:** Run a URL validation task beforehand and remove any bad samples.

### Configuration

Required keys:

- `type: "csv"`
- `csv_caption_column`
- `csv_cache_dir`
- `caption_strategy: "csv"`

Set `csv_url_column` in JSON to the column containing image URLs or local image paths. The CSV blueprint calls this field **asset column**. The default is `url`. The example uses a CSV with an `image_url` header.

```json
[
    {
        "id": "csvtest",
        "type": "csv",
        "csv_caption_column": "caption",
        "csv_url_column": "image_url",
        "csv_file": "/Volumes/ml/dataset/test_list.csv",
        "csv_cache_dir": "/Volumes/ml/cache/csv/test",
        "cache_dir_vae": "/Volumes/ml/cache/vae/sdxl",
        "caption_strategy": "csv",
        "image_embeds": "image-embeds",
        "crop": true,
        "crop_aspect": "square",
        "crop_style": "center",
        "resolution": 1024,
        "maximum_image_size": 1024,
        "target_downsample_size": 1024,
        "resolution_type": "pixel",
        "minimum_image_size": 0,
        "disabled": false,
        "skip_file_discovery": "",
        "preserve_data_backend_cache": false
    },
    {
      "id": "image-embeds",
      "type": "local"
    },
    {
        "id": "text-embeds",
        "type": "local",
        "dataset_type": "text_embeds",
        "default": true,
        "cache_dir": "/Volumes/ml/cache/text/sdxl",
        "disabled": false,
        "preserve_data_backend_cache": false,
        "skip_file_discovery": "",
        "write_batch_size": 128
    }
]
```

## Parquet caption strategy / JSON Lines datasets

> ⚠️ This is an advanced feature, and will not be necessary for most users.

When training a model with a very-large dataset numbering in the hundreds of thousands or millions of images, it's fastest to store your metadata inside a parquet database instead of txt files - especially when your training data is stored on an S3 bucket.

Using the parquet caption strategy allows you to name all of your files by their `id` value, and change their caption column via a config value rather than updating many text files, or having to rename the files to update their captions.

Here is an example dataloader configuration that makes use of the captions and data in the [photo-concept-bucket](https://huggingface.co/datasets/bghira/photo-concept-bucket) dataset:

```json
{
  "id": "photo-concept-bucket",
  "type": "local",
  "instance_data_dir": "/models/training/datasets/photo-concept-bucket-downloads",
  "caption_strategy": "parquet",
  "metadata_backend": "parquet",
  "parquet": {
    "path": "photo-concept-bucket.parquet",
    "filename_column": "id",
    "caption_column": "cogvlm_caption",
    "fallback_caption_column": "tags",
    "width_column": "width",
    "height_column": "height",
    "identifier_includes_extension": false
  },
  "resolution": 1.0,
  "minimum_image_size": 0.75,
  "maximum_image_size": 2.0,
  "target_downsample_size": 1.5,
  "prepend_instance_prompt": false,
  "instance_prompt": null,
  "only_instance_prompt": false,
  "disable": false,
  "cache_dir_vae": "/models/training/vae_cache/photo-concept-bucket",
  "probability": 1.0,
  "skip_file_discovery": "",
  "preserve_data_backend_cache": false,
  "vae_cache_clear_each_epoch": true,
  "repeats": 1,
  "crop": true,
  "crop_aspect": "closest",
  "crop_style": "random",
  "crop_aspect_buckets": [1.0, 0.75, 1.23],
  "resolution_type": "area"
}
```

In this configuration:

- `caption_strategy` is set to `parquet`.
- `metadata_backend` is set to `parquet`.
- A new section, `parquet` must be defined:
  - `path` is the path to the parquet or JSONL file.
  - `filename_column` is the name of the column in the table that contains the filenames. For this case, we are using the numeric `id` column (recommended).
  - `caption_column` is the name of the column in the table that contains the captions. For this case, we are using the `cogvlm_caption` column. For LAION datasets, this would be the TEXT field.
  - `width_column` and `height_column` can be a column containing strings, int, or even a single-entry Series data type, measuring the actual image's dimensions. This notably improves the dataset preparation time, as we don't need to access the real images to discover this information.
  - `fallback_caption_column` is an optional name of a column in the table that contains fallback captions. These are used if the primary caption field is empty. For this case, we are using the `tags` column.
  - Null, NaN, and blank caption values are treated as missing. Caption lists retain their usable entries. Rows with no usable caption after applying the configured fallback are skipped. The manifest must contain at least one usable caption.
  - `identifier_includes_extension` should be set to `true` when your filename column contains the image extension. Otherwise, the extension will be assumed as `.png`. It is recommended to include filename extensions in your table filename column.

> ⚠️ Parquet support capability is limited to reading captions. You must separately populate a data source with your image samples using "{id}.png" as their filename. See scripts in the [scripts/datasets](/scripts/datasets) directory for ideas.

As with other dataloader configurations:

- `prepend_instance_prompt` and `instance_prompt` behave as normal.
- Updating a sample's caption in between training runs will cache the new embed, but not remove the old (orphaned) unit.
- When an image doesn't exist in a dataset, its filename will be used as its caption and an error will be emitted.

## Local cache with cloud dataset

In order to maximise the use of costly local NVMe storage, you may wish to store just the image files (png, jpg) on an S3 bucket, and use the local storage to cache your extracted feature maps from the text encoder(s) and VAE (if applicable).

In this example configuration:

- Image data is stored on an S3-compatible bucket
- VAE data is stored in /local/path/to/cache/vae
- Text embeds are stored in /local/path/to/cache/textencoder

> ⚠️ Remember to configure the other dataset options, such as `resolution` and `crop`

```json
[
    {
        "id": "data",
        "type": "aws",
        "aws_bucket_name": "text-vae-embeds",
        "aws_endpoint_url": "https://storage.provider.example",
        "aws_access_key_id": "exampleAccessKey",
        "aws_secret_access_key": "exampleSecretKey",
        "aws_region_name": null,
        "cache_dir_vae": "/local/path/to/cache/vae/",
        "caption_strategy": "parquet",
        "metadata_backend": "parquet",
        "parquet": {
            "path": "train.parquet",
            "caption_column": "caption",
            "filename_column": "filename",
            "width_column": "width",
            "height_column": "height",
            "identifier_includes_extension": true
        },
        "preserve_data_backend_cache": false,
        "image_embeds": "vae-embed-storage"
    },
    {
        "id": "vae-embed-storage",
        "type": "local",
        "dataset_type": "image_embeds"
    },
    {
        "id": "text-embed-storage",
        "type": "local",
        "dataset_type": "text_embeds",
        "default": true,
        "cache_dir": "/local/path/to/cache/textencoder/",
        "write_batch_size": 128
    }
]
```

**Note:** The `image_embeds` dataset does not have any options to set for data paths. Those are configured via `cache_dir_vae` on the image backend.

### Hugging Face Datasets Support

Set `video_column` for video datasets or `audio_column` for audio datasets if the Hub uses a different column name. Defaults are `video` and `audio` respectively. The keys are also accepted inside the `huggingface` object.

SimpleTuner now supports loading datasets directly from Hugging Face Hub without downloading the entire dataset locally. This experimental feature is ideal for:

- Large-scale datasets hosted on Hugging Face
- Datasets with built-in metadata and quality assessments
- Quick experimentation without local storage requirements

For thorough documentation on this feature, refer to [this document](HUGGINGFACE_DATASETS.md).

For a basic example of how to use a Hugging Face dataset, set `"type": "huggingface"` in your dataloader configuration:

```json
{
  "id": "my-hf-dataset",
  "type": "huggingface",
  "dataset_name": "username/dataset-name",
  "dataset_config": "english",
  "split": "train",
  "caption_strategy": "huggingface",
  "metadata_backend": "huggingface",
  "caption_column": "caption",
  "image_column": "image"
}
```

Set **Config** (`dataset_config`) to select a named subset of the Hub repository. In this example, the repository (`dataset_name`) must offer the `english` subset. The `split` selects a partition within that subset, and `revision` selects a repository branch, tag, or commit. Omit `dataset_config` to use the repository's default configuration.

### Webshart Datasets

In the WebUI, open the dataset and use **Find a setting** with a label or JSON key. Use **Source & format** for the source, format and optional `webshart.subfolder`. **Cache & downloads** includes `webshart.parallel_downloads`, the shard cache budget and, for Tar, `webshart.buffer_size` and `webshart.max_file_size` (bytes). A zero shard budget enables range reads. Clearing the field restores the default. Tar caption optimisation is under **Captions & mapping**.

Caption lookups use Webshart's shard metadata cache instead of a dataset-wide SimpleTuner caption map. Legacy SimpleTuner caption JSON files remain on disk and are ignored. Runs using native Webshart captions omit inferred trigger-word statistics from checkpoint metadata.

With a native sampling policy, VAE preparation reads the accepted view in bounded, shape-compatible batches and partitions that work independently of the training order. The legacy VAE maintenance pass groups its pending work by shard.

For native Parquet, the prepared membership index records accepted references, counts, and source pins. Reusable image geometry for supported crop policies is stored in Webshart's per-shard transform cache under `webshart.cache_dir`. Image bytes use the source or the separate whole-shard cache. A forced rescan publishes a new prepared revision after the scan succeeds. Replacement content invalidates exclusions for its shard. Reopen the dataset when the source catalogue fingerprint changes.

SimpleTuner leaves automatic Webshart transform eviction disabled. The `.webshart-transforms` directory stores geometry only. A successful forced rescan starts a new cache generation, so repeated rescans can leave older generations on disk. With eligible epoch recrops, the provider reuses the prepared shape and derives the new crop when the sample is read.

Set `text_cache_encode_only: true` on the bound text embedding entry to encode the current batch during training without accessing embedding files. For precomputation, use an independent writable Local or AWS text embedding store and point the image dataset's `text_embeds` field to it.

Captions can be strings, native JSON objects, or mixed lists of both. Objects stay
intact during caption lookup; each object becomes one JSON text prompt
when preparing inputs for the text encoder. Object fields are not treated as
separate caption variants. Use a list for alternatives, or `webshart.caption_key`
to select a named field. This requires a webshart build with native JSON caption
support and works with Ideogram's structured caption canonicalizer.

Webshart datasets load WebDataset-style tar shards through the `webshart` package. This backend uses Webshart's logical sample metadata for aspect bucketing, so paired JSON sidecars are not treated as trainable samples.

```json
{
  "id": "cc12m-webshart",
  "type": "webshart",
  "dataset_type": "image",
  "source": "laion/conceptual-captions-12m-webdataset",
  "metadata": "webshart/conceptual-captions-12m-webdataset-metadata",
  "caption_strategy": "webshart",
  "metadata_backend": "webshart",
  "webshart": {
    "cache_dir": "cache/webshart/cc12m-webshart",
    "shard_cache_gb": 25,
    "parallel_downloads": 4
  }
}
```

- `source` is required and points to a local dataset, URL-backed dataset, or Hugging Face dataset source discoverable by Webshart.
- `metadata` is optional and points to a separate metadata location when captions or shard metadata are stored outside the shard source. For Hugging Face metadata repos such as `webshart/conceptual-captions-12m-webdataset-metadata`, pass the repo id; Webshart follows the source shard subfolder layout such as `data/`.
- For indexed TARs, set `metadata` to a local catalogue JSON file or a pinned `hf://datasets/org/catalogues@<commit>/catalogue.json` URI. Training, shard previews, and connection checks use the published source and index revisions. This requires Webshart with TAR catalogue support.
- `metadata_backend` must be `webshart`; it reads dimensions and captions from Webshart metadata.
- `caption_strategy` should be `webshart` to train from metadata captions, or `instanceprompt` to ignore stored captions.
- `webshart.cache_dir` stores SimpleTuner metadata plus Webshart metadata and shard caches. `shard_cache_gb` and `parallel_downloads` are passed to Webshart's shard cache; set `shard_cache_gb` to `0` to disable whole-shard caching and retain indexed range reads.
- For Hub Parquet, set `webshart.revision` to the source commit and `webshart.metadata_revision` to the companion index commit. Both accept a full 40-character SHA. When the index pins the source, the source setting is optional and must agree if supplied.
- For Hub Parquet shards with flat binary image columns, set `webshart.repacked_cache_gb` to an additional disk budget in GiB. Webshart verifies and caches small-page copies under `.repacked` inside the shard cache. The default is 0 (off). Enable the source shard cache and install Webshart with repacked cache support and PyArrow. Cold scattered reads can still use the original Hub revision.
- Sequential aspect-bucket prefetch follows the sampler through the current shard window and, by default, one future window, within the disk budget of `shard_cache_gb`. One worker per shared cache uses up to `parallel_downloads` concurrent downloads. It starts at the restored window on resume and releases consumed shards for eviction. Set `SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS` to tune background download concurrency independently when resuming an existing run. Set `SIMPLETUNER_WEBSHART_PREFILL_GIB` to bound read-ahead separately from disk capacity (requires a Webshart build that accepts `sequential_prefill(max_bytes=...)`). The current window is still prefetched if it fits the disk cache. A value of `0` limits prefetch to the current window.
- You can change Webshart cache directories, disk budgets, `parallel_downloads`, and `buffer_size` when resuming training. If you move a prepared dataset’s cache, make its original membership and geometry available at the new location. For checkpoints written before cache settings were excluded from the sampler fingerprint, resume once with the original settings and save a new checkpoint before tuning them.
- To adjust disk capacity for individual Webshart datasets on a worker, set `SIMPLETUNER_WEBSHART_SHARD_CACHE_GIB` to a JSON object such as `{"photos": 96}`. Values are positive GiB limits keyed by dataset ID. The override is applied on worker startup without changing the dataset configuration or its sampler checkpoint.
- At DEBUG log level, native batch timings show the aspect bucket, physical shard count, and time spent selecting the batch, reading images, assembling records, and preparing conditioning inputs. When aspect prefetch is active, foreground lease time is included in selection time and is reported separately. Lease time includes local cache access and may include waiting for a download.
- `webshart.metadata_cache_dir` stores the shard catalogue and capture manifest index. It defaults to `metadata_cache` under `webshart.cache_dir`.
- `webshart.shard_cache_dir` stores downloaded shards. It defaults to `shard_cache` under `webshart.cache_dir`.
- Use `{global_rank}` in a cache path for a separate directory per training process (rank `0` in a single-process run). To keep prepared metadata shared, set only `webshart.shard_cache_dir` to a path such as `{env:CACHE_ROOT}/shards_{global_rank}`. Each shard directory has its own `shard_cache_gb` limit.
- For ranks that follow the same shard order, set `webshart.shard_cache_dir` to `cache/shards/{rank_group:2}` to share one disk cache per pair. Global ranks 0–1 use directory `0`, ranks 2–3 use `1`, and so on. Replace 2 with the desired group size. Independent per-rank shard shuffling still uses a separate subdirectory per rank.
- With whole-shard caching enabled for remote Parquet, each backend keeps one cached shard reader open between reads. Allow extra disk space beyond `shard_cache_gb` for concurrent downloads and for shards that active readers still have locked. Webshart writes each download to a temporary file before evicting old shards.
- Set `webshart.sampling_policy` to `global` to shuffle occurrences across each prepared aspect bucket, or to `shard_local` to keep batches near one another in storage. Shard locality reduces cache churn on remote datasets such as DataComp. Omit the field to use the existing sampler.
- Set `webshart.sampling_policy=rank_shard_local` for a separate shard cursor on each data rank. Rank *r* owns shards *r*, *r + world size*, and so on. Each rank rotates through ready aspect buckets one local batch at a time and carries partial buckets to its next shard. A shuffle seed permutes only the owned shards. The distributed epoch uses the shortest rank schedule. Select this policy at a fresh dataset epoch boundary.
- For shard-local TAR and Parquet, `webshart.sampling_order` defaults to `sequential`. Choose `shuffled` to permute shard windows and rows within each aspect bucket. Unfinished buckets carry into the next window. At epoch end the sampler drops or pads the remainder according to the dataset padding policy. Checkpoints record the pending sample references. Resume older checkpoints with their original configuration.
- Set either or both limits in the dataset’s top-level `filter_func`, for example `"filter_func": {"max_white_fraction": 0.98, "max_black_fraction": 0.95}`. Webshart reads `white_fraction` and `black_fraction` from the index during bucket preparation. Values range from 0 to 1. A sample passes when every configured measurement exists and is at or below its limit. A missing or invalid measurement is skipped only if its limit is set. Omit both limits to include unscanned images.
- Webshart Parquet also accepts `caption_exclude_substrings` and `max_p_watermark` in `filter_func`. The former rejects a row if any caption contains a listed phrase (case-insensitive). Set the latter only on sources with a numeric `p_watermark` column. Missing or invalid scores are excluded. Cached text uses filtered membership during preparation. Online shard-local training applies the same rules as each shard window opens. `"filter_func": {"caption_exclude_substrings": ["watermark", "stock photo"]}`
- With `shard_local`, set `webshart.shuffle_seed` to give each data rank an independent physical shard order each epoch. Ranks take disjoint strided rows within each shard and bucket. Shard buckets smaller than the rank count are ineligible in this mode. Repeats and padding use rank-owned rows. A remote cache uses a separate rank subdirectory and the same order for prefill.
- `webshart.window_shards` sets how many adjacent shards form one aspect-bucketing window. With `shard_local`, the default is 4. Larger windows can fill more buckets at the cost of reading more metadata up front. `rank_shard_local` and an explicit `webshart.shuffle_seed` require a width of 1. Keep the effective width when resuming.
- `webshart.transform_cache_gb` caps the Parquet transform cache in GiB. Use a positive value to evict and recompute old transforms. Omit it for unlimited retention.
- `webshart.materialize_index` builds the complete membership and geometry index before training when true. The default is false, which allows windowed preparation when eligible.
- The worker disk preview uses the catalogue, per-rank batch size and bucket count to suggest low-disk and complete-index settings for new runs. The full index does not require all media shards on disk. Keep the original sampling policy and window on resume.
- Cold TAR and Parquet image datasets can prepare aspect buckets as each shard window opens. Use `shard_local` or `rank_shard_local`, `uniform` or `round-robin` dataset mixing, and on-demand text and latents (or a pixel-space model). Partial buckets carry into the next window. Automatic weighting, offline cache preparation, and dataset-based validation require indexed membership.
- A Parquet edit dataset can stream one `reference_strict` conditioning image from the same physical row as its target. Both entries must use the same source, metadata, subfolder, manifest and revision pins. Enable `delete_problematic_images` on the target and use on-demand text and latents for both entries. Scanning for errors or another feature requiring a complete view selects indexed preparation.
- Strict epoch runs (including `max_train_steps=0` with `num_train_epochs`) can also prepare windows when the shard catalogue publishes a physical row count. That count sets an upper bound for the learning-rate schedule and progress display. Filtering and incomplete aspect buckets can shorten an epoch. Shard-local streaming drops incomplete batches and ends when the available batches are exhausted.
- With a native Webshart sampling policy, `scan_for_errors` checks VAE entries belonging to the prepared view in bounded batches. Set `vae_cache_scan_behaviour` to `recreate` to remove loaded latents with invalid values or spatial dimensions from the configured artifact store. The prepared view is immutable.
- Indexed preparation writes the accepted membership to disk. Reserve space for the accepted geometry and index. Native VAE and conditioning-image cache keys include source content, prepared geometry and encoder settings. Changing model weights or switching from the legacy sampler can require rebuilding these image artifacts. Caption embedding keys retain their existing format.
- `webshart.caption_key` optionally selects caption fields: use `"long_caption"` for one key or `["long_caption", "short_caption"]` to collect multiple keys in order. Keys are literal names, checked in the sample’s JSON metadata, then its indexed metadata, then named entries inside their `captions` dictionaries; the first location containing a key wins. String and list values become caption variants, rather than being joined into one prompt. Missing or empty values are ignored; with `caption_strategy: "webshart"`, samples with no selected captions are skipped, even if they have default captions or a `.txt` sidecar. Omitting the option keeps the default caption lookup. JSON sidecars are read when their contents are absent from the index. Caption and bucket caches are separated by the configured selector. In the WebUI’s Webshart settings, enter one key per line. JSON sidecar reads use the configured Webshart shard cache; caption lookup does not decode or materialize image payloads.
- A Parquet companion index may publish a boolean `caption_present` per physical row for the configured default caption column. Bucket preparation uses this flag and reads the text for selected training samples. Omitted or null flags, custom caption selectors and caption-text filters use the caption columns directly. With replacement metadata, include the caption text in the companion. An overlay can keep it in the source shard.
- `webshart_optimize_captions` (alt spelling `webshart_optimise_captions`; also accepted as `optimize_captions`/`optimise_captions` inside the `webshart` block) probes the caption layout at startup and, when captions live in `.txt`/`.json` sidecar tar members rather than the metadata index, folds them into the local Webshart metadata cache once. Without it, sidecar-caption datasets (for example `laion/conceptual-captions-12m-webdataset`) pay one range read per sample every time captions are enumerated — startup, checkpointing, and model card generation. Datasets whose metadata already embeds captions skip the coalescing automatically.

#### Parquet image bytes on S3

Set `webshart.format` to `parquet` to read embedded image bytes from local, Hub, or S3-compatible Parquet shards. S3 sources use `s3://bucket` or `s3://bucket/prefix`; `webshart.manifest` optionally selects a capture descriptor relative to that source. SimpleTuner requires Webshart 0.9.10 or later.

`webshart.columns` maps `image`, `captions`, `width`, and `height` to source column names; omitted names use those defaults. Images can be binary columns or structs containing `bytes`. Captured `url_status != "ok"` and empty `stored_bytes` rows are excluded without changing physical row IDs. Missing dimensions are excluded from bucketing. Original URLs are not fetched. SimpleTuner can repair some truncated JPEGs by restoring their end marker. Enable `delete_problematic_images` to exclude samples that still fail to decode during indexed native preparation. Without that option, a decode failure during batch loading stops training and identifies the sample.

Use the existing top-level `aws_region_name`, `aws_endpoint_url`, `aws_access_key_id`, `aws_secret_access_key`, `aws_session_token`, and `aws_max_pool_connections` settings. The endpoint excludes the bucket; concurrent S3 requests default to 32. When keys are omitted, Webshart uses the host’s AWS environment, web identity, or container credentials before checking static keys in the shared AWS profile. Use `AWS_PROFILE` to select a named profile. A profile can also supply the S3 endpoint and region. When `AWS_PROFILE` is unset, a profile with a matching S3 endpoint supplies its own keys. Dataset scans use the WebUI server’s credentials. Remote training uses the worker’s credentials. Worker dataset copies retain the endpoint and region while omitting credentials.

Rust performs signing, range requests, streamed cache downloads, and parallel row-group batch decoding outside the GIL. `webshart.parallel_downloads` also bounds batch row-group concurrency. Whole-shard caching defaults to 25 GB; set `webshart.shard_cache_gb` to `0` for range reads. Captured bytes retain their stored format; install `pillow-jxl-plugin` when the dataset contains JPEG XL. `webshart_optimize_captions` applies only to tar sidecars.

```json
{
  "id": "captured-images",
  "type": "webshart",
  "source": "s3://training-images",
  "metadata_backend": "webshart",
  "caption_strategy": "webshart",
  "aws_endpoint_url": "https://storage.example",
  "aws_region_name": "us-east-1",
  "aws_max_pool_connections": 32,
  "webshart": {
    "format": "parquet",
    "manifest": "combined/dataset.json",
    "columns": {"image": "image", "captions": "captions", "width": "width", "height": "height"},
    "shard_cache_gb": 25,
    "parallel_downloads": 4
  }
}
```

For a bounded loader benchmark, run `PYTHONPATH=. .venv/bin/python scripts/benchmark_webshart.py dataset.json --samples 256 --batch-size 32 --repeats 2`. It reports discovery, metadata preparation, decode throughput, failures, and resident memory. This measures loader performance, not a full training step.

Parquet bucket caches are scoped to the catalog fingerprint. Serialized workers reject catalog changes, and sample reads verify that shard indices still match their part paths. Reopen the dataset when switching snapshots.

#### Optimizing captions ahead of time

The same coalescing is available from the Webshart CLI, which can also publish the repaired metadata so every consumer of the dataset benefits without the runtime option:

```bash
webshart optimize-captions \
  --source organization/dataset \
  --metadata organization/dataset-metadata \
  --destination caption-metadata \
  --shard-cache-dir cache/shards \
  --push-to-hub organization/dataset-metadata
```

`--destination` writes a portable per-shard metadata tree, and `--push-to-hub` uploads it to a metadata repository; point the dataloader `metadata` option at that repository afterwards. `--shard-cache-dir` lets coalescing reuse fully cached shards instead of issuing one range read per sidecar.

## Custom aspect ratio-to-resolution mapping

When SimpleTuner first launches, it generates resolution-specific aspect mapping lists that link a decimal aspect-ratio value to its target pixel size.

It's possible to create a custom mapping that forces the trainer to adjust to your chosen target resolution instead of its own calculations. This functionality is provided at your own risk, as it can obviously cause great harm if configured incorrectly.

To create the custom mapping:

- Create a file that follows the example (below)
- Name the file using the format `aspect_ratio_map-{resolution}.json`
  - For a configuration value of `resolution=1.0` / `resolution_type=area`, the mapping filename will be `aspect_resolution_map-1.0.json`
- Place this file in the location specified as `--output_dir`
  - This is the same location where your checkpoints and validation images will be found.
- No additional configuration flags or options are required. It will be automatically discovered and used, as long as the name and location are correct.

### Example mapping configuration

This is an example aspect ratio mapping generated by SimpleTuner. You don't need to manually configure this, as the trainer will automatically create one. However, for full control over the resulting resolutions, these mappings are supplied as a starting point for modification.

- The dataset had more than 1 million images
- The dataloader `resolution` was set to `1.0`
- The dataloader `resolution_type` was set to `area`

This is the most common configuration, and list of aspect buckets trainable for a 1 megapixel model.

```json
{
    "0.07": [320, 4544],    "0.38": [640, 1664],    "0.88": [960, 1088],    "1.92": [1472, 768],    "3.11": [1792, 576],    "5.71": [2560, 448],
    "0.08": [320, 3968],    "0.4": [640, 1600],     "0.89": [1024, 1152],   "2.09": [1472, 704],    "3.22": [1856, 576],    "6.83": [2624, 384],
    "0.1": [320, 3328],     "0.41": [704, 1728],    "0.94": [1024, 1088],   "2.18": [1536, 704],    "3.33": [1920, 576],    "7.0": [2688, 384],
    "0.11": [384, 3520],    "0.42": [704, 1664],    "1.06": [1088, 1024],   "2.27": [1600, 704],    "3.44": [1984, 576],    "8.0": [3072, 384],
    "0.12": [384, 3200],    "0.44": [704, 1600],    "1.12": [1152, 1024],   "2.5": [1600, 640],     "3.88": [1984, 512],
    "0.14": [384, 2688],    "0.46": [704, 1536],    "1.13": [1088, 960],    "2.6": [1664, 640],     "4.0": [2048, 512],
    "0.15": [448, 3008],    "0.48": [704, 1472],    "1.2": [1152, 960],     "2.7": [1728, 640],     "4.12": [2112, 512],
    "0.16": [448, 2816],    "0.5": [768, 1536],     "1.36": [1216, 896],    "2.8": [1792, 640],     "4.25": [2176, 512],
    "0.19": [448, 2304],    "0.52": [768, 1472],    "1.46": [1216, 832],    "3.11": [1792, 576],    "4.38": [2240, 512],
    "0.24": [512, 2112],    "0.55": [768, 1408],    "1.54": [1280, 832],    "3.22": [1856, 576],    "5.0": [2240, 448],
    "0.26": [512, 1984],    "0.59": [832, 1408],    "1.83": [1408, 768],    "3.33": [1920, 576],    "5.14": [2304, 448],
    "0.29": [576, 1984],    "0.62": [832, 1344],    "1.92": [1472, 768],    "3.44": [1984, 576],    "5.71": [2560, 448],
    "0.31": [576, 1856],    "0.65": [832, 1280],    "2.09": [1472, 704],    "3.88": [1984, 512],    "6.83": [2624, 384],
    "0.34": [640, 1856],    "0.68": [832, 1216],    "2.18": [1536, 704],    "4.0": [2048, 512],     "7.0": [2688, 384],
    "0.38": [640, 1664],    "0.74": [896, 1216],    "2.27": [1600, 704],    "4.12": [2112, 512],    "8.0": [3072, 384],
    "0.4": [640, 1600],     "0.83": [960, 1152],    "2.5": [1600, 640],     "4.25": [2176, 512],
    "0.41": [704, 1728],    "0.88": [960, 1088],    "2.6": [1664, 640],     "4.38": [2240, 512],
    "0.42": [704, 1664],    "0.89": [1024, 1152],   "2.7": [1728, 640],     "5.0": [2240, 448],
    "0.44": [704, 1600],    "0.94": [1024, 1088],   "2.8": [1792, 640],     "5.14": [2304, 448]
}
```

For Stable Diffusion 1.5 / 2.0-base (512px) models, the following mapping will work:

```json
{
    "1.3": [832, 640], "1.0": [768, 768], "2.0": [1024, 512],
    "0.64": [576, 896], "0.77": [640, 832], "0.79": [704, 896],
    "0.53": [576, 1088], "1.18": [832, 704], "0.85": [704, 832],
    "0.56": [576, 1024], "0.92": [704, 768], "1.78": [1024, 576],
    "1.56": [896, 576], "0.67": [640, 960], "1.67": [960, 576],
    "0.5": [512, 1024], "1.09": [768, 704], "1.08": [832, 768],
    "0.44": [512, 1152], "0.71": [640, 896], "1.4": [896, 640],
    "0.39": [448, 1152], "2.25": [1152, 512], "2.57": [1152, 448],
    "0.4": [512, 1280], "3.5": [1344, 384], "2.12": [1088, 512],
    "0.3": [448, 1472], "2.71": [1216, 448], "8.25": [2112, 256],
    "0.29": [384, 1344], "2.86": [1280, 448], "6.2": [1984, 320],
    "0.6": [576, 960]
}
```

## Troubleshooting filtered datasets

When your dataset has fewer usable samples than expected, filtering statistics can help identify the cause.

### Common filtering issues

#### Many files filtered as "too_small"

This is the most common issue. Files are filtered when they don't meet the `minimum_image_size` requirement.

**For `resolution_type=pixel`:**
- `minimum_image_size` is the minimum shorter edge length in pixels
- Example: `minimum_image_size=1024` filters any image where the shorter edge is less than 1024px
- A 768x1024 image would be filtered (shorter edge is 768)

**For `resolution_type=area` or `pixel_area`:**
- `minimum_image_size` is the minimum total pixel area
- For `area`: measured in megapixels (e.g., `1.0` = ~1 million pixels)
- For `pixel_area`: measured in pixels (e.g., `1024` means 1024² = ~1 million pixels)
- Example: `minimum_image_size=1024` with `pixel_area` filters images with area less than 1,048,576 pixels

**Solutions:**
1. Lower your `minimum_image_size` value
2. Upscale your images before training (recommended for quality)
3. Set `minimum_image_size` equal to `resolution` to avoid upscaling

#### Files filtered as "too_long"

Applies to video and audio datasets when files exceed duration limits.

**Solutions:**
1. Check `video.max_frames` or `audio.max_duration_seconds` settings
2. Trim your media files to acceptable lengths
3. Increase the maximum duration limit if your hardware can handle it

#### Files with "metadata_missing"

Files were found but couldn't be read or lacked required metadata.

**Solutions:**
1. Check file permissions
2. Verify files are not corrupted
3. Ensure files are in supported formats (PNG, JPG, WEBP for images)

### Viewing statistics in logs

During dataset processing, statistics are logged:
```
Sample processing statistics: {'total_processed': 100, 'skipped': {'too_small': 15, 'already_exists': 85, ...}}
```

### Viewing statistics in WebUI

1. Open the WebUI and navigate to the Datasets tab
2. Click "Add Dataset" and browse to your dataset directory
3. If the dataset was previously processed, filtering statistics will be displayed
