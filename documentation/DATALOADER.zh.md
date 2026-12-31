# Dataloader 配置文件

下面是最基础的 dataloader 配置文件示例，文件名为 `multidatabackend.example.json`。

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

如果示例仅列出正在说明的设置，请将其键合并到配置数组中对应的数据集对象。

在 `simpletuner config [CONFIG_FILE]` 中使用 **Dataset Plan** 添加、编辑或移除数据集。保存数据集方案后，使用 **Review & Save** 将其 `data_backend_config` 引用写入模型配置。数据集方案的相对路径以当前工作目录为基准。

## 配置选项

### `id`

- **说明:** 数据集的唯一标识符。设置后应保持不变，用于与状态跟踪条目关联。

### `disabled`

- **取值:** `true` | `false`
- **说明:** 设为 `true` 时，该数据集在训练期间将被完全跳过。适合在不删除配置的情况下临时排除数据集。
- **注记:** 也接受拼写 `disable`。

### `dataset_type`

- **取值:** `image` | `video` | `audio` | `caption` | `text` | `decision` | `text_embeds` | `image_embeds` | `conditioning_image_embeds` | `conditioning`
- **说明:** `image`、`video`、`audio` 数据集包含主要训练样本。`text_embeds` 存放文本编码器缓存输出，`image_embeds` 存放 VAE 潜变量（当模型使用时），`conditioning_image_embeds` 存放条件图像嵌入缓存（例如 Wan 2.2 I2V 的 CLIP 视觉特征）。当数据集标记为 `conditioning` 时，可通过 [conditioning_data 选项](#conditioning_data) 与 `image` 数据集配对。
- **注记:** 文本/图像嵌入数据集的定义不同于图像数据集。文本嵌入数据集只存储文本嵌入对象；图像数据集存储训练数据。
- **注记:** 不要在**同一个**数据集中混合图片和视频。请分开配置。

### `text`

在数据集页面选择 **Add text dataset**，指定本地文件夹，点击 **Preview first record**。文件夹及其子目录中 .jsonl 文件的每一行都是一个样本。将 `shuffle` 设为 `false` 可保留顺序。恢复训练时请保持文件和采样设置不变。

```json
[
  {"id":"chat","type":"local","dataset_type":"text","instance_data_dir":"data/chat","train_batch_size":1,"shuffle":true},
  {"id":"dev","type":"local","dataset_type":"text","instance_data_dir":"data/dev","train_batch_size":1,"shuffle":false}
]
```

训练和评估请使用不同的文件夹或不同的 `record_file`。在 **Validation → Held-out text datasets** 中选择评估集 ID，并按步数或轮次设置间隔。以下训练配置每 100 步评估一次，每次最多读取 `dev` 的 64 条记录。

```json
{"eval_dataset_id":"dev","evaluation_type":"text","eval_steps_interval":100,"num_eval_images":64}
```

用 `record_file`（Record file）指定单个相对路径，如 `train.parquet`，即可只读取该文件。支持 JSONL、JSON 数组、带表头的文本列 CSV 和 Parquet。表格数据会用临时磁盘空间实现随机读取。自动识别 Alpaca（`instruction`、可选的 `input`、`output`）、ShareGPT（`conversations` 中的 `from` 和 `value`）及 `messages`。当 `prompt` 和 `completion` 都是消息列表时，仅训练 `completion` 中的助手回复。

纯文本训练所有下一个词元。问答对和对话只计算助手回复的损失。可选的系统消息之后，用户和助手轮流发言。助手可包含 `reasoning_content`。视频可选 `fps` 或 `num_frames`。超过 `--tokenizer_max_length`（默认 16,384，包含媒体）的记录会被拒绝。

任一用户轮次都可以包含 `text`、`image` 和 `video` 块，路径相对于数据集目录。顶层 `images` 和 `videos` 默认放在首个用户轮次，也可以用对应的占位符指定位置。支持 `tools`、助手的 `tool_calls` 和 ID 匹配的 `tool` 回复。训练目标包括工具调用和助手回复，工具结果仅提供上下文。

```jsonl
{"text":"A robin is a bird."}
{"prompt":"What is on the table?","completion":"A pear.","images":["photo.jpg"]}
{"messages":[{"role":"user","content":"What moves?"},{"role":"assistant","content":"A train."}],"videos":["clip.mp4"],"media_kwargs":{"num_frames":8}}
{"instruction":"Summarize","input":"A train stops.","output":"The train halted."}
{"conversations":[{"from":"human","value":"Name a color."},{"from":"gpt","value":"Blue."}]}
{"messages":[{"role":"user","content":[{"type":"image","image":"photo.jpg"},{"type":"text","text":"What fruit?"}]},{"role":"assistant","content":"A pear."}]}
```

从 Hub 导入数据划分，在训练前检查词元数。每个 `--column TARGET=SOURCE` 选择一列，省略映射则保留全部列。可用 `--subset`、`--split`、`--revision` 或 `--limit` 限定范围。检查时执行可信的 Qwen4 处理器代码，无需加载模型权重。发现超长样本时返回非零状态码。用 `--record-file` 指定单个文件。

```bash
simpletuner text import tatsu-lab/alpaca data/chat/train.jsonl --column instruction=instruction --column input=input --column output=output --limit 100
simpletuner text inspect data/chat --trust-remote-code --context-length 16384
```

### `decision`

在数据集页面选择 **Add decision dataset**，指定本地目录，再用 **Preview first record** 检查问题 ID 和标签。SimpleTuner 递归读取所有 `.jsonl` 文件。若只读取一个文件，请将 `record_file` 设为 JSONL 文件、JSON 数组文件或含嵌套问题的 Parquet 文件的相对路径。请停用单独的媒体数据集。无需嵌入缓存。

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

每行包含一个文本或 JSON 状态。问题可以包含 `instructions`。每行至少提供一个标签。`choice` 使用选项的键，`noul` 使用布尔值，`score` 使用从零开始的整数索引。无标签的问题仍保留在输入中。先对每条记录中有标签的问题求平均损失，再对各条记录求平均。

```jsonl
{"state":{"error":"GPU out of memory"},"questions":{"route":{"type":"choice","criteria":{"compute":"GPU issue","storage":"Disk issue"}},"urgent":{"type":"noul","instructions":"Is the job blocked?"}},"targets":{"route":"compute","urgent":true}}
{"state":"Feature request","questions":{"priority":{"type":"score","criteria":["Low","Medium","High"]}},"targets":{"priority":0}}
```

`shuffle` 默认为 `true`，设为 `false` 可保留顺序。模型会截断状态以满足 `--tokenizer_max_length`（默认 16,384），如果仅问题结构就超过上限则报错。恢复训练时请保持文件和采样设置不变。

使用 `eval_dataset_id` 单独留出一个决策数据集。只有标注的问题参与损失和准确率计算。即使关闭评估，留出的数据也不会用于训练。 [Clef-2](quickstart/CLEF2.zh.md)

用 `images` 和 `videos` 指定相对于 `instance_data_dir` 的本地路径列表，嵌套目录中的 JSONL 也一样。仅使用目录内的非隐藏文件。禁止网址、符号链接和上级路径。预览会检查路径并显示数量。同一批次可以混合视觉和纯文本记录。复制到工作节点时会包含 JSONL 和引用的媒体。

```jsonl
{"state":"Inspect the delivery","images":["photos/box.jpg"],"videos":["clips/drop.mp4"],"media_kwargs":{"fps":2},"questions":{"damaged":{"type":"noul"}},"targets":{"damaged":true}}
```

用 `media_kwargs.fps` 或 `media_kwargs.num_frames` 限制采样，或把 `do_sample_frames` 设为 `false` 使用所有帧。`media_kwargs` 中的 `images_kwargs` 和 `videos_kwargs` 支持 `size` 和 `do_resize`。视频解码需要 TorchCodec 和兼容的 FFmpeg 库。媒体与问题合计不能超过 `--tokenizer_max_length`。恢复训练时保持引用文件不变。

### `caption_file_extensions`

描述发现支持此可选的非空文件扩展名列表，例如 `["jsonl"]`。默认值为 `["txt", "json", "jsonl"]`。后端自身生成的元数据和分桶缓存 JSON 始终被排除，包括使用已有文件列表重新启动时。

### `data_generator`

仅适用于 `dataset_type: "caption"`（单数）。此可选对象在图像、文本嵌入和 VAE 缓存之前，为每条描述在**每个**指定分辨率生成一张 PNG 及配套文本。生成的数据集使用普通图像训练，无需蒸馏器。未配置此对象的描述数据集仍需要能够处理描述的蒸馏器。

- `resolutions`（必填）：非空 `WIDTHxHEIGHT` 字符串列表，宽高均为 32 的倍数。每个分辨率生成 `<id>-generated-<resolution>` 数据集，以原生短边像素尺寸训练并关闭裁剪。原数据集的 `probability` 平分至各分辨率。
- `batch_size`（默认 `1`）：生成批量大小，与训练批量无关。加速器显存不足时，将该分辨率失败批量减半，并使用相同种子重试同一批样本。成功的批量上限记录在生成清单中。批量为一时仍显存不足，或出现其他错误，将停止生成。
- `num_inference_steps`（默认 `40`）、`guidance_scale`（默认 `1.0`）、`seed`（默认 `0`）：推理设置。Qwen Image 将引导映射至 `true_cfg_scale`；大于一时使用空负面提示词，验证引导设置不会覆盖此值。
- `output_dir`（可选）：默认 `cache_dir/generated-captions/<id>`。输出按配置指纹存储，重启时复用。指纹包含描述、推理设置、解析后的 Hub 修订版本及本地权重文件大小和修改时间。生成期间不要修改模型文件。描述、模型或推理设置变化会创建独立缓存，批量大小变化不会。

生成时禁用适配器并使用基础模型，仅释放为预处理加载的变换器，不修改原始描述。生成需要单进程准备运行；多进程运行中的 `data_generator` 会在读取描述前被拒绝。分布式训练时，请将生成目录配置为普通 `image` 数据集，每个分辨率一个数据集，设置 `caption_strategy: "textfile"`、`crop: false`、`resolution_type: "pixel"`，并将 `resolution` 设为该桶的短边像素数。当所有训练数据集都在检查点中记录已消费批次的位置时，描述数据集可以使用 `dataloader_prefetch: true`。这包括描述数据集、Webshart 原生调度，以及保存已消费批次位置的传统图像、视频和音频采样器。修改描述列表、分辨率或数据集拓扑需要开始新的训练；复用生成缓存并不意味着此类检查点恢复兼容。

本地描述发现要求生成输出目录位于源 `instance_data_dir` 之外；目录重叠会在扫描前被拒绝。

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

- **仅适用于 `dataset_type=text_embeds`**
- 设为 `true` 时，该文本嵌入数据集会作为 SimpleTuner 的文本嵌入缓存位置（例如验证提示词嵌入）。由于它们不与图像数据配对，需要明确的存储位置。

### `cache_dir`

- **仅适用于 `dataset_type=text_embeds` 与 `dataset_type=image_embeds`**
- **说明:** 指定该数据集嵌入缓存文件的存储位置。`text_embeds` 写入文本编码器输出，`image_embeds` 存放 VAE 潜变量。
- **注记:** 这与主图像/视频数据集上的 `cache_dir_vae` 不同，后者用于指定其 VAE 缓存位置。

### `train_batch_size`

对于图像和视频数据集，单个正整数适用于所有分辨率。若要在高分辨率下减小批大小，可将 `"resolution": [512, 1024]` 与 `"train_batch_size": [8, 2]` 搭配使用。这样，分辨率为 512 时每批使用 8 个样本，1024 时使用 2 个。两个列表的长度必须相同，按顺序一一对应。重复的分辨率也要计入长度，并指定相同的批大小。在 WebUI 的 **Sampling → Batch Size** 中输入 `8, 2`。

- **训练行为:** 独立采样的主要数据集（`image`、`video`、`audio`、`caption`、`text`、`decision`）使用解析后的值作为训练微批大小。`conditioning` 是配对的辅助数据；其解析值仍可用于确定元数据 bucket 的大小，但不会生成独立的训练微批，也不会单独计入优化器更新的样本总数。
- **说明:** 为此数据集覆盖全局 `--train_batch_size`。对于主要数据集，解析后的值控制采样器微批大小、bucket 大小以及每次被选中时的即时样本数；对于 `conditioning`，它只影响元数据和 bucket 准备。不设置时使用全局值。
- **梯度累积:** 一个累积窗口可以选中解析后微批大小不同的数据集。一次优化器更新的全局样本总数，是所有累积微步和所有数据并行 rank 上实际本地微批大小之和；被选中且没有覆盖值的数据集在对应 rank 上使用全局默认值。
- **全局参考值:** 训练器级学习率缩放，以及其他必须使用单个固定批大小的静态配置或报告，仍以全局 `--train_batch_size` 为准。因此，混用数据集覆盖值时，常用的全局/有效批大小公式只是配置参考值，并不表示每次优化器更新的准确样本数。
- **梯度检查点:** 梯度检查点不改变批大小的计算方式。
- **默认值:** 回退到训练器的 `--train_batch_size` 参数。

### `write_batch_size`

- **仅适用于 `dataset_type=text_embeds`**
- **说明:** 单次批量写入的文本嵌入数量。数值越大写入吞吐越高，但内存占用也更高。
- **默认值:** 回退到训练器的 `--write_batch_size` 参数（通常为 128）。

### `text_encoder_batch_size`

- **仅适用于 `dataset_type=text_embeds`**
- **说明:** 预计算未缓存的文本嵌入时，每次文本编码器 forward 编码的 caption 数量。较大的值可提高吞吐，但会占用更多 VRAM。
- **默认值:** 回退到训练器的 `--text_encoder_batch_size` 参数（默认 1）。

### `text_cache_ondemand`

- **仅适用于 `dataset_type=text_embeds`**
- **取值:** `true` | `false`
- **说明:** 跳过完整的文本嵌入预计算。已有条目会从该缓存读取；缺失的嵌入会在训练或验证时编码并写入缓存。
- **注记:** 分配到该 `text_embeds` 后端的所有图像或视频数据集都会继承此行为。如需为部分源数据集使用不同的缓存行为，请创建另一个 `text_embeds` 后端，并通过源数据集的 `text_embeds` 字段进行分配。

### `text_cache_encode_only`

在 `text_embeds` 后端启用此布尔选项可逐训练批次在线编码文本。编码器跳过嵌入文件的读写，包括已有条目。默认值为 `false`。预计算时请使用单独的可写 Local 或 AWS 文本嵌入后端。

### `text_cache_use_listing`

在 AWS `text_embeds` 后端中，将 `text_cache_use_listing` 设置为 `true`，可在离线预处理之前为缓存前缀下的现有对象建立索引。这适用于缓存已基本填满的情况。列表会流式写入运行输出目录中的临时 SQLite 文件。共享输出目录的工作进程会复用同一存储的索引。列表中未出现的键会直接查询对象。请保留此前缀下的现有对象，直到预处理完成。默认值为 `false`。

### `text_cache_disable`

- **仅适用于 `dataset_type=text_embeds`**
- **取值:** `true` | `false`
- **说明:** 读取已有文本嵌入，但不写入新编码的嵌入。缺失条目会在训练或验证时编码，因此该选项隐含启用 `text_cache_ondemand`。
- **注记:** 全局 `--text_cache_disable` 会应用于所有文本缓存。当全局选项为 false 且仅需禁止部分 `text_embeds` 后端写入时，请使用此后端选项。

### `text_embeds`

在源数据集中填写其 `text_embeds` 存储的 `id`。省略时使用默认存储。模型需要编码文本时，图像、视频、音频、字幕和条件数据集均可指定该字段。

### `image_embeds`

- **仅适用于 `dataset_type=image`**
- 未设置时，VAE 输出将存放在图像后端。也可设置为某个 `image_embeds` 数据集的 `id`，将 VAE 输出存放到该位置。用于将 image_embeds 数据集与图像数据关联。

### `conditioning_image_embeds`

- **适用于 `dataset_type=image` 与 `dataset_type=video`**
- 当模型报告 `requires_conditioning_image_embeds` 时，将其设置为某个 `conditioning_image_embeds` 数据集的 `id`，用于存储条件图像嵌入缓存（例如 Wan 2.2 I2V 的 CLIP 视觉特征）。若未设置，SimpleTuner 默认写入 `cache/conditioning_image_embeds/<dataset_id>`，确保不与 VAE 缓存冲突。
- 需要这些嵌入的模型必须通过主流程暴露图像编码器。如果模型无法提供编码器，预处理将会提前失败，而不会静默生成空文件。

#### `cache_dir_conditioning_image_embeds`

- **可选：覆盖条件图像嵌入缓存的保存位置。**
- 当你希望将缓存固定到特定文件系统，或使用专用远程后端（`dataset_type=conditioning_image_embeds`）时设置。省略时将自动使用上述默认路径。

#### `conditioning_image_embed_batch_size`

- **可选：覆盖生成条件图像嵌入时的批大小。**
- 未显式设置时，默认使用 `conditioning_image_embed_batch_size` 训练器参数或 VAE 批大小。

### 音频数据集配置（`dataset_type=audio`）

音频后端支持专用 `audio` 块，使元数据与分桶计算基于时长进行处理。示例：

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

当所有启用的媒体数据集都使用 `dataset_type: "audio"` 时，带有 `SUPPORTS_FAKE_VIDEO_STREAM` 的视频模型会自动进入纯音频训练。
LTX-2 使用原生纯音频分支；MiniMax-H3 在打包序列中为每个 latent frame 保留一个伪视频空间 token，并屏蔽视频 loss。
标准 LoRA 会自动选择 `AUDIO_LORA_TARGET`，但显式设置的 `peft_lora_target_modules` 仍然优先。

- **`bucket_strategy`** – 当前默认是 `duration`，会将片段截断到等间隔桶中，使每 GPU 的采样符合批次计算。
- **`duration_interval`** – 以秒为单位的分桶舍入（未设置时默认 **3**）。例如设为 `15` 时，77 秒的片段会归入 75 秒桶。这样可防止单个超长片段占用过多桶，并强制截断到统一间隔。
- **`max_duration_seconds`** – 超过此时长的片段在元数据发现时会被完全跳过，避免异常长的音轨占用桶。
- **`truncation_mode`** – 规定对齐到桶间隔时保留片段的哪一部分。可选：`beginning`、`end`、`random`（默认：`beginning`）。
- **`audio_only`** – 纯音频模式的兼容性 override；纯音频配置会为 LTX-2 和 MiniMax-H3 自动启用。
- **`target_resolution`** – 旧版 override；自动伪视频流使用模型的最小 token 几何。
- 标准音频设置（声道数、缓存目录）会直接映射到 `simpletuner.helpers.data_backend.factory` 创建的运行时音频后端。刻意避免 padding——片段被截断而不是延长，以保持与 ACE-Step 等扩散训练器的行为一致。

#### S2V 训练的音频配置

`audio` 块可以放在**视频**数据集上，以自动从视频文件中提取音频。对于需要 S2V（Sound-to-Video）训练的模型（如 Wan S2V），此块会自动注入。对于支持但不强制要求音频的模型（如 LTX-2），必须显式添加 `audio` 部分来启用——不添加时，仅训练视频，音频损失会自动屏蔽。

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

这会自动创建一个 `my-videos_audio` 数据集并通过 `s2v_datasets` 进行关联。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `audio.auto_split` | bool | true | 从视频文件自动生成音频数据集。当存在 `audio` 部分时默认为 true。对于要求 S2V 的模型，即使没有 `audio` 部分也默认为 true。 |
| `audio.source_from_video` | bool | false | （自动设置）表示音频从视频中提取 |
| `audio.sidecar_match` | `stem` / `relative_path` | `stem` | 在音频根目录中按视频文件名匹配，或按相对于视频根目录的路径匹配。适用于独立的音频伴随文件。 |
| `audio.allow_zero_audio` | bool | false | 为没有音频流的视频生成全零音频 |
| `audio.audio_only` | bool | false | 兼容性 override；纯音频数据集配置会为 LTX-2 和 MiniMax-H3 自动启用此模式 |
| `audio.target_resolution` | int | null | 旧版 override；自动伪视频流使用模型系列的最小 token 几何 |
| `audio.sample_rate` | int | 16000 | 音频提取的目标采样率 |
| `audio.channels` | int | 1 | 音频声道数（1=单声道，2=立体声） |
| `audio.bucket_strategy` | string | "duration" | 音频样本的分桶策略 |
| `audio.duration_interval` | float | 3.0 | 分桶的时长间隔（秒） |
| `audio.max_duration_seconds` | float | null | 最大音频时长（超过则跳过） |
| `audio.truncation_mode` | string | "beginning" | 如何截断过长音频："beginning"、"end"、"random" |

### 音频字幕（Hugging Face）
对 Hugging Face 音频数据集，可以指定哪些列用于组成字幕（提示词），以及哪一列包含歌词：
```json
{
  "config": {
      "audio_caption_fields": ["prompt", "tags"],
      "lyrics_column": "lyrics"
  }
}
```
*   `audio_caption_fields`: 合并多个列形成文本提示词（供文本编码器使用）。
*   `lyrics_column`: 指定歌词列（供歌词编码器使用）。

在元数据发现阶段，加载器会记录每个文件的 `sample_rate`、`num_samples`、`num_channels` 和 `duration_seconds`。CLI 的分桶报告现在以 **samples** 而非 **images** 表示，空数据集诊断将列出当前 `bucket_strategy`/`duration_interval`（以及任何 `max_duration_seconds` 限制），方便你无需深入日志即可调整。

### `type`

- **取值:** `aws` | `local` | `memory` | `csv` | `huggingface` | `webshart`
- **说明:** 决定此数据集所用的存储后端（本地、内存、csv 或云）。

### 内存（tmpfs 和 RAM disk）后端

`type: "memory"` 使用 `MemoryDataBackend`，它是由 Linux tmpfs 或 macOS 原生 RAM disk 支持的 `LocalDataBackend` 子类。它仅适用于 `dataset_type: "text_embeds"` 或 `dataset_type: "image_embeds"` 的缓存存储条目；主要图像、视频、音频、conditioning 和评估数据集不能使用它。SimpleTuner 会挂载一个独立的空文件系统，并在配置的 `cache_dir` 存在时将其复制进去。运行期间的读写使用内存中的副本，并在释放时丢弃；更改不会同步回 `cache_dir`。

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

- `memory_filesystem_path`：可选的空挂载目录。默认位于操作系统临时目录下的 `simpletuner-memory/<dataset id>`。此路径与 `cache_dir` 不得重叠，也不能互相包含。
- `memory_filesystem_size`：内存文件系统容量，例如 `512G`。在 Linux 上可选，将使用系统 tmpfs 默认值，并接受 `80%` 等百分比。在 macOS 上为必填项，且必须是字节大小而非百分比；SimpleTuner 会将其转换为 `hdiutil` 所需的 512 字节扇区数。
- `memory_filesystem_sudo`：仅限 Linux。设为 `true` 时通过 `sudo -n` 执行 `mount` 和 `umount`。以 root 身份运行时应保持 `false`。启用时必须预先配置免密码、非交互式 sudo。macOS RAM disk 无需此选项，使用 `hdiutil` 和 `diskutil`。

内存后端要求 Linux 或 macOS，并需要足够的 RAM 或 swap 来容纳现有缓存以及训练期间写入的所有嵌入。它适合在大内存系统上解决大型 latent 或文本嵌入缓存的重复读取瓶颈。预加载现有缓存会增加启动时间；若要从空缓存开始，请使用空的或不存在的 `cache_dir`。

### `conditioning_type`

- **取值:** `controlnet` | `mask` | `reference_strict` | `reference_loose`
- **说明:** 指定 `conditioning` 数据集的条件类型。
  - **controlnet**: 控制信号训练的 ControlNet 条件输入。
  - **mask**: 修补训练用的二值掩码。
  - **reference_strict**: 严格像素对齐的参考图像（如 Qwen Edit 等编辑模型）。
  - **reference_loose**: 宽松对齐的参考图像。
- **Flow-DPO 说明:** `reference_strict` 也由 [Flow-DPO](experimental/FLOW_DPO.zh.md) 使用，为每个 preferred 训练样本提供 rejected/lose 图像 latent。

### `source_dataset_id`

- **仅适用于 `dataset_type=conditioning`** 且 `conditioning_type` 为 `reference_strict`、`reference_loose` 或 `mask`
- **说明:** 将条件数据集与其源图像/视频数据集关联以保证像素对齐。设置后，SimpleTuner 会复制源数据集的元数据以确保条件图像与目标对齐。
- **注记:** 严格对齐模式必需；宽松对齐为可选。

### `conditioning_data`

- **取值:** 条件数据集的 `id` 或 `id` 数组
- **说明:** 如 [ControlNet 指南](CONTROLNET.md) 所述，可通过该选项将 `image` 数据集与 ControlNet 或图像掩码数据配对。
- **注记:** 如果有多个条件数据集，可指定 `id` 数组。训练 Flux Kontext 时，可在条件之间随机切换或拼接输入，用于更高级的多图像合成任务。
- **Flow-DPO:** 使用 [`--distillation_method=flow_dpo`](experimental/FLOW_DPO.zh.md) 时，在这里配对一个 `reference_strict` conditioning 数据集。

### `data_transforms`

- **取值:** 一个 transform 对象，或 transform 对象数组
- **说明:** 在常规 dataloader 设置开始前，把源数据集展开为一个或多个生成的训练数据集。除非 transform 明确要求克隆元数据，生成的数据集会被当作普通主训练数据集处理。
- **音频 identity transfer:** `{"task": "identity_transfer", "method": "rvc"}` 可用于 `dataset_type: "audio"` 后端。它会为声音身份迁移准备生成音频 split，并在输出目录中缓存 voice artifacts 和生成文件。参见 [Voice Cloning Data Transforms](experimental/VOICE_CLONING.zh.md)。
- **Identity data:** 要转换的音乐放在音频 backend 的 `instance_data_dir`，目标声音示例放在 `model.identity_data_dir`，生成 split 路径放在 `target.instance_data_dir`。
- **Stem 调试:** 设置 `model.identity_stem_debug_dir` 可以保留 RVC 训练实际使用的分离后 identity `vocals.wav` 和 `no_vocals.wav` 预览。当输出听起来像把乐器也学进声音时，用它检查分离结果。
- **状态:** 实验性实现包含缓存 manifest 检查、通过 `huggingface-hub-rvc` artifact layout 进行 Hub artifact 复用/上传、DDP 感知的启动 sharding、本地 RVC 日志，以及一个紧凑的 SimpleTuner voice-transfer 训练/转换器。Full-song remix 模式使用 Demucs 分离人声；vocal-stem 模式不需要分离。

### `instance_data_dir` / `aws_data_prefix`

- **Local:** 文件系统中的数据路径。
- **AWS:** 存储桶中的 S3 前缀。`aws_data_prefix` 可以是单个前缀字符串，也可以是字符串列表，用于扫描同一 bucket 中的多个前缀。

### `caption_strategy`

- **textfile** 要求 image.png 旁边有 image.txt，包含一个或多个用换行分隔的字幕。这些图像+文本对**必须位于同一目录**。
- **instanceprompt** 需要提供 `instance_prompt`，并仅使用该值作为集合中每张图片的字幕。
- **filename** 使用转换和清理后的文件名作为字幕，例如将下划线替换为空格。
- **parquet** 从包含其他图像元数据的 parquet 表中提取字幕。通过 `parquet` 字段配置。参见 [Parquet caption strategy](#parquet-caption-strategy-json-lines-datasets)。
- **webshart** 从 Webshart shard metadata 中提取字幕，并要求 `type: "webshart"` 与 `metadata_backend: "webshart"`。

`textfile` 与 `parquet` 都支持多字幕：
- textfile 以换行拆分，每行作为一个字幕。
- parquet 表的字段可以是可迭代类型。

**结构化 JSON 描述。** 如果整条描述是一个 JSON 对象，且 `high_level_description` 字段的值为字符串，SimpleTuner 会根据所支持的 T5 XXL、UMT5、Qwen、Gemma 和 Mistral 编码器的输入上限调整其长度。特殊 token 和提示词模板也计入上限。未超出上限的描述保留原始格式。超出上限时，SimpleTuner 会先去掉多余空白，再按需依次移除元数据、风格细节和完整的场景元素，最后才缩短描述文本。如果连仅含空描述的 JSON 对象也放不下，编码会报错。即使模型同时使用 T5 或 Qwen，CLIP 的输入处理方式也保持不变。

### `disable_multiline_split`

- 当设为 `true` 时，阻止字幕文本文件按换行符拆分为多个字幕变体。
- 适用于包含有意换行的字幕，希望保持为单一字幕的情况。
- 默认值: `false`（按换行符拆分字幕）

### `caption_shuffle`

生成基于标签的字幕的确定性打乱变体，用于数据增强。这有助于模型学习标签顺序不重要，并减少对特定标签序列的过拟合。

**配置：**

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

**参数：**

- `enable` (bool): 是否启用字幕打乱。默认: `false`
- `count` (int): 每个字幕生成的打乱变体数量。默认: `1`
- `seed` (int): 确定性打乱的种子。如果未指定，使用全局 `--seed` 值。
- `split_on` (string): 将字幕拆分为标签的分隔符。选项: `comma`、`space`、`period`。默认: `comma`
- `position_start` (int): 保持前 N 个标签在原始位置（适用于保持主题/风格标签在前）。默认: `0`
- `include_original` (bool): 是否在打乱变体中包含未打乱的原始字幕。默认: `true`

**示例：**

使用 `split_on: "comma"`、`position_start: 1`、`count: 2`：

- 原始: `"dog, running, park, sunny day"`
- 结果: `["dog, running, park, sunny day", "dog, park, sunny day, running", "dog, sunny day, running, park"]`

第一个标签"dog"保持固定，其余标签被打乱。

**注意：**

- 打乱在文本嵌入预缓存期间应用，因此所有变体一次性计算完成。
- 训练期间，每个样本随机选择一个变体。
- 如果字幕的标签数少于 `position_start + 2`，则跳过打乱（没有可以有意义地打乱的内容）。
- 当 `include_original: false` 但无法打乱时，原始字幕仍会被包含并显示警告。

### `metadata_backend`

- **取值:** `discovery` | `parquet` | `huggingface` | `webshart`
- **说明:** 控制 SimpleTuner 在数据集准备阶段如何获取图像尺寸和其他元数据。
  - **discovery**（默认）: 扫描实际图像文件读取尺寸。适用于任何存储后端，但大数据集可能较慢。
  - **parquet**: 从 parquet/JSONL 文件的 `width_column` 与 `height_column` 读取尺寸，跳过文件访问。参见 [Parquet caption strategy](#parquet-caption-strategy-json-lines-datasets)。
  - **huggingface**: 使用 Hugging Face 数据集提供的元数据。参见 [Hugging Face Datasets Support](#hugging-face-datasets-support)。
  - **webshart**: 使用 Webshart shard metadata，包括逻辑样本级 aspect bucket 与 captions，无需扫描图像字节。
- **注记:** 使用 `parquet` 时必须配置包含 `width_column` 与 `height_column` 的 `parquet` 块。这能显著提升大型数据集的启动速度。

### `metadata_update_interval`

- **取值:** 整数（秒）
- **说明:** 训练期间刷新数据集元数据的频率（秒）。适用于长时间训练中可能变化的数据集。
- **默认值:** 回退到训练器的 `--metadata_update_interval` 参数。

### 裁剪选项

这两个选项默认关闭，需要 TrainingSample 0.5 或更高版本。更改后请重建已有的发现阶段元数据。在数据集查看器中打开图像，选择 **Inspect pixels** 可查看原始网格、纯色和接近白色或黑色的像素比例。

- `align_pixel_grid` 在像素训练或 VAE 编码前按原始比例保留完整网格单元。在样本元数据中指定 `pixel_size`，或使用两个轴都有精确重复颜色边界的图像。选择居中或随机裁剪，目标宽高须为单元边长的整数倍。不支持缩放、无法确定的网格或不完整的单元。参考图必须与源图使用相同的画布。
- `exclude_uniform_images` 跳过所有像素 RGB 值完全相同的目标图，不删除文件。发现阶段检查解码后的像素。Webshart 需要显式指定 `sampling_policy`，加载批次时会在同一进程内替换被排除的行，可能重复使用合格样本。白色和黑色比例的限制独立生效。
- 使用按像素大小进行条件控制的 HDiT+ 时，可为图像数据集设置正整数 `pixel_size`。样本自身的标签优先。普通图像设为 `1` 即可正常缩放，且不产生单元格内的方差惩罚。更大的值指定正方形单元格的边长（以原图像素为单位），需要按原始比例裁剪。省略此设置时会自动检测无标签图像的网格。
- `crop`: 启用或禁用图像裁剪。
- `crop_style`: 选择裁剪方式（`random`、`center`、`corner`、`face`）。
- `crop_aspect`: 选择裁剪纵横比（`closest`、`random`、`square` 或 `preserve`）。
- `crop_aspect_buckets`: 当 `crop_aspect` 为 `closest` 或 `random` 时，从该列表中选择桶。默认可用全部桶（允许无限放大）。只有在从浮点数比例列表中以 `random` 方式选择时，才会使用 `max_upscale_threshold` 筛选候选桶。

### `resolution`

使用单个数字或数字字符串时，数据集 ID 保持不变。要以多种分辨率训练同一份数据，请将 `resolution` 设为非空列表。在 WebUI 中，用英文逗号分隔各个值，例如 `768, 1024`。所有值共用同一个 `resolution_type`，例如选择 `area` 时可填 `[0.5, 1.0]`。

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

此配置按顺序创建 `photos-768` 和 `photos-1024`，继承其余设置，VAE 缓存分别存放在 `cache/vae/photos/768` 和 `cache/vae/photos/1024`。重复值只生效一次。即使列表只有一个值，ID 也会带上后缀。可用 `cache/vae/{resolution}/photos` 指定分辨率在路径中的位置。`text_embeds` 和 `image_embeds` 保持共享。使用配对条件数据时，请为两个条目设置相同的列表，并引用原始条件数据集 ID。

在此示例中，将 `cache_file_suffix` 设为 `buckets` 会生成 `buckets-768` 和 `buckets-1024`。可用 `{resolution}` 指定分辨率在后缀中的位置。使用 S3 时，请将 `cache_dir_vae` 设为相对于存储桶的前缀。如果 `aws_data_prefix` 列出了多个源前缀，分桶索引和元数据会保存在第一个前缀下。VAE 缓存键会保留各自的源前缀，以区分同名文件。

- **resolution_type=area:** 最终图像尺寸按百万像素数确定，这里 1.05 对应 1024^2（1024x1024）左右的总像素面积，约 1_050_000 像素。
- **resolution_type=pixel_area:** 与 `area` 类似，但以像素而非百万像素计。这里设为 1024 时，对应 1024^2（1024x1024）左右的总像素面积，约 1_050_000 像素。
- **resolution_type=pixel:** 最终图像尺寸由较短边为该值来决定。

> **注记**: 图像是否被放大、缩小或裁剪，取决于 `minimum_image_size`、`maximum_target_size`、`target_downsample_size`、`crop` 和 `crop_aspect` 的设置。

### `minimum_image_size`

- 尺寸低于该值的图像将被**排除**在训练之外。
- 当 `resolution` 以百万像素计量（`resolution_type=area`）时，这里也应使用百万像素单位（例如 `1.05` 以排除 1024x1024 **面积**以下的图像）。
- 当 `resolution` 以像素计量时，请使用相同单位（例如 `1024` 以排除短边小于 1024px 的图像）。
- **建议:** 除非想承担低质量放大图像的风险，否则应将 `minimum_image_size` 设为 `resolution`。

### `minimum_aspect_ratio`

- **说明:** 图像的最小纵横比。低于该值的图像将被排除。
- **注记**: 若排除数量过多，训练器在启动时可能会尝试扫描并分桶，从而浪费时间。

> **注记**: 一旦数据集的纵横比与元数据列表建立完成，使用 `skip_file_discovery="vae aspect metadata"` 可避免启动时扫描，节省大量时间。

### `maximum_aspect_ratio`

- **说明:** 图像的最大纵横比。高于该值的图像将被排除。
- **注记**: 若排除数量过多，训练器在启动时可能会尝试扫描并分桶，从而浪费时间。

> **注记**: 一旦数据集的纵横比与元数据列表建立完成，使用 `skip_file_discovery="vae aspect metadata"` 可避免启动时扫描，节省大量时间。

### `conditioning`

- **取值:** 条件配置对象数组
- **说明:** 从源图像自动生成条件数据集。每种条件类型都会创建一个独立数据集，可用于 ControlNet 等条件训练任务。
- **注记:** 指定后，SimpleTuner 会自动创建 ID 类似 `{source_id}_conditioning_{type}` 的条件数据集。

每个条件对象可包含:
- `type`: 要生成的条件类型（必需）
- `params`: 类型特定参数（可选）
- `captions`: 生成数据集的字幕策略（可选）
  - 可为 `false`（无字幕）
  - 单个字符串（作为所有图像的 instance prompt）
  - 字符串数组（每张图随机选取）
  - 省略时使用源数据集字幕

#### 可用的条件类型

##### `superresolution`
生成用于超分辨率训练的低质量图像版本：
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
为成对条件数据集生成 SDR/参考条件图像。默认的 `rec709` transform 会对已是 Rec.709 SDR 的输入做归一化和裁剪，与 LTX-2 HDR IC-LoRA 的参考条件路径一致：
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
当解码后的源值是线性值且需要显示用 SDR 代理图像时，请使用 `transform: "srgb"`。仅在明确需要 LogC3 编码样本时使用 `transform: "logc3"`（或 `logc3_sdr` 别名）。`input_scale` 会在 exposure 前应用，适用于解码后的值需要归一化的情况。此生成器目前仅处理 SimpleTuner 图像后端可以解码的图像样本。

##### `jpeg_artifacts`
为伪影去除训练生成 JPEG 压缩伪影：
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
使用 DPT 模型生成深度图：
```json
{
  "type": "depth_midas",
  "model_type": "DPT"
}
```
**注记:** 深度生成需要 GPU，并在主进程中运行，可能比基于 CPU 的生成器更慢。

##### `random_masks` / `inpainting`
为修补训练生成随机掩码：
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
生成 Canny 边缘检测图：
```json
{
  "type": "canny",
  "low_threshold": 100,
  "high_threshold": 200
}
```

关于如何使用这些条件数据集的更多信息，请参见 [ControlNet 指南](CONTROLNET.md)。

#### 示例

##### 视频数据集

视频数据集应为包含（例如 mp4）视频文件的文件夹，并使用常规字幕存储方式。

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

- 在 `video` 子部分中可设置以下键：
  - `num_frames`（可选，int）是用于训练的帧数。
    - 在 25 fps 下，125 帧约等于 5 秒视频，是标准输出，应作为目标。
  - `min_frames`（可选，int）指定用于训练的最短视频长度。
    - 该值应至少等于 `num_frames`，未设置时会与其相同。
  - `max_frames`（可选，int）指定用于训练的最长视频长度。
  - `is_i2v`（可选，bool）指定数据集中是否进行 i2v 训练。
    - LTX 默认设置为 True，但你可以禁用。
  - `bucket_strategy`（可选，string）指定视频分桶方式：
    - `aspect_ratio`（默认）：仅按空间纵横比分桶（如 `1.78`、`0.75`）。行为与图像数据集相同。
    - `resolution_frames`：按分辨率与帧数以 `WxH@F` 格式分桶（如 `1920x1080@125`）。适用于分辨率与时长变化较大的数据集。
  - `frame_interval`（可选，int）：当使用 `bucket_strategy: "resolution_frames"` 时，帧数会向下舍入到该值的最近倍数。应设置为模型要求的帧数因子（某些模型要求 `num_frames - 1` 可被某值整除）。

**自动帧数调整:** SimpleTuner 自动调整视频帧数以满足特定的模型约束。例如，LTX-2 要求帧数满足 `frames % 8 == 1`（如 49、57、65、73、81 等）。如果你的视频帧数不同（如 119 帧），会自动调整至最近的有效帧数（如 113 帧）。调整后短于 `min_frames` 的视频会被跳过并显示警告信息。此自动调整可防止训练错误，无需任何配置。

**注记:** 当使用 `bucket_strategy: "resolution_frames"` 且设置 `num_frames` 时，会得到单一帧桶，且短于 `num_frames` 的视频会被丢弃。若希望更多帧桶且减少丢弃，请取消设置 `num_frames`。

混合分辨率视频数据集使用 `resolution_frames` 分桶的示例：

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

此配置将创建诸如 `1280x720@100`、`1920x1080@125`、`640x480@75` 等桶。视频按训练分辨率与帧数（向最近的 25 帧舍入）分组。


##### Configuration
```json
{
    "minimum_image_size": 1024,
    "resolution": 1024,
    "resolution_type": "pixel"
}
```
##### Outcome
- 短边小于 **1024px** 的图像会被完全排除出训练。
- `768x1024` 或 `1280x768` 会被排除，但 `1760x1024` 和 `1024x1024` 不会。
- 因为 `minimum_image_size` 等于 `resolution`，不会进行上采样。

##### Configuration
```json
{
    "minimum_image_size": 1024,
    "resolution": 1024,
    "resolution_type": "pixel_area"
}
```
##### Outcome
- 图像的总面积（宽 * 高）小于最小面积（1024 * 1024）时会被排除。
- 例如 `1280x960` 的面积 `(1280 * 960)` 大于 `(1024 * 1024)`，因此**不会**被排除。
- 因为 `minimum_image_size` 等于 `resolution`，不会进行上采样。

##### Configuration
```json
{
    "minimum_image_size": 0,
    "resolution": 1024,
    "resolution_type": "pixel",
    "crop": false
}
```

也可以省略 `minimum_image_size`。

##### Outcome
- 图像将保持纵横比并缩放到短边 1024px。
- 不会因尺寸而排除图像。
- 小图会通过简单的 `PIL.resize` 方法上采样，效果不佳。
  - 建议在开始训练前使用你选定的超分工具手动放大，避免自动上采样。

### `maximum_image_size` 与 `target_downsample_size`

除非同时设置 `maximum_image_size` 与 `target_downsample_size`，否则图像不会在裁剪前调整大小。也就是说，`4096x4096` 图像会直接裁剪成 `1024x1024`，这可能不理想。

- `maximum_image_size` 指定开始缩放的阈值。超过该值的图像会在裁剪前下采样。
- `target_downsample_size` 指定重采样后、裁剪前的图像大小。

#### 示例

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
- 像素面积大于 `(1536 * 1536)` 的图像会在保持原始纵横比的情况下缩放到约 `(1280 * 1280)` 的面积
- 最终图像会被随机裁剪到 `(1024 * 1024)` 的像素面积
- 适合对 2000 万像素等高分辨率数据集训练，在裁剪前先显著缩小，避免裁剪时丢失过多场景上下文（比如只裁到人物背后的瓷砖或模糊背景）

### `max_upscale_threshold`

启用 `crop`、将 `crop_aspect` 设为 `random`，并提供由浮点数构成的纵横比列表时，SimpleTuner 会筛选候选桶。目标宽度和高度分别不超过原始对应尺寸的 `1 + max_upscale_threshold` 倍时，才会保留该桶。设为 `0.2` 允许每个方向最多放大 20%。默认值 `null` 保留所有候选桶。

加权随机桶、`closest` 和其他裁剪模式会跳过此筛选。有有效的裁剪元数据时，SimpleTuner 会复用这些数据。如果筛选后没有候选桶，SimpleTuner 会改用方形裁剪，仍可能超过阈值。

#### 示例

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
- 配置的三个桶都可供选择。如果选中方形桶，256×256 的图像会放大至 1024×1024。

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
- 对于 850×850 的图像，目标各边最多为 1020 像素。三个桶都要求高度为 1024 像素，因此 SimpleTuner 会改用 1024×1024 的方形裁剪。
- 对于 854×854 的图像，目标各边最多为 1024.8 像素。`1.0`（1024×1024）和 `0.5`（512×1024）两个桶能通过筛选。`2.0`（2048×1024）超过宽度上限。

---

### `prepend_instance_prompt`

- 启用后，所有字幕都会在开头加入 `instance_prompt` 的值。

### `only_instance_prompt`

- 除 `prepend_instance_prompt` 外，还会将数据集中所有字幕替换为单一短语或触发词。

### `timestep_sampling_offset`

- 将该数据集的流匹配（flow-matching）时间步采样偏移到更高或更低的噪声水平。作用于默认的 logit-normal（sigmoid）调度。
- **负值**会使采样偏向低噪声时间步，让训练聚焦于精细细节（如特写或纹理密集的数据）；**正值**会偏向高噪声时间步，聚焦于整体结构（如全身或构图密集的数据）。
- 该值会加到 sigmoid 前的正态采样上；常用幅度通常在 `-1.0` 到 `1.0` 之间。默认为 `0.0`（无偏置，与原始行为完全一致）。
- 由于每个 batch 都取自单一数据集，请按语义粒度将图像分到不同数据集，并为每个数据集分别设置 `timestep_sampling_offset`。

### `repeats`

- 指定一个 epoch 内数据集中所有样本被看到的次数。用于加强小数据集影响力或最大化 VAE 缓存对象利用率。
- 若有 1000 张图像的数据集与 100 张图像的数据集，通常会给后者设置 **9 或更高** 的 repeats，使其总采样量达到 1000。

> ℹ️ 该值与 Kohya 脚本中的同名选项行为不同，在 Kohya 中 1 表示不重复，**而在 SimpleTuner 中 0 表示不重复**。从 Kohya 配置值减去 1 即可得到 SimpleTuner 的等效值，因此计算 `(dataset_length + repeats * dataset_length)` 会得到 **9**。

#### 多 GPU 训练与数据集规模

使用多 GPU 训练时，数据集必须足以满足**有效批大小**，计算如下：

```
effective_batch_size = 数据集 train_batch_size × num_gpus × gradient_accumulation_steps
```

这是每个数据集的 bucket 大小要求。它不表示一个累积窗口会选中所有已配置的数据集，也不表示混合不同微批大小时一次优化器更新的准确样本数。

例如，4 张 GPU、数据集 `train_batch_size=4`、`gradient_accumulation_steps=1` 时，每个纵横比桶至少需要 **16 个样本**（应用 repeats 后）。

**重要:** 若数据集配置导致可用批次数为 0，SimpleTuner 会报错。错误信息将显示：
- 当前配置值（批大小、GPU 数、repeats）
- 样本不足的纵横比桶
- 每个桶所需的最小 repeats
- 建议的解决方案

##### 自动数据集超订

当数据集小于有效批大小时，可使用 `--allow_dataset_oversubscription` 标志自动调整 `repeats`（见 [OPTIONS.md](OPTIONS.md#--allow_dataset_oversubscription)）。

启用后，SimpleTuner 将：
- 为每个样本不足的 aspect bucket 计算所需的最小 repeats
- 只填充这些 bucket 以满足有效批大小
- 记录一条警告日志说明调整
- **尊重手动设置的 repeats** —— 若在数据集配置中显式设置了 `repeats`，则跳过自动调整

在以下场景尤其有用：
- 训练小数据集（< 100 张）
- 使用较多 GPU 但数据集较小
- 试验不同 batch 大小时不想反复修改数据集配置

**示例场景：**
- 数据集：25 张
- 配置：8 GPU，`train_batch_size=4`，`gradient_accumulation_steps=1`
- 有效批大小：需要 32 个样本
- 不启用超订：报错
- 启用 `--allow_dataset_oversubscription`：自动将 repeats 设为 1（25 × 2 = 50 样本）

### `max_num_samples`

- **描述：** 限制数据集的最大样本数。设置后，会从完整数据集中确定性地随机选择指定数量的子集。
- **使用场景：** 适用于大型正则化数据集，当你只想使用部分数据以避免压倒较小的训练集时。
- **确定性选择：** 随机选择使用数据集 `id` 作为种子，确保在训练会话之间选择相同的子集以保证可重现性。
- **默认值：** `null`（无限制，使用所有样本）

#### 示例
```json
{
  "id": "regularization-data",
  "max_num_samples": 1000
}
```

这将从数据集中确定性地选择 1000 个样本，每次运行训练时使用相同的选择。

### `start_epoch` / `start_step`

- 规划数据集开始采样的时间点。
- `start_epoch`（默认：`1`）以 epoch 为门槛；`start_step`（默认：`0`）以优化器步数（梯度累积后）为门槛。两者条件必须同时满足才会抽取样本。
- 至少有一个数据集需要满足 `start_epoch<=1` **且** `start_step<=1`；否则启动时无数据可用，训练将报错。
- 永远达不到开始条件的数据集（例如 `start_epoch` 超过 `--num_train_epochs`）会被跳过，并在模型卡中注明。
- 当计划的数据集在训练中途激活时，epoch 长度可能增加，因此进度条步数估计为近似值。

### `end_epoch` / `end_step`

- 规划数据集**停止**采样的时间点（与 `start_epoch`/`start_step` 相辅相成）。
- `end_epoch`（默认：`null` = 无限制）在此 epoch 后停止采样；`end_step`（默认：`null` = 无限制）在此优化器步数后停止采样。
- 任一条件达成即停止数据集，两者独立工作。
- 适用于**课程学习**工作流，例如：
  - 早期使用低分辨率数据训练，然后切换到高分辨率数据。
  - 在某个时间点后逐步淘汰正则化数据。
  - 在单个配置文件中创建多阶段训练。

**示例：课程学习**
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

在此示例中，512px 数据集用于步骤 1-300，然后 1024px 数据集从步骤 301 开始接管。

### `is_regularisation_data`

- 也可写作 `is_regularization_data`
- 启用父教师训练，使该数据集的预测目标更倾向于冻结基础模型的结果。
  - 大多数 diffusion family 目前需要 LyCORIS 适配器。

### `delete_unwanted_images`

- **取值:** `true` | `false`
- **说明:** 启用后，无法通过尺寸或纵横比过滤（例如低于 `minimum_image_size` 或超出 `minimum_aspect_ratio`/`maximum_aspect_ratio`）的图像会从数据集目录中永久删除。
- **警告:** 此操作不可恢复，请谨慎使用。
- **默认值:** 回退到训练器的 `--delete_unwanted_images` 参数（默认：`false`）。

### `delete_problematic_images`

- **取值:** `true` | `false`
- **说明:** 启用后，VAE 编码失败的图像（损坏文件、不支持格式等）会从数据集目录中永久删除。
- **警告:** 此操作不可恢复，请谨慎使用。
- **默认值:** 回退到训练器的 `--delete_problematic_images` 参数（默认：`false`）。

原生 Webshart 保留源分片。流式 Parquet 训练时，采样器将无法解码的行按分片版本记入元数据缓存，并用同一宽高比分桶中的行补齐空位。必要时会重复使用可读行，以保证各进程的批次大小一致。如果整个分桶都不可读，所有进程都会跳过它。索引数据集在准备阶段记录排除项。

### `delete_nsfw_images`

- **取值:** `true` | `false`
- **说明:** 启用 `--enable_nsfw_check` 时，被 NSFW 分类器拒绝的样本会在后端支持删除时从该后端删除。
- **警告:** 此操作不可恢复。Hugging Face 数据集是只读的，只会从当前运行的元数据中移除。
- **默认值:** 回退到训练器的 `--delete_nsfw_images` 参数（默认：`false`）。

<a id="nsfw-classifier-checks-during-vae-caching"></a>

### VAE 缓存期间的 NSFW 分类器检查

设置 `--enable_nsfw_check=true` 后，SimpleTuner 会在 VAE 缓存预处理期间使用 Hugging Face Transformers 图像分类器扫描训练样本。扫描发生在 bucket discovery 之后、VAE 编码之前，因此被拒绝的样本会在写入 latents 之前从当前元数据 bucket 中移除。

隐私、责任和法律背景说明见 [NSFW.zh.md](NSFW.zh.md)。

该扫描只应用于 VAE 缓存即将处理的未缓存样本。已有 VAE 缓存会被信任，`skip_file_discovery=vae` 会绕过 NSFW 强制检查，因为 trainer 会假定数据集已按用户自己的策略准备好。评估数据集不会被扫描。

分类器配置：
- `--nsfw_check_models` 接受标准 Hugging Face Transformers 图像分类模型的 CSV 列表，可用 `model/repo:threshold=0.5` 为每个模型设置阈值。
- 默认值为 `Falconsai/nsfw_image_detection:threshold=0.5,AdamCodd/vit-base-nsfw-detector:threshold=0.5`。
- 不启用 `trust_remote_code`，也不支持需要 `timm` 或自定义模型代码的分类器。
- `--nsfw_check_min_votes` 控制一帧被拒绝前需要多少个模型返回 NSFW 结果。

范围控制：
- `--nsfw_check_backend_types` 接受 `all`、`local`、`huggingface`、`csv`、`aws` 等后端 `type` 值。
- `--nsfw_check_sample_types` 接受数据集 `dataset_type` 值。默认是 `image,conditioning`；添加 `video` 可扫描视频数据集。
- `--delete_nsfw_images=true` 会从可变后端删除被拒绝样本。禁用时，只从当前运行的元数据中移除。

视频和多帧样本：
- `--nsfw_check_video_frame_count` 控制检查的帧数。
- `--nsfw_check_video_frame_selection` 可为 `uniform`、`first` 或 `middle`。
- `--nsfw_check_video_min_flagged_frames` 控制拒绝整个样本前需要被拒绝的已检查帧数。

当有样本被扫描时，每个 VAE 缓存进程都会在 VAE 缓存目录写入 `nsfw_classifier_report_rank*.json` 报告。报告包含模型阈值、分类器结果计数、被拒绝样本路径和删除计数。

可在 `multidatabackend.json` 中为单个后端启用删除：

```json
{
  "id": "train",
  "type": "local",
  "dataset_type": "image",
  "instance_data_dir": "/data/training/images",
  "delete_nsfw_images": true
}
```

### 查看过滤统计

SimpleTuner 处理数据集时会追踪被过滤掉的文件数量及原因。这些统计信息保存在数据集缓存文件（`aspect_ratio_bucket_indices_*.json`）中，可在 WebUI 中查看。

对于使用 Discovery 或 Parquet 的视觉数据集，分桶索引也会记录已发布的变换配方。`aspect_ratio_bucket_metadata_<id>.transforms/` 下的每个配方目录包含实测元数据的 JSON 文件，以及保存分桶所用宽高比、尺寸和裁剪坐标的 SQLite 存储。对于 S3，会先上传这些文件，再更新索引，以便所有进程读取同一个配方。

几何信息完整的已有 JSON 缓存会保留原有裁剪并完成迁移。缓存不完整时会重新分桶。强制扫描和每轮重新裁剪会发布新配方，并保留之前的快照。在基于文件的数据集查看器中修改裁剪时，已发布的变换存储会随之更新。

**统计追踪项：**
- **total_processed**：已处理的文件数
- **too_small**：因低于 `minimum_image_size` 而被过滤的文件
- **too_long**：因超出时长限制而被过滤的文件（音频/视频）
- **metadata_missing**：因缺少元数据而被跳过的文件
- **not_found**：无法找到的文件
- **already_exists**：缓存中已存在的文件（未重新处理）
- **nsfw**：VAE 缓存预处理期间被 NSFW 分类器拒绝的文件
- **other**：因其他原因被过滤的文件

**在 WebUI 中查看：**

在 WebUI 文件浏览器中浏览数据集时，选择包含现有数据集的目录将显示过滤统计信息（如有）。这有助于诊断数据集可用样本少于预期的原因。

**过滤文件故障排除：**

如果大量文件被标记为 `too_small`：
1. 检查 `minimum_image_size` 设置——应与 `resolution` 和 `resolution_type` 匹配
2. 对于 `resolution_type=pixel`，`minimum_image_size` 是最小短边长度
3. 对于 `resolution_type=area` 或 `pixel_area`，`minimum_image_size` 是最小总面积

详见下方[故障排除](DATALOADER.md#troubleshooting-filtered-datasets)部分。

### `slider_strength`

- **取值:** 任意浮点值（正、负或零）
- **说明:** 将数据集标记为 slider LoRA 训练，用于学习对比“相反概念”，从而创建可控概念适配器。
  - **正值**（例如 `0.5`）：“更强的概念”——更亮的眼睛、更明显的微笑等。
  - **负值**（例如 `-0.5`）：“更弱的概念”——更暗的眼睛、更中性的表情等。
  - **零或省略**：中性样本，不在任何方向上推动概念。
- **注记:** 当数据集包含 `slider_strength` 值时，SimpleTuner 会按固定循环旋转批次：正 → 负 → 中性。在每个组内仍应用标准后端概率。
- **另见:** [SLIDER_LORA.md](SLIDER_LORA.md) 提供 slider LoRA 训练的完整指南。

### `vae_cache_clear_each_epoch`

- 启用此选项后，从第二个训练轮次开始，每轮开始时都会重建 VAE 缓存。同时设置 `crop: true` 和 `crop_style: random` 时，可变数据集也会重新选择随机裁剪区域。
- 禁用此选项时，即使配置了随机裁剪，训练也会在各轮之间复用相同的裁剪和缓存的潜变量。在两种模式下，数据集重复采样都会复用同一轮缓存的潜变量。
- 对于使用 Webshart 原生采样、目标形状固定且没有配对条件输入的 Parquet 图像数据集，提供程序会复用已准备好的视图，在读取行时选择新的裁剪偏移量，并按需编码对应的 VAE 潜变量。进入下一轮时，会从本次运行的缓存中删除上一轮的潜变量。
- 当可变源数据集重新裁剪时，复制其元数据的条件数据集会继承新的裁剪坐标，并更新对应的缓存潜变量。

### `vae_cache_ondemand`

- **取值:** `true` | `false`
- **说明:** 在数据集上启用后，缺失的 VAE 潜变量不会在启动时预计算，而会在训练期间编码并写入该数据集的 VAE 缓存。
- **注记:** 全局 `--vae_cache_ondemand` 仍会应用于所有数据集。当全局选项为 false 且仅需为选定数据集按需编码 VAE 潜变量时，请使用此数据集选项。

### `disable_validation`

设置 `disable_validation: true` 可阻止验证过程从此数据集抽取样本，同时继续将其用于训练。

### `compress_cache`

将 `compress_cache` 设置为 `true` 可压缩此数据集的磁盘缓存，设置为 `false` 则禁用压缩。省略此键可继承 `--compress_disk_cache`。

### `vae_cache_disable`

- **取值:** `true` | `false`
- **说明:** 在某个数据集上启用后，该数据集会按需编码 VAE 潜变量，并且不会把新生成的潜变量写入磁盘。这适用于磁盘空间紧张或写入不便的大型数据集。
- **注记:** 全局 `--vae_cache_disable` 仍会应用于所有数据集。当全局选项为 false 时，可使用此数据集选项只为选定数据集禁用 VAE 缓存写入。已移除的 `disable_vae_cache` 写法会被拒绝；请使用 `vae_cache_disable`。

### 选择 VAE 缓存策略

`vae_cache_ondemand` 是用训练期间的额外工作换取更短的启动时间，并不是 VRAM 优化。应根据预期的缓存复用率以及训练期间能否保留 VAE，逐个数据集选择策略：

1. **规模极大且会重复使用的数据集：**当完整的预缓存过程会让训练等待过久时，设置 `vae_cache_ondemand=true`。训练无需等待所有图像处理完毕即可开始，每个缺失的潜变量都会写入缓存，以供后续访问复用。
2. **分辨率非常高的数据集：**如果在训练模型已加载时进行 VAE 编码可能导致 OOM，请保留 `vae_cache_ondemand=false`，并确保全局选项也是 false。默认的启动时预缓存允许在训练开始前卸载 VAE。按需模式和 `vae_cache_disable` 都需要在训练期间进行 VAE 编码，因此都无法解决这一内存限制。VAE tiling 或 slicing 可能降低启动时预缓存的峰值内存。
3. **预期复用率很低的 Web 规模数据集：**如果数据集包含数百万或数十亿张图像，并且计划的训练很可能连一个 epoch 都无法接近，请设置 `vae_cache_disable=true`。采样到的图像仍会按需编码，但当绝大多数潜变量不会再次读取时，可以避免缓存写入和存储空间持续增长。它与按需缓存具有相同的训练期间 VAE 内存要求。

### `skip_file_discovery`

- 通常不建议设置，仅在超大数据集场景有用。
- 该参数接受逗号或空格分隔的值列表，例如 `vae metadata aspect text`，用于跳过加载配置的一个或多个阶段的文件发现。
- 等同于命令行选项 `--skip_file_discovery`。
- 若你的数据集不需要训练器在每次启动时扫描（例如其潜变量/嵌入已完全缓存），该选项可加快启动与恢复。

### `preserve_data_backend_cache`

- 通常不建议设置，仅在超大 AWS 数据集场景有用。
- 与 `skip_file_discovery` 类似，该选项可避免启动时不必要、耗时且成本高的文件系统扫描。
- 这是一个布尔值，设为 `true` 时，生成的文件系统列表缓存不会在启动时删除。
- 对于 S3 或本地 SMR 机械硬盘等响应极慢的存储系统尤其有用。
- 另外在 S3 上，列举后端对象本身就会产生费用，应尽量避免。

> ⚠️ **如果数据正在持续变动，则不能设置此项。** 训练器将无法看到新增数据，必须再次进行完整扫描。

### `hash_filenames`

- VAE 缓存条目的文件名始终会进行哈希处理。这不可由用户配置，可避免超长文件名导致的路径长度问题。配置中的 `hash_filenames` 会被忽略。

## Grounding（空间标注）

Grounding 流水线支持为每个实体添加边界框和遮罩标注，用于训练时的空间定位。这对于在多主体微调中防止主体渗透（subject bleeding）非常有用。

### 启用 grounding

在任意图像或视频数据集中添加 `grounding` 块：

```json
{
  "id": "my-dataset",
  "type": "local",
  "dataset_type": "image",
  "instance_data_dir": "/path/to/images",
  "grounding": {
    "enabled": true
  }
}
```

还必须将 `--max_grounding_entities` 设置为大于 0 的值（例如 8）以启用 grounding 流水线。

### 自动检测边界框

如果您没有现成的 `.bbox` 标注文件，可以让 SimpleTuner 使用 [Florence-2](https://huggingface.co/florence-community/Florence-2-large) 自动生成。在 `grounding` 配置中添加 `auto_detect` 块：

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

| 键 | 默认值 | 描述 |
|-----|---------|-------------|
| `enabled` | `false` | 启用自动检测。 |
| `model` | `florence-community/Florence-2-large` | HuggingFace Florence-2 模型 ID。 |
| `labels` | `[]` | 可选的实体标签列表，用于引导检测（使用 `<OPEN_VOCABULARY_DETECTION>`）。为空时，Florence-2 会自动为每张图像生成描述并定位其中的短语（使用 `<CAPTION>` + `<CAPTION_TO_PHRASE_GROUNDING>`）。 |
| `batch_size` | `4` | 每次推理批次的图像数量。 |

自动检测在数据集设置期间运行一次。已有 `.bbox` 辅助文件的图像会被跳过，因此中断后可以安全恢复。模型加载到加速器设备上，检测完成后立即释放。

> **注意：** 自动检测仅支持 `type: "local"` 后端。

### `.bbox` 辅助文件

在每张图像旁放置同名的 `.bbox` 文件。

`.bbox` 文件支持三种格式：JSON 数组、JSON Lines、YOLO txt 格式。

边界框坐标以 XYXY 格式归一化至 [0, 1]。YOLO 格式使用以中心为基准的 XYWH，会自动转换。`mask` 字段为可选项。

### Parquet / HuggingFace bbox 列

对于 parquet 或 HuggingFace 数据集，在后端配置中指定 `bbox_column`。

## 过滤样本

### `filter_func`

`filter_func` 可配置在任意数据集后端的顶层，用于在构建元数据 buckets 和 VAE 缓存之前跳过样本。Hugging Face 后端仍兼容旧的 `huggingface.filter_func` 位置，但当两者同时存在时顶层值优先。

支持的过滤器：

- `collection`：对行的 `collection` 字段进行精确匹配白名单过滤。
- `quality_thresholds`：`quality_column`（默认 `quality_assessment`）内数值的最低要求。
- `min_width` / `min_height`：当存在宽高字段时要求的最小尺寸。
- `path_include` / `path_exclude`：按文件名/路径过滤 local、AWS、CSV、Hugging Face、parquet 和 Webshart 数据集。`path_include` 是白名单，`path_exclude` 是黑名单；两者都匹配时排除优先。
- `path_match`：路径匹配模式。`auto`（扁平键的默认值）对普通文本使用子串匹配，对 `*` 和 `?` 使用 glob，对带 `re:` 前缀的模式使用 regex。也可以设置为 `contains`、`glob`、`regex` 或 `exact`。

```json
{
  "filter_func": {
    "path_include": ["clothing", "notable", "*/curated/*.jpg"],
    "path_exclude": ["watermark", "bad"],
    "path_match": "auto"
  }
}
```

旧的嵌套形式 `filter_func.path.include` / `exclude` / `mode` 仍兼容已有配置，但新配置应使用上面的扁平键。

## 过滤字幕

### `caption_filter_list`

- **仅适用于文本嵌入数据集。** 可以是 JSON 列表、txt 文件路径或 JSON 文档路径。过滤字符串可以是要从所有字幕中移除的普通词，也可以是正则表达式。另外还支持 sed 风格的 `s/search/replace/` 语法，用于在字幕中**替换**字符串而非删除。

文本嵌入缓存打开时会读取过滤文件。过滤后的缓存键根据发送给编码器的文本生成。升级后，请重新生成启用了描述词过滤器的缓存。如果停用旧版本生成的缓存所用的过滤器，也请重新生成该缓存。

#### 过滤列表示例

完整示例见 [这里](/config/caption_filter_list.txt.example)。其中包含 BLIP（通用版）、LLaVA、CogVLM 常见的重复或负面字符串。

以下是一个简化示例，后续将解释：

```
arafed
this .* has a
^this is the beginning of the string
s/this/will be found and replaced/
```

各行行为如下：

- `arafed `（末尾带空格）会从任意字幕中移除。保留末尾空格能避免双空格残留，效果更好。虽非必要，但更美观。
- `this .* has a` 是正则表达式，会移除包含 “this ... has a” 的任意字符串；`.*` 表示“匹配所有内容”，直到遇到 “has a” 才停止。
- `^this is the beginning of the string` 会移除短语 “this is the beginning of the string”，但仅在其位于字幕开头时生效。
- `s/this/will be found and replaced/` 会将字幕中第一个 “this” 替换为 “will be found and replaced”。

> ❗调试与测试正则表达式可使用 [regex 101](https://regex101.com)。

# 高级技巧

## 高级配置示例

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

## 直接从 CSV URL 列表训练

**注记：注意 CSV 必须包含图像字幕。**

> ⚠️ 这是一个高级且**实验性**功能，可能会遇到问题。如遇问题，请提交 [issue](https://github.com/bghira/simpletuner/issues)。

你可以不手动下载 URL 列表中的数据，而是直接交给训练器处理。

**注记:** 通常仍建议手动下载图像数据。若想节省本地磁盘空间，也可以尝试 [云端数据集 + 本地编码器缓存](#local-cache-with-cloud-dataset)。

### 优点

- 无需直接下载数据
- 可使用 SimpleTuner 的字幕工具直接为 URL 列表生成字幕
- 节省磁盘空间，因为只存储图像嵌入（如适用）与文本嵌入

### 缺点

- 需要耗时且可能昂贵的纵横比分桶扫描，会下载每张图像并收集其元数据
- 下载的图像会被缓存到磁盘，可能变得很大。目前缓存管理仍较基础，为只写不删
- 若数据集中有大量无效 URL，当前坏样本**不会**从 URL 列表移除，恢复训练时可能浪费时间
  - **建议:** 预先运行 URL 校验并删除无效样本。

### 配置

必需键：

- `type: "csv"`
- `csv_caption_column`
- `csv_cache_dir`
- `caption_strategy: "csv"`

在 JSON 中，用 `csv_url_column` 指定包含图像 URL 或本地文件路径的列名。CSV 蓝图中的字段名为 **asset column**。默认值为 `url`。示例 CSV 使用 `image_url` 作为列标题。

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

## Parquet 字幕策略 / JSON Lines 数据集 { #parquet-caption-strategy-json-lines-datasets }

> ⚠️ 这是高级功能，大多数用户不需要。

当训练拥有数十万或数百万图像的超大数据集时，将元数据存入 parquet 数据库比 txt 文件更快——尤其当训练数据在 S3 存储桶中时。

使用 parquet 字幕策略可将文件命名为其 `id` 值，并通过配置值切换字幕列，而无需更新大量文本文件或重命名文件。

以下是使用 [photo-concept-bucket](https://huggingface.co/datasets/bghira/photo-concept-bucket) 数据集字幕与数据的 dataloader 配置示例：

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

在该配置中：

- `caption_strategy` 设为 `parquet`。
- `metadata_backend` 设为 `parquet`。
- 必须定义新的 `parquet` 区块：
  - `path` 是 parquet 或 JSONL 文件路径。
  - `filename_column` 是表中包含文件名的列名。此处使用数值 `id` 列（推荐）。
  - `caption_column` 是表中包含字幕的列名。此处使用 `cogvlm_caption` 列。对 LAION 数据集则为 TEXT 字段。
  - `width_column` 与 `height_column` 可为包含字符串、整数或单条 Series 数据类型的列，用于表示实际图像尺寸。这可以显著提升数据集准备速度，因为无需访问真实图像即可获知尺寸。
  - `fallback_caption_column` 是可选的备用字幕列名，当主字幕为空时使用。本例使用 `tags` 列。
  - 空值、NaN 和空白字幕均视为缺失。字幕列表会保留可用条目。如果应用已配置的备用列后仍没有可用字幕，则跳过该行。清单中必须至少有一条可用字幕。
  - `identifier_includes_extension` 当文件名列包含扩展名时应设为 `true`，否则默认扩展名为 `.png`。建议在文件名列中包含扩展名。

> ⚠️ Parquet 支持仅限于读取字幕。你需要用 `{id}.png` 的文件名单独填充图像样本数据源。可参考 [scripts/datasets](/scripts/datasets) 目录中的脚本。

与其他 dataloader 配置类似：

- `prepend_instance_prompt` 与 `instance_prompt` 正常工作。
- 在两次训练之间更新样本字幕会缓存新的嵌入，但不会删除旧的（孤立）单元。
- 当数据集中不存在图像时，其文件名会被用作字幕，并记录错误。

## 云端数据集与本地缓存 { #local-cache-with-cloud-dataset }

为了最大化利用昂贵的本地 NVMe 存储，你可以将图像文件（png、jpg）存放在 S3 存储桶中，并使用本地存储来缓存文本编码器和 VAE（如适用）的特征图。

该配置示例中：

- 图像数据存放在 S3 兼容存储桶
- VAE 数据存放在 /local/path/to/cache/vae
- 文本嵌入存放在 /local/path/to/cache/textencoder

> ⚠️ 记得配置其他数据集选项，例如 `resolution` 与 `crop`。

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

**注记:** `image_embeds` 数据集没有用于设置数据路径的选项。它们通过图像后端的 `cache_dir_vae` 配置。

### Hugging Face 数据集支持 { #hugging-face-datasets-support }

如果 Hub 上使用了不同的列名，请为视频数据集设置 `video_column`，或为音频数据集设置 `audio_column`。默认值分别为 `video` 和 `audio`。也可以在 `huggingface` 对象内设置这些键。

SimpleTuner 现在支持直接从 Hugging Face Hub 加载数据集，无需完整下载到本地。该实验性功能适用于：

- 托管在 Hugging Face 上的大规模数据集
- 内置元数据与质量评估的数据集
- 无需本地存储即可快速试验

有关此功能的完整文档请参见 [此文档](HUGGINGFACE_DATASETS.md)。

使用 Hugging Face 数据集的基本示例：在 dataloader 配置中设置 `"type": "huggingface"`：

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

使用 **Config**（`dataset_config`）选择 Hub 仓库中的命名子集。本例中，`dataset_name` 指定的仓库必须包含 `english` 子集。`split` 选择该子集中的数据划分，`revision` 选择仓库的分支、标签或提交。省略 `dataset_config` 时使用仓库的默认配置。

### Webshart 数据集 { #webshart-datasets }

在 WebUI 中打开数据集，在 **Find a setting** 中输入标签或 JSON 键名。在 **Source & format** 中设置数据源、格式和可选子目录 `webshart.subfolder`。**Cache & downloads** 包含 `webshart.parallel_downloads`、分片缓存上限，以及 Tar 专用的 `webshart.buffer_size` 和 `webshart.max_file_size`（字节）。将缓存上限设为零可启用范围读取，清空字段可恢复默认值。Tar 的描述文本优化位于 **Captions & mapping**。

字幕查询使用 Webshart 的分片元数据缓存，而不是 SimpleTuner 中覆盖整个数据集的字幕映射。旧版 SimpleTuner 字幕 JSON 文件保留在磁盘上，但不再读取。使用 Webshart 原生字幕的训练运行不会在检查点元数据中包含推断的触发词统计信息。

使用原生采样策略时，VAE 预处理按形状兼容的有限批次读取已接受视图，并独立于训练顺序划分工作。旧版 VAE 缓存维护流程会按分片对待处理任务分组。

对于原生 Parquet，预处理成员索引记录已接受的样本引用、计数和固定的源版本。支持的裁剪策略所生成的可复用图像几何信息位于 `webshart.cache_dir` 下的 Webshart 分片变换缓存中。图像字节从数据源或独立的整分片缓存读取。强制重新扫描成功后会发布新的预处理版本。替换内容会使对应分片的排除记录失效。源目录指纹变化时请重新打开数据集。

SimpleTuner 默认关闭 Webshart 变换缓存的自动淘汰。`.webshart-transforms` 目录仅存储几何信息。强制重新扫描成功后会创建新一代缓存，因此多次扫描可能在磁盘上留下旧缓存。对于支持按训练轮次重新裁剪的数据集，提供程序会复用已准备的形状，并在读取样本时计算新的裁剪位置。

在绑定的文本嵌入条目上设置 `text_cache_encode_only: true`，即可在训练时编码当前批次，无需访问嵌入文件。要预计算，请使用独立的可写本地或 AWS 文本嵌入存储，并将图像数据集的 `text_embeds` 字段指向该存储。

字幕可以是字符串、原生 JSON 对象或两者混合的列表。对象在元数据和字幕缓存中保持完整，
仅在准备文本编码器输入时转换为一条 JSON 文本提示词。对象字段不会被拆分为多个字幕变体。
如需多个候选字幕，请使用列表；如需选择指定字段，请使用 `webshart.caption_key`。
此功能需要支持原生 JSON 字幕的 webshart 版本，也兼容 Ideogram 的结构化字幕规范化功能。

Webshart 数据集通过 `webshart` 包加载 WebDataset 风格的 tar shards。该 backend 使用逻辑样本 metadata 进行 aspect bucketing，因此配对的 JSON sidecar 不会被当作可训练样本。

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

- `source` 必填，指向 Webshart 可 discover 的 dataset source。
- `metadata` 可选，可指向包含 captions 的独立 metadata location。对于 `webshart/conceptual-captions-12m-webdataset-metadata` 这样的 Hugging Face metadata repo，传 repo id 即可；Webshart 会跟随 source shard 的 `data/` 等子目录布局。
- 对于已索引的 TAR，可将 `metadata` 设为本地目录清单 JSON 文件或固定提交的 URI，例如 `hf://datasets/org/catalogues@<commit>/catalogue.json`。训练、分片预览和连接检查均使用清单中的数据和索引版本。需要支持 TAR 目录清单的 Webshart。
- `metadata_backend` 必须为 `webshart`；`caption_strategy` 应为 `webshart` 或 `instanceprompt`。
- `webshart.cache_dir` 存储 SimpleTuner metadata 与 Webshart caches。`shard_cache_gb` 和 `parallel_downloads` 会传给 Webshart 的 shard cache；将 `shard_cache_gb` 设为 `0` 可禁用整 shard cache，并保留基于索引的 range reads。
- 使用 Hub 上的 Parquet 时，可用 `webshart.revision` 指定数据源提交，用 `webshart.metadata_revision` 指定配套索引提交。两者均使用完整的 40 位 SHA。如果索引已固定数据源提交，可省略数据源版本；如填写则必须一致。
- 对于以扁平二进制列存储图像的 Hub Parquet 分片，可用 `webshart.repacked_cache_gb` 指定额外的磁盘预算（GiB）。Webshart 会验证小数据页副本并将其保存在分片缓存的 `.repacked` 目录中。默认值为 0（关闭）。需启用源分片缓存，并安装支持此功能的 Webshart 和 PyArrow。缓存未命中时仍可从原 Hub 修订版本读取。
- 按宽高比分桶顺序预取时，预取器按采样器的顺序读取当前窗口，默认再预取一个窗口，并遵守 `shard_cache_gb` 的磁盘容量限制。每个共享缓存由一个工作进程负责，最多同时执行 `parallel_downloads` 个下载。恢复训练时从已保存的窗口开始，已用完的分片可被缓存淘汰。 恢复训练时，可以用 `SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS` 单独调整后台并发下载数。 设置 `SIMPLETUNER_WEBSHART_PREFILL_GIB` 可单独限制预取量（需要支持 `sequential_prefill(max_bytes=...)` 的 Webshart）。只要当前窗口能放入磁盘缓存，就仍会预取。设为 `0` 时仅预取当前窗口。
- 恢复训练时，可以更改 Webshart 的缓存目录、磁盘容量上限、`parallel_downloads` 和 `buffer_size`。如果移动已准备好的数据集缓存，请确保新位置能读取原有的样本索引和几何信息。如果旧检查点的采样器指纹包含缓存设置，请先按原设置恢复一次并保存新检查点，再调整缓存。
- 若要调整工作节点上各 Webshart 数据集的磁盘容量，请将 `SIMPLETUNER_WEBSHART_SHARD_CACHE_GIB` 设置为类似 `{"photos": 96}` 的 JSON 对象。键为数据集 ID，值为以 GiB 为单位的正数上限。此设置在工作节点启动时生效，并保留数据集配置与采样器检查点。
- DEBUG 日志会记录原生批次的宽高比分桶、物理分片数，以及批次选择、图像读取、记录组装和条件输入准备的耗时。启用按宽高比预取时，前台获取分片租约的时间计入选择耗时，并单独记录。该时间可能包含本地缓存访问。
- `webshart.metadata_cache_dir` 存放分片目录和采集清单索引。默认位于 `webshart.cache_dir` 下的 `metadata_cache`。
- `webshart.shard_cache_dir` 存放已下载的分片。默认位于 `webshart.cache_dir` 下的 `shard_cache`。
- 在缓存路径中使用 `{global_rank}` 可为每个训练进程分配独立目录（单进程时为 `0`）。如需共享已准备好的元数据，只需将 `webshart.shard_cache_dir` 设为 `{env:CACHE_ROOT}/shards_{global_rank}` 这样的路径。`shard_cache_gb` 限制分别应用于每个分片目录。
- 对于按相同顺序访问分片的进程，可将 `webshart.shard_cache_dir` 设为 `cache/shards/{rank_group:2}`，让每对进程共享磁盘缓存。全局秩 0–1 使用目录 `0`，秩 2–3 使用目录 `1`，依此类推。可将 2 替换为所需的组大小。各秩独立打乱分片顺序时，仍会使用各自的子目录。
- 为远程 Parquet 启用整分片缓存时，每个后端在两次读取之间保留一个已缓存分片的读取器。除 `shard_cache_gb` 外，还需为并发下载和仍被读取器锁定的分片预留磁盘空间。Webshart 先将下载内容写入临时文件，再清理旧分片。
- 将 `webshart.sampling_policy` 设为 `global`，可在每个准备好的宽高比分桶内打乱样本顺序。设为 `shard_local` 时，批次优先从存储位置相近的样本组成，从而减少 DataComp 等远程数据集的分片缓存换入换出。省略此字段可保留现有采样器。
- 设置 `webshart.sampling_policy=rank_shard_local` 可为每个数据并行秩分配独立的分片游标。秩 r 负责编号为 r、r + 数据并行秩数等的分片。每取一个本地批次就轮换到下一个就绪的宽高比桶，不足一批的样本留到该秩的下一个分片。随机种子仅打乱本秩的分片顺序。分布式训练以最短的秩调度为限。请在新的数据集轮次开始时切换。
- TAR 和 Parquet 的分片局部采样均默认使用 `webshart.sampling_order=sequential`。选择 `shuffled` 可打乱窗口顺序以及每个宽高比分桶内的行。未满批次的行会带入下一个窗口，在轮次结束时按设置丢弃或填充。检查点保存待用样本的引用。恢复旧检查点时请保留原配置。
- 在数据集顶层的 `filter_func` 中设置一个或两个上限，例如 `"filter_func": {"max_white_fraction": 0.98, "max_black_fraction": 0.95}`。Webshart 在准备分桶时从索引读取 `white_fraction` 和 `black_fraction`，取值范围为 0 到 1。只有每个设置了上限的测量值都存在且小于或等于对应上限时，才会保留图像。未测量或无效的值仅在该项设置了上限时导致图像被跳过。省略两个上限可保留未经扫描的图像。
- Webshart Parquet 的 `filter_func` 也支持 `caption_exclude_substrings` 和 `max_p_watermark`。前者会排除任一描述包含指定短语的行，不区分大小写。后者仅适用于提供数值列 `p_watermark` 的数据源，缺失或无效的分数会被排除。缓存文本时在准备阶段过滤；按分片在线训练时在打开各分片窗口时过滤。 `"filter_func": {"caption_exclude_substrings": ["watermark", "stock photo"]}`
- 在 `shard_local` 模式下设置 `webshart.shuffle_seed` 后，各数据并行进程按独立顺序访问分片，并从每个分桶中读取互不重叠的行。分片内行数少于进程数的桶会被跳过。预取在各进程的缓存子目录中遵循同一顺序。
- `webshart.window_shards` 指定按宽高比分桶时每个窗口包含多少个相邻分片。`shard_local` 的默认值为 4。增大窗口可以填满更多桶，但需要预先读取更多元数据。使用 `rank_shard_local` 或显式设置 `webshart.shuffle_seed` 时，窗口宽度必须为 1。恢复训练时请保持实际宽度一致。
- `webshart.transform_cache_gb` 以 GiB 为单位限制 Parquet 变换缓存。设置正值可淘汰旧记录并在需要时重新计算，省略时不限制。
- `webshart.materialize_index` 设为 true 时会在训练前建立完整的样本归属和几何索引。默认值为 false，条件允许时按窗口准备。
- 工作节点磁盘预览根据目录、每个进程的批大小和分桶数为新训练提供节省磁盘和完整索引两种建议。完整索引无需保存全部媒体分片。恢复训练时请保留原采样策略和窗口大小。
- 尚无预建索引的 TAR 和 Parquet 图像数据集可在打开每个分片窗口时建立宽高比分桶。使用 `shard_local` 或 `rank_shard_local`，以 `uniform` 或 `round-robin` 混合数据集，并按需编码文本和潜变量（像素空间模型无需潜变量）。未满的桶会保留到下一窗口。自动加权、离线缓存准备和基于数据集的验证需要索引。
- Parquet 编辑数据集可以从目标图像所在的物理行读取一张 `reference_strict` 条件图像。两项配置须使用相同的数据源、元数据、子目录、清单和固定版本。在目标条目上启用 `delete_problematic_images`，两项均按需编码文本和潜变量。错误扫描等需要完整视图的功能使用索引。
- 如果分片目录提供物理行数，严格按轮次训练（包括同时设置 `max_train_steps=0` 和 `num_train_epochs`）也可以逐窗口准备数据。物理行数决定学习率调度和进度显示所用的上限。筛选和未满的宽高比分桶可能缩短每一轮。按分片采样会丢弃不完整的批次，所有可用批次耗尽后该轮结束。
- 使用 Webshart 原生采样策略时，`scan_for_errors` 会按有界批次检查已准备视图中的 VAE 缓存条目。设置 `vae_cache_scan_behaviour: recreate` 可从制品存储中删除已读取且数值或空间尺寸无效的潜变量。已准备视图不可变。
- 采用索引的预处理会将已接受样本的索引写入磁盘。请为几何信息和索引预留空间。原生 VAE 和条件图像缓存键包含源内容、预处理几何信息和编码器设置。更换模型权重或从旧采样器切换时可能需要重新生成这些图像缓存。文本嵌入键仍沿用原有格式。
- `webshart.caption_key` 可用于选择字幕字段：单个键使用 `"long_caption"`，多个键使用 `["long_caption", "short_caption"]`，按列表顺序收集。键按字面名称匹配，依次检查样本的 JSON 元数据、索引元数据及两者 `captions` 字典中的命名条目；采用第一个包含该键的位置。字符串和列表值作为字幕候选，不会拼接成一个提示词。缺失或空值会被忽略；使用 `caption_strategy: "webshart"` 时，没有选中字幕的样本将被跳过，即使它有默认字幕或 `.txt` 伴随文件。省略此选项将保留默认查找方式。如果索引未包含 JSON 内容，则读取 JSON 伴随文件。字幕和分桶缓存按配置的键分别保存。在 WebUI 的 Webshart 设置中，每行输入一个键。 JSON 边车读取使用配置的 Webshart 分片缓存；字幕查询不会解码或实例化图像数据。
- Parquet 配套索引可以为每个物理行提供布尔字段 `caption_present`，表示配置的默认字幕列是否有内容。分桶时使用此标记，训练时再读取所选样本的字幕。如果标记缺失或为 null，或使用自定义字幕字段、字幕文本过滤器，则直接读取字幕列。替换模式要求配套元数据包含字幕文本；叠加模式可把文本保留在源分片中。
- `webshart_optimize_captions`（另一拼写 `webshart_optimise_captions`；在 `webshart` 块内也接受 `optimize_captions`/`optimise_captions`）会在启动时探测 caption 布局，当 captions 位于 `.txt`/`.json` sidecar tar 成员中而不是 metadata 索引中时，将它们一次性合并进本地 Webshart metadata cache。若不启用，sidecar caption 数据集（例如 `laion/conceptual-captions-12m-webdataset`）在每次枚举 captions 时——启动、checkpoint、生成 model card——都要为每个样本付出一次 range read。metadata 中已内嵌 captions 的数据集会自动跳过合并。

#### S3 上的 Parquet 图像字节

设置 `webshart.format: "parquet"` 可读取本地、Hub 或 S3 兼容存储中 Parquet 分片内的图像字节。S3 地址为 `s3://bucket` 或 `s3://bucket/prefix`；可选的 `webshart.manifest` 是相对于数据源的捕获描述文件路径。SimpleTuner 需要 Webshart 0.9.10 或更高版本。

`webshart.columns` 将 `image`、`captions`、`width`、`height` 映射到源列名；省略时使用这些默认名称。图像列可以是二进制数据或包含 `bytes` 的结构体。`url_status != "ok"` 或 `stored_bytes` 为空的捕获行会被排除，物理行号保持不变。缺少尺寸的行不参与分桶。不会请求原始 URL；SimpleTuner 可以通过恢复结束标记来修复部分截断的 JPEG。启用 `delete_problematic_images` 可在原生索引准备期间排除仍无法解码的样本。未启用时，批次加载中的解码失败会停止训练并指出对应样本。

使用现有顶层设置 `aws_region_name`、`aws_endpoint_url`、`aws_access_key_id`、`aws_secret_access_key`、`aws_session_token`、`aws_max_pool_connections`。端点不含桶名，并发 S3 请求默认为 32。省略密钥时，Webshart 优先使用主机的 AWS 环境变量、Web 身份或容器凭据，然后读取共享 AWS 配置中的静态密钥。使用 `AWS_PROFILE` 选择具名配置。该配置也可提供 S3 端点和区域。未设置 `AWS_PROFILE` 时，S3 端点匹配的配置提供自己的密钥。数据集扫描使用 WebUI 服务器的凭据，远程训练使用工作进程的凭据。数据集副本保留端点和区域，并省略凭据。

Rust 在 GIL 之外执行签名、范围请求、流式缓存下载和并行行组解码。`webshart.parallel_downloads` 还限制批次行组并发数。整片缓存默认为 25 GB；`webshart.shard_cache_gb: 0` 使用范围读取。字节保留存储格式；JPEG XL 需要安装 `pillow-jxl-plugin`。`webshart_optimize_captions` 仅用于 tar 边车文件。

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

有限读取基准：`PYTHONPATH=. .venv/bin/python scripts/benchmark_webshart.py dataset.json --samples 256 --batch-size 32 --repeats 2`。报告发现、元数据准备、解码吞吐量、失败数和常驻内存，不代表完整训练步骤。

Parquet 分桶缓存按目录指纹隔离。序列化工作进程会拒绝目录变更，读取时也会核对分片索引与文件路径。切换快照时请重新打开数据集。

#### 提前优化 captions

同样的合并也可以通过 Webshart CLI 完成，它还能发布修复后的 metadata，让该数据集的所有使用者无需 runtime 选项即可受益：

```bash
webshart optimize-captions \
  --source organization/dataset \
  --metadata organization/dataset-metadata \
  --destination caption-metadata \
  --shard-cache-dir cache/shards \
  --push-to-hub organization/dataset-metadata
```

`--destination` 写出一棵可移植的按 shard 组织的 metadata 树，`--push-to-hub` 将其上传到 metadata 仓库；之后把 dataloader 的 `metadata` 选项指向该仓库即可。`--shard-cache-dir` 让合并过程复用已完整 cache 的 shards，而不是为每个 sidecar 发起一次 range read。

## 自定义纵横比到分辨率映射

SimpleTuner 首次启动时，会生成分辨率专用的纵横比映射列表，将十进制纵横比值映射到目标像素尺寸。

你可以创建自定义映射，强制训练器按你选择的目标分辨率进行调整，而不是使用自身计算结果。此功能需自行承担风险，若配置错误可能造成严重后果。

创建自定义映射：

- 按照下面的示例创建文件
- 使用 `aspect_ratio_map-{resolution}.json` 格式命名
  - 若配置值为 `resolution=1.0` / `resolution_type=area`，映射文件名为 `aspect_resolution_map-1.0.json`
- 将文件放置在 `--output_dir` 指定的位置
  - 该位置与检查点与验证图像存放位置相同
- 不需要额外配置标志或选项。只要名称与位置正确，即会自动发现并使用。

### 映射配置示例

这是 SimpleTuner 生成的纵横比映射示例。你无需手动配置，但若想完全控制输出分辨率，可将其作为修改起点。

- 数据集包含超过 100 万张图像
- dataloader `resolution` 设为 `1.0`
- dataloader `resolution_type` 设为 `area`

这是最常见的配置，也是 1 百万像素模型可训练的纵横比桶列表。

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

针对 Stable Diffusion 1.5 / 2.0-base（512px）模型，可使用以下映射：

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
