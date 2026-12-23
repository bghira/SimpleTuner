# Ideogram 4.6 Dev 快速开始

`model_family=ideogram` 默认使用 Ideogram 4.6 Dev。想先确认模型能加载，可以跑一遍随附的文生图 LoRA。想训练编辑，请直接看下面的配对数据示例。两种任务用同一检查点，但描述和验证输入不同。

## 1. 选择检查点

| 版本 | 发布权重 | 随附 LoRA 预设 |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`、`48g`、`80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`、`32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | 复制入门预设，再更换版本 |

按设备选择合适的安装方式。在 Hugging Face 上同意所选版本的访问条件，并在下载权重的机器上运行 `hf auth login`。[安装指南](../INSTALL.zh.md)

- 用 `base_model_precision=no_change` 加载发布权重，用 `mixed_precision=bf16` 训练。原生 FP8 和 NF4 不需要再量化一次。
- BF16 Transformer 的权重本身约占 18 GiB。激活值、文本编码器、VAE、辅助适配器和验证还需要额外内存。从批大小 1 和梯度检查点开始。预设的显存档位是起点，不是实测下限。
- CUDA 显存有限时先试原生 FP8，再试 NF4。SimpleTuner 的 NF4 加载器需要 CUDA 和 bitsandbytes。Apple Silicon 建议从 BF16 开始。MPS 会在加载时反量化 FP8，不能像 CUDA 上那样节省显存。
- 参考图越多，序列越长。先用每次编辑一张参考图和 1024 尺度训练。也要给 VAE 和文本嵌入缓存留够磁盘空间。

## 2. 从能跑通的 LoRA 配置开始

**WebUI。** 运行 `simpletuner server`，打开 `http://localhost:8001`，选择 Ideogram 4.6 PEFT LoRA 示例创建环境，再选适合设备的版本。要训练编辑，请在同一个环境中更换示例数据并配置验证。

**命令行。** 在检出的仓库中复制 BF16 入门配置和共享数据加载配置。示例使用 Domokun 训练并生成验证图。

用 `simpletuner examples list` 查看其他预设。如果已有 `config/config.json`，复制前先保存它。

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

示例使用 `model_type=lora`、`lora_type=standard`、秩 32 和 `lora_format=comfyui`。导出采用 ComfyUI 所需的融合权重键，适用于三个 4.6 版本。标准 PEFT LoRA 默认在训练时加载 [Ostris 的冻结辅助适配器](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors)，验证时默认禁用。用 `disable_assistant_lora=true` 跳过加载，或用 `assistant_lora_path` 指定其他适配器。

训练**文生图**时，把数据加载器指向自己的图片，用描述写明完整成图。`ideogram_auto_json=true` 会把纯文本转换为生成任务的结构化格式。关闭 `validation_using_datasets`，准备几条能检验训练目标的验证提示词。

## 3. 制作编辑数据集

每个编辑对包括模型看到的**原图**、希望它生成的**编辑后图片**和一条**指令**。本例把原包装放在 `before`，把修正了标签的图片放在 `after`。文本文件放在 `after` 的成图旁边，但内容描述的是如何修改原图。

SimpleTuner 把原图编码成参考条件，在单独的输出中学习预测编辑目标。去噪并不是从原图开始，编辑区外的像素也不会被锁定。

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

两边的相对路径必须一致，包括文件名和扩展名。`after/bottle-001.png` 对应 `before/bottle-001.png`，而不是 `before/bottle-001.jpg`。有子文件夹时，两边也要镜像目录结构。若想检查编辑能否迁移到新产品，不要把验证用的产品混进训练集。

### 选择严格对齐或独立处理

| 模式 | SimpleTuner 怎么处理 | 适用场景 |
| --- | --- | --- |
| `reference_strict` | 参考图沿用目标图的裁剪和宽高比分桶元数据 | 已对齐的修图、换色、改标签和图像修复 |
| `reference_loose` | 参考图独立于目标图裁剪和处理 | 取景不同的主体、产品或风格参考 |

严格模式让**已经对齐**的图对在预处理后仍然对齐。它不会自动对齐从不同角度拍摄的两张图。第一次建议使用尺寸和构图一致的图对，并检查裁剪后编辑部位还在画面里。下面的 1024 方图示例便于对齐尺寸。用其他分桶时，参考图在**预处理后**的长宽都必须是 32 的倍数。[条件数据集字段](../DATALOADER.zh.md#conditioning_type)

### 在数据加载配置里关联原图和成图

保留入门配置中的 LoRA 设置，把下面的字段合并到 `config/config.json`。移除 Domokun 的 `validation_prompt`，验证指令会来自留出的数据集。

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

把下一段保存为 `config/multidatabackend.json`，并将 `/datasets/label-edits` 改成数据的绝对路径。**目标**数据集的 `conditioning_data` 指向参考数据集。**参考**数据集的 `source_dataset_id` 指回目标，以便在严格模式下读取对应分割的裁剪信息和描述。把参考图的 `caption_strategy` 留为 `null`，即可使用目标的编辑指令。

<details>
<summary>含独立验证集的完整数据加载配置</summary>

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

`eval` 数据集不参与训练。与 Kontext 不同，这里需要打开 `validation_using_datasets` 才会用数据对做图像验证。`eval_dataset_id` 要填写验证**目标**的 ID，而不是参考图的 ID。暂时没有留出集时，可以把它设成 `train-edits` 检查配对是否有效，但这不能衡量泛化效果。

### 写编辑指令

在 `after/bottle-001.txt` 写一行指令，例如“把底行的‘250 ml’改成‘330 ml’，字体、行位置、标签图案和瓶子保持不变”。要用结构化格式，就把 JSON `instruction_caption` 写成一行，将要改的内容和要保留的内容分开。4.6 会原样使用编辑描述。[官方编辑指令格式](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#instruction-caption-schema)

- **精确编辑。** 图对最好只在要求的修改及其自然影响处不同，比如阴影变化。避免只给一张图裁剪、调曝光或重压缩。
- **多张参考图。** 在 `conditioning_data` 中增加 ID。指令需要同时看到这些图时，用 `conditioning_multidataset_sampling=combined`。把要编辑的原图放在第一位，每个参考文件夹都要有配对文件，并在指令中按顺序编号。辅助参考的构图不同时用 `reference_loose`。combined 模式把指令放在目标图侧。
- **图像修复。** 手头只有清晰原图时，在训练目标项中添加下面的块，**不要同时**为它关联预制参考图。SimpleTuner 会在启动时生成并保存模糊版作为参考，清晰原图仍是目标。可以写“去除模糊，保持图像内容不变”。验证仍用单独留出的图对。[其他条件图生成器](../CONTROLNET.zh.md)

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

## 4. 启动训练并检查验证结果

```bash
simpletuner train
```

首次训练会在第一步前准备元数据、VAE 潜变量和文本嵌入。编辑前后以及训练和验证各用独立缓存。不要用 4.0 的缓存，也不要拿 4.0 的检查点在 4.6 里续训。两者的潜变量归一化不同。

使用官方 4.6 模型的 `main` 分支时，SimpleTuner 会在写入缓存前加载独立的文本投影组件（[BF16](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-bf16) / [FP8](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-fp8) / [NF4](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-nf4)），无需为投影 Qwen 的 13 层特征下载 Transformer 分片。自定义 4.6 检查点和其他修订版本使用各自的投影权重。

投影后，每个 token 的特征维度从 53,248 降至 4,608。以 BF16 存储时，512 个 token 的描述投影后约占 4.5 MiB，原始特征约占 104 MiB。设置 `--text_embed_full_cache` 可保留原始特征。训练文本编码器或对 `llm_cond_norm` 或 `llm_cond_proj` 应用 LoRA 时，SimpleTuner 也会自动保留原始特征。

投影缓存的键包含投影权重的来源和修订版本。更新后首次运行时，SimpleTuner 会重新生成旧的 4.6 投影缓存。

SimpleTuner 的 4.6 验证不使用 CFG。从 12 步开始，不使用负面提示词、4.0 的提示词扩写器或独立的无条件 Transformer。比较检查点时使用相同的验证图对、种子和分辨率。把参考图、目标图和编辑结果摆在一起，分别看该改的地方是否改了、不该改的地方有没有漂移。

### 第一轮跑通后怎么调

第一轮保留秩 32 和入门预设的学习率。先保存并检查一个较早的检查点，再决定是否延长训练。如果编辑不明显，先查配对对齐和描述。如果后期检查点的编辑更强，却重画了无关细节，先用同一组留出产品对比早期检查点，再决定是否提高秩或继续训练。

### 推理时的 Snapback

SimpleTuner 验证显示模型的原始输出。官方实现和 ComfyUI 编辑工作流还可以使用 **Snapback**。它把解码结果与第一张参考图比较，在变化很小的区域恢复原始像素。连续做局部编辑时很有用，但也有可能撤销轻微换色或弱全局风格调整。先关闭 Snapback 比较基础模型和 LoRA，再用实际推理流程测试。[官方 Snapback 说明](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md#keeping-unedited-pixels-exact-snapback)

## 5. 常见问题

| 现象 | 优先检查 |
| --- | --- |
| 找不到参考图，或预览看起来像文生图 | 检查相对路径和扩展名、`conditioning_data`、`source_dataset_id` 和示例中的验证设置。 |
| 编辑改变了主体的位置或取景 | 检查原始配对是否对齐及共享裁剪。已经对齐的配对适合用严格模式。 |
| 第一步之前显存不足 | 尝试 `offload_during_startup=true`。训练中仍不够时，减少参考图、降低分辨率或选原生量化版。 |
| 小字或细微修补消失 | 确保训练裁剪和分辨率下还能看清细节，对照关闭 Snapback 的输出。 |
| 没有运行验证 | 开启 `ideogram_validation=true`，将 `validation_steps` 设为正数，并查看日志中的编辑验证样本数量。 |

## Ideogram 4.0

继续用 4.0 时，指定 `model_flavour=fp8` 或 `model_flavour=nf4`。未指定版本时，显式使用官方 4.0 仓库也会选中对应旧版本。自定义 4.0 检查点则需要显式指定版本。4.0 仅支持文生图，可以使用投影后的文本缓存，不加载 4.6 的训练助手。旧的提示词扩写器和非对称 CFG 仅适用于 4.0。
