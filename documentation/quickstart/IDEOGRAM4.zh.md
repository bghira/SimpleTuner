# Ideogram 4.6 Dev 快速开始

Ideogram 4.6 Dev 是 `model_family=ideogram` 的默认检查点。BF16 版（`model_flavour=4.6`）支持文生图训练，也可选择使用参考图。请先获取所用 Hugging Face 仓库的访问权限。

## 开始训练

按[安装指南](../INSTALL.zh.md)安装 SimpleTuner。在源码目录中复制 BF16 示例配置及其共用数据加载配置，然后开始训练。该配置使用 Domokun 演示数据集并启用验证。

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

## 检查点和内置配置

| 变体 | 发布的权重 | 内置 LoRA 配置 |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | 使用 BF16 示例并更改变体 |

使用 `base_model_precision=no_change` 以发布精度加载权重，使用 `mixed_precision=bf16` 训练。仅 BF16 transformer 权重就需要约 18 GiB，不含激活、辅助适配器、文本编码或验证。建议从批量大小 1 和梯度检查点开始。显存档位仅供起步参考，并非 4.6 实测最低需求。在 CUDA 上可选择原生 FP8 或 NF4 节省显存。NF4 需要 CUDA 和 bitsandbytes。Apple Silicon 上建议使用 BF16，MPS 上 FP8 加载时会反量化，不节省模型内存。

## LoRA 和验证

内置配置使用标准 PEFT LoRA，并通过 `lora_format=comfyui` 导出 ComfyUI 的融合键。目标包括融合 QKV、注意力输出和前馈投影。三个 4.6 变体的标准 LoRA 训练均默认加载并冻结 [Ostris Ideogram 4.6](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors)。设置 `disable_assistant_lora=true` 可跳过下载和加载，设置 `assistant_lora_path` 可更换适配器。验证时默认禁用该辅助适配器。

设置 `ideogram_validation=true` 可生成验证样本，建议从 `validation_num_inference_steps=12` 开始。Ideogram 4.6 不使用 CFG、负面提示词或单独的无条件 transformer。不要启用 4.0 的提示词扩写器。

## 描述、参考图和缓存

文生图训练可使用自己的描述，也可修改[随附的数据加载配置](https://github.com/bghira/SimpleTuner/blob/main/simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json)。设置 `ideogram_auto_json=true` 会将纯文本包装为 Ideogram JSON 格式。结构化描述可包含 `high_level_description`、`style_description` 以及含背景和元素的 `compositional_deconstruction`。不添加参考图数据集时，模型按文生图方式训练。

编辑训练通过 `conditioning_data` 将一个或多个条件数据集关联到目标数据集，并按文件名配对。对齐裁剪用 `reference_strict`，允许不同宽高比时用 `reference_loose`。预处理后的参考图边长必须是 32 像素的倍数。将编辑指令写入目标描述，SimpleTuner 会保留原文，包括带 `instruction_caption` 的 JSON。设置 `validation_using_datasets=true` 验证配对参考图，也可通过提示词库提供参考图。更多示例见[数据加载指南](../DATALOADER.zh.md)。

从 4.0 迁移时使用新的缓存和输出目录。4.6 的 VAE 潜变量归一化不同，文本缓存保存未经投影且不填充的 13 层 Qwen 特征。512 个 token 在序列化前约占 104 MiB。示例使用 `cache/vae/ideogram46` 和 `cache/text/ideogram46`。请新建训练任务，不要从 4.0 的检查点或适配器继续训练。

## Ideogram 4.0

使用 `model_flavour=fp8` 或 `model_flavour=nf4` 可继续使用 Ideogram 4.0。未指定变体时，显式使用官方 4.0 仓库也会选中旧变体。自定义 4.0 检查点请显式指定变体。4.0 仅支持文生图，可缓存投影后的文本嵌入，不加载 4.6 的辅助适配器。旧版 CFG、`ideogram_load_unconditional_transformer` 和提示词扩写器仅适用于 4.0。
