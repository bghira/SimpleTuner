# Solstice 快速入门

[Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) 是一个 6200 万参数的流匹配 transformer，用于绘制带透明背景的 32x32 像素画精灵图。它直接处理 RGBA 像素，不使用 VAE，并通过 T5Gemma 2B 文本编码器读取提示词。SimpleTuner 可为其训练标准 LoRA。

## 要求

- 需要访问受限仓库 [`google/t5gemma-2b-2b-ul2`](https://huggingface.co/google/t5gemma-2b-2b-ul2)。请先接受其条款，然后运行 `hf auth login`。
- 缓存描述文本时，文本编码器约需 5 GB 显存。训练开始前会将其卸载。

## 开始训练

示例使用公开的精灵图数据集训练金色风格：

```bash
simpletuner train example=solstice/62m/default/peft-lora
```

## 使用自己的数据集

请使用 32x32 的图像，并保留透明背景：alpha 超过一半的像素视为不透明。更大的图像会被缩放，这会使像素画变模糊，因此请先用适合精灵图的方法自行缩小。如需触发词，请将其放在每条描述的开头。

```json
[
  {
    "id": "my-sprites",
    "type": "local",
    "instance_data_dir": "/datasets/my-sprites",
    "caption_strategy": "textfile",
    "crop": false,
    "resolution": 32,
    "resolution_type": "pixel",
    "minimum_image_size": 32
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/solstice"
  }
]
```

描述和验证提示词会自动加上前缀 `pixel art, 32px, `，因为模型就是这样训练的。请勿自行添加。文本会在 64 个 token 处截断。

## 行为

- LoRA 覆盖 transformer 块的所有注意力层和前馈层。如需减少训练层，请设置 `peft_lora_target_modules`。
- 与基础模型的训练相同，每个批次的一半使用自条件，且损失对精灵图轮廓的权重高于透明背景。
- 梯度检查点已关闭，因为模型很小，不需要它。
- 验证使用 Heun 方法。30 步、引导值 4 与基础模型的参考设置一致。请将 `disable_benchmark` 设为 `true`：与基础模型对比图中的标签会遮住这么小的图像。
- 训练仅使用 T5Gemma 文本编码器。在较小的 [Solstice Prism](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) 文本编码器下，具名角色和部分风格的 LoRA 效果可能变弱或消失。Solstice 仓库中的训练脚本会混合使用多种编码器来避免这一问题。

## 输出

`pytorch_lora_weights.safetensors` 使用 Solstice 自己的 LoRA 格式：`<module>.A` 和 `<module>.B` 张量，rank 和 alpha 保存在元数据中。它可用于 Solstice 仓库中的脚本，也可用于 `init_lora`。
