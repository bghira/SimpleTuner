# Kandinsky 6 Video 快速入门

Kandinsky 6 Pro 使用 `kandinsky6_video`，它与 Kandinsky 5 Video 是不同的模型系列。下面的示例使用 Kandinsky Lab 的 [Kandinsky 6.0 Pro Distill 5s INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-INT8-ConvRot) 检查点训练 PEFT LoRA。

选择 `pro-distill-5s-int8-convrot`，设置 `model_type: lora`、`lora_type: standard`、`mixed_precision: bf16` 和 `base_model_precision: no_change`。SimpleTuner 会安装 SDNQ。加载器直接读取发布的 INT8 张量和逐行缩放值，不下载 BF16 transformer，也不重新量化权重。INT8 transformer 单独占用约 35 GB 磁盘空间，尚未计入文本编码器、VAE 或训练显存。

[示例配置](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/kandinsky6_video/pro-distill-5s-int8-convrot/default/peft-lora) 使用批大小 1、梯度检查点和带字幕的视频数据集。请根据自己的视频修改数据后端。宽高须为 16 的倍数，帧数须为 `4n+1`，并为此模型新建潜变量和文本缓存。建议先用短片检查内存占用和验证效果。

训练损失监督每个 PiFlow 区段起点的速度。验证仍使用检查点的 PiFlow 调度器，在引导值 `1.0` 下积分完整的策略网格。先试用示例的 10 步，并在长时间训练前与基线样本对比。这是有监督的 LoRA 微调，不是复现原始蒸馏流程。

## 选择模型变体

| 变体 | 训练 | 验证 |
| --- | --- | --- |
| `pro-distill-5s-int8-convrot`（默认） | 标准 PEFT LoRA | PiFlow，引导强度 1.0 |
| `pro-distill-5s` | 标准 PEFT LoRA 或全参数微调 | PiFlow，引导强度 1.0 |
| `pro-5s-int8-convrot` | 标准 PEFT LoRA | 支持无分类器引导的流匹配 |
| `pro-5s` | 标准 PEFT LoRA 或全参数微调 | 支持无分类器引导的流匹配 |

非蒸馏 Pro 变体在验证引导强度大于 1 时，分别使用正向提示词和负向提示词进行预测。它们还支持 AnyFlow 和 TwinFlow 视频训练，与原有的 PiFlow 配方独立。验证蒸馏训练时请使用对应的采样器。

## 条件输入和训练选项

- **图像生成视频。** 在视频数据集中设置 `video.is_i2v: true`，即可自动提取首帧。若需首尾帧条件输入，请按顺序关联两个 `reference_strict` 条件数据集，参考图像和视频的文件名去掉扩展名后应一致。用数据集验证时会使用对应的参考图像。没有参考图像时，只根据文本生成。
- **音频和视频。** 在视频数据集中设置 `audio.auto_split: true`，即可同时用视频的音轨训练。Kandinsky 6 使用 44.1 kHz 单声道音频。验证会生成音频并封装到视频中。没有配对音频时，视频训练配方不变，验证视频没有声音。这是音视频联合生成，不是用音频作为视频的条件输入。请将源视频及其音轨一起裁剪到训练片段的长度，并使用配置中的帧率。
- **正则化和显存管理。** 支持 TREAD、LayerSync、CREPA、XM 噪声候选选择、DiffusionBlocks、梯度检查点配置和 Musubi 模块交换。设置 `assistant_lora_path` 可在训练时加入兼容且冻结的 PEFT LoRA。没有内置的辅助 LoRA。
- **激活卸载。** 设置 `gradient_checkpointing_offload_attention: true` 可将保存在 CUDA 上的注意力张量移至 CPU。启用 `gradient_checkpointing: true` 后，使用 `torch-ffn` 仅重计算前馈层，或使用 `unsloth-ffn` 同时卸载前馈层的检查点输入。`unsloth` 则对整个块应用梯度检查点并卸载输入。两种 Unsloth 后端均需要 CUDA。
- **Self-Flow。** 用 `crepa_feature_source: self_flow`、`use_ema: true` 和 `crepa_teacher_block_index` 启用 CREPA。视频按图块设置噪声时间，配对音频每段仍使用一个时间步。
- **内部引导和滑块。** 启用 `internal_guidance_enabled`，并用 `validation_internal_guidance_scale` 在验证时引导视频。训练滑块 LoRA 时，设置 `slider_lora_target: true`，并在数据集中设置带正负号的 `slider_strength`。滑块不会改变已冻结的辅助适配器的强度。
- **MixFlow 和计划采样。** 用 `mixflow_enabled` 使音频和视频共享噪声插值，或设置 `scheduled_sampling_max_step_offset`，用学生模型的短步滚动进行训练。Pro Distill 的滚动使用起点速度，验证依然使用 PiFlow 网格。
- **组合限制。** MixFlow 和计划采样不能同时使用，也不能与 CREPA Self-Flow 一起使用。AnyFlow 或 TwinFlow 不能与 TREAD 或配对音频一起使用。INT8 ConvRot 仅支持 LoRA，不支持 LyCORIS 或微调文本编码器。
