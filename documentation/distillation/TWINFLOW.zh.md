# TwinFlow（RCGM）少步训练

TwinFlow 是围绕 **递归一致性梯度匹配（RCGM）** 的轻量少步方案。它 **不在 `distillation_method` 主选项内**——需要通过 `twinflow_*` 标志直接启用。加载器会将从 Hub 获取的配置默认设置为 `twinflow_enabled=false`，确保普通 Transformer 配置不受影响。

SimpleTuner 中的 TwinFlow：
* 请使用受支持的流匹配模型。在 SimpleTuner 5.2.0 中，Diff2Flow 桥接和对抗分支属于内部功能，无法通过训练器配置启用。
* 默认使用 EMA 教师；围绕教师/CFG 路径的 RNG 捕获/恢复 **始终开启**，以匹配参考 TwinFlow 行为。
* 负时间语义的符号嵌入已经接入 Transformer，但仅在 `twinflow_enabled=true` 时启用；HF 配置未启用不会改变行为。
* 训练器使用 RCGM 和真实速度损失。少步生成时使用 `0.0` 的引导值。
* W&B 日志可输出实验性的 TwinFlow 轨迹散点图（理论未验证）用于调试。

---

## 快速配置（flow-matching 模型）

在常规配置中加入 TwinFlow 项（`distillation_method` 保持未设置/null）：

```json
{
  "model_family": "sd3",
  "model_type": "lora",
  "pretrained_model_name_or_path": "stabilityai/stable-diffusion-3.5-large",
  "output_dir": "output/sd3-twinflow",

  "distillation_method": null,
  "use_ema": true,

  "twinflow_enabled": true,
  "twinflow_target_step_count": 2,

  "learning_rate": 1e-4,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 4,
  "mixed_precision": "bf16",
  "validation_guidance": 0.0,
  "validation_num_inference_steps": 2
}
```

---

## 预期表现（论文数据）

来自 arXiv:2512.05150（PDF 文本）：
* 推理基准在 **单张 A100（BF16）** 上测得，吞吐（batch=10）与延迟（batch=1）均在 1024×1024 下测试。文中未给具体数值，只说明硬件条件。
* **GPU 内存对比**（1024×1024）显示 Qwen-Image-20B（LoRA）与 SANA-1.6B 在 TwinFlow 下可运行，而 DMD2 / SANA-Sprint 可能 OOM。
* 训练配置（表 6）列出 **batch size 128/64/32/24** 与 **训练步数 30k–60k（或 7k–10k 短周期）**；使用恒定学习率，EMA 衰减常为 0.99。
* PDF **未报告** 总 GPU 数、节点布局或墙钟时间。

这些仅作方向性参考，不是保证。精确硬件/运行时间需作者确认。

---

## 关键选项

* `twinflow_enabled`: 开启 RCGM 辅助损失；保持 `distillation_method` 为空并禁用 scheduled sampling。配置缺失时默认 `false`。
* `twinflow_target_step_count`（推荐 1–4）：用于训练并复用于验证/推理。由于 CFG 已内置，guidance 被强制为 `0.0`。
* 设置 `use_ema: true`，让 TwinFlow 使用 EMA 权重作为教师。
* RNG 捕获/恢复：始终开启以匹配参考 TwinFlow 实现，没有关闭开关。
* 符号嵌入：`twinflow_enabled` 为 true 时，向支持 `timestep_sign` 的 Transformer 传递 `twinflow_time_sign`；否则不使用额外嵌入。

---

## 训练与验证流程

1. 按照常规流匹配流程训练。启用 `use_ema`，并关闭计划采样和蒸馏。
2. 验证自动切换到 **TwinFlow/UCGM 调度器**，使用 `twinflow_target_step_count` 步并设置 `guidance_scale=0.0`。
3. 导出管线需手动设置调度器：

```python
from simpletuner.helpers.training.custom_schedule import TwinFlowScheduler

pipe = ...  # your loaded diffusers pipeline
pipe.scheduler = TwinFlowScheduler(num_train_timesteps=1000, prediction_type="flow_matching", shift=1.0)
pipe.scheduler.set_timesteps(num_inference_steps=2, device=pipe.device)
result = pipe(prompt="A cinematic portrait, 35mm", guidance_scale=0.0, num_inference_steps=2).images
```

---

## 日志

* 当 `report_to=wandb` 且 `twinflow_enabled=true` 时，训练器可记录实验性的 TwinFlow 轨迹散点图（σ vs tt vs sign）。该图仅用于调试，在 UI 中会标注 “experimental/theory unverified”。

---

## 排障

* 如果单步生成效果不佳，请将 `twinflow_target_step_count` 设为 2 到 4，并使用 `0.0` 的引导值。
* **Teacher/Student 漂移**：RNG 对齐始终开启，漂移应来自模型不匹配而非随机差异。如果 Transformer 不支持 `timestep_sign`，请关闭 `twinflow_enabled`，或先让模型消费该信号再启用 TwinFlow。
