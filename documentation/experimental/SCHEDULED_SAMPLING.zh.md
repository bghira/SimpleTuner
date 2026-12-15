# Scheduled Sampling（Rollout）

## 背景

标准扩散训练依赖“Teacher Forcing”。我们取一张干净图像，加入精确量级的噪声，并让模型预测该噪声（或速度/原图）。输入始终是“完美”的噪声——严格落在理论噪声日程上。

然而在推理（生成）阶段，模型会以自身输出作为下一步输入。如果在 $t$ 步出现小误差，该误差会传到 $t-1$，逐步累积，导致生成偏离有效图像流形。训练（完美输入）与推理（不完美输入）的差异称为 **Exposure Bias**。

**Scheduled Sampling**（此处也称“Rollout”）通过在训练中让模型使用自身输出来缓解这一问题。

## 工作原理

训练循环会偶尔执行一次小型推理，而不是直接对干净图像加噪：

1.  选择 **目标时间步** $t$（我们想训练的步）。
2.  选择 **源时间步** $t+k$（更靠后的、更噪的步）。
3.  使用模型 *当前* 权重，从 $t+k$ 实际生成（去噪）到 $t$。
4.  将该自生成的、略有瑕疵的 $t$ 步 latent 作为训练输入。

这样模型会看到自己生成的真实误差与伪影，并学会“纠正自身错误”，把生成拉回到有效路径。

## 配置

该功能为实验性，会增加计算开销，但能显著提升提示词遵循度与结构稳定性，尤其在小数据集（Dreambooth）上。

启用它需要设置非零的 `max_step_offset`。

### 基础设置

在 `config.json` 中加入：

```json
{
  "scheduled_sampling_max_step_offset": 10,
  "scheduled_sampling_probability": 1.0,
  "scheduled_sampling_sampler": "unipc"
}
```

### 选项参考

#### `scheduled_sampling_max_step_offset`（Integer）
**默认：** `0`（禁用）
每个选中的样本随机执行 1 到 `scheduled_sampling_max_step_offset` 步 rollout。噪声上限可能缩短这一过程。

#### `scheduled_sampling_step_stride`

正整数，默认为 `1`。指定每步 rollout 跨越的训练刻度数，与验证设置无关。流匹配有 1000 个刻度时，步幅为 32、最大偏移为 1，只需一次前向传播即可将噪声比例从 0.512 降到 0.480。离散扩散使用调度器索引。若起点超过噪声上限，则缩短第一步。

#### `scheduled_sampling_probability`（Float）
**默认：** `0.0`
任意 batch 样本进行 rollout 的概率（0.0–1.0）。
*   `1.0`：每个样本都 rollout（计算最重）。
*   `0.5`：50% 样本为标准训练，50% 为 rollout。

#### `scheduled_sampling_ramp_steps`（Integer）
**默认：** `0`
若设置，将在指定步数内把概率从 `scheduled_sampling_prob_start`（默认 0.0）线性提升到 `scheduled_sampling_prob_end`（默认 0.5）。
> 🟢 **提示：** 这相当于“热身”。让模型先学会基本去噪，再引入纠错任务。

#### `scheduled_sampling_sampler`（String）
**默认：** `unipc`
DDPM 使用所选求解器。流匹配和 EDM 在噪声比例空间中使用欧拉法。
*   **可选项：** `unipc`（推荐，快且准）、`euler`、`dpm`。

### ReflexFlow

ReflexFlow 仅用于执行了 rollout 的样本。流匹配默认启用。预测 epsilon、v 或干净样本时，设置 `scheduled_sampling_reflexflow=true` 即可启用。

*   `scheduled_sampling_reflexflow_alpha`：基于曝光偏差的损失权重缩放（频率补偿）。
*   `scheduled_sampling_reflexflow_beta1`：方向性抗漂移正则项缩放（默认 10.0，与论文一致）。
*   `scheduled_sampling_reflexflow_beta2`：频率补偿损失缩放（默认 1.0）。

SimpleTuner 将预测转换为朝向噪声的速度来对齐方向。对 rollout 状态的原生损失，权重为 1 加上 alpha 乘以归一化的速度差绝对值，再将结果平方。参考预测不参与反向传播。这种 [ReflexFlow](https://arxiv.org/abs/2512.04904) 变体只需一次带梯度的前向传播。

### 性能影响

每一步都处理完整批次，包括已完成的样本。计算量取决于所有进程中的最大深度。alpha 非零时，频率补偿需要一次额外的参考前向传播。所有进程都没有活跃样本时，无需额外的前向传播。

HDiT+ 可以将计划采样与 XM 噪声候选结合使用。同一图像的所有候选共用一个深度。最后一个出口根据 ReflexFlow 加权后的损失选出噪声。较早的出口使用同一噪声和原生损失。两个候选会使 rollout 批次大小翻倍。
