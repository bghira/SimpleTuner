# 用 Clef-2 分派工单

[Cloudflare/clef-2](https://huggingface.co/Cloudflare/clef-2) 一次前向计算即可为所有问题的候选答案打分。示例分派客服团队并标记紧急工单。两条训练记录和一条留出记录用于验证流程。衡量质量时请增加样本。

[安装](../INSTALL.zh.md)后，为 BF16 版本预留约 106 GiB 磁盘空间，并为检查点另留空间。两种模式都加载 Qwen4-35B-A3B MoE 主干和 1.09 亿参数的联合决策头。块交换会将 n-gram 表保留在主机内存中。启用 `trust_remote_code` 前先检查固定版本的代码。

## 1. 准备记录

在仓库根目录创建 `config/clef2` 和两个数据文件夹。按下方路径保存各文件。程序会递归查找 JSONL，请把评估文件夹放在训练文件夹外。

`data/clef2/train/tickets.jsonl`

```jsonl
{"state":"Please send a copy of my invoice.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
{"state":"Our service is down for everyone.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"support","urgent":true}}
```

`data/clef2/dev/tickets.jsonl`

```jsonl
{"state":"Can I get the invoice for July?","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
```

`choice` 使用选项 ID，`noul` 使用布尔值，`score` 使用从 0 开始的索引。每行至少标注一个问题，未标注的问题提供上下文。图像、视频和部分标注见[决策记录](../DATALOADER.zh.md#decision)。

## 2. 选择训练对象

保存这两个文件。在 WebUI 中选择 **Clef-2 → Decision head only**，添加两个决策数据集，在 **Validation → Held-out decision datasets** 下选择 `dev`。

`config/clef2/multidatabackend.json`

```json
[
  {
    "id": "train",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/clef2/train"
  },
  {
    "id": "dev",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/clef2/dev"
  }
]
```

`config/clef2/config.json`

```json
{
  "model_family": "clef2",
  "model_flavour": "base",
  "pretrained_model_name_or_path": "Cloudflare/clef-2",
  "trust_remote_code": true,
  "model_type": "full",
  "data_backend_config": "config/clef2/multidatabackend.json",
  "output_dir": "output/clef2",
  "mixed_precision": "bf16",
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "gradient_checkpointing": true,
  "musubi_blocks_to_swap": 1,
  "tokenizer_max_length": 512,
  "optimizer": "torch-adamw",
  "learning_rate": 0.00002,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 1,
  "max_train_steps": 0,
  "checkpoint_step_interval": 2,
  "eval_dataset_id": [
    "dev"
  ],
  "eval_steps_interval": 1,
  "num_eval_images": 1,
  "tracker_project_name": "clef2-tickets",
  "report_to": "none",
  "seed": 42
}
```

`full` 仅更新联合决策头。要训练 **Qwen4 backbone adapters**，请修改以下字段并使用新的输出目录。联合决策头保持冻结。[Qwen4 内存设置](QWEN4.zh.md#performance-tuning)也适用于主干。要训练 LoKr，将 `lora_type` 设为 `lycoris`，并将 `lycoris_config` 指向 LoKr JSON 文件。

```json
{
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "output_dir": "output/clef2-lora"
}
```

### 训练速度

每个 BF16 优化器步骤处理一条含有两个已标注问题的合成工单，批量大小为 1，启用梯度检查点。各列为每步平均秒数。每种长度先预热两步，再分别测量 10、8 和 6 步，期间不做评估或保存。数据仅反映吞吐量。

| 设备 | 训练方式 | 209–210 个 token | 1024 个 token | 2048 个 token | 显存峰值 |
| --- | --- | ---: | ---: | ---: | ---: |
| H100 SXM 80 GB | 仅训练决策头 | 0.228 | 0.278 | 0.359 | 68.17 GiB |
| H100 SXM 80 GB | LoRA (r=16, α=16) | 0.704 | 0.730 | 0.751 | 70.98 GiB |
| H100 SXM 80 GB | LoKr (dim=2, α=2, factor=4, ×0.5) | 0.936 | 0.781 | 0.963 | 70.91 GiB |
| M3 Max 128 GiB | 仅训练决策头 | 1.871 | 1.970 | 2.589 | — |
| M3 Max 128 GiB | LoRA (r=16, α=16) | 1.257 | 3.371 | 6.714 | — |
| M3 Max 128 GiB | LoKr (dim=2, α=2, factor=4, ×0.5) | 3.309 | 5.688 | 9.468 | — |

两次仅训练决策头的测试均将 `musubi_blocks_to_swap` 设为 `0`，此时 n-gram 表会自动保留在主机内存中。在 H100 上训练适配器时，保留这一设置，并将 `ramtorch` 设为 `true`、`ramtorch_transformer_percent` 设为 `0`。这样只有该表留在 CPU 上，同时启用 LoKr 的旁路模式。显存每 0.5 秒采样一次，实际瞬时峰值可能更高。

M3 Max 上的适配器训练交换一个解码器块。在即时执行模式下，Qwen4 会用 Metal 着色器加速受支持的冻结专家和分组 RMSNorm。训练主干时还会加速门控增量注意力和因果卷积。浮点运算顺序不同可能导致适配器梯度发生变化。 在 LoKr JSON 文件中将 `bypass_mode` 设为 `true` 后，M3 Max 在相同长度下的每步用时分别为 1.425、4.421 和 8.047 秒。

在 Apple M5 GPU 上，SimpleTuner 会在保持 M3 内核不变的同时自动启用 Metal 4 着色器路径：用于冻结专家的 Metal 4 `mpp::tensor_ops::matmul2d` 神经加速器（带 `simdgroup_matrix` 回退）、用于门控增量注意力的 8-simdgroup 线程组缓存扫描与双通道并发 `qk_grad`、带时间并行权重梯度的 4 通道向量化因果卷积，以及降至 64 行的分组 RMSNorm 启用阈值。在 Apple M5 Pro（16 核 GPU、48 GiB 统一内存、macOS 27.3、PyTorch 2.16.0）上的独立 BF16 内核基准测试中，M5 路径在 2,048 个 token 的专家层上快 **1.94×**（前向 10.69 ms / 反向 8.94 ms，M3 着色器为 19.39 ms / 18.67 ms），在 4,096 个 token 上快 **约 2.7×**；2,048 个 token 的门控增量注意力快 **1.29–1.31×**（15.98 ms 对比 20.65 ms）；因果卷积前反向过程快 **1.43–4.38×**；64–512 行分组 RMSNorm 比 PyTorch 快 **1.4–4.3×**，且输出与参考实现一致。完整的 BF16 Clef-2 训练需要超过 48 GiB 统一内存，因此在 M5 上进行端到端训练需要更高内存的配置（例如 96+ GiB）。

在 8,192 个 token 下，H100 预热三步后测量了 16 步。仅训练决策头、LoRA 和 LoKr 的每步平均用时分别为 **0.823 秒**、**1.184 秒**和 **1.406 秒**。两种适配器均采用 [Qwen4 的 H100 配置](QWEN4.zh.md#performance-tuning)，通过 `unsloth` 将检查点输入卸载到 CPU，启用预取和 Inductor 分区域编译。LoRA 的秩和 alpha 均保持为 16。计入加载和编译时间，LoRA 第一步在服务器启动 268 秒后完成。

## 3. 运行与评估

从仓库根目录启动服务器。在 WebUI 查看进度，或在另一个终端执行两条请求。

```bash
simpletuner server --port 8001 --env clef2
```

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

`loss/val/dev` 和 `eval/decision_accuracy/dev` 先在每条记录内对已标注问题取平均，再等权平均所有记录。恢复训练时，保持模式、数据、采样器和进程布局不变，将 `resume_from_checkpoint` 设为 `latest`。

## 4. 重新加载结果

如果 Cloudflare 的 `load_release_model` 提示缺少 `xgrammar`，请在推理环境中运行 `python -m pip install xgrammar`。使用 SimpleTuner 的 Qwen4 加载器训练时无需安装此软件包。

用同一版本的[模型和加载器](https://huggingface.co/Cloudflare/clef-2#usage)获取 `model` 和 `processor`。将训练好的权重加载到 `model.head`。配套的 `joint_head_config.json` 位于同一目录。

```python
from safetensors.torch import load_file

model.head.load_state_dict(load_file("output/clef2/pipeline/joint_head.safetensors"), strict=True)
```

使用 PEFT LoRA 时保留原始决策头，把适配器加载到主干。使用 LoKr 时请参照导出的 README 和 `lycoris_config.json`。

```python
model.language_model.load_adapter("output/clef2-lora")
```
