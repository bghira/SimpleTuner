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
