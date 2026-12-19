# 用文本和对话训练 Qwen4 LoRA

本教程用 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 把工单分到 `billing` 或 `access`。你将检查数据，训练四步，用两条未见过的工单评估模型，再加载 LoRA 推理。这个小数据集用于验证流程。衡量准确率需要更多样本。

**监督微调**学习回答，**持续预训练**学习原始文本，两者都预测下一词元。SimpleTuner 冻结基础模型，更新 PEFT LoRA 或 LyCORIS LoKr 适配器。此处不支持全参数训练或从零预训练。

## 1. 规划内存并安装

[Qwen4](https://huggingface.co/blog/qwen4) 主模型约有 350 亿参数，另有约 205 亿参数用于分层 n-gram 嵌入表。仅 BF16 权重就占约 104 GiB。请为下载、检查点和缓存预留磁盘空间，为激活值预留显存。本例使用一张 H200 或 B200 等大显存 BF16 GPU。显存较小时先看第 7 节。

使用包含文本验证功能 [#3987](https://github.com/bghira/SimpleTuner/pull/3987) 的版本。如果该 PR 尚未合并，请在克隆后进入新目录，依次执行 `git fetch origin pull/3987/head` 和 `git switch --detach FETCH_HEAD`。以下命令适用于 Linux 和兼容 CUDA 13.2 的驱动。其他平台见[安装指南](../INSTALL.zh.md)。后续命令都在仓库根目录执行。

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

启用 `trust_remote_code` 前请审查检查点代码。即使检查数据也会运行分词器和处理器。默认 Hub ID 使用 SimpleTuner 固定的版本，推理时请保持一致。

## 2. 分开准备训练和评估数据

请在新目录中操作。下列命令会创建或覆盖两个 UTF-8 JSONL 文件，每行一条完整记录。扫描会递归搜索子目录，因此请把评估目录放在训练目录之外。

```bash
mkdir -p config/qwen4 data/qwen4/train data/qwen4/dev
cat > data/qwen4/train/samples.jsonl <<'JSONL'
{"prompt":"Route: I was charged twice.","completion":"billing"}
{"prompt":"Route: Reset my password.","completion":"access"}
{"prompt":"Route: Change my card.","completion":"billing"}
{"prompt":"Route: My account is locked.","completion":"access"}
JSONL
cat > data/qwen4/dev/samples.jsonl <<'JSONL'
{"prompt":"Route: I cannot sign in.","completion":"access"}
{"prompt":"Route: I need a refund.","completion":"billing"}
JSONL
```

在加载权重前，用训练时的分词器和对话模板检查两个集合。

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 2048
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 2048
```

训练集应有 4 条记录、8 个监督词元，评估集应有 2 条记录、4 个监督词元，两者都没有超限记录。总词元数和监督词元数的差值表示仅提供上下文的部分。

### 选择监督目标

以下是可替换示例数据的格式。支持 JSONL、JSON 数组、带表头和字符串字段的 CSV 以及 Parquet。可用数据集的 `record_file` 指定单个相对文件路径。嵌套对话应保留结构。

```jsonl
{"text":"Each dispatch begins with a station code and ends with a timestamp."}
{"prompt":"Route: Send another receipt.","completion":"billing"}
{"messages":[{"role":"system","content":"Reply with a category."},{"role":"user","content":"I lost my password."},{"role":"assistant","content":"access"}]}
{"instruction":"Route this request","input":"The charge is incorrect.","output":"billing"}
{"conversations":[{"from":"human","value":"My login expired."},{"from":"gpt","value":"access"}]}
```

- **纯文本**逐个预测下一词元，包括追加的结束标记。在语义边界切分长文档，每条记录都有独立上下文。
- **问答对**、Alpaca 和 ShareGPT 学习回答。若 `prompt` 和 `completion` 都是消息列表，只有后者中的助手回复作为目标。
- **对话**可用系统消息开头，随后用户和助手轮流发言。模型学习助手回答和工具调用。工具返回值是上下文。工具 ID 和 `reasoning_content` 见[记录格式](../DATALOADER.zh.md)。

### 加入图像和视频

保持 `dataset_type` 为 `text`。路径相对于数据集根目录。没有占位符时，媒体归入第一条用户消息。要指定位置，请让同类占位符与对应的文件按顺序一一匹配。

```jsonl
{"prompt":"Which fruit is shown?","completion":"A pear.","images":["media/pear.jpg"]}
{"messages":[{"role":"user","content":[{"type":"video"},{"type":"text","text":"What happens?"}]},{"role":"assistant","content":"A train stops."}],"videos":["media/train.mp4"],"media_kwargs":{"num_frames":8}}
```

视频使用 `num_frames` 或 `fps`，二选一。媒体展开和对话模板均计入 `tokenizer_max_length`。默认值为 16,384，范围为 2–1,048,576。超限记录无法通过检查。达到模型上限前，显存或算力就可能不足。

### 从 Hub 导入数据集

此可选步骤在独立目录新建文件。列映射为 `目标=来源`。检查并处理超长记录，将下方配置中的训练目录改为导入目录，另留同类数据用于评估。

```bash
simpletuner text import tatsu-lab/alpaca data/alpaca/train.jsonl \
    --split train --limit 100 --column instruction=instruction \
    --column input=input --column output=output
simpletuner text inspect data/alpaca --trust-remote-code --context-length 2048
```

## 3. 配置采样

保存为 `config/qwen4/multidatabackend.json`。下一节的训练配置会留出 `dev`。

```json
[
  {
    "id": "train",
    "type": "local",
    "dataset_type": "text",
    "instance_data_dir": "data/qwen4/train",
    "shuffle": true
  },
  {
    "id": "dev",
    "type": "local",
    "dataset_type": "text",
    "instance_data_dir": "data/qwen4/dev",
    "shuffle": false
  }
]
```

采样器每轮打乱记录 ID。设 `shuffle` 为 `false` 可保留顺序。`repeats: 1` 表示读取两遍。为让各进程都有完整批次，末尾可能补入重复记录。每批按最长序列补齐，填充不计入损失。

每个选中数据集按顺序评估前 `num_eval_images` 条记录，保留最后不足一批的记录。此选项名与图像模型共用，在 Qwen4 中表示记录数。即使关闭评估，留出的 ID 也不会参与训练。请至少启用一个训练集。

在 WebUI 的 Model 页面选择 **Qwen4**。通过 **Dataset → Add text dataset** 添加各目录，用 **Preview first record** 检查数据。在 **Validation → Held-out text datasets** 中选择 `dev`。

## 4. 配置 LoRA

保存为 `config/qwen4/config.json`。数据配置和输出路径都相对于启动 SimpleTuner 的目录。

```json
{
  "model_family": "qwen4",
  "model_flavour": "35b-a3b",
  "pretrained_model_name_or_path": "Qwen/Qwen4-35B-A3B",
  "trust_remote_code": true,
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "data_backend_config": "config/qwen4/multidatabackend.json",
  "output_dir": "output/qwen4",
  "mixed_precision": "bf16",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 2048,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "optimizer": "torch-adamw",
  "learning_rate": 0.0001,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 0,
  "max_train_steps": 4,
  "checkpoint_step_interval": 2,
  "eval_dataset_id": ["dev"],
  "evaluation_type": "text",
  "eval_steps_interval": 2,
  "num_eval_images": 2,
  "validation_prompt": "Route: I forgot my login details.",
  "validation_step_interval": 2,
  "validation_num_inference_steps": 16,
  "validation_preview": true,
  "validation_preview_steps": 1,
  "seed": 42,
  "tracker_project_name": "qwen4-routing",
  "report_to": "none"
}
```

秩和 alpha 均设为 16，训练语言解码器的注意力投影层。视觉编码器保持冻结。LoKr 采用独立权重格式，详见 [LyCORIS 配置](../OPTIONS.zh.md)。

正式训练时请增大 `max_train_steps`，并拉长评估和保存间隔。若按轮次训练，将 `max_train_steps` 设为 0，`num_train_epochs` 设为正数。每次实验使用新输出目录。

## 5. 启动并跟踪进度

指定环境名启动服务器后，训练自动开始。保持该终端运行。

```bash
simpletuner server --port 8001 --env qwen4
```

打开 [WebUI](http://127.0.0.1:8001) 或在另一终端检查进度。

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

第 2 和第 4 步应保存检查点并评估。损失衡量给定标准前文时模型为正确的下一词元分配的概率。生成回复则展示模型接着自身输出继续生成时的表现。

| 指标 | 含义 |
| --- | --- |
| `language/cross_entropy` | 训练目标词元的交叉熵 |
| `loss/val/dev` | 按监督词元数加权的评估集平均交叉熵 |
| `eval/perplexity/dev` | 评估损失的指数。在相同数据集和分词器下越低越好。 |
| `eval/token_accuracy/dev` | 概率最高的词元与目标一致的比例 |
| `eval/tokens/dev` | 计分的下一词元数，包括回答结束标记 |

多个评估集的 ID 可列在 `eval_dataset_id` 中。`pooled` 中每个词元权重相同。`evaluation_type: "none"` 仅保留定期损失。按轮次评估时用 `eval_epoch_interval` 替换 `eval_steps_interval`。

`validation_preview_steps: 1` 通过 `validation.text` 流式发送回复。在 `callback:validation` 上按 `data.stream_id` 分组，追加 `data.delta`，当 `data.done` 为真时读取 `data.text`。回复保存在 `output/qwen4/validation_text/`。`validation_num_inference_steps` 限制新增词元数。

恢复中断的训练时将 `resume_from_checkpoint` 设为 `"latest"`，使用原输出目录。保持数据内容、种子、重复、打乱、批大小、梯度累积和分布式布局不变。检查点包含采样位置和优化器状态。

## 6. 加载适配器并比较回复

将 `adapter_config.json` 和 `adapter_model.safetensors` 一起保留在 `output/qwen4/`。训练释放 GPU 后，将下列代码保存为 `infer_qwen4.py`。它使用与验证相同的基础模型版本、处理器和对话格式，并将整个 BF16 模型加载到一张 GPU。

```python
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import Qwen4MoeForConditionalGeneration

from simpletuner.helpers.models.qwen4.model import REPO, REVISION, load_processor

source = Path(snapshot_download(REPO, revision=REVISION))
processor, encoder = load_processor(source)
tokenizer = processor.tokenizer
base = Qwen4MoeForConditionalGeneration.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
).to("cuda")
model = PeftModel.from_pretrained(base, "output/qwen4").eval()

prompt = "Route: I forgot my login details."
ids = encoder.render_tokens(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    reasoning_effort="off",
)
x = torch.tensor([ids], device=model.device)


@torch.inference_mode()
def reply():
    sequence = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=16,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(sequence[0, x.shape[1]:].tolist(), skip_special_tokens=True)


with model.disable_adapter():
    print("Base", reply())
print("LoRA", reply())
```

```bash
python infer_qwen4.py
```

第一次调用暂时禁用适配器。两次均用贪心解码，仅显示新增词元。四步后文字可能仍然相同。选择检查点时请比较多个新提示的输出和评估损失。

## 7. 扩大训练规模

- **仅权重 INT8** 的 `base_model_precision` 支持 `int8-quanto`、`int8-torchao` 和 `int8-sdnq`。把 `quantize_via` 设为 `cpu` 可避免先把完整权重放入 GPU。也可选 `pipeline` 或 `accelerator`。
- **卸载**可用 `musubi_blocks_to_swap`（1–39）或 CUDA/ROCm 上的 `ramtorch`。两者都将 n-gram 表保留在 CPU。Musubi 移动整个解码块，RamTorch 传输投影层，打包的专家权重留在加速器上。为表和传输预留主机内存。
- **长序列**即使分块注意力也有较高开销。先用批大小 1。`kohaku-fa-auto` 会选择兼容的 CuTe 内核。形状重复时可尝试 `dynamo_backend: "inductor"` 和 `dynamo_use_regional_compilation: true`，预热后测速。
- **多 GPU 和多节点**功能免费，算力自备。请按[分布式指南](../DISTRIBUTED.zh.md)配置数据并行。卸载后每张卡仍需容纳一个副本。Qwen4 不支持 FSDP。

## 8. 比较 Qwen4 训练方案

单张 H100 80 GB，全部 40 层解码器，BF16 LoRA 秩 16，批大小 1，8,192 个输入词元，融合 AdamW，冻结的 n-gram 表放在 CPU。两次使用相同的预分词序列。表中为预热两步后七步的中位吞吐量，以及含预热的 PyTorch 峰值分配。 (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| 训练器 | Qwen4 工作流 | 输入词元/秒 | 峰值分配 |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA、LoKr、INT8、留出集指标和实时回复 | 8,056 | 77.73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | 优化的 LoRA 内核，另提供 4 位训练检查点 | 8,109 | 72.98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | 用于 SFT 和 [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) 的 Python 训练器 | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | 文本和视觉 QLoRA 的 YAML 配方 | — | — |

SimpleTuner 使用区域编译和自动 CuTe 调度，Unsloth 2026.12.11 使用重计算。在此次短测中 Unsloth 快约 0.7%，少用 4.75 GiB。吞吐量不含加载、数据准备、编译预热、保存和评估。横线表示没有可比测量。这些时间无法预测收敛效果或端到端耗时。

## 9. 故障排查

| 现象 | 检查项 |
| --- | --- |
| 记录超出上下文限制 | 检查报告的行，先缩短文本或减少视频帧数，再考虑提高上限。 |
| 没有监督目标 | 确认提示后有非空助手回答且对话顺序正确。 |
| 启动时显存不足 | 先检查基础权重放置位置。缩短上下文可以减少加载后激活值的内存占用。 |
| 适配器加载失败 | 检查两个 PEFT 文件、基础版本和适配器类型。LoKr 使用不同加载器。 |

[DATALOADER](../DATALOADER.zh.md) · [OPTIONS](../OPTIONS.zh.md) · [API](../api/TUTORIAL.zh.md)
