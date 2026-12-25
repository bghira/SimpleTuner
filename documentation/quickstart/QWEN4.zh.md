# 教 Qwen4 续写场景

赌徒继承了一家当铺，橱窗里正摆着自己当掉的表。他会怎么办？你将用英文小说训练 LoRA，比较 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 微调前后对同一开头的续写。你还将测试模型预测一位未参与本次微调的作家的原文时表现如何。

**监督微调**学习回答，**持续预训练**学习原始文本，两者都预测下一词元。SimpleTuner 冻结基础模型，更新 PEFT LoRA 或 LyCORIS LoKr 适配器。此处不支持全参数训练或从零预训练。

## 1. 规划内存并安装

[模型](https://huggingface.co/blog/qwen4)主体约有 350 亿参数，n-gram 表另有 205 亿。下载指定版本约需 106 GiB 磁盘空间，另需预留缓存和检查点空间。本例用一张 80 GB H100，权重为 BF16，冻结的表放在主机内存中，换入换出一个解码器块。加载时需要充足的主机内存。其他方案见第 7 节。 [按显存容量选择单卡配置](#vram-presets)。

以下命令适用于 Linux 和兼容 CUDA 13.2 的驱动。其他平台见[安装指南](../INSTALL.zh.md)。后续命令都在仓库根目录执行。

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

启用 `trust_remote_code` 前请审查检查点代码。即使检查数据也会运行分词器和处理器。默认 Hub ID 使用 SimpleTuner 固定的版本，推理时请保持一致。

## 2. 将章节转为续写样本

[Fundgrube](https://huggingface.co/datasets/schneewolflabs/fundgrube) 收录了古登堡计划中标为美国公版的 25 部作品，共 884 章。请核实当地适用的使用条款，并审阅陈旧用语和刻板印象。脚本锁定数据集版本，以 42 为种子打乱章节，将乔治·艾略特的作品留作评估。在新目录中运行一次。

```bash
mkdir -p config/qwen4
python scripts/datasets/qwen4_prose.py
```

短样本以结尾的完整段落（100–180 词）为答案，前面最多两段为上下文。打开 `scenes.jsonl` 的一行，读一遍衔接处，看看续文能否延续原文语气并推动情节。

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 1024
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 1024
```

统计包括聊天模板和结束标记。只有续文及其结束标记计入损失。长样本用于第 7 节的独立训练。

| 集合 | 场景数 | 总词元数 | 监督词元数 | 最长序列 |
| --- | ---: | ---: | ---: | ---: |
| `train` | 128 | 47,381 | 21,448 | 605 |
| `dev` | 12 | 4,431 | 2,035 | 511 |
| `long` | 8 | 75,452 | 1,283 | 10,608 |

### 选择监督目标

以下是可替换示例数据的格式。支持 JSONL、JSON 数组、带表头和字符串字段的 CSV 以及 Parquet。可用数据集的 `record_file` 指定单个相对文件路径。嵌套对话应保留结构。

```jsonl
{"text":"By four o'clock there were three men in the queue, and none of them would admit to being first."}
{"prompt":"Give the dog a reason to distrust the postman.","completion":"The postman had been wearing Father's boots since Tuesday."}
{"messages":[{"role":"system","content":"Write in first person."},{"role":"user","content":"Open a story in a lost property office."},{"role":"assistant","content":"On my third day at the counter a woman came in to claim me."}]}
{"instruction":"Replace the abstract emotion with an action.","input":"He was nervous about the interview.","output":"He wiped his palm on his trousers before he shook her hand."}
{"conversations":[{"from":"human","value":"Cut the filler from 'It was at that moment that the bell rang.'"},{"from":"gpt","value":"The bell rang."}]}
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

### 把一次修订做成编辑样本

先让基础模型起草，指出具体问题，写出修改要求，然后保存审定的版本。这里初稿直接说出情绪，改稿让店主用行动表达。将截至修改要求的完整对话放入 `prompt`，最后一条助手回复单独放入 `completion`。

```jsonl
{"prompt": [{"role": "user", "content": "Show that the grocer knows Ada is short of money."}, {"role": "assistant", "content": "A wave of empathy washed over him as he sensed her unspoken struggle."}, {"role": "user", "content": "Keep the two people and the shop. Let him help without embarrassing her."}], "completion": [{"role": "assistant", "content": "Ada counted the coppers a third time. “You’ve forgotten the deposit on the jar,” said Mr Bell.\n\n“I didn’t bring a jar.”\n\nHe tipped his pencils onto the counter. “What do you call that, then?”"}]}
```

检查器统计出 128 个词元，其中 50 个参与监督。如果把所有对话放进一个 `messages` 列表，模型也会学习初稿。编辑样本与章节实验分开保存，同一场景的各次修订放在同一集合，评估用的提示词不得参与训练。

要自己制作编辑样本，可在 `model.disable_adapter()` 内用新的开头调用第 6 节的 `reply`。保留初稿原文，由编辑写出修改意见和定稿。每轮对话存为一行 JSONL，训练前检查新目录。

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
  "attention_mechanism": "kohaku-fa-auto",
  "tokenizer_max_length": 1024,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "optimizer": "torch-adamw",
  "learning_rate": 0.00002,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 0,
  "max_train_steps": 128,
  "checkpoint_step_interval": 64,
  "eval_dataset_id": [
    "dev"
  ],
  "evaluation_type": "text",
  "eval_steps_interval": 64,
  "num_eval_images": 12,
  "validation_prompt": "Continue this scene in the same voice for about 120 words. Return only the continuation.\n\nWhen Aunt May died she left me the pawnshop, on condition that I should give up gambling. I went down on the Monday to see what the place was worth, and the first thing I saw in the window was my watch.",
  "validation_step_interval": 128,
  "validation_num_inference_steps": 256,
  "validation_preview": true,
  "validation_preview_steps": 1,
  "seed": 42,
  "tracker_project_name": "qwen4-prose",
  "report_to": "none",
  "musubi_blocks_to_swap": 1
}
```

秩和 alpha 均设为 16，训练语言解码器的注意力投影层。视觉编码器保持冻结。LoKr 采用独立权重格式，详见 [LyCORIS 配置](../OPTIONS.zh.md)。

单卡训练会遍历 128 个场景一次。按轮数训练时将 `max_train_steps` 设为 0，`num_train_epochs` 设为正数。每次实验使用新的输出目录。

默认值 `kohaku-fa-auto` 会在 H100 上对支持的训练操作使用 KohakuFA-CuTe，验证预览时使用 PyTorch 原生 SDPA。如果要求训练和验证都使用 Kohaku，请将 `attention_mechanism` 设为 `kohaku-fa`。第 6 节的独立脚本对两个模型都使用原生 SDPA。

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

第 64 和 128 步保存检查点并评估。损失反映模型逐词元预测参考续文的能力。自由生成则让模型根据自己刚写出的文字继续写。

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

将两个 PEFT 文件一起保存在 `output/qwen4/` (`adapter_config.json`, `adapter_model.safetensors`) 中。训练释放显存后，把以下代码保存为 `infer_qwen4.py`。冻结的表仍在 CPU 上，其他权重都在一张 GPU 上。

```python
import json
import math
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel

from simpletuner.helpers.data_backend.records import parse_record
from simpletuner.helpers.models.qwen4.memory import offload_ngram_tables
from simpletuner.helpers.models.qwen4.model import REPO, REVISION, encode_record, load_processor
from simpletuner.helpers.models.qwen4.training import Qwen4TrainingModel
from simpletuner.helpers.training.evaluation import TextModelEvaluator

source = Path(snapshot_download(REPO, revision=REVISION))
processor, encoder = load_processor(source)
tokenizer = processor.tokenizer
base = Qwen4TrainingModel.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
)
offload_ngram_tables(base.model.language_model.layers)
model = PeftModel.from_pretrained(base.to("cuda"), "output/qwen4").eval()

prompt = json.loads(Path("config/qwen4/config.json").read_text())["validation_prompt"]
instruction = prompt.split("\n\n", 1)[0]
prompts = [
    prompt,
    instruction + "\n\nThe ferry was a penny each way, a fact which Mr Bell explained to his passengers "
    "twice a day for thirty years. On Thursday a woman paid him a shilling and asked him to keep the "
    "change until she came back.",
    instruction + "\n\nBy the time the last train went through, Nell had darned the same sock twice. "
    "Across the table her brother was still reading the telegram upside down.",
]
dev = Path("data/qwen4/dev/scenes.jsonl")


@torch.inference_mode()
def evaluate():
    evaluator = TextModelEvaluator()
    loss_sum = count = correct = 0
    for line in dev.read_text(encoding="utf-8").splitlines():
        record = parse_record(line, kind="text", root=dev.parent)
        row = encode_record(record, encoder, processor, 1024)
        loss, hits = model(**{k: v.to("cuda") for k, v in row.items()}, evaluator=evaluator)
        loss_sum += loss.item()
        count += row["labels"][:, 1:].ne(-100).sum().item()
        correct += hits.item()
    print(count, loss_sum / count, math.exp(loss_sum / count), correct / count)


@torch.inference_mode()
def reply(text):
    ids = encoder.render_tokens(
        [{"role": "user", "content": text}], add_generation_prompt=True, reasoning_effort="off"
    )
    x = torch.tensor([ids], device="cuda")
    sequence = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=256,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(sequence[0, x.shape[1]:].tolist(), skip_special_tokens=True)


with model.disable_adapter():
    print("Base")
    evaluate()
    for opening in prompts:
        print(reply(opening))
print("LoRA")
evaluate()
for opening in prompts:
    print(reply(opening))
```

```bash
python infer_qwen4.py
```

第一次调用禁用适配器。两次均使用贪心解码，最多生成 256 个词元。每行依次显示监督词元数、损失、困惑度和准确率。与 `output/qwen4/validation_text/` 下的结果对照。

先隐藏模型名，朗读两个版本。叙述者的语气和开头一致吗？手表和继承条件是否影响后续情节？标出那些可以原封不动搬到无关故事里的句子。艾略特作品上的损失下降反映了对这些段落的拟合程度，无法判断哪个结尾更好。

### 在一张 H100 上的实测结果

训练前选定了三个开头。下面完整展示第一组，使用配置中的提示词。指标来自导出的适配器以及禁用该适配器的同一个冻结模型。

| 模型 | 损失 | 困惑度 | 词元准确率 |
| --- | ---: | ---: | ---: |
| 基础模型 | 3.3727 | 29.16 | 40.20% |
| 64 × `1e-4` | 2.7464 | 15.59 | 43.10% |
| 128 × `1e-4` | 2.7089 | 15.01 | 43.69% |
| 128 × `2e-5` | 2.8416 | 17.14 | 42.16% |

本次微调排除了艾略特的作品，但 Qwen4 预训练时可能读过原著。这里只测试了一个种子和一类英文小说风格。

**基础模型**

> It was the one I'd wagered to Joe Bonnington in January and lost, and I stood there a moment, feeling the old heat crawl up the back of my neck. The ticket in the glass said it had been pawned that same morning. Which meant either Bonnington had moved fast, or— I turned the idea over carefully, the way you do when you don't want to look a gift horse in the mouth. Maybe somebody had found it fair and square. Maybe Aunt May had known. I bought it back for eleven shillings, which was robbery, and walked out with it ticking against my palm like a second heart. Outside, the street smelled of wet stone and coal smoke. I had a shop now, and a watch, and no intention of giving up gambling.

**更新 128 次后 · `2e-5`**

> I hadn't seen it in three years. I'd pawned it in Atlantic City, the night I'd lost the car and the ring and the coat off my back. It was a good watch, too—Elgin, gold-filled, worth more than anything else in the window by a long shot. I stood there on the sidewalk and stared at it through the glass, and a man on a bench beside me lighting a cigarette said, "You want it, son?" I said I did. He said, "Then go in and buy it." I said I had no money. He said, "Then you'd better go in and sell something." I had nothing to sell. He looked at me a long time, and then he reached into his pocket and put a dollar on the ledge between us, and walked away before I could say a word.

我更喜欢 LoRA 中关于买卖的对话。“Elgin, gold-filled”写出了当铺掌柜会注意的细节。基础模型用了常见比喻“ticking against my palm like a second heart”，但结尾更直接地呼应了对梅姨的承诺。学习率为 `1e-4` 时，两个检查点在艾略特的作品上得分都更好，却在三个开头的贪心解码中都陷入重复。降到 `2e-5` 后，手表的场景保持了连贯性。选择检查点时请同时听听文字效果。

表中各行标明更新次数和学习率。我们在一张 H100 上重新加载适配器，使用 BF16、Transformers 5.27.1、Flash Linear Attention 0.6.2 和为 Hopper 编译的 causal-conv1d 1.7.0。训练器的混合精度预览与独立生成的文字有差异。请在同一推理进程中对比两个版本。较低学习率下，另两个开头也没有出现循环，但电报一例复述了开头，还混淆了谁拿着袜子。

我们在 H100 上用 `kohaku-fa` 重跑了学习率为 `2e-5` 的训练。导出的 200 个 LoRA 张量与自动模式逐位相同，但训练器生成的当铺故事预览却有差异。比较文笔时请固定推理后端。

若要让两个模型都用严格模式的 KohakuFA-CuTe 进行比较，请在 `infer_qwen4.py` 的 `with model.disable_adapter():` 前插入以下代码，然后启动新进程运行脚本。此设置会应用于两轮推理。

```python
from types import SimpleNamespace

from simpletuner.helpers.training.attention_backend import AttentionBackendController, AttentionPhase

cfg = SimpleNamespace(attention_mechanism="kohaku-fa", model_family="qwen4")
AttentionBackendController.apply(cfg, AttentionPhase.EVAL)
```

两轮都用 Kohaku 时，困惑度从 29.25 降至 17.13。这次我更喜欢基础模型写的当铺场景。叙述者在梅姨的账本里看到了自己的 43 笔记录。LoRA 版中，叙述者说自己已经死了，结尾又出现一张梅姨留下的字条，说她还活着。换了后端，损失依然下降，但我对这段续写的偏好却反了过来。

## 7. 扩大训练规模

### 尝试整章训练

只提高词元上限不会改变样本。这里的输入包含除预留结尾外的整章。上限为 8,192 时有 7 条超长，设为 16,384 时 8 条都能容纳。最长为 10,608 个词元。75,452 个词元中仅 1,283 个是目标，估算算力时也要计入阅读上下文的开销。

```bash
simpletuner text inspect data/qwen4/long --trust-remote-code --context-length 16384
```

训练完成后停止第一个服务器。在仓库根目录运行以下命令一次，生成独立的数据配置和输出目录。从基础模型重新开始，勿恢复短样本训练的检查点。保持批量为 1，开启梯度检查点。

```bash
python - <<'PY'
import json
from pathlib import Path

src = Path("config/qwen4")
dst = Path("config/qwen4-long")
dst.mkdir()
plan = json.loads((src / "multidatabackend.json").read_text())
plan[0]["instance_data_dir"] = "data/qwen4/long"
(dst / "multidatabackend.json").write_text(json.dumps(plan, indent=2))

cfg = json.loads((src / "config.json").read_text())
cfg.update(
    data_backend_config="config/qwen4-long/multidatabackend.json",
    output_dir="output/qwen4-long",
    tokenizer_max_length=16384,
    musubi_blocks_to_swap=12,
    learning_rate=0.0001,
    max_train_steps=8,
    checkpoint_step_interval=8,
    eval_steps_interval=8,
    validation_step_interval=8,
)
del cfg["validation_prompt"]
cfg["validation_preview"] = False
(dst / "config.json").write_text(json.dumps(cfg, indent=2))
PY
simpletuner server --port 8001 --env qwen4-long
```

使用一张 80 GB H100，换入换出 12 个块，将 `learning_rate` 设为 `0.0001`，实际跑完了 8 条样本。训练保存了 `checkpoint-8`，在 2,035 个评估词元上的困惑度为 23.52。

评估集仍是短上下文。要测试远距离记忆，可另留几章，在开头放一个细节，让结尾依赖这个细节。分别用完整前文和最后两段给同一结尾打分。要扩展到 32K，先按顺序拼接同一本书中连续的章节，再分出结尾。用 `--context-length 32768` 检查，并将 `tokenizer_max_length` 设为同一值。扩展前先用最长样本检查显存。

### 其他显存与吞吐量选项

- **仅权重 INT8** 的 `base_model_precision` 支持 `int8-quanto`、`int8-torchao` 和 `int8-sdnq`。把 `quantize_via` 设为 `cpu` 可避免先把完整权重放入 GPU。也可选 `pipeline` 或 `accelerator`。
- **卸载**可用 `musubi_blocks_to_swap`（1–39）或 CUDA/ROCm 上的 `ramtorch`。两者都将 n-gram 表保留在 CPU。Musubi 移动整个解码块，RamTorch 传输投影层，打包的专家权重留在加速器上。为表和传输预留主机内存。
- **长序列**即使分块注意力也有较高开销。先用批大小 1。`kohaku-fa-auto` 会选择兼容的 CuTe 内核。形状重复时可尝试 `dynamo_backend: "inductor"` 和 `dynamo_use_regional_compilation: true`，预热后测速。
- **多 GPU 和多节点**功能免费，算力自备。请按[分布式指南](../DISTRIBUTED.zh.md)配置数据并行。卸载后每张卡仍需容纳一个副本。Qwen4 不支持 FSDP。

**上下文并行**将一条长记录分配到多张 GPU 上。使用两张 GPU 时，在 Hardware 中将 **Context Parallel Size** 设为 `2`，**Context Parallel Rotation** 保持为 `allgather`。四张 GPU 设为 `2` 时可训练两个独立批次，设为 `4` 时则将每条记录分成四份。该值必须能整除进程数以及循环注意力的键头数和值头数。

```json
{
  "context_parallel_size": 2,
  "context_parallel_comm_strategy": "allgather"
}
```

保持 `attention_mechanism` 为 `kohaku-fa-auto`，此模式使用原生 SDPA。每张 GPU 仍保留一份模型权重。评估和生成在单张 GPU 上运行，请确认最长的验证样本能在单卡上运行。恢复训练时请保持相同的拓扑。

Qwen4 训练时（包括单卡训练）在 CUDA 上对 BF16 矩阵乘法使用全精度累加，并禁用 split-K。这样可以减少因各设备序列长度不同而引起的专家选择变化。改变并行布局仍可能影响处理每个词元的专家以及适配器的更新。

<a id="performance-tuning"></a>

## 8. 性能调优

**先用最长的训练样本测试，批大小设为 1。** 如果单卡放得下，用数据并行（DDP）同时处理更多样本。如果单条序列需要更多显存，用上下文并行（CP）拆分序列。等张量形状稳定后，再尝试区域编译。

<a id="vram-presets"></a>

<details markdown="1">
<summary>为 128 个场景选择单卡配置（24–141 GB）</summary>

使用第 4 节的原始配置，批大小为 1、秩为 16、使用 BF16 计算，上限为 1,024 个词元。最长的场景只有 605 个词元。整章训练请参阅第 7 节。

- **24 和 32 GB** · 先试用 `24g` 或 `32g`。在 RTX 3090、4090 和 5090 上，显存占用相近时，使用块交换的 BF16 训练速度约为交换较少块的 INT8 的四倍。
- **48 GB** · 选择 `48g` 可保留 BF16 权重。使用 `48g-int8` 时解码器常驻 GPU，每次更新耗时在 L40S 上降至原来的一半，在 RTX A6000 上降至三分之一。选择精度前请检查留出集损失。
- **80 和 141 GB** · `80g` 将 n-gram 表放在 CPU 上并启用激活检查点。在 H200 上，`141g` 将整个模型放在 GPU 上并禁用激活检查点。

请为权重和传输缓冲区预留**主机内存**。在 4090 上，容器仅匿名内存和共享内存的用量就达到 93 GiB（`24g`）和 74 GiB（`24g-int8`）。文件缓存和操作系统还需要额外空间。两者都会下载完整的 106 GiB 检查点。

在 `profile` 中选择预设。在仓库根目录运行一次该命令即可创建独立配置，复用第 3 节的数据文件。对于 48 GB 及以下的显卡，保留留出集评估，省略 256 个词元的生成预览。生成每个词元时交换权重可能耗费大部分时间。第 6 节的独立推理脚本仍需要足够的显存来容纳 BF16 解码器。

```bash
profile=48g-int8
python - "$profile" <<'PY' &&
from pathlib import Path
import json
import sys

profile = sys.argv[1]
table = dict(musubi_blocks_to_swap=0, ramtorch=True, ramtorch_transformer_percent=0)
int8 = dict(base_model_precision="int8-torchao", quantize_via="pipeline")
profiles = {
    "24g": dict(musubi_blocks_to_swap=32),
    "24g-int8": dict(musubi_blocks_to_swap=28, **int8),
    "32g": dict(musubi_blocks_to_swap=27),
    "32g-int8": dict(musubi_blocks_to_swap=18, **int8),
    "48g": dict(musubi_blocks_to_swap=18),
    "48g-int8": {**table, **int8},
    "80g": table,
    "141g": dict(musubi_blocks_to_swap=0, gradient_checkpointing=False),
}
cfg = json.loads(Path("config/qwen4/config.json").read_text())
cfg.update(profiles[profile])
if profile.startswith(("24g", "32g", "48g")):
    cfg.pop("validation_prompt")
    cfg["validation_preview"] = False
cfg["output_dir"] = "output/qwen4-" + profile
dest = Path("config/qwen4-" + profile)
dest.mkdir()
(dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
simpletuner server --port 8001 --env "qwen4-$profile"
```

在第 6 节中，只需将 `PeftModel.from_pretrained` 的适配器路径改为 `output/qwen4-<profile>`。保留原始提示词文件。

</details>

<details markdown="1">
<summary>比较单卡耗时和显存占用</summary>

使用 `kohaku-fa-auto`，按相同的随机顺序输入场景，取优化器第 3–12 次更新的平均耗时。数值越小越快。显存峰值来自每次运行全程每 0.5 秒的采样，短暂的峰值可能更高。主机内存及 PCIe 速度不同，请在同一 GPU 内比较。12 步短测用于检查容量和速度。本次只在 H100 和 H200 上完成了全部 128 个场景的教程。

精度后面的数字是 `musubi_blocks_to_swap`。即使只换出一个块，38.15 GiB 的 n-gram 表也会移到主机内存。**†** 表示使用了 `gradient_checkpointing: false`，其余运行均启用了激活检查点。

标为 **CPU** 的行仅将 n-gram 表卸载到 CPU（`ramtorch: true`、`ramtorch_transformer_percent: 0`，不交换块）。INT8 使用 `int8-torchao` 和 `quantize_via: "pipeline"`。这里的 Qwen4 支持 BF16 和仅权重 INT8。即使显卡支持 FP8 或 NVFP4，目前也无法使用。

| GPU | 权重 · 换出块数 | 秒/更新 | 峰值 GiB |
| --- | --- | ---: | ---: |
| 3090 · 24 GB | BF16 · 32 | 16.696 | 18.61 |
| 3090 · 24 GB | INT8 · 28 | 63.266 | 18.67 |
| 4090 · 24 GB | BF16 · 32 | 10.365 | 18.76 |
| 4090 · 24 GB | BF16 · 30 | 9.839 | 21.92 |
| 4090 · 24 GB | INT8 · 28 | 39.739 | 18.82 |
| 5090 · 32 GB | BF16 · 32 | 5.437 | 19.02 |
| 5090 · 32 GB | BF16 · 27 | 4.752 | 26.93 |
| 5090 · 32 GB | BF16 · 25 | 4.499 | 30.10 |
| 5090 · 32 GB | INT8 · 18 | 18.958 | 27.04 |
| RTX A6000 · 48 GB | BF16 · 18 | 14.875 | 40.75 |
| RTX A6000 · 48 GB | BF16 · 23 | 18.594 | 32.84 |
| RTX A6000 · 48 GB | INT8 · 0 (CPU) | 4.927 | 40.17 |
| L40S · 48 GB | BF16 · 18 | 5.823 | 40.93 |
| L40S · 48 GB | INT8 · 9 | 11.482 | 33.98 |
| L40S · 48 GB | INT8 · 4 | 6.731 | 37.96 |
| L40S · 48 GB | INT8 · 0 (CPU) | 2.904 | 40.35 |
| A100 PCIe · 80 GB | BF16 · 1 | 1.798 | 67.64 |
| A100 PCIe · 80 GB | BF16 · 0 (CPU) | 1.263 | 67.78 |
| A100 PCIe · 80 GB | BF16 · 0 (CPU) † | 0.804 | 79.17 |
| H100 · 80 GB | BF16 · 1 | 0.732 | 67.95 |
| H100 · 80 GB | BF16 · 0 (CPU) | 0.580 | 68.01 |
| H100 · 80 GB | BF16 · 0 (CPU) † | 0.356 | 79.17 |
| H200 · 141 GB | BF16 · 0 | 0.517 | 106.15 |
| H200 · 141 GB | BF16 · 0 † | 0.334 | 117.56 |

在 24 和 32 GB 显卡上，BF16 预设会留出约 5 GiB 显存。如果最长场景和评估都能放下，可尝试将 4090 的 `musubi_blocks_to_swap` 减至 30，或将 5090 的值减至 25。实测每次更新节省约 5% 的时间，但只剩约 2 GiB 显存。

INT8 也有前期量化开销。在 RTX A6000 上，计入加载、量化、保存和评估后，12 次更新用 `48g-int8` 耗时 **393 秒**，用 `48g` 耗时 **381 秒**。训练越长，INT8 更新更快的优势越明显。

**80 GB 显卡请保留激活检查点。** 关闭时，A100 和 H100 的短测峰值均为 79.17 GiB。H100 的完整训练在两次更新后因 cuBLASLt 错误停止。启用激活检查点且只把 n-gram 表放在 CPU 上时，`80g` 在 162 秒内完成，平均每次更新 0.550 秒，峰值为 68.13 GiB。

在 H200 上，所有权重都留在 GPU 时，关闭激活检查点将 12 步测试中每次更新的耗时从 0.517 秒降至 0.334 秒。权重已下载的情况下，从启动服务器到完成 128 次更新、评估和预览共用 135 秒，峰值为 118.90 GiB。显存更大的卡可以从这组设置开始，增加序列长度后重新测量。本次未测试 B200 或 B300。

</details>

<details markdown="1">
<summary>在同一张 H100 上比较完整教程训练</summary>

我们在同一张 80 GB H100 上分别用优化前后的版本重跑第 4 节和第 7 节，使用种子 42、秩 16、`kohaku-fa-auto` 和固定版本的权重。统计训练器报告的步耗时时，跳过前两步和中途保存、评估之后的第 65 步。困惑度均由训练器在相同的 2,035 个留出词元上计算。

[`bf967fa3f`](https://github.com/bghira/SimpleTuner/commit/bf967fa3fcca3593d9ae91c9564bf8d4e7fcd0c9) → [`b2cb9c84e`](https://github.com/bghira/SimpleTuner/commit/b2cb9c84ebdf294124787e34f06d46e191f50008) · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · TorchAO 0.18.0 · Triton 3.9.0

| 训练 | 更新次数 | 秒/更新 | 峰值 GiB | 验证集困惑度 |
| --- | --- | ---: | ---: | ---: |
| 场景 · 优化前 | 128 | 0.889 | 67.98 | 17.14 |
| 场景 · 优化后 | 128 | 0.702 | 67.95 | 17.07 |
| 整章 · 优化前 | 8 | 12.998 | 69.88 | 22.95 |
| 整章 · 优化后 | 8 | 5.800 | 69.63 | 23.15 |

从启动服务器到训练结束，包括保存检查点、评估和预览，场景训练耗时从 265 秒降至 230 秒。缓存预热后重跑原代码耗时 247 秒。整章训练耗时从 197 秒降至 140 秒。均不包含模型下载时间。

训练 128 个场景时，每次更新耗时**减少了 21%**。训练 8 个完整章节时，同一张 GPU 的速度达到原来的 **2.24 倍**。两次实验的困惑度变化方向相反。单个种子和小型留出集不足以证明写作质量有所提升。

我们还用第 6 节的 SDPA 脚本重新加载了两个场景适配器。两次测试中，基础模型对三个提示词的回答都一致。在电报场景中，旧适配器重复了开头，新适配器直接以对话开始。重新加载后，留出集困惑度分别为 17.21 和 17.05。比较检查点时请固定推理设置。

</details>

<a id="checkpointing-8k"></a>

**单卡 8K BF16 训练。** 在 H100 80 GB 上，把用于重算的层输入卸载到 CPU 可节省显存。在 H200 141 GB 上，将逐层检查点改为每 8 层只对其中 3 层设置检查点，吞吐量提高了 **19.2%**，已分配显存的峰值增加了 **53.29 GiB**。

<details markdown="1">
<summary>为 8,192 个 token 选择检查点策略</summary>

我们直接测量了 Qwen4 训练模型，每次更新使用一段来自 [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) 的文本，长度为 8,192 个 token。测试使用 BF16 LoRA（秩和 alpha 均为 8）、融合版 AdamW、`kohaku-fa-auto` 和 Inductor 区域编译。预热 3 次后，用不同的文本连续测量 16 次更新。表中列出每次更新的平均耗时、输入 token 总数除以总耗时得到的吞吐量，以及 PyTorch 的显存峰值。计时不包括加载、编译、评估和保存。

| GPU 和检查点策略 | 毫秒/更新 | 输入 token/s | 已分配 (GiB) | 已预留 (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · `unsloth`，逐层 | 1,321.4 | 6,199 | 70.72 | 71.90 |
| H200 · `torch`，逐层 | 1,012.8 | 8,088 | 79.43 | 79.77 |
| H200 · `torch`，每 8 层中的前 3 层 | 849.7 | 9,641 | 132.72 | 132.99 |

使用**一张 H200** 时，将以下字段合并到第 4 节的配置中。请使用新的输出目录，并选择足以填满上下文的长样本。

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "tokenizer_max_length": 8192,
  "attention_mechanism": "kohaku-fa-auto",
  "ramtorch": true,
  "ramtorch_target_modules": "model.language_model.layers.*",
  "ramtorch_transformer_percent": 0,
  "musubi_blocks_to_swap": 0,
  "gradient_checkpointing": true,
  "gradient_checkpointing_backend": "torch",
  "gradient_checkpointing_interval": 3,
  "gradient_checkpointing_segment_stride": 8,
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

使用**一张 H100** 时，将 `gradient_checkpointing_backend` 设为 `unsloth`，并删除 `gradient_checkpointing_interval` 和 `gradient_checkpointing_segment_stride`。这样会启用 SimpleTuner 自带的 CPU 卸载功能。如果在 H200 上每 8 层选 3 层仍然显存不足，也可以删除这两个字段，后端保留 `torch`。

**为什么每 8 层选 3 层？** Qwen4 每隔 4 层使用一次索引注意力。给第 1–3 层、第 9–11 层等设置检查点，只需重算 40 层中的 15 层，还能保留所有索引注意力层的激活值。单独采集的性能跟踪记录显示，前向传播的内核启动次数保持在 4,558 次，反向传播则从 7,572 次降到 4,507 次。

**区域编译能带来多大提升？** 我们在 H200 上另做了一组测试，固定适配器权重，逐层设置检查点。8 次更新的耗时中位数从 eager 模式的 1,863 毫秒降至区域编译后的 1,005 毫秒。在 eager 模式下，每 8 层选 3 层会耗尽显存。另见[使用原生 SDPA 测试的其他策略](../experimental/SEGMENTED_CHECKPOINTING.zh.md#qwen4)。

**传输的是哪些张量？** 冻结的 n-gram 表（38.15 GiB）常驻 CPU。上下文为 8K 时，第 2 层在前向传播和重算时各读取 32 MiB 的行数据。解码器的其他权重常驻 GPU。H100 上的大量传输发生在反向传播时，需要把之前保存的层输入传回 GPU。在编译过的解码器区域中，包括在 CPU 上查表的部分，Dynamo 没有记录到计算图中断。

测试使用 PyTorch 2.15.0+cu132、Transformers 5.27.1 和 PEFT 0.22.0，设置了 `TORCH_BLAS_PREFER_CUBLASLT=1` 和 `PYTORCH_ALLOC_CONF=expandable_segments:True`。

</details>

<details markdown="1">
<summary>尝试预取、选择性重算或卸载中间激活值</summary>

**训练器设置。** 这些选项需要 [Qwen4 激活值管理改动](https://github.com/bghira/SimpleTuner/pull/4035)。从上文对应 GPU 的配置开始修改。将改动集成到模型后，我们又为每种配置计时了 16 次更新。训练器启动时会测试预取功能，只有前向和反向传播的总耗时减少超过 2% 时才会继续使用预取。

- **H100。** 将 `gradient_checkpointing_offload_prefetch` 设为 `true`。在已分配显存保持为 70.72 GiB 的情况下，吞吐量从每秒 6,126 个输入 token 提高到 7,179 个。显存充足时，可尝试将 `qwen4_keep_indexed_layers` 设为 `4`。设为 `5` 时达到 7,285 token/s，但预留显存达到 77.27 GiB，剩余空间很小。
- **H200，优先考虑吞吐量。** 删除 `gradient_checkpointing_interval` 和 `gradient_checkpointing_segment_stride`。将 `gradient_checkpointing` 设为 `false`，将 `qwen4_gdn_budget_layers` 设为 `20`，将 `qwen4_gdn_memory_budget` 设为 `0.60`。已分配显存为 133.11 GiB，吞吐量从每 8 层选 3 层时的 9,666 token/s 提高到 10,041 token/s。
- **H200，优先节省显存。** 保持每 8 层选 3 层。将 `qwen4_offload_intermediate_layers` 设为 `36`，将 `gradient_checkpointing_offload_prefetch` 设为 `true`。将检查点分段之间的部分激活值卸载到 CPU 后，已分配显存峰值从 132.72 GiB 降至 124.47 GiB，吞吐量为 9,538 token/s。

**早期实验。** 下表列出每个原型更新 16 次的结果。现在训练器让 PyTorch 在使用数据的 CUDA 流上复用显存，以便根据张量大小调整恢复缓冲区。

| GPU 和实验方案 | 毫秒/更新 | 输入 token/s | 已分配 (GiB) | 已预留 (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · 预取检查点输入 | 1,143.2 | 7,166 | 70.72 | 73.93 |
| H100 · 预取并保留 4 层的激活值 | 1,109.0 | 7,387 | 74.96 | 77.84 |
| H100 · 交替使用两个恢复缓冲区，保留 5 层的激活值 | 1,094.4 | 7,485 | 76.81 | 77.86 |
| H200 · 为 20 个 Gated DeltaNet 层设置内存预算 | 818.6 | 10,007 | 133.11 | 133.40 |

**H100。** 为每个检查点分配固定标识后，SimpleTuner 就能学会下一步该预取哪个输入。在单独的性能跟踪中，传回 GPU 的 38 次数据传输每次为 256 MiB（共 9.5 GiB），其中与 GPU 计算重叠的时间占比从 0% 升至 **93.3%**。两次测试都启动了 12,132 个内核。仅启用预取就将吞吐量提高了 **15.6%**，已分配显存的峰值保持不变。

我们保留了第 28、32、36 和 40 层这 4 个索引注意力层的激活值。另一个原型还保留了第 24 层的激活值，并交替使用两个 GPU 缓冲区恢复输入。该版本的吞吐量比 H100 基线高 **20.7%**。在相同条件下进行的 8 次更新中，重用缓冲区使显存分配重试次数从 16 次降至 0 次。再保留第 6 个索引注意力层就会耗尽显存。

**H200。** 我们关闭了整层检查点，让 Inductor 决定在 20 个 Gated DeltaNet 层内重算哪些中间张量。将[区域激活值内存预算](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/graph.py#L574-L644)设为 `0.60` 后，每个目标层保存的中间张量从 3,105 MiB 降至 671 MiB。与每 8 层选 3 层的策略相比，吞吐量提高了 **3.8%**。

另一个 H200 原型保持每 8 层选 3 层的策略，将部分 MoE 和 Gated DeltaNet 激活值卸载到 CPU。在相同的 8 个输入上，已分配显存的峰值降低了 **8.06 GiB**，每次更新的耗时中位数从 841 毫秒增至 849 毫秒。

我们另行固定适配器权重进行了检查。在全部 8 个输入上，各方案的损失都与同一 GPU 上逐层设置检查点时的损失一致。梯度仍有细微差异。开始长时间训练前，请用自己的数据比较留出集损失和生成效果。

</details>

**长上下文基准测试。** 表中给出**所有 GPU 合计的输入 token/s** 和**显存占用最高的 GPU 的峰值（GiB）**。这些短测使用秩为 8 的 LoRA 和重复的合成文本。可据此选择初始配置，然后用自己的数据测量速度和留出集损失。第 9 节另用秩为 16 的基准测试。

<details markdown="1">
<summary>在 H200 上训练 32K 至 128K 的序列</summary>

要在 4 张 H200 上训练 32K 序列，请将以下字段合并到第 4 节的配置中。使用新的输出目录和包含相应长度样本的数据集。调高 `tokenizer_max_length` 只会提高上限。64K 和 128K 分别设为 `65536` 和 `131072`。验证在单卡上运行，需单独检查显存。

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "attention_mechanism": "diffusers",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 32768,
  "num_processes": 4,
  "context_parallel_size": 4,
  "context_parallel_comm_strategy": "allgather",
  "musubi_blocks_to_swap": 1
}
```

两列均采用即时执行（eager）、融合的 Gated DeltaNet 递推运算，并换出 1 个块。n-gram 表保留在主机内存中。最后一列为负载均衡后的显存峰值。

| 上下文 | GPU 数 | 原始顺序 | 均衡后 | 提升 | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 1 | 1,915 | — | — | 127.48 |
| 32K | 2 | 3,014 | 3,638 | +20.7% | 98.73 |
| 32K | 4 | 5,283 | 6,608 | +25.1% | 84.05 |
| 64K | 4 | 3,415 | 4,881 | +42.9% | 100.01 |
| 128K | 4 | 1,990 | 3,072 | +54.4% | 131.89 |

在 32K 下，4 张 GPU 处理一条序列的速度是单卡的 **3.45 倍**。当注意力 dropout 为零，且每个 CP 分片的两半都能按 512 个 token 完整分块时，SimpleTuner 会自动配对前段和后段的查询。另一次权重全部驻留显存的 32K 跟踪显示，4 个进程的注意力耗时从 0.55–3.20 秒变为每个约 1.87 秒。进程 0 在 NCCL 上的耗时从 2.97 秒降至 0.10 秒。

</details>

<details markdown="1">
<summary>在更多样本与更长上下文之间选择</summary>

在 4 张 GPU 上，每个副本处理 1 个样本且不累积梯度时，将 `context_parallel_size` 设为 `1`、`2` 或 `4`，每步分别处理 4、2 或 1 个独立样本。比较更新时要考虑全局批大小。

| 4 × H200，32K | 每步样本数 | 换出块数 | Token/s | GiB |
| --- | ---: | ---: | ---: | ---: |
| DDP | 4 | 1 | 7,640 | 128.34 |
| CP4 | 1 | 1 | 6,608 | 84.05 |
| 2 × CP2 | 2 | 0 | 6,072 | 138.96 |
| 串行分层（原型） | 2 | 0 | 3,862 | 114.69 |

DDP 同时处理 4 倍的样本，吞吐量达到单卡的 3.99 倍。最后两行使用相同的全局批大小，所有权重驻留显存，查询按原始顺序处理。研究原型在每对 GPU 上各放 20 层，阶段之间传送 1 GiB 激活，再反向传回梯度。每次只有一个阶段运行。训练器暂不提供这种布局。

</details>

<details markdown="1">
<summary>单张 80 GB H100 的卸载策略</summary>

在 8K BF16 下，先尝试只将冻结的 n-gram 表（38.15 GiB）放到 CPU 上。将下列设置合并到第 4 节的配置。`unsloth` 检查点后端会把保存的激活移到 CPU，训练仍由 SimpleTuner 执行。

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "attention_mechanism": "diffusers",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 8192,
  "gradient_checkpointing_backend": "unsloth",
  "musubi_blocks_to_swap": 0,
  "ramtorch": true,
  "ramtorch_target_modules": "model.language_model.layers.*",
  "ramtorch_transformer_percent": 0
}
```

将 `ramtorch_transformer_percent` 设为 `100` 可按需传输全部 602 个支持的投影层（3.32 GiB）。打包的 BF16 专家权重仍占用约 60 GiB 显存。如需换出整个块，请关闭 `ramtorch` 并将 `musubi_blocks_to_swap` 设为 `4`。

| 上下文 | 权重 | 卸载方式 | 激活检查点 | Token/s | GiB |
| --- | --- | --- | --- | ---: | ---: |
| 4K | BF16 | 仅表 | torch | 1,231 | 74.76 |
| 4K | BF16 | Musubi × 4 | torch | 1,062 | 70.02 |
| 8K | BF16 | RamTorch 100% | torch | 显存不足 | — |
| 8K | BF16 | Musubi × 4 | torch | 899 | 77.89 |
| 8K | BF16 | 仅表 | unsloth | 941 | 74.54 |
| 8K | BF16 | RamTorch 100% | unsloth | 894 | 74.49 |
| 8K | BF16 | Musubi × 4 | unsloth | 876 | 68.85 |
| 12K | BF16 | RamTorch 100% | unsloth | 738 | 78.17 |
| 8K | INT8 | RamTorch 100% | torch | 815 | 53.90 |
| 8K | INT8 | Musubi × 4 | torch | 604 | 52.23 |

INT8 测试设置了 `base_model_precision` = `int8-torchao` 和 `quantize_via` = `pipeline`。两次训练都保存了适配器。反量化时的舍入差异可能影响参数更新，开始长时间训练前请检查留出集损失。

在 4K 的 8 步性能分析中，学习解码器执行顺序后，未使用的预取量从 1.91 降至 0.18 GiB，前向按需传输量从 7.52 降至 3.69 GiB。多卡训练时请检查 `/dev/shm` 的可用空间。若不足，请扩容，或设置 `SIMPLETUNER_RAMTORCH_SHARED_PARAMETERS=0`，让每个进程在 CPU 上各存一份副本。 在 2 张 H200 的 8K RamTorch 测试中，关闭权重共享后，CP2 在仅有 64 MiB 共享内存的容器中达到 1,398 token/s，显存峰值为 76.92 GiB。

</details>

<details markdown="1">
<summary>何时值得启用区域编译</summary>

单独记录第一步耗时。如果经常使用相同的序列长度，请将下列设置合并到已能正常训练的 eager 配置中。将 `dynamo_wrapper` 改为 `python` 即可比较两种包装器。

```json
{
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

| 32K 配置 | 模式 | 首步（秒） | 后续每步（秒） | Token/s | GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 × H100 | Eager | 42.84 | 18.98 | 1,727 | 40.2 |
| 2 × H100 | Python | 48.20 | 16.06 | 2,041 | 45.3 |
| 2 × H100 | C++ | 48.22 | 15.92 | 2,058 | 40.2 |
| 4 × H200 | Eager | 6.85 | 4.71 | 6,957 | 123.8 |
| 4 × H200 | C++ | 108.88 | 3.36 | 9,761 | 124.2 |

请在同一硬件内比较。H100 使用热缓存、CP2、39 个换出块和原始查询顺序。H200 使用冷缓存、CP4 和均衡查询，所有权重都在 GPU 上。在 H200 上，C++ 后续每步约节省 1.35 秒。按此速度，首步多花的 102 秒约需再跑 76 步才能收回。

要复现编译表中的 H200 数据，请将 `musubi_blocks_to_swap` 设为 `0`，并关闭 `ramtorch`。上面的 32K 示例换出 1 个块，在 eager 模式下每张 GPU 可节省约 40 GiB 显存。

两种包装器均未记录到计算图中断。在 H200 上更新 4 次后，eager 与 C++ 的 LoRA B 矩阵余弦相似度为 0.788。仅凭权重数值有限无法判断收敛效果相同。请在训练 token 数一致时比较留出集损失和生成结果。

</details>

<details markdown="1">
<summary>在相同卸载设置下比较 H100 和 H200</summary>

基线测试使用最初的 CP 实现、eager 执行和 39 个换出块。每行的所有 GPU 共同处理一条序列，数据包含权重传输开销。 单张 H100 在 64K 下显存不足，两张在 128K 下也会耗尽显存。

| 上下文 | GPU 数 | H100 token/s | H200 token/s | H200 提升 |
| --- | ---: | ---: | ---: | ---: |
| 32K | 1 | 370 | 466 | +26.2% |
| 32K | 2 | 568 | 710 | +24.8% |
| 32K | 4 | 835 | 1,000 | +19.8% |
| 64K | 4 | 589 | 751 | +27.5% |
| 128K | 4 | 375 | 482 | +28.4% |

2 张 H100 在 64K 下达到 376 token/s（每张 GPU 71.88 GiB）。4 张 H100 在 128K 下每张 GPU 的峰值为 73.67 GiB。

在 4 张 H100 上训练 32K 序列时，将换出块数减至 12，吞吐量从 835 升至 918 token/s，峰值从 25.85 升至 68.57 GiB。换出 39 个块时，检查点间隔 7、分段步幅 8 的结果为 42.47 GiB、829 token/s。间隔 2、步幅 4 则显存不足。建议优先用空闲显存保留更多权重。

4 张 H200 训练 32K 序列、换出 39 个块时，仅融合递推就使吞吐量从 1,000 升至 2,887 token/s。在启用查询均衡前，将全部权重放在 GPU 上进一步提高到 5,546 token/s。单张 H200 即使在 32K 下也需要卸载权重。

</details>

<details markdown="1">
<summary>为什么 Gated DeltaNet 保留 FP32 递推状态</summary>

单张 H100 在 32K 下换出 39 个块时，融合递推使训练吞吐量从 370 升至 1,334 token/s。下表仅测量一个含 8 个值头的 Gated DeltaNet 算子的前向和反向耗时。eager 输出及 5 个输入梯度均与 Transformers 逐位一致。

| 上下文 | Transformers（毫秒） | 融合后（毫秒） | 加速比 |
| --- | ---: | ---: | ---: |
| 8K | 96.33 | 5.25 | 18.4× |
| 32K | 658.16 | 19.04 | 34.6× |
| 64K | 2,193.11 | 37.28 | 58.8× |
| 128K | 7,946.59 | 73.56 | 108.0× |

输入长度为 32K 时，融合递推将循环计算图从 8,269 个节点缩减到 79 个。使用 Inductor 和 C++ 包装器时，128K 下该算子单独耗时 49.66 毫秒。

内核使用 BF16 矩阵乘法和 FP32 状态。我们使用 32K 下真实的第一层激活和固定的上游梯度，模拟每 64 个 token 对状态舍入一次。下表为相对 FP32 的 L2 误差，最后一列取 5 个输入梯度误差中的最大值。

| 状态 | 输出误差 | 最大梯度误差 |
| --- | ---: | ---: |
| FP32 | 0% | 0% |
| BF16，就近舍入 | 3.99% | 5.39% |
| BF16，随机舍入 | 0.81% | 4.99% |
| BF16，Kahan 补偿 | 0.21% | 1.28% |
| INT8，按列缩放 | 8.55% | 30.40% |

训练始终使用 FP32 状态。仅将权重量化为 INT8 不会改变状态精度。

</details>

<details markdown="1">
<summary>如何复现使用原生 SDPA 的长上下文基准测试</summary>

计时测试使用 `Qwen/Qwen4-35B-A3B`、BF16 计算、秩和 alpha 均为 8 的 LoRA、AdamW 和 PyTorch 原生 SDPA。每个副本处理 1 个样本，梯度累积步数为 1。除非另有说明，均采用完整激活检查点。样本重复一小段文字以达到准确的输入长度。32K 表示含提示词在内的 32,768 个 token。

**长上下文测试的软硬件环境** · H100 80 GB · H200 141 GB · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · PEFT 0.22.0

长上下文示例将 `attention_mechanism` 设为 `diffusers`，统一使用原生 SDPA 测速。在 CP 模式下，`kohaku-fa-auto` 也会选择原生 SDPA。第 9 节的 8K 训练器对比单独使用 CuTe 自动调度。

跳过第一步，用后续计时步的输入 token 总数除以这些步的总耗时。跨 CP 进程的同一条序列只计一次。我们记录了后续 2 或 3 步，每隔 1 或 2 秒采样一次显存，短时峰值可能更高。耗时不含加载、保存和评估。文本会影响专家路由，请用真实样本复测。

</details>

<a id="8-qwen4"></a>

## 9. 比较 Qwen4 训练方案

单张 H100 80 GB，全部 40 层解码器，BF16 LoRA 秩 16，批大小 1，8,192 个输入词元，融合 AdamW，冻结的 n-gram 表放在 CPU。两次使用相同的预分词序列。表中为预热两步后七步的中位吞吐量，以及含预热的 PyTorch 峰值分配。 (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| 训练器 | Qwen4 工作流 | 输入词元/秒 | 峰值分配 |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA、LoKr、INT8、留出集指标和实时回复 | 8,056 | 77.73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | 优化的 LoRA 内核，另提供 4 位训练检查点 | 8,109 | 72.98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | 用于 SFT 和 [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) 的 Python 训练器 | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | 文本和视觉 QLoRA 的 YAML 配方 | — | — |

SimpleTuner 使用区域编译和自动 CuTe 调度，Unsloth 2026.12.11 使用重计算。在此次短测中 Unsloth 快约 0.7%，少用 4.75 GiB。吞吐量不含加载、数据准备、编译预热、保存和评估。横线表示没有可比测量。这些时间无法预测收敛效果或端到端耗时。

<a id="9"></a>

## 10. 故障排查

| 现象 | 检查项 |
| --- | --- |
| 记录超出上下文限制 | 检查报告的行，先缩短文本或减少视频帧数，再考虑提高上限。 |
| 没有监督目标 | 确认提示后有非空助手回答且对话顺序正确。 |
| 启动时显存不足 | 先检查基础权重放置位置。缩短上下文可以减少加载后激活值的内存占用。 |
| 适配器加载失败 | 检查两个 PEFT 文件、基础版本和适配器类型。LoKr 使用不同加载器。 |

[DATALOADER](../DATALOADER.zh.md) · [OPTIONS](../OPTIONS.zh.md) · [API](../api/TUTORIAL.zh.md)
