# 教 Qwen4 续写场景

赌徒继承了一家当铺，橱窗里正摆着自己当掉的表。他会怎么办？你将用英文小说训练 LoRA，比较 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 微调前后对同一开头的续写。你还将测试模型预测一位未参与本次微调的作家的原文时表现如何。

**监督微调**学习回答，**持续预训练**学习原始文本，两者都预测下一词元。SimpleTuner 冻结基础模型，更新 PEFT LoRA 或 LyCORIS LoKr 适配器。此处不支持全参数训练或从零预训练。

## 1. 规划内存并安装

[模型](https://huggingface.co/blog/qwen4)主体约有 350 亿参数，n-gram 表另有 205 亿。下载指定版本约需 106 GiB 磁盘空间，另需预留缓存和检查点空间。本例用一张 80 GB H100，权重为 BF16，冻结的表放在主机内存中，换入换出一个解码器块。加载时需要充足的主机内存。其他方案见第 7 节。

请使用带有[语料准备脚本](https://github.com/bghira/SimpleTuner/pull/3989)的版本。若仍在审核，请在以下 `cd SimpleTuner` 命令后立即执行 `git fetch origin pull/3989/head` 和 `git switch --detach FETCH_HEAD`。以下命令适用于 Linux 和兼容 CUDA 13.2 的驱动。其他平台见[安装指南](../INSTALL.zh.md)。后续命令都在仓库根目录执行。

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
