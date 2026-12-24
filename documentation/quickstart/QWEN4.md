# Teach Qwen4 to continue a scene

What would a gambler do if he inherited the pawnshop that held his watch? You’ll give the same opening to [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) before and after a LoRA trained on English fiction. You’ll also measure how well each model predicts passages by an author held out of fine-tuning.

Choose **supervised fine-tuning** for answers or **continued pretraining** for raw text. Both predict the next token. SimpleTuner updates PEFT LoRA or LyCORIS LoKr adapters while the base stays frozen. Full-weight training and pretraining from scratch are outside this integration.

## 1. Plan memory and install

The [model](https://huggingface.co/blog/qwen4) has about 35B main parameters and a 20.5B n-gram table. Budget about 106 GiB of disk for the pinned download, plus caches and checkpoints. This example uses one H100 80 GB with BF16 weights, the frozen table in host RAM and one decoder block swapped. Allow ample host RAM for loading. See section 7 for other setups. [Choose a single-GPU setup by VRAM](#vram-presets).

These commands target Linux with a CUDA 13.2 compatible driver. See [installation](../INSTALL.md) for other platforms. Run the remaining commands from the repository root.

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

Review the checkpoint code before enabling `trust_remote_code`. Even inspection runs the tokenizer and processor. The default Hub ID selects SimpleTuner’s pinned revision. Keep that revision for inference.

## 2. Turn chapters into writing prompts

[Fundgrube](https://huggingface.co/datasets/schneewolflabs/fundgrube) contains 884 chapters from 25 Project Gutenberg works marked as US public domain. Check the source terms for your jurisdiction and review the material for dated language and stereotypes. The script pins the dataset revision, shuffles chapters with seed 42 and reserves George Eliot for evaluation. Run it once in a fresh tree.

```bash
mkdir -p config/qwen4
python scripts/datasets/qwen4_prose.py
```

For each short example, the script takes the last 100–180 words in whole paragraphs as the answer and supplies up to two preceding paragraphs as context. Open a line of `scenes.jsonl` and read the join. The question is whether the continuation carries the scene forward in the same voice.

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 1024
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 1024
```

The inspector counts the chat template and end marker. Only the continuation and its terminator contribute to the loss. The long set is a separate training exercise in section 7.

| Split | Scenes | Total tokens | Supervised | Longest |
| --- | ---: | ---: | ---: | ---: |
| `train` | 128 | 47,381 | 21,448 | 605 |
| `dev` | 12 | 4,431 | 2,035 | 511 |
| `long` | 8 | 75,452 | 1,283 | 10,608 |

### Choose which tokens to train

These are alternatives to the sample data. The loader accepts JSONL, JSON arrays, CSV with headers for string fields, and Parquet. Use `record_file` on a dataset to select one relative file. Keep nested chats in a structured format.

```jsonl
{"text":"By four o'clock there were three men in the queue, and none of them would admit to being first."}
{"prompt":"Give the dog a reason to distrust the postman.","completion":"The postman had been wearing Father's boots since Tuesday."}
{"messages":[{"role":"system","content":"Write in first person."},{"role":"user","content":"Open a story in a lost property office."},{"role":"assistant","content":"On my third day at the counter a woman came in to claim me."}]}
{"instruction":"Replace the abstract emotion with an action.","input":"He was nervous about the interview.","output":"He wiped his palm on his trousers before he shook her hand."}
{"conversations":[{"from":"human","value":"Cut the filler from 'It was at that moment that the bell rang.'"},{"from":"gpt","value":"The bell rang."}]}
```

- **Raw text** trains every next token including the appended end marker. Split long documents at meaningful boundaries. Each record starts a new context.
- **Prompt/completion**, Alpaca and ShareGPT examples train on the answer. For message arrays in both `prompt` and `completion`, only assistant turns in the completion are targets.
- **Chat** can start with a system message. Alternate user and assistant turns. The model learns assistant replies and tool calls. Tool results are context. See the [record schema](../DATALOADER.md) for tool IDs and `reasoning_content`.

### Include images and video

Keep `dataset_type` set to `text`. Put media paths relative to the dataset root. Without placeholders, media goes on the first user turn. To place it explicitly, match each placeholder to a file of that type in order.

```jsonl
{"prompt":"Which fruit is shown?","completion":"A pear.","images":["media/pear.jpg"]}
{"messages":[{"role":"user","content":[{"type":"video"},{"type":"text","text":"What happens?"}]},{"role":"assistant","content":"A train stops."}],"videos":["media/train.mp4"],"media_kwargs":{"num_frames":8}}
```

For video choose `num_frames` or `fps`. Media expansion and chat formatting count toward `tokenizer_max_length`. The default is 16,384 and the accepted range is 2–1,048,576. Oversized records fail inspection. Memory and compute can run out well before the model limit.

### Build an editing trace from a revision

Ask the base model for a draft. Mark a specific failure, write an editor’s request and save an approved revision. Here the draft names the emotion. The revision lets the shopkeeper act. Put the entire exchange through the editor’s request in `prompt` and just the final assistant turn in `completion`.

```jsonl
{"prompt": [{"role": "user", "content": "Show that the grocer knows Ada is short of money."}, {"role": "assistant", "content": "A wave of empathy washed over him as he sensed her unspoken struggle."}, {"role": "user", "content": "Keep the two people and the shop. Let him help without embarrassing her."}], "completion": [{"role": "assistant", "content": "Ada counted the coppers a third time. “You’ve forgotten the deposit on the jar,” said Mr Bell.\n\n“I didn’t bring a jar.”\n\nHe tipped his pencils onto the counter. “What do you call that, then?”"}]}
```

The inspector counts 128 tokens and supervises 50. A single `messages` list would also teach the weak draft. Keep these records separate from the chapter experiment. Group all revisions of one scene in the same split and keep evaluation prompts out of training.

For your own edits, call `reply` from section 6 with a new opening inside `model.disable_adapter()`. Keep the draft verbatim. Have an editor supply the note and the final version. Save one JSONL line per exchange and inspect the new folder before training.

### Import a Hub dataset instead

This optional example writes a new file in a separate folder. Each mapping is `target=source`. Inspect it, fix any oversized rows and change the training folder in the plan to use it. Reserve a matching evaluation split.

```bash
simpletuner text import tatsu-lab/alpaca data/alpaca/train.jsonl \
    --split train --limit 100 --column instruction=instruction \
    --column input=input --column output=output
simpletuner text inspect data/alpaca --trust-remote-code --context-length 2048
```

## 3. Configure sampling

Save this as `config/qwen4/multidatabackend.json`. The training configuration in the next section reserves `dev`.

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

The sampler shuffles record IDs each epoch. Set `shuffle` to `false` to preserve order. `repeats: 1` gives two passes. Each rank gets complete batches, so the sampler can repeat records at the end. A batch pads shorter rows to its longest sequence. Padding has no loss.

The evaluator takes the first `num_eval_images` records per selected dataset in order, including a partial last batch. The name is shared with image models. For Qwen4 it counts records. Held-out IDs stay excluded from training even with evaluation off. Always leave one training dataset enabled.

In the WebUI, select **Qwen4** on the Model page. Use **Dataset → Add text dataset** for each folder and **Preview first record** to check it. Select `dev` under **Validation → Held-out text datasets**.

## 4. Configure the LoRA

Save this as `config/qwen4/config.json`. Both paths resolve from the directory where you start SimpleTuner.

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

Rank 16 and alpha 16 target the language decoder’s attention projections. The vision tower stays frozen. For LoKr, follow the [LyCORIS settings](../OPTIONS.md) and use its separate weight format.

This run makes one pass over the 128 scenes on one GPU. For epoch scheduling set `max_train_steps` to 0 and `num_train_epochs` to a positive number. Start each experiment in a fresh output directory.

The default `kohaku-fa-auto` uses KohakuFA-CuTe for supported training calls on the H100 and native PyTorch SDPA for validation previews. To require Kohaku for attention during both phases, set `attention_mechanism` to `kohaku-fa`. The standalone script in section 6 uses native SDPA for both models.

## 5. Run and check progress

Start the server with the named environment. This starts training automatically. Leave it running in this terminal.

```bash
simpletuner server --port 8001 --env qwen4
```

Open [the WebUI](http://127.0.0.1:8001) or check progress from another terminal.

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

Expect checkpoints and held-out scores at updates 64 and 128. Loss tests how well the model predicts the reference continuation one token at a time. Free generation shows what it does with its own words as context.

| Metric | Interpretation |
| --- | --- |
| `language/cross_entropy` | Cross-entropy on supervised training tokens |
| `loss/val/dev` | Mean held-out cross-entropy, weighted by supervised tokens |
| `eval/perplexity/dev` | Exponential of held-out loss. Lower is better on the same split and tokenizer. |
| `eval/token_accuracy/dev` | Fraction of supervised tokens where the most likely token was correct |
| `eval/tokens/dev` | Number of scored next tokens, including answer terminators |

For multiple splits, list their IDs in `eval_dataset_id`. The `pooled` result weights each token equally. `evaluation_type: "none"` keeps scheduled loss alone. For epoch scheduling use `eval_epoch_interval` instead of `eval_steps_interval`.

`validation_preview_steps: 1` streams the reply as `validation.text` events. On `callback:validation`, group by `data.stream_id`, append `data.delta` and read `data.text` when `data.done` is true. Check `output/qwen4/validation_text/` for saved replies. `validation_num_inference_steps` caps new tokens.

To resume an interrupted run, set `resume_from_checkpoint` to `"latest"` and use the same output directory. Preserve the dataset contents, seed, repeats, shuffle, batch size, accumulation and distributed layout. A checkpoint includes the sampler cursor and optimizer state.

## 6. Load the adapter and compare replies

Keep the two PEFT files together in `output/qwen4/` (`adapter_config.json`, `adapter_model.safetensors`). Once training releases the GPU, save this as `infer_qwen4.py`. It uses the same frozen CPU table and keeps the other weights on one GPU.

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

The first pass disables the adapter. Both passes use greedy decoding with the same 256-token cap. Each score line gives supervised tokens, loss, perplexity and accuracy. Check the generated text against `output/qwen4/validation_text/`.

Hide the model labels and read both answers aloud. Does the narrator still sound like the person who opened the scene? Do the watch and the condition on the inheritance matter to what happens next? Mark any line that could move unchanged into an unrelated story. A lower loss on Eliot measures fit to those passages. It cannot decide which ending works.

### What changed on one H100

The three openings were fixed before training. Here is the first pair in full. Both use the prompt in the config. The figures below use the exported adapter and the same frozen model with that adapter disabled.

| Model | Loss | Perplexity | Token accuracy |
| --- | ---: | ---: | ---: |
| Base | 3.3727 | 29.16 | 40.20% |
| 64 × `1e-4` | 2.7464 | 15.59 | 43.10% |
| 128 × `1e-4` | 2.7089 | 15.01 | 43.69% |
| 128 × `2e-5` | 2.8416 | 17.14 | 42.16% |

Eliot was held out of this fine-tune. The original books may have been in Qwen4’s pretraining data. These results cover one seed and a narrow style of English prose.

**Base**

> It was the one I'd wagered to Joe Bonnington in January and lost, and I stood there a moment, feeling the old heat crawl up the back of my neck. The ticket in the glass said it had been pawned that same morning. Which meant either Bonnington had moved fast, or— I turned the idea over carefully, the way you do when you don't want to look a gift horse in the mouth. Maybe somebody had found it fair and square. Maybe Aunt May had known. I bought it back for eleven shillings, which was robbery, and walked out with it ticking against my palm like a second heart. Outside, the street smelled of wet stone and coal smoke. I had a shop now, and a watch, and no intention of giving up gambling.

**After 128 updates · `2e-5`**

> I hadn't seen it in three years. I'd pawned it in Atlantic City, the night I'd lost the car and the ring and the coat off my back. It was a good watch, too—Elgin, gold-filled, worth more than anything else in the window by a long shot. I stood there on the sidewalk and stared at it through the glass, and a man on a bench beside me lighting a cigarette said, "You want it, son?" I said I did. He said, "Then go in and buy it." I said I had no money. He said, "Then you'd better go in and sell something." I had nothing to sell. He looked at me a long time, and then he reached into his pocket and put a dollar on the ledge between us, and walked away before I could say a word.

I prefer the LoRA’s exchange about buying and selling. “Elgin, gold-filled” tells us what a pawnbroker would see. The base reaches for a familiar simile, “ticking against my palm like a second heart”, but its final line brings back the promise to Aunt May more directly. At `1e-4` both checkpoints scored better on Eliot and fell into repetition on all three greedy prompts. At `2e-5` the watch scene held together. Listen for those tradeoffs when you choose a checkpoint.

For reproducibility, each row names the update count and learning rate. We reloaded the adapters on one H100 with BF16, Transformers 5.27.1, Flash Linear Attention 0.6.2 and causal-conv1d 1.7.0 built for Hopper. The trainer’s mixed-precision previews differed from standalone generation. Compare both versions in the same inference process. On the other two openings the lower rate avoided loops, but the telegram reply copied the opening and lost track of who held the sock.

We repeated the `2e-5` run on the H100 with `kohaku-fa`. All 200 exported LoRA tensors matched the automatic run bit for bit, yet the trainer generated different pawnshop previews. Keep the inference backend fixed when judging the writing.

To compare both models with strict KohakuFA-CuTe, insert this immediately before `with model.disable_adapter():` in `infer_qwen4.py`. Run it in a fresh process. The setting applies to both passes.

```python
from types import SimpleNamespace

from simpletuner.helpers.training.attention_backend import AttentionBackendController, AttentionPhase

cfg = SimpleNamespace(attention_mechanism="kohaku-fa", model_family="qwen4")
AttentionBackendController.apply(cfg, AttentionPhase.EVAL)
```

With Kohaku on both sides, perplexity fell from 29.25 to 17.13. This time I preferred the base model’s pawnshop scene. The narrator found 43 entries in Aunt May’s ledger. The LoRA had the narrator declare himself dead and ended with a note from Aunt May saying she was still alive. The lower loss held up across backends. My preference for that continuation didn’t.

## 7. Fit larger runs

### Try a full chapter

A larger token limit alone leaves the examples unchanged. Here each prompt includes the entire chapter up to the withheld ending. At 8,192 tokens seven records overflow. At 16,384 all eight fit. The longest uses 10,608 tokens. Only 1,283 of the 75,452 tokens are targets, so budget compute for reading the context too.

```bash
simpletuner text inspect data/qwen4/long --trust-remote-code --context-length 16384
```

Stop the first server after training completes. Run this once from the repository root to write a separate plan and output directory. Start from the base without resuming the short run. Keep batch size one and checkpointing enabled.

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

We ran all eight examples on one H100 80 GB with 12 swapped blocks and `learning_rate` set to `0.0001`. The run saved `checkpoint-8` and scored 2,035 held-out tokens at a perplexity of 23.52.

The evaluation set still uses short contexts. To test long-range recall, reserve other chapters, put a fact near the beginning and write a continuation that depends on it. Score the same ending with the full prefix and with only the last two paragraphs. For 32K, join consecutive chapters from the same book in chapter order before splitting off the ending, then inspect with `--context-length 32768` and set `tokenizer_max_length` to match. Check memory on the longest record before scaling up.

### Other memory and throughput options

- **Weight-only INT8** supports `int8-quanto`, `int8-torchao` and `int8-sdnq` for `base_model_precision`. Set `quantize_via` to `cpu` to avoid placing the dense base on the GPU first. Other routes are `pipeline` and `accelerator`.
- **Offload** with `musubi_blocks_to_swap` (1–39) or `ramtorch` on CUDA/ROCm. Both keep the n-gram table on CPU. Musubi moves entire decoder blocks. RamTorch streams projections and leaves the packed experts on the accelerator. Budget host RAM for the table and transfers.
- **Long sequences** cost more even with tiled attention. Start at batch size one. `kohaku-fa-auto` selects compatible CuTe kernels. For repeated shapes try `dynamo_backend: "inductor"` with `dynamo_use_regional_compilation: true`. Measure after warmup.
- **Multi-GPU and multi-node** training are included at no extra charge. You supply the compute. Follow the [distributed guide](../DISTRIBUTED.md) for data parallelism. Each replica must fit on its device with the selected offload settings. Qwen4 does not support FSDP.

**Context parallelism** splits one long record across GPUs. Under Hardware, set **Context Parallel Size** to `2` for two GPUs and leave **Context Parallel Rotation** at `allgather`. Four GPUs with size `2` train two independent batches. Use size `4` to split each record four ways. The size must divide both the process count and the recurrent key and value head counts.

```json
{
  "context_parallel_size": 2,
  "context_parallel_comm_strategy": "allgather"
}
```

Keep `attention_mechanism` at `kohaku-fa-auto`, which uses native SDPA in this mode. Model weights remain replicated. Evaluation and generation run on one GPU, so check that the longest validation example fits there. Keep the same topology when resuming.

Qwen4 uses full-precision accumulation without split-K for CUDA BF16 matrix reductions during training, including on a single GPU. This reduces changes in expert selection when sequence lengths differ across devices. Changing the parallel layout can still change which experts process a token and how the adapter is updated.

<a id="performance-tuning"></a>

## 8. Performance Tuning

**Start with your longest training example at batch size one.** If it fits on one GPU, use data parallelism (DDP) to process more examples. If a single sequence needs more memory, split it with context parallelism (CP). Try regional compilation once the shapes are stable.

<a id="vram-presets"></a>

<details markdown="1">
<summary>Choose a single GPU for the 128 scenes (24–141 GB)</summary>

Use the original section 4 config with batch size 1, rank 16, BF16 compute and a 1,024-token limit. The longest scene is 605 tokens. See section 7 for full chapters.

- **24 and 32 GB** · Start with `24g` or `32g`. On the RTX 3090, 4090 and 5090, BF16 with block swapping was about four times as fast as INT8 with fewer swaps at similar VRAM use.
- **48 GB** · Use `48g` to preserve BF16 weights. With `48g-int8`, the decoder stayed on the GPU. Updates took half as long on the L40S and a third as long on the RTX A6000. Check held-out loss before choosing a precision.
- **80 and 141 GB** · `80g` keeps the n-gram table on the CPU and activation checkpointing on. On H200, `141g` keeps the whole model on the GPU and disables activation checkpointing.

Allow extra **host RAM** for weights and transfer buffers. On the 4090, the container used 93 GiB with `24g` and 74 GiB with `24g-int8` in anonymous and shared memory alone. Allow more for file cache and the OS. Both download the full 106 GiB checkpoint.

Choose a preset in `profile`. Run the command once from the repository root to create a separate configuration. It reuses the data file from section 3. For cards up to 48 GB, it keeps the held-out evaluation and omits the 256-token preview. Swapping weights for every generated token can dominate runtime. The standalone inference script in section 6 still needs space for the BF16 decoder.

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

For section 6, change only the adapter path in `PeftModel.from_pretrained` to `output/qwen4-<profile>`. Keep the original prompt file.

</details>

<details markdown="1">
<summary>Compare single-GPU timings and memory use</summary>

We timed optimizer updates 3–12 on the same shuffled scenes with `kohaku-fa-auto`. Lower means faster. Peak VRAM covers each run, sampled every 0.5 s. Short spikes may be higher. Compare rows within a GPU because host memory and PCIe speeds vary. The 12-step tests measure fit and speed. Only the H100 and H200 completed the full 128-scene tutorial here.

The number after the precision is `musubi_blocks_to_swap`. Swapping even one block also moves the 38.15 GiB n-gram table to host RAM. **†** marks runs with `gradient_checkpointing: false`. All other runs kept it enabled.

In the rows marked **CPU**, only the n-gram table is offloaded (`ramtorch: true`, `ramtorch_transformer_percent: 0`, zero block swaps). INT8 uses `int8-torchao` and `quantize_via: "pipeline"`. Qwen4 supports BF16 and weight-only INT8 here. FP8 and NVFP4 are unavailable even on GPUs with hardware support.

| GPU | Base · swaps | s/update | Peak GiB |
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

The BF16 presets leave about 5 GiB free on 24 and 32 GB cards. If the longest scene and evaluation both fit, try lowering `musubi_blocks_to_swap` to 30 on a 4090 or 25 on a 5090. That saved about 5% per update but left only about 2 GiB free.

INT8 also has an up-front cost. On the RTX A6000 the 12 updates with loading, quantization, saving and evaluation took **393 s** with `48g-int8` and **381 s** with `48g`. The faster INT8 updates matter more on longer runs.

**Keep checkpointing on at 80 GB.** With it off, the short A100 and H100 tests peaked at 79.17 GiB. A full H100 attempt stopped after two updates with a cuBLASLt error. With checkpointing on and only the n-gram table offloaded, `80g` finished in 162 s, averaged 0.550 s/update and peaked at 68.13 GiB.

On the H200, keeping all weights on the GPU and turning off activation checkpointing cut the 12-step test from 0.517 to 0.334 s/update. The full 128 updates, evaluation and previews completed in 135 s including server startup with weights already downloaded. Peak usage reached 118.90 GiB. Try the same settings on a larger card, then recheck memory for longer sequences. B200 and B300 were not measured here.

</details>

<details markdown="1">
<summary>Compare full tutorial runs on the same H100</summary>

We reran sections 4 and 7 on one H100 80 GB before and after the performance changes. Both runs used seed 42, rank 16, `kohaku-fa-auto` and the pinned weights. We measured step times from the trainer, omitting the first two updates and update 65 after the mid-run save and evaluation. Each perplexity comes from the trainer on the same 2,035 held-out tokens.

[`bf967fa3f`](https://github.com/bghira/SimpleTuner/commit/bf967fa3fcca3593d9ae91c9564bf8d4e7fcd0c9) → [`b2cb9c84e`](https://github.com/bghira/SimpleTuner/commit/b2cb9c84ebdf294124787e34f06d46e191f50008) · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · TorchAO 0.18.0 · Triton 3.9.0

| Run | Updates | s/update | Peak GiB | Dev perplexity |
| --- | --- | ---: | ---: | ---: |
| Scenes · Before | 128 | 0.889 | 67.98 | 17.14 |
| Scenes · After | 128 | 0.702 | 67.95 | 17.07 |
| Chapters · Before | 8 | 12.998 | 69.88 | 22.95 |
| Chapters · After | 8 | 5.800 | 69.63 | 23.15 |

From server launch to completion, including checkpoints, evaluation and previews, the scenes took 265 s before and 230 s after. Repeating the original code with warm caches took 247 s. The chapters took 197 s before and 140 s after. These totals exclude the model download.

For the 128 scenes, updates took **21% less time**. For eight full chapters the same GPU was **2.24× as fast**. The changes in perplexity point in opposite directions. One seed on a short held-out set cannot establish a writing-quality gain.

We also reloaded the two scene adapters with section 6’s SDPA script. Base replies matched across all three prompts. In the telegram scene, the earlier adapter copied the opening. The new one started with dialogue. Held-out perplexity on reload was 17.21 and 17.05 respectively. Keep the inference settings fixed when comparing checkpoints.

</details>

<a id="checkpointing-8k"></a>

**8K BF16 on one GPU.** On an H100 80 GB, offload checkpoint inputs to the CPU to save VRAM. On an H200 141 GB, checkpointing three of every eight layers raised throughput by **19.2%** over checkpointing every layer. Peak allocation rose by **53.29 GiB**.

<details markdown="1">
<summary>Choose a checkpoint schedule for 8,192 tokens</summary>

We timed the Qwen4 training model directly with one 8,192-token [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) passage per update. We used BF16 LoRA (rank and alpha 8), fused AdamW and regional Inductor compilation with `kohaku-fa-auto`. After three warmups we timed 16 consecutive updates on different passages. The tables show mean update time, total input tokens divided by elapsed time and peak PyTorch memory. Loading, compilation, evaluation and saving are excluded.

| GPU and checkpointing | ms/update | Input tokens/s | Allocated (GiB) | Reserved (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · `unsloth`, every layer | 1,321.4 | 6,199 | 70.72 | 71.90 |
| H200 · `torch`, every layer | 1,012.8 | 8,088 | 79.43 | 79.77 |
| H200 · `torch`, first 3 of every 8 layers | 849.7 | 9,641 | 132.72 | 132.99 |

For **one H200**, merge these fields into the config from section 4. Use a fresh output directory and examples long enough to fill the context.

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

For **one H100**, set `gradient_checkpointing_backend` to `unsloth` and remove both `gradient_checkpointing_interval` and `gradient_checkpointing_segment_stride`. This uses SimpleTuner’s own CPU offload. On H200, remove the same two fields and keep `torch` if the 3-of-8 schedule runs out of memory.

**Why three of eight?** Qwen4 uses indexed attention every fourth layer. Checkpointing layers 1–3, 9–11 and so on recomputes 15 of the 40 layers and keeps the activations of all indexed-attention layers. In a separate trace, forward kernel launches held steady at 4,558 while backward launches fell from 7,572 to 4,507.

**How much did regional compilation help?** In a separate H200 test with fixed adapter weights and every layer checkpointed, the median across eight updates fell from 1,863 ms in eager mode to 1,005 ms with regional compilation. The 3-of-8 schedule ran out of memory in eager mode. See [other schedules tested with native SDPA](../experimental/SEGMENTED_CHECKPOINTING.md#qwen4).

**Which tensors move?** The frozen 38.15 GiB n-gram table stays on the CPU. At 8K, layer 2 reads 32 MiB of rows during the forward pass and again during recomputation. All other decoder weights stay on the GPU. The larger transfers on H100 restore saved layer inputs for the backward pass. Dynamo recorded zero graph breaks in the compiled decoder regions, including the CPU lookup.

We used PyTorch 2.15.0+cu132, Transformers 5.27.1 and PEFT 0.22.0 with `TORCH_BLAS_PREFER_CUBLASLT=1` and `PYTORCH_ALLOC_CONF=expandable_segments:True`.

</details>

<details markdown="1">
<summary>Try prefetch, selective recomputation or intermediate offload</summary>

**Trainer settings.** These options require the [Qwen4 activation changes](https://github.com/bghira/SimpleTuner/pull/4035). Start with the matching GPU configuration above. We timed another 16 updates per configuration with the integrated model code. The trainer tests prefetch at startup and keeps it if forward and backward together take over 2% less time.

- **H100.** Set `gradient_checkpointing_offload_prefetch` to `true`. Throughput rose from 6,126 to 7,179 input tokens/s at 70.72 GiB allocated. If VRAM allows, try `qwen4_keep_indexed_layers` at `4`. With `5`, we saw 7,285 tokens/s and 77.27 GiB reserved, leaving little headroom.
- **H200, highest throughput.** Remove `gradient_checkpointing_interval` and `gradient_checkpointing_segment_stride`. Set `gradient_checkpointing` to `false`, `qwen4_gdn_budget_layers` to `20` and `qwen4_gdn_memory_budget` to `0.60`. We measured 10,041 tokens/s at 133.11 GiB allocated, up from 9,666 tokens/s with the 3-of-8 schedule.
- **H200, less VRAM.** Keep the 3-of-8 schedule. Set `qwen4_offload_intermediate_layers` to `36` and `gradient_checkpointing_offload_prefetch` to `true`. Offloading selected activations between segments reduced peak allocation from 132.72 to 124.47 GiB at 9,538 tokens/s.

**Original experiments.** The table below uses the original 16-update prototypes. The trainer now lets PyTorch reuse memory on the consuming CUDA stream so that restore buffers can change size.

| GPU and prototype | ms/update | Input tokens/s | Allocated (GiB) | Reserved (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · Prefetch checkpoint inputs | 1,143.2 | 7,166 | 70.72 | 73.93 |
| H100 · Prefetch and save activations for 4 layers | 1,109.0 | 7,387 | 74.96 | 77.84 |
| H100 · Two restore buffers and activations saved for 5 layers | 1,094.4 | 7,485 | 76.81 | 77.86 |
| H200 · Memory budget on 20 Gated DeltaNet layers | 818.6 | 10,007 | 133.11 | 133.40 |

**H100.** Giving each checkpoint a stable label let SimpleTuner learn which input to fetch next. In a separate trace, 38 restores of 256 MiB each (9.5 GiB) overlapped GPU work for **93.3%** of their duration, up from 0%. Both runs launched 12,132 kernels. Prefetching alone raised throughput by **15.6%** at the same peak allocation.

We kept activations for indexed-attention layers 28, 32, 36 and 40. A second prototype also kept layer 24 and alternated between two GPU buffers for restores. That version beat the H100 baseline by **20.7%** in throughput. Over eight matched updates, buffer reuse eliminated 16 allocation retries. Keeping a sixth layer exhausted memory.

**H200.** We disabled whole-layer checkpointing and let Inductor choose which intermediates to recompute within 20 Gated DeltaNet layers. A [regional activation memory budget](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/graph.py#L574-L644) of `0.60` reduced saved intermediates per affected layer from 3,105 to 671 MiB. Throughput rose **3.8%** over the 3-of-8 schedule.

A separate H200 prototype kept the 3-of-8 schedule and offloaded selected MoE and Gated DeltaNet activations to the CPU. Across eight matched inputs, peak allocation fell by **8.06 GiB** and median update time rose from 841 to 849 ms.

With adapter weights fixed, each variant matched the loss from checkpointing every layer on the same GPU for all eight inputs. Gradients differed slightly. Compare held-out loss and generations on your own data before a longer run.

</details>

**Long-context benchmarks.** The tables report **input tokens/s across all GPUs** and **peak GiB on the busiest GPU**. These short rank-8 LoRA runs used repeated synthetic text. Use them to choose a starting point, then measure speed and held-out loss on your data. Section 9 uses a separate rank-16 benchmark.

<details markdown="1">
<summary>Fit 32K to 128K tokens on H200s</summary>

For 32K on four H200s, merge these fields into the config from section 4. Use a fresh output directory and a dataset with records that long. Raising `tokenizer_max_length` only raises the limit. For 64K or 128K, use `65536` or `131072`. Check validation separately because it runs on one GPU.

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

Both columns use eager execution, the fused Gated DeltaNet scan and one swapped block. The n-gram table stays in host RAM. The last column shows the balanced run's peak.

| Context | GPUs | Original order | Balanced | Gain | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 1 | 1,915 | — | — | 127.48 |
| 32K | 2 | 3,014 | 3,638 | +20.7% | 98.73 |
| 32K | 4 | 5,283 | 6,608 | +25.1% | 84.05 |
| 64K | 4 | 3,415 | 4,881 | +42.9% | 100.01 |
| 128K | 4 | 1,990 | 3,072 | +54.4% | 131.89 |

At 32K, four GPUs process one sequence **3.45×** as fast as one GPU. SimpleTuner automatically pairs early and late queries when attention dropout is zero and each half of a CP shard contains whole 512-token tiles. In a separate 32K trace with all weights resident, attention time across four ranks went from 0.55–3.20 s to 1.87 s each. Rank 0 spent 0.10 s in NCCL, down from 2.97 s.

</details>

<details markdown="1">
<summary>Choose between more examples and a longer context</summary>

On four GPUs with one example per replica and no accumulation, set `context_parallel_size` to `1` for four independent examples, `2` for two examples or `4` for one example. Keep the global batch in mind when comparing updates.

| 4 × H200, 32K | Examples/step | Swapped blocks | Tokens/s | GiB |
| --- | ---: | ---: | ---: | ---: |
| DDP | 4 | 1 | 7,640 | 128.34 |
| CP4 | 1 | 1 | 6,608 | 84.05 |
| 2 × CP2 | 2 | 0 | 6,072 | 138.96 |
| Serial split (prototype) | 2 | 0 | 3,862 | 114.69 |

DDP reached 3.99× single-GPU throughput by processing four times as many examples. The last two rows compare the same global batch with all weights resident and the original query order. The research prototype put 20 layers on each GPU in a pair. It sent 1 GiB of activations across the boundary, then gradients back. Only one stage ran at a time. This layout is unavailable in the trainer.

</details>

<details markdown="1">
<summary>Choose an offload strategy for one H100 80 GB</summary>

For 8K BF16, try keeping just the frozen n-gram table (38.15 GiB) on the CPU. Merge these settings into section 4. The `unsloth` checkpointing backend offloads saved activations to the CPU. Training still runs in SimpleTuner.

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

Set `ramtorch_transformer_percent` to `100` to stream all 602 eligible projections (3.32 GiB). The packed BF16 experts still occupy about 60 GiB on the GPU. To move whole blocks instead, disable `ramtorch` and set `musubi_blocks_to_swap` to `4`.

| Context | Weights | Offload | Checkpointing | Tokens/s | GiB |
| --- | --- | --- | --- | ---: | ---: |
| 4K | BF16 | Table only | torch | 1,231 | 74.76 |
| 4K | BF16 | Musubi × 4 | torch | 1,062 | 70.02 |
| 8K | BF16 | RamTorch 100% | torch | Out of memory | — |
| 8K | BF16 | Musubi × 4 | torch | 899 | 77.89 |
| 8K | BF16 | Table only | unsloth | 941 | 74.54 |
| 8K | BF16 | RamTorch 100% | unsloth | 894 | 74.49 |
| 8K | BF16 | Musubi × 4 | unsloth | 876 | 68.85 |
| 12K | BF16 | RamTorch 100% | unsloth | 738 | 78.17 |
| 8K | INT8 | RamTorch 100% | torch | 815 | 53.90 |
| 8K | INT8 | Musubi × 4 | torch | 604 | 52.23 |

The INT8 runs used `base_model_precision` = `int8-torchao` and `quantize_via` = `pipeline`. Both saved adapters. Different rounding during dequantization can change updates. Check held-out loss before committing to a longer run.

In an eight-step 4K profile, learning the decoder's execution order cut unused prefetches from 1.91 to 0.18 GiB and on-demand forward transfers from 7.52 to 3.69 GiB. For multiple GPUs, check free space in `/dev/shm`. If it is too small, enlarge it or set `SIMPLETUNER_RAMTORCH_SHARED_PARAMETERS=0` to keep a separate CPU copy per process. In an 8K RamTorch run on two H200s, disabling shared weights let CP2 run at 1,398 tokens/s (76.92 GiB peak) in a container with only 64 MiB of shared memory.

</details>

<details markdown="1">
<summary>Decide when regional compilation pays off</summary>

Time the first step separately. For repeated sequence lengths, merge these settings into a working eager config. Change `dynamo_wrapper` to `python` to compare wrappers.

```json
{
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

| 32K setup | Mode | Step 1 (s) | Later steps (s) | Tokens/s | GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 × H100 | Eager | 42.84 | 18.98 | 1,727 | 40.2 |
| 2 × H100 | Python | 48.20 | 16.06 | 2,041 | 45.3 |
| 2 × H100 | C++ | 48.22 | 15.92 | 2,058 | 40.2 |
| 4 × H200 | Eager | 6.85 | 4.71 | 6,957 | 123.8 |
| 4 × H200 | C++ | 108.88 | 3.36 | 9,761 | 124.2 |

Compare rows on the same hardware. The H100 runs used a warm cache, CP2, 39 swapped blocks and the original query order. H200 used a cold cache, CP4, balanced queries and all weights on GPU. C++ saved about 1.35 s per later step on H200. At that rate it takes about 76 more steps to recover the extra 102 s spent on step one.

For the H200 compiler rows, set `musubi_blocks_to_swap` to `0` and leave `ramtorch` off. The 32K example above swaps one block, which saves about 40 GiB per GPU in eager mode.

Both wrappers logged zero graph breaks. After four H200 updates, cosine similarity between the eager and C++ LoRA B matrices was 0.788. Finite weights alone cannot establish equivalent convergence. Compare held-out loss and generations at the same token budget.

</details>

<details markdown="1">
<summary>Compare H100 and H200 with the same offload settings</summary>

These baseline runs used the original CP implementation, eager execution and 39 swapped blocks. Each row uses all GPUs for one sequence. The numbers include the cost of moving weights. One H100 ran out of memory at 64K, and two ran out at 128K.

| Context | GPUs | H100 tokens/s | H200 tokens/s | H200 gain |
| --- | ---: | ---: | ---: | ---: |
| 32K | 1 | 370 | 466 | +26.2% |
| 32K | 2 | 568 | 710 | +24.8% |
| 32K | 4 | 835 | 1,000 | +19.8% |
| 64K | 4 | 589 | 751 | +27.5% |
| 128K | 4 | 375 | 482 | +28.4% |

Two H100s reached 376 tokens/s at 64K (71.88 GiB per GPU). At 128K, four H100s peaked at 73.67 GiB per GPU.

At 32K on four H100s, reducing swaps to 12 raised throughput from 835 to 918 tokens/s and peak usage from 25.85 to 68.57 GiB. With 39 swaps, checkpoint interval 7 and segment stride 8 used 42.47 GiB at 829 tokens/s. Interval 2 and stride 4 exhausted memory. Spend spare VRAM on keeping weights resident first.

On four H200s at 32K, the fused scan alone took throughput from 1,000 to 2,887 tokens/s with 39 swaps. Keeping all weights on the GPUs raised it to 5,546 before query balancing. One H200 needed offload even at 32K.

</details>

<details markdown="1">
<summary>Why Gated DeltaNet keeps its recurrent state in FP32</summary>

On one H100, the fused scan took a 32K training run with 39 swaps from 370 to 1,334 tokens/s. The table isolates a single Gated DeltaNet operation with eight value heads, including forward and backward. The eager output and all five input gradients matched Transformers bit for bit.

| Context | Transformers (ms) | Fused (ms) | Speedup |
| --- | ---: | ---: | ---: |
| 8K | 96.33 | 5.25 | 18.4× |
| 32K | 658.16 | 19.04 | 34.6× |
| 64K | 2,193.11 | 37.28 | 58.8× |
| 128K | 7,946.59 | 73.56 | 108.0× |

For a 32K input, the fused scan reduced the recurrent computation graph from 8,269 nodes to 79. With C++ Inductor, the isolated 128K operation took 49.66 ms.

The kernel uses BF16 matrix products and FP32 state. We simulated rounding the state every 64 tokens using actual first-layer activations at 32K and a fixed upstream gradient. These are relative L2 errors against FP32. The last column takes the largest of five input-gradient errors.

| State | Output error | Max. gradient error |
| --- | ---: | ---: |
| FP32 | 0% | 0% |
| BF16, nearest | 3.99% | 5.39% |
| BF16, stochastic | 0.81% | 4.99% |
| BF16, Kahan compensation | 0.21% | 1.28% |
| INT8, per column | 8.55% | 30.40% |

Only FP32 state is used in training. Weight-only INT8 leaves that state unchanged.

</details>

<details markdown="1">
<summary>How to reproduce the long-context benchmarks with native SDPA</summary>

The timing runs used `Qwen/Qwen4-35B-A3B`, BF16 compute, LoRA rank and alpha 8, AdamW, native PyTorch SDPA, one example per replica and one accumulation step. We used full activation checkpointing unless specified. The samples repeat a short passage to reach an exact input length. 32K means 32,768 tokens including the prompt.

**Hardware and software used for the long-context runs** · H100 80 GB · H200 141 GB · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · PEFT 0.22.0

The long-context examples set `attention_mechanism` to `diffusers` to measure native SDPA consistently. With CP, `kohaku-fa-auto` also selects native SDPA. The separate 8K trainer comparison in section 9 uses automatic CuTe dispatch.

Skip step one, then divide total input tokens by total elapsed step time. Count each sequence once across CP ranks. We timed two or three more steps and sampled device memory every one or two seconds. Short peaks may be higher. Loading, saving and evaluation are excluded. Repeat with real examples because text affects expert routing.

</details>

<a id="8-compare-qwen4-training-workflows"></a>

## 9. Compare Qwen4 training workflows

One H100 80 GB, all 40 decoder layers, BF16 LoRA rank 16, batch one, 8,192 input tokens, fused AdamW and the frozen n-gram table on CPU. Both runs used the same pretokenized sequences. The table reports median step throughput over seven updates after two warmups and peak PyTorch allocation including warmup (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| Trainer | Qwen4 workflow | Input tokens/s | Peak allocated |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA, LoKr, INT8, held-out metrics and live replies | 8,056 | 77.73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | Optimized LoRA kernels and a separate 4-bit training checkpoint | 8,109 | 72.98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | Python trainers for SFT and [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | YAML recipes for text and vision QLoRA | — | — |

SimpleTuner used regional compilation and automatic CuTe dispatch. Unsloth 2026.12.11 used recomputation. Unsloth was about 0.7% faster and used 4.75 GiB less in this short test. Loading, data preparation, compilation warmup, saving and evaluation are excluded from throughput. A dash means no matched measurement. These timings cannot predict convergence or end-to-end runtime.

<a id="9-troubleshooting"></a>

## 10. Troubleshooting

| Symptom | What to check |
| --- | --- |
| Record exceeds the context limit | Inspect the reported line. Shorten it or reduce video frames before raising the limit. |
| No supervised targets | Check for a nonempty assistant answer after the prompt and a valid conversation order. |
| Out of memory at startup | Check base weight placement first. Reducing context helps activation memory after loading. |
| Adapter fails to load | Verify both PEFT files, the base revision and the adapter type. LoKr has a different loader. |

See the [dataloader reference](../DATALOADER.md), [training options](../OPTIONS.md) and [API tutorial](../api/TUTORIAL.md).
