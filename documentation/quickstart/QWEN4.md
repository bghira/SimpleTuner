# Teach Qwen4 to continue a scene

What would a gambler do if he inherited the pawnshop that held his watch? You’ll give the same opening to [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) before and after a LoRA trained on English fiction. You’ll also measure how well each model predicts passages by an author held out of fine-tuning.

Choose **supervised fine-tuning** for answers or **continued pretraining** for raw text. Both predict the next token. SimpleTuner updates PEFT LoRA or LyCORIS LoKr adapters while the base stays frozen. Full-weight training and pretraining from scratch are outside this integration.

## 1. Plan memory and install

The [model](https://huggingface.co/blog/qwen4) has about 35B main parameters and a 20.5B n-gram table. Budget about 106 GiB of disk for the pinned download, plus caches and checkpoints. This example uses one H100 80 GB with BF16 weights, the frozen table in host RAM and one decoder block swapped. Allow ample host RAM for loading. See section 7 for other setups.

Use the checkout with the [prose preparation script](https://github.com/bghira/SimpleTuner/pull/3989). If it is still under review, run `git fetch origin pull/3989/head` and `git switch --detach FETCH_HEAD` immediately after `cd SimpleTuner` below. These commands target Linux with a CUDA 13.2 compatible driver. See [installation](../INSTALL.md) for other platforms. Run the remaining commands from the repository root.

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

## 8. Compare Qwen4 training workflows

One H100 80 GB, all 40 decoder layers, BF16 LoRA rank 16, batch one, 8,192 input tokens, fused AdamW and the frozen n-gram table on CPU. Both runs used the same pretokenized sequences. The table reports median step throughput over seven updates after two warmups and peak PyTorch allocation including warmup (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| Trainer | Qwen4 workflow | Input tokens/s | Peak allocated |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA, LoKr, INT8, held-out metrics and live replies | 8,056 | 77.73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | Optimized LoRA kernels and a separate 4-bit training checkpoint | 8,109 | 72.98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | Python trainers for SFT and [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | YAML recipes for text and vision QLoRA | — | — |

SimpleTuner used regional compilation and automatic CuTe dispatch. Unsloth 2026.12.11 used recomputation. Unsloth was about 0.7% faster and used 4.75 GiB less in this short test. Loading, data preparation, compilation warmup, saving and evaluation are excluded from throughput. A dash means no matched measurement. These timings cannot predict convergence or end-to-end runtime.

## 9. Troubleshooting

| Symptom | What to check |
| --- | --- |
| Record exceeds the context limit | Inspect the reported line. Shorten it or reduce video frames before raising the limit. |
| No supervised targets | Check for a nonempty assistant answer after the prompt and a valid conversation order. |
| Out of memory at startup | Check base weight placement first. Reducing context helps activation memory after loading. |
| Adapter fails to load | Verify both PEFT files, the base revision and the adapter type. LoKr has a different loader. |

See the [dataloader reference](../DATALOADER.md), [training options](../OPTIONS.md) and [API tutorial](../api/TUTORIAL.md).
