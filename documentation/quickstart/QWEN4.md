# Train a Qwen4 LoRA on text and chat records

This walkthrough teaches [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) to route support requests to `billing` or `access`. In four updates you will check the data, score two unseen requests, save a LoRA and load it for inference. The tiny dataset tests the workflow. Use more examples before judging accuracy.

Choose **supervised fine-tuning** for answers or **continued pretraining** for raw text. Both predict the next token. SimpleTuner updates PEFT LoRA or LyCORIS LoKr adapters while the base stays frozen. Full-weight training and pretraining from scratch are outside this integration.

## 1. Plan memory and install

The [model architecture](https://huggingface.co/blog/qwen4) has about 35B main parameters plus 20.5B in a per-layer n-gram embedding table. BF16 weights alone take roughly 104 GiB. Allow extra disk for the download, checkpoints and caches, and extra VRAM for activations. The example assumes one large BF16 GPU such as an H200 or B200. For smaller cards, review section 7 before launching.

Use a checkout that includes [text validation](https://github.com/bghira/SimpleTuner/pull/3987). If that PR is still open, after cloning run `git fetch origin pull/3987/head` and `git switch --detach FETCH_HEAD` in the new checkout. These commands target Linux with a CUDA 13.2 compatible driver. See [installation](../INSTALL.md) for other platforms. Run the remaining commands from the repository root.

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

Review the checkpoint code before enabling `trust_remote_code`. Even inspection runs the tokenizer and processor. The default Hub ID selects SimpleTuner’s pinned revision. Keep that revision for inference.

## 2. Prepare separate training and evaluation splits

Start in a fresh directory tree. The commands create or replace two UTF-8 JSONL files. Each line is one complete record. Keep the evaluation folder outside the training folder because discovery is recursive.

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

Check both splits before loading the weights. The inspector uses the training tokenizer and chat template.

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 2048
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 2048
```

Expect four training examples with eight supervised tokens, and two held-out examples with four. Both should report zero over the limit. The difference between total and supervised tokens shows how much context the model reads to predict the answer.

### Choose which tokens to train

These are alternatives to the sample data. The loader accepts JSONL, JSON arrays, CSV with headers for string fields, and Parquet. Use `record_file` on a dataset to select one relative file. Keep nested chats in a structured format.

```jsonl
{"text":"Each dispatch begins with a station code and ends with a timestamp."}
{"prompt":"Route: Send another receipt.","completion":"billing"}
{"messages":[{"role":"system","content":"Reply with a category."},{"role":"user","content":"I lost my password."},{"role":"assistant","content":"access"}]}
{"instruction":"Route this request","input":"The charge is incorrect.","output":"billing"}
{"conversations":[{"from":"human","value":"My login expired."},{"from":"gpt","value":"access"}]}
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

Rank 16 and alpha 16 target the language decoder’s attention projections. The vision tower stays frozen. For LoKr, follow the [LyCORIS settings](../OPTIONS.md) and use its separate weight format.

For a real run, increase `max_train_steps` and space out evaluation and checkpoint saves. To train by epochs, set `max_train_steps` to 0 and `num_train_epochs` to a positive number. Use a new output directory for each experiment.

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

Expect checkpoints and held-out scores at updates 2 and 4. The two validation mechanisms answer different questions. Loss measures the probability of the correct next token given the reference prefix. A generated reply shows what happens when the model consumes its own output.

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

Keep `adapter_config.json` and `adapter_model.safetensors` together in `output/qwen4/`. After training releases the GPU, save the following as `infer_qwen4.py`. This uses the same base revision, processor and chat format as validation. The example loads the entire BF16 model on one GPU.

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

The first call disables the adapter temporarily. Both calls use greedy decoding and show only new tokens. Four updates can leave the text unchanged. Compare several unseen prompts and held-out loss before selecting a checkpoint.

## 7. Fit larger runs

- **Weight-only INT8** supports `int8-quanto`, `int8-torchao` and `int8-sdnq` for `base_model_precision`. Set `quantize_via` to `cpu` to avoid placing the dense base on the GPU first. Other routes are `pipeline` and `accelerator`.
- **Offload** with `musubi_blocks_to_swap` (1–39) or `ramtorch` on CUDA/ROCm. Both keep the n-gram table on CPU. Musubi moves entire decoder blocks. RamTorch streams projections and leaves the packed experts on the accelerator. Budget host RAM for the table and transfers.
- **Long sequences** cost more even with tiled attention. Start at batch size one. `kohaku-fa-auto` selects compatible CuTe kernels. For repeated shapes try `dynamo_backend: "inductor"` with `dynamo_use_regional_compilation: true`. Measure after warmup.
- **Multi-GPU and multi-node** training are included at no extra charge. You supply the compute. Follow the [distributed guide](../DISTRIBUTED.md) for data parallelism. Each replica must fit on its device with the selected offload settings. Qwen4 does not support FSDP.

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
