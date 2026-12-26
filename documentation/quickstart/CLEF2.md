# Route tickets with Clef-2

[Cloudflare/clef-2](https://huggingface.co/Cloudflare/clef-2) scores all allowed answers to a set of questions in one pass. This example assigns a support team and flags urgent tickets. It uses two training records and one held-out record to verify the setup. Use more examples to measure quality.

After [installation](../INSTALL.md), allow about 106 GiB of disk for the BF16 release, plus room for checkpoints. Both modes load the Qwen4-35B-A3B MoE backbone and the 109M-parameter joint head. Block swapping keeps the n-gram table in host RAM. Check the pinned release code before enabling `trust_remote_code`.

## 1. Prepare the records

From the repository root, create `config/clef2` and the two data folders. Put the following lines in the indicated files. Keep the evaluation folder outside the training folder because JSONL discovery is recursive.

`data/clef2/train/tickets.jsonl`

```jsonl
{"state":"Please send a copy of my invoice.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
{"state":"Our service is down for everyone.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"support","urgent":true}}
```

`data/clef2/dev/tickets.jsonl`

```jsonl
{"state":"Can I get the invoice for July?","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
```

Use a choice ID for `choice`, a boolean for `noul` and a zero-based index for `score`. Label at least one question per row. Unlabelled questions provide context. See [decision records](../DATALOADER.md#decision) for images, video and partial labels.

## 2. Choose what to train

Save these two files. In the WebUI, choose **Clef-2 → Decision head only**, add both decision datasets and select `dev` under **Validation → Held-out decision datasets**.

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

`full` updates only the joint head. For **Qwen4 backbone adapters**, change the following keys and use a fresh output directory. The joint head stays frozen. [Qwen4 memory settings](QWEN4.md#performance-tuning) also apply to the backbone. To train LoKr, set `lora_type` to `lycoris` and point `lycoris_config` to a LoKr JSON file.

```json
{
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "output_dir": "output/clef2-lora"
}
```

### Training speed

We timed one BF16 optimizer step per synthetic ticket, with two labelled questions, batch size 1 and gradient checkpointing. Each column shows mean seconds per step. After two warm-up steps per length we measured 10, 8 and 6 steps respectively, without evaluation or saves. These timings measure throughput only.

| Device | Training | 209–210 tokens | 1024 tokens | 2048 tokens | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| H100 SXM 80 GB | Head only | 0.228 | 0.278 | 0.359 | 68.17 GiB |
| H100 SXM 80 GB | LoRA (r=16, α=16) | 0.704 | 0.730 | 0.751 | 70.98 GiB |
| H100 SXM 80 GB | LoKr (dim=2, α=2, factor=4, ×0.5) | 0.936 | 0.781 | 0.963 | 70.91 GiB |
| M3 Max 128 GiB | Head only | 1.871 | 1.970 | 2.589 | — |
| M3 Max 128 GiB | LoRA (r=16, α=16) | 1.257 | 3.371 | 6.714 | — |
| M3 Max 128 GiB | LoKr (dim=2, α=2, factor=4, ×0.5) | 3.309 | 5.688 | 9.468 | — |

Both head-only runs used `musubi_blocks_to_swap` set to `0`, which automatically keeps the n-gram table in host memory. For H100 adapters we kept that setting and set `ramtorch` to `true` and `ramtorch_transformer_percent` to `0`. This keeps only the table on the CPU and enables LoKr bypass. We sampled GPU memory every 0.5 s, so brief peaks can be higher.

The M3 Max used one swapped block for adapters. In eager mode, Qwen4 uses Metal shaders for supported frozen experts and grouped RMSNorm. Backbone training also accelerates gated delta attention and causal convolution. The different order of floating-point operations can change adapter gradients. With `bypass_mode` set to `true` in the LoKr JSON, the M3 Max took 1.425, 4.421 and 8.047 seconds per step at the same lengths.

On Apple M5 GPUs, SimpleTuner automatically enables Metal 4 shader paths while keeping the M3 kernels unchanged: Metal 4 `mpp::tensor_ops::matmul2d` neural accelerators for frozen experts (with `simdgroup_matrix` fallback), 8-simdgroup threadgroup-cached scans and concurrent two-pass `qk_grad` for gated delta attention, 4-channel vectorized causal convolution with time-parallel weight gradients, and a lower 64-row crossover for grouped RMSNorm. In isolated BF16 kernel benchmarks on an Apple M5 Pro (16 GPU cores, 48 GiB unified memory, macOS 27.3, PyTorch 2.16.0), the M5 paths ran **1.94×** faster for experts at 2,048 tokens (10.69 ms forward / 8.94 ms backward vs. 19.39 ms / 18.67 ms on the M3 shader) and **~2.7×** faster at 4,096 tokens, **1.29–1.31×** faster for gated delta attention at 2,048 tokens (15.98 ms vs. 20.65 ms), **1.43–4.38×** faster across causal convolution forward and backward passes, and **1.4–4.3×** faster than PyTorch for 64–512-row grouped RMSNorm, with matching outputs. Full BF16 Clef-2 training exceeds 48 GiB of unified memory, so end-to-end training on M5 requires a higher-memory configuration (such as 96+ GiB).

At 8,192 tokens, the H100 averaged **0.823 s** for the head, **1.184 s** for LoRA and **1.406 s** for LoKr over 16 steps after three warm-ups. Both adapter runs used the [Qwen4 H100 settings](QWEN4.md#performance-tuning) with `unsloth` checkpoint offload, prefetch enabled and regional Inductor compilation. LoRA kept rank and alpha 16. The first LoRA step finished 268 seconds after server launch, including loading and compilation.

## 3. Run and evaluate

Start the server from the repository root. Check progress in the WebUI or run the two requests in another terminal.

```bash
simpletuner server --port 8001 --env clef2
```

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

`loss/val/dev` and `eval/decision_accuracy/dev` average labelled questions within each record and then weight records equally. To resume, keep the mode, data, sampler and process layout unchanged and set `resume_from_checkpoint` to `latest`.

## 4. Reload the result

If Cloudflare’s `load_release_model` reports a missing `xgrammar` import, run `python -m pip install xgrammar` in your inference environment. SimpleTuner’s Qwen4 loader can train without this package.

Use the same [release and loader](https://huggingface.co/Cloudflare/clef-2#usage) to obtain `model` and `processor`. For the head, load the exported weights into `model.head`. The matching `joint_head_config.json` sits beside them.

```python
from safetensors.torch import load_file

model.head.load_state_dict(load_file("output/clef2/pipeline/joint_head.safetensors"), strict=True)
```

For PEFT LoRA, keep the release head and apply the adapter to the backbone. For LoKr, use the exported README and `lycoris_config.json`.

```python
model.language_model.load_adapter("output/clef2-lora")
```
