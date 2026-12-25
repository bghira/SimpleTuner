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
