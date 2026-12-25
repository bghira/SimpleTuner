# Clef-2 で問い合わせを振り分ける

[Cloudflare/clef-2](https://huggingface.co/Cloudflare/clef-2) は 1 回の順伝播で、すべての質問の選択肢を採点します。この例では担当チームと緊急度を判定します。動作確認に学習用 2 件と評価用 1 件を使います。品質の測定には事例を増やしてください。

[インストール](../INSTALL.ja.md)後、BF16 版に約 106 GiB、さらにチェックポイント用のディスク領域を確保します。どちらのモードでも Qwen4-35B-A3B MoE バックボーンと 1 億 900 万パラメーターの共同判定ヘッドを読み込みます。ブロック交換時は n-gram テーブルをホストメモリに置きます。`trust_remote_code` の有効化前に固定バージョンのコードを確認してください。

## 1. レコードを用意する

リポジトリのルートで `config/clef2` と 2 つのデータフォルダーを作り、次の内容を各ファイルに保存します。JSONL を再帰的に検索するため、評価フォルダーは学習フォルダーの外に置きます。

`data/clef2/train/tickets.jsonl`

```jsonl
{"state":"Please send a copy of my invoice.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
{"state":"Our service is down for everyone.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"support","urgent":true}}
```

`data/clef2/dev/tickets.jsonl`

```jsonl
{"state":"Can I get the invoice for July?","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
```

`choice` は選択肢 ID、`noul` は真偽値、`score` は 0 始まりの番号でラベルを指定します。各行で少なくとも 1 問に正解を付けます。未回答の質問も文脈に含まれます。画像、動画、部分的なラベルは[判定レコード](../DATALOADER.ja.md#decision)を参照してください。

## 2. 学習対象を選ぶ

次の 2 ファイルを保存します。WebUI では **Clef-2 → Decision head only** を選び、両方の判定データセットを追加し、**Validation → Held-out decision datasets** で `dev` を選びます。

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

`full` は共同判定ヘッドだけを更新します。**Qwen4 backbone adapters** を学習する場合は、次の項目を変更し、新しい出力先を使います。ヘッドは固定されます。[Qwen4 のメモリ設定](QWEN4.ja.md#performance-tuning)も使えます。LoKr には `lora_type` を `lycoris` に設定し、`lycoris_config` に LoKr の JSON を指定します。

```json
{
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "output_dir": "output/clef2-lora"
}
```

## 3. 実行と評価

リポジトリのルートでサーバーを起動します。WebUI で進捗を確認するか、別の端末で 2 つのリクエストを実行します。

```bash
simpletuner server --port 8001 --env clef2
```

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

`loss/val/dev` と `eval/decision_accuracy/dev` は各レコードで正解付きの質問を平均した後、レコードを等しく重み付けします。再開時はモード、データ、サンプラー、プロセス構成を保ち、`resume_from_checkpoint` を `latest` にします。

## 4. 結果を読み込む

Cloudflare の `load_release_model` で `xgrammar` が見つからない場合は、推論環境で `python -m pip install xgrammar` を実行してください。SimpleTuner の Qwen4 ローダーを使った学習にはこのパッケージは不要です。

同じ[リリースとローダー](https://huggingface.co/Cloudflare/clef-2#usage)で `model` と `processor` を取得します。ヘッドを学習した場合は `model.head` に重みを読み込みます。対応する `joint_head_config.json` も同じ場所にあります。

```python
from safetensors.torch import load_file

model.head.load_state_dict(load_file("output/clef2/pipeline/joint_head.safetensors"), strict=True)
```

PEFT LoRA では元のヘッドを保ち、バックボーンにアダプターを適用します。LoKr は出力先の README と `lycoris_config.json` を参照してください。

```python
model.language_model.load_adapter("output/clef2-lora")
```
