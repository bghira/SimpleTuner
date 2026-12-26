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

### 学習速度

BF16 で勾配チェックポイントを有効にし、ラベル付きの質問を 2 つ含む合成チケット 1 件をバッチサイズ 1 で処理して、オプティマイザを 1 回更新しました。各列は 1 ステップ当たりの平均秒数です。長さごとに 2 ステップのウォームアップを行い、評価や保存を挟まずにそれぞれ 10、8、6 ステップを計測しました。スループットのみの測定です。

| デバイス | 学習対象 | 209–210 トークン | 1024 トークン | 2048 トークン | 最大 VRAM 使用量 |
| --- | --- | ---: | ---: | ---: | ---: |
| H100 SXM 80 GB | ヘッドのみ | 0.228 | 0.278 | 0.359 | 68.17 GiB |
| H100 SXM 80 GB | LoRA (r=16, α=16) | 0.704 | 0.730 | 0.751 | 70.98 GiB |
| H100 SXM 80 GB | LoKr (dim=2, α=2, factor=4, ×0.5) | 0.936 | 0.781 | 0.963 | 70.91 GiB |
| M3 Max 128 GiB | ヘッドのみ | 1.871 | 1.970 | 2.589 | — |
| M3 Max 128 GiB | LoRA (r=16, α=16) | 1.257 | 3.371 | 6.714 | — |
| M3 Max 128 GiB | LoKr (dim=2, α=2, factor=4, ×0.5) | 3.309 | 5.688 | 9.468 | — |

ヘッドのみの学習ではどちらのデバイスでも `musubi_blocks_to_swap` を `0` にしました。この場合、n-gram テーブルは自動的にホストメモリに置かれます。H100 のアダプタ学習ではその設定に加えて、`ramtorch` を `true`、`ramtorch_transformer_percent` を `0` にしました。これで CPU にはテーブルのみを置き、LoKr のバイパスモードも有効にします。GPU メモリ使用量は 0.5 秒間隔で取得したため、瞬間的なピークはこれより高い可能性があります。

M3 Max のアダプタ学習ではデコーダーブロック 1 個をスワップしました。Qwen4 は eager モードで、対応する凍結済みエキスパートとグループ化 RMSNorm に Metal シェーダーを使います。バックボーンの学習時には Gated DeltaNet の注意機構と因果畳み込みも高速化します。浮動小数点演算の順序が変わるため、アダプタの勾配に差が生じる場合があります。 LoKr の JSON で `bypass_mode` を `true` にすると、M3 Max での同じ長さの 1 ステップ当たりの時間はそれぞれ 1.425 秒、4.421 秒、8.047 秒でした。

Apple M5 GPU では、SimpleTuner は M3 用カーネルをそのまま維持しつつ Metal 4 シェーダー経路を自動で有効化します。凍結済みエキスパート向けの Metal 4 `mpp::tensor_ops::matmul2d` ニューラルアクセラレータ（`simdgroup_matrix` フォールバック付き）、Gated DeltaNet 向けの 8 simdgroup スレッドグループキャッシュ走査および 2 パス並列 `qk_grad`、時間並列重み勾配を備えた 4 チャネルベクトル化因果畳み込み、さらに 64 行に引き下げたグループ化 RMSNorm の切替しきい値が含まれます。Apple M5 Pro（16 GPU コア、ユニファイドメモリ 48 GiB、macOS 27.3、PyTorch 2.16.0）での単体 BF16 カーネル計測では、M5 経路はエキスパートで 2,048 トークン時に **1.94 倍**（順伝播 10.69 ms / 逆伝播 8.94 ms、M3 シェーダーは 19.39 ms / 18.67 ms）、4,096 トークン時に **約 2.7 倍**、2,048 トークンの Gated DeltaNet で **1.29〜1.31 倍**（15.98 ms 対 20.65 ms）、因果畳み込みの順・逆伝播全体で **1.43〜4.38 倍**、64〜512 行のグループ化 RMSNorm で PyTorch 比 **1.4〜4.3 倍**高速化し、参照出力と一致しました。Clef-2 全体の BF16 学習には 48 GiB を超えるユニファイドメモリが必要なため、M5 でのエンドツーエンド学習にはより大容量のメモリ構成（96 GiB 以上など）が必要です。

8,192 トークンでは、H100 で 3 ステップのウォームアップ後に 16 ステップを計測しました。1 ステップの平均はヘッドのみが **0.823 秒**、LoRA が **1.184 秒**、LoKr が **1.406 秒**でした。どちらのアダプタも [Qwen4 の H100 設定](QWEN4.ja.md#performance-tuning)に従い、`unsloth` によるチェックポイント入力の CPU オフロード、プリフェッチ、Inductor のリージョン単位のコンパイルを有効にしました。LoRA のランクとアルファは 16 に維持しました。読み込みとコンパイルを含め、サーバー起動から LoRA の最初のステップ完了まで 268 秒かかりました。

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
