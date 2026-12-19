# テキストと会話で Qwen4 の LoRA を学習する

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) に問い合わせを `billing` と `access` に振り分ける方法を教えます。データを点検し、4 回の更新で未知の 2 件を評価し、LoRA を保存して推論に読み込みます。この小さなデータセットは動作確認用です。精度の判断には例を増やしてください。

回答を学ぶ**教師あり微調整**と、生テキストを学ぶ**継続事前学習**はどちらも次のトークンを予測します。SimpleTuner はベースを凍結し、PEFT LoRA または LyCORIS LoKr のアダプターを更新します。全重みの学習やゼロからの事前学習には対応していません。

## 1. メモリの見積もりとインストール

[Qwen4](https://huggingface.co/blog/qwen4) は本体の約 350 億パラメーターに加え、層別の n-gram 埋め込み表に約 205 億を持ちます。BF16 の重みだけで約 104 GiB 必要です。ダウンロード、チェックポイント、キャッシュ用のディスク容量と活性値用の VRAM も確保してください。この例は H200 や B200 などの大容量 BF16 GPU 1 枚を想定します。容量が小さい場合は先に第 7 節を確認します。

テキスト検証 [#3987](https://github.com/bghira/SimpleTuner/pull/3987) を含む版を使います。マージ前ならクローン後に新しいリポジトリ内で `git fetch origin pull/3987/head` と `git switch --detach FETCH_HEAD` を実行してください。以下は CUDA 13.2 対応ドライバーを使う Linux 向けです。他の環境は[インストール](../INSTALL.ja.md)を参照してください。以降はリポジトリのルートで実行します。

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

`trust_remote_code` を有効にする前にモデルのコードを確認します。データ検査でもトークナイザーとプロセッサーが動きます。既定の Hub ID では SimpleTuner が固定したリビジョンを使います。推論でも同じ版を使ってください。

## 2. 学習用と評価用のデータを分ける

新しいフォルダーを使います。次のコマンドは 1 行 1 レコードの UTF-8 JSONL ファイルを 2 つ作成または上書きします。再帰的に検索されるので、評価用フォルダーは学習用の外に置きます。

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

重みの読み込み前に、学習時と同じトークナイザーとチャットテンプレートで両方を検査します。

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 2048
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 2048
```

学習用は 4 件で教師トークンが 8 個、評価用は 2 件で 4 個です。どちらも上限超過は 0 件のはずです。総数と教師トークン数の差が、回答のために読む文脈の量です。

### 学習対象のトークンを選ぶ

次はサンプルを置き換える形式です。JSONL、JSON 配列、文字列列を持つヘッダー付き CSV、Parquet に対応します。1 ファイルに限定するには `record_file` に相対パスを指定します。入れ子の会話は構造を保ってください。

```jsonl
{"text":"Each dispatch begins with a station code and ends with a timestamp."}
{"prompt":"Route: Send another receipt.","completion":"billing"}
{"messages":[{"role":"system","content":"Reply with a category."},{"role":"user","content":"I lost my password."},{"role":"assistant","content":"access"}]}
{"instruction":"Route this request","input":"The charge is incorrect.","output":"billing"}
{"conversations":[{"from":"human","value":"My login expired."},{"from":"gpt","value":"access"}]}
```

- **生テキスト**は追加される終了記号を含め、次のトークンをすべて学習します。長い文書は意味の切れ目で分割します。レコードごとに新しい文脈になります。
- **質問と回答のペア**、Alpaca、ShareGPT は回答を学習します。`prompt` と `completion` がともにメッセージ配列なら、後者のアシスタント発話のみが対象です。
- **チャット**は先頭のシステムメッセージを省略できます。ユーザーとアシスタントを交互に配置します。回答とツール呼び出しを学習し、ツールの結果は文脈に使います。ID と `reasoning_content` は[レコード形式](../DATALOADER.ja.md)を参照してください。

### 画像と動画を含める

`dataset_type` は `text` のままにします。パスはデータセットのルートからの相対指定です。既定では最初のユーザー発話にメディアが入ります。位置を指定する場合は種類ごとにプレースホルダーとファイルを順番に対応させます。

```jsonl
{"prompt":"Which fruit is shown?","completion":"A pear.","images":["media/pear.jpg"]}
{"messages":[{"role":"user","content":[{"type":"video"},{"type":"text","text":"What happens?"}]},{"role":"assistant","content":"A train stops."}],"videos":["media/train.mp4"],"media_kwargs":{"num_frames":8}}
```

動画は `num_frames` または `fps` を選びます。メディアの展開と会話の整形も `tokenizer_max_length` に含みます。既定は 16,384、範囲は 2～1,048,576 です。上限を超えたレコードは検査でエラーになります。上限より先にメモリや計算資源が不足する場合があります。

### Hub からデータを取り込む

この任意の例では別フォルダーにファイルを作成します。列の指定は `変換先=変換元` です。検査後に長すぎる行を直し、次の設定の学習フォルダーを変更します。評価用にも同種のデータを確保します。

```bash
simpletuner text import tatsu-lab/alpaca data/alpaca/train.jsonl \
    --split train --limit 100 --column instruction=instruction \
    --column input=input --column output=output
simpletuner text inspect data/alpaca --trust-remote-code --context-length 2048
```

## 3. サンプリングの設定

`config/qwen4/multidatabackend.json` に保存します。次節の学習設定で `dev` を評価専用にします。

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

サンプラーはエポックごとに ID をシャッフルします。順序を保つには `shuffle` を `false` にします。`repeats: 1` で 2 周します。各プロセスのバッチを満たすため、末尾でレコードが重複する場合があります。バッチの最長系列に合わせたパディングは損失から除外されます。

評価では選択した各データセットの先頭 `num_eval_images` 件を順番に読み、端数のバッチも含めます。画像モデルと共通の名前ですが、Qwen4 ではレコード数です。評価を無効にしても指定した ID は学習から除外されます。学習用を 1 つ以上有効にします。

WebUI の Model ページで **Qwen4** を選びます。**Dataset → Add text dataset** で各フォルダーを追加し、**Preview first record** で確認します。**Validation → Held-out text datasets** で `dev` を選びます。

## 4. LoRA の設定

`config/qwen4/config.json` に保存します。どちらのパスも SimpleTuner の起動ディレクトリが基準です。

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

ランクとアルファはともに 16 で、言語デコーダーのアテンション射影を学習します。視覚エンコーダーは凍結します。LoKr は [LyCORIS 設定](../OPTIONS.ja.md)と専用の重み形式を使います。

本番では `max_train_steps` を増やして評価と保存の間隔を広げます。エポックで指定する場合は `max_train_steps` を 0、`num_train_epochs` を正数にします。実験ごとに出力先を分けます。

## 5. 起動して進捗を確認する

環境名を指定してサーバーを起動すると学習が自動で始まります。この端末は開いたままにします。

```bash
simpletuner server --port 8001 --env qwen4
```

[WebUI](http://127.0.0.1:8001) を開くか別の端末で進捗を確認します。

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

ステップ 2 と 4 でチェックポイントと評価結果が得られます。損失は正解の前文を与えたときの次トークンの確率を測ります。生成した回答では、自分の出力を続けて入力したときの挙動が分かります。

| 指標 | 読み方 |
| --- | --- |
| `language/cross_entropy` | 学習対象トークンの交差エントロピー |
| `loss/val/dev` | 教師トークン数で重み付けした評価用の平均交差エントロピー |
| `eval/perplexity/dev` | 評価損失の指数。同じデータとトークナイザーで小さいほど良好。 |
| `eval/token_accuracy/dev` | 最も確率の高いトークンが正解だった割合 |
| `eval/tokens/dev` | 回答の終了記号を含む採点対象トークン数 |

複数の評価セットは `eval_dataset_id` に ID を列挙します。`pooled` は全トークンを等しく扱います。`evaluation_type: "none"` なら定期的な損失計算だけを行います。エポック単位では `eval_steps_interval` を `eval_epoch_interval` に置き換えます。

`validation_preview_steps: 1` は `validation.text` を配信します。`callback:validation` で `data.stream_id` ごとに `data.delta` を連結し、`data.done` が真になったら `data.text` を読みます。保存先は `output/qwen4/validation_text/` です。`validation_num_inference_steps` は生成トークンの上限です。

中断後は `resume_from_checkpoint` を `"latest"` にして同じ出力先を使います。データ、シード、反復、シャッフル、バッチサイズ、勾配累積、分散構成を維持します。チェックポイントにはサンプラーの位置とオプティマイザーの状態も入ります。

## 6. アダプターを読み込み応答を比べる

`adapter_config.json` と `adapter_model.safetensors` は `output/qwen4/` に一緒に置きます。学習後に GPU が解放されたら、以下を `infer_qwen4.py` に保存します。検証と同じベースの版、プロセッサー、チャット形式で、BF16 モデル全体を 1 枚の GPU に読み込みます。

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

初回だけアダプターを一時的に無効にします。両方とも貪欲法で生成し、新しいトークンだけを表示します。4 ステップでは応答が変わらない場合があります。複数の未知の質問と評価損失を比べてチェックポイントを選びます。

## 7. 規模を拡大する

- **重みのみの INT8** は `base_model_precision` で `int8-quanto`、`int8-torchao`、`int8-sdnq` を選べます。`quantize_via` を `cpu` にすると最初に元の重み全体を GPU に置かずに済みます。`pipeline` と `accelerator` も使えます。
- **オフロード**には `musubi_blocks_to_swap`（1～39）または CUDA/ROCm の `ramtorch` を使います。どちらも n-gram 表を CPU に残します。Musubi はブロック全体を移動し、RamTorch は射影を転送してパックしたエキスパートをアクセラレーターに残します。表と転送のために RAM を確保してください。
- **長い系列**は分割アテンションでも負荷が増します。バッチサイズ 1 から始めます。`kohaku-fa-auto` が対応する CuTe カーネルを選びます。同じ形状が続く場合は `dynamo_backend: "inductor"` と `dynamo_use_regional_compilation: true` を試し、ウォームアップ後に計測します。
- **複数 GPU・複数ノード**の機能は無料です。計算資源はご用意ください。データ並列は[分散ガイド](../DISTRIBUTED.ja.md)を参照してください。オフロード後の各レプリカが各デバイスに収まる必要があります。Qwen4 は FSDP 非対応です。

## 8. Qwen4 の学習手段を比較する

H100 80 GB 1 枚、全 40 層、BF16 LoRA ランク 16、バッチ 1、入力 8,192 トークン、融合 AdamW、凍結した n-gram 表は CPU に配置しました。両者で同じトークン列を使用しました。2 回のウォームアップ後の 7 ステップのスループット中央値と、ウォームアップを含む PyTorch の最大割り当て量です。 (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| トレーナー | Qwen4 の機能 | 入力トークン/秒 | 最大割り当て |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA、LoKr、INT8、評価指標、応答のライブ表示 | 8,056 | 77.73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | 最適化した LoRA カーネル、別途 4 ビット学習用モデルを提供 | 8,109 | 72.98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | SFT と [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) 用 Python トレーナー | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | テキストと視覚の QLoRA 用 YAML レシピ | — | — |

SimpleTuner はリージョナルコンパイルと CuTe 自動選択、Unsloth 2026.12.11 は再計算を使いました。この短い試験では Unsloth が約 0.7% 速く、メモリは 4.75 GiB 少なくなりました。速度には読み込み、データ準備、コンパイルのウォームアップ、保存、評価を含みません。横線は同条件の測定がないことを示します。収束や全所要時間の予測には使えません。

## 9. トラブルシューティング

| 症状 | 確認事項 |
| --- | --- |
| コンテキスト上限を超える | 報告された行を確認し、上限を上げる前に文章を短くするかフレーム数を減らします。 |
| 教師トークンがない | 空でない回答が質問の後にあり、発話順が正しいか確認します。 |
| 起動時にメモリ不足 | まず重みの配置を確認します。コンテキストの短縮は読み込み後の活性値メモリに効きます。 |
| アダプターを読み込めない | PEFT ファイル 2 個、ベースの版、アダプター形式を確認します。LoKr は別のローダーを使います。 |

[DATALOADER](../DATALOADER.ja.md) · [OPTIONS](../OPTIONS.ja.md) · [API](../api/TUTORIAL.ja.md)
