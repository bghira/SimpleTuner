# Qwen4 に場面の続きを書かせる

賭け事が好きな男が自分の時計を預けた質屋を相続したら、どうするでしょうか。英語の小説で LoRA を学習し、同じ書き出しで [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) の学習前後の文章を比べます。微調整から除いた作家の文章をどれだけ予測できるかも測ります。

回答を学ぶ**教師あり微調整**と、生テキストを学ぶ**継続事前学習**はどちらも次のトークンを予測します。SimpleTuner はベースを凍結し、PEFT LoRA または LyCORIS LoKr のアダプターを更新します。全重みの学習やゼロからの事前学習には対応していません。

## 1. メモリの見積もりとインストール

[モデル](https://huggingface.co/blog/qwen4)本体は約 350 億パラメータで、ほかに 205 億の n-gram テーブルがあります。指定版のダウンロード用にディスク約 106 GiB と、キャッシュやチェックポイント用の空きを確保してください。この例では H100 80 GB 1 枚と BF16 を使い、固定したテーブルをホスト RAM に置いてデコーダーの 1 ブロックを入れ替えます。読み込み時はホスト RAM に余裕を持たせてください。ほかの構成は第 7 節を参照してください。 [VRAM 容量から 1 GPU 用の設定を選ぶ](#vram-presets)。

以下は CUDA 13.2 対応ドライバーを使う Linux 向けです。他の環境は[インストール](../INSTALL.ja.md)を参照してください。以降はリポジトリのルートで実行します。

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

`trust_remote_code` を有効にする前にモデルのコードを確認します。データ検査でもトークナイザーとプロセッサーが動きます。既定の Hub ID では SimpleTuner が固定したリビジョンを使います。推論でも同じ版を使ってください。

## 2. 小説の章から続きを書く課題を作る

[Fundgrube](https://huggingface.co/datasets/schneewolflabs/fundgrube) には Project Gutenberg で米国のパブリックドメインとされる 25 作品の 884 章が収録されています。地域の利用条件や時代特有の表現、偏見を確認してください。スクリプトはデータの版を固定し、シード 42 で章をシャッフルしてジョージ・エリオットの作品を評価用に確保します。新しいディレクトリで一度実行します。

```bash
mkdir -p config/qwen4
python scripts/datasets/qwen4_prose.py
```

短い例では章末から段落単位で 100〜180 語を正解とし、直前の最大 2 段落を文脈にします。`scenes.jsonl` の 1 行を開き、つなぎ目で語り口を保ちながら場面が進むか読んでみましょう。

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 1024
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 1024
```

集計にはチャットテンプレートと終了記号が含まれます。損失の対象は続きとその終了記号だけです。長い例は第 7 節で別に学習します。

| 分割 | 場面数 | 総トークン数 | 教師トークン数 | 最長 |
| --- | ---: | ---: | ---: | ---: |
| `train` | 128 | 47,381 | 21,448 | 605 |
| `dev` | 12 | 4,431 | 2,035 | 511 |
| `long` | 8 | 75,452 | 1,283 | 10,608 |

### 学習対象のトークンを選ぶ

次はサンプルを置き換える形式です。JSONL、JSON 配列、文字列列を持つヘッダー付き CSV、Parquet に対応します。1 ファイルに限定するには `record_file` に相対パスを指定します。入れ子の会話は構造を保ってください。

```jsonl
{"text":"By four o'clock there were three men in the queue, and none of them would admit to being first."}
{"prompt":"Give the dog a reason to distrust the postman.","completion":"The postman had been wearing Father's boots since Tuesday."}
{"messages":[{"role":"system","content":"Write in first person."},{"role":"user","content":"Open a story in a lost property office."},{"role":"assistant","content":"On my third day at the counter a woman came in to claim me."}]}
{"instruction":"Replace the abstract emotion with an action.","input":"He was nervous about the interview.","output":"He wiped his palm on his trousers before he shook her hand."}
{"conversations":[{"from":"human","value":"Cut the filler from 'It was at that moment that the bell rang.'"},{"from":"gpt","value":"The bell rang."}]}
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

### 推敲の過程を編集用の学習例にする

ベースモデルに下書きを頼み、具体的な難点と修正指示を書いて、採用した稿を保存します。この例では感情を説明する下書きを、店主の行動で伝える文章に直します。修正指示までのやり取りを `prompt` に、最後の応答だけを `completion` に入れます。

```jsonl
{"prompt": [{"role": "user", "content": "Show that the grocer knows Ada is short of money."}, {"role": "assistant", "content": "A wave of empathy washed over him as he sensed her unspoken struggle."}, {"role": "user", "content": "Keep the two people and the shop. Let him help without embarrassing her."}], "completion": [{"role": "assistant", "content": "Ada counted the coppers a third time. “You’ve forgotten the deposit on the jar,” said Mr Bell.\n\n“I didn’t bring a jar.”\n\nHe tipped his pencils onto the counter. “What do you call that, then?”"}]}
```

検査結果は 128 トークン中 50 が教師信号です。全体を一つの `messages` にすると下書きも学習します。章の実験とは分け、同じ場面の改稿はすべて同じ分割に入れます。評価用プロンプトは学習に含めません。

自分で作る場合は `model.disable_adapter()` 内で別の書き出しを第 6 節の `reply` に渡します。下書きはそのまま保存し、編集者に修正指示と決定稿を書いてもらいます。会話ごとに JSONL で 1 行にまとめ、学習前に新しいフォルダーを検査します。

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

ランクとアルファはともに 16 で、言語デコーダーのアテンション射影を学習します。視覚エンコーダーは凍結します。LoKr は [LyCORIS 設定](../OPTIONS.ja.md)と専用の重み形式を使います。

GPU 1 枚で 128 場面を一巡します。エポック数で指定するなら `max_train_steps` を 0、`num_train_epochs` を正の数にします。実験ごとに新しい出力先を使います。

既定の `kohaku-fa-auto` では、H100 での学習時に対応する演算に KohakuFA-CuTe を使い、検証プレビューには PyTorch 標準の SDPA を使います。学習と検証の両方で Kohaku を必須にする場合は `attention_mechanism` を `kohaku-fa` に設定します。セクション 6 の単独実行スクリプトでは両モデルとも標準の SDPA を使います。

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

64、128 ステップで保存と評価を行います。損失は正解の続きを 1 トークンずつ予測する能力を測ります。自由生成では自分の書いた文章を文脈として続きを生成します。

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

二つの PEFT ファイルは `output/qwen4/` (`adapter_config.json`, `adapter_model.safetensors`) にまとめます。学習後に GPU が解放されたら次のコードを `infer_qwen4.py` として保存します。固定テーブルは CPU、それ以外の重みは GPU 1 枚に置きます。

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

初回はアダプターを無効にします。どちらも貪欲法で上限は 256 トークンです。各行は教師トークン数、損失、パープレキシティ、正解率の順です。生成文を `output/qwen4/validation_text/` の結果と比べてください。

モデル名を隠して両方を音読します。冒頭と同じ語り口でしょうか。時計と相続の条件がその後の出来事に影響していますか。無関係な物語にそのまま移せる文に印を付けましょう。エリオットの文章で損失が下がれば、その文章への適合度が上がったことがわかります。結末の良し悪しは別に判断します。

### H100 1 枚での実測結果

学習前に三つの書き出しを決めました。設定にある最初の例の出力を両方とも全文掲載します。数値は書き出したアダプターを有効にした場合と、同じ固定モデルで無効にした場合のものです。

| モデル | 損失 | パープレキシティ | トークン正解率 |
| --- | ---: | ---: | ---: |
| ベース | 3.3727 | 29.16 | 40.20% |
| 64 × `1e-4` | 2.7464 | 15.59 | 43.10% |
| 128 × `1e-4` | 2.7089 | 15.01 | 43.69% |
| 128 × `2e-5` | 2.8416 | 17.14 | 42.16% |

エリオットの作品は今回の微調整から除外しましたが、事前学習に含まれていた可能性があります。検証したのは一つのシードと限られた英語小説の文体です。

**ベース**

> It was the one I'd wagered to Joe Bonnington in January and lost, and I stood there a moment, feeling the old heat crawl up the back of my neck. The ticket in the glass said it had been pawned that same morning. Which meant either Bonnington had moved fast, or— I turned the idea over carefully, the way you do when you don't want to look a gift horse in the mouth. Maybe somebody had found it fair and square. Maybe Aunt May had known. I bought it back for eleven shillings, which was robbery, and walked out with it ticking against my palm like a second heart. Outside, the street smelled of wet stone and coal smoke. I had a shop now, and a watch, and no intention of giving up gambling.

**128 回更新後 · `2e-5`**

> I hadn't seen it in three years. I'd pawned it in Atlantic City, the night I'd lost the car and the ring and the coat off my back. It was a good watch, too—Elgin, gold-filled, worth more than anything else in the window by a long shot. I stood there on the sidewalk and stared at it through the glass, and a man on a bench beside me lighting a cigarette said, "You want it, son?" I said I did. He said, "Then go in and buy it." I said I had no money. He said, "Then you'd better go in and sell something." I had nothing to sell. He looked at me a long time, and then he reached into his pocket and put a dollar on the ledge between us, and walked away before I could say a word.

私は LoRA の売り買いをめぐる会話が好きです。“Elgin, gold-filled” は質屋の目に留まりそうな細部です。ベースは “ticking against my palm like a second heart” というありふれた比喩を使いますが、最後の一文ではメイおばさんとの約束により直接的に立ち返ります。`1e-4` の両チェックポイントはエリオットでの成績が良い一方、三つの書き出しすべてで貪欲法による繰り返しが起きました。`2e-5` では時計の場面に一貫性がありました。チェックポイントを選ぶときはこうした違いにも耳を傾けてください。

表の各行に更新回数と学習率を示します。H100 1 枚で BF16、Transformers 5.27.1、Flash Linear Attention 0.6.2、Hopper 向けにビルドした causal-conv1d 1.7.0 を使い、アダプターを再読み込みしました。学習時の混合精度プレビューと単独生成では文面が異なりました。同じ推論プロセス内で比較してください。低い学習率ではほかの 2 例もループしませんでしたが、電報の例は書き出しを繰り返し、誰が靴下を持っているか取り違えました。

H100 で `kohaku-fa` を指定して学習率 `2e-5` の実験を繰り返しました。書き出した 200 個の LoRA テンソルは自動モードの結果とビット単位で一致しましたが、学習中の質屋の場面のプレビューは異なりました。文章を比較するときは推論バックエンドを固定してください。

両方のモデルを厳密モードの KohakuFA-CuTe で比較するには、`infer_qwen4.py` の `with model.disable_adapter():` の直前に次のコードを挿入します。新しいプロセスで実行してください。設定は両方の推論に適用されます。

```python
from types import SimpleNamespace

from simpletuner.helpers.training.attention_backend import AttentionBackendController, AttentionPhase

cfg = SimpleNamespace(attention_mechanism="kohaku-fa", model_family="qwen4")
AttentionBackendController.apply(cfg, AttentionPhase.EVAL)
```

両方で Kohaku を使うと、パープレキシティは 29.25 から 17.13 に下がりました。今回はベースモデルが書いた質屋の場面の方が好みでした。語り手はメイおばさんの帳簿に自分の取引を 43 件も見つけます。LoRA 版では語り手が自分は死んだと語り、最後にメイおばさんがまだ生きていると書いたメモが登場します。どちらのバックエンドでも損失は下がりましたが、続きの好みは逆転しました。

## 7. 規模を拡大する

### 章全体で試す

上限を上げるだけでは例の長さは変わりません。ここでは結末を除く章全体を入力します。8,192 トークンでは 7 件が超過し、16,384 では全 8 件が収まります。最長は 10,608 です。75,452 トークンのうち予測対象は 1,283 だけで、文脈を読む計算量も必要です。

```bash
simpletuner text inspect data/qwen4/long --trust-remote-code --context-length 16384
```

学習完了後に最初のサーバーを停止します。リポジトリ直下で次を一度実行し、別の設定と出力先を作ります。短い例の続きから再開せずベースモデルから始めます。バッチサイズ 1 と勾配チェックポイントは維持します。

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

H100 80 GB 1 枚で 12 ブロックを入れ替え、`learning_rate` を `0.0001` にして全 8 件を学習しました。`checkpoint-8` を保存し、評価用の 2,035 トークンでパープレキシティは 23.52 でした。

評価は引き続き短い文脈を使います。遠くの情報を覚えているか調べるには、別の章を確保して冒頭の事実が必要な結末を書き、全文と直前 2 段落だけで同じ結末を採点します。32K に伸ばすには同じ本の連続する章を順につないでから結末を切り出し、`--context-length 32768` で検査して `tokenizer_max_length` も合わせます。規模を広げる前に最長の例でメモリを確認します。

### メモリとスループットのその他の設定

- **重みのみの INT8** は `base_model_precision` で `int8-quanto`、`int8-torchao`、`int8-sdnq` を選べます。`quantize_via` を `cpu` にすると最初に元の重み全体を GPU に置かずに済みます。`pipeline` と `accelerator` も使えます。
- **オフロード**には `musubi_blocks_to_swap`（1～39）または CUDA/ROCm の `ramtorch` を使います。どちらも n-gram 表を CPU に残します。Musubi はブロック全体を移動し、RamTorch は射影を転送してパックしたエキスパートをアクセラレーターに残します。表と転送のために RAM を確保してください。
- **長い系列**は分割アテンションでも負荷が増します。バッチサイズ 1 から始めます。`kohaku-fa-auto` が対応する CuTe カーネルを選びます。同じ形状が続く場合は `dynamo_backend: "inductor"` と `dynamo_use_regional_compilation: true` を試し、ウォームアップ後に計測します。
- **複数 GPU・複数ノード**の機能は無料です。計算資源はご用意ください。データ並列は[分散ガイド](../DISTRIBUTED.ja.md)を参照してください。オフロード後の各レプリカが各デバイスに収まる必要があります。Qwen4 は FSDP 非対応です。

**コンテキスト並列**では、長いレコードを複数の GPU で分担します。GPU が 2 枚の場合は Hardware で **Context Parallel Size** を `2` に設定し、**Context Parallel Rotation** は `allgather` のままにします。GPU が 4 枚でサイズが `2` なら独立した 2 バッチを学習し、`4` なら各レコードを 4 分割します。プロセス数と再帰型アテンションのキーヘッド数、バリューヘッド数がすべてこのサイズで割り切れる必要があります。

```json
{
  "context_parallel_size": 2,
  "context_parallel_comm_strategy": "allgather"
}
```

`attention_mechanism` は `kohaku-fa-auto` のままにします。このモードではネイティブの SDPA を使います。モデルの重みは各 GPU に複製されます。評価と生成には 1 枚の GPU を使うため、最長の検証例が 1 枚に収まることを確認してください。再開時は同じトポロジーを維持してください。

Qwen4 は単一 GPU での学習も含め、CUDA の BF16 行列積で split-K を無効にし、単精度で累積します。デバイスごとの系列長の違いによるエキスパート選択の変化を抑えますが、並列構成を変えると、各トークンを処理するエキスパートやアダプターの更新内容が変わることがあります。

<a id="performance-tuning"></a>

## 8. パフォーマンスチューニング

**最長の学習サンプルをバッチサイズ 1 で試します。** GPU 1 枚に収まる場合はデータ並列（DDP）で同時に処理するサンプル数を増やします。1 系列にさらにメモリが必要な場合はコンテキスト並列（CP）で分割します。テンソルの形状が安定したら領域ごとのコンパイルを試してください。

<a id="vram-presets"></a>

<details markdown="1">
<summary>128 シーン用の単一 GPU 設定を選ぶ（24～141 GB）</summary>

第 4 節の元の設定を使います。バッチサイズ 1、ランク 16、BF16 演算、上限 1,024 トークンです。最長のシーンは 605 トークンです。章全体を使う場合は第 7 節を参照してください。

- **24、32 GB** · まず `24g` または `32g` を試します。RTX 3090、4090、5090 では VRAM 使用量がほぼ同じで、ブロックを退避する BF16 が、退避数を減らした INT8 の約 4 倍の速度でした。
- **48 GB** · BF16 の重みを維持するには `48g` を使います。`48g-int8` ではデコーダーが GPU に収まり、更新時間は L40S で半分、RTX A6000 で 3 分の 1 になりました。精度を選ぶ前に評価データの損失を確認してください。
- **80、141 GB** · `80g` では n-gram テーブルを CPU に置き、活性化チェックポイントを有効にします。H200 では `141g` でモデル全体を GPU に載せ、活性化チェックポイントを無効にします。

重みと転送バッファ用に **ホスト RAM** を確保してください。4090 ではコンテナの匿名メモリと共有メモリだけで `24g` は 93 GiB、`24g-int8` は 74 GiB を使いました。ファイルキャッシュや OS 用の容量も必要です。どちらも 106 GiB のチェックポイント全体をダウンロードします。

`profile` でプリセットを選び、リポジトリのルートでコマンドを 1 回実行して別の設定を作ります。第 3 節のデータ設定を再利用します。48 GB 以下では評価用データによる測定を残し、256 トークンのプレビューを省きます。生成のたびに重みを転送すると、処理時間の大半を占める場合があります。第 6 節の推論スクリプトには引き続き BF16 デコーダーを置ける容量が必要です。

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

第 6 節では `PeftModel.from_pretrained` のアダプターのパスだけを `output/qwen4-<profile>` に変更します。プロンプトは元のファイルから読み込みます。

</details>

<details markdown="1">
<summary>単一 GPU の所要時間とメモリを比較する</summary>

同じ順にシャッフルしたシーンを `kohaku-fa-auto` で学習し、オプティマイザーの更新 3〜12 回目の平均時間を測定しました。小さいほど高速です。VRAM は各実行の全期間で 0.5 秒ごとに測定したため、瞬間的なピークはさらに高い場合があります。ホストのメモリや PCIe 速度が異なるので、同じ GPU 内で比較してください。12 ステップのテストは容量と速度の確認用です。今回は H100 と H200 で 128 シーンの全工程を完了しました。

精度の後の数字は `musubi_blocks_to_swap` です。1 ブロックでも退避すると 38.15 GiB の n-gram テーブルもホスト RAM に移ります。**†** は `gradient_checkpointing: false` での測定です。それ以外はすべて有効です。

**CPU** の行では n-gram テーブルのみを CPU に置きます（`ramtorch: true`、`ramtorch_transformer_percent: 0`、退避ブロック数 0）。INT8 は `int8-torchao` と `quantize_via: "pipeline"` を使います。ここでの Qwen4 は BF16 と重みのみの INT8 に対応しています。GPU が対応していても FP8 と NVFP4 は使えません。

| GPU | 重み · 退避数 | 秒/更新 | ピーク GiB |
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

24 GB と 32 GB のカードでは BF16 プリセットで約 5 GiB の空きが残ります。最長のシーンと評価がどちらも収まる場合、`musubi_blocks_to_swap` を 4090 で 30、5090 で 25 に減らしてみてください。更新時間は約 5% 短くなりましたが、空き容量は約 2 GiB になりました。

INT8 には初期コストもかかります。RTX A6000 で読み込み、量子化、保存、評価を含めた 12 回の更新は、`48g-int8` で **393 秒**、`48g` で **381 秒** でした。INT8 の更新速度の利点は長い学習ほど大きくなります。

**80 GB では活性化チェックポイントを有効にしてください。** 無効にした短いテストでは A100、H100 ともにピークが 79.17 GiB でした。H100 で全件を試すと更新 2 回後に cuBLASLt エラーで停止しました。有効にして n-gram テーブルだけを CPU に置く `80g` では 162 秒で完走し、更新は平均 0.550 秒、ピークは 68.13 GiB でした。

H200 に全重みを載せた 12 ステップの試行では、活性化チェックポイントを無効にすると 1 更新あたり 0.517 秒から 0.334 秒になりました。重みのダウンロード済みの状態で、サーバー起動から 128 回の更新、評価、プレビュー終了まで 135 秒、ピークは 118.90 GiB でした。より大容量の GPU でもこの設定から試し、長い系列では再測定してください。B200 と B300 は今回未測定です。

</details>

<details markdown="1">
<summary>同じ H100 でチュートリアル全体を比較する</summary>

同じ H100 80 GB で最適化の前後に第 4 節と第 7 節を再実行しました。シード 42、ランク 16、`kohaku-fa-auto`、固定リビジョンの重みを使いました。トレーナーの計測から最初の 2 回と、中間保存・評価直後の 65 回目の更新を除きました。パープレキシティは同じ評価用 2,035 トークンでトレーナーが計算した値です。

[`bf967fa3f`](https://github.com/bghira/SimpleTuner/commit/bf967fa3fcca3593d9ae91c9564bf8d4e7fcd0c9) → [`b2cb9c84e`](https://github.com/bghira/SimpleTuner/commit/b2cb9c84ebdf294124787e34f06d46e191f50008) · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · TorchAO 0.18.0 · Triton 3.9.0

| 実行 | 更新回数 | 秒/更新 | ピーク GiB | 検証用データのパープレキシティ |
| --- | --- | ---: | ---: | ---: |
| シーン · 変更前 | 128 | 0.889 | 67.98 | 17.14 |
| シーン · 変更後 | 128 | 0.702 | 67.95 | 17.07 |
| 章全体 · 変更前 | 8 | 12.998 | 69.88 | 22.95 |
| 章全体 · 変更後 | 8 | 5.800 | 69.63 | 23.15 |

サーバー起動から終了まで、保存・評価・プレビューを含めてシーンの学習は変更前 265 秒、変更後 230 秒でした。キャッシュが温まった状態で元のコードを再実行すると 247 秒でした。章全体では変更前 197 秒、変更後 140 秒でした。モデルのダウンロード時間は含みません。

128 シーンでは更新時間が **21% 短縮**され、全 8 章では同じ GPU で **2.24 倍**の速度になりました。パープレキシティの変化は逆方向です。シード 1 つと少量の評価データだけでは文章の質が向上したとは判断できません。

第 6 節の SDPA スクリプトでシーン用の 2 つのアダプターも再読み込みしました。ベースモデルの応答は 3 つのプロンプトすべてで一致しました。電報のシーンでは、従来のアダプターは冒頭を繰り返し、新しいものは会話から始めました。再読み込み後の評価用データのパープレキシティはそれぞれ 17.21 と 17.05 でした。チェックポイントの比較では推論設定を固定してください。

</details>

<a id="checkpointing-8k"></a>

**GPU 1 枚で 8K の BF16 学習。** H100 80 GB では、再計算に使う層の入力を CPU に退避すると VRAM を節約できます。H200 141 GB でチェックポイントを全層から 8 層ごとに 3 層に絞ると、スループットが **19.2%** 向上し、割り当て済みメモリのピークが **53.29 GiB** 増えました。

<details markdown="1">
<summary>8,192 トークンでチェックポイントの配置を選ぶ</summary>

[WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) から切り出した 8,192 トークンの文章を 1 回の更新につき 1 件使い、Qwen4 の学習モデルを直接計測しました。BF16 の LoRA（ランクと alpha はともに 8）、融合版 AdamW、`kohaku-fa-auto` と Inductor による領域ごとのコンパイルを使用しました。3 回のウォームアップ後、毎回異なる文章で連続 16 回の更新を計測しました。表は更新 1 回の平均時間、総入力トークン数を経過秒数で割った値、PyTorch のメモリ使用量のピークを示します。読み込み、コンパイル、評価、保存は計測に含めていません。

| GPU とチェックポイント | ミリ秒/更新 | 入力トークン/秒 | 割り当て済み (GiB) | 予約済み (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · `unsloth`、全層 | 1,321.4 | 6,199 | 70.72 | 71.90 |
| H200 · `torch`、全層 | 1,012.8 | 8,088 | 79.43 | 79.77 |
| H200 · `torch`、8 層ごとに先頭の 3 層 | 849.7 | 9,641 | 132.72 | 132.99 |

**H200 1 枚**では、第 4 節の設定に以下を反映します。新しい出力先を用意し、コンテキスト長を使い切るだけの長さがあるサンプルで試してください。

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

**H100 1 枚**では、`gradient_checkpointing_backend` を `unsloth` に変更し、`gradient_checkpointing_interval` と `gradient_checkpointing_segment_stride` を削除します。SimpleTuner の機能で活性値を CPU に退避できます。H200 で 8 層中 3 層の設定でもメモリが不足する場合は、同じ 2 項目を削除し、`torch` のままにします。

**なぜ 8 層中 3 層か。** Qwen4 は 4 層ごとにインデックス付きアテンションを使います。第 1～3 層、第 9～11 層という順にチェックポイントを設定すると、全 40 層のうち 15 層を再計算し、インデックス付きアテンションの全層で活性値を保持できます。別途採取したトレースでは、順伝播のカーネル起動回数は 4,558 回のまま、逆伝播では 7,572 回から 4,507 回に減りました。

**領域ごとのコンパイルの効果は？** 別の H200 のテストではアダプターの重みを固定し、全層にチェックポイントを設定しました。8 回の更新時間の中央値は、eager モードの 1,863 ミリ秒から領域ごとのコンパイルで 1,005 ミリ秒に短縮されました。eager モードで 8 層中 3 層に絞るとメモリ不足になりました。[標準の SDPA で試したほかの配置](../experimental/SEGMENTED_CHECKPOINTING.ja.md#qwen4)も参照してください。

**どのテンソルを転送するか。** 凍結した 38.15 GiB の n-gram テーブルは CPU に置いたままです。8K では、第 2 層が順伝播と再計算でそれぞれ 32 MiB 分の行を読み込みます。デコーダーのほかの重みは GPU に常駐します。H100 で大きな転送が発生するのは、逆伝播のために保存した層の入力を GPU に戻すときです。CPU での検索を含め、コンパイルしたデコーダーの各領域で Dynamo が記録したグラフブレークは 0 件でした。

PyTorch 2.15.0+cu132、Transformers 5.27.1、PEFT 0.22.0 を使い、`TORCH_BLAS_PREFER_CUBLASLT=1` と `PYTORCH_ALLOC_CONF=expandable_segments:True` を設定しました。

</details>

<details markdown="1">
<summary>先読み、選択的な再計算、中間活性値の退避を試す</summary>

**トレーナーの設定。** これらのオプションには [Qwen4 の活性値管理に関する変更](https://github.com/bghira/SimpleTuner/pull/4035) が必要です。上記の該当する GPU の設定を基に変更します。モデルに変更を組み込んだ後、設定ごとに改めて 16 回の更新を計測しました。トレーナーは起動時に先読みを試し、順伝播と逆伝播の合計時間が 2% を超えて短縮された場合に先読みを続けます。

- **H100。** `gradient_checkpointing_offload_prefetch` を `true` にします。割り当て済みメモリは 70.72 GiB のまま、入力トークンの処理速度は毎秒 6,126 から 7,179 に上がりました。VRAM に余裕があれば `qwen4_keep_indexed_layers` を `4` にしてみてください。`5` では毎秒 7,285 トークンに達しましたが、予約済みメモリが 77.27 GiB となり、空きはわずかです。
- **H200 で速度を優先する場合。** `gradient_checkpointing_interval` と `gradient_checkpointing_segment_stride` を削除します。`gradient_checkpointing` を `false`、`qwen4_gdn_budget_layers` を `20`、`qwen4_gdn_memory_budget` を `0.60` にします。割り当て済みメモリは 133.11 GiB で、処理速度は 8 層中 3 層の設定での毎秒 9,666 トークンから 10,041 トークンに上がりました。
- **H200 で VRAM を節約する場合。** 8 層中 3 層の設定を維持し、`qwen4_offload_intermediate_layers` を `36`、`gradient_checkpointing_offload_prefetch` を `true` にします。セグメント間の活性値の一部を CPU に退避すると、割り当て済みメモリのピークは 132.72 GiB から 124.47 GiB に下がり、処理速度は毎秒 9,538 トークンでした。

**最初の実験。** 次の表は各試作版で 16 回の更新を計測した結果です。現在のトレーナーでは、データを使う CUDA ストリーム上で PyTorch がメモリを再利用するため、復元用バッファーのサイズを変更できます。

| GPU と試作した方式 | ミリ秒/更新 | 入力トークン/秒 | 割り当て済み (GiB) | 予約済み (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · チェックポイントの入力を先読み | 1,143.2 | 7,166 | 70.72 | 73.93 |
| H100 · 先読みと 4 層の活性値保持 | 1,109.0 | 7,387 | 74.96 | 77.84 |
| H100 · 復元用バッファー 2 個と 5 層の活性値保持 | 1,094.4 | 7,485 | 76.81 | 77.86 |
| H200 · Gated DeltaNet の 20 層にメモリ予算を設定 | 818.6 | 10,007 | 133.11 | 133.40 |

**H100。** 各チェックポイントに固定の識別子を付けると、SimpleTuner が次に読み込む入力を学習できました。別のトレースでは、256 MiB ずつ 38 回（計 9.5 GiB）GPU に戻す転送時間のうち、GPU の計算と重なる割合が 0% から **93.3%** に増えました。カーネル起動回数はどちらも 12,132 回です。先読みだけで、割り当て済みメモリのピークを増やさずにスループットが **15.6%** 向上しました。

インデックス付きアテンションを使う第 28、32、36、40 層の活性値を保持しました。別の試作版では第 24 層も加え、復元時に GPU バッファー 2 個を交互に使いました。この方式のスループットは H100 の基準値を **20.7%** 上回りました。同じ条件で 8 回更新すると、バッファーの再利用によりメモリ割り当ての再試行が 16 回から 0 回に減りました。保持する層を 6 層に増やすとメモリ不足になりました。

**H200。** 層単位のチェックポイントを無効にし、Gated DeltaNet の 20 層でどの中間テンソルを再計算するかを Inductor に委ねました。[領域ごとの活性値メモリ予算](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/graph.py#L574-L644)を `0.60` にすると、対象の 1 層あたりに保存する中間テンソルは 3,105 MiB から 671 MiB に減りました。スループットは 8 層中 3 層の設定より **3.8%** 向上しました。

別の H200 用試作版では 8 層中 3 層の設定を維持し、MoE と Gated DeltaNet の活性値の一部を CPU に退避しました。同じ 8 件の入力で比較すると、割り当て済みメモリのピークは **8.06 GiB** 下がり、更新時間の中央値は 841 ミリ秒から 849 ミリ秒に増えました。

別途アダプターの重みを固定して調べたところ、どの方式でも 8 件すべての入力で、同じ GPU の全層チェックポイント時と損失が一致しました。勾配にはわずかな差がありました。長時間の学習に入る前に、手元のデータで評価用サンプルの損失と生成文を比較してください。

</details>

**長いコンテキストのベンチマーク。** 表は **全 GPU の合計入力トークン数/秒** と **メモリ使用量が最大の GPU のピーク値（GiB）** を示します。ランク 8 の LoRA で合成テキストを繰り返す短時間の測定です。初期設定を選んだら、手元のデータで速度と評価用データの損失を測ってください。第 9 節はランク 16 の別の測定です。

<details markdown="1">
<summary>H200 で 32K～128K トークンの系列を学習する</summary>

H200 4 枚で 32K を学習するには、第 4 節の設定に以下の項目を反映します。新しい出力先と、実際にその長さのサンプルを含むデータセットを使います。`tokenizer_max_length` は上限だけを変更します。64K なら `65536`、128K なら `131072` にします。検証は GPU 1 枚で実行するため、別途メモリを確認してください。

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

両列とも eager 実行で、Gated DeltaNet の融合スキャンを使い、1 ブロックをスワップします。n-gram テーブルはホスト RAM に置きます。最終列は負荷分散後のピーク値です。

| 長さ | GPU 数 | 元の順序 | 負荷分散後 | 向上率 | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 1 | 1,915 | — | — | 127.48 |
| 32K | 2 | 3,014 | 3,638 | +20.7% | 98.73 |
| 32K | 4 | 5,283 | 6,608 | +25.1% | 84.05 |
| 64K | 4 | 3,415 | 4,881 | +42.9% | 100.01 |
| 128K | 4 | 1,990 | 3,072 | +54.4% | 131.89 |

32K では GPU 4 枚で 1 系列を処理する速度が 1 枚の **3.45 倍** です。アテンションのドロップアウトがゼロで、各 CP シャードを半分にした長さが 512 トークンの倍数なら、SimpleTuner は前方と後方のクエリを自動で組み合わせます。全重みを GPU に置いた別の 32K 計測では、4 ランクのアテンション時間が 0.55～3.20 秒から各 1.87 秒に揃い、ランク 0 の NCCL 時間は 2.97 秒から 0.10 秒に減りました。

</details>

<details markdown="1">
<summary>サンプル数とコンテキスト長のどちらを優先するか</summary>

GPU 4 枚で 1 レプリカあたり 1 サンプル、勾配累積なしの場合、`context_parallel_size` を `1`、`2`、`4` にすると 1 ステップあたりそれぞれ 4、2、1 サンプルを処理します。更新を比較する際はグローバルバッチサイズを考慮してください。

| H200 4 枚、32K | サンプル/ステップ | スワップ数 | トークン/秒 | GiB |
| --- | ---: | ---: | ---: | ---: |
| DDP | 4 | 1 | 7,640 | 128.34 |
| CP4 | 1 | 1 | 6,608 | 84.05 |
| 2 × CP2 | 2 | 0 | 6,072 | 138.96 |
| 層の逐次分割（試作） | 2 | 0 | 3,862 | 114.69 |

DDP は 4 倍のサンプルを処理し、GPU 1 枚の 3.99 倍のスループットを達成しました。最後の 2 行は同じグローバルバッチで、全重みを GPU に置き、元のクエリ順で測定しました。試作ではペアの各 GPU に 20 層ずつ配置し、ステージ間で 1 GiB の活性値を送り、逆方向に勾配を返しました。同時に実行するのは 1 ステージだけです。トレーナーでこの構成は選択できません。

</details>

<details markdown="1">
<summary>H100 80 GB 1 枚で CPU に移す対象を選ぶ</summary>

8K の BF16 では、まず凍結した n-gram テーブル（38.15 GiB）だけを CPU に置いてみてください。第 4 節の設定に以下を反映します。チェックポイントのバックエンド `unsloth` は保存する活性値を CPU に移します。学習は引き続き SimpleTuner で行います。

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

`ramtorch_transformer_percent` を `100` にすると対象の投影層 602 個（3.32 GiB）を順次転送します。まとめて格納した BF16 のエキスパートは引き続き約 60 GiB の GPU メモリを使います。ブロックごと移すには `ramtorch` を無効にして `musubi_blocks_to_swap` を `4` にします。

| 長さ | 重み | オフロード | チェックポイント | トークン/秒 | GiB |
| --- | --- | --- | --- | ---: | ---: |
| 4K | BF16 | テーブルのみ | torch | 1,231 | 74.76 |
| 4K | BF16 | Musubi × 4 | torch | 1,062 | 70.02 |
| 8K | BF16 | RamTorch 100% | torch | メモリ不足 | — |
| 8K | BF16 | Musubi × 4 | torch | 899 | 77.89 |
| 8K | BF16 | テーブルのみ | unsloth | 941 | 74.54 |
| 8K | BF16 | RamTorch 100% | unsloth | 894 | 74.49 |
| 8K | BF16 | Musubi × 4 | unsloth | 876 | 68.85 |
| 12K | BF16 | RamTorch 100% | unsloth | 738 | 78.17 |
| 8K | INT8 | RamTorch 100% | torch | 815 | 53.90 |
| 8K | INT8 | Musubi × 4 | torch | 604 | 52.23 |

INT8 の測定では `base_model_precision` = `int8-torchao`、`quantize_via` = `pipeline` を使い、両方でアダプターを保存できました。逆量子化時の丸め方で更新値が変わることがあるため、長時間の学習前に評価用データの損失を確認してください。

4K で 8 ステップを計測したところ、デコーダーの実行順を学習することで未使用の先読みが 1.91 から 0.18 GiB に、順伝播中のオンデマンド転送が 7.52 から 3.69 GiB に減りました。複数 GPU では `/dev/shm` の空き容量を確認し、不足する場合は拡張するか、`SIMPLETUNER_RAMTORCH_SHARED_PARAMETERS=0` でプロセスごとに CPU 上にコピーを保持します。 H200 2 枚での 8K RamTorch 測定では、重みの共有を無効にすると、共有メモリが 64 MiB のコンテナでも CP2 で 1,398 トークン/秒（ピーク 76.92 GiB）を達成しました。

</details>

<details markdown="1">
<summary>領域ごとのコンパイルが有効な条件</summary>

最初のステップを別に計測します。同じ系列長を繰り返し使う場合は、eager で動作する設定に次の項目を追加します。ラッパーを比較するには `dynamo_wrapper` を `python` に変えます。

```json
{
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

| 32K 構成 | モード | 初回（秒） | 以降の平均（秒） | トークン/秒 | GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 × H100 | Eager | 42.84 | 18.98 | 1,727 | 40.2 |
| 2 × H100 | Python | 48.20 | 16.06 | 2,041 | 45.3 |
| 2 × H100 | C++ | 48.22 | 15.92 | 2,058 | 40.2 |
| 4 × H200 | Eager | 6.85 | 4.71 | 6,957 | 123.8 |
| 4 × H200 | C++ | 108.88 | 3.36 | 9,761 | 124.2 |

同じハードウェアの行を比較してください。H100 はキャッシュあり、CP2、39 ブロックのスワップ、元のクエリ順で計測しました。H200 はキャッシュなし、CP4、負荷分散ありで、全重みを GPU に置きました。H200 の C++ は 2 ステップ目以降に約 1.35 秒ずつ短縮でき、初回の追加分 102 秒を約 76 ステップで回収できる計算です。

コンパイル比較の H200 の行を再現するには `musubi_blocks_to_swap` を `0` に設定し、`ramtorch` は無効にします。上の 32K の例は 1 ブロックをスワップするため、eager では GPU 1 枚あたり約 40 GiB 節約できます。

両ラッパーともグラフブレークは 0 件でした。H200 で 4 回更新した時点で、eager と C++ の LoRA B 行列のコサイン類似度は 0.788 でした。重みが有限値でも収束の同等性は保証されません。学習トークン数を揃えて評価用データの損失と生成結果を比べてください。

</details>

<details markdown="1">
<summary>オフロード条件を揃えて H100 と H200 を比較する</summary>

ベースラインは初期の CP 実装、eager 実行、39 ブロックのスワップです。各行では全 GPU で 1 系列を処理し、重みの転送時間を含めています。 H100 1 枚では 64K、2 枚では 128K でメモリ不足になりました。

| 長さ | GPU 数 | H100 トークン/秒 | H200 トークン/秒 | H200 向上率 |
| --- | ---: | ---: | ---: | ---: |
| 32K | 1 | 370 | 466 | +26.2% |
| 32K | 2 | 568 | 710 | +24.8% |
| 32K | 4 | 835 | 1,000 | +19.8% |
| 64K | 4 | 589 | 751 | +27.5% |
| 128K | 4 | 375 | 482 | +28.4% |

H100 2 枚の 64K では 376 トークン/秒（1 枚あたり 71.88 GiB）、H100 4 枚の 128K では 1 枚あたりのピークが 73.67 GiB でした。

H100 4 枚の 32K でスワップを 12 ブロックに減らすと、835 から 918 トークン/秒に向上し、ピークは 25.85 から 68.57 GiB に増えました。39 ブロックでチェックポイント間隔 7、セグメントのストライド 8 では 42.47 GiB で 829 トークン/秒、間隔 2、ストライド 4 ではメモリ不足でした。余った VRAM はまず重みの常駐に使ってください。

H200 4 枚で 32K、39 ブロックのスワップでは融合スキャンだけで 1,000 から 2,887 トークン/秒に向上しました。全重みを GPU に置くと、クエリの負荷分散前でも 5,546 トークン/秒に達しました。H200 1 枚では 32K でもオフロードが必要でした。

</details>

<details markdown="1">
<summary>Gated DeltaNet が再帰状態を FP32 に保つ理由</summary>

H100 1 枚、32K、39 ブロックのスワップで、融合スキャンにより学習速度は 370 から 1,334 トークン/秒に向上しました。表は値ヘッド 8 個の Gated DeltaNet 演算 1 回の順伝播と逆伝播の合計です。eager の出力と 5 つの入力勾配はすべて Transformers とビット単位で一致しました。

| 長さ | Transformers（ミリ秒） | 融合後（ミリ秒） | 高速化 |
| --- | ---: | ---: | ---: |
| 8K | 96.33 | 5.25 | 18.4× |
| 32K | 658.16 | 19.04 | 34.6× |
| 64K | 2,193.11 | 37.28 | 58.8× |
| 128K | 7,946.59 | 73.56 | 108.0× |

32K の入力では、融合スキャンにより再帰計算のグラフが 8,269 ノードから 79 ノードに縮小しました。Inductor の C++ ラッパーでは 128K の演算単体で 49.66 ミリ秒でした。

カーネルは BF16 の行列積と FP32 の状態を使います。32K での実際の第 1 層の活性値と固定した上流勾配を使い、64 トークンごとに状態を丸める処理をシミュレートしました。表は FP32 に対する相対 L2 誤差で、最後の列は 5 つの入力勾配のうち最大の誤差です。

| 状態 | 出力誤差 | 勾配の最大誤差 |
| --- | ---: | ---: |
| FP32 | 0% | 0% |
| BF16、最近接丸め | 3.99% | 5.39% |
| BF16、確率的丸め | 0.81% | 4.99% |
| BF16、Kahan 補償 | 0.21% | 1.28% |
| INT8、列単位 | 8.55% | 30.40% |

学習時の状態は常に FP32 です。重みだけを INT8 に量子化しても状態の精度は変わりません。

</details>

<details markdown="1">
<summary>標準の SDPA を使った長いコンテキストの測定を再現する</summary>

測定には `Qwen/Qwen4-35B-A3B`、BF16 演算、ランクと alpha がともに 8 の LoRA、AdamW、PyTorch 標準の SDPA を使いました。各レプリカのバッチは 1、勾配累積は 1 ステップで、特記がなければ全層で活性値チェックポイントを使用しました。短い文章を繰り返して入力長を揃え、32K はプロンプトを含む 32,768 トークンとしました。

**長いコンテキストの測定環境** · H100 80 GB · H200 141 GB · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · PEFT 0.22.0

長いコンテキストの例では `attention_mechanism` を `diffusers` にして標準の SDPA に揃えました。CP では `kohaku-fa-auto` も標準の SDPA を選択します。第 9 節の 8K トレーナー比較では CuTe の自動選択を使います。

初回を除き、計測したステップの合計入力トークン数を合計所要時間で割ります。複数の CP ランクにまたがる系列は 1 回だけ数えます。初回の後に 2～3 ステップを計測し、1～2 秒ごとにメモリ使用量を取得したため、瞬間的なピークはさらに高い場合があります。読み込み、保存、評価は除外しました。テキストによりエキスパートの選択が変わるため、実データでも測定してください。

</details>

<a id="8-qwen4"></a>

## 9. Qwen4 の学習手段を比較する

H100 80 GB 1 枚、全 40 層、BF16 LoRA ランク 16、バッチ 1、入力 8,192 トークン、融合 AdamW、凍結した n-gram 表は CPU に配置しました。両者で同じトークン列を使用しました。2 回のウォームアップ後の 7 ステップのスループット中央値と、ウォームアップを含む PyTorch の最大割り当て量です。 (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| トレーナー | Qwen4 の機能 | 入力トークン/秒 | 最大割り当て |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA、LoKr、INT8、評価指標、応答のライブ表示 | 8,056 | 77.73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | 最適化した LoRA カーネル、別途 4 ビット学習用モデルを提供 | 8,109 | 72.98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | SFT と [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) 用 Python トレーナー | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | テキストと視覚の QLoRA 用 YAML レシピ | — | — |

SimpleTuner はリージョナルコンパイルと CuTe 自動選択、Unsloth 2026.12.11 は再計算を使いました。この短い試験では Unsloth が約 0.7% 速く、メモリは 4.75 GiB 少なくなりました。速度には読み込み、データ準備、コンパイルのウォームアップ、保存、評価を含みません。横線は同条件の測定がないことを示します。収束や全所要時間の予測には使えません。

<a id="9"></a>

## 10. トラブルシューティング

| 症状 | 確認事項 |
| --- | --- |
| コンテキスト上限を超える | 報告された行を確認し、上限を上げる前に文章を短くするかフレーム数を減らします。 |
| 教師トークンがない | 空でない回答が質問の後にあり、発話順が正しいか確認します。 |
| 起動時にメモリ不足 | まず重みの配置を確認します。コンテキストの短縮は読み込み後の活性値メモリに効きます。 |
| アダプターを読み込めない | PEFT ファイル 2 個、ベースの版、アダプター形式を確認します。LoKr は別のローダーを使います。 |

[DATALOADER](../DATALOADER.ja.md) · [OPTIONS](../OPTIONS.ja.md) · [API](../api/TUTORIAL.ja.md)
