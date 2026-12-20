# Qwen4 に場面の続きを書かせる

賭け事が好きな男が自分の時計を預けた質屋を相続したら、どうするでしょうか。英語の小説で LoRA を学習し、同じ書き出しで [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) の学習前後の文章を比べます。微調整から除いた作家の文章をどれだけ予測できるかも測ります。

回答を学ぶ**教師あり微調整**と、生テキストを学ぶ**継続事前学習**はどちらも次のトークンを予測します。SimpleTuner はベースを凍結し、PEFT LoRA または LyCORIS LoKr のアダプターを更新します。全重みの学習やゼロからの事前学習には対応していません。

## 1. メモリの見積もりとインストール

[モデル](https://huggingface.co/blog/qwen4)本体は約 350 億パラメータで、ほかに 205 億の n-gram テーブルがあります。指定版のダウンロード用にディスク約 106 GiB と、キャッシュやチェックポイント用の空きを確保してください。この例では H100 80 GB 1 枚と BF16 を使い、固定したテーブルをホスト RAM に置いてデコーダーの 1 ブロックを入れ替えます。読み込み時はホスト RAM に余裕を持たせてください。ほかの構成は第 7 節を参照してください。

[データ準備スクリプト](https://github.com/bghira/SimpleTuner/pull/3989)を含む版を使います。レビュー中は下の `cd SimpleTuner` の直後に `git fetch origin pull/3989/head` と `git switch --detach FETCH_HEAD` を実行します。以下は CUDA 13.2 対応ドライバーを使う Linux 向けです。他の環境は[インストール](../INSTALL.ja.md)を参照してください。以降はリポジトリのルートで実行します。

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
