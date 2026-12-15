# Stable Cascade Stage C クイックスタート

このガイドでは、**Stable Cascade Stage C prior** を SimpleTuner で微調整するための設定を説明します。Stage C は Stage B/C デコーダスタックへ渡す text-to-image prior を学習するため、ここでの学習品質が下流のデコーダ出力に直接影響します。ここでは LoRA トレーニングに焦点を当てますが、十分な VRAM がある場合はフルチューニングでも同じ手順が使えます。

> **注意:** Stage C は 1B+ パラメータの CLIP-G/14 テキストエンコーダと EfficientNet ベースのオートエンコーダを使用します。torchvision が必要で、テキスト埋め込みキャッシュは SDXL のプロンプトより 5〜6 倍大きくなると想定してください。

## ハードウェア要件

- **LoRA トレーニング:** 20〜24 GB VRAM（RTX 3090/4090、A6000 など）
- **フルモデル トレーニング:** 48 GB+ VRAM 推奨（A6000、A100、H100）。DeepSpeed/FSDP2 のオフロードで要件は下げられますが複雑になります。
- **システム RAM:** 32 GB 推奨。CLIP-G テキストエンコーダとキャッシュ処理が詰まらないようにします。
- **ディスク:** プロンプトキャッシュ用に最低 ~50 GB を確保。Stage C の CLIP-G 埋め込みは 1 本あたり ~4–6 MB 程度です。

## 前提条件

1. Python 3.13（プロジェクトの `.venv` と一致）。
2. GPU アクセラレーションを使うには、[インストールガイド](../INSTALL.ja.md)からハードウェアに合うパッケージを選択します。Stage C は主に CUDA で検証されています。
3. `torchvision`（Stable Cascade オートエンコーダに必須）と `accelerate`（トレーニング起動用）。

Python バージョンを確認:

```bash
python --version
```

不足パッケージのインストール（Ubuntu 例）:

```bash
sudo apt update && sudo apt install -y python3.13 python3.13-venv
```

## インストール

標準の SimpleTuner インストール（pip もしくはソース）に従ってください。一般的な CUDA ワークステーションの例:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132

# CUDA 13 / Blackwell users (NVIDIA B-series GPUs)
pip install 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
```

コントリビューターやリポジトリ直編集の場合は、ソースからインストールし `pip install -e .[cuda,dev] --extra-index-url https://download.pytorch.org/whl/cu132` を実行します。

## 環境設定

### 1. ベース設定のコピー

```bash
cp config/config.json.example config/config.json
```

以下のキーを設定します（Stage C に適したベースライン値）:

| キー | 推奨値 | 備考 |
| --- | -------------- | ----- |
| `model_family` | `"stable_cascade"` | Stage C コンポーネントを読み込むため必須 |
| `model_flavour` | `"stage-c"`（または `"stage-c-lite"`） | Lite は ~18 GB VRAM 程度向けにパラメータを削減 |
| `model_type` | `"lora"` | フルチューニングは可能だが大幅にメモリが必要 |
| `mixed_precision` | `"no"` | `i_know_what_i_am_doing=true` を設定しない限り Stage C は混合精度を拒否します。fp32 が安全 |
| `gradient_checkpointing` | `true` | VRAM を 3〜4 GB 節約 |
| `vae_batch_size` | `1` | Stage C のオートエンコーダは重いので小さく |
| `validation_resolution` | `"1024x1024"` | 下流デコーダの期待値に合わせる |

#### `config/config.json` の例

<details>
<summary>設定例を表示</summary>

```json
{
  "base_model_precision": "no_change",
  "checkpoint_step_interval": 100,
  "data_backend_config": "config/stable_cascade/multidatabackend.json",
  "gradient_accumulation_steps": 2,
  "gradient_checkpointing": true,
  "hub_model_id": "stable-cascade-stage-c-lora",
  "learning_rate": 1e-4,
  "lora_alpha": 16,
  "lora_rank": 16,
  "lora_type": "standard",
  "lr_scheduler": "cosine",
  "max_train_steps": 30000,
  "num_train_epochs": 0,
  "mixed_precision": "no",
  "model_family": "stable_cascade",
  "model_flavour": "stage-c",
  "model_type": "lora",
  "optimizer": "torch-adamw",
  "output_dir": "output/stable_cascade_stage_c",
  "report_to": "wandb",
  "seed": 42,
  "train_batch_size": 4,
  "use_ema": true,
  "vae_batch_size": 1,
  "validation_guidance": 3.5,
  "validation_negative_prompt": "ugly, blurry, low-res",
  "validation_num_inference_steps": 30,
  "validation_prompt": "a cinematic photo of a shiba inu astronaut",
  "validation_resolution": "1024x1024"
}
```
</details>

重要ポイント:

- `model_flavour` は `stage-c` と `stage-c-lite` を受け付けます。VRAM が厳しい場合や蒸留 prior を使いたい場合は lite を選択してください。
- `mixed_precision` は `"no"` のままにしてください。上書きするなら `i_know_what_i_am_doing=true` を設定し、NaN への備えが必要です。

### 2. データバックエンドの設定

`config/stable_cascade/multidatabackend.json` を作成します:

<details>
<summary>設定例を表示</summary>

```json
[
  {
    "id": "primary",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/stable-cascade",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop_aspect": "closest",
    "crop_aspect_buckets": [0.78, 1.0, 1.29],
    "crop": true,
    "crop_style": "random",
    "minimum_image_size": 768,
    "maximum_image_size": 1536,
    "target_downsample_size": 1024,
    "caption_strategy": "filename",
    "prepend_instance_prompt": false,
    "repeats": 1
  },
  {
    "id": "stable-cascade-text-cache",
    "type": "local",
    "dataset_type": "text_embeds",
    "cache_dir": "/data/cache/stable-cascade/text",
    "default": true
  }
]
```
</details>

> caption_strategy のオプションと要件については [DATALOADER.md](../DATALOADER.md#caption_strategy) を参照してください。

`pixel_area` は 1024×1024 画像と同程度の面積を目標にします。`crop_aspect: "closest"` と 3 つのアスペクト比により、その面積に近い正方形、縦長、横長の切り抜きが可能です。

ヒント:

- 専用のテキスト埋め込みキャッシュは必須です。無いと毎回 30〜60 分 CLIP-G で再埋め込みすることになります。

### 3. プロンプトライブラリ（任意）

`config/stable_cascade/prompt_library.json` を作成します:

<details>
<summary>設定例を表示</summary>

```json
{
  "portrait": "a cinematic portrait photograph lit by studio strobes",
  "landscape": "a sweeping ultra wide landscape with volumetric lighting",
  "product": "a product render on a seamless background, dramatic reflections",
  "stylized": "digital illustration in the style of a retro sci-fi book cover"
}
```
</details>

`"user_prompt_library": "config/stable_cascade/prompt_library.json"` を設定に追加してください。

## トレーニング

1. 環境を有効化し、未設定なら Accelerate の設定を行います:

```bash
source .venv/bin/activate
accelerate config
```

2. トレーニング開始:

```bash
simpletuner train
```

最初のエポックでは以下を監視してください:

- **テキストキャッシュのスループット** – Stage C はキャッシュ進捗をログに出します。ハイエンド GPU で ~8–12 プロンプト/秒が目安です。
- **VRAM 使用率** – 検証時の OOM を避けるため <95% を目指します。
- **検証出力** – 結合パイプラインは `output/<run>/validation/` にフル解像度 PNG を出力します。

## 検証・推論の注意

Stage C の prior は画像埋め込みを生成します。SimpleTuner 5.2.0 は検証時にその埋め込みを Stable Cascade の既定デコーダーに渡します。prior は 20 ステップで、デコーダーのステップ数は `validation_num_inference_steps` で指定します。両ステージのガイダンス値には `validation_guidance` を使用します。このリリースのトレーナー設定では、ステージごとのガイダンスやカスタムデコーダーの重みは指定できません。

プレビューを速くするには `validation_num_inference_steps` を 30 から 20 に下げます。

## 高度な実験的機能

<details>
<summary>高度な実験的詳細を表示</summary>


SimpleTuner には、トレーニングの安定性とパフォーマンスを大幅に向上させる実験的機能が含まれています。

*   **[Scheduled Sampling (Rollout)](../experimental/SCHEDULED_SAMPLING.md):** トレーニング中にモデルが自身の入力を生成することで露出バイアスを減らし、出力品質を向上させます。
*   **[Diff2Flow](../experimental/DIFF2FLOW.md):** Flow Matching 目的で Stable Cascade をトレーニングできます。

> ⚠️ これらの機能はトレーニングの計算オーバーヘッドを増加させます。

</details>

## トラブルシューティング

| 症状 | 対処 |
| --- | --- |
| "Stable Cascade Stage C requires --mixed_precision=no" | `"mixed_precision": "no"` を設定するか `"i_know_what_i_am_doing": true` を追加（非推奨） |
| テキスト埋め込みキャッシュに数時間かかる | SSD/NVMe をキャッシュ先に使い、ネットワークマウントは避ける。`simpletuner-text-cache` CLI で事前計算も検討 |
| オートエンコーダの import エラー | Stage C の EfficientNet オートエンコーダーには torchvision が必要です。[インストールガイド](../INSTALL.ja.md)に従って、互換性のある PyTorch と torchvision の組み合わせをインストールします。 |

## 次のステップ

- `lora_rank`（8〜32）や `learning_rate`（5e-5〜2e-4）を題材の複雑さに応じて調整。
- prior 学習後に Stage B へ ControlNet/conditioning アダプタを付与。
- 試行を速くしたい場合は `stage-c-lite` フレーバーをトレーニングします。

Happy tuning!
