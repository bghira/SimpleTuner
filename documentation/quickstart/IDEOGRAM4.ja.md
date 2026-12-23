# Ideogram 4.6 Dev クイックスタート

`model_family=ideogram` の既定は Ideogram 4.6 Dev です。モデルが読み込めることを確認するには、付属のテキストから画像を生成する LoRA から始めてください。編集を学習させる場合は、画像ペアの手順に進んでください。同じチェックポイントを使いますが、キャプションと検証入力は異なります。

## 1. チェックポイントを選ぶ

| フレーバー | 公開ウェイト | 付属 LoRA プリセット |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`、`48g`、`80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`、`32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | スターターをコピーしてフレーバーを変更 |

デバイスに合った手順で SimpleTuner をインストールしてください。Hugging Face で使うフレーバーへのアクセス条件に同意し、ウェイトを取得するマシンで `hf auth login` を実行します。[インストールガイド](../INSTALL.ja.md)

- 公開ウェイトを使うには `base_model_precision=no_change`、学習時は `mixed_precision=bf16` にします。FP8 や NF4 を別の量子化ツールで再量子化する必要はありません。
- BF16 の Transformer ウェイトだけで約 18 GiB を使います。活性値、テキストエンコーダー、VAE、補助アダプター、検証には別途メモリが必要です。まずバッチサイズ 1 と勾配チェックポイントを使ってください。プリセットの VRAM 区分は目安であり、実測した最低要件ではありません。
- CUDA でメモリが足りなければ、ネイティブ FP8、次に NF4 を試します。SimpleTuner の NF4 ローダーには CUDA と bitsandbytes が必要です。Apple Silicon では BF16 から始めてください。MPS では FP8 がロード時に逆量子化されるため、CUDA と同じ節約効果はありません。
- 参照画像が増えるほどシーケンスが長くなります。最初は編集あたり参照 1 枚、1024 スケールで試し、VAE とテキストキャッシュ用のディスク容量も確保します。

## 2. 動作する LoRA 設定から始める

**WebUI。** `simpletuner server` を実行して `http://localhost:8001` を開き、Ideogram 4.6 の PEFT LoRA サンプルから環境を作ります。デバイスに合ったフレーバーを選んでください。編集を学習させるときは、同じ環境でデモデータを置き換え、検証を設定します。

**コマンドライン。** チェックアウトから BF16 スターターと共有データローダーをコピーします。デモでは Domokun を学習し、検証画像も生成します。

ほかのプリセットは `simpletuner examples list` で探せます。すでに `config/config.json` がある場合は、コピーする前に保存してください。

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

サンプルは `model_type=lora`、`lora_type=standard`、ランク 32、`lora_format=comfyui` を使います。この形式は ComfyUI が期待する結合済みキーで書き出し、4.6 の全フレーバーに対応します。標準 PEFT LoRA 学習では [Ostris の凍結済み補助アダプター](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) が既定で読み込まれ、検証では無効になります。読み込まない場合は `disable_assistant_lora=true`、別のアダプターには `assistant_lora_path` を指定します。

**テキストから画像を生成する学習**では、データローダーを自分の画像フォルダーに向け、完成画像を説明するキャプションを書きます。`ideogram_auto_json=true` はプレーンテキストを生成用の形式に変換します。`validation_using_datasets` はオフにし、学習したい被写体やスタイルを確認する検証プロンプトを用意します。

## 3. 編集データセットを用意する

編集の 1 ペアには、モデルが見る**元画像**、生成するべき**編集後の画像**、変更内容を伝える**指示**が必要です。この例では元の商品写真を `before` に、ラベルを直した結果を `after` に置きます。指示は元画像に対するものですが、テキストファイルは `after` の結果画像の隣に置きます。

SimpleTuner は元画像を条件付け用の参照としてエンコードし、別の出力で編集後のターゲットを予測するよう学習します。元画像からノイズ除去を始めたり、編集箇所の外側のピクセルを固定したりするわけではありません。

```text
label-edits/
├── train/
│   ├── after/
│   │   ├── bottle-001.png
│   │   ├── bottle-001.txt
│   │   ├── bottle-002.png
│   │   └── bottle-002.txt
│   └── before/
│       ├── bottle-001.png
│       └── bottle-002.png
└── validation/
    ├── after/
    │   ├── bottle-051.png
    │   └── bottle-051.txt
    └── before/
        └── bottle-051.png
```

ファイル名と拡張子だけでなく、相対パスも一致させます。`after/bottle-001.png` に対応するのは `before/bottle-001.png` であり、`before/bottle-001.jpg` ではありません。サブフォルダーも同じ構成にします。未見の商品に編集を適用できるか確かめるには、検証用の商品を学習から外してください。

### 厳密な参照と独立した参照を使い分ける

| モード | SimpleTuner の処理 | 向いている用途 |
| --- | --- | --- |
| `reference_strict` | ターゲットのクロップとアスペクトバケットの情報を参照画像にも使う | 位置の揃ったレタッチ、色替え、ラベル修正、復元 |
| `reference_loose` | ターゲットのクロップとは独立に参照画像を処理する | 構図が異なる被写体、商品、スタイルの参照 |

厳密モードは、**もともと位置の揃った**ペアを揃えたままにします。撮影角度の違う 2 枚を位置合わせする機能ではありません。初回は寸法と構図を一致させ、クロップで編集箇所が見切れないことを確認します。以下の 1024 正方形の例なら寸法を揃えやすく、他のバケットでは**前処理後**の参照画像の各辺が 32 の倍数である必要があります。[条件付けデータセットの項目](../DATALOADER.ja.md#conditioning_type)

### データローダーで編集前と編集後をつなぐ

スターターの LoRA 設定を残し、次の設定を `config/config.json` に追加または上書きします。検証の指示は検証用データから取得するので、Domokun の `validation_prompt` は削除します。

```json
{
  "data_backend_config": "config/multidatabackend.json",
  "output_dir": "output/ideogram46-label-edits",
  "ideogram_validation": true,
  "validation_using_datasets": true,
  "eval_dataset_id": "validation-edits",
  "num_eval_images": 4,
  "validation_resolution": "1024x1024",
  "validation_num_inference_steps": 12,
  "validation_seed": 42
}
```

次のブロックを `config/multidatabackend.json` に保存し、`/datasets/label-edits` をデータの絶対パスに置き換えます。**ターゲット**の `conditioning_data` は参照データセットの ID です。**参照側**の `source_dataset_id` はターゲットを指し、同じ分割からクロップとキャプションを取得できるようにします。参照側の `caption_strategy` は `null` のままにすると編集用キャプションが使われます。

<details>
<summary>検証用データを分けたデータローダーの全設定</summary>

```json
[
  {
    "id": "train-edits",
    "type": "local",
    "instance_data_dir": "/datasets/label-edits/train/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/after",
    "conditioning_data": [
      "train-references"
    ]
  },
  {
    "id": "train-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "train-edits",
    "instance_data_dir": "/datasets/label-edits/train/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/before"
  },
  {
    "id": "validation-edits",
    "type": "local",
    "dataset_type": "eval",
    "instance_data_dir": "/datasets/label-edits/validation/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/after",
    "conditioning_data": [
      "validation-references"
    ]
  },
  {
    "id": "validation-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "validation-edits",
    "instance_data_dir": "/datasets/label-edits/validation/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/before"
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/ideogram46/label-edits"
  }
]
```

</details>

`eval` データセットは学習に使われません。Kontext とは異なり、ペアを使って検証するには `validation_using_datasets` をオンにします。`eval_dataset_id` には参照側ではなく検証用の**ターゲット** ID を指定します。接続だけを確認するなら一時的に `train-edits` を指定できますが、それでは汎化性能は測れません。

### 編集の指示を書く

`after/bottle-001.txt` に指示を 1 行で書きます。たとえば「最下行の『250 ml』を『330 ml』に変更する。フォント、行の位置、ラベルの絵柄、ボトルは変えない」と指示します。構造化するなら、変更する項目と残す項目を分けた JSON の `instruction_caption` を 1 行で保存します。4.6 は編集用キャプションをそのまま使います。[公式の編集キャプション形式](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#instruction-caption-schema)

- **精密な編集。** 指示した変更と、影などその自然な影響だけが異なるペアを使います。片方だけをクロップしたり、露出を調整したり、再圧縮したりしないでください。
- **複数の参照。** `conditioning_data` に ID を追加し、全画像が同時に必要なら `conditioning_multidataset_sampling=combined` を使います。編集元を先頭に置き、全フォルダーに対応画像を入れ、指示では番号で参照画像を指定します。構図が違う補助参照は `reference_loose` にし、combined モードの指示はターゲットに置きます。
- **復元。** 鮮明な元画像しかないなら、事前に作った参照をリンクする**代わりに**、この設定を学習ターゲットに追加します。SimpleTuner が起動時にぼかした参照を作って保存し、鮮明な元画像がターゲットになります。「内容は変えずにぼけを除去する」などと指示し、検証には別のペアを用意します。[ほかの条件付けジェネレーター](../CONTROLNET.ja.md)

```json
{
  "conditioning": [
    {
      "type": "superresolution",
      "blur_type": "gaussian",
      "blur_radius": 3.0,
      "add_noise": false
    }
  ]
}
```

## 4. 学習を開始して検証結果を見る

```bash
simpletuner train
```

初回は学習ステップに入る前にメタデータ、VAE 潜在表現、テキスト埋め込みを準備します。編集前と編集後、および学習用と検証用でキャッシュを分けてください。4.0 のキャッシュを使い回したり、4.6 で 4.0 の学習を再開したりしないでください。潜在表現の正規化が異なります。

公式 4.6 モデルの `main` ブランチでは、キャッシュの書き込み前に独立したテキスト投影コンポーネント（[BF16](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-bf16) / [FP8](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-fp8) / [NF4](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-nf4)）を読み込みます。これにより、Transformer のシャードをダウンロードせずに Qwen の 13 層分の特徴量を投影できます。カスタムの 4.6 チェックポイントや他のリビジョンでは、それぞれの投影重みを使います。

投影によりトークンあたりの特徴量は 53,248 次元から 4,608 次元に減ります。BF16 で 512 トークンのキャプションを保存すると、投影後は約 4.5 MiB、投影前は約 104 MiB です。投影前の特徴量を保存するには `--text_embed_full_cache` を指定します。テキストエンコーダーを学習する場合や `llm_cond_norm` または `llm_cond_proj` に LoRA を適用する場合も、投影前の特徴量を保存します。

投影後のキャッシュキーには投影重みの取得元とリビジョンが含まれます。更新後の初回実行時に、4.6 の古い投影済みキャッシュを再作成します。

SimpleTuner での 4.6 のサンプリングは CFG を使いません。検証は 12 ステップから始め、ネガティブプロンプト、4.0 のプロンプト拡張、無条件 Transformer は使いません。同じ検証ペア、シード、解像度でチェックポイントを比較し、参照、正解のターゲット、生成結果を並べます。指示した部分が変わったか、残すはずの部分が変質していないかを別々に確認してください。

### 初回の学習後に調整すること

最初はランク 32 とスターターの学習率を維持し、学習を延ばす前に早い段階のチェックポイントを保存して確認します。編集が弱いときは、まずペアの位置合わせとキャプションを見直します。後半のチェックポイントで編集が強くなっても無関係な部分まで描き直すなら、ランクや学習時間を増やす前に、同じ検証用商品で早い段階の結果と比較してください。

### 推論時の Snapback

SimpleTuner の検証ではモデルの生の出力を表示します。公式実装や ComfyUI の編集ワークフローは **Snapback** も使えます。デコードした画像と最初の参照を比較し、ほとんど変わっていない領域に元のピクセルを戻します。局所編集の繰り返しには便利ですが、微妙な色替えや全体にかけた弱いスタイル変更を打ち消すことがあります。まず無効にしてベースモデルと LoRA を比較し、その後で実運用と同じ条件を試します。[Snapback の公式説明](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md#keeping-unedited-pixels-exact-snapback)

## 5. トラブルシューティング

| 症状 | 最初に確認すること |
| --- | --- |
| 参照がない、またはテキストだけで生成したようになる | 相対パス、拡張子、`conditioning_data`、`source_dataset_id`、検証設定を確認します。 |
| 被写体の位置や構図が変わる | 元のペアの位置と共有クロップを確認します。位置が合っているペアには厳密モードを使います。 |
| 最初のステップ前にメモリ不足 | `offload_during_startup=true` を試します。学習中に不足するなら参照数や解像度を下げるか量子化版を選びます。 |
| 細かい文字や小さな修正が消える | クロップ後と学習解像度で判別できるか確認し、Snapback を使わない出力と比較します。 |
| 検証が実行されない | `ideogram_validation=true`、正の `validation_steps` を設定し、ログで取得した編集検証ペア数を確認します。 |

## Ideogram 4.0

4.0 を使い続けるには `model_flavour=fp8` または `model_flavour=nf4` を指定します。フレーバー未指定でも公式 4.0 リポジトリを指定すれば対応する旧版が選ばれます。カスタムの 4.0 チェックポイントではフレーバーを明示してください。4.0 はテキストから画像への生成専用で、投影済みのテキストキャッシュを使えます。4.6 の補助アダプターは読み込まれず、旧プロンプト拡張と非対称 CFG は 4.0 専用です。
