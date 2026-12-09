# Ideogram 4.6 Dev クイックスタート

`model_family=ideogram` の既定のチェックポイントは Ideogram 4.6 Dev です。BF16 版（`model_flavour=4.6`）はテキストからの画像生成と、任意の参照画像を使った学習に対応します。使用する Hugging Face リポジトリへのアクセスを承認してください。

## 学習の開始

[インストールガイド](../INSTALL.ja.md)に従って SimpleTuner を導入します。チェックアウトから BF16 の初期設定と共有データローダーをコピーして学習を開始します。この例は Domokun のデモデータセットを使用し、検証も有効にします。

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

## チェックポイントとサンプル設定

| バリアント | 公開の重み | 同梱の LoRA プリセット |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | BF16 の設定をコピーしてバリアントを変更 |

公開された精度で重みを読み込むには `base_model_precision=no_change`、学習には `mixed_precision=bf16` を使います。BF16 の transformer は重みだけで約 18 GiB あり、活性化、アシスタント、テキストエンコード、検証には別途メモリが必要です。まずバッチサイズ 1 と勾配チェックポイントから試してください。VRAM 別の設定は目安であり、4.6 で測定した最小値ではありません。CUDA でメモリを節約するならネイティブ FP8 または NF4 を使えます。NF4 には CUDA と bitsandbytes が必要です。Apple Silicon では BF16 を使ってください。MPS では FP8 を読み込む際に逆量子化するため、モデルのメモリは減りません。

## LoRA と検証

同梱の設定は標準 PEFT LoRA を使い、`lora_format=comfyui` で ComfyUI の結合済みキーに書き出します。対象には結合済み QKV、attention 出力、FFN の射影が含まれます。どの 4.6 バリアントでも、標準 LoRA 学習時は既定で [Ostris Ideogram 4.6](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) を読み込み、凍結します。ダウンロードと読み込みを省くには `disable_assistant_lora=true`、別のアダプターを使うには `assistant_lora_path` を設定します。検証時は既定で無効です。

サンプルを生成するには `ideogram_validation=true` にし、`validation_num_inference_steps=12` から試してください。Ideogram 4.6 は CFG、ネガティブプロンプト、独立した無条件 transformer を使用しません。4.0 のプロンプト拡張器は無効のままにしてください。

## キャプション、参照画像、キャッシュ

テキストから画像を生成する学習には、自分のキャプションを使うか、[付属のデータローダー](https://github.com/bghira/SimpleTuner/blob/main/simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json)を編集します。`ideogram_auto_json=true` では平文が Ideogram の JSON スキーマに変換されます。構造化キャプションには `high_level_description`、`style_description`、背景と要素を持つ `compositional_deconstruction` を指定できます。参照データセットなしでも学習できます。

編集を学習するには `conditioning_data` で 1 つ以上の条件データセットをターゲットに紐付け、ファイル名でペアにします。クロップを揃える場合は `reference_strict`、縦横比が異なる場合は `reference_loose` を使います。前処理後の参照画像は幅と高さを 32 ピクセルの倍数にします。ターゲットのキャプションに編集指示を書きます。`instruction_caption` を含む JSON もそのまま保持されます。`validation_using_datasets=true` でペアの参照画像を検証するか、プロンプトライブラリで参照画像を指定します。[データローダーガイド](../DATALOADER.ja.md)を参照してください。

4.0 から移行する際は新しいキャッシュと出力ディレクトリを使います。4.6 の VAE 潜在表現は正規化が異なります。テキストキャッシュは Qwen の 13 層の特徴を射影せずパディングなしで保存し、512 トークンでシリアライズ前に約 104 MiB を使います。同梱の設定では `cache/vae/ideogram46` と `cache/text/ideogram46` を使います。4.0 のチェックポイントやアダプターから再開せず、新しい学習を開始してください。

## Ideogram 4.0

旧 Ideogram 4.0 を使うには `model_flavour=fp8` または `model_flavour=nf4` を選択します。公式 4.0 リポジトリを直接指定した場合も、バリアント未指定なら旧版が選択されます。カスタム 4.0 チェックポイントの場合はバリアントを明示してください。4.0 はテキストからの画像生成専用で、射影済みテキストキャッシュを利用でき、4.6 のアシスタントは読み込みません。CFG、`ideogram_load_unconditional_transformer`、プロンプト拡張器は 4.0 専用です。
