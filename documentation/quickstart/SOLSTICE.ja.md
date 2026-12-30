# Solstice クイックスタート

[Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) は、透過付きの 32x32 ドット絵スプライトを描く 6200 万パラメータのフロー transformer です。VAE を使わずに RGBA ピクセルを直接扱い、T5Gemma 2B テキストエンコーダでプロンプトを読み取ります。SimpleTuner では標準の LoRA を学習できます。

## 要件

- 利用承認が必要な [`google/t5gemma-2b-2b-ul2`](https://huggingface.co/google/t5gemma-2b-2b-ul2) リポジトリへのアクセス。規約に同意してから `hf auth login` を実行してください。
- キャプションのキャッシュ中は、テキストエンコーダに約 5 GB の VRAM が必要です。学習の前にアンロードされます。

## 学習の開始

この例では、公開スプライトデータセットで金色のスタイルを学習します。

```bash
simpletuner train example=solstice/62m/default/peft-lora
```

## 独自のデータセット

32x32 の画像を使ってください。透明な背景は残してください。アルファが半分を超えるピクセルは不透明として扱われます。大きな画像はリサイズされてドット絵がぼやけるため、スプライト向けの方法で事前に縮小してください。トリガーワードを使う場合は、各キャプションの先頭に置きます。

```json
[
  {
    "id": "my-sprites",
    "type": "local",
    "instance_data_dir": "/datasets/my-sprites",
    "caption_strategy": "textfile",
    "crop": false,
    "resolution": 32,
    "resolution_type": "pixel",
    "minimum_image_size": 32
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/solstice"
  }
]
```

モデルの学習時と同じ接頭辞 `pixel art, 32px, ` が、キャプションと検証プロンプトに自動で付きます。自分で追加しないでください。テキストは 64 トークンで切り詰められます。

## 動作

- LoRA は transformer ブロックのすべてのアテンション層とフィードフォワード層を対象にします。対象を減らすには `peft_lora_target_modules` を設定します。
- ベースモデルの学習と同じく、各バッチの半分でセルフコンディショニングを使い、損失は透明な背景よりもスプライトの輪郭を重視します。
- モデルが小さく不要なため、勾配チェックポイントは無効です。
- 検証には Heun 法を使います。30 ステップ、ガイダンス 4 がベースモデルの基準設定と一致します。`disable_benchmark` を `true` に設定してください。ベースモデルとの比較画像のラベルが、この小さな画像を覆ってしまうためです。
- 学習には T5Gemma テキストエンコーダのみを使います。より小さい [Solstice Prism](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) テキストエンコーダでは、固有名を持つキャラクターや一部のスタイルの LoRA の効果が弱くなったり、失われたりすることがあります。Solstice リポジトリの学習スクリプトは、これを避けるために複数のエンコーダを混ぜて学習します。

## 出力

`pytorch_lora_weights.safetensors` は Solstice 独自の LoRA 形式です。`<module>.A` と `<module>.B` のテンソルを持ち、rank と alpha はメタデータに入ります。Solstice リポジトリのスクリプトと `init_lora` で使えます。
