# Kandinsky 6 Video クイックスタート

Kandinsky 6 Pro には `kandinsky6_video` を使用します。これは Kandinsky 5 Video とは別のモデルファミリーです。以下の例では、Kandinsky Lab の [Kandinsky 6.0 Pro Distill 5s INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-INT8-ConvRot) チェックポイントを使って PEFT LoRA を学習します。

フレーバーは `pro-distill-5s-int8-convrot` を選び、`model_type: lora`、`lora_type: standard`、`mixed_precision: bf16`、`base_model_precision: no_change` を指定してください。SDNQ は SimpleTuner の依存関係としてインストールされます。ローダーは公開された INT8 テンソルと行ごとのスケールを直接読み込み、BF16 の Transformer の取得や再量子化は行いません。INT8 Transformer だけで約 35 GB のディスク容量が必要です。テキストエンコーダー、VAE、学習時のメモリは別途必要です。

[サンプル設定](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/kandinsky6_video/pro-distill-5s-int8-convrot/default/peft-lora) はバッチサイズ 1、勾配チェックポイント、キャプション付き動画データセットを使用します。自分の素材に合わせてデータバックエンドを変更してください。縦横は 16 の倍数、フレーム数は `4n+1` にし、このモデル用に潜在表現とテキストのキャッシュを新規作成します。短い動画でメモリ使用量と検証結果を確認してから進めてください。

学習損失は各 PiFlow 区間の始点の速度を教師信号とします。検証ではチェックポイントの PiFlow スケジューラでポリシーグリッド全体を積分し、ガイダンスは `1.0` を使います。まずレシピの 10 ステップで試し、長時間の学習前にベースラインと比較してください。これは教師あり LoRA 微調整で、元の蒸留手順の再現ではありません。

## フレーバーの選択

| フレーバー | 学習 | 検証 |
| --- | --- | --- |
| `pro-distill-5s-int8-convrot`（既定） | 標準の PEFT LoRA | PiFlow、ガイダンス 1.0 |
| `pro-distill-5s` | 標準の PEFT LoRA または全パラメータの微調整 | PiFlow、ガイダンス 1.0 |
| `pro-5s-int8-convrot` | 標準の PEFT LoRA | classifier-free guidance 対応のフローマッチング |
| `pro-5s` | 標準の PEFT LoRA または全パラメータの微調整 | classifier-free guidance 対応のフローマッチング |

非蒸留の Pro フレーバーでは、検証時のガイダンスが 1 を超えると正と負のプロンプトを別々に処理します。元の PiFlow レシピとは別に、動画学習で AnyFlow と TwinFlow にも対応します。蒸留の検証には対応するサンプラーを使用してください。

## 条件付けと学習オプション

- **画像から動画。** 動画データセットに `video.is_i2v: true` を設定すると最初のフレームが自動抽出されます。最初と最後の両フレームで条件付けするには、`reference_strict` のデータセットをその順に 2 つリンクし、拡張子を除いたファイル名を動画と一致させます。データセットによる検証では対応する参照画像を使用します。参照がない場合はテキストのみで生成します。
- **音声と動画。** 動画の音声も学習するには、動画データセットに `audio.auto_split: true` を設定します。Kandinsky 6 は 44.1 kHz のモノラル音声を使用します。検証では生成した音声を動画に多重化します。対応する音声がなければ動画レシピは変わらず、検証は無音です。これは音声と動画の同時生成であり、音声による動画の条件付けではありません。元の動画と音声は一緒に学習クリップの長さに切りそろえ、設定したフレームレートに合わせてください。
- **正則化とメモリ。** TREAD、LayerSync、CREPA、XM のノイズ候補選択、DiffusionBlocks、勾配チェックポイントの設定、Musubi ブロックスワップを使用できます。対応する固定 PEFT LoRA を学習中に追加するには `assistant_lora_path` を指定してください。アシスタント LoRA は同梱していません。
- **活性値のオフロード.** `gradient_checkpointing_offload_attention: true` を指定すると、CUDA に保存されたアテンションのテンソルを CPU に移します。`gradient_checkpointing: true` と合わせて `torch-ffn` を指定するとフィードフォワード層のみを再計算し、`unsloth-ffn` ではそのチェックポイントの入力もオフロードします。`unsloth` はブロック全体をチェックポイント化して入力をオフロードします。Unsloth の両バックエンドには CUDA が必要です。
- **Self-Flow。** `crepa_feature_source: self_flow`、`use_ema: true`、`crepa_teacher_block_index` を指定して CREPA を有効にします。動画のノイズ時刻はパッチ単位、対応する音声の時刻はクリップ単位です。
- **内部ガイダンスとスライダー。** `internal_guidance_enabled` を有効にし、`validation_internal_guidance_scale` で検証時の動画をガイドします。スライダー LoRA では `slider_lora_target: true` を設定し、データセットごとに符号付きの `slider_strength` を指定します。固定したアシスタント LoRA の強度は変化しません。
- **MixFlow とスケジュールサンプリング。** 音声と動画で共通のノイズ補間を使うには `mixflow_enabled`、学生モデルの短いロールアウトで学習するには `scheduled_sampling_max_step_offset` を設定します。Pro Distill のロールアウトは始点の速度を使い、検証は PiFlow のグリッドを使います。
- **組み合わせ。** MixFlow とスケジュールサンプリングは互いに併用できず、CREPA Self-Flow とも併用できません。AnyFlow または TwinFlow を TREAD や対応する音声と組み合わせることはできません。INT8 ConvRot は LoRA 専用で、LyCORIS とテキストエンコーダーの微調整には対応していません。
