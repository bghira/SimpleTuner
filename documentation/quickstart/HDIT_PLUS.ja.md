# HDiT+ クイックスタート

HDiT+ は、テキストからピクセル空間で画像を生成するオープンソースの研究実装です。Katherine Crowson、Stefan Andreas Baumann、Alex Birch、Tanishq Mathew Abraham、Daniel Z. Kaplan、Enrico Shippole の **Hourglass Diffusion Transformer** を基にしています。元の HDiT は近傍アテンションで細部を処理し、トークンを結合して低解像度でグローバルアテンションを行い、デコーダとスキップ接続で細部を復元します。元論文ではクラス条件付き ImageNet と無条件 FFHQ で実験しています。[HDiT 論文](https://proceedings.mlr.press/v235/crowson24a.html) · [元の実装](https://github.com/crowsonkb/k-diffusion)

研究規模の予算で、テキスト条件付きモデルをゼロから学習できる公開実装を目指しました。低解像度の試験後、主な学習を 256 px から 512 px に進め、H200 を 8 基ずつ搭載した 4 台に拡張しました。別の 8× L40S ホストでは画像編集を検証しました。砂時計型の構造、リージョナルコンパイル、Webshart のローカルキャッシュで計算と入出力の負荷を抑えます。[テキストから画像](https://huggingface.co/SimpleTuner/hdit-plus-512px) · [画像編集](https://huggingface.co/SimpleTuner/hdit-plus-512px-edit)

## モデルと学習

- **RGB フローマッチング。** ノイズを加えたパッチからクリーンな RGB を予測します。学習時はこの予測を速度に変換してフローマッチング損失を計算します。推論時は Skrample の Euler サンプラーが、シフトしたノイズスケジュール上でガイダンス適用後の RGB 予測を直接使います。細かい段は 4×4 パッチと近傍アテンションを使います。2×2 トークンの結合でボトルネックのトークン数を 4 分の 1 にします。縦横は 8 の倍数にします。
- **2 系統のテキスト条件。** 凍結した SigLIP 2 So400m Long と UMT5 Base はそれぞれ最大 256、512 トークンを扱います。現在の構成では、最終層の一つ前の特徴を別々に射影し、マスクを保って結合したトークンに各ブロックでクロスアテンションを適用します。JSON キャプションでは SigLIP に `high_level_description`、UMT5 に 512 トークン以内に収めた JSON オブジェクトを渡します。学習時は片方のストリームを省くことがあり、`256px` では CFG 用にキャプション全体もドロップします。[SigLIP Long](https://huggingface.co/fancyfeast/so400m-long) · [UMT5 Base](https://huggingface.co/google/umt5-base)
- **ボトルネックのループ。** `hdit_coarse_loops: 2` は同じ重みを 2 回使います。学習では共有デコーダで各パスを監督し、生成では最後のパスをデコードします。パラメータ数を維持したまま計算量が増えます。[Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)
- **H100 SXM でのテキストアテンション。** GPU あたり画像 32 枚、テキスト長 768 の対応する BF16 バッチでは、`kohaku-fa-auto` が有効なトークンをまとめ、全体がマスクされたタイルをスキップします。ボトルネックの 16 ブロックを 2 回繰り返す教師モデルは、勾配を計算しない 1 回の順伝播の中でテキストのキーと値を再利用できます。この場合、GPU メモリを追加で 2.25 GiB 使用します。生徒モデルはループごとにこれらの射影を再計算します。
- **iREPA。** 粗い段のブロック特徴を射影し、凍結した DINOv2 がクリーン RGB から抽出した特徴と空間的に揃えます。[iREPA 論文](https://arxiv.org/abs/2512.10794) · [ガイド](../experimental/IREPA.md)
- **Explorative Modeling（XM）。** 編集の実験では、同じ時刻で画像ごとに 2 つのノイズ候補を用意します。最小損失の候補を選び、各ループの損失にも同じ選択を使います。生成は Euler サンプリングのままです。[XM 論文](https://arxiv.org/abs/2607.27372) · [ガイド](../experimental/EXPLORATION_MODELING.md)
- **最適化と編集。** µP 初期化、丸め誤差を補償する BF16 AdamW、EMA、リージョナルコンパイルを使います。編集用の構成は整列済みの RGB 参照をゼロ初期化の射影で追加します。`128px-edit-dca` は直近の層の更新を画像アテンションに混ぜます。[DeepCrossAttention](https://arxiv.org/abs/2502.06785)

## デノイザ全体を単位とするエキスパート

512px の MoE チェックポイントは、画像ごとに 10 個の独立した HDiT+ デノイザから 1 個を選びます。ルーターは `expert_sigma_boundaries` の 9 個のノイズレベルを初期境界とし、マスクを適用した SigLIP と UMT5 の埋め込みを使って、現在の区間またはその隣からエキスパートを選びます。学習時にはサンプルの 5% について、隣のエキスパートでも同じノイズ画像を処理し、再構成誤差を比較してルーターを学習させます。CFG の両方の評価で、正のプロンプトが選んだエキスパートを使います。

このチェックポイントの `near_clean_probability` は 0.1 です。既定のフローサンプラーでは、全サンプルの 10% を最初の境界（σ = 0.25）より低い区間から一様に抽出します。以下の例で生の重みまたは EMA の重みを読み込めます。

```python
import torch
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel

repo = "SimpleTuner/hdit-plus-512px-moe-10e"
denoiser = HDiTPlusTransformer2DModel.from_pretrained(repo, subfolder="transformer_ema", torch_dtype=torch.bfloat16)
```

**Apple シリコンでの推論。** `denoiser.eval().to("mps")` を実行し、入力テンソルも `"mps"` に移してから、`torch.inference_mode()` または `torch.no_grad()` の中でデノイザを呼び出します。HDiT+ は局所アテンションに Metal を使い、対応する形状の FP32 テンソルでは他の演算も融合します。学習には引き続き CUDA と KohakuFA-CuTe が必要です。

## モデル全体を学習する

HDiT+ を含む SimpleTuner、KohakuFA-CuTe の近傍アテンションに対応する CUDA 環境、各ワーカーの Webshart 0.9.10 以降を使います。例はデノイザをゼロから初期化し、凍結したテキストエンコーダと DINOv2 を取得します。`256px` の構成を 512 px 相当の面積で学習します。`train_batch_size` とプロセス数を環境に合わせて調整してください。[インストール](../INSTALL.md) · [分散学習](../DISTRIBUTED.ja.md#webshart-cache-and-startup)

```bash
python -m pip install "webshart[hub]>=0.9.10"
simpletuner train example=hdit_plus/256px/default/public-webshart-full
```

最初に `config.json` と `multidatabackend.json` を編集するには、`simpletuner examples copy hdit_plus/256px/default/public-webshart-full --dest config` を実行します。管理下で学習する場合はワーカーを登録し、オーケストレータで例を選びます。[学習 API](../api/TUTORIAL.md)

順次シャードローカルサンプリングとオンラインテキストエンコードを使い、ステップ数で学習を区切ることで対象データセットのメタデータをウィンドウ単位で準備します。2 ループ、iREPA、EMA を有効にし、1,000 ステップごとに検証、10,000 ステップごとに保存します。XM を試す場合は `xm_enabled: true`、`xm_training_target: "noise"`、`xm_candidate_count: 2` を設定し、バッチサイズを調整します。シャードキャッシュはホストごとに計 576 GiB です。ローカルストレージ上で実際のシャードサイズに合わせて調整してください。正方形のセンタークロップを使うのは LAION Aesthetics です。

`dataloader_prefetch` を有効にすると、HDiT+ は CPU スレッドでクロップなしの RGB 画素を準備しながら、アクセラレータでキャプションをエンコードします。対象は各バッチでテキストをエンコードし、条件画像を使わない画像データセットです。

## ピクセルアート用チェックポイント

Transformer 設定の `pixel_size` に正の整数を指定して学習したテキストから画像を生成するチェックポイントを使います。4 を指定すると、各セルは 4×4 RGB ピクセルになります。各画像のメタデータに `pixel_size` を指定してください。省略した場合、グリッドが明瞭ならローダーがサイズを推定できます。原寸で切り抜くか、目標サイズの画像を使います。縦横ともに 8 とセルサイズの両方で割り切れる必要があります。このモードでは RGB 参照画像は使えません。

学習時は予測をそのまま保持し、セル内の色のばらつきにペナルティを課します。検証プロンプトに `"pipeline_options": {"pixel_size": 4}` を指定すると既定値を変更できます。パイプラインはサンプリングの最終ステップ後にセルごとに平均を取ります。`pipeline_options` に `"enforce_pixel_grid": false` を追加すると平均化前の結果を確認できます。

## データセット

例の画像バイトと Webshart インデックスは Hugging Face で公開されています。各データセットの利用条件を確認してください。

| データセット | 画像ソース | Webshart インデックス |
| --- | --- | --- |
| Midjourney V6 Recap | [Photoroom/midjourney-v6-recap](https://huggingface.co/datasets/Photoroom/midjourney-v6-recap) | [webshart/midjourney-v6-recap-metadata](https://huggingface.co/datasets/webshart/midjourney-v6-recap-metadata) |
| DALL·E 3 High Quality Captions | [ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions](https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions) | [webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata](https://huggingface.co/datasets/webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata) |
| CC12M structured captions | [laion/conceptual-captions-12m-webdataset](https://huggingface.co/datasets/laion/conceptual-captions-12m-webdataset) | [webshart/cc12m-structured-captions](https://huggingface.co/datasets/webshart/cc12m-structured-captions) |
| e621 2024 WebP | [NebulaeWis/e621-2024-webp-4Mpixel](https://huggingface.co/datasets/NebulaeWis/e621-2024-webp-4Mpixel) | [webshart/e621-2024-webp-4Mpixel-webshart-indices](https://huggingface.co/datasets/webshart/e621-2024-webp-4Mpixel-webshart-indices) |
| Terminus Photo Aesthetics | [webshart/terminusresearch-photo-aesthetics](https://huggingface.co/datasets/webshart/terminusresearch-photo-aesthetics) | 画像とメタデータ |
| Terminus Photo Anatomy | [webshart/terminusresearch-photo-anatomy](https://huggingface.co/datasets/webshart/terminusresearch-photo-anatomy) | 画像とメタデータ |
| LAION Aesthetics 512 | [limingcv/LAION_Aesthetics_512](https://huggingface.co/datasets/limingcv/LAION_Aesthetics_512) | [webshart/LAION_Aesthetics_512-metadata](https://huggingface.co/datasets/webshart/LAION_Aesthetics_512-metadata) |

H200 の研究では再キャプションした [DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) の画像をプライベート S3 に保存して使いました。公開の例にはダウンロード可能な画像シャードを使うため、DataComp を含めていません。編集実験では [ScaleEdit-12M](https://huggingface.co/datasets/InternVL-U/ScaleEdit-12M) とその [Webshart メタデータ](https://huggingface.co/datasets/webshart/ScaleEdit-12M-metadata)、[MultiGen depth](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth)、[DW Pose](https://huggingface.co/datasets/dimitribarbot/dw_pose_controlnet)、[OpenPose](https://huggingface.co/datasets/raulc0399/open_pose_controlnet)、およびローカル変換した [Danbooru OpenPose](https://huggingface.co/datasets/heziiiii/danbooru_openpose) を使いました。編集用モデルと整列したペアが必要です。
