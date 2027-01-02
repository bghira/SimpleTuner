# SimpleTuner

**SimpleTuner** では画像、動画、音声モデルに加え、[Qwen4](quickstart/QWEN4.ja.md) などの大規模言語モデル（LLM）を学習できます。

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } __はじめに__

    ---

    NVIDIA CUDA 13.2、AMD ROCm 10.0、Apple Silicon 向けに SimpleTuner をインストールし、最初のモデルをトレーニング

    [:octicons-arrow-right-24: インストール](INSTALL.ja.md) · [:octicons-arrow-right-24: Docker イメージ](DOCKER.ja.md)

-   :material-cog:{ .lg .middle } __Web UI__

    ---

    トレーニングを設定・開始し、学習ステップごとの検証画像を比較

    [:octicons-arrow-right-24: Web UI チュートリアル](webui/TUTORIAL.ja.md) · [:octicons-arrow-right-24: UI テーマ](webui/UI_THEMES.ja.md)

    [:octicons-arrow-right-24: ターミナルでジョブを監視](JOB_QUEUE.ja.md)

    [:octicons-arrow-right-24: エージェント](webui/AGENTS_GUIDE.ja.md)

-   :material-chart-line:{ .lg .middle } __ローカルメトリクス__

    ---

    稼働中のワーカーの進捗を確認し、保存済みの学習実行のグラフや検証結果を比較します。環境を統合するときに、ローカルのメトリクスをまとめ、必要に応じて Git に保存された設定の履歴も取り込めます。

    [:octicons-arrow-right-24: ローカル学習メトリクス](webui/LOCAL_METRICS.md)

-   :material-closed-caption:{ .lg .middle } __CaptionFlow__

    ---

    ローカル GPU ワーカーで dataset captions を生成

    [:octicons-arrow-right-24: CaptionFlow キャプション生成](CAPTIONFLOW.ja.md) · [:octicons-arrow-right-24: 構造化 JSON キャプション](DATALOADER.ja.md#caption_strategy)

-   :material-shield-check:{ .lg .middle } __NSFW チェック__

    ---

    ローカル分類器ポリシーで VAE キャッシュサンプルをフィルタ

    [:octicons-arrow-right-24: NSFW 分類器チェック](NSFW.ja.md)

-   :material-api:{ .lg .middle } __REST API__

    ---

    HTTP API でトレーニングワークフローを自動化

    [:octicons-arrow-right-24: API チュートリアル](api/TUTORIAL.md)

-   :material-cloud:{ .lg .middle } __クラウドトレーニング__

    ---

    GPU オファーを比較し、ワーカープールの料金の優先順位を設定して、Replicate や分散ワーカーでトレーニングを実行

    [:octicons-arrow-right-24: クラウドトレーニングと GPU オファー](experimental/cloud/README.md) · [Git Mirror · Cloudflare Artifacts](experimental/cloud/README.ja.md#git-mirror-artifacts) · [:octicons-arrow-right-24: Webshart のキャッシュと起動](DISTRIBUTED.ja.md#webshart-cache-and-startup)

-   :material-account-group:{ .lg .middle } __マルチユーザー__

    ---

    エンタープライズ機能：SSO、クォータ、RBAC、ワーカーオーケストレーション

    [:octicons-arrow-right-24: エンタープライズガイド](experimental/server/ENTERPRISE.md)

-   :material-book-open-variant:{ .lg .middle } __モデルガイド__

    ---

    Flux、SD3、SDXL、動画モデルなどのステップバイステップガイド

    [:octicons-arrow-right-24: モデルガイド](quickstart/index.md)

-   :material-flask-outline:{ .lg .middle } __実験的手法__

    ---

    AnyFlow、MixFlow、Explorative Modeling、NextLat、DiffusionBlocks、ConvRot 形式の SDNQ Hadamard 量子化、segmented checkpointing、Unsloth 形式 checkpointing、Prompt2Effect、Self-Flow、Self-Transcendence、Flow-DPO、iREPA、LayerSync、Diff2Flow、Metal Flash Attention、Video CREPA、音声クローニングなどの研究向け機能

    [:octicons-arrow-right-24: AnyFlow / AnyFlow 2](experimental/ANYFLOW.md) · [:octicons-arrow-right-24: MixFlow](experimental/MIXFLOW.md) · [:octicons-arrow-right-24: XM](experimental/EXPLORATION_MODELING.ja.md) · [:octicons-arrow-right-24: NextLat](experimental/NEXTLAT.ja.md) · [:octicons-arrow-right-24: 音声クローニング](experimental/VOICE_CLONING.ja.md) · [:octicons-arrow-right-24: DiffusionBlocks](experimental/DIFFUSION_BLOCKS.md) · [:octicons-arrow-right-24: Self-Transcendence](experimental/SELF_TRANSCENDENCE.md) · [:octicons-arrow-right-24: iREPA](experimental/IREPA.ja.md) · [:octicons-arrow-right-24: ConvRot / Hadamard SDNQ](experimental/CONVROT.md) · [:octicons-arrow-right-24: Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md) · [:octicons-arrow-right-24: Unsloth Checkpointing](experimental/UNSLOTH_CHECKPOINTING.md) · [:octicons-arrow-right-24: Metal Flash Attention](experimental/METAL_FLASH_ATTENTION.md)

-   :material-database:{ .lg .middle } __データセットプリセット__

    ---

    ScaleEdit のペア画像編集など、Hub データセットを設定します。

    [:octicons-arrow-right-24: すべてのプリセット](data_presets/README.md) · [:octicons-arrow-right-24: ScaleEdit-12M](data_presets/preset_scaleedit.md)

</div>

## 機能

- **LLM の学習** — 生テキストからサンプリングして継続事前学習を行うか、回答、会話、ツール呼び出しで Qwen4 を微調整します。ユーザーメッセージには画像や動画も含められます。
- **マルチモーダルトレーニング** - 画像、動画、音声生成モデル
- **Web UI & API** - ブラウザまたは REST で自動化
- **CaptionFlow キャプション生成** - Web UI ジョブキューからローカル GPU で captions を生成
- **ワーカーオーケストレーション** - 複数の GPU マシンにジョブを分散
- **エンタープライズ対応** - LDAP/OIDC SSO、RBAC、クォータ、監査ログ
- **クラウド統合** - Replicate、セルフホストワーカー
- **メモリ最適化** - DeepSpeed、FSDP2、量子化

## 対応モデル

| タイプ | モデル |
|--------|--------|
| **言語モデル** | [Qwen4-35B-A3B](quickstart/QWEN4.ja.md) · [性能を調整する](quickstart/QWEN4.ja.md#performance-tuning) · [H100・H200 での 8K 学習](quickstart/QWEN4.ja.md#checkpointing-8k) · [チェックポイントのベンチマーク](experimental/SEGMENTED_CHECKPOINTING.ja.md#qwen4) |
| **意思決定モデル** | [Clef-2](quickstart/CLEF2.ja.md) |
| **画像** | [HDiT+](quickstart/HDIT_PLUS.ja.md), [MiniMax H3 Image](quickstart/MINIMAX_H3.md), Flux.1/2, [FLUX.3 Image Klein](quickstart/FLUX3_IMAGE.ja.md), [MOSS-Image](quickstart/MOSS_IMAGE.ja.md)、SD3、SDXL、Chroma、Auraflow、PixArt、Sana、Lumina2、HiDream など |
| **動画** | Wan、LTX Video、Hunyuan Video、Kandinsky 5、[Kandinsky 6](quickstart/KANDINSKY6_VIDEO.ja.md)、LongCat |
| **音声** | ACE-Step |

詳細は[モデルガイド](quickstart/index.md)をご覧ください。

## コミュニティ

- [Discord](https://discord.gg/JGkSwEbjRb) - Terminus Research Group
- [GitHub Issues](https://github.com/bghira/SimpleTuner/issues) - バグ報告・機能リクエスト

## ライセンス

SimpleTuner はオープンソースソフトウェアです。

[学習サンプル](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.ja.md)
