# SimpleTuner

使用 **SimpleTuner** 训练 [Qwen4](quickstart/QWEN4.zh.md) 等大语言模型（LLM），也可训练图像、视频和音频模型。

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } __快速开始__

    ---

    为 NVIDIA CUDA 13.2、AMD ROCm 10.0 或 Apple Silicon 安装 SimpleTuner 并训练您的第一个模型

    [:octicons-arrow-right-24: 安装指南](INSTALL.zh.md) · [:octicons-arrow-right-24: Docker 镜像](DOCKER.zh.md)

-   :material-cog:{ .lg .middle } __Web 界面__

    ---

    配置并启动训练，对比不同训练步的验证图像

    [:octicons-arrow-right-24: Web 界面教程](webui/TUTORIAL.zh.md) · [:octicons-arrow-right-24: 界面主题](webui/UI_THEMES.zh.md)

    [:octicons-arrow-right-24: 在终端监控作业](JOB_QUEUE.zh.md)

    [:octicons-arrow-right-24: 代理](webui/AGENTS_GUIDE.zh.md)

-   :material-chart-line:{ .lg .middle } __本地指标__

    ---

    查看活跃 worker 的进度，并在保存的训练运行中查看标量图和验证对比。合并环境时，可以合并本地指标，也可以选择保留 Git 中的配置版本。

    [:octicons-arrow-right-24: 本地训练指标](webui/LOCAL_METRICS.md)

-   :material-closed-caption:{ .lg .middle } __CaptionFlow__

    ---

    使用本地 GPU worker 生成数据集 captions

    [:octicons-arrow-right-24: CaptionFlow 描述生成](CAPTIONFLOW.zh.md) · [:octicons-arrow-right-24: 结构化 JSON 描述](DATALOADER.zh.md#caption_strategy)

-   :material-shield-check:{ .lg .middle } __NSFW 检查__

    ---

    使用本地分类器策略过滤 VAE 缓存样本

    [:octicons-arrow-right-24: NSFW 分类器检查](NSFW.zh.md)

-   :material-api:{ .lg .middle } __REST API__

    ---

    使用 HTTP API 自动化训练工作流

    [:octicons-arrow-right-24: API 教程](api/TUTORIAL.md)

-   :material-cloud:{ .lg .middle } __云端训练__

    ---

    比较 GPU 报价，设置工作节点池的价格优先级，并在 Replicate 或分布式工作节点上训练

    [:octicons-arrow-right-24: 云端训练与 GPU 报价](experimental/cloud/README.md) · [Git Mirror · Cloudflare Artifacts](experimental/cloud/README.zh.md#git-mirror-artifacts) · [:octicons-arrow-right-24: Webshart 缓存与启动](DISTRIBUTED.zh.md#webshart-cache-and-startup)

-   :material-account-group:{ .lg .middle } __多用户支持__

    ---

    企业功能：SSO、配额、RBAC、工作节点编排

    [:octicons-arrow-right-24: 企业指南](experimental/server/ENTERPRISE.md)

-   :material-book-open-variant:{ .lg .middle } __模型指南__

    ---

    Flux、SD3、SDXL、视频模型等的详细指南

    [:octicons-arrow-right-24: 模型指南](quickstart/index.md)

-   :material-flask-outline:{ .lg .middle } __实验方法__

    ---

    AnyFlow、MixFlow、Explorative Modeling、NextLat、DiffusionBlocks、ConvRot 风格的 SDNQ Hadamard 量化、segmented checkpointing、Unsloth 风格 checkpointing、Prompt2Effect、Self-Flow、Self-Transcendence、Flow-DPO、iREPA、LayerSync、Diff2Flow、Metal Flash Attention、Video CREPA、语音克隆等研究功能

    [:octicons-arrow-right-24: AnyFlow / AnyFlow 2](experimental/ANYFLOW.md) · [:octicons-arrow-right-24: MixFlow](experimental/MIXFLOW.md) · [:octicons-arrow-right-24: XM](experimental/EXPLORATION_MODELING.zh.md) · [:octicons-arrow-right-24: NextLat](experimental/NEXTLAT.zh.md) · [:octicons-arrow-right-24: 语音克隆](experimental/VOICE_CLONING.zh.md) · [:octicons-arrow-right-24: DiffusionBlocks](experimental/DIFFUSION_BLOCKS.md) · [:octicons-arrow-right-24: Self-Transcendence](experimental/SELF_TRANSCENDENCE.md) · [:octicons-arrow-right-24: iREPA](experimental/IREPA.zh.md) · [:octicons-arrow-right-24: ConvRot / Hadamard SDNQ](experimental/CONVROT.md) · [:octicons-arrow-right-24: Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md) · [:octicons-arrow-right-24: Unsloth Checkpointing](experimental/UNSLOTH_CHECKPOINTING.md) · [:octicons-arrow-right-24: Metal Flash Attention](experimental/METAL_FLASH_ATTENTION.md)

-   :material-database:{ .lg .middle } __数据集预设__

    ---

    配置 Hub 数据集，包括 ScaleEdit 配对图像编辑。

    [:octicons-arrow-right-24: 全部预设](data_presets/README.md) · [:octicons-arrow-right-24: ScaleEdit-12M](data_presets/preset_scaleedit.md)

</div>

## 功能特性

- **大语言模型训练** — 从纯文本采样进行持续预训练，或使用问答、对话和工具调用微调 Qwen4。用户消息中可包含图像和视频。
- **多模态训练** - 图像、视频和音频生成模型
- **Web 界面和 API** - 通过浏览器或 REST 自动化训练
- **CaptionFlow 描述生成** - 通过 Web UI 作业队列使用本地 GPU 生成 captions
- **工作节点编排** - 在多个 GPU 机器上分布任务
- **企业就绪** - LDAP/OIDC SSO、RBAC、配额、审计日志
- **云端集成** - Replicate、自托管工作节点
- **内存优化** - DeepSpeed、FSDP2、量化

## 支持的模型

| 类型 | 模型 |
|------|------|
| **语言模型** | [Qwen4-35B-A3B](quickstart/QWEN4.zh.md) · [性能调优](quickstart/QWEN4.zh.md#performance-tuning) · [H100 和 H200 上的 8K 训练](quickstart/QWEN4.zh.md#checkpointing-8k) · [梯度检查点性能测试](experimental/SEGMENTED_CHECKPOINTING.zh.md#qwen4) |
| **决策模型** | [Clef-2](quickstart/CLEF2.zh.md) |
| **图像** | [HDiT+](quickstart/HDIT_PLUS.zh.md), [MiniMax H3 Image](quickstart/MINIMAX_H3.md), Flux.1/2, [FLUX.3 Image Klein](quickstart/FLUX3_IMAGE.zh.md), [MOSS-Image](quickstart/MOSS_IMAGE.zh.md)、SD3、SDXL、Chroma、Auraflow、PixArt、Sana、Lumina2、HiDream 等 |
| **视频** | Wan、LTX Video、Hunyuan Video、Kandinsky 5、[Kandinsky 6](quickstart/KANDINSKY6_VIDEO.zh.md)、LongCat |
| **音频** | ACE-Step |

查看[模型指南](quickstart/index.md)了解完整文档。

## 社区

- [Discord](https://discord.gg/JGkSwEbjRb) - Terminus Research Group
- [GitHub Issues](https://github.com/bghira/SimpleTuner/issues) - Bug 报告和功能请求

## 许可证

SimpleTuner 是开源软件。

[训练示例](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.zh.md)
