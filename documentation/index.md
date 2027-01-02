# SimpleTuner

Train large language models (LLMs) such as [Qwen4](quickstart/QWEN4.md) alongside image, video and audio models with **SimpleTuner**.

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } __Get Started__

    ---

    Install SimpleTuner for NVIDIA CUDA 13.2, AMD ROCm 10.0, or Apple Silicon and train your first model

    [:octicons-arrow-right-24: Installation](INSTALL.md) · [:octicons-arrow-right-24: Docker image](DOCKER.md)

-   :material-cog:{ .lg .middle } __Web UI__

    ---

    Configure training, start runs and compare validation images across steps

    [:octicons-arrow-right-24: Web UI Tutorial](webui/TUTORIAL.md) · [:octicons-arrow-right-24: UI themes](webui/UI_THEMES.md)

    [:octicons-arrow-right-24: Monitor jobs in the terminal](JOB_QUEUE.md)

    [:octicons-arrow-right-24: Agents](webui/AGENTS_GUIDE.md)

-   :material-chart-line:{ .lg .middle } __Local Metrics__

    ---

    View live worker progress and keep scalar charts, optional timestep plots, and validation comparisons with saved training runs. When merging environments, combine local metrics and optionally include Git versions of the configurations.

    [:octicons-arrow-right-24: Local Training Metrics](webui/LOCAL_METRICS.md)

-   :material-closed-caption:{ .lg .middle } __CaptionFlow__

    ---

    Generate dataset captions with local GPU workers

    [:octicons-arrow-right-24: CaptionFlow Captioning](CAPTIONFLOW.md) · [:octicons-arrow-right-24: Structured JSON captions](DATALOADER.md#caption_strategy)

-   :material-shield-check:{ .lg .middle } __NSFW Checks__

    ---

    Filter VAE cache samples with local classifier policies

    [:octicons-arrow-right-24: NSFW Classifier Checks](NSFW.md)

-   :material-api:{ .lg .middle } __REST API__

    ---

    Automate training workflows with the HTTP API

    [:octicons-arrow-right-24: API Tutorial](api/TUTORIAL.md)

-   :material-cloud:{ .lg .middle } __Cloud Training__

    ---

    Compare GPU offers, set pricing priorities for worker pools and train on Replicate or distributed workers

    [:octicons-arrow-right-24: Cloud Training & GPU Offers](experimental/cloud/README.md) · [Git Mirror · Cloudflare Artifacts](experimental/cloud/README.md#git-mirror-artifacts) · [:octicons-arrow-right-24: Webshart cache and startup](DISTRIBUTED.md#webshart-cache-and-startup)

-   :material-account-group:{ .lg .middle } __Multi-User__

    ---

    Enterprise features: SSO, quotas, RBAC, worker orchestration

    [:octicons-arrow-right-24: Enterprise Guide](experimental/server/ENTERPRISE.md)

-   :material-book-open-variant:{ .lg .middle } __Model Guides__

    ---

    Step-by-step guides for Flux, SD3, SDXL, video models, and more

    [:octicons-arrow-right-24: Model Guides](quickstart/index.md)

-   :material-flask-outline:{ .lg .middle } __Experimental Methods__

    ---

    Research features such as AnyFlow, MixFlow, Explorative Modeling, NextLat, DiffusionBlocks, ConvRot-style SDNQ Hadamard quantization, segmented checkpointing, Unsloth-style checkpointing, Prompt2Effect, Self-Flow, Self-Transcendence, Flow-DPO, Internal Guidance, iREPA, LayerSync, Diff2Flow, Metal Flash Attention, Video CREPA, and Voice Cloning

    [:octicons-arrow-right-24: AnyFlow / AnyFlow 2](experimental/ANYFLOW.md) · [:octicons-arrow-right-24: MixFlow](experimental/MIXFLOW.md) · [:octicons-arrow-right-24: XM](experimental/EXPLORATION_MODELING.md) · [:octicons-arrow-right-24: NextLat](experimental/NEXTLAT.md) · [:octicons-arrow-right-24: Voice Cloning](experimental/VOICE_CLONING.md) · [:octicons-arrow-right-24: DiffusionBlocks](experimental/DIFFUSION_BLOCKS.md) · [:octicons-arrow-right-24: Self-Transcendence](experimental/SELF_TRANSCENDENCE.md) · [:octicons-arrow-right-24: iREPA](experimental/IREPA.md) · [:octicons-arrow-right-24: ConvRot / Hadamard SDNQ](experimental/CONVROT.md) · [:octicons-arrow-right-24: Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md) · [:octicons-arrow-right-24: Unsloth Checkpointing](experimental/UNSLOTH_CHECKPOINTING.md) · [:octicons-arrow-right-24: Metal Flash Attention](experimental/METAL_FLASH_ATTENTION.md)

-   :material-database:{ .lg .middle } __Dataset Presets__

    ---

    Configure Hub datasets, including paired ScaleEdit image edits.

    [:octicons-arrow-right-24: All presets](data_presets/README.md) · [:octicons-arrow-right-24: ScaleEdit-12M](data_presets/preset_scaleedit.md)

</div>

## Features

- **LLM training** — Sample raw text for continued pretraining or fine-tune Qwen4 on answers, conversations and tool calls. Include images and video in user messages.
- **Multi-modal training** - Image, video, and audio generation models
- **Web UI & API** - Train via browser or automate with REST
- **CaptionFlow captioning** - Generate captions with local GPUs through the Web UI job queue
- **Worker orchestration** - Distribute jobs across GPU machines
- **Enterprise-ready** - LDAP/OIDC SSO, RBAC, quotas, audit logging
- **Cloud integration** - Replicate, self-hosted workers
- **Memory optimization** - DeepSpeed, FSDP2, quantization

## Supported Models

| Type | Models |
|------|--------|
| **Language models** | [Qwen4-35B-A3B](quickstart/QWEN4.md) · [Tune performance](quickstart/QWEN4.md#performance-tuning) · [8K on H100 and H200](quickstart/QWEN4.md#checkpointing-8k) · [Checkpointing benchmarks](experimental/SEGMENTED_CHECKPOINTING.md#qwen4) |
| **Decision models** | [Clef-2](quickstart/CLEF2.md) |
| **Image** | [HDiT+](quickstart/HDIT_PLUS.md), [MiniMax H3 Image](quickstart/MINIMAX_H3.md), Flux.1/2, [FLUX.3 Image Klein](quickstart/FLUX3_IMAGE.md), [MOSS-Image](quickstart/MOSS_IMAGE.md), SD3, SDXL, Chroma, Auraflow, PixArt, Sana, Lumina2, HiDream, and more |
| **Video** | Wan, LTX Video, Hunyuan Video, Kandinsky 5, [Kandinsky 6](quickstart/KANDINSKY6_VIDEO.md), LongCat |
| **Audio** | ACE-Step |

See [Model Guides](quickstart/index.md) for complete documentation.

## Community

- [Discord](https://discord.gg/JGkSwEbjRb) - Terminus Research Group
- [GitHub Issues](https://github.com/bghira/SimpleTuner/issues) - Bug reports & feature requests

## License

SimpleTuner is open source software.

[Training examples](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.md)
