# SimpleTuner

Treine grandes modelos de linguagem (LLMs) como o [Qwen4](quickstart/QWEN4.pt-BR.md) e modelos de imagem, vídeo e áudio com o **SimpleTuner**.

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } __Comece Agora__

    ---

    Instale o SimpleTuner para NVIDIA CUDA 13.2, AMD ROCm 10.0 ou Apple Silicon e treine seu primeiro modelo

    [:octicons-arrow-right-24: Instalação](INSTALL.md) · [:octicons-arrow-right-24: Imagem Docker](DOCKER.pt-BR.md)

-   :material-cog:{ .lg .middle } __Interface Web__

    ---

    Configure e inicie o treinamento e compare imagens de validação entre os passos

    [:octicons-arrow-right-24: Tutorial da Web UI](webui/TUTORIAL.pt-BR.md) · [:octicons-arrow-right-24: Temas da interface](webui/UI_THEMES.pt-BR.md)

    [:octicons-arrow-right-24: Monitorar trabalhos no terminal](JOB_QUEUE.pt-BR.md)

    [:octicons-arrow-right-24: Agentes](webui/AGENTS_GUIDE.pt-BR.md)

-   :material-chart-line:{ .lg .middle } __Métricas locais__

    ---

    Acompanhe o progresso dos workers ativos e guarde gráficos e comparações de validação com os treinamentos salvos. Ao mesclar ambientes, combine as métricas locais e, se quiser, inclua as versões das configurações salvas no Git.

    [:octicons-arrow-right-24: Métricas locais](webui/LOCAL_METRICS.md)

-   :material-closed-caption:{ .lg .middle } __CaptionFlow__

    ---

    Gere captions de datasets com workers GPU locais

    [:octicons-arrow-right-24: CaptionFlow captioning](CAPTIONFLOW.pt-BR.md) · [:octicons-arrow-right-24: Legendas JSON estruturadas](DATALOADER.pt-BR.md#caption_strategy)

-   :material-shield-check:{ .lg .middle } __Verificações NSFW__

    ---

    Filtre samples do cache VAE com políticas locais de classificador

    [:octicons-arrow-right-24: Verificações do classificador NSFW](NSFW.pt-BR.md)

-   :material-api:{ .lg .middle } __API REST__

    ---

    Automatize fluxos de treinamento com a API HTTP

    [:octicons-arrow-right-24: Tutorial da API](api/TUTORIAL.md)

-   :material-cloud:{ .lg .middle } __Treinamento na Nuvem__

    ---

    Compare ofertas de GPU, defina prioridades de preço para os grupos de workers e treine na Replicate ou em workers distribuídos

    [:octicons-arrow-right-24: Treinamento na nuvem e ofertas de GPUs](experimental/cloud/README.md) · [Git Mirror · Cloudflare Artifacts](experimental/cloud/README.pt-BR.md#git-mirror-artifacts) · [:octicons-arrow-right-24: Cache e inicialização do Webshart](DISTRIBUTED.pt-BR.md#webshart-cache-and-startup)

-   :material-account-group:{ .lg .middle } __Multiusuário__

    ---

    Recursos corporativos: SSO, cotas, RBAC, orquestração de workers

    [:octicons-arrow-right-24: Guia Enterprise](experimental/server/ENTERPRISE.md)

-   :material-book-open-variant:{ .lg .middle } __Guias de Modelos__

    ---

    Guias passo a passo para Flux, SD3, SDXL, modelos de vídeo e mais

    [:octicons-arrow-right-24: Guias de Modelos](quickstart/index.md)

-   :material-flask-outline:{ .lg .middle } __Métodos experimentais__

    ---

    Recursos de pesquisa como AnyFlow, MixFlow, Explorative Modeling, NextLat, DiffusionBlocks, quantização SDNQ Hadamard no estilo ConvRot, checkpointing segmentado, checkpointing estilo Unsloth, Prompt2Effect, Self-Flow, Self-Transcendence, Flow-DPO, Internal Guidance, iREPA, LayerSync, Diff2Flow, Metal Flash Attention, Video CREPA e clonagem de voz

    [:octicons-arrow-right-24: AnyFlow / AnyFlow 2](experimental/ANYFLOW.md) · [:octicons-arrow-right-24: MixFlow](experimental/MIXFLOW.md) · [:octicons-arrow-right-24: XM](experimental/EXPLORATION_MODELING.pt-BR.md) · [:octicons-arrow-right-24: NextLat](experimental/NEXTLAT.pt-BR.md) · [:octicons-arrow-right-24: Clonagem de voz](experimental/VOICE_CLONING.pt-BR.md) · [:octicons-arrow-right-24: DiffusionBlocks](experimental/DIFFUSION_BLOCKS.md) · [:octicons-arrow-right-24: Self-Transcendence](experimental/SELF_TRANSCENDENCE.md) · [:octicons-arrow-right-24: iREPA](experimental/IREPA.pt-BR.md) · [:octicons-arrow-right-24: ConvRot / Hadamard SDNQ](experimental/CONVROT.md) · [:octicons-arrow-right-24: Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md) · [:octicons-arrow-right-24: Unsloth Checkpointing](experimental/UNSLOTH_CHECKPOINTING.md) · [:octicons-arrow-right-24: Metal Flash Attention](experimental/METAL_FLASH_ATTENTION.md)

-   :material-database:{ .lg .middle } __Presets de datasets__

    ---

    Configure datasets do Hub, incluindo edição com pares de imagens ScaleEdit.

    [:octicons-arrow-right-24: Todos os presets](data_presets/README.md) · [:octicons-arrow-right-24: ScaleEdit-12M](data_presets/preset_scaleedit.md)

</div>

## Recursos

- **Treinamento de LLMs** — Use texto puro para continuar o pré-treinamento ou ajuste o Qwen4 com respostas, conversas e chamadas de ferramentas. Inclua imagens e vídeos nas mensagens.
- **Treinamento multimodal** - Modelos de geração de imagem, vídeo e áudio
- **Web UI e API** - Treine pelo navegador ou automatize com REST
- **Captioning com CaptionFlow** - Gere captions com GPUs locais pela fila de jobs da Web UI
- **Orquestração de workers** - Distribua jobs entre máquinas com GPU
- **Pronto para empresa** - SSO LDAP/OIDC, RBAC, cotas, logs de auditoria
- **Integração com nuvem** - Replicate, workers auto-hospedados
- **Otimização de memória** - DeepSpeed, FSDP2, quantização

## Modelos Suportados

| Tipo | Modelos |
|------|--------|
| **Modelos de linguagem** | [Qwen4-35B-A3B](quickstart/QWEN4.pt-BR.md) · [Otimize o desempenho](quickstart/QWEN4.pt-BR.md#performance-tuning) · [8K em H100 e H200](quickstart/QWEN4.pt-BR.md#checkpointing-8k) · [Benchmarks de checkpointing](experimental/SEGMENTED_CHECKPOINTING.pt-BR.md#qwen4) |
| **Modelos de decisão** | [Clef-2](quickstart/CLEF2.pt-BR.md) |
| **Imagem** | [HDiT+](quickstart/HDIT_PLUS.pt-BR.md), [MiniMax H3 Image](quickstart/MINIMAX_H3.md), Flux.1/2, [FLUX.3 Image Klein](quickstart/FLUX3_IMAGE.pt-BR.md), [MOSS-Image](quickstart/MOSS_IMAGE.pt-BR.md), SD3, SDXL, Chroma, Auraflow, PixArt, Sana, Lumina2, HiDream e mais |
| **Vídeo** | Wan, LTX Video, Hunyuan Video, Kandinsky 5, [Kandinsky 6](quickstart/KANDINSKY6_VIDEO.pt-BR.md), LongCat |
| **Áudio** | ACE-Step |

Veja [Guias de Modelos](quickstart/index.md) para documentação completa.

## Comunidade

- [Discord](https://discord.gg/JGkSwEbjRb) - Terminus Research Group
- [GitHub Issues](https://github.com/bghira/SimpleTuner/issues) - Relatos de bugs e solicitações de recursos

## Licença

SimpleTuner é software de código aberto.

[Exemplos de treinamento](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.pt-BR.md)
