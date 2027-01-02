# SimpleTuner

Entrena grandes modelos de lenguaje (LLM) como [Qwen4](quickstart/QWEN4.es.md) y modelos de imagen, vídeo y audio con **SimpleTuner**.

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } __Primeros pasos__

    ---

    Instala SimpleTuner para NVIDIA CUDA 13.2, AMD ROCm 10.0 o Apple Silicon y entrena tu primer modelo

    [:octicons-arrow-right-24: Instalación](INSTALL.md) · [:octicons-arrow-right-24: Imagen de Docker](DOCKER.es.md)

-   :material-cog:{ .lg .middle } __Web UI__

    ---

    Configura e inicia el entrenamiento y compara imágenes de validación entre pasos

    [:octicons-arrow-right-24: Tutorial de Web UI](webui/TUTORIAL.es.md) · [:octicons-arrow-right-24: Temas de la interfaz](webui/UI_THEMES.es.md)

    [:octicons-arrow-right-24: Supervisar trabajos en la terminal](JOB_QUEUE.es.md)

    [:octicons-arrow-right-24: Agentes](webui/AGENTS_GUIDE.es.md)

-   :material-chart-line:{ .lg .middle } __Métricas locales__

    ---

    Consulta el progreso de workers activos y guarda gráficos y comparaciones de validación con cada entrenamiento. Al fusionar entornos, combina las métricas locales y, si lo deseas, incluye las versiones de las configuraciones guardadas en Git.

    [:octicons-arrow-right-24: Métricas locales](webui/LOCAL_METRICS.md)

-   :material-closed-caption:{ .lg .middle } __CaptionFlow__

    ---

    Genera captions de datasets con workers GPU locales

    [:octicons-arrow-right-24: Captioning con CaptionFlow](CAPTIONFLOW.es.md) · [:octicons-arrow-right-24: Captions JSON estructurados](DATALOADER.es.md#caption_strategy)

-   :material-shield-check:{ .lg .middle } __Comprobaciones NSFW__

    ---

    Filtra muestras del caché VAE con políticas locales de clasificador

    [:octicons-arrow-right-24: Comprobaciones del clasificador NSFW](NSFW.es.md)

-   :material-api:{ .lg .middle } __API REST__

    ---

    Automatiza flujos de entrenamiento con la API HTTP

    [:octicons-arrow-right-24: Tutorial de API](api/TUTORIAL.md)

-   :material-cloud:{ .lg .middle } __Entrenamiento en la nube__

    ---

    Compara ofertas de GPU, define prioridades de precio para los grupos de workers y entrena en Replicate o en workers distribuidos

    [:octicons-arrow-right-24: Entrenamiento en la nube y ofertas de GPU](experimental/cloud/README.md) · [Git Mirror · Cloudflare Artifacts](experimental/cloud/README.es.md#git-mirror-artifacts) · [:octicons-arrow-right-24: Caché y arranque de Webshart](DISTRIBUTED.es.md#webshart-cache-and-startup)

-   :material-account-group:{ .lg .middle } __Multiusuario__

    ---

    Funcionalidades empresariales: SSO, cuotas, RBAC, orquestación de workers

    [:octicons-arrow-right-24: Guía empresarial](experimental/server/ENTERPRISE.md)

-   :material-book-open-variant:{ .lg .middle } __Guías de modelos__

    ---

    Guías paso a paso para Flux, SD3, SDXL, modelos de video y más

    [:octicons-arrow-right-24: Guías de modelos](quickstart/index.md)

-   :material-flask-outline:{ .lg .middle } __Métodos experimentales__

    ---

    Funciones de investigación como AnyFlow, MixFlow, Explorative Modeling, NextLat, DiffusionBlocks, cuantización SDNQ Hadamard estilo ConvRot, checkpointing segmentado, checkpointing estilo Unsloth, Prompt2Effect, Self-Flow, Self-Transcendence, Flow-DPO, Internal Guidance, iREPA, LayerSync, Diff2Flow, Metal Flash Attention, Video CREPA y clonacion de voz

    [:octicons-arrow-right-24: AnyFlow / AnyFlow 2](experimental/ANYFLOW.md) · [:octicons-arrow-right-24: MixFlow](experimental/MIXFLOW.md) · [:octicons-arrow-right-24: XM](experimental/EXPLORATION_MODELING.es.md) · [:octicons-arrow-right-24: NextLat](experimental/NEXTLAT.es.md) · [:octicons-arrow-right-24: Clonacion de voz](experimental/VOICE_CLONING.es.md) · [:octicons-arrow-right-24: DiffusionBlocks](experimental/DIFFUSION_BLOCKS.md) · [:octicons-arrow-right-24: Self-Transcendence](experimental/SELF_TRANSCENDENCE.md) · [:octicons-arrow-right-24: iREPA](experimental/IREPA.es.md) · [:octicons-arrow-right-24: ConvRot / Hadamard SDNQ](experimental/CONVROT.md) · [:octicons-arrow-right-24: Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md) · [:octicons-arrow-right-24: Unsloth Checkpointing](experimental/UNSLOTH_CHECKPOINTING.md) · [:octicons-arrow-right-24: Metal Flash Attention](experimental/METAL_FLASH_ATTENTION.md)

-   :material-database:{ .lg .middle } __Presets de datasets__

    ---

    Configura datasets del Hub, incluida la edición con pares de imágenes ScaleEdit.

    [:octicons-arrow-right-24: Todos los presets](data_presets/README.md) · [:octicons-arrow-right-24: ScaleEdit-12M](data_presets/preset_scaleedit.md)

</div>

## Funcionalidades

- **Entrenamiento de LLM** — Usa texto sin formato para continuar el preentrenamiento o ajusta Qwen4 con respuestas, conversaciones y llamadas a herramientas. Puedes incluir imágenes y vídeos en los mensajes.
- **Entrenamiento multimodal** - Modelos de generación de imágenes, video y audio
- **Web UI y API** - Entrena vía navegador o automatiza con REST
- **Captioning con CaptionFlow** - Genera captions con GPUs locales mediante la cola de jobs de la Web UI
- **Orquestación de workers** - Distribuye trabajos entre máquinas con GPU
- **Listo para empresas** - LDAP/OIDC SSO, RBAC, cuotas, registro de auditoría
- **Integración en la nube** - Replicate, workers autoalojados
- **Optimización de memoria** - DeepSpeed, FSDP2, cuantización

## Modelos compatibles

| Tipo | Modelos |
|------|--------|
| **Modelos de lenguaje** | [Qwen4-35B-A3B](quickstart/QWEN4.es.md) · [Ajusta el rendimiento](quickstart/QWEN4.es.md#performance-tuning) · [8K en H100 y H200](quickstart/QWEN4.es.md#checkpointing-8k) · [Pruebas de rendimiento del checkpointing](experimental/SEGMENTED_CHECKPOINTING.es.md#qwen4) |
| **Modelos de decisión** | [Clef-2](quickstart/CLEF2.es.md) |
| **Imagen** | [HDiT+](quickstart/HDIT_PLUS.es.md), [MiniMax H3 Image](quickstart/MINIMAX_H3.md), Flux.1/2, [FLUX.3 Image Klein](quickstart/FLUX3_IMAGE.es.md), [MOSS-Image](quickstart/MOSS_IMAGE.es.md), SD3, SDXL, Chroma, Auraflow, PixArt, Sana, Lumina2, HiDream y más |
| **Video** | Wan, LTX Video, Hunyuan Video, Kandinsky 5, [Kandinsky 6](quickstart/KANDINSKY6_VIDEO.es.md), LongCat |
| **Audio** | ACE-Step |

Consulta [Guías de modelos](quickstart/index.md) para documentación completa.

## Comunidad

- [Discord](https://discord.gg/JGkSwEbjRb) - Terminus Research Group
- [GitHub Issues](https://github.com/bghira/SimpleTuner/issues) - Reportes de errores y solicitudes de funciones

## Licencia

SimpleTuner es software de código abierto.

[Ejemplos de entrenamiento](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.es.md)
