# SimpleTuner

**SimpleTuner** से [Qwen4](quickstart/QWEN4.hi.md) जैसे बड़े भाषा मॉडल (LLM) के साथ-साथ इमेज, वीडियो और ऑडियो मॉडल भी प्रशिक्षित करें।

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } __शुरू करें__

    ---

    NVIDIA CUDA 13.2, AMD ROCm 10.0 या Apple Silicon के लिए SimpleTuner इंस्टॉल करें और अपना पहला मॉडल ट्रेन करें

    [:octicons-arrow-right-24: इंस्टॉलेशन](INSTALL.md) · [:octicons-arrow-right-24: Docker इमेज](DOCKER.hi.md)

-   :material-cog:{ .lg .middle } __वेब UI__

    ---

    ट्रेनिंग कॉन्फ़िगर करें, रन शुरू करें और अलग-अलग स्टेप की वैलिडेशन इमेज की तुलना करें

    [:octicons-arrow-right-24: वेब UI ट्यूटोरियल](webui/TUTORIAL.hi.md) · [:octicons-arrow-right-24: इंटरफ़ेस की थीम](webui/UI_THEMES.hi.md)

    [:octicons-arrow-right-24: टर्मिनल में जॉब की निगरानी](JOB_QUEUE.hi.md)

    [:octicons-arrow-right-24: एजेंट](webui/AGENTS_GUIDE.hi.md)

-   :material-chart-line:{ .lg .middle } __स्थानीय मेट्रिक्स__

    ---

    सक्रिय workers की प्रगति देखें और सहेजे गए training runs के चार्ट व validation तुलना खोलें। एनवायरनमेंट मर्ज करते समय स्थानीय मेट्रिक्स जोड़ें और चाहें तो Git में सहेजे गए कॉन्फ़िगरेशन संस्करण भी शामिल करें।

    [:octicons-arrow-right-24: स्थानीय प्रशिक्षण मेट्रिक्स](webui/LOCAL_METRICS.md)

-   :material-closed-caption:{ .lg .middle } __CaptionFlow__

    ---

    Local GPU workers से dataset captions generate करें

    [:octicons-arrow-right-24: CaptionFlow captioning](CAPTIONFLOW.hi.md) · [:octicons-arrow-right-24: संरचित JSON कैप्शन](DATALOADER.hi.md#caption_strategy)

-   :material-shield-check:{ .lg .middle } __NSFW checks__

    ---

    Local classifier policies से VAE cache samples filter करें

    [:octicons-arrow-right-24: NSFW classifier checks](NSFW.hi.md)

-   :material-api:{ .lg .middle } __REST API__

    ---

    HTTP API के साथ प्रशिक्षण वर्कफ़्लो स्वचालित करें

    [:octicons-arrow-right-24: API ट्यूटोरियल](api/TUTORIAL.md)

-   :material-cloud:{ .lg .middle } __क्लाउड प्रशिक्षण__

    ---

    GPU ऑफ़र की तुलना करें, वर्कर पूल के लिए कीमत की प्राथमिकताएँ तय करें और Replicate या वितरित वर्कर्स पर प्रशिक्षण चलाएँ

    [:octicons-arrow-right-24: क्लाउड प्रशिक्षण और GPU ऑफ़र](experimental/cloud/README.md) · [Git Mirror · Cloudflare Artifacts](experimental/cloud/README.hi.md#git-mirror-artifacts) · [:octicons-arrow-right-24: Webshart कैश और स्टार्टअप](DISTRIBUTED.hi.md#webshart-cache-and-startup)

-   :material-account-group:{ .lg .middle } __मल्टी‑यूज़र__

    ---

    एंटरप्राइज फीचर्स: SSO, quotas, RBAC, worker orchestration

    [:octicons-arrow-right-24: एंटरप्राइज गाइड](experimental/server/ENTERPRISE.md)

-   :material-book-open-variant:{ .lg .middle } __मॉडल गाइड__

    ---

    Flux, SD3, SDXL, वीडियो मॉडल्स, और अधिक के लिए स्टेप‑बाय‑स्टेप गाइड

    [:octicons-arrow-right-24: मॉडल गाइड](quickstart/index.md)

-   :material-flask-outline:{ .lg .middle } __एक्सपेरिमेंटल मेथड्स__

    ---

    AnyFlow, MixFlow, Explorative Modeling, NextLat, DiffusionBlocks, ConvRot-style SDNQ Hadamard quantization, segmented checkpointing, Unsloth-style checkpointing, Prompt2Effect, Self-Flow, Self-Transcendence, Flow-DPO, Internal Guidance, iREPA, LayerSync, Diff2Flow, Metal Flash Attention, Video CREPA और Voice Cloning जैसी research features

    [:octicons-arrow-right-24: AnyFlow / AnyFlow 2](experimental/ANYFLOW.md) · [:octicons-arrow-right-24: MixFlow](experimental/MIXFLOW.md) · [:octicons-arrow-right-24: XM](experimental/EXPLORATION_MODELING.hi.md) · [:octicons-arrow-right-24: NextLat](experimental/NEXTLAT.hi.md) · [:octicons-arrow-right-24: Voice Cloning](experimental/VOICE_CLONING.hi.md) · [:octicons-arrow-right-24: DiffusionBlocks](experimental/DIFFUSION_BLOCKS.md) · [:octicons-arrow-right-24: Self-Transcendence](experimental/SELF_TRANSCENDENCE.md) · [:octicons-arrow-right-24: iREPA](experimental/IREPA.hi.md) · [:octicons-arrow-right-24: ConvRot / Hadamard SDNQ](experimental/CONVROT.md) · [:octicons-arrow-right-24: Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md) · [:octicons-arrow-right-24: Unsloth Checkpointing](experimental/UNSLOTH_CHECKPOINTING.md) · [:octicons-arrow-right-24: Metal Flash Attention](experimental/METAL_FLASH_ATTENTION.md)

-   :material-database:{ .lg .middle } __डेटासेट प्रीसेट्स__

    ---

    युग्मित ScaleEdit image editing सहित Hub datasets कॉन्फ़िगर करें।

    [:octicons-arrow-right-24: सभी प्रीसेट्स](data_presets/README.md) · [:octicons-arrow-right-24: ScaleEdit-12M](data_presets/preset_scaleedit.md)

</div>

## विशेषताएँ

- **LLM प्रशिक्षण** — कच्चे टेक्स्ट के नमूने लेकर प्रीट्रेनिंग जारी रखें या जवाबों, बातचीत और टूल कॉल से Qwen4 को फ़ाइन-ट्यून करें। उपयोगकर्ता के संदेशों में इमेज और वीडियो भी रख सकते हैं।
- **मल्टी‑मोडल प्रशिक्षण** - छवि, वीडियो, और ऑडियो जनरेशन मॉडल्स
- **वेब UI और API** - ब्राउज़र से ट्रेन करें या REST से ऑटोमेट करें
- **CaptionFlow captioning** - Web UI job queue से local GPUs पर captions generate करें
- **वर्कर ऑर्केस्ट्रेशन** - GPU मशीनों पर जॉब्स वितरित करें
- **एंटरप्राइज‑रेडी** - LDAP/OIDC SSO, RBAC, quotas, audit logging
- **क्लाउड इंटीग्रेशन** - Replicate, self‑hosted workers
- **मेमोरी ऑप्टिमाइज़ेशन** - DeepSpeed, FSDP2, quantization

## समर्थित मॉडल

| प्रकार | मॉडल |
|------|--------|
| **भाषा मॉडल** | [Qwen4-35B-A3B](quickstart/QWEN4.hi.md) · [प्रदर्शन सुधारें](quickstart/QWEN4.hi.md#performance-tuning) · [H100 और H200 पर 8K प्रशिक्षण](quickstart/QWEN4.hi.md#checkpointing-8k) · [चेकपॉइंटिंग के बेंचमार्क](experimental/SEGMENTED_CHECKPOINTING.hi.md#qwen4) |
| **निर्णय मॉडल** | [Clef-2](quickstart/CLEF2.hi.md) |
| **छवि** | [HDiT+](quickstart/HDIT_PLUS.hi.md), [MiniMax H3 Image](quickstart/MINIMAX_H3.md), Flux.1/2, [FLUX.3 Image Klein](quickstart/FLUX3_IMAGE.hi.md), [MOSS-Image](quickstart/MOSS_IMAGE.hi.md), SD3, SDXL, Chroma, Auraflow, PixArt, Sana, Lumina2, HiDream, और अधिक |
| **वीडियो** | Wan, LTX Video, Hunyuan Video, Kandinsky 5, [Kandinsky 6](quickstart/KANDINSKY6_VIDEO.hi.md), LongCat |
| **ऑडियो** | ACE-Step |

पूरी डॉक्यूमेंटेशन के लिए [मॉडल गाइड](quickstart/index.md) देखें।

## समुदाय

- [Discord](https://discord.gg/JGkSwEbjRb) - Terminus Research Group
- [GitHub Issues](https://github.com/bghira/SimpleTuner/issues) - बग रिपोर्ट्स और फीचर अनुरोध

## लाइसेंस

SimpleTuner ओपन सोर्स सॉफ़्टवेयर है।

[प्रशिक्षण उदाहरण](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.hi.md)
