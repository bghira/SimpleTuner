# मॉडल गाइड्स

[प्रशिक्षण उदाहरण](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.hi.md) — उदाहरण `model_family/model_flavour/vram/recipe` संरचना में हैं। पहले मॉडल परिवार, फिर उसका संस्करण और `24g`, `48g` या `80g` जैसी मेमोरी श्रेणी चुनें। VRAM की `default` श्रेणी कोई निश्चित क्षमता नहीं बताती; `default` संस्करण मॉडल का निर्धारित डिफ़ॉल्ट उपयोग करता है। `8x80g` जैसी श्रेणी के लिए आठ GPU चाहिए, प्रत्येक में 80 GB मेमोरी।

WebUI के एनवायरनमेंट क्रिएटर और सेटअप विज़ार्ड में पहले मॉडल परिवार चुनें। उदाहरण सूची में केवल उसी परिवार की रेसिपी दिखेंगी। परिवार बदलने पर पिछला उदाहरण चयन हट जाएगा।


प्रत्येक समर्थित मॉडल आर्किटेक्चर के प्रशिक्षण के लिए चरण‑दर‑चरण गाइड।

## भाषा मॉडल

- **[Qwen4-35B-A3B](QWEN4.hi.md)** — LoRA को प्रशिक्षित करें, अलग रखे टेक्स्ट पर मूल्यांकन करें और निर्यात किए गए PEFT अडैप्टर से इन्फ़रेंस चलाएँ · [प्रदर्शन सुधारें](QWEN4.hi.md#performance-tuning) · [H100 और H200 पर 8K प्रशिक्षण](QWEN4.hi.md#checkpointing-8k)

## निर्णय मॉडल

- **[Clef-2](CLEF2.hi.md)** — संयुक्त निर्णय हेड या Qwen4 बैकबोन अडैप्टर को प्रशिक्षित करें और अलग रखे रिकॉर्ड पर जाँचें।

## छवि मॉडल

### फ्लो मैचिंग

| मॉडल | पैरामीटर | लाइसेंस | व्यावसायिक उपयोग की अनुमति | गाइड |
| ------- | ------------ | --- | :---: | ------- |
| **MiniMax H3 Image** | 33.1B | [MiniMax H3 Image Community](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) | [License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) | [H3 Image](MINIMAX_H3.md) |
| **Flux.1** | 12B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | शर्तें लागू<sup>3</sup> | [Flux.1 गाइड](FLUX.md) |
| **Flux.2** | 32B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | शर्तें लागू<sup>4</sup> | [Flux.2 गाइड](FLUX2.md) |
| **FLUX.3 Image Klein** | 5.6B | [FLUX [Kom]munity](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE) | लाइसेंस की शर्तें लागू | [FLUX.3 Image Klein](FLUX3_IMAGE.hi.md) |
| **HDiT+** | 141M (`256px`) | Hub की शर्तें देखें | मॉडल कार्ड देखें | [HDiT+](HDIT_PLUS.hi.md) |
| **MOSS-Image** | 5B | [Apache-2.0](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/LICENSE) | हाँ | [MOSS-Image](MOSS_IMAGE.hi.md) |
| **Flux Kontext** | 12B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) | नहीं<sup>5</sup> | [Kontext गाइड](FLUX_KONTEXT.md) |
| **Chroma** | 8.9B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Chroma गाइड](CHROMA.md) |
| **Stable Diffusion 3** | 2-8B | [Stability AI Community](https://stability.ai/license) | शर्तें लागू<sup>2</sup> | [SD3 गाइड](SD3.md) |
| **Auraflow** | 6.8B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) / [Pony License](https://huggingface.co/purplesmartai/pony-v7-base/blob/main/LICENSE) | शर्तें लागू<sup>8</sup> | [Auraflow गाइड](AURAFLOW.md) |
| **Sana** | 0.6-4.8B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Sana गाइड](SANA.md) |
| **Lumina2** | 2B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Lumina2 गाइड](LUMINA2.md) |
| **HiDream** | 17B MoE | [MIT](https://opensource.org/license/mit) | हाँ | [HiDream गाइड](HIDREAM.md) |
| **Z-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Z-Image गाइड](ZIMAGE.md) |
| **Krea2** | - | [Krea 2 Community](https://www.krea.ai/krea-2-licensing) | हाँ<sup>6</sup> | [Krea2 गाइड](KREA2.hi.md) |
| **Mage-Flow** | 4B | [MIT](https://opensource.org/license/mit) | हाँ | [Mage-Flow गाइड](MAGEFLOW.hi.md) |
| **Boogu-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Boogu-Image गाइड](BOOGU_IMAGE.hi.md) |
| **zlab i1** | 3B | [MIT](https://opensource.org/license/mit) | हाँ | [zlab i1 गाइड](ZLAB_i1.hi.md) |
| **Solstice** | 62M | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Solstice गाइड](SOLSTICE.hi.md) |
| **Ideogram 4.6** | 9B | [Ideogram 4.6 Non-Commercial](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) | नहीं<sup>5</sup> | [Ideogram 4.6 Dev](IDEOGRAM4.hi.md) |
| **Ideogram 4.0** | 9B | [Ideogram 4 Non-Commercial](https://huggingface.co/ideogram-ai/ideogram-4-nf4/blob/main/LICENSE.md) | नहीं<sup>5</sup> | [Ideogram 4.0 गाइड](IDEOGRAM4.hi.md#ideogram-40) |
| **ERNIE-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [ERNIE गाइड](ERNIE.md) |

### DiT / ट्रांसफ़ॉर्मर

| मॉडल | पैरामीटर | लाइसेंस | व्यावसायिक उपयोग की अनुमति | गाइड |
| ------- | ------------ | --- | :---: | ------- |
| **PixArt Sigma** | 0.6-0.9B | [OpenRAIL++](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) | शर्तें लागू<sup>1</sup> | [Sigma गाइड](SIGMA.md) |
| **Cosmos2** | 2-14B | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | हाँ<sup>9</sup> | [Cosmos2 गाइड](COSMOS2IMAGE.md) |
| **Cosmos3** | 4-65B | [OpenMDW 1.1](https://github.com/OpenMDW/openmdw/blob/main/1.1/LICENSE.OpenMDW-1.1) | हाँ | [Cosmos3 गाइड](COSMOS3.hi.md) |
| **OmniGen** | 3.8B | [MIT](https://opensource.org/license/mit) | हाँ | [OmniGen गाइड](OMNIGEN.md) |
| **Qwen Image 2.1 / Qwen Image** | 7B / 20B | [Qwen Research](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) (2.1) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (पुराने) | 2.1: गैर-व्यावसायिक; पुराने: हाँ | [2.1](QWEN_IMAGE_2-1.hi.md) · [v1.0 / v2.0](QWEN_IMAGE.hi.md) |
| **LongCat Image** | 6B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [LongCat गाइड](LONGCAT_IMAGE.md) |
| **Kandinsky 5** | - | [MIT](https://opensource.org/license/mit) | हाँ | [Kandinsky गाइड](KANDINSKY5_IMAGE.md) |

### U‑Net

| मॉडल | पैरामीटर | लाइसेंस | व्यावसायिक उपयोग की अनुमति | गाइड |
| ------- | ------------ | --- | :---: | ------- |
| **Stable Diffusion XL** | 3.5B | [OpenRAIL++](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) | शर्तें लागू<sup>1</sup> | [SDXL गाइड](SDXL.md) |
| **Kolors** | 5B | [Kwai Kolors License](https://huggingface.co/terminusresearch/kwai-kolors-1.0/blob/main/MODEL_LICENSE) | Abandonware<sup>7</sup> | [Kolors गाइड](KOLORS.md) |
| **Stable Cascade** | - | [Stable Cascade NC Community](https://huggingface.co/stabilityai/stable-cascade/blob/main/LICENSE) | Abandonware<sup>7</sup> | [Cascade गाइड](STABLE_CASCADE_C.md) |

### छवि संपादन

| मॉडल | लाइसेंस | व्यावसायिक उपयोग की अनुमति | गाइड |
| ------- | --- | :---: | ------- |
| **Qwen Edit** | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Qwen Edit गाइड](QWEN_EDIT.md) |
| **LongCat Edit** | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [LongCat Edit गाइड](LONGCAT_EDIT.md) |

## वीडियो मॉडल

| मॉडल | पैरामीटर | लाइसेंस | व्यावसायिक उपयोग की अनुमति | गाइड |
| ------- | ------------ | --- | :---: | ------- |
| **Wan Video** | 1.3-14B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Wan गाइड](WAN.hi.md) · [Wan 2.2 S2V](WAN_S2V.hi.md) |
| **InfiniteTalk** | 14B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [InfiniteTalk गाइड](INFINITETALK.hi.md) |
| **LTX Video** | 5B | [LTX Video OpenRAIL-M](https://huggingface.co/Lightricks/LTX-Video-0.9.5/blob/main/ltx-video-2b-v0.9.5.license.txt) | शर्तें लागू<sup>10</sup> | [LTX गाइड](LTXVIDEO.md) |
| **LTX Video 2** | 19B | [LTX-2 Community](https://ltx.io/model/license) | शर्तें लागू<sup>10</sup> | [LTX Video 2 गाइड](LTXVIDEO2.md) |
| **Cosmos3** | 4-65B | [OpenMDW 1.1](https://github.com/OpenMDW/openmdw/blob/main/1.1/LICENSE.OpenMDW-1.1) | हाँ | [Cosmos3 गाइड](COSMOS3.hi.md) |
| **Hunyuan Video** | 8.3B | [Tencent Hunyuan Community](https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE) | शर्तें लागू<sup>11</sup> | [Hunyuan गाइड](HUNYUANVIDEO.md) |
| **MiniMax H3** | 33B | [MiniMax H3 Community](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) | शर्तें लागू<sup>12</sup> | [MiniMax H3 गाइड](MINIMAX_H3.hi.md) |
| **Sana Video** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | हाँ | [Sana Video गाइड](SANAVIDEO.md) |
| **Kandinsky 5 Video** | - | [MIT](https://opensource.org/license/mit) | हाँ | [Kandinsky Video गाइड](KANDINSKY5_VIDEO.md) |
| **LongCat Video** | - | [MIT](https://opensource.org/license/mit) | हाँ | [LongCat Video गाइड](LONGCAT_VIDEO.md) |
| **LongCat Video Edit** | - | [MIT](https://opensource.org/license/mit) | हाँ | [LongCat Video Edit गाइड](LONGCAT_VIDEO_EDIT.md) |

**लाइसेंस नोट्स:** व्यावसायिक उपयोग की स्थिति model weights, derivative checkpoints, fine-tunes, और hosted model use को कवर करती है। Generated outputs के अधिकार अलग हो सकते हैं; commercial deployment से पहले linked license text पढ़ें।

<sup>1</sup> OpenRAIL-style licenses आम तौर पर commercial use की अनुमति देती हैं, लेकिन usage restrictions model और derivatives के साथ बनी रहती हैं।

<sup>2</sup> Stability AI Community License revenue threshold से नीचे qualify करने वाले users के लिए उपलब्ध है; बड़े commercial use के लिए Stability enterprise terms चाहिए।

<sup>3</sup> Flux.1 flavour के अनुसार बदलता है: Schnell और LibreFlux Apache-2.0 हैं, जबकि Dev, Krea, और Kontext BFL non-commercial terms का उपयोग करते हैं; commercial use से पहले FluxBooru upstream metadata देखें।

<sup>4</sup> Flux.2 flavour के अनुसार बदलता है: Klein 4B Apache-2.0 है, जबकि Dev और Klein 9B BFL non-commercial terms का उपयोग करते हैं।

<sup>5</sup> Public non-commercial model terms अलग license के बिना weights, derivative checkpoints, या hosted model services के commercial use की अनुमति नहीं देते।

<sup>6</sup> Krea 2 Community License revenue cap (annual revenue $1M से कम) और safety/filtering requirements के तहत commercial use की अनुमति देती है; अन्यथा enterprise license चाहिए।

<sup>7</sup> Abandonware का मतलब है कि original vendor ने model को effectively पीछे छोड़ दिया है और permission लेने का reliable path नहीं है; end users को तय करना होगा कि यह risk स्वीकार्य है या नहीं।

<sup>8</sup> AuraFlow Apache-2.0 upstream flavours और अलग custom license वाले Pony flavour को support करता है; selected flavour देखें।

<sup>9</sup> NVIDIA Open Model License commercial use की अनुमति देती है, लेकिन agreement, acceptable-use, और export-control terms शामिल हैं।

<sup>10</sup> LTX Video 0.9.5 OpenRAIL-M का उपयोग करता है; LTX Video 2 commercial use के लिए revenue threshold वाले LTX community terms का उपयोग करता है।

<sup>11</sup> Tencent Hunyuan Community License में territorial exclusions और बहुत बड़े services के लिए commercial threshold शामिल है।

<sup>12</sup> MiniMax H3 Community License standard applicable territory से United States, European Union, United Kingdom, और South Korea को बाहर रखती है; उन territories में separate authorization चाहिए।


## ऑडियो मॉडल

| मॉडल | आकार / संस्करण | गाइड |
|-------|------------------|-------|
| **ACE-Step** | 3.5B / 1.5 | [ACE-Step गाइड](ACE_STEP.md) |
| **HeartMuLa** | 3B | [HeartMuLa गाइड](HEARTMULA.md) |

## मॉडल चुनना

**नए उपयोगकर्ताओं के लिए:**

- उच्च गुणवत्ता वाली इमेज जनरेशन के लिए **Flux.1** से शुरू करें
- मेमोरी आवश्यकता घटाने के लिए **LoRA** प्रशिक्षण का उपयोग करें

**प्रोडक्शन के लिए:**

- व्यापक संगतता के लिए **SD3** या **SDXL**
- अधिकतम गुणवत्ता के लिए **Flux.2** (अधिक VRAM आवश्यक)

**वीडियो के लिए:**

- सर्वश्रेष्ठ गुणवत्ता/संसाधन संतुलन के लिए **Wan Video**
- सुपर‑रेज़ोल्यूशन के साथ I2V के लिए **Hunyuan Video**

**विशिष्ट उपयोग मामलों के लिए:**

- इमेज एडिटिंग/कंडीशनिंग के लिए **Flux Kontext**
- टेक्स्ट‑टू‑म्यूज़िक LoRA प्रशिक्षण के लिए **ACE-Step** (v1 और v1.5)
- ऑटोरिग्रेसिव टेक्स्ट‑टू‑ऑडियो के लिए **HeartMuLa**

Qwen Image 2.1 का [अलग क्विकस्टार्ट](QWEN_IMAGE_2-1.hi.md) assisted REPA presets, multi-scale data, auto shift और fixed VAE बताता है। [Assistant बनाने की विधियाँ](QWEN_IMAGE_2-1.hi.md#assistant-lora) अलग प्रयोग हैं।
