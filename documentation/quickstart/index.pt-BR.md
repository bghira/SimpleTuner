# Guias de Modelos

[Exemplos de treinamento](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/README.pt-BR.md) — Os exemplos seguem `model_family/model_flavour/vram/recipe`. Escolha a família, a variante e uma faixa de memória como `24g`, `48g` ou `80g`. A faixa de VRAM `default` não define uma capacidade específica; a variante `default` usa o padrão configurado pelo modelo. Uma faixa como `8x80g` exige oito GPUs com 80 GB cada.

No criador de ambientes e no assistente de configuração da WebUI, selecione primeiro a família. O seletor mostra somente receitas dessa família. Alterar a família limpa a seleção anterior.


Guias passo a passo para treinar cada arquitetura de modelo suportada.

## Modelos de linguagem

- **[Qwen4-35B-A3B](QWEN4.pt-BR.md)** — Treine uma LoRA, avalie textos reservados e faça inferência com o adaptador PEFT exportado · [Otimize o desempenho](QWEN4.pt-BR.md#performance-tuning) · [8K em H100 e H200](QWEN4.pt-BR.md#checkpointing-8k)

## Modelos de decisão

- **[Clef-2](CLEF2.pt-BR.md)** — Treine a cabeça de decisão conjunta ou adaptadores do Qwen4 e avalie os registros reservados.

## Modelos de Imagem

### Flow Matching

| Modelo | Parâmetros | Licença | Permite uso comercial | Guia |
| ------- | ------------ | --- | :---: | ------ |
| **MiniMax H3 Image** | 33.1B | [MiniMax H3 Image Community](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) | [License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) | [H3 Image](MINIMAX_H3.md) |
| **Flux.1** | 12B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Condições aplicáveis<sup>3</sup> | [Guia Flux.1](FLUX.md) |
| **Flux.2** | 32B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Condições aplicáveis<sup>4</sup> | [Guia Flux.2](FLUX2.md) |
| **FLUX.3 Image Klein** | 5.6B | [FLUX [Kom]munity](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE) | Aplicam-se condições | [FLUX.3 Image Klein](FLUX3_IMAGE.pt-BR.md) |
| **HDiT+** | 141M (`256px`) | Consulte o Hub | Consulte o cartão | [HDiT+](HDIT_PLUS.pt-BR.md) |
| **MOSS-Image** | 5B | [Apache-2.0](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/LICENSE) | Sim | [MOSS-Image](MOSS_IMAGE.pt-BR.md) |
| **Flux Kontext** | 12B | [BFL Non-Commercial](https://bfl.ai/legal/non-commercial-license-terms) | Não<sup>5</sup> | [Guia Kontext](FLUX_KONTEXT.md) |
| **Chroma** | 8.9B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Chroma](CHROMA.md) |
| **Stable Diffusion 3** | 2-8B | [Stability AI Community](https://stability.ai/license) | Condições aplicáveis<sup>2</sup> | [Guia SD3](SD3.md) |
| **Auraflow** | 6.8B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) / [Pony License](https://huggingface.co/purplesmartai/pony-v7-base/blob/main/LICENSE) | Condições aplicáveis<sup>8</sup> | [Guia Auraflow](AURAFLOW.md) |
| **Sana** | 0.6-4.8B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Sana](SANA.md) |
| **Lumina2** | 2B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Lumina2](LUMINA2.md) |
| **HiDream** | 17B MoE | [MIT](https://opensource.org/license/mit) | Sim | [Guia HiDream](HIDREAM.md) |
| **Z-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Z-Image](ZIMAGE.md) |
| **Krea2** | - | [Krea 2 Community](https://www.krea.ai/krea-2-licensing) | Sim<sup>6</sup> | [Guia Krea2](KREA2.pt-BR.md) |
| **Mage-Flow** | 4B | [MIT](https://opensource.org/license/mit) | Sim | [Guia Mage-Flow](MAGEFLOW.pt-BR.md) |
| **Boogu-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Boogu-Image](BOOGU_IMAGE.pt-BR.md) |
| **zlab i1** | 3B | [MIT](https://opensource.org/license/mit) | Sim | [Guia zlab i1](ZLAB_i1.pt-BR.md) |
| **Solstice** | 62M | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Solstice](SOLSTICE.pt-BR.md) |
| **Ideogram 4.6** | 9B | [Ideogram 4.6 Non-Commercial](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) | Não<sup>5</sup> | [Ideogram 4.6 Dev](IDEOGRAM4.pt-BR.md) |
| **Ideogram 4.0** | 9B | [Ideogram 4 Non-Commercial](https://huggingface.co/ideogram-ai/ideogram-4-nf4/blob/main/LICENSE.md) | Não<sup>5</sup> | [Guia do Ideogram 4.0](IDEOGRAM4.pt-BR.md#ideogram-40) |
| **ERNIE-Image** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia ERNIE](ERNIE.md) |

### DiT / Transformador

| Modelo | Parâmetros | Licença | Permite uso comercial | Guia |
| ------- | ------------ | --- | :---: | ------ |
| **PixArt Sigma** | 0.6-0.9B | [OpenRAIL++](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) | Condições aplicáveis<sup>1</sup> | [Guia Sigma](SIGMA.md) |
| **Cosmos2** | 2-14B | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | Sim<sup>9</sup> | [Guia Cosmos2](COSMOS2IMAGE.md) |
| **Cosmos3** | 4-65B | [OpenMDW 1.1](https://github.com/OpenMDW/openmdw/blob/main/1.1/LICENSE.OpenMDW-1.1) | Sim | [Guia Cosmos3](COSMOS3.pt-BR.md) |
| **OmniGen** | 3.8B | [MIT](https://opensource.org/license/mit) | Sim | [Guia OmniGen](OMNIGEN.md) |
| **Qwen Image 2.1 / Qwen Image** | 7B / 20B | [Qwen Research](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) (2.1) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (anteriores) | 2.1: não comercial; anteriores: sim | [2.1](QWEN_IMAGE_2-1.pt-BR.md) · [v1.0 / v2.0](QWEN_IMAGE.pt-BR.md) |
| **LongCat Image** | 6B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia LongCat](LONGCAT_IMAGE.md) |
| **Kandinsky 5** | - | [MIT](https://opensource.org/license/mit) | Sim | [Guia Kandinsky](KANDINSKY5_IMAGE.md) |

### U-Net

| Modelo | Parâmetros | Licença | Permite uso comercial | Guia |
| ------- | ------------ | --- | :---: | ------ |
| **Stable Diffusion XL** | 3.5B | [OpenRAIL++](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) | Condições aplicáveis<sup>1</sup> | [Guia SDXL](SDXL.md) |
| **Kolors** | 5B | [Kwai Kolors License](https://huggingface.co/terminusresearch/kwai-kolors-1.0/blob/main/MODEL_LICENSE) | Abandonware<sup>7</sup> | [Guia Kolors](KOLORS.md) |
| **Stable Cascade** | - | [Stable Cascade NC Community](https://huggingface.co/stabilityai/stable-cascade/blob/main/LICENSE) | Abandonware<sup>7</sup> | [Guia Cascade](STABLE_CASCADE_C.md) |

### Edição de Imagem

| Modelo | Licença | Permite uso comercial | Guia |
| ------- | --- | :---: | ------ |
| **Qwen Edit** | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Qwen Edit](QWEN_EDIT.md) |
| **LongCat Edit** | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia LongCat Edit](LONGCAT_EDIT.md) |

## Modelos de Vídeo

| Modelo | Parâmetros | Licença | Permite uso comercial | Guia |
| ------- | ------------ | --- | :---: | ------ |
| **Wan Video** | 1.3-14B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Wan](WAN.pt-BR.md) · [Wan 2.2 S2V](WAN_S2V.pt-BR.md) |
| **InfiniteTalk** | 14B | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia InfiniteTalk](INFINITETALK.pt-BR.md) |
| **LTX Video** | 5B | [LTX Video OpenRAIL-M](https://huggingface.co/Lightricks/LTX-Video-0.9.5/blob/main/ltx-video-2b-v0.9.5.license.txt) | Condições aplicáveis<sup>10</sup> | [Guia LTX](LTXVIDEO.md) |
| **LTX Video 2** | 19B | [LTX-2 Community](https://ltx.io/model/license) | Condições aplicáveis<sup>10</sup> | [Guia LTX Video 2](LTXVIDEO2.md) |
| **Cosmos3** | 4-65B | [OpenMDW 1.1](https://github.com/OpenMDW/openmdw/blob/main/1.1/LICENSE.OpenMDW-1.1) | Sim | [Guia Cosmos3](COSMOS3.pt-BR.md) |
| **Hunyuan Video** | 8.3B | [Tencent Hunyuan Community](https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE) | Condições aplicáveis<sup>11</sup> | [Guia Hunyuan](HUNYUANVIDEO.md) |
| **MiniMax H3** | 33B | [MiniMax H3 Community](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) | Condicoes aplicaveis<sup>12</sup> | [Guia MiniMax H3](MINIMAX_H3.pt-BR.md) |
| **Sana Video** | - | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Sim | [Guia Sana Video](SANAVIDEO.md) |
| **Kandinsky 5 Video** | - | [MIT](https://opensource.org/license/mit) | Sim | [Guia Kandinsky Video](KANDINSKY5_VIDEO.md) |
| **LongCat Video** | - | [MIT](https://opensource.org/license/mit) | Sim | [Guia LongCat Video](LONGCAT_VIDEO.md) |
| **LongCat Video Edit** | - | [MIT](https://opensource.org/license/mit) | Sim | [Guia LongCat Video Edit](LONGCAT_VIDEO_EDIT.md) |

**Notas de licença:** O status de uso comercial cobre pesos do modelo, checkpoints derivados, fine-tunes e uso de modelo hospedado. Os direitos sobre saídas geradas podem diferir; leia o texto da licença vinculada antes de uma implantação comercial.

<sup>1</sup> Licenças estilo OpenRAIL geralmente permitem uso comercial com restrições de uso que continuam aplicáveis ao modelo e seus derivados.

<sup>2</sup> A Stability AI Community License está disponível para usuários qualificados abaixo do limite de receita; uso comercial maior exige termos empresariais da Stability.

<sup>3</sup> Flux.1 varia por flavour: Schnell e LibreFlux são Apache-2.0, enquanto Dev, Krea e Kontext usam termos não comerciais da BFL; revise os metadados upstream do FluxBooru antes de uso comercial.

<sup>4</sup> Flux.2 varia por flavour: Klein 4B é Apache-2.0, enquanto Dev e Klein 9B usam termos não comerciais da BFL.

<sup>5</sup> Termos públicos de modelo não comercial não permitem uso comercial de pesos, checkpoints derivados ou serviços hospedados do modelo sem uma licença separada.

<sup>6</sup> A Krea 2 Community License permite uso comercial sob seu limite de receita (menos de $1M anuais) e requisitos de segurança/filtragem; caso contrário, é necessária uma licença empresarial.

<sup>7</sup> Abandonware significa que o fornecedor original efetivamente deixou o modelo para trás e não há um caminho confiável para pedir permissão; cada usuário deve decidir se aceita esse risco.

<sup>8</sup> AuraFlow aceita flavours upstream Apache-2.0 e um flavour Pony com uma licença personalizada separada; confira o flavour selecionado.

<sup>9</sup> A NVIDIA Open Model License permite uso comercial, mas inclui termos de contrato, uso aceitável e controle de exportação.

<sup>10</sup> LTX Video 0.9.5 usa OpenRAIL-M; LTX Video 2 usa termos comunitários da LTX com limite de receita para uso comercial.

<sup>11</sup> A Tencent Hunyuan Community License inclui exclusões territoriais e um limite comercial para serviços muito grandes.

<sup>12</sup> A MiniMax H3 Community License exclui Estados Unidos, União Europeia, Reino Unido e Coreia do Sul do território aplicável padrão; esses territórios exigem autorização separada.


## Modelos de Áudio

| Modelo | Tamanho / Versão | Guia |
|-------|-------------------|------|
| **ACE-Step** | 3.5B / 1.5 | [Guia ACE-Step](ACE_STEP.md) |
| **HeartMuLa** | 3B | [Guia HeartMuLa](HEARTMULA.md) |

## Como escolher um modelo

**Para iniciantes:**

- Comece com **Flux.1** para geração de imagens de alta qualidade
- Use treinamento **LoRA** para reduzir requisitos de memória

**Para produção:**

- **SD3** ou **SDXL** para ampla compatibilidade
- **Flux.2** para máxima qualidade (requer mais VRAM)

**Para vídeo:**

- **Wan Video** para melhor equilíbrio entre qualidade e recursos
- **Hunyuan Video** para I2V com super-resolução

**Para casos específicos:**

- **Flux Kontext** para edição/condicionamento de imagens
- **ACE-Step** para treinamento LoRA de texto-para-música (v1 e v1.5)
- **HeartMuLa** para texto-para-audio autoregressivo

Qwen Image 2.1: o [guia dedicado](QWEN_IMAGE_2-1.pt-BR.md) cobre presets com assistente e REPA, multiescala, auto shift e VAE corrigido. As [receitas de criação de assistentes](QWEN_IMAGE_2-1.pt-BR.md#assistant-lora) são experimentos separados.
