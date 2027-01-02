# Guia rápido do HDiT+

HDiT+ é uma implementação de pesquisa de código aberto para gerar imagens no espaço de pixels condicionadas por texto. Nasceu do **Hourglass Diffusion Transformer** de Katherine Crowson, Stefan Andreas Baumann, Alex Birch, Tanishq Mathew Abraham, Daniel Z. Kaplan e Enrico Shippole. A arquitetura usa atenção de vizinhança nos detalhes finos, agrupa tokens para aplicar atenção global em uma grade menor e recupera os detalhes com um decodificador e uma conexão de salto. Os experimentos originais incluíram ImageNet condicionado por classe e FFHQ incondicional. [Artigo do HDiT](https://proceedings.mlr.press/v235/crowson24a.html) · [Implementação original](https://github.com/crowsonkb/k-diffusion)

O objetivo foi abrir um caminho para treinar um gerador por texto do zero com um orçamento de pesquisa. Após os testes em baixa resolução, o treinamento principal passou de 256 para 512 px e chegou a 32 H200 em quatro hosts. Um host com 8 L40S foi usado para testar edição e condicionamento por imagem. A arquitetura em ampulheta, a compilação regional e o cache local do Webshart ajudam a controlar o custo. [Checkpoint de texto para imagem](https://huggingface.co/SimpleTuner/hdit-plus-512px) · [Checkpoint de edição](https://huggingface.co/SimpleTuner/hdit-plus-512px-edit)

## Modelo e treinamento

- **Flow matching em RGB.** O denoiser recebe patches RGB ruidosos e estima o RGB limpo. No treinamento, o SimpleTuner converte a estimativa em velocidade para calcular a perda de flow matching. O amostrador Euler do Skrample usa diretamente a previsão de RGB limpo após o guidance, nos níveis de ruído definidos pelo deslocamento do cronograma. Os estágios finos usam patches de 4×4 e atenção de vizinhança. A fusão de 2×2 reduz a contagem de tokens no gargalo a um quarto. Use dimensões divisíveis por 8.
- **Dois codificadores de texto congelados.** SigLIP 2 So400m Long e UMT5 Base oferecem até 256 e 512 tokens. As variantes atuais projetam separadamente as ativações mascaradas da penúltima camada, concatenam os tokens e usam atenção cruzada em todos os blocos. Em legendas JSON, SigLIP recebe `high_level_description` e UMT5 recebe um objeto JSON que cabe em 512 tokens. O treinamento pode omitir um dos fluxos. A variante `256px` usa dropout da legenda inteira para CFG. [SigLIP Long](https://huggingface.co/fancyfeast/so400m-long) · [UMT5 Base](https://huggingface.co/google/umt5-base)
- **Loops no gargalo.** `hdit_coarse_loops: 2` executa os mesmos pesos duas vezes. O decodificador compartilhado supervisiona cada passagem durante o treinamento. A amostragem decodifica a última. Os loops acrescentam computação com a mesma contagem de parâmetros. [Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)
- **Atenção ao texto na H100 SXM.** Em lotes BF16 compatíveis com 32 imagens por GPU e 768 posições de texto, `kohaku-fa-auto` agrupa os tokens visíveis e ignora os blocos totalmente mascarados. Um modelo professor com dois loops e 16 blocos no gargalo pode reutilizar as chaves e os valores do texto na mesma passagem sem gradientes. Isso usa mais 2,25 GiB de memória da GPU. O modelo aluno recalcula essas projeções a cada loop.
- **iREPA.** Um projetor alinha espacialmente os recursos de um bloco central com os recursos de RGB limpo extraídos pelo DINOv2 congelado. [Artigo do iREPA](https://arxiv.org/abs/2512.10794) · [Guia](../experimental/IREPA.md)
- **Explorative Modeling (XM).** Os experimentos de edição usaram dois ruídos candidatos por imagem no mesmo timestep. O treinamento escolhe a menor perda e reutiliza a escolha nas perdas intermediárias. A amostragem segue com Euler. [Artigo de XM](https://arxiv.org/abs/2607.27372) · [Guia](../experimental/EXPLORATION_MODELING.md)
- **Otimização e edição.** A receita usa inicialização µP, AdamW BF16 compensado, EMA e compilação regional. A variante de edição acrescenta uma projeção inicializada em zero para a referência RGB alinhada. A variante `128px-edit-dca` também mistura atualizações recentes de camadas na atenção da imagem. [DeepCrossAttention](https://arxiv.org/abs/2502.06785)

## Especialistas de remoção de ruído

O checkpoint MoE de 512px encaminha cada imagem para um de dez modelos HDiT+ completos. O roteador parte dos nove níveis de ruído em `expert_sigma_boundaries` e usa os embeddings de SigLIP e UMT5 com suas máscaras para escolher a faixa atual ou uma vizinha. Durante o treinamento, um especialista vizinho também processa a mesma imagem ruidosa em 5% dos exemplos. Os erros de reconstrução supervisionam o roteador. As duas avaliações de CFG usam o especialista escolhido pelo prompt positivo.

Este checkpoint define `near_clean_probability` como 0.1. Com o amostrador de fluxo padrão, 10% das amostras vêm de uma distribuição uniforme abaixo do primeiro limite (σ = 0.25). O exemplo abaixo carrega os pesos diretos ou EMA.

```python
import torch
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel

repo = "SimpleTuner/hdit-plus-512px-moe-10e"
denoiser = HDiTPlusTransformer2DModel.from_pretrained(repo, subfolder="transformer_ema", torch_dtype=torch.bfloat16)
```

**Inferência em Macs com Apple silicon.** Use `denoiser.eval().to("mps")`, mova os tensores de entrada para `"mps"` e chame o modelo dentro de `torch.inference_mode()` ou `torch.no_grad()`. O HDiT+ usa Metal para a atenção local e combina operações adicionais em tensores FP32 com dimensões compatíveis. O treinamento ainda requer CUDA e KohakuFA-CuTe.

## Iniciar o treinamento completo

Use uma versão do SimpleTuner com HDiT+, um ambiente CUDA compatível com a atenção de vizinhança KohakuFA-CuTe e Webshart 0.9.10 ou posterior em cada worker. O exemplo inicializa o denoiser do zero e carrega os codificadores e o DINOv2. Ele treina a arquitetura `256px` com área alvo de 512 px. Ajuste `train_batch_size` e os processos ao hardware disponível. [Instalação](../INSTALL.md) · [Treinamento distribuído](../DISTRIBUTED.pt-BR.md#webshart-cache-and-startup)

```bash
python -m pip install "webshart[hub]>=0.9.10"
simpletuner train example=hdit_plus/256px/default/public-webshart-full
```

Use `simpletuner examples copy hdit_plus/256px/default/public-webshart-full --dest config` para editar `config.json` e `multidatabackend.json` antes de iniciar. Para treinamento gerenciado, registre os workers e escolha o exemplo no orquestrador. [API de treinamento](../api/TUTORIAL.md)

A receita usa amostragem sequencial por shard e computa os embeddings de texto durante o treinamento. Os datasets compatíveis preparam metadados por janelas, com duração definida em passos. Ela usa dois loops, iREPA e EMA, valida a cada 1.000 passos e salva checkpoints a cada 10.000. Para testar XM, use `xm_enabled: true`, `xm_training_target: "noise"` e `xm_candidate_count: 2`, ajustando o lote ao custo extra. O cache de shards dispõe de 576 GiB por host no exemplo. Ajuste o espaço de acordo com os shards. Só o LAION Aesthetics usa recorte quadrado central.

Com `dataloader_prefetch` ativado, o HDiT+ prepara os pixels RGB sem recorte em uma thread da CPU enquanto o acelerador codifica as legendas. Isso se aplica a conjuntos de imagens que codificam as legendas a cada lote e não usam imagens de condicionamento.

## Checkpoints de pixel art

Use um checkpoint de texto para imagem treinado com um inteiro positivo `pixel_size` na configuração do transformer. O valor 4 representa células de 4×4 pixels RGB. Inclua `pixel_size` nos metadados de cada imagem. Se faltar, o carregador pode inferir o tamanho de uma grade nítida. Use recortes na escala original ou imagens já no tamanho de destino. As duas dimensões devem ser divisíveis por 8 e pelo tamanho da célula. Este modo exclui referências RGB.

O treinamento penaliza variações de cor dentro das células e preserva a previsão original. Use `"pipeline_options": {"pixel_size": 4}` em um prompt de validação para alterar o padrão do checkpoint. O pipeline calcula a média de cada célula após a última etapa de amostragem. Adicione `"enforce_pixel_grid": false` em `pipeline_options` para ver o resultado sem a média.

## Datasets

As imagens e os índices Webshart do exemplo são públicos no Hugging Face. Confira os termos de cada fonte.

| Dataset | Fonte das imagens | Índice Webshart |
| --- | --- | --- |
| Midjourney V6 Recap | [Photoroom/midjourney-v6-recap](https://huggingface.co/datasets/Photoroom/midjourney-v6-recap) | [webshart/midjourney-v6-recap-metadata](https://huggingface.co/datasets/webshart/midjourney-v6-recap-metadata) |
| DALL·E 3 High Quality Captions | [ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions](https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions) | [webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata](https://huggingface.co/datasets/webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata) |
| CC12M structured captions | [laion/conceptual-captions-12m-webdataset](https://huggingface.co/datasets/laion/conceptual-captions-12m-webdataset) | [webshart/cc12m-structured-captions](https://huggingface.co/datasets/webshart/cc12m-structured-captions) |
| e621 2024 WebP | [NebulaeWis/e621-2024-webp-4Mpixel](https://huggingface.co/datasets/NebulaeWis/e621-2024-webp-4Mpixel) | [webshart/e621-2024-webp-4Mpixel-webshart-indices](https://huggingface.co/datasets/webshart/e621-2024-webp-4Mpixel-webshart-indices) |
| Terminus Photo Aesthetics | [webshart/terminusresearch-photo-aesthetics](https://huggingface.co/datasets/webshart/terminusresearch-photo-aesthetics) | Imagens e metadados |
| Terminus Photo Anatomy | [webshart/terminusresearch-photo-anatomy](https://huggingface.co/datasets/webshart/terminusresearch-photo-anatomy) | Imagens e metadados |
| LAION Aesthetics 512 | [limingcv/LAION_Aesthetics_512](https://huggingface.co/datasets/limingcv/LAION_Aesthetics_512) | [webshart/LAION_Aesthetics_512-metadata](https://huggingface.co/datasets/webshart/LAION_Aesthetics_512-metadata) |

O treinamento H200 também usou uma captura de imagens do [DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) recaptionado em S3 privado. O exemplo público requer shards de imagens disponíveis para download e exclui DataComp. A edição incluiu [ScaleEdit-12M](https://huggingface.co/datasets/InternVL-U/ScaleEdit-12M) com [metadados](https://huggingface.co/datasets/webshart/ScaleEdit-12M-metadata), [MultiGen depth](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth), [DW Pose](https://huggingface.co/datasets/dimitribarbot/dw_pose_controlnet), [OpenPose](https://huggingface.co/datasets/raulc0399/open_pose_controlnet) e uma conversão local de [Danbooru OpenPose](https://huggingface.co/datasets/heziiiii/danbooru_openpose). Esses datasets exigem uma variante de edição e pares alinhados.
