# Início rápido do Ideogram 4.6 Dev

O Ideogram 4.6 Dev é o padrão de `model_family=ideogram`. Para conferir se o modelo carrega, comece com a LoRA de texto para imagem incluída. Para treinar edições, vá direto ao exemplo de dados pareados. É o mesmo checkpoint, mas as legendas e as entradas de validação são diferentes.

## 1. Escolha um checkpoint

| Variante | Pesos publicados | Configurações LoRA incluídas |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | Copie a configuração inicial e troque a variante |

Siga o [guia de instalação](../INSTALL.pt-BR.md) para o seu dispositivo. Aceite as condições de acesso da variante no Hugging Face e rode `hf auth login` na máquina que baixará os pesos.

- Use `base_model_precision=no_change` para manter os pesos publicados e `mixed_precision=bf16` no treino. Não é preciso quantizar FP8 ou NF4 uma segunda vez.
- Só os pesos BF16 do transformer ocupam cerca de 18 GiB. Ativações, VAE, codificador de texto, adaptador assistente e validação também consomem memória. Comece com lote 1 e gradient checkpointing. Os perfis de VRAM são pontos de partida, não limites medidos.
- Com pouca VRAM em CUDA, tente FP8 nativo e depois NF4. O carregador NF4 do SimpleTuner exige CUDA e bitsandbytes. Em Apple Silicon, comece com BF16. O FP8 é desquantizado no MPS e não economiza memória como em CUDA.
- Uma referência a mais aumenta a sequência. Comece com uma referência por edição e resolução 1024. Reserve espaço em disco para os caches do VAE e de texto.

## 2. Comece com uma configuração LoRA pronta

**Interface web.** Rode `simpletuner server`, abra `http://localhost:8001` e crie um ambiente a partir do exemplo PEFT LoRA de Ideogram 4.6. Selecione a variante adequada. Para edição, troque os dados de demonstração e configure a validação no mesmo ambiente.

**Linha de comando.** A partir do checkout, copie o exemplo BF16 e o dataloader compartilhado. O exemplo treina com imagens do Domokun e gera amostras de validação.

Use `simpletuner examples list` para encontrar os outros exemplos. Se você já tem um `config/config.json`, guarde-o antes de copiar.

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

Os exemplos usam `model_type=lora`, `lora_type=standard`, rank 32 e `lora_format=comfyui`. Esse formato exporta as chaves fundidas esperadas pelo ComfyUI nas três variantes. A LoRA PEFT padrão carrega o [assistente congelado do Ostris](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) por padrão e o mantém desligado na validação. Use `disable_assistant_lora=true` para pular o assistente ou `assistant_lora_path` para usar outro.

Para **texto para imagem**, aponte o dataloader para suas imagens e descreva as imagens completas nas legendas. `ideogram_auto_json=true` converte texto simples para o esquema de geração. Deixe `validation_using_datasets` desligado e escolha prompts de validação que cubram o assunto ou estilo do treino.

## 3. Monte um dataset de edição

Cada par tem a **imagem original**, a **imagem editada** que o modelo deve produzir e uma **instrução**. No exemplo, a embalagem original fica em `before`, e o rótulo corrigido, em `after`. O arquivo de texto fica junto do resultado em `after`, mas explica o que fazer com o original.

O SimpleTuner codifica a imagem original como referência e aprende a prever o alvo editado em uma saída separada. A remoção de ruído não começa a partir da imagem original, e os pixels fora da edição não ficam congelados.

```text
label-edits/
├── train/
│   ├── after/
│   │   ├── bottle-001.png
│   │   ├── bottle-001.txt
│   │   ├── bottle-002.png
│   │   └── bottle-002.txt
│   └── before/
│       ├── bottle-001.png
│       └── bottle-002.png
└── validation/
    ├── after/
    │   ├── bottle-051.png
    │   └── bottle-051.txt
    └── before/
        └── bottle-051.png
```

O par deve ter o mesmo caminho relativo, incluindo nome e extensão. `after/bottle-001.png` faz par com `before/bottle-001.png`, não com `before/bottle-001.jpg`. Repita a estrutura de subpastas. Para medir a generalização, não inclua no treino os produtos reservados para validação.

### Escolha entre referência estrita e independente

| Modo | O que o SimpleTuner faz | Quando usar |
| --- | --- | --- |
| `reference_strict` | Aplica à referência os metadados de recorte e bucket do alvo | Pares alinhados, como retoque, troca de cor, correção de rótulo ou restauração |
| `reference_loose` | Processa a referência de forma independente do recorte do alvo | Referências de assunto, produto ou estilo com enquadramento diferente |

O modo estrito preserva o alinhamento de um par **já alinhado**. Ele não ajusta fotos tiradas de ângulos diferentes. Comece com tamanho e enquadramento iguais e inspecione os recortes para garantir que o detalhe editado continua visível. O exemplo quadrado de 1024 evita dimensões incompatíveis. Em outros buckets, cada lado da referência precisa ser múltiplo de 32 **após** o pré-processamento. [Campos de condicionamento](../DATALOADER.pt-BR.md#conditioning_type).

### Ligue as pastas do antes e depois

Mantenha as opções LoRA do exemplo inicial e incorpore o bloco ao `config/config.json`. Remova o `validation_prompt` do Domokun, pois as instruções virão do conjunto reservado.

```json
{
  "data_backend_config": "config/multidatabackend.json",
  "output_dir": "output/ideogram46-label-edits",
  "ideogram_validation": true,
  "validation_using_datasets": true,
  "eval_dataset_id": "validation-edits",
  "num_eval_images": 4,
  "validation_resolution": "1024x1024",
  "validation_num_inference_steps": 12,
  "validation_seed": 42
}
```

Salve o próximo bloco como `config/multidatabackend.json`. Substitua `/datasets/label-edits` pelo caminho absoluto dos seus dados. O `conditioning_data` do **alvo** indica o dataset de referência. Na **referência**, `source_dataset_id` aponta de volta para o alvo para usar o recorte e a legenda certos. Deixe o `caption_strategy` da referência como `null`.

<details>
<summary>Dataloader completo com um conjunto de validação separado</summary>

```json
[
  {
    "id": "train-edits",
    "type": "local",
    "instance_data_dir": "/datasets/label-edits/train/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/after",
    "conditioning_data": [
      "train-references"
    ]
  },
  {
    "id": "train-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "train-edits",
    "instance_data_dir": "/datasets/label-edits/train/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/before"
  },
  {
    "id": "validation-edits",
    "type": "local",
    "dataset_type": "eval",
    "instance_data_dir": "/datasets/label-edits/validation/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/after",
    "conditioning_data": [
      "validation-references"
    ]
  },
  {
    "id": "validation-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "validation-edits",
    "instance_data_dir": "/datasets/label-edits/validation/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/before"
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/ideogram46/label-edits"
  }
]
```

</details>

O conjunto `eval` não entra no treino. Ao contrário do Kontext, aqui você deve ligar `validation_using_datasets` para validar com os pares. Coloque em `eval_dataset_id` o ID dos **alvos** de validação, não o das referências. Se ainda não tem um conjunto reservado, selecione `train-edits` temporariamente para conferir a configuração. Isso não mede a generalização.

### Escreva a instrução

Coloque uma instrução em uma linha de `after/bottle-001.txt`. Por exemplo, “Troque ‘250 ml’ por ‘330 ml’ na última linha. Mantenha a fonte, a posição, a arte do rótulo e a garrafa”. Para usar JSON, escreva o objeto `instruction_caption` em uma única linha e separe as mudanças do que deve permanecer. O 4.6 mantém instruções de edição como foram fornecidas. [Esquema oficial](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#instruction-caption-schema).

- **Edições precisas.** Use pares com a mudança pedida e seus efeitos naturais, como uma sombra. Evite diferenças não intencionais de recorte, exposição ou compressão.
- **Mais de uma referência.** Acrescente IDs a `conditioning_data` e use `conditioning_multidataset_sampling=combined` quando a instrução depender de todas. Ponha primeiro a imagem a editar, use arquivos correspondentes em todas as pastas e indique cada referência pela posição no texto. Use `reference_loose` para uma referência auxiliar com outro enquadramento. No modo combinado, a legenda fica no alvo.
- **Restauração.** Se você só tem imagens nítidas, incorpore este bloco ao alvo de treino **em vez de** ligar uma referência pronta. O SimpleTuner cria e grava as versões desfocadas na inicialização, e as originais continuam sendo os alvos. Use uma instrução como “Remova o desfoque sem mudar o conteúdo”. Guarde pares distintos para validar. [Outros geradores de condicionamento](../CONTROLNET.pt-BR.md).

```json
{
  "conditioning": [
    {
      "type": "superresolution",
      "blur_type": "gaussian",
      "blur_radius": 3.0,
      "add_noise": false
    }
  ]
}
```

## 4. Treine e confira a validação

```bash
simpletuner train
```

A primeira execução prepara metadados, latentes do VAE e embeddings de texto antes de treinar. Separe os caches de antes e depois e os de treino e validação. Não reutilize caches de 4.0 nem retome um treino de 4.0 com 4.6. A normalização mudou.

Nos modelos oficiais 4.6 da branch `main`, o SimpleTuner carrega um componente de projeção separado ([BF16](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-bf16) / [FP8](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-fp8) / [NF4](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-nf4)) antes de gravar o cache. Assim, projeta as 13 camadas do Qwen sem baixar um fragmento do transformer. Checkpoints personalizados do 4.6 e outras revisões usam seus próprios pesos de projeção.

A projeção reduz as características por token de 53.248 para 4.608. Em BF16, uma legenda de 512 tokens ocupa cerca de 4,5 MiB com projeção ou 104 MiB sem ela. Use `--text_embed_full_cache` para manter as características originais. O SimpleTuner também as preserva ao treinar o codificador de texto ou aplicar LoRA a `llm_cond_norm` ou `llm_cond_proj`.

A chave do cache inclui a origem e a revisão da projeção. A primeira execução após a atualização recria as entradas projetadas antigas do 4.6.

No SimpleTuner, a amostragem do 4.6 não usa CFG. Comece com 12 passos de validação. Deixe de fora prompts negativos, o expansor de prompts do 4.0 e o transformer incondicional. Compare checkpoints com os mesmos pares, seed e resolução. Veja a referência, o alvo e o resultado lado a lado. Confira tanto o que mudou quanto o que deveria permanecer.

### O que ajustar depois do primeiro treino

Mantenha rank 32 e a taxa de aprendizado do exemplo para a primeira comparação. Salve e examine um checkpoint inicial antes de estender o treino. Se as edições saírem fracas, confira primeiro o alinhamento dos pares e as instruções. Se um checkpoint tardio editar melhor, mas redesenhar áreas não pedidas, compare-o com um anterior nos mesmos produtos reservados antes de aumentar o rank ou treinar mais.

### Snapback na inferência

A validação do SimpleTuner mostra a saída bruta. A implementação oficial e o fluxo de edição do ComfyUI também podem usar **Snapback**. Ele compara a saída decodificada com a primeira referência e repõe pixels originais em regiões que pouco mudaram. Isso ajuda em edições locais sucessivas, mas pode desfazer uma mudança sutil de cor ou estilo. Compare a base e a LoRA sem Snapback antes de testá-lo. [Comportamento oficial do Snapback](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md#keeping-unedited-pixels-exact-snapback).

## 5. Resolução de problemas

| Sintoma | O que conferir primeiro |
| --- | --- |
| Referência ausente ou amostras parecem de texto para imagem | Confira nomes, extensões, caminhos relativos, `conditioning_data`, `source_dataset_id` e as duas opções de validação do exemplo. |
| A edição muda a posição ou o enquadramento | Confira o alinhamento inicial e o recorte compartilhado. Use modo estrito para pares já alinhados. |
| Falta de memória antes do primeiro passo | Tente `offload_during_startup=true`. Se faltar durante o treino, reduza o número de referências ou a resolução, ou troque para pesos quantizados. |
| Texto pequeno ou retoque fino desaparece | Confira se o detalhe fica visível no recorte e na resolução de treino. Examine a saída sem Snapback. |
| A validação não roda | Ligue `ideogram_validation=true`, use um intervalo positivo em `validation_steps` e confira no log quantos pares foram encontrados. |

## Ideogram 4.0

Use `model_flavour=fp8` ou `model_flavour=nf4` para continuar com 4.0. Sem variante explícita, um repositório oficial de 4.0 também seleciona a variante legada. Defina a variante para checkpoints 4.0 personalizados. O 4.0 só faz texto para imagem, pode usar cache de texto projetado e não carrega o assistente do 4.6. O expansor de prompts e o CFG assimétrico são específicos do 4.0.
