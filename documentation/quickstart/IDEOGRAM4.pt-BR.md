# Início rápido do Ideogram 4.6 Dev

O Ideogram 4.6 Dev é o checkpoint padrão de `model_family=ideogram`. A versão BF16 (`model_flavour=4.6`) aceita treinamento de texto para imagem e referências opcionais. Aceite o acesso ao repositório do Hugging Face da variante que usar.

## Iniciar o treinamento

Instale o SimpleTuner com o [guia de instalação](../INSTALL.pt-BR.md). Em um clone do repositório, copie a configuração inicial BF16 e o dataloader compartilhado antes de iniciar o treinamento. O exemplo usa o dataset de demonstração Domokun e habilita a validação.

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

## Checkpoints e configurações incluídas

| Variante | Pesos publicados | Configurações LoRA incluídas |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | Use a configuração inicial BF16 e altere a variante |

Mantenha `base_model_precision=no_change` para carregar os pesos publicados e `mixed_precision=bf16` para treinar. Só os pesos BF16 do transformer ocupam cerca de 18 GiB, sem contar ativações, assistente, codificação de texto ou validação. Comece com lote 1 e checkpointing de gradientes. Os perfis de VRAM são pontos de partida, não mínimos medidos para 4.6. Em CUDA, use FP8 ou NF4 nativo se precisar economizar memória. NF4 requer CUDA e bitsandbytes. No Apple Silicon, use BF16. O MPS desquantiza FP8 no carregamento, sem economia de memória do modelo.

## LoRA e validação

Os exemplos usam PEFT LoRA padrão e exportam chaves fundidas para o ComfyUI com `lora_format=comfyui`. Os alvos incluem QKV fundido, saída da atenção e projeções feed-forward. No treinamento LoRA padrão, as três variantes 4.6 carregam [Ostris Ideogram 4.6](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) como assistente congelado. Use `disable_assistant_lora=true` para não baixar nem carregar o assistente, ou `assistant_lora_path` para escolher outro adaptador. O assistente fica desativado na validação por padrão.

Use `ideogram_validation=true` para gerar amostras e comece com `validation_num_inference_steps=12`. O Ideogram 4.6 não usa CFG, prompts negativos ou um transformer incondicional separado. Mantenha o expansor de prompts do 4.0 desativado.

## Legendas, referências e caches

Para texto para imagem, use suas próprias legendas ou adapte o [dataloader incluído](https://github.com/bghira/SimpleTuner/blob/main/simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json). Com `ideogram_auto_json=true`, o texto simples é convertido para o esquema JSON do Ideogram. As legendas estruturadas podem incluir `high_level_description`, `style_description` e `compositional_deconstruction` com fundo e elementos. Sem datasets de referência, o mesmo modelo treina de texto para imagem.

Para treinar edição, vincule um ou mais datasets de condicionamento ao dataset alvo com `conditioning_data` e faça o pareamento pelo nome do arquivo. Use `reference_strict` para recortes alinhados e `reference_loose` para proporções diferentes. Após o pré-processamento, as dimensões devem ser múltiplos de 32 pixels. Escreva as instruções de edição nas legendas alvo. Elas são preservadas, inclusive JSON com `instruction_caption`. Defina `validation_using_datasets=true` para validar referências pareadas ou forneça imagens na biblioteca de prompts. Consulte o [guia do dataloader](../DATALOADER.pt-BR.md).

Para migrar do 4.0, use novos diretórios de cache e saída. O VAE do 4.6 usa outra normalização de latentes. O cache de texto guarda as características de 13 camadas do Qwen, sem projeção ou preenchimento. Uma legenda de 512 tokens ocupa cerca de 104 MiB antes da serialização. Os exemplos usam `cache/vae/ideogram46` e `cache/text/ideogram46`. Inicie um novo treinamento em vez de retomar com um checkpoint ou adaptador do 4.0.

## Ideogram 4.0

Use `model_flavour=fp8` ou `model_flavour=nf4` para continuar com o Ideogram 4.0. Um repositório oficial do 4.0 também seleciona a variante antiga quando nenhuma é indicada. Para um checkpoint personalizado do 4.0, defina a variante explicitamente. O 4.0 só aceita texto para imagem, pode usar cache de texto projetado e não carrega o assistente do 4.6. CFG, `ideogram_load_unconditional_transformer` e o expansor de prompts são específicos do 4.0.
