# Opcoes do script de treinamento SimpleTuner

## Visao geral

Este guia fornece uma explicacao amigavel das opcoes de linha de comando disponiveis no script `train.py` do SimpleTuner. Essas opcoes oferecem alto grau de customizacao, permitindo treinar seu modelo conforme suas necessidades.

### Gastos na nuvem

Defina o limite compartilhado com `simpletuner cloud cost-limit set --provider vast --amount 50 --period monthly --action block`. Para o Replicate, use `--provider replicate`. Adicione `--stop-running` com `--action block` somente se aceitar interromper o treinamento. Consulte os [limites de gastos](experimental/cloud/README.md#spending-limits).

### Opções do servidor Kubeflow para GPU única

A integração opcional com o Kubeflow delega a admissão de GPU ao Kueue e cria Workers de uso único por meio do Kubeflow Trainer. Instale com `pip install 'simpletuner[kubernetes]'` e execute o Servidor dentro do cluster:

```bash
simpletuner server --mode trainer --kubeflow \
  --kubeflow-namespace training \
  --kubeflow-runtime simpletuner-worker \
  --kubeflow-queue gpu-training \
  --kubeflow-worker-image registry.example.com/simpletuner:latest \
  --kubeflow-orchestrator-url http://simpletuner-server.training.svc:8001
```

`--kubeflow-poll-interval` controla a reconciliação do TrainJob e tem padrão de cinco segundos. O administrador do cluster fornece o TrainingRuntime, a fila do Kueue, as permissões de ServiceAccount, a configuração de pull de imagem e o armazenamento compartilhado de modelos/dados.

### Formato do arquivo de configuracao JSON

O nome esperado do arquivo JSON e `config.json` e os nomes das chaves sao os mesmos dos `--argumentos` abaixo. O prefixo `--` nao e necessario no arquivo JSON, mas pode ser mantido.

Procurando exemplos prontos? Veja os presets selecionados em [simpletuner/examples/README.md](https://github.com/bghira/SimpleTuner/blob/main/simpletuner/examples/README.pt-BR.md).

### Script de configuracao facil (***RECOMENDADO***)

O comando `simpletuner configure` pode ser usado para configurar um arquivo `config.json` com valores padrao quase ideais.

#### Modificando configuracoes existentes

O comando `configure` aceita um unico argumento, um `config.json` compativel, permitindo modificacao interativa do setup de treinamento:

```bash
simpletuner configure config/foo/config.json
```

Onde `foo` e seu ambiente de config — ou use `config/config.json` se nao estiver usando ambientes.

<img width="1484" height="560" alt="image" src="https://github.com/user-attachments/assets/67dec8d8-3e41-42df-96e6-f95892d2814c" />

> ⚠️ Para usuarios em paises onde o Hugging Face Hub nao esta facilmente acessivel, adicione `HF_ENDPOINT=https://hf-mirror.com` ao seu `~/.bashrc` ou `~/.zshrc` conforme o `$SHELL` do seu sistema.

---

## 🌟 Configuracao central do modelo

### `--model_type`

Defina esta opção obrigatória na configuração do treinamento ou na linha de comando. Use `lora` para treinar um adaptador ou `full` para ajustar os pesos do modelo. O campo na interface web começa com `full`, a menos que o preset ou a configuração salva forneça um valor. Os presets de LoRA selecionam `lora`.

Se lora for usado, `--lora_type` dita se PEFT ou LyCORIS estao em uso. Alguns modelos (PixArt) funcionam apenas com adaptadores LyCORIS.

### `--model_family`

- **O que**: Determina qual arquitetura de modelo sera treinada.
- Use um identificador registrado como `pixart`, `cosmos`, `hdit_plus` ou `z_image`. A ajuda do treinador lista os identificadores aceitos em `--model_family`.

`--model_family=qwen4` — Use `--model_type=lora --lora_type=standard` com `Qwen/Qwen4-35B-A3B`. Ative `--trust_remote_code` apenas para fontes confiáveis. Use [dados de texto](DATALOADER.pt-BR.md#text). O treino exporta um adaptador PEFT e desativa a validação de difusão.

Ajuste **Basic → Training Data → Context length** ou `--tokenizer_max_length` (padrão 16.384, de 2 a 1.048.576). A mídia conta para o limite e excedê-lo causa erro. A atenção indexada processa 512 posições de consulta por vez e recalcula as máscaras na retropropagação. O pico de memória diminui, mas o custo computacional ainda é quadrático. Teste primeiro um lote de um exemplo.

Para usar LyCORIS LoKr, selecione `--model_type=lora --lora_type=lycoris --lycoris_config=config/lycoris_config.json`. Salve `{"algo":"lokr","multiplier":1.0,"linear_alpha":1,"full_matrix":true,"factor":16}` em `config/lycoris_config.json`. Por padrão, o LoKr ajusta as projeções de atenção do modelo de linguagem. Adicione `FeedForward` ao lado de `Attention` em `apply_preset.target_module` para treinar também as projeções do especialista compartilhado. Mantenha `pytorch_lora_weights.safetensors` e `lycoris_config.json` juntos ao carregar o adaptador.

LoRA e LoKr no Qwen4 aceitam `--base_model_precision` (`int8-quanto`, `int8-torchao`, `int8-sdnq`) com `--quantize_via` (`cpu`, `accelerator`, `pipeline`). As projeções do decodificador e os especialistas agrupados são armazenados em INT8. Ative `--gradient_checkpointing` para limitar a memória usada na descompressão dos pesos dos especialistas. Configurações de quantização personalizadas e FSDP não são compatíveis.

Use `--musubi_blocks_to_swap` (1–39) para descarregar blocos do decodificador ou `--ramtorch` em CUDA/ROCm para transferir as camadas lineares dele. Ambas as opções mantêm a tabela de n-gramas na CPU e transferem apenas as linhas solicitadas. Escolha `--quantize_via=cpu` para evitar carregar primeiro o modelo base completo no acelerador.

No Qwen4, `--attention_mechanism=kohaku-fa-auto` usa o KohakuFA-CuTe nas operações de treinamento compatíveis em GPUs NVIDIA suportadas. Para exigir o KohakuFA, use `--attention_mechanism=kohaku-fa` com BF16 ou FP16. O CuTe compartilha as duas cabeças de chave e valor entre as 16 cabeças de consulta e preserva a máscara booleana do indexador. A atenção visual também usa o backend escolhido. A atenção linear recorrente permanece inalterada. Ambos os modos do Kohaku aceitam o Qwen4 em B200/B300 com as mesmas dependências do CuTe. Para sequências de 513 a 8192 tokens, o CuTe processa todas as consultas indexadas em uma chamada por camada. Para sequências mais longas, divide a atenção em blocos para limitar o uso de memória da máscara.

Em CUDA com Triton, o treinamento do Qwen4 com a camada de saída BF16 congelada calcula a entropia cruzada em blocos e acumula a perda em FP32.

Use `--dynamo_backend=inductor --dynamo_use_regional_compilation --dynamo_wrapper=cpp` para compilar as camadas repetidas do decodificador do Qwen4. O codificador visual e a camada de saída do modelo de linguagem são executados sem compilação. Se o comprimento das sequências variar entre lotes, ative `--dynamo_dynamic` para reduzir as recompilações. Com o RamTorch, mantenha `--dynamo_fullgraph` desativado para que as funções de pré-carregamento sejam executadas fora dos grafos compilados.

`--model_family=clef2` — Use `--model_type=full` para treinar só a cabeça conjunta ou `--model_type=lora` para treinar adaptadores do Qwen4. Escolha `--lora_type=standard` para PEFT LoRA ou `--lora_type=lycoris` com uma configuração LoKr. Revise o código da versão fixada de `Cloudflare/clef-2` antes de ativar `--trust_remote_code`. [Clef-2](quickstart/CLEF2.pt-BR.md) · [registros de decisão](DATALOADER.pt-BR.md#decision)

### `--model_flavour`

Seleciona uma variante de checkpoint dentro de `--model_family`. Para `qwen_image`, o padrão é `v2.1` (`Qwen/Qwen-Image-2.1`). Defina explicitamente `v1.0`, `v2.0` ou uma variante `edit-*` existente para treinar uma arquitetura anterior; adapters e caches de embeddings/latentes não são intercambiáveis com 2.1. Veja o [guia do Qwen Image](quickstart/QWEN_IMAGE_2-1.pt-BR.md).

Para `hdit_plus`, selecione `128px-edit-dca` para ativar DeepCrossAttention no transformador de imagens. Em cada estágio de resolução, o modelo aprende combinações distintas das atualizações residuais anteriores para as consultas, chaves e valores. A variante `128px-edit` usa conexões residuais convencionais. Retomar um treinamento existente com DCA exige migrar os estados do modelo, do otimizador e da EMA no checkpoint.

Use `model_family: "flux3_image"` para o transformador de imagens de 5,6B parâmetros. A variante padrão `klein-base` carrega `black-forest-labs/flux-3-image-klein-base`; `klein` carrega o modelo destilado `black-forest-labs/flux-3-image-klein`. Aceite o acesso ao repositório escolhido antes do download. Consulte a [licença FLUX [Kom]munity](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE).

Para `moss_image`, a variante padrão `sft` carrega `OpenMOSS-Team/MOSS-Image-SFT`. Use `model_flavour: "base"` para `OpenMOSS-Team/MOSS-Image-Base`. Os exemplos treinam com área equivalente a 512×512. Veja o [guia MOSS-Image](quickstart/MOSS_IMAGE.pt-BR.md).

Escolha `model_flavour: "sft-edit"` ou `"base-edit"` para treinar com imagens de referência. Essas variantes partem do checkpoint SFT ou Base correspondente e aprendem o condicionamento por referência por meio do adaptador. Comece com `simpletuner/examples/moss_image/sft-edit/default/peft-lora` ou `moss_image/base-edit/default/peft-lora`; ambos usam um alvo por lote, treinamento na escala 512, REPA e validação pelo conjunto de dados.

Para `ideogram`, a variante padrão é `4.6` (BF16). Use `4.6-fp8` ou `4.6-nf4` para carregar um checkpoint menor. As três variantes aceitam referências opcionais e `lora_format=comfyui`. O treinamento LoRA padrão carrega um assistente congelado. Use `disable_assistant_lora=true` para desativá-lo. As variantes explícitas `fp8` e `nf4` continuam selecionando o 4.0. [Ideogram 4.6 Dev](quickstart/IDEOGRAM4.pt-BR.md).

### `--hdit_coarse_loops`

Use `hdit_coarse_loops: 2` para executar o estágio de baixa resolução duas vezes por passo com pesos compartilhados. Um modelo novo usa uma passagem. Omitir a opção preserva o valor do checkpoint. Com várias passagens, o gargalo usa autoatenção exclusiva entre tokens de imagem. O treinamento soma à perda final a média das perdas de fluxo das previsões RGB intermediárias. A amostragem decodifica apenas a última passagem. Passe `coarse_loops=1` ao pipeline para avaliar a saída da primeira passagem.

### `--hdit_expert_routing`

Em um checkpoint MoE de denoisers completos, `fixed` seleciona o especialista pelos limites de sigma salvos. Com o amostrador de fluxo padrão, cada réplica treina um especialista com todo o lote local. Cada imagem recebe seu próprio sigma dentro da faixa. As réplicas alternam entre estratos de probabilidade para preservar a mistura logit-normal deslocada, CosMap e de baixo ruído. Agendamentos explícitos mantêm sua amostragem. `learned` usa o roteador condicionado pelo texto e pelo tempo. Quando omitida, a opção usa o valor do checkpoint. O modo fixo ativa a detecção de parâmetros não utilizados no DDP.

### `--hdit_cosmap_probability`

Define a probabilidade de sortear um passo de tempo com CosMap para cada exemplo quando o HDiT+ usa a distribuição logit-normal padrão no treinamento. Use `0.01` para uma mistura de 1% ou `0` (padrão) para a amostragem original. Os dois componentes usam o deslocamento temporal do conjunto de dados e o deslocamento de fluxo configurado. O agendador de validação é configurado separadamente.

### `--lora_type`

Com `lora_type: "standard"`, use `lora_rank` para controlar a capacidade do adaptador (padrão: `16`), `lora_alpha` para ajustar a escala (normalmente igual ao rank) e `lora_dropout` para regularizar o treinamento (padrão: `0.1`). Com `lora_type: "lycoris"`, indique o JSON do adaptador em `lycoris_config`. Consulte o [guia do LyCORIS](LYCORIS.pt-BR.md) para ver as configurações de rede e exemplos.

### `--lora_format`

- **O que**: Seleciona o formato de chaves do checkpoint LoRA para load/save.
- **Opcoes**: `diffusers` (padrao), `comfyui`
- **Notas**:
  - `diffusers` e o layout padrao PEFT/Diffusers.
  - `comfyui` converte para/de chaves estilo ComfyUI (`diffusion_model.*` com tensores `lora_A/lora_B` e `.alpha`). Flux, Flux2, Lumina2 e Z-Image auto-detectam entradas ComfyUI mesmo se isso ficar em `diffusers`, mas defina `comfyui` para forcar saida ComfyUI ao salvar.

### `--minimax_h3_reference_mode` {#-minimax_h3_reference_mode}

Controla o tratamento de referências no MiniMax-H3. Use `vanilla` (padrão) para a atenção compactada padrão. Use `cached_kv` apenas para inferência experimental sem gradientes, com texto e referências fixos e reutilização das suas projeções de chaves e valores.

### `--minimax_h3_target_mode`

- **O que**: Controla se MiniMax-H3 inclui linhas de audio alvo.
- **Opcoes**: `auto`, `video`, `av`
- **Padrao**: `auto`
- **Notas**:
  - `auto` resolve para `av` quando dados de áudio habilitados são detectados e para `video` caso contrário. A validação usa o mesmo padrão detectado nos dados.
  - Defina `minimax_h3_target_mode` ou `h3_target_mode` como `av` em uma entrada de data backend para ativar treino conjunto audio-video em um backend de audio auto-split ou explicito.

### `--minimax_h3_sparse_attention`

- **O que**: Ativa atencao sparse 3D experimental, aware de treinamento, para tokens de video alvo do MiniMax-H3.
- **Opcoes**: `disabled`, `moba3d`
- **Padrao**: `disabled`
- **Opcoes relacionadas**:
  - `minimax_h3_sparse_block_shape`: dimensoes `(T,H,W)` separadas por virgula ou `x` cujo produto e 128. Padrao: `1,8,16`.
  - `minimax_h3_sparse_video_kv_fraction`: fracao dos blocos KV de video alvo selecionada por bloco query de video alvo. Padrao: `0.5`.
  - `minimax_h3_sparse_share_heads`: compartilha rotas entre attention heads. Padrao: `false`.
  - `minimax_h3_sparse_start_layer`: mantem camadas anteriores em atencao densa. Padrao: `0`.
- **Notas**:
  - Texto, audio, contexto de referencia e queries que nao sao alvo continuam densos.
  - Requer CUDA FlexAttention. Ulysses context parallelism e suportado com `context_parallel_strategy=alltoall`; ring context parallelism e TREAD sao incompativeis.
  - A MiniMax nao publicou a configuracao exata de sparse routing do H3. Esta aproximacao e para experimentos controlados de fine-tuning e nao garante ganho de performance.

### `--fuse_qkv_projections`

- **O que**: Faz fusao das projecoes QKV nos blocos de atencao do modelo para usar hardware de forma mais eficiente.
- **Nota**: Disponivel apenas com NVIDIA H100 ou H200 com Flash Attention 3 instalado manualmente.

### `--offload_during_startup`

- **O que**: Faz offload dos pesos do text encoder para CPU enquanto o cache de VAE esta sendo criado.
- **Por que**: Isso e util para modelos grandes como HiDream e Wan 2.1, que podem dar OOM ao carregar o cache de VAE. Essa opcao nao afeta a qualidade do treinamento, mas para text encoders muito grandes ou CPUs lentas pode aumentar bastante o tempo de inicializacao com muitos datasets. Por isso, fica desabilitada por padrao.

### `--offload_during_save`

- **O que**: Move temporariamente todo o pipeline para a CPU enquanto `save_hooks.py` prepara checkpoints para que pesos FP8/quantizados sejam gravados fora do device.
- **Por que**: Salvar pesos fp8-quanto pode estourar o uso de VRAM (por exemplo, durante a serializacao de `state_dict()`). Esta opcao mantem o modelo no acelerador durante o treino, mas faz offload breve quando um save e disparado para evitar OOM CUDA.
- **Dica**: Habilite apenas quando o salvamento falhar por OOM; o loader move o modelo de volta e o treinamento continua sem interrupcao.

### `--delete_model_after_load`

- **O que**: Deleta arquivos do modelo do cache HuggingFace apos serem carregados na memoria.
- **Por que**: Reduz uso de disco em setups com orcamento que cobram por GB usado. Depois que os modelos sao carregados na VRAM/RAM, o cache em disco nao e mais necessario ate a proxima execucao. Isso troca storage por banda de rede em execucoes futuras.
- **Notas**:
  - O VAE **nao** e deletado se a validacao estiver habilitada, pois e necessario para gerar imagens de validacao.
  - Text encoders sao deletados apos o data backend factory completar o startup (apos o cache de embeddings).
  - Modelos Transformer/UNet sao deletados imediatamente apos o load.
  - Em setups multi-node, apenas local-rank 0 em cada node executa a delecao. Falhas sao ignoradas silenciosamente para lidar com race conditions em storage compartilhado.
  - Isso **nao** afeta checkpoints salvos — apenas o cache do modelo base pre-treinado.

### `--text_encoder_batch_size` {#-text_encoder_batch_size}

Número de legendas fora do cache, codificadas a cada passagem durante o pré-cálculo dos embeddings de texto. O padrão é `1`. Lotes maiores podem acelerar o processamento e aumentar o pico de uso de VRAM.

### `--text_embed_full_cache`

- **O que**: Armazena a saída raw completa do text encoder no cache de text embeds.
- **Padrão**: `False`
- **Por que**: Por padrão, os modelos oficiais Ideogram 4.0 e 4.6 usam componentes de projeção separados e congelados para compactar as 13 camadas do Qwen antes de gravar o cache. Checkpoints personalizados do 4.6 e revisões diferentes de `main` usam seus próprios pesos de projeção.
- **Quando usar**: Ative para depurar a compatibilidade do cache ou treinar do zero com uma projeção treinável. O SimpleTuner preserva as características originais ao treinar o codificador de texto ou aplicar LoRA a `llm_cond_norm` ou `llm_cond_proj`.

### `--text_cache_ondemand`

- **O que**: Ignora a pré-computação completa do cache de texto e codifica embeddings de prompt ausentes quando o treinamento ou a validação os solicita.
- **Padrão**: `False`
- **Comportamento**: Entradas existentes continuam sendo lidas e ausências recém-codificadas são gravadas. Os text encoders permanecem carregados porque são necessários após o startup.
- **Configuração do dataloader**: Um backend `text_embeds` pode ativar isso independentemente com `"text_cache_ondemand": true`.

### `--cosmos3_reasoner_component`

- **O que**: Repo Hugging Face ou caminho local para o componente reasoner congelado do Cosmos3.
- **Padrão**: `auto`
- **Uso**: O cache de texto do Cosmos3 usa este componente para gravar entradas K/V por camada do reasoner.
- **Opções automáticas**: `SimpleTuner/cosmos3-component-reasoning-layers-bf16-edge`, `SimpleTuner/cosmos3-component-reasoning-layers-bf16-nano`, `SimpleTuner/cosmos3-component-reasoning-layers-bf16-super`, `SimpleTuner/cosmos3-component-reasoning-layers-bf16-super-i2v`, `SimpleTuner/cosmos3-component-reasoning-layers-bf16-super-t2i`.
- **Nota**: Cosmos3 força cache de texto sob demanda porque as chaves do cache do reasoner incluem geometria da amostra.

### `--cosmos3_generator_component`

- **O que**: Repo Hugging Face ou caminho local para o componente transformer apenas de geração do Cosmos3.
- **Padrão**: `auto`
- **Uso**: `auto` seleciona o componente Edge, Nano, Super, Super-I2V ou Super-T2I correspondente.
- **Opções automáticas**: `SimpleTuner/cosmos3-component-generation-layers-bf16-edge`, `SimpleTuner/cosmos3-component-generation-layers-bf16-nano`, `SimpleTuner/cosmos3-component-generation-layers-bf16-super`, `SimpleTuner/cosmos3-component-generation-layers-bf16-super-i2v`, `SimpleTuner/cosmos3-component-generation-layers-bf16-super-t2i`.
- **Nota**: O componente omite os pesos do reasoner dentro do transformer e requer entradas K/V do reasoner.

### `--text_cache_disable`

- **O que**: Desativa gravações em todos os caches de text embeddings, mantendo a leitura de entradas existentes.
- **Padrão**: `False`
- **Comportamento**: Implica `--text_cache_ondemand`; embeddings ausentes são codificados quando solicitados, mas não são armazenados.
- **Configuração do dataloader**: Quando a opção global estiver falsa, backends `text_embeds` individuais podem ativar isso com `"text_cache_disable": true`.

### `--trust_remote_code`

- **O que**: Permite que Transformers e tokenizers executem codigo Python personalizado do repositorio do modelo quando o checkpoint depende de classes customizadas upstream.
- **Padrao**: `False`
- **Por que**: Necessario para checkpoints ACE-Step v1.5, que trazem codigo personalizado de `AutoModel` e tokenizer no repositorio upstream.
- **Aviso**: Ative isso apenas para repositorios de modelo em que voce confia.

### `--diffusion_blocks_config`

- **O que**: Objeto JSON ou caminho de arquivo JSON que ativa treino block-wise de diffusion Transformer.
- **Chave obrigatoria**: `layers_per_block` define o maximo de camadas consecutivas do denoiser por faixa de ruido.
- **Chaves opcionais**: `overlap` (padrao `0.05`), `blocks_to_train`, `block_paths` e `timestep_boundaries`.
- **Comportamento**: Amostra um bloco de ruido por batch, executa somente seu grupo e ativa deteccao de parametros nao usados no DDP.
- **Limites**: Apenas denoisers Transformer. Veja [DiffusionBlocks](experimental/DIFFUSION_BLOCKS.pt-BR.md).

### `--musubi_blocks_to_swap`

- **O que**: Musubi block swap para LongCat-Video, Wan, LTXVideo, Kandinsky5-Video, Qwen-Image, Qwen4, Flux, Flux.2, zlab i1, Cosmos2Image, HunyuanVideo e Krea 2 — mantem os ultimos N blocos transformer na CPU e faz streaming de pesos por bloco durante o forward.
- **Padrao**: `0` (desabilitado)
- **Notas**: A troca de blocos economiza VRAM com perda de desempenho. O Qwen4 permite essa troca ao treinar adaptadores com gradientes ativos.

### `--musubi_block_swap_device`

- **O que**: String de dispositivo para armazenar blocos transformer trocados (ex.: `cpu`, `cuda:0`).
- **Padrao**: `cpu`
- **Notas**: Usado apenas quando `--musubi_blocks_to_swap` > 0.

### `--ramtorch`

- **O que**: Substitui camadas `nn.Linear` por implementacoes RamTorch com streaming de CPU.
- **Por que**: Compartilha pesos Linear na memoria da CPU e faz streaming para o acelerador para reduzir pressao de VRAM.
- **Notas**:
  - Requer CUDA ou ROCm (nao suportado no Apple/MPS).
  - Habilita automaticamente `--set_grads_to_none`.

### `--ramtorch_target_modules`

- **O que**: Padroes glob separados por virgula limitando quais modulos Linear sao convertidos para RamTorch.
- **Padrao**: Todas as camadas Linear sao convertidas quando nenhum padrao e fornecido.
- **Notas**:
  - Casa nomes de modulo totalmente qualificados ou nomes de classe usando sintaxe glob `fnmatch`.
  - Os padroes devem incluir um wildcard `.*` no final para corresponder as camadas dentro de um bloco. Por exemplo, `transformer_blocks.0.*` corresponde a todas as camadas dentro do bloco 0, enquanto `transformer_blocks.*` corresponde a todos os blocos transformer. Um nome simples como `transformer_blocks.0` sem `.*` tambem funciona (e expandido automaticamente), mas a forma explicita com wildcard e recomendada para clareza.
  - Exemplo: `"transformer_blocks.*,single_transformer_blocks.0.*,single_transformer_blocks.1.*"`

### `--ramtorch_text_encoder`

- **O que**: Aplica substituicoes RamTorch a todas as camadas Linear do text encoder.
- **Padrao**: `False`

### `--ramtorch_vae`

- **O que**: Conversao RamTorch experimental apenas para as camadas Linear do mid-block do VAE.
- **Padrao**: `False`
- **Notas**: Blocos conv de up/down do VAE ficam inalterados.

### `--ramtorch_controlnet`

- **O que**: Aplica substituicoes RamTorch a camadas Linear do ControlNet ao treinar um ControlNet.
- **Padrao**: `False`

### `--ramtorch_transformer_percent`

- **O que**: Porcentagem (0-100) de camadas Linear do transformer a serem descarregadas com RamTorch.
- **Padrao**: `100` (todas as camadas elegiveis)
- **Por que**: Permite descarregamento parcial para equilibrar economia de VRAM com desempenho. Valores mais baixos mantem mais camadas na GPU para treinamento mais rapido, enquanto ainda reduz o uso de memoria.
- **Notas**: As camadas sao selecionadas desde o inicio da ordem de travessia do modulo. Pode ser combinado com `--ramtorch_target_modules`.

### `--ramtorch_text_encoder_percent`

- **O que**: Porcentagem (0-100) de camadas Linear do codificador de texto a serem descarregadas com RamTorch.
- **Padrao**: `100` (todas as camadas elegiveis)
- **Por que**: Permite descarregamento parcial de codificadores de texto quando `--ramtorch_text_encoder` esta habilitado.
- **Notas**: Aplica-se apenas quando `--ramtorch_text_encoder` esta habilitado.

### `--ramtorch_disable_sync_hooks`

- **O que**: Desativa os hooks de sincronizacao CUDA adicionados apos as camadas RamTorch.
- **Padrao**: `False` (hooks de sincronizacao habilitados)
- **Por que**: Os hooks de sincronizacao corrigem condicoes de corrida no sistema de buffering ping-pong do RamTorch que podem causar saidas nao deterministicas. Desativar pode melhorar o desempenho, mas arrisca resultados incorretos.
- **Notas**: Desative apenas se tiver problemas com os hooks de sincronizacao ou quiser testar sem eles.

### `--ramtorch_disable_extensions`

- **O que**: Aplica RamTorch apenas a camadas Linear, pula Embedding/RMSNorm/LayerNorm/Conv.
- **Padrao**: `True` (extensoes desabilitadas)
- **Por que**: O SimpleTuner estende o RamTorch alem das camadas Linear para incluir camadas Embedding, RMSNorm, LayerNorm e Conv. Use isso para desativar essas extensoes e descarregar apenas camadas Linear.
- **Notas**: Pode reduzir a economia de VRAM, mas pode ajudar a depurar problemas com os tipos de camadas estendidas.

### `--pretrained_model_name_or_path`

- **O que**: Caminho para o modelo pre-treinado ou seu identificador em <https://huggingface.co/models>.
- **Por que**: Para especificar o modelo base a partir do qual iniciar o treino. Use `--revision` e `--variant` para especificar versoes especificas de um repositorio. Isso tambem suporta caminhos `.safetensors` de arquivo unico para SDXL, Flux e SD3.x.

### `--pretrained_transformer_model_name_or_path`

- **O que**: Caminho opcional para pesos transformer pre-treinados ou seu identificador em <https://huggingface.co/models>.
- **Padrao**: `None` (para loaders que suportam esta sobrescrita, a origem do transformer continua ligada a `--pretrained_model_name_or_path`)
- **Por que**: Use quando o componente transformer estiver em um repositorio, pasta local ou checkpoint separado do pacote do modelo base.
- **Notas**: Combine com `--pretrained_transformer_subfolder` quando os pesos transformer estiverem em uma subpasta desse caminho.

### `--pretrained_t5_model_name_or_path`

- **O que**: Caminho para o modelo T5 pre-treinado ou seu identificador em <https://huggingface.co/models>.
- **Por que**: Ao treinar PixArt, voce pode querer usar uma fonte especifica para seus pesos T5 para evitar baixar varias vezes ao trocar o modelo base de treinamento.

### `--pretrained_gemma_model_name_or_path`

- **O que**: Caminho para o modelo Gemma pre-treinado ou seu identificador em <https://huggingface.co/models>.
- **Por que**: Ao treinar modelos baseados em Gemma (por exemplo LTX-2, Sana ou Lumina2), voce pode apontar para um checkpoint Gemma compartilhado sem mudar o caminho do modelo base de difusao.

### `--qwen_text_encoder_model_name_or_path`

- **O que**: Caminho para um encoder de texto Qwen pre-treinado ou seu identificador em <https://huggingface.co/models>.
- **Padrao**: `None` (usa a origem do encoder de texto Qwen definida pelo modelo selecionado).
- **Por que**: Use para compartilhar ou substituir o encoder de texto Qwen em familias de modelos baseadas em Qwen sem editar o cache do Hugging Face.
- **Notas**: Aplica-se a familias de modelos com um unico encoder de texto Qwen. Se uma familia definir varios encoders Qwen, a opcao e ignorada e o SimpleTuner registra um aviso.

### `--max_grounding_entities`
- Numero maximo de entidades de grounding por imagem para anotacoes espaciais no estilo GLIGEN. Padrao: 0 (desabilitado). Valores tipicos: 4-16.

### `--pretrained_grounding_model_name_or_path`
- Modelo pre-treinado opcional para extracao de features de imagem por entidade. Padrao: None.

### `--custom_text_encoder_intermediary_layers`

- **O que**: Sobrescreve quais camadas de estado oculto extrair do encoder de texto para modelos FLUX.2.
- **Formato**: Array JSON de indices de camadas, ex: `[10, 20, 30]`
- **Padrao**: Valores padrao especificos do modelo sao usados quando nao definido:
  - FLUX.2-dev (Mistral-3): `[10, 20, 30]`
  - FLUX.2-klein (Qwen3): `[9, 18, 27]`
- **Por que**: Permite experimentacao com diferentes combinacoes de estados ocultos do encoder de texto para alinhamento personalizado ou propositos de pesquisa.
- **Nota**: Esta opcao e experimental e aplica-se apenas a modelos FLUX.2. Alterar indices de camadas invalidara embeddings de texto em cache e requer regeneracao. O numero de camadas deve corresponder a entrada esperada pelo modelo (3 camadas).

### `--gradient_checkpointing`

- **O que**: Durante o treinamento, os gradientes serao calculados por camada e acumulados para economizar VRAM de pico, ao custo de treinos mais lentos.

### `--gradient_checkpointing_interval`

- **O que**: Intervalo dependente do modelo para checkpointing de blocos transformer. Um valor 1 e basicamente o mesmo que deixar `--gradient_checkpointing` habilitado.
- **Nota**: Flux, Flux.2, Flux.3 Image Klein, Krea 2, LTXVideo2, MageFlow, Qwen4, Qwen Image 2.1, Z-Image e Wan usam chunks contiguos de *n* blocos nos caminhos whole-block. Outras familias que expoem esta opcao podem continuar usando o comportamento antigo de "checkpoint a cada *n* blocos". Grupos contíguos maiores salvam menos estados de fronteira, mas ainda recalculam os blocos com checkpoint. Meça a relação entre velocidade e pico de memória; veja [Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.pt-BR.md#qwen-image-21).

### `--gradient_checkpointing_segment_stride`

- **O que**: Inicia um segmento com checkpoint a cada *n* blocos nos caminhos segmented whole-block suportados.
- **Exemplo**: Com `--gradient_checkpointing_interval=2` e `--gradient_checkpointing_segment_stride=4`, o SimpleTuner faz checkpoint de dois blocos, executa os dois blocos seguintes normalmente e repete.
- **Nota**: So tem efeito em familias de modelos que expoem suporte segmented whole-block na versao instalada do SimpleTuner. Familias nao suportadas registram um aviso e ignoram o valor. O stride deve ser pelo menos igual ao interval. Veja [Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md).

### `--gradient_checkpointing_backend`

- **Opcoes**: `torch`, `torch-ffn`, `unsloth`, `unsloth-ffn`
- **O que**: Seleciona implementacao e escopo para gradient checkpointing.
  - `torch` (padrao): checkpoint do bloco completo compatível e recompute no backward.
  - `torch-ffn`: checkpoint só do lado feed-forward em modelos com fronteira FFN limpa.
  - `unsloth`: checkpoint do bloco completo compatível e offload dos tensores salvos para CPU.
  - `unsloth-ffn`: checkpoint só do lado feed-forward e offload dos tensores salvos para CPU.
- **Nota**: So funciona quando `--gradient_checkpointing` esta habilitado. As variantes `unsloth` requerem CUDA. As variantes FFN-only atualmente suportam Chroma, Flux, Krea 2, Kandinsky 6 Video, LTXVideo2, MageFlow, Qwen4, Wan e Z-Image, e falham explicitamente quando o modelo nao expoe esse escopo. Veja [Unsloth-style checkpointing](experimental/UNSLOTH_CHECKPOINTING.md) para tradeoffs medidos.

### `--gradient_checkpointing_offload_attention`

- **O que**: Faz offload para CPU das activations salvas do lado attention em modelos com fronteira attention/FFN limpa.
- **Por que**: Quando transferencia e mais barata que recomputar attention, reduz VRAM sem pagar todo o custo de rematerializar attention.
- **Nota**: Pode ser ativado sozinho. Tambem pode ser combinado com qualquer checkpoint backend que o modelo suportar. So tem efeito em familias de modelos que expoem uma fronteira attention/FFN limpa na versao instalada do SimpleTuner; familias nao suportadas falham explicitamente.

### `--gradient_checkpointing_offload_pin_memory_max_buckets`

- **Padrao**: `12`
- **O que**: Numero maximo de buckets distintos de tensores CPU pinned usados por activation offload.
- **Por que**: Pinned memory melhora transferencias CPU/GPU, mas resolucoes e comprimentos de texto variaveis podem criar shapes raros. Ao atingir esse limite, novos bucket shapes usam memoria CPU normal.
- **Nota**: Use `0` para desativar o pooling de pinned memory para activation offload.

### `--gradient_checkpointing_offload_prefetch`

Essa opção experimental vem desativada (`false`). O treinador aprende a ordem de restauração das ativações e mede o tempo da passagem direta e da retropropagação com e sem pré-busca. Mantém a pré-busca se o tempo cair mais de 2%. Use memória fixada para cópias assíncronas.

No Qwen4, use checkpointing com `unsloth` ou `unsloth-ffn` ou defina `--qwen4_offload_intermediate_layers` acima de zero. Os demais modelos exigem `--gradient_checkpointing_offload_attention`.

### `--qwen4_keep_indexed_layers`

Mantém na GPU as ativações das últimas N camadas de atenção indexada. Isso reduz o recálculo e aumenta o pico de VRAM. Com `4` no Qwen4-35B-A3B, as camadas 28, 32, 36 e 40 dispensam o recálculo. Use checkpointing por camada com `torch` ou `unsloth`, sem intervalo nem passo de segmento. O padrão é `0`.

### `--qwen4_gdn_budget_layers`

Usa um grafo separado do Inductor para as primeiras N camadas elegíveis de Gated DeltaNet após a consulta de n-gramas. Ative `--dynamo_backend=inductor` e `--dynamo_use_regional_compilation`, desative o checkpointing e mantenha a troca de blocos desativada. Requer PyTorch com `torch.autograd.graph.region_activation_memory_budget`. O valor `0` (padrão) desativa esse recurso experimental.

### `--qwen4_gdn_memory_budget`

O Inductor usa essa proporção somente nas camadas selecionadas por `--qwen4_gdn_budget_layers`. Valores menores favorecem o recálculo. O intervalo é de `0` a `1` e o padrão é `0.60`. A proporção vale para as ativações salvas em cada região. O total de memória da GPU também inclui pesos, gradientes e buffers de trabalho.

### `--qwen4_offload_intermediate_layers`

Transfere para a CPU as linhas salvas de MoE e os estados de Gated DeltaNet até a camada N do decodificador, contando a partir de 1. Só inclui camadas fora dos segmentos com checkpointing. Use compilação regional do Inductor em CUDA e mantenha a troca de blocos desativada. Desative o checkpointing ou deixe lacunas usando um passo maior que o intervalo. O valor `0` (padrão) desativa a transferência. Experimente `--gradient_checkpointing_offload_prefetch` para sobrepor as restaurações à retropropagação.

### `--refiner_training`

- **O que**: Habilita treinamento de uma serie de modelos mixture-of-experts customizada. Veja [Mixture-of-Experts](MIXTURE_OF_EXPERTS.md) para mais informacoes sobre essas opcoes.

## Precisao

### `--quantize_via`

- **Opcoes**: `cpu`, `accelerator`, `pipeline`
  - Em `accelerator`, pode funcionar um pouco mais rapido com risco de OOM em placas 24G para modelos grandes como Flux.
  - Em `cpu`, a quantizacao leva cerca de 30 segundos. (**Padrao**)
  - `pipeline` delega a quantizacao para o Diffusers usando `--quantization_config` ou presets compatíveis com pipeline (ex.: `nf4-bnb`, `int8-torchao`, `fp8-torchao`, `int8-quanto` ou checkpoints `.gguf`).
  - O Qwen4 usa Transformers para carregar qualquer uma das três predefinições INT8.

### `--adapter_model_precision`

- **Opções**: `no_change` (padrão), `fp32`.
- `no_change` mantém o comportamento atual de precisão dos adaptadores. `fp32` armazena os parâmetros treináveis de LoRA/LyCORIS e os módulos auxiliares treináveis em FP32, mantendo os pesos congelados do modelo base na precisão configurada. Adaptadores de codificadores de texto habilitados para treinamento também são convertidos.
- FP32 pode preservar pequenas atualizações que seriam perdidas por arredondamento em BF16. Isso aumenta a memória dos adaptadores, gradientes e estados do otimizador; a precisão mista do cálculo direto continua sendo controlada por `--mixed_precision`.
- Exige `--model_type=lora` e um otimizador compatível com parâmetros FP32, como `torch-adamw` ou `optimi-adamw`. Não é compatível com `adamw_bf16`. Esta opção não quantiza adaptadores.

### `--text_encoder_1_precision`

Defina `--text_encoder_1_precision`, `--text_encoder_2_precision`, `--text_encoder_3_precision` ou `--text_encoder_4_precision` para cada codificador de texto usado pelo modelo. O padrão de todos é `no_change`. Uma precisão quantizada compatível reduz o uso de memória. Para modelos com um só codificador, como Z-Image, use `--text_encoder_1_precision`.

### `--base_model_precision`

- **O que**: Reduz a precisao do modelo e treina com menos memoria. Existem tres backends de quantizacao suportados: BitsAndBytes (pipeline), TorchAO (pipeline ou manual) e Optimum Quanto (pipeline ou manual).

#### Presets de pipeline Diffusers

- `nf4-bnb` carrega via Diffusers com config BitsAndBytes NF4 4-bit (apenas CUDA). Requer `bitsandbytes` e um build do diffusers com suporte BnB.
- `int4-torchao`, `int8-torchao`, `fp8-torchao` e `fp8wo-torchao` usam TorchAoConfig via Diffusers (CUDA). Requer `torchao` e diffusers/transformers recentes.
- `int8-quanto`, `int4-quanto`, `int2-quanto`, `fp8-quanto` e `fp8uz-quanto` usam QuantoConfig via Diffusers. O diffusers mapeia FP8-NUZ para pesos float8; use quantizacao manual do quanto se precisar da variante NUZ.
- Checkpoints `.gguf` sao auto-detectados e carregados com `GGUFQuantizationConfig` quando disponivel. Instale diffusers/transformers recentes para suporte GGUF.

#### Optimum Quanto

Fornecido pela Hugging Face, o optimum-quanto tem suporte robusto em todas as plataformas.

- `int8-quanto` e o mais compativel e provavelmente produz os melhores resultados
  - treinamento mais rapido em RTX4090 e provavelmente outras GPUs
  - usa matmul acelerado por hardware em CUDA para int8/int4
    - int4 ainda e bem lento
  - funciona com `TRAINING_DYNAMO_BACKEND=inductor` (`torch.compile()`)
- `fp8uz-quanto` e uma variante fp8 experimental para dispositivos CUDA e ROCm.
  - melhor suportado em silicio AMD como Instinct ou arquiteturas mais novas
  - pode ser um pouco mais rapido que `int8-quanto` em uma 4090 para treino, mas nao para inferencia (1 segundo mais lento)
  - funciona com `TRAINING_DYNAMO_BACKEND=inductor` (`torch.compile()`)
- `fp8-quanto` nao usa (por enquanto) matmul fp8 e nao funciona em Apple.
  - nao ha matmul fp8 por hardware em CUDA ou ROCm, entao pode ser visivelmente mais lento que int8
    - usa kernel MARLIN para GEMM fp8
  - incompatível com dynamo; desabilita automaticamente se a combinacao for tentada.

#### TorchAO

Uma biblioteca mais nova do Pytorch; AO permite substituir linears e convolucoes 2D (ex.: modelos tipo UNet) por equivalentes quantizados.

- `int8-torchao` reduz o consumo de memoria ao mesmo nivel das precisões do Quanto
  - no momento, roda um pouco mais lento (11s/iter) do que o Quanto (9s/iter) no Apple MPS
  - sem `torch.compile`, mesma velocidade e uso de memoria que `int8-quanto` em CUDA, perfil desconhecido em ROCm
  - com `torch.compile`, mais lento que `int8-quanto`
- `fp8-native` and `fp8-torchao` exigem aceleradores Ada Lovelace (RTX 40/L40S), Hopper (H100/H200) ou mais novos com suporte a FP8 scaled matmul
- `fp8-transformerengine` troca camadas Linear elegiveis por modulos FP8 do TransformerEngine e envolve o forward do modelo com TE FP8 autocast. Instale com `pip install 'simpletuner[transformerengine]'`; este preset e voltado para aceleradores CUDA Ada Lovelace, Hopper ou mais novos.

##### Otimizadores

O TorchAO inclui otimizadores 4bit e 8bit amplamente disponiveis: `ao-adamw8bit`, `ao-adamw4bit`

Tambem fornece dois otimizadores voltados para usuarios Hopper (H100 ou superior): `ao-adamfp8` e `ao-adamwfp8`

#### SDNQ (SD.Next Quantization Engine)

[SDNQ](https://github.com/disty0/sdnq) e uma biblioteca de quantizacao otimizada para treinamento que funciona em todas as plataformas: AMD (ROCm), Apple (MPS) e NVIDIA (CUDA). Ela fornece treinamento quantizado com arredondamento estocastico e estados de otimizador quantizados para eficiencia de memoria.

##### Niveis de precisao recomendados

**Para fine-tuning completo** (pesos do modelo sao atualizados):
- `uint8-sdnq` - Melhor equilibrio entre economia de memoria e qualidade
- `uint16-sdnq` - Maior precisao para qualidade maxima (ex.: Stable Cascade)
- `int16-sdnq` - Alternativa 16-bit com sinal
- `fp16-sdnq` - FP16 quantizado, maxima precisao com beneficios SDNQ
- `fp8-sdnq` - Pesos FP8 com matmul FP8 nativo do SDNQ, indicado para aceleradores H100/H200

**Para treinamento LoRA** (pesos base congelados):
- `int8-sdnq` - 8-bit com sinal, boa escolha geral
- `int6-sdnq`, `int5-sdnq` - Menor precisao, menos memoria
- `uint5-sdnq`, `uint4-sdnq`, `uint3-sdnq`, `uint2-sdnq` - Compressao agressiva

**Nota:** `int7-sdnq` esta disponivel mas nao e recomendado (lento e pouco menor que int8).

**Importante:** Abaixo de 5-bit, o SDNQ habilita automaticamente SVD (Singular Value Decomposition) com 8 passos para manter qualidade. SVD leva mais tempo para quantizar e nao e deterministico, por isso Disty0 fornece modelos SVD pre-quantizados no HuggingFace. SVD adiciona overhead de compute durante o treinamento, entao evite para fine-tuning completo onde pesos sao atualizados ativamente.

**Recursos principais:**
- Multi-plataforma: funciona igual em AMD, Apple e NVIDIA
- Otimizado para treinamento: usa arredondamento estocastico para reduzir acumulacao de erro de quantizacao
- Eficiente em memoria: suporta buffers de estado do otimizador quantizados
- Matmul desacoplado: precisao de peso e precisao de matmul sao independentes (INT8/FP8/FP16 disponivel)

##### Opcoes SDNQ Native Matmul

- `--sdnq_weights_dtype`{#-sdnq_weights_dtype} - Sobrescreve o dtype de armazenamento SDNQ, por exemplo `float8_e4m3fn`, `int8` ou `uint4`.
- `--sdnq_quantized_matmul_dtype`{#-sdnq_quantized_matmul_dtype} - Dtype de matmul: `auto`, `int8`, `float8_e4m3fn`, `fp8`, `float16` ou `fp16`.
- `--sdnq_group_size`{#-sdnq_group_size} - Tamanho do grupo de quantizacao. Use `-1` para matmul estatico de tensor inteiro; `fp8-sdnq` usa `-1` por padrao.
- `--sdnq_use_quantized_matmul`{#-sdnq_use_quantized_matmul} - Ativa ou desativa o matmul quantizado do SDNQ. Se nao definido, `fp8-sdnq` usa matmul FP8 nativo somente quando o modo compile do SDNQ e o suporte a matmul FP8 estao disponiveis; outros presets seguem a disponibilidade de compile do SDNQ.
- `--sdnq_compile_mode`{#-sdnq_compile_mode} - `auto`, `compile` ou `eager`. Controla o uso interno de `torch.compile` pelo SDNQ. Atualmente, o SDNQ requer modo compile para matmul quantizado; modo eager usa matmul dequantizado.
- `--sdnq_use_static_quantization`{#-sdnq_use_static_quantization}, `--sdnq_use_stochastic_rounding`{#-sdnq_use_stochastic_rounding}, `--sdnq_dequantize_fp32`{#-sdnq_dequantize_fp32} - Sobrescrevem defaults de quantizacao de treinamento SDNQ.
- `--sdnq_use_svd`{#-sdnq_use_svd}, `--sdnq_svd_rank`{#-sdnq_svd_rank}, `--sdnq_svd_steps`{#-sdnq_svd_steps} - Configuram SVDQuant para presets SDNQ de baixo bit.
- `--sdnq_use_hadamard`{#-sdnq_use_hadamard}, `--sdnq_hadamard_group_size`{#-sdnq_hadamard_group_size} - Ativam e configuram a rotacao Hadamard do SDNQ.
- `--sdnq_modules_to_not_convert`{#-sdnq_modules_to_not_convert}, `--sdnq_modules_to_not_use_matmul`{#-sdnq_modules_to_not_use_matmul} - Padroes de modulos como array JSON, arquivo ou lista separada por virgulas.
- `--sdnq_modules_dtype_dict`{#-sdnq_modules_dtype_dict}, `--sdnq_modules_quant_config`{#-sdnq_modules_quant_config} - Objetos JSON ou arquivos para overrides por modulo.

##### Otimizadores SDNQ

O SDNQ inclui otimizadores com buffers de estado quantizados opcionais para economia adicional de memoria:

- `sdnq-adamw` - AdamW com buffers de estado quantizados (uint8, group_size=32)
- `sdnq-adamw+no_quant` - AdamW sem estados quantizados (para comparacao)
- `sdnq-adafactor` - Adafactor com buffers quantizados
- `sdnq-came` - CAME com buffers quantizados
- `sdnq-lion` - Lion com buffers quantizados
- `sdnq-muon` - Muon com buffers quantizados
- `sdnq-muon+quantized_matmul` - Muon com matmul INT8 no zeropower

Todos os otimizadores SDNQ usam arredondamento estocastico por padrao e podem ser configurados com `--optimizer_config` para ajustes como `use_quantized_buffers=false` (desabilitar quantizacao de estado).

**Opcoes especificas do Muon:**
- `use_quantized_matmul` - Habilita matmul INT8/FP8/FP16 em zeropower_via_newtonschulz5
- `quantized_matmul_dtype` - Precisao de matmul: `int8` (GPUs consumer), `fp8` (datacenter), `fp16`
- `zeropower_dtype` - Precisao para zeropower (ignorada quando `use_quantized_matmul=True`)
- Prefixe args com `muon_` ou `adamw_` para valores diferentes em Muon vs fallback AdamW

**Modelos pre-quantizados:** Disty0 fornece modelos SVD uint4 pre-quantizados em [huggingface.co/collections/Disty0/sdnq](https://huggingface.co/collections/Disty0/sdnq). Carregue normalmente e depois converta com `convert_sdnq_model_to_training()` apos importar SDNQ (SDNQ deve ser importado antes do load para registrar no Diffusers).

**Nota sobre checkpointing:** Modelos SDNQ de treinamento sao salvos tanto em formato PyTorch nativo (`.pt`) para retomar treino quanto em formato safetensors para inferencia. O formato nativo e necessario para retomar corretamente porque a classe `SDNQTensor` usa serializacao customizada.

**Dica de espaco em disco:** Para economizar disco, voce pode manter apenas os pesos quantizados e usar o script [dequantize_sdnq_training.py](https://github.com/Disty0/sdnq/blob/main/scripts/dequantize_sdnq_training.py) para dequantizar quando necessario para inferencia.

### `--quantization_config`

- **O que**: Objeto JSON ou caminho de arquivo descrevendo overrides de `quantization_config` do Diffusers ao usar `--quantize_via=pipeline`.
- **Como**: Aceita JSON inline (ou arquivo) com entradas por componente. Chaves podem incluir `unet`, `transformer`, `text_encoder` ou `default`.
- **Exemplos**:

```json
{
  "unet": {"load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "bfloat16"},
  "text_encoder": {"quant_type": {"group_size": 128}}
}
```

Este exemplo habilita 4-bit NF4 BnB no UNet e TorchAO int4 no text encoder.

#### Torch Dynamo

Habilite `torch.compile()` na WebUI em **Hardware → Accelerate (advanced)** e defina **Torch Dynamo Backend** para seu compilador preferido (ex.: *inductor*). Toggles adicionais permitem escolher o **mode**, habilitar **dynamic shape** ou **regional compilation** para acelerar cold starts em transformers muito profundos.

A mesma configuracao pode ser expressa em `config/config.env`:

```bash
TRAINING_DYNAMO_BACKEND=inductor
```

Opcionalmente, combine com `--dynamo_mode=max-autotune` ou outras flags Dynamo expostas na UI para controle fino.

Note que os primeiros passos do treinamento serao mais lentos devido a compilacao em background.

Para persistir as configuracoes em `config.json`, adicione as chaves equivalentes:

```json
{
  "dynamo_backend": "inductor",
  "dynamo_mode": "max-autotune",
  "dynamo_fullgraph": false,
  "dynamo_dynamic": false,
  "dynamo_use_regional_compilation": true
}
```

Omitir entradas que voce quer herdar dos defaults do Accelerate (por exemplo, deixe `dynamo_mode` ausente para selecao automatica).

### `--dynamo_wrapper`

Seleciona o wrapper host do TorchInductor. `cpp` e o padrao e reduz overhead de dispatch; `python` preserva o comportamento de releases anteriores. A escolha faz parte do filename e manifesto da Mega-Cache.

### `--dynamo_cache_export`

Caminho opcional para um blob cumulativo do PyTorch Mega-Cache. O SimpleTuner carrega um blob compativel antes da compilacao, exporta apos o primeiro passo bem-sucedido do otimizador e verifica novas chaves de artefatos apos cada checkpoint e no encerramento. O manifesto `<caminho>.manifest.json` registra o runtime PyTorch/Triton/GPU e o SHA256. Shapes sem entrada sao compilados normalmente e seus artefatos entram na proxima exportacao. Carregue apenas caches confiaveis.
Quando o valor e um diretorio, termina em separador ou nao possui extensao, o SimpleTuner gera um filename estavel com base no modelo, runtime, acelerador e configuracao relevante ao grafo, procurando o mesmo nome no Hub.

### `--dynamo_cache_export_after_first_step`

Quando `true` (padrao), exporta a Mega-Cache apos o primeiro passo bem-sucedido. Use `false` para omitir apenas essa exportacao inicial; exportacoes em checkpoints e no final continuam ativas.

### `--dynamo_hub_repo_id`

Repositorio opcional do Hugging Face para recuperar e publicar o blob de `--dynamo_cache_export`. Blob e manifesto sao enviados juntos em um unico commit; um repositorio ausente e criado como privado. Falhas do Hub nao interrompem o treino e a exportacao local e preservada.

### `--attention_mechanism`

Mecanismos de atencao alternativos sao suportados, com diferentes niveis de compatibilidade e trade-offs:

- `diffusers` usa os kernels SDPA nativos do PyTorch.
- `xformers` habilita o kernel de atencao [xformers](https://github.com/facebookresearch/xformers) (treino + inferencia) quando o modelo expõe `enable_xformers_memory_efficient_attention`.
- `flash-attn`, `flash-attn-2`, `flash-attn-3` e `flash-attn-3-varlen` usam o helper `attention_backend` do Diffusers para rotear atencao para kernels FlashAttention v1/2/3. Instale os wheels `flash-attn` / `flash-attn-interface` correspondentes e note que FA3 exige GPUs Hopper.
- `flex` seleciona o backend FlexAttention do PyTorch 2.5 (FP16/BF16 em CUDA). Voce deve compilar/instalar os kernels Flex separadamente — veja [documentation/attention/FLEX.md](attention/FLEX.md).
- `kohaku-fa` usa kernels CuTe incluídos no A100 (sm_80), Ampere SM86 (série RTX 30/A40), Ada (série RTX 40/L40S, sm_89), Hopper (sm_90), RTX Blackwell (sm_120) e GB10 (DGX / RTX Spark, sm_121). Em B200/B300 (sm_100/sm_103), o Qwen4 usa CuTe. Os demais modelos usam o backend Gluon do [KohakuFA](https://github.com/KohakuBlueleaf/KohakuFA) incluído. `cuda` e `cuda13` incluem as dependências CuTe padrão: PyTorch >= 2.11, CUTLASS DSL >= 4.8, TVM FFI >= 0.1.14, Ninja >= 1.11 e compilador C++17; a extensão nativa é compilada no primeiro uso. O Gluon exige PyTorch >= 2.9 e Triton >= 3.7. Aceita Q/K/V FP16/BF16, máscaras booleanas, dimensões de cabeça 1..512 e GQA. CuTe preserva máximos de escores sem escala e normalização logarítmica separados, arredonda P e dS uma vez para o tipo de entrada, acumula produtos em FP32 e aplica a escala de dQ/dK após a acumulação. O delta do backward usa a saída forward efetivamente arredondada. Produtos batch/head acima de 65.535 usam grades de lançamento achatadas. Os agendamentos seguem a política determinística atual do PyTorch: backward com operações atômicas sem ordem definida gera erro no modo estrito e aviso no modo somente avisos. GB10 em Linux ARM64 exige PyTorch ARM64 com CUDA, `python -m pip install 'nvidia-cutlass-dsl[cu13]>=4.8,<4.9'` e `export CUTE_DSL_ARCH=sm_121a`. Os agendamentos FA4 opcionais e restritos exigem a [instalação exata validada upstream](https://github.com/SimpleTuner-io/KohakuFA-CuTe#install); o caminho CuTe padrão não exige pacote externo de atenção.
- `kohaku-fa-auto` é a política padrão de treinamento. Chamadas compatíveis em sm_80/sm_86/sm_89/sm_90/sm_120/sm_121 usam CuTe quando as dependências estão instaladas. CPU/MPS, GPUs não suportadas, B200/B300 (exceto Qwen4), entradas FP32, dropout, máscaras aditivas, formas não suportadas, paralelismo de contexto e atenção esparsa MiniMax-H3 usam SDPA nativo. A avaliação também usa atenção nativa. Erros de importação, compilação e execução dos kernels selecionados são propagados. Use `diffusers` para selecionar SDPA nativo explicitamente. Benchmarks de chamadas de atenção não demonstram aceleração do treinamento completo.
- `metal-flash-attention` usa o backend PyTorch custom-op do Universal Metal Flash Attention no Apple Silicon. Instale primeiro o pacote UMFA `examples/pytorch-custom-op-ffi`; o SimpleTuner roteia a atencao pelo dispatcher MPS SDPA do PyTorch, que os builds UMFA atuais registram. Chamadas SDPA MPS FP32/FP16/BF16 4D elegiveis — qualquer quantidade de heads incluindo single-head, qualquer sequence length, layouts transposed estilo FLUX, masks bool/additive de ate 4D e chamadas causais (treinamento incluido — o backward causal passa paridade exata de gradientes) — sao codificadas diretamente no command stream MPS do PyTorch sem sincronizacao por chamada, e entradas FP16/BF16 usam kernels nativos de baixa precisao sem promocao a FP32. Chamadas com dropout ou `enable_gqa` fazem fallback para PyTorch SDPA; builds antigos `PrivateUse1` sao ignorados por tensores `torch.device("mps")`. O SimpleTuner executa verificacoes iniciais de paridade FP32/FP16/BF16 forward e autograd, alem de paridade causal forward, e rejeita builds UMFA que nao batam numericamente ou que nao exponham `get_dispatch_stats()`. `metal-flash-attention-int8` e `metal-flash-attention-int4` definem o modo global de quantizacao blockwise do UMFA com `set_quantization_mode(ext.QUANT_INT8, ext.QUANT_BLOCK_WISE)` ou `set_quantization_mode(ext.QUANT_INT4, ext.QUANT_BLOCK_WISE)`, limpam esse modo ao trocar de backend e exigem uma verificacao inicial adicional de saidas com autograd, gradientes multi-head finitos, suporte dispatcher-level a bool/additive masks e nenhum fallback PyTorch. Use `metal_sdpa_extension.get_dispatch_stats()` durante uma execucao para confirmar que `fp32_instream` (ou `quantized_autograd` para os aliases quantized) aumenta e `pytorch_fallback` fica em `0`; bool masks all-true tambem aumentam `mask_all_true_skipped`. A extensao tambem expoe `rope_scaled_dot_product_attention`, um entry point RoPE+SDPA fundido seguindo a convencao rotary interleaved-pair de FLUX.1/FLUX.2/Krea2/Z-Image; o treinamento flui por um autograd fundido (rotacao inversa em dQ/dK no backward); chamadas com gradientes usando mask ou GQA fazem fallback para rotacao eager.
- `native-efficient`, `native-flash`, `native-math`, `native-npu` e `native-xla` selecionam o backend nativo correspondente. O cuDNN SDPA fica desativado no treino e na inferência porque pode gerar gradientes NaN com entradas finitas, inclusive no cuDNN 9.27. As opções `cudnn` e `native-cudnn` são rejeitadas; use `kohaku-fa-auto` ou `native`.
- `sla` habilita [Sparse–Linear Attention (SLA)](https://github.com/thu-ml/SLA), fornecendo um kernel hibrido esparso/linear ajustavel para treino e validacao sem gating adicional.
  - Instale o pacote SLA (por exemplo via `pip install -e ~/src/SLA`) antes de selecionar esse backend.
  - O SimpleTuner salva os pesos de projecao aprendidos do SLA em `sla_attention.pt` dentro de cada checkpoint; mantenha esse arquivo junto ao checkpoint para que resumes e inferencia mantenham o estado treinado.
  - Como o backbone e ajustado em torno do comportamento hibrido do SLA, o SLA sera necessario na inferencia tambem. Veja `documentation/attention/SLA.md`.
  - Use `--sla_config '{"topk":0.15,"blkq":32,"tie_feature_map_qk":false}'` (JSON ou sintaxe de dict Python) para override de defaults do SLA se precisar experimentar.
- `sageattention`, `sageattention-int8-fp16-triton`, `sageattention-int8-fp16-cuda` e `sageattention-int8-fp8-cuda` envolvem os kernels [SageAttention](https://github.com/thu-ml/SageAttention). Sao orientados a inferencia e devem ser usados com `--sageattention_usage` para evitar treinamento acidental.
  - Em termos simples, SageAttention reduz o custo de compute para inferencia

O pacote CuTe incluído também exporta `neighborhood_attention(q, k, v, spatial_shape=(height, width), window_size=(window_h, window_w), scale=None)` para atenção de vizinhança 2D explícita sem NATTEN. Exige tensores CUDA FP16/BF16 com formas idênticas `[batch, heads, height*width, 64]`, passo e dilatação um e janelas que caibam na forma espacial. As janelas nas bordas se deslocam para dentro, inclusive as de tamanho par. A escala padrão é `0.125`; há suporte a autograd e `torch.compile`. Esta API é independente da seleção do backend SDPA e dos kernels de vizinhança 3D do decodificador LTX.

> ℹ️ Os seletores Flash/Flex/PyTorch dependem do dispatcher `attention_backend` do Diffusers, entao atualmente beneficiam modelos estilo transformer que ja usam esse caminho (Flux, Wan 2.x, LTXVideo, QwenImage, etc.). UNets SD/SDXL classicos ainda usam SDPA do PyTorch diretamente.

Usar `--sageattention_usage` para habilitar treino com SageAttention deve ser feito com cuidado, pois ele nao rastreia nem propaga gradientes das implementacoes CUDA customizadas para linears QKV.

- Isso resulta em camadas totalmente nao treinadas, o que pode causar colapso do modelo ou pequenas melhorias em treinos curtos.

---

## 📰 Publishing


### `--hf_dataset_token_names`

Contas para download de dados. Lista JSON ordenada de contas usadas em rodízio na leitura de dados com Webshart e Hugging Face. Salve o token de leitura de cada conta em Publishing → Authentication. Os trabalhos gerenciados recebem as credenciais na inicialização. Na CLI, configure as variáveis de ambiente do worker, por exemplo `SIMPLETUNER_HF_TOKEN_TRANSFER2`. Os uploads usam a conta de publicação.

```json
{"hf_dataset_token_names": ["transfer", "transfer2", "transfer3"]}
```

### `--push_to_hub`

- **O que**: Se fornecido, seu modelo sera enviado para o [Huggingface Hub](https://huggingface.co) quando o treinamento terminar. Usar `--push_checkpoints_to_hub` tambem envia cada checkpoint intermediario.

### `--push_checkpoints_to_hub`

Envia os checkpoints intermediários ao mesmo repositório do Hugging Face durante o treinamento. Por padrão, cada envio atualiza a raiz do repositório e cria uma cópia em `checkpoint-<step>/`. Se `--push_to_hub` estiver ativado e esta opção estiver desativada, o modelo será enviado apenas ao fim do treinamento.

### `--hub_checkpoint_root_only`

Quando `--push_to_hub` e `--push_checkpoints_to_hub` estiverem ativados, habilite esta opção para atualizar apenas a raiz do repositório a cada checkpoint. Ela vem desativada por padrão. A opção não remove pastas de checkpoints que já existem no repositório remoto nem altera a retenção de checkpoints locais.

```json
{
  "push_to_hub": true,
  "push_checkpoints_to_hub": true,
  "hub_checkpoint_root_only": true
}
```

### `--push_to_hub_background`

- **O que**: Faz upload para o Hugging Face Hub em um worker de background para que envios de checkpoint nao pausem o loop de treinamento.
- **Por que**: Mantem treino e validacao rodando enquanto os uploads ocorrem de forma assincrona. Os uploads finais ainda sao aguardados antes do encerramento para que falhas aparecam.

### `--webhook_config`

- **O que**: Configuracao para alvos de webhook (ex.: Discord, endpoints customizados) para receber eventos de treinamento em tempo real.
- **Por que**: Permite monitorar execucoes com ferramentas externas e dashboards, recebendo notificacoes em etapas-chave.
- **Notas**: O campo `job_id` nos payloads de webhook pode ser preenchido definindo a variavel de ambiente `SIMPLETUNER_JOB_ID` antes do treinamento:
  ```bash
  export SIMPLETUNER_JOB_ID="my-training-run-name"
  python train.py
  ```
Isso e util para ferramentas de monitoramento que recebem webhooks de varios treinos para identificar qual config enviou cada evento. Se SIMPLETUNER_JOB_ID nao estiver definido, job_id sera null nos payloads.

### `--return_worker_outputs`

Ative **Return Remote Worker Outputs** em Publishing para um job enviado a um worker GPU. Ao concluir o treinamento, o worker envia os arquivos de saída em partes ao orquestrador pela URL autenticada que já usa. Baixe o arquivo completo nos detalhes do job. A opção não precisa de armazenamento de objetos nem copia checkpoints durante o treino. Não afeta o treinamento local.

Antes de iniciar um worker GPU, a interface web verifica o destino dos resultados. Para Vast.ai, escolha o retorno ao orquestrador, um repositório do Hub com token de escrita ou um bucket S3/R2 com chaves de acesso. Em workers autogerenciados, também é possível optar por manter os arquivos no worker. O orquestrador extrai os arquivos em `output_dir/<job-id>` para que Checkpoints possa acessá-los após a desconexão. Reserve espaço para o arquivo e o conteúdo extraído.

### `--publishing_config`

- **O que**: JSON/dict/caminho de arquivo opcional descrevendo destinos de publicacao fora do Hugging Face (S3 compativel, Backblaze B2, Azure Blob Storage, Dropbox).
- **Por que**: Espelha o parsing de `--webhook_config` para que voce envie artefatos alem do Hub. A publicacao roda no processo principal apos a validacao usando o `output_dir` atual.
- **Notas**: Provedores sao aditivos a `--push_to_hub`. Instale os SDKs (ex.: `boto3`, `azure-storage-blob`, `dropbox`) dentro da sua `.venv` quando habilitar. Veja `documentation/publishing/README.md` para exemplos completos.

### `--hub_model_id`

- **O que**: Nome do modelo no Huggingface Hub e diretorio local de resultados.
- **Por que**: Esse valor e usado como nome de diretorio sob `--output_dir`. Se `--push_to_hub` for fornecido, isso vira o nome do modelo no Huggingface Hub.

### `--model_card_base_model`

- **O que**: ID do repositório base no Hugging Face usado no model card gerado e no exemplo genérico de inferência com LoRA.
- **Padrão**: Não definido; usa `--pretrained_model_name_or_path` quando ele é um ID do Hub. Caminhos locais são substituídos por `<model_family>/unknown-model`.
- **Quando**: Defina ao treinar com um checkpoint local ou incluído no contêiner cujo repositório original é conhecido. Isso altera os metadados publicados, não os pesos carregados para o treinamento. Use um ID como `black-forest-labs/flux-3-image-klein-base`, não um caminho de arquivo nem uma URL.

### `--modelspec_comment`

- **O que**: Texto incorporado nos metadados do arquivo safetensors como `modelspec.comment`
- **Padrao**: None (desabilitado)
- **Notas**:
  - Visivel em visualizadores de modelo externos (ComfyUI, ferramentas de info de modelo)
  - Aceita uma string ou array de strings (unidas com quebras de linha)
  - Suporta placeholders `{env:VAR_NAME}` para substituicao de variaveis de ambiente
  - Suporta `{current_step}`, `{current_epoch}` e `{timestamp}` quando o metadata e gravado
  - `{timestamp}` usa um valor UTC em formato ISO 8601
  - Cada checkpoint usa o valor de configuracao atual no momento do salvamento

**Exemplo (string)**:
```json
{
  "modelspec_comment": "Treinado no meu dataset customizado v2.1"
}
```

**Exemplo (array para multiplas linhas)**:
```json
{
  "modelspec_comment": [
    "Execucao de treino: experiment-42",
    "Dataset: custom-portraits-v2",
    "Notas: {env:TRAINING_NOTES}"
  ]
}
```

### `--disable_benchmark`

- **O que**: Desabilita a validacao/benchmark inicial que ocorre no passo 0 do modelo base. Essas saidas sao costuradas no lado esquerdo das imagens de validacao do modelo treinado.

## 📂 Armazenamento e gerenciamento de dados

### `--data_backend_config`

- **O que**: Caminho para sua configuracao de dataset do SimpleTuner.
- **Por que**: Multiplos datasets em midias diferentes podem ser combinados em uma unica sessao de treinamento.
- **Notas**:
  - Valores de string carregados de `config.json` e `config.toml` suportam `{env:VAR_NAME}`
  - Valores de string dentro do `multidatabackend.json` referenciado tambem suportam `{env:VAR_NAME}`
- **Exemplo**: Veja [multidatabackend.json.example](https://github.com/bghira/SimpleTuner/blob/main/config/multidatabackend.json.example) para um exemplo de configuracao e [este documento](DATALOADER.md) para mais informacoes sobre o data loader.

### `--override_dataset_config`

- **O que**: Quando fornecido, permite ao SimpleTuner ignorar diferencas entre a configuracao cacheada dentro do dataset e os valores atuais.
- **Por que**: Quando o SimpleTuner roda pela primeira vez em um dataset, ele cria um documento de cache contendo informacoes sobre tudo nesse dataset. Isso inclui a configuracao do dataset, incluindo valores de "crop" e "resolution". Mudar esses valores arbitrariamente ou por acidente pode fazer seus treinos falharem aleatoriamente, entao e altamente recomendado nao usar esse parametro e resolver as diferencas de outra forma.

### `--data_backend_sampling`

- **O que**: Ao usar multiplos data backends, a amostragem pode usar estrategias diferentes.
- **Opcoes**:
  - `round-robin` - Usa um lote de cada conjunto ativo na ordem da configuração. O primeiro conjunto habilitado deve permanecer ativo e define a duração da época. Conjuntos menores se repetem conforme necessário. Use probabilidade 1 para habilitar um conjunto ou 0 para ignorá-lo. Grupos de sliders e decaimento de probabilidade não são aceitos.
  - `uniform` usa os pesos `probability` dos datasets ativos. Com pesos iguais, cada dataset tem a mesma chance por sorteio.
  - `auto-weighting` (padrão) multiplica `probability` pelo número de lotes de treino do dataset. Com `probability` igual, o dobro de lotes dá o dobro de peso. `disable_after_epoch_step` pode reduzir esse peso durante a época.

### `--native_pass_seed_stride`

Na amostragem nativa do Webshart com mistura `round-robin`, cada nova passagem por um conjunto de dados mais curto soma este inteiro positivo à semente de amostragem, módulo 2⁶⁴. O padrão é `1`. A primeira passagem usa a semente original. Mantenha o mesmo incremento ao retomar. Um `webshart.shuffle_seed` explícito continua determinando a ordem dos shards de forma independente.

### `--vae_enable_tiling`

Use `--vae_enable_tiling=true` para ativar o processamento em blocos do VAE desde o início. Mesmo com a opção false, um VAE CUDA compatível ativa blocos automaticamente após falta de memória durante a codificação ou decodificação e repete essa chamada uma vez. Os blocos permanecem ativos nas chamadas seguintes. Se já estiverem ativos, não forem suportados ou a nova tentativa falhar, o erro é propagado. Outros erros e falta de memória fora do CUDA não são repetidos.

### `--vae_cache_scan_behaviour`

- **O que**: Configura o comportamento da varredura de integridade.
- **Por que**: Um dataset pode ter configuracoes incorretas aplicadas em varios pontos do treinamento, por exemplo, se voce deletar acidentalmente os arquivos `.json` de cache do dataset e trocar a configuracao do data backend para usar imagens quadradas em vez de aspect-crops. Isso resulta em um cache de dados inconsistente, que pode ser corrigido definindo `scan_for_errors` como `true` no seu `multidatabackend.json`. Quando essa varredura roda, ela usa `--vae_cache_scan_behaviour` para decidir como resolver a inconsistencias: `recreate` (padrao) remove a entrada de cache ofensora para que seja recriada, e `sync` atualiza os metadados do bucket para refletir a realidade do sample de treino. Valor recomendado: `recreate`.

### `--enable_nsfw_check`

- **O que**: Habilita enforcement de classificadores NSFW durante o pre-processamento do cache VAE.
- **Padrao**: `false`.
- **Notas**: Apenas samples ainda sem cache que o VAE cache vai processar sao verificados. Caches VAE existentes e `skip_file_discovery=vae` sao confiados e nao sao reescaneados.
- **Mais informacoes**: Veja [NSFW.pt-BR.md](NSFW.pt-BR.md) para notas de privacidade e responsabilidade, e [DATALOADER.pt-BR.md#nsfw-classifier-checks-during-vae-caching](DATALOADER.pt-BR.md#nsfw-classifier-checks-during-vae-caching) para detalhes do cache VAE.

### `--nsfw_check_models`

- **O que**: Lista CSV de modelos de classificacao de imagem do Hugging Face Transformers. Um threshold por modelo pode ser anexado com `:threshold=0.5`.
- **Padrao**: `Falconsai/nsfw_image_detection:threshold=0.5,AdamCodd/vit-base-nsfw-detector:threshold=0.5`.
- **Notas**: Apenas modelos Transformers padrao sao suportados. `trust_remote_code` nao e habilitado, e classificadores baseados em `timm` nao sao carregados.

### `--nsfw_check_min_votes`

- **O que**: Quantidade de classificadores configurados que precisam retornar NSFW antes de um frame ser rejeitado.
- **Padrao**: `2`.
- **Notas**: Deve ser pelo menos `1` e nao pode ser maior que a quantidade de classificadores configurados.

### `--nsfw_check_backend_types`

- **O que**: Lista CSV de valores `type` de data backend que devem ser verificados.
- **Padrao**: `all`.
- **Exemplo**: `local,huggingface,csv,aws`.

### `--nsfw_check_sample_types`

- **O que**: Lista CSV de valores `dataset_type` que devem ser verificados.
- **Padrao**: `image,conditioning`.
- **Notas**: Datasets de avaliacao nao sao verificados.

### `--delete_nsfw_images`

- **O que**: Deleta samples rejeitados pelo classificador NSFW quando o backend suporta delecao.
- **Padrao**: `false`.
- **Notas**: Quando desabilitado, os samples rejeitados sao removidos dos metadados da execucao atual, mas continuam no dataset de origem.

### `--nsfw_check_video_frame_count`

- **O que**: Numero de frames amostrados de entradas de video ou conditioning com multiplos frames.
- **Padrao**: `3`.

### `--nsfw_check_video_frame_selection`

- **O que**: Modo de selecao de frames para verificacoes NSFW em video.
- **Padrao**: `uniform`.
- **Opcoes**: `uniform`, `first`, `middle`.

### `--nsfw_check_video_min_flagged_frames`

- **O que**: Numero de frames de video verificados que precisam ser rejeitados antes de rejeitar o sample inteiro.
- **Padrao**: `1`.

### `--dataloader_prefetch`

- **O que**: Busca lotes com antecedencia.
- **Por que**: Especialmente com batch sizes grandes, o treino vai "pausar" enquanto samples sao lidos do disco (mesmo NVMe), impactando metricas de utilizacao da GPU. Habilitar prefetch mantem um buffer cheio de lotes completos para que possam ser carregados instantaneamente.

> ⚠️ Isso e relevante apenas para H100 ou superior em baixa resolucao onde I/O vira o gargalo. Para a maioria dos casos, e uma complexidade desnecessaria.

### `--dataloader_prefetch_qlen`

- **O que**: Aumenta ou reduz o numero de lotes mantidos em memoria.
- **Por que**: Quando prefetch esta habilitado, o padrao e manter 10 entradas por GPU/processo em memoria. Esse valor pode ser ajustado para preparar mais ou menos lotes.

### `--dataloader_prefetch_device_threshold_mb`

- **O que**: Carga minima unica do lote na CPU, em MiB, que o prefetch fixa na memoria e transfere em um stream CUDA dedicado. `0` desativa o staging no dispositivo.
- **Por que**: Embeddings em cache muito grandes podem serializar a transferencia para o dispositivo com o trabalho do modelo. Esta opcao sobrepoe a transferencia ao calculo da GPU.
- **Memoria**: Cada entrada preparada na fila consome memoria fixa do host e memoria do acelerador. Comece com `dataloader_prefetch_qlen: 2` e meça antes de aumentar.
- **Compatibilidade**: Requer `dataloader_prefetch: true` e CUDA. Nao e compativel com paralelismo de contexto.

### `--compress_disk_cache`

- **O que**: Compacta em disco os caches de VAE e embeddings de texto.
- **Por que**: O encoder T5 usado por DeepFloyd, SD3 e PixArt gera embeddings de texto muito grandes que ficam quase vazios para legendas curtas ou redundantes. Habilitar `--compress_disk_cache` pode reduzir o espaco em ate 75%, com economia media de 40%.

> ⚠️ Voce precisara remover manualmente os diretorios de cache existentes para que sejam recriados com compactacao pelo trainer.

---

## 🌈 Processamento de imagem e texto

Muitas configuracoes sao definidas no [dataloader config](DATALOADER.md), mas estas se aplicam globalmente.

### `--resolution_type`

- **O que**: Diz ao SimpleTuner se deve usar calculos por `area` ou por aresta de pixel. Uma abordagem hibrida `pixel_area` tambem e suportada, permitindo usar pixel em vez de megapixel para medidas de `area`.
- **Opcoes**:
  - `resolution_type=pixel_area`
    - Um valor de `resolution` 1024 sera mapeado internamente para uma medida de area precisa para bucketing eficiente.
    - Exemplos para `1024`: 1024x1024, 1216x832, 832x1216
  - `resolution_type=pixel`
    - Todas as imagens no dataset terao sua menor aresta redimensionada para essa resolucao, o que pode resultar em alto uso de VRAM devido ao tamanho das imagens resultantes.
    - Exemplos para `1024`: 1024x1024, 1766x1024, 1024x1766
  - `resolution_type=area`
    - **Deprecated**. Use `pixel_area`.

### `--resolution`

- **O que**: Resolucao de entrada expressa em tamanho de aresta em pixels
- **Padrao**: 1024
- **Nota**: Este e o padrao global, se um dataset nao definir resolucao.

### Programação e prompts de validação

`validation_step_interval` (alias: `validation_steps`) executa a validação a cada N passos de treinamento (padrão: `100`). Use `validation_epoch_interval` para agendar também por épocas concluídas. Defina `validation_disable: true` para pular a geração. Use `validation_prompt` para fixar o prompt e `num_validation_images` para definir quantas amostras serão geradas por prompt (padrão: `1`).

Na interface web, **Settings → Configuration → Validation steps to keep** (`validation_history_steps`) controla quantos passos concluídos o **Training Events** mantém na memória entre todos os jobs. O padrão é 32 passos. Os administradores podem escolher de 1 a 500, com um limite compartilhado de 500 eventos de saída. Essa configuração preserva a programação da validação e os arquivos salvos.

#### Opções do pipeline por prompt

Adicione `pipeline_options` a uma entrada do arquivo JSON de `user_prompt_library` ou expanda **Pipeline options** no editor de prompts. Durante a validação integrada e a inferência com checkpoints, o SimpleTuner passa cada par chave-valor como argumento nomeado ao pipeline. O segundo prompt usa `guidance_scale=4` e `num_inference_steps=30`. O primeiro mantém os valores padrão do treinamento.

```json
{
  "fox": "A fox in a pine forest",
  "fox_cfg4": {
    "prompt": "A fox in a pine forest",
    "pipeline_options": {"guidance_scale": 4, "num_inference_steps": 30}
  }
}
```

Use nomes de argumentos aceitos pelo pipeline. Objetos aninhados permanecem intactos. Pipelines com assinatura explícita ignoram chaves desconhecidas. O SimpleTuner reserva `generator`, `callback` e `callback_on_step_end`.

### `--validation_resolution`

- **O que**: Resolucao de saida, em pixels, ou no formato `larguraxaltura`, como `1024x1024`. Multiplas resolucoes podem ser definidas, separadas por virgulas.
- **Por que**: Todas as imagens geradas durante a validacao terao essa resolucao. Util se o modelo estiver sendo treinado com resolucao diferente.

### `--validation_method`

- **O que**: Escolhe como as validacoes sao executadas.
- **Opcoes**: `simpletuner-local` (padrao) roda o pipeline embutido; `external-script` roda um executavel fornecido pelo usuario.
- **Por que**: Permite delegar validacao a um sistema externo sem pausar o treino para pipeline local.

### `--validation_external_script`

- **O que**: Executavel para rodar quando `--validation_method=external-script`. Usa separacao estilo shell, entao coloque aspas no comando.
- **Placeholders**: Voce pode embutir estes tokens (formatados com `.format`) para passar contexto de treino. Valores ausentes sao substituidos por string vazia, salvo quando indicado:
  - `{local_checkpoint_path}` → diretorio do ultimo checkpoint dentro de `output_dir` (requer ao menos um checkpoint).
  - `{global_step}` → passo global atual.
  - `{tracker_run_name}` → valor de `--tracker_run_name`.
  - `{tracker_project_name}` → valor de `--tracker_project_name`.
  - `{model_family}` → valor de `--model_family`.
  - `{model_type}` / `{lora_type}` → tipo de modelo e variante LoRA.
  - `{huggingface_path}` → valor de `--hub_model_id` (se definido).
  - `{remote_checkpoint_path}` → URL remota do ultimo upload (vazio para hook de validacao).
  - Qualquer valor `validation_*` no config (ex.: `validation_num_inference_steps`, `validation_guidance`, `validation_noise_scheduler`).
- **Exemplo**: `--validation_external_script="/opt/tools/validate.sh {local_checkpoint_path} {global_step}"`

### `--validation_external_background`

- **O que**: Quando definido, `--validation_external_script` e iniciado em background (fire-and-forget).
- **Por que**: Mantem o treinamento rodando sem esperar o script externo; codigos de saida nao sao verificados nesse modo.

### `--post_upload_script`

- Após cada validação integrada concluída (manual pela WebUI, agendada ou benchmark do modelo base), o script também é executado quando nenhum provedor de publicação está configurado. Nesse caso, `{local_checkpoint_path}` é `output_dir` (não é necessário um checkpoint), e `{remote_checkpoint_path}` fica vazio. Os provedores configurados mantêm um hook por upload bem-sucedido, com os caminhos retornados; uploads com falha não acionam um hook local. Validações ignoradas, com falha ou canceladas e a inicialização de scripts externos não acionam esse hook de conclusão.
- **O que**: Executavel opcional rodado apos cada provedor de publicacao e upload no Hugging Face Hub terminar (modelo final e uploads de checkpoints). Roda de forma assincrona para nao bloquear o treinamento.
- **Placeholders**: Mesmas substituicoes de `--validation_external_script`, mais `{remote_checkpoint_path}` (URI retornada pelo provedor) para que voce encaminhe a URL publicada para sistemas downstream.
- **Notas**:
  - Scripts rodam por provedor/upload; erros sao logados, mas nao param o treino.
  - Scripts tambem sao chamados quando nao ha upload remoto, entao voce pode usa-los para automacao local (ex.: rodar inferencia em outra GPU).
  - O SimpleTuner nao consome resultados do seu script — registre diretamente no tracker se quiser metricas ou imagens.
- **Exemplo**:
  ```bash
  --post_upload_script='/opt/hooks/notify.sh {remote_checkpoint_path} {tracker_project_name} {tracker_run_name}'
  ```
  Onde `/opt/hooks/notify.sh` pode postar no seu sistema de tracking:
  ```bash
  #!/usr/bin/env bash
  REMOTE="$1"
  PROJECT="$2"
  RUN="$3"
  curl -X POST "https://tracker.internal/api/runs/${PROJECT}/${RUN}/artifacts" \
       -H "Content-Type: application/json" \
       -d "{\"remote_uri\":\"${REMOTE}\"}"
  ```
- **Exemplos funcionais**:
  - `simpletuner/examples/_shared/external-validation/replicate_post_upload.py` mostra um hook Replicate que consome `{remote_checkpoint_path}`, `{model_family}`, `{model_type}`, `{lora_type}` e `{huggingface_path}` para disparar inferencia apos uploads.
  - `simpletuner/examples/_shared/external-validation/wavespeed_post_upload.py` mostra um hook WaveSpeed usando os mesmos placeholders mais o polling assincrono do WaveSpeed.
  - `simpletuner/examples/_shared/external-validation/fal_post_upload.py` mostra um hook fal.ai Flux LoRA (requer `FAL_KEY`).
  - `simpletuner/examples/_shared/external-validation/use_second_gpu.py` roda inferencia Flux LoRA em uma GPU secundaria e funciona mesmo sem uploads remotos.

### `--post_checkpoint_script`

- **O que**: Executavel para rodar imediatamente apos cada diretorio de checkpoint ser gravado em disco (antes de qualquer upload). Roda de forma assincrona no processo principal.
- **Placeholders**: Mesmas substituicoes de `--validation_external_script`, incluindo `{local_checkpoint_path}`, `{global_step}`, `{tracker_run_name}`, `{tracker_project_name}`, `{model_family}`, `{model_type}`, `{lora_type}`, `{huggingface_path}` e qualquer valor `validation_*` de config. `{remote_checkpoint_path}` resolve para vazio nesse hook.
- **Notas**:
  - Dispara para checkpoints agendados, manuais e rolling assim que terminam de salvar localmente.
  - Util para acionar automacoes locais (copiar para outro volume, rodar avaliacao) sem esperar uploads terminarem.
- **Exemplo**:
  ```bash
  --post_checkpoint_script='/opt/hooks/run_eval.sh {local_checkpoint_path} {global_step}'
  ```

### `--deepfloyd_validation_pipeline_mode`

- **O que**: Controla o encadeamento de estagios na validacao do DeepFloyd.
- **Opcoes**: `auto`, `trained-stage`, `full-pipeline`
- **Padrao**: `auto`
- **Por que**: `auto` executa DeepFloyd stage I -> stage II para validacao por prompt, enquanto validacao explicita com imagens de dataset usa apenas o estagio treinado. Use `trained-stage` para manter validacao de um unico estagio, ou `full-pipeline` para forcar o carregamento dos estagios fixos.

### `--deepfloyd_validation_stage1_model`

- **O que**: Modelo fixo de stage I usado ao validar um stage II treinado pela pipeline completa.
- **Padrao**: `DeepFloyd/IF-I-XL-v1.0`

### `--deepfloyd_validation_stage2_model`

- **O que**: Modelo fixo de stage II usado ao validar um stage I treinado pela pipeline completa.
- **Padrao**: `DeepFloyd/IF-II-M-v1.0`

### `--deepfloyd_validation_stage3_mode`

- **O que**: Upscaler terminal opcional apos o DeepFloyd stage II.
- **Opcoes**: `none`, `sd-x4-upscaler`
- **Padrao**: `none`
- **Por que**: O stage III nao lancado do DeepFloyd era essencialmente um upscaler 4x. `sd-x4-upscaler` usa `stabilityai/stable-diffusion-x4-upscaler` nessa funcao.

### `--deepfloyd_validation_stage3_model`

- **O que**: Repositorio do modelo usado quando `--deepfloyd_validation_stage3_mode=sd-x4-upscaler`.
- **Padrao**: `stabilityai/stable-diffusion-x4-upscaler`

### `--deepfloyd_validation_stage1_num_inference_steps`

- **O que**: Sobrescrita opcional do numero de passos de validacao do stage I.
- **Padrao**: Usa `--validation_num_inference_steps`, limitado a 30 no stage I.

### `--deepfloyd_validation_stage2_num_inference_steps`

- **O que**: Sobrescrita opcional do numero de passos de validacao do stage II.
- **Padrao**: Usa `--validation_num_inference_steps`

### `--deepfloyd_validation_stage1_guidance`

- **O que**: Sobrescrita opcional da guidance de validacao do stage I.
- **Padrao**: Usa `--validation_guidance`

### `--deepfloyd_validation_stage2_guidance`

- **O que**: Sobrescrita opcional da guidance de validacao do stage II.
- **Padrao**: Usa `--validation_guidance`

### `--deepfloyd_validation_stage3_guidance`

- **O que**: Sobrescrita opcional da guidance do upscaler SD x4.
- **Padrao**: Usa `--validation_guidance`

### `--deepfloyd_validation_stage3_noise_level`

- **O que**: Nivel de ruido passado ao upscaler SD x4.
- **Padrao**: `100`

### `--wan_validation_load_other_stage`

- **O que**: Carrega o stage oposto do Wan 2.2 durante a validacao.
- **Padrao**: `false`
- **Por que**: Wan 2.2 e flavours staged compativeis, como AnimeGen, podem treinar cada stage separadamente. Ao ativar, o stage par fixo e carregado para que a validacao use a pipeline completa de dois stages e troque denoisers no boundary configurado.

### `--sdxl_validation_pipeline_mode`

- **Opcoes**: `trained-stage`, `full-pipeline`
- **Padrao**: `trained-stage`
- **O que**: Escolhe se a validacao SDXL executa apenas o stage treinado ou a pipeline dividida base/refiner.
- **Por que**: `full-pipeline` executa o stage 1 ate `1 - refiner_training_strength` com saida latente e depois continua pelo stage 2 a partir do mesmo boundary do schedule.

### `--sdxl_validation_stage1_model`

- **O que**: Modelo SDXL fixo de stage 1/base usado quando a validacao full-pipeline refina com um modelo de stage 2 treinado.
- **Padrao**: inferido da versao SDXL selecionada, normalmente `stabilityai/stable-diffusion-xl-base-1.0`

### `--sdxl_validation_stage2_model`

- **O que**: Modelo SDXL fixo de stage 2/refiner usado quando a validacao full-pipeline executa primeiro um modelo de stage 1 treinado.
- **Padrao**: inferido da versao SDXL selecionada, normalmente `stabilityai/stable-diffusion-xl-refiner-1.0`

### `--pixart_validation_pipeline_mode`

- **Opcoes**: `trained-stage`, `full-pipeline`
- **Padrao**: `trained-stage`
- **O que**: Escolhe se a validacao PixArt executa apenas o stage treinado ou a pipeline dividida v0.7.
- **Por que**: `full-pipeline` executa o stage 1 ate `1 - refiner_training_strength` com saida latente e depois continua pelo stage 2 a partir do mesmo boundary do schedule.

### `--pixart_validation_stage1_model`

- **O que**: Modelo PixArt fixo de stage 1 usado quando a validacao full-pipeline refina com um modelo de stage 2 treinado.
- **Padrao**: `terminusresearch/pixart-900m-1024-ft-v0.7-stage1`

### `--pixart_validation_stage2_model`

- **O que**: Modelo PixArt fixo de stage 2 usado quando a validacao full-pipeline executa primeiro um modelo de stage 1 treinado.
- **Padrao**: `terminusresearch/pixart-900m-1024-ft-v0.7-stage2`

### `--validation_adapter_path`

- **O que**: Carrega temporariamente um unico adaptador LoRA durante validacoes agendadas.
- **Formatos**:
  - Repo Hugging Face: `org/repo` ou `org/repo:weight_name.safetensors` (padrao `pytorch_lora_weights.safetensors`).
  - Caminho local para arquivo ou diretorio apontando para um adaptador safetensors.
- **Notas**:
  - Mutuamente exclusivo com `--validation_adapter_config`; fornecer ambos gera erro.
  - O adaptador so e anexado durante validacoes (pesos base de treino permanecem intactos).

### `--validation_adapter_name`

- **O que**: Identificador opcional para aplicar ao adaptador temporario carregado via `--validation_adapter_path`.
- **Por que**: Controla como a execucao e rotulada nos logs/WebUI e garante nomes previsiveis quando varios adaptadores sao testados em sequencia.

### `--validation_adapter_strength`

- **O que**: Multiplicador de forca aplicado ao habilitar o adaptador temporario (padrao `1.0`).
- **Por que**: Permite varrer escalas LoRA mais leves/pesadas durante validacao sem alterar o estado do treino; aceita qualquer valor maior que zero.

### `--validation_adapter_mode`

- **Opcoes**: `adapter_only`, `comparison`, `none`
- **O que**:
  - `adapter_only`: roda validacoes apenas com o adaptador temporario anexado.
  - `comparison`: gera amostras do modelo base e com adaptador para comparacao lado a lado.
  - `none`: ignora anexar o adaptador (util para desativar o recurso sem apagar flags CLI).

### `--validation_adapter_config`

- **O que**: Arquivo JSON ou JSON inline que descreve varias combinacoes de adaptadores para iterar.
- **Formato**: Um array de entradas ou um objeto com um array `runs`. Cada entrada pode incluir:
  - `label`: Nome amigavel exibido nos logs/UI.
  - `path`: Repo Hugging Face ou caminho local (mesmos formatos de `--validation_adapter_path`).
  - `adapter_name`: Identificador opcional por adaptador.
  - `strength`: Override escalar opcional.
  - `target_stage`: Alvo opcional de validacao multi-stage para este adaptador. Os aliases aceitos dependem do modelo; valores comuns incluem `one`, `two`, `stage1`, `stage2` e Wan `high`/`low`.
  - `adapters`/`paths`: Array de objetos/strings para carregar multiplos adaptadores em uma unica execucao.
- **Notas**:
  - Quando fornecido, as opcoes de adaptador unico (`--validation_adapter_path`, `--validation_adapter_name`, `--validation_adapter_strength`, `--validation_adapter_mode`) sao ignoradas/desabilitadas na UI.
  - Cada execucao e carregada uma por vez e totalmente removida antes da proxima.

### `--validation_preview`

- **O que**: Envia imagens intermediárias de validação aos webhooks configurados com o tipo `raw` durante a amostragem.
- **Padrao**: False
- **Por que**: HDiT+ envia sua estimativa RGB limpa com orientação. Os estágios I e II do DeepFloyd IF enviam a imagem em processo de remoção de ruído. O ampliador opcional do estágio III fica de fora.
- **Notas**:
  - Modelos no espaço latente como Cosmos2, Flux, SDXL e SD3 usam seu Tiny AutoEncoder registrado.
  - Requer configuracao de webhook para receber previews
  - Use `--validation_preview_steps` para controlar a frequencia de decodificacao

### `--validation_preview_steps`

- **O que**: Intervalo para decodificar e transmitir previews de validacao
- **Padrao**: 1
- **Por que**: Controla com que frequencia latentes intermediarios sao decodificados durante a amostragem. Um valor maior (ex.: 3) reduz o overhead ao decodificar apenas a cada N passos.
- **Exemplo**: Com 20 passos e intervalo de 5, as prévias são enviadas nos passos 1, 5, 10, 15 e 20.

### `--evaluation_type`

- Para Clef-2, mantenha `--evaluation_type=none`. Defina `--eval_dataset_id` e um intervalo para medir a perda e a acurácia por registro. Não há geração de texto.
- Para imagens, `clip` mede a correspondência entre imagens geradas e prompts. Use vários prompts para uma comparação representativa.
- No Qwen4, `text` informa a acurácia do próximo token, o número de tokens supervisionados e a perplexidade (a exponencial da entropia cruzada média). Use `none` para calcular apenas a perda. Cada token supervisionado recebe o mesmo peso. O preenchimento e os prompts mascarados são excluídos. Os resultados são individuais e agregados. Ative `--eval_dataset_pooling` para ver apenas o agregado.
- **Agendamento**: Use `--eval_steps_interval` para agendamento por passos ou `--eval_epoch_interval` para agendamento por epocas (fracoes como `0.5` rodam varias vezes por epoca). Se ambos estiverem definidos, o trainer avisa e executa ambos.

Para gerar uma resposta separada, configure `--validation_prompt` e `--validation_step_interval`. O Qwen4 trata o prompt como mensagem de usuário e gera até `--validation_num_inference_steps` novos tokens. As respostas ficam em `validation_text/` no diretório de saída. Sem prompt nem biblioteca, só ocorre a avaliação agendada da perda.

Ative `--validation_preview` para transmitir respostas aos webhooks do tipo raw e à WebUI. Use `--validation_preview_steps=1` para atualizar a cada token. No canal SSE `callback:validation`, agrupe eventos `validation.text` por `data.stream_id` e concatene `data.delta`. Cada evento inclui `data.token_ids`. O último traz `data.done=true`, o texto completo em `data.text` e `data.finish_reason` (`stop` ou `length`).

### `--eval_loss_disable`

- **O que**: Desabilita o calculo de eval loss durante validacao.
- **Por que**: Quando um dataset de avaliacao e configurado, a loss sera calculada automaticamente. Se a avaliacao CLIP estiver habilitada, ambos rodam. Este flag permite desabilitar a eval loss mantendo CLIP.

### `--validation_using_datasets`

- **O que**: Usa imagens dos datasets de treinamento para validacao ao inves de geracao pura texto-para-imagem.
- **Por que**: Habilita modo de validacao imagem-para-imagem (img2img) ou imagem-para-video (i2v) onde o modelo usa imagens de treinamento como entradas de conditioning. Util para:
  - Testar modelos de edicao/inpainting que requerem imagens de entrada
  - Avaliar quao bem o modelo preserva a estrutura da imagem
  - Modelos que suportam workflows duais texto-para-imagem E imagem-para-imagem (ex., Flux2, LTXVideo2)
  - **Modelos de video I2V** (HunyuanVideo, WAN, Kandinsky5Video): Usa imagens de um dataset de imagens como entrada de conditioning do primeiro frame para validacao de geracao de video
- **Notas**:
  - Requer que o modelo tenha um pipeline `IMG2IMG` ou `IMG2VIDEO` registrado
  - Pode ser combinado com `--eval_dataset_id` para obter imagens de um dataset especifico
  - Para modelos i2v, permite usar um dataset de imagens simples para validacao sem a configuracao complexa de pareamento de datasets de conditioning usada durante o treinamento
  - Flux Kontext nao usa este flag para validacao; deixe-o desativado e use `--eval_dataset_id` para escolher o dataset de edicao enquanto o Kontext carrega automaticamente o dataset de referencia pareado
  - A intensidade do denoise e controlada pelas configuracoes normais de timestep de validacao

### `--validation_input`

- **O que**: Lista JSON de imagens de entrada e prompts para validacao, por exemplo `[{"path": "/data/val/frame.png", "prompt": "um movimento lento de camera para frente"}]`.
- **Por que**: Permite validacao condicionada por imagem sem criar um dataset de validacao.
- **Notas**:
  - Cada entrada deve incluir `path` e `prompt`; `shortname` ou `name` sao opcionais para controlar o rotulo de saida.
  - O caminho da imagem deve existir localmente quando os prompts de validacao forem preparados.
  - Quando definido, estas entradas sao usadas como imagens de entrada de validacao em vez de descobrir amostras nos datasets.

### `--eval_dataset_id`

O Qwen4 reserva esses IDs de texto mesmo com a avaliação desativada. Repita a opção ou passe uma lista em JSON. Mantenha pelo menos um conjunto de texto ativo para treino. A avaliação lê em ordem os primeiros `--num_eval_images` registros por conjunto (4 por padrão), sem embaralhar nem repetir.

- **O que**: ID especifico do dataset para usar no sourcing de imagens de avaliacao/validacao.
- **Por que**: Ao usar `--validation_using_datasets` ou validacao baseada em conditioning, controla qual dataset fornece as imagens de entrada:
  - Sem esta opcao, imagens sao selecionadas aleatoriamente de todos os datasets de treinamento
  - Com esta opcao, apenas o dataset especificado e usado para entradas de validacao
- **Notas**:
  - O ID do dataset deve corresponder a um dataset configurado no seu config do dataloader
  - Util para manter avaliacao consistente usando um dataset de eval dedicado
  - Para modelos de conditioning, os dados de conditioning do dataset (se houver) tambem serao usados
  - Para Flux Kontext, esta e a forma correta de selecionar o dataset de validacao; nao habilite `--validation_using_datasets`

---

## Entendendo Modos de Conditioning e Validacao

SimpleTuner suporta tres paradigmas principais para modelos que usam entradas de conditioning (imagens de referencia, sinais de controle, etc.):

### 1. Modelos que REQUEREM Conditioning

Alguns modelos nao funcionam sem entradas de conditioning:

- **Flux Kontext**: Sempre precisa de imagens de referencia para treinamento estilo edicao
- **Treinamento ControlNet**: Requer imagens de sinal de controle

Para estes modelos, um dataset de conditioning e obrigatorio. A WebUI mostrara opcoes de conditioning como obrigatorias, e o treinamento falhara sem elas.
A validacao do Flux Kontext tambem permanece nesse caminho baseado em conditioning. Use `--eval_dataset_id` para escolher o dataset de edicao para validacao e deixe `--validation_using_datasets` desativado.

### 2. Modelos que SUPORTAM Conditioning Opcional

Alguns modelos podem operar em modos texto-para-imagem E imagem-para-imagem:

- **Flux2**: Suporta treinamento dual T2I/I2I com imagens de referencia opcionais
- **LTXVideo2**: Suporta T2V e I2V (imagem-para-video) com conditioning de primeiro frame opcional
- **LongCat-Video**: Suporta conditioning de frames opcional
- **HunyuanVideo i2v**: Suporta I2V com conditioning de primeiro frame (flavours: `i2v-480p`, `i2v-720p`, etc.)
- **WAN i2v**: Suporta I2V com conditioning de primeiro frame
- **Kandinsky5Video i2v**: Suporta I2V com conditioning de primeiro frame

Para estes modelos, voce PODE adicionar datasets de conditioning mas nao e obrigatorio. A WebUI mostrara opcoes de conditioning como opcionais.

**Atalho de Validacao I2V**: Para modelos de video i2v, voce pode usar `--validation_using_datasets` com um dataset de imagens (especificado via `--eval_dataset_id`) para obter imagens de conditioning de validacao diretamente, sem precisar configurar o pareamento completo de datasets de conditioning usado durante o treinamento.

### 3. Modos de Validacao

| Modo | Flag | Comportamento |
|------|------|---------------|
| **Texto-para-Imagem/Video** | (padrao) | Gera apenas de prompts de texto |
| **Baseado em Dataset (img2img)** | `--validation_using_datasets` | Denoise parcial de imagens de datasets |
| **Baseado em Dataset (i2v)** | `--validation_using_datasets` | Para modelos de video i2v, usa imagens como conditioning de primeiro frame |
| **Baseado em Conditioning** | (auto quando conditioning configurado) | Usa entradas de conditioning durante validacao |

**Combinando modos**: Quando um modelo suporta conditioning E `--validation_using_datasets` esta habilitado:
- O sistema de validacao obtem imagens de datasets
- Se esses datasets tem dados de conditioning, sao usados automaticamente
- Use `--eval_dataset_id` para controlar qual dataset fornece entradas

**Modelos I2V com `--validation_using_datasets`**: Para modelos de video i2v (HunyuanVideo, WAN, Kandinsky5Video), habilitar este flag permite usar um dataset de imagens simples para validacao. As imagens sao usadas como entradas de conditioning de primeiro frame para gerar videos de validacao, sem precisar da configuracao complexa de pareamento de datasets de conditioning.

**Flux Kontext com `--validation_using_datasets`**: Nao habilite este flag. Kontext e somente edicao e valida pelo caminho normal de datasets pareados de imagem + conditioning. Use `--eval_dataset_id` para selecionar o dataset de edicao.

### Tipos de Dados de Conditioning

Diferentes modelos esperam diferentes dados de conditioning:

| Tipo | Modelos | Configuracao do Dataset |
|------|---------|------------------------|
| `conditioning` | ControlNet, Control | `type: conditioning` no config do dataset |
| `image` | Flux Kontext | `type: image` (dataset de imagem padrao) |
| `latents` | Flux, Flux2 | Conditioning e VAE-encoded automaticamente |

---

### `--caption_strategy`

- **O que**: Estrategia para derivar captions. **Opcoes**: `textfile`, `filename`, `parquet`, `instanceprompt`
- **Por que**: Determina como as captions sao geradas para imagens de treino.
  - `textfile` usa o conteudo de um arquivo `.txt` com o mesmo nome da imagem
  - `filename` aplica limpeza ao nome do arquivo antes de usar como caption
  - `parquet` requer um arquivo parquet no dataset e usa a coluna `caption` a menos que `parquet_caption_column` seja fornecida. Todas as captions devem estar presentes a menos que `parquet_fallback_caption_column` seja fornecida.
  - `instanceprompt` usa o valor de `instance_prompt` na config do dataset como prompt para cada imagem.

### `--conditioning_multidataset_sampling` {#--conditioning_multidataset_sampling}

- **O que**: Como amostrar de multiplos datasets de condicionamento. **Opcoes**: `combined`, `random`
- **Por que**: Ao treinar com varios datasets de condicionamento (ex.: multiplas imagens de referencia ou sinais de controle), isso determina como sao usados:
  - `combined` junta os condicionamentos, mostrando-os simultaneamente durante o treino. Util para composicao com varias imagens.
  - `random` seleciona um dataset de condicionamento por sample, alternando entre condicoes durante o treino.
- **Nota**: Ao usar `combined`, voce nao pode definir `captions` separadas nos datasets de condicionamento; as captions do dataset de origem sao usadas.
- **Veja tambem**: [DATALOADER.md](DATALOADER.md#conditioning_data) para configurar multiplos datasets de condicionamento.

### `--flux3_prompt_upsample` {#--flux3_prompt_upsample}

**Padrão:** `false`

A opção vem desativada. Ao ativá-la, o SimpleTuner baixa o modelo Qwen3.5-9B separado (cerca de 19 GB de pesos) e reescreve prompts positivos antes de armazenar seus embeddings. Para edições, usa as imagens de referência pareadas. Prompts negativos, legendas vazias de dropout e arquivos originais são preservados.

Reserve mais RAM e tempo de pré-processamento. O upsampler e o codificador de texto se alternam na GPU, e os embeddings são reutilizados no treino. O SimpleTuner separa os embeddings expandidos dos originais e reutiliza os resultados quando as mesmas referências são selecionadas novamente.

<a id="-moss_image_auto_json"></a>

### `--moss_image_auto_json` {#--moss_image_auto_json}

Codifica legendas positivas com o esquema JSON nativo `summary`/`items` do MOSS-Image. Padrão: **false**. Legendas simples são encapsuladas sem inventar posições; layouts existentes são validados e serializados. Prompts vazios e negativos são preservados.

<a id="-moss_image_prompt_upsample"></a>

### `--moss_image_prompt_upsample` {#--moss_image_prompt_upsample}

Usa um modelo de visão e linguagem para expandir legendas positivas em layouts JSON nativos detalhados antes de armazenar embeddings. Padrão: **false**. As imagens de treino fundamentam as descrições e caixas, usando as dimensões reais do bucket. Os prompts de validação também são expandidos e a conversão JSON nativa é ativada.

<a id="-moss_image_prompt_upsampler_model_id"></a>

### `--moss_image_prompt_upsampler_model_id` {#--moss_image_prompt_upsampler_model_id}

Repositório ou caminho local do modelo de legendas. Padrão: **Qwen/Qwen3.5-27B**. Usado com `moss_image_prompt_upsample`. O modelo requer GPU de 80 GB e RAM adicional; alterna o uso da GPU com o codificador de texto. Alterar o modelo ou ativar JSON usa um cache de embeddings separado.

<a id="-moss_image_validation_shift"></a>

### `--moss_image_validation_shift` {#--moss_image_validation_shift}

Deslocamento de fluxo na validação do MOSS-Image. Padrão: **5.0**. O deslocamento é aplicado uma única vez a uma grade uniforme do ruído até zero; quatro passos com deslocamento 1 usam `[1, 0.75, 0.5, 0.25, 0]`, como nas trajetórias de treinamento do AnyFlow. O treinamento usa uma grade sem deslocamento de 1.000 pontos, com a distribuição logit-normal truncada e reescalada e mistura uniforme de 1% do [relatório técnico, Apêndice A.2](https://github.com/OpenMOSS/MOSS-Image/blob/main/paper/MOSS_Image_Technical_Report.pdf). `flow_sigmoid_scale` multiplica o desvio padrão nativo de 0,95; zero produz uma massa pontual com a mistura uniforme. As opções explícitas de amostragem uniforme, beta, cúbica e de passos personalizados continuam disponíveis.

<a id="-moss_image_uncond_skip_layers"></a>

### `--moss_image_uncond_skip_layers` {#--moss_image_uncond_skip_layers}

Lista JSON de camadas do transformador, com índices a partir de zero, ignoradas no ramo negativo do CFG do MOSS-Image. Padrão: **[22]**, conforme a receita do projeto. Use `[]` para CFG padrão. Os índices vão de 0 a 41. O ramo positivo é configurado separadamente com `validation_guidance_skip_layers` e `validation_guidance_skip_scale`.

<a id="-krea2_reference_latents"></a>

### `--krea2_reference_latents` {#--krea2_reference_latents}

- **O que**: Habilita treino Krea 2 com reference dataset.
- **Por que**: Quando habilitado, Krea 2 usa a imagem de condicionamento pareada ao cachear os prompt embeddings Qwen3VL, e adiciona os latentes VAE limpos dessa imagem ao fluxo de tokens do transformer durante o treino.
- **Dataset**: Configure o dataset principal de imagens com `conditioning_data` apontando para um dataset de conditioning pareado. Os nomes dos arquivos devem coincidir entre imagens target e reference.
- **Escopo**: Esta e uma opcao do lado do modelo Krea 2. Ela nao gera conditioning datasets; use as configuracoes normais de reference dataset do dataloader.

### Opcoes de validacao do LTX-2

#### `--ltx2_validation_pipeline_mode` {#-ltx2_validation_pipeline_mode}

Escolhe se a validacao LTX-2 roda apenas o modelo treinado (`trained-stage`) ou uma pipeline de validacao em dois estagios com spatial upscaler (`spatial-upscale`).

- **O que spatial-upscale faz**: O stage 1 gera video latents em metade da resolucao de validacao solicitada, o spatial upsampler dobra esses latents, e o stage 2 re-denoisa na resolucao solicitada com o stage-2 sigma schedule do LTX-2.
- **Limite**: Spatial-upscale validation e para video; `--validation_audio_only` mantem o caminho normal de validacao single-stage.

#### `--ltx2_validation_spatial_upsampler_model` {#-ltx2_validation_spatial_upsampler_model}

Repo Hugging Face, diretorio local ou arquivo `.safetensors` local para o spatial latent upsampler do LTX-2. Padrao: `Lightricks/LTX-2.3`.

#### `--ltx2_validation_spatial_upsampler_filename` {#-ltx2_validation_spatial_upsampler_filename}

Nome do arquivo upsampler quando a opcao de modelo aponta para repo ou diretorio. Padrao: `ltx-2.3-spatial-upscaler-x2-1.1.safetensors`.

#### `--ltx2_validation_audio_guidance` {#-ltx2_validation_audio_guidance}

Escala CFG de audio separada opcional para latentes de audio LTX-2 durante a validacao. Deixe sem definir para reutilizar `--validation_guidance`; use quando quiser dual CFG estilo Comfy com escalas separadas para video e audio.

<a id="ltx-2-intrinsic-and-reference-conditioning"></a>

### Opcoes de condicionamento do LTX-2

Estas sao configuracoes avancadas opcionais para treino LTX-2. Defina-as em JSON/TOML com os nomes abaixo, ou passe os flags CLI correspondentes, como `--ltx2_first_frame_conditioning_probability`.

- **Condicionamento intrinseco de tokens alvo**: tokens de video alvo selecionados sao copiados dos latentes limpos, seus timesteps viram `0`, e eles sao excluidos da perda de video.
  - `ltx2_intrinsic_conditioning`: array JSON de objetos de condicao, por exemplo `[{"type":"first_frame","probability":1.0}]`. Valores `type` suportados: `first_frame`, `prefix`, `suffix`, `spatial_crop` e `mask`.
  - Chaves curtas: `ltx2_first_frame_conditioning_probability`, `ltx2_prefix_conditioning_probability`, `ltx2_prefix_conditioning_frames`, `ltx2_suffix_conditioning_probability`, `ltx2_suffix_conditioning_frames` e `ltx2_mask_conditioning_probability`.
  - Para `mask`, valor `1` significa condicionamento limpo/sem perda; valor `0` significa treino ruidoso normal.
- **Escala de referencia IC-LoRA**: `ltx2_reference_spatial_scale_factor` e `ltx2_reference_temporal_scale_factor` ajustam coordenadas dos tokens de referencia. A escala espacial e inferida pelos tamanhos latentes de referencia/alvo quando omitida.
- **Referencia IC-LoRA de validacao**: `validation_ltx2_video_conditioning` e uma lista JSON de videos de referencia locais para validacao, por exemplo `[{"path":"data/reference.mp4","strength":1.0}]`.
- **Escopo**: Essas configuracoes controlam apenas o comportamento de condicionamento LTX-2 no modelo. Pareamento de datasets, arquivos de mascara, datasets de referencia, controles WebUI e templates de dataset sao configurados separadamente.

---

## 🎛 Parametros de treinamento

### `--num_train_epochs`

- **O que**: Numero de epocas de treinamento (quantas vezes todas as imagens sao vistas). Definir como 0 permite que `--max_train_steps` tenha prioridade.
- **Por que**: Determina o numero de repeticoes de imagens, impactando a duracao do treino. Mais epocas tendem a resultar em overfitting, mas podem ser necessarias para capturar os conceitos. Um valor razoavel pode ser 5 a 50.

### `--max_train_steps`

- **O que**: Numero de passos para encerrar o treinamento. Se 0, `--num_train_epochs` tem prioridade.
- **Por que**: Util para encurtar a duracao do treinamento.

### `--strict_epoch_limit`

- **O que**: Para o treinamento quando o contador de épocas atinge `--num_train_epochs`, mesmo que `--max_train_steps` ainda não tenha sido alcançado.
- **Por que**: Desative em execuções com `--max_train_steps` explícito que devem continuar por passagens extras de época até atingir o limite de passos. Execuções com `--max_train_steps=0` sempre são guiadas por épocas e usam limite estrito.

### `--learning_rate`

- **O que**: Taxa de aprendizado inicial apos warmup.
- **Por que**: A taxa de aprendizado e como o "tamanho do passo" nas atualizacoes de gradiente. Alta demais causa overshoot; baixa demais nao chega na solucao ideal. Para `full`, pode ser tao baixa quanto `1e-7` a no maximo `1e-6`; para `lora`, minima `1e-5` e maxima ate `1e-3`. Em taxas maiores, e vantajoso usar EMA com warmup — veja `--use_ema`, `--lr_warmup_steps` e `--lr_scheduler`.

### `--lr_scheduler`

- **O que**: Como a taxa de aprendizado escala ao longo do tempo.
- **Opcoes**: constant, constant_with_warmup, cosine, cosine_with_restarts, **polynomial** (recomendado), linear
- **Por que**: Modelos se beneficiam de ajustes continuos para explorar melhor o loss landscape. O padrao e cosine; isso permite transicao suave entre extremos. Com taxa constante, e comum escolher um valor alto demais (divergencia) ou baixo demais (minimo local). Um agendamento polynomial funciona melhor com warmup, aproximando-se gradualmente de `learning_rate` e depois desacelerando ate `--lr_end` ao final.

### `--optimizer`

- **O que**: Otimizador usado no treinamento.
- **Opcoes**: adamw_bf16, ao-adamw8bit, ao-adamw4bit, ao-adamfp8, ao-adamwfp8, adamw_schedulefree, adamw_schedulefree+aggressive, adamw_schedulefree+no_kahan, optimi-stableadamw, optimi-adamw, optimi-lion, optimi-radam, optimi-ranger, optimi-adan, optimi-adam, optimi-sgd, soap, bnb-adagrad, bnb-adagrad8bit, bnb-adam, bnb-adam8bit, bnb-adamw, bnb-adamw8bit, bnb-adamw-paged, bnb-adamw8bit-paged, bnb-lion, bnb-lion8bit, bnb-lion-paged, bnb-lion8bit-paged, bnb-ademamix, bnb-ademamix8bit, bnb-ademamix-paged, bnb-ademamix8bit-paged, prodigy

> Nota: Alguns otimizadores podem nao estar disponiveis em hardware nao-NVIDIA.

Para modelos BF16 com dimensões de base µP, use `--optimizer=adamw_bf16 --optimizer_config=mup=true` para ajustar as atualizações à largura com arredondamento estocástico e soma compensada. Para usar o AdamW do PyTorch com escala µP, selecione `--optimizer=mup-adamw`.

Com `mup=true`, o `adamw_bf16` funde automaticamente cada atualização compatível em GPUs NVIDIA com BF16 nativo e Triton. O parâmetro, o gradiente e o estado do otimizador devem ser tensores BF16 contíguos na mesma GPU. As demais atualizações usam a execução normal. Sem µP, a fusão fica desativada por padrão.

Use `--optimizer_config=mup=true,fused=false` para desativar a fusão. Use `fused=true` para exigir a fusão de todos os parâmetros com gradiente, com ou sem µP. É possível alterar essa opção ao retomar um checkpoint do otimizador.

Quando nenhum processo usa um especialista, `--set_grads_to_none` também pula as atualizações dos momentos, do decaimento e do contador de passos desse especialista. Essa mudança no treinamento independe da fusão.

### `--optimizer_config`

- **O que**: Ajusta configuracoes do otimizador.
- **Por que**: Como os otimizadores tem muitas configuracoes, nao e viavel ter um argumento para cada uma. Em vez disso, use uma lista separada por virgulas para sobrescrever defaults.
- **Exemplo**: Voce pode definir `d_coef` para o otimizador **prodigy**: `--optimizer_config=d_coef=0.1`

> Nota: Betas do otimizador sao sobrescritos com `--optimizer_beta1` e `--optimizer_beta2`.

### `--train_batch_size`

- **O que**: Batch size global padrão para o dataloader de treinamento. Um dataset primário pode sobrescrever o tamanho do seu microbatch do sampler com `train_batch_size`; datasets sem override usam este valor.
- **Por que**: Afeta consumo de memoria, qualidade de convergencia e velocidade. Batch maior tende a melhorar resultados, mas pode causar overfitting ou instabilidade e aumentar a duracao do treino. Experimente, mas em geral tente maximizar VRAM sem reduzir a velocidade.
- **Configuração estática**: O escalonamento da learning rate no trainer e outras configurações ou relatórios que exigem um único batch size fixo usam este valor global, mesmo quando datasets sobrescrevem seus tamanhos de microbatch.
- **Acúmulo de gradientes**: Quando os datasets selecionados têm tamanhos de microbatch resolvidos diferentes, o total global de amostras de uma atualização do otimizador é a soma dos tamanhos reais dos microbatches locais em todos os microsteps de acúmulo e ranks data-parallel. Um dataset selecionado sem override usa este padrão global naquele rank. A fórmula de batch global/efetivo continua sendo uma referência configurada, não a contagem exata por atualização. Gradient checkpointing não altera essa aritmética.

### `--gradient_accumulation_steps`

- **O que**: Numero de passos a acumular antes de fazer backward/update, dividindo o trabalho em varios batches para economizar memoria ao custo de runtime maior.
- **Por que**: Util para modelos ou datasets maiores.

> Nota: Nao habilite fused backward pass em otimizadores ao usar gradient accumulation.

### `--allow_dataset_oversubscription` {#--allow_dataset_oversubscription}

- **O que**: Ajusta automaticamente `repeats` quando um bucket de aspecto e menor que o requisito de dimensionamento de buckets desse dataset.
- **Por que**: Evita falhas quando o tamanho do dataset nao atende os requisitos minimos da configuracao multi-GPU.
- **Como funciona**:
  - Calcula o requisito de dimensionamento de buckets de cada dataset: `train_batch_size resolvido do dataset × num_gpus × gradient_accumulation_steps`
  - Se algum bucket de aspecto tiver menos samples que o requisito de dimensionamento de buckets desse dataset, aumenta `repeats`
  - So aplica quando `repeats` nao esta configurado explicitamente no dataset
  - Registra um warning mostrando o ajuste e a justificativa
- **Casos de uso**:
  - Datasets pequenos (< 100 imagens) com varias GPUs
  - Experimentar batch sizes diferentes sem reconfigurar datasets
  - Prototipar antes de coletar um dataset completo
- **Exemplo**: Com 25 imagens, 8 GPUs e `train_batch_size=4`, o requisito de dimensionamento de buckets do dataset e 32. Esta flag definira `repeats=1` para fornecer 50 samples (25 × 2).
- **Nota**: Isso **nao** sobrescreve valores de `repeats` definidos manualmente no dataloader. Assim como `--disable_bucket_pruning`, esta flag oferece conveniencia sem comportamento surpreendente.

Veja o guia [DATALOADER.md](DATALOADER.md#automatic-dataset-oversubscription) para mais detalhes sobre tamanho de dataset em treino multi-GPU.

---

## 🛠 Otimizacoes avancadas

### `--use_ema`

- **O que**: Manter uma media movel exponencial (EMA) dos pesos e como reintegrar periodicamente o modelo em si mesmo.
- **Por que**: Pode melhorar estabilidade ao custo de mais recursos e um pequeno aumento no tempo de treino.

### `--ema_device`

- **Opcoes**: `cpu`, `accelerator`; padrao: `cpu`
- **O que**: Escolhe onde os pesos EMA ficam entre atualizacoes.
- **Por que**: Manter EMA no acelerador atualiza mais rapido, mas custa VRAM. Manter no CPU reduz memoria, mas exige transferencias, a menos que `--ema_cpu_only` esteja definido.

### `--ema_cpu_only`

- **O que**: Impede que os pesos EMA sejam movidos de volta para o acelerador ao atualizar quando `--ema_device=cpu`.
- **Por que**: Economiza tempo de transferencia e VRAM para EMAs grandes. Nao tem efeito se `--ema_device=accelerator` pois os pesos ja ficam no acelerador.

### `--ema_foreach_disable`

- **O que**: Desabilita o uso dos kernels `torch._foreach_*` para atualizacoes EMA.
- **Por que**: Alguns backends ou combinacoes de hardware tem problemas com foreach. Desabilitar volta para a implementacao escalar, com leve reducao de velocidade.

### `--ema_update_interval`

- **O que**: Reduz a frequencia de atualizacao dos parametros EMA.
- **Por que**: Atualizar a cada passo e desnecessario. Por exemplo, `--ema_update_interval=100` atualiza EMA a cada 100 passos, reduzindo overhead quando `--ema_device=cpu` ou `--ema_cpu_only` estao habilitados.

### `--ema_decay`

- **O que**: Controla o fator de suavizacao usado nas atualizacoes EMA.
- **Por que**: Valores maiores (ex.: `0.999`) fazem a EMA responder lentamente e produzir pesos mais estaveis. Valores menores (ex.: `0.99`) se adaptam mais rapido.

### `--ema_warmup_steps`

- **O que**: Copia os pesos atuais para a EMA antes do passo de otimizador configurado e depois muda diretamente para `--ema_decay`.
- **Por que**: Combina com receitas de treinamento que adiam a suavizacao EMA sem deixar a EMA congelada na inicializacao. O padrao `0` preserva a rampa EMA existente do SimpleTuner.

### `--snr_gamma`

- **O que**: Utiliza fator de perda ponderado por min-SNR.
- **Por que**: O gamma min-SNR pondera a perda de um timestep pela posicao no schedule. Timesteps muito ruidosos sao reduzidos, e timesteps menos ruidosos aumentados. O valor recomendado pelo paper original e **5**, mas voce pode usar **1** a **20**. Acima de 20, a matematica muda pouco. Um valor **1** e o mais forte.

### `--use_soft_min_snr`

- **O que**: Treina usando um peso mais gradual na loss landscape.
- **Por que**: Em pixel diffusion, modelos degradam sem um agendamento de loss especifico. Isso e o caso do DeepFloyd, onde soft-min-snr-gamma foi quase obrigatorio. Em difusao latente, pode funcionar, mas em experimentos pequenos pode produzir resultados borrados.

### `--flow_cubic_schedule_weights`

- **O que**: Amostra timesteps de flow matching de uma densidade definida por pesos nao negativos em pontos igualmente espacados entre 0 e 1. Aceita um array JSON ou valores separados por virgula. Zero ou um peso seleciona distribuicao uniforme, dois definem densidade linear e tres ou mais usam interpolacao cubica de Hermite monotona.
- **Por que**: Concentra o treinamento em regioes de ruido escolhidas sem reduzir o schedule a timesteps discretos. As convencoes nativas de timestep do modelo e o flow schedule shift configurado continuam sendo aplicados.
- **Conflitos**: Nao pode ser combinado com `--flow_use_uniform_schedule`, `--flow_use_beta_schedule`, `--flux_fast_schedule` ou `--flow_custom_timesteps`.
- **Exemplo**: `"flow_cubic_schedule_weights": [0.1, 1.0, 0.3, 2.0]`

### `--diff2flow_enabled`

- **O que**: Habilita a ponte Diffusion-to-Flow para modelos epsilon ou v-prediction.
- **Por que**: Permite que modelos treinados com objetivos de difusao padrao usem alvos flow-matching (noise - latents) sem mudar a arquitetura.
- **Nota**: Recurso experimental.

### `--diff2flow_loss`

- **O que**: Treina com loss de Flow Matching em vez da loss de predicao nativa.
- **Por que**: Quando habilitado com `--diff2flow_enabled`, calcula a loss contra o alvo flow (noise - latents) em vez do alvo nativo (epsilon ou velocity).
- **Nota**: Requer `--diff2flow_enabled`.

### `--mixflow_enabled`

- **O que**: Habilita o pós-treinamento MixFlow com interpolação desacelerada para modelos Flow Matching.
- **Por que**: Altera a amostragem de timesteps e a velocidade de interpolação sem mudar a arquitetura do modelo.
- **Nota**: Não pode ser combinado com outros schedules de timestep. Consulte o [guia do MixFlow](experimental/MIXFLOW.pt-BR.md).

### `--mixflow_gamma`

- **O que**: Controla o intervalo da interpolação desacelerada do MixFlow.
- **Intervalo**: `0.0` a `1.0`; padrão: `0.8`.
- **Nota**: `0.0` preserva a interpolação padrão, mas mantém a amostragem de timesteps do MixFlow.

### `--scheduled_sampling_max_step_offset`

- **O que**: Numero maximo de passos para "roll out" durante o treinamento.
- **Por que**: Habilita Scheduled Sampling (Rollout), onde o modelo gera suas proprias entradas por alguns passos. Isso ajuda o modelo a corrigir seus erros e reduz exposure bias.
- **Padrao**: 0 (desabilitado). Defina um inteiro positivo (ex.: 5 ou 10) para habilitar.

### `--scheduled_sampling_step_stride`

Inteiro positivo, padrão `1`. Define os intervalos de treino por passo de rollout independentemente da validação. Com 1000 intervalos de fluxo, um salto de 32 e um máximo de 1 passo, uma única passagem leva a fração de ruído de 0,512 a 0,480. A difusão discreta usa índices do agendador. Se a origem ultrapassar o limite de ruído, o primeiro passo fica mais curto.

### `--scheduled_sampling_strategy`

- **O que**: Estrategia para escolher o offset do rollout.
- **Opcoes**: `uniform`, `biased_early`, `biased_late`.
- **Padrao**: `uniform`.
- **Por que**: Controla a distribuicao de comprimentos de rollout. `uniform` amostra igualmente; `biased_early` favorece rollouts curtos; `biased_late` favorece rollouts longos.

### `--scheduled_sampling_probability`

- **O que**: Probabilidade de aplicar um offset de rollout nao-zero para um sample.
- **Padrao**: 0.0.
- **Por que**: Controla com que frequencia scheduled sampling e aplicado. 0.0 desabilita mesmo se `max_step_offset` > 0. 1.0 aplica em todos os samples.

### `--scheduled_sampling_prob_start`

- **O que**: Probabilidade inicial de scheduled sampling no inicio do ramp.
- **Padrao**: 0.0.

### `--scheduled_sampling_prob_end`

- **O que**: Probabilidade final de scheduled sampling no fim do ramp.
- **Padrao**: 0.5.

### `--scheduled_sampling_ramp_steps`

- **O que**: Numero de passos para rampar a probabilidade de `prob_start` para `prob_end`.
- **Padrao**: 0 (sem ramp).

### `--scheduled_sampling_start_step`

- **O que**: Passo global para iniciar o ramp de scheduled sampling.
- **Padrao**: 0.0.

### `--scheduled_sampling_ramp_shape`

- **O que**: Forma do ramp de probabilidade.
- **Opcoes**: `linear`, `cosine`.
- **Padrao**: `linear`.

### `--scheduled_sampling_sampler`

DDPM usa o método selecionado. Fluxo e EDM usam Euler na fração de ruído.
- **Opcoes**: `unipc`, `euler`, `dpm`.
- **Padrao**: `unipc`.

### `--scheduled_sampling_order`

- **O que**: Ordem do solver usado no rollout.
- **Padrao**: 2.

### `--scheduled_sampling_reflexflow`

ReflexFlow só se aplica aos exemplos com rollout. É ativado por padrão para fluxo. Para predição de epsilon, v ou amostra limpa, use `scheduled_sampling_reflexflow=true`.

O SimpleTuner converte previsões em velocidades em direção ao ruído para alinhar as direções. O peso da perda nativa no estado gerado é o quadrado de 1 mais alfa vezes a diferença absoluta normalizada entre velocidades. A referência não recebe gradientes. Essa adaptação do [ReflexFlow](https://arxiv.org/abs/2512.04904) usa uma única passagem com gradientes.
- **Padrao**: Habilita automaticamente para modelos flow-matching quando `--scheduled_sampling_max_step_offset` > 0; sobrescreva com `--scheduled_sampling_reflexflow=false`.

### `--scheduled_sampling_reflexflow_alpha`

- **O que**: Fator de escala para o peso de compensacao por frequencia derivado do exposure bias.
- **Padrao**: 1.0.
- **Por que**: Valores maiores aumentam regioes com maior exposure bias durante o rollout em modelos flow-matching.

### `--scheduled_sampling_reflexflow_beta1`

- **O que**: Peso para o regularizador anti-drift (direcional) do ReflexFlow.
- **Padrao**: 10.0.
- **Por que**: Controla o quao forte o modelo e incentivado a alinhar sua direcao prevista com o sample alvo limpo ao usar scheduled sampling em modelos flow-matching.

### `--scheduled_sampling_reflexflow_beta2`

- **O que**: Peso para o termo de compensacao por frequencia (reponderacao de loss) do ReflexFlow.
- **Padrao**: 1.0.
- **Por que**: Escala a loss flow-matching reponderada, seguindo o knob β₂ descrito no paper ReflexFlow.

---

## 🎯 iREPA (Alinhamento de Representacoes Melhorado)

iREPA preserva a estrutura espacial com um projetor convolucional e normalizacao espacial por frame. Ele melhora CREPA para Transformers e U-REPA para UNets. Veja o [guia iREPA](experimental/IREPA.pt-BR.md).

### `--irepa_enabled`

- **Tipo**: Flag booleana
- **Padrao**: `false`
- **O que**: Melhora um caminho CREPA ou U-REPA ativo com as operacoes espaciais do iREPA.
- **Nota**: Habilite tambem `crepa_enabled` para Transformer ou `urepa_enabled` para UNet.
- **Modo de treinamento**: Modelo completo ou LoRA PEFT padrao. LyCORIS nao consegue salvar o projetor auxiliar e nao e suportado.

### `--irepa_spatial_norm_alpha`

- **Tipo**: Float
- **Padrao**: `0.6`
- **O que**: Escala a subtracao da media das features do teacher antes da divisao pelo desvio padrao espacial.
- **Nota**: `0.6` e a configuracao de referencia para latent diffusion; `1.0` centraliza totalmente cada canal.

### `--irepa_projector_kernel_size`

- **Tipo**: Inteiro (`1`, `3`, `5` ou `7`)
- **Padrao**: `3`
- **O que**: Define o kernel da convolucao espacial do projetor.

---

## 🎯 CREPA (Cross-frame Representation Alignment)

CREPA e uma tecnica de regularizacao para fine-tuning de modelos de difusao de video que melhora a consistencia temporal alinhando hidden states com features visuais pre-treinadas de frames adjacentes. Baseada no paper ["Cross-Frame Representation Alignment for Fine-Tuning Video Diffusion Models"](https://arxiv.org/abs/2506.09229).

### `--crepa_enabled`

- **O que**: Habilita regularizacao CREPA durante o treinamento.
- **Por que**: Melhora a consistencia semantica entre frames ao alinhar hidden states do DiT com features DINOv2 de frames vizinhos.
- **Padrao**: `false`
- **Nota**: So se aplica a modelos de difusao baseados em Transformer (estilo DiT). Para modelos UNet (SDXL, SD1.5, Kolors), use U-REPA.

### `--crepa_block_index`

- **O que**: Qual bloco transformer usar para alinhamento.
- **Por que**: O paper recomenda o bloco 8 para CogVideoX e o bloco 10 para Hunyuan Video. Blocos anteriores tendem a funcionar melhor por atuarem como "encoder" do DiT.
- **Obrigatorio**: Sim, quando CREPA esta habilitado.

### `--crepa_lambda`

- **O que**: Peso da loss de alinhamento CREPA em relacao a loss principal.
- **Por que**: Controla o quanto a regularizacao influencia o treino. O paper usa 0.5 para CogVideoX e 1.0 para Hunyuan Video.
- **Padrao**: `0.5`

<a id="-crepa_cumulative_neighbors"></a>

### `--crepa_adjacent_distance`

- **O que**: Distancia `d` para alinhamento de frames vizinhos.
- **Por que**: Pela Equacao 6 do paper, $K = \{f-d, f+d\}$ define quais frames alinhar. Com `d=1`, cada frame alinha com seus vizinhos imediatos.
- **Padrao**: `1`

### `--crepa_adjacent_tau`

- **O que**: Coeficiente de temperatura para o peso exponencial de distancia.
- **Por que**: Controla quao rapido o peso de alinhamento decai com a distancia via $e^{-|k-f|/\tau}$. Valores menores focam mais nos vizinhos imediatos.
- **Padrao**: `1.0`

### `--crepa_normalize_neighbour_sum`

- **O que**: Normaliza a soma dos vizinhos pela soma de pesos por frame.
- **Por que**: Mantem `crepa_alignment_score` em [-1, 1] e deixa a escala da loss mais literal. Desvio experimental da equacao (6) do paper.
- **Padrao**: `false`

### `--crepa_normalize_by_frames`

- **O que**: Normaliza a loss de alinhamento pelo numero de frames.
- **Por que**: Garante escala consistente da loss independentemente do comprimento do video. Desabilite para dar mais sinal a videos longos.
- **Padrao**: `true`

### `--crepa_spatial_align`

- **O que**: Usa interpolacao espacial quando o numero de tokens difere entre DiT e encoder.
- **Por que**: Hidden states do DiT e features DINOv2 podem ter resolucoes espaciais diferentes. Quando habilitado, interpolacao bilinear alinha espacialmente. Quando desabilitado, usa pooling global.
- **Padrao**: `true`

<a id="-crepa_model"></a>

### `--crepa_encoder` {#-crepa_encoder}

- **O que**: Qual encoder pre-treinado usar para extrair features.
- **Por que**: O paper usa DINOv2-g (ViT-Giant). Variantes DINO menores usam menos memoria, enquanto professores Qwen-VL podem fornecer features visuais semanticas mais fortes.
- **Padrao**: `dinov2_vitg14`
- **Opcoes**: `dinov2_vitg14`, `dinov2_vitb14`, `dinov2_vits14`, `qwen3-vl-4b`, `qwen2.5-vl-7b`, ou um id de modelo Qwen-VL do Hugging Face.

### `--crepa_drop_vae_encoder` {#-crepa_drop_vae_encoder}

Libera o codificador do VAE para economizar memória quando CREPA só precisa decodificar latentes. Ative apenas se todos os latentes necessários já estiverem disponíveis e o treinamento não precisar codificar pixels. Padrão: `false`.

### `--crepa_use_tae` {#-crepa_use_tae}

Decodifica quadros com um Tiny AutoEncoder em famílias compatíveis, como Wan. Reduz o uso de memória e pode acelerar o processamento, com menor qualidade de reconstrução. Padrão: `false`.

### `--crepa_encoder_frames_batch_size`

- **O que**: Quantos frames o encoder externo processa em paralelo. Zero ou negativo para todos os frames do batch de uma vez. Se nao for divisor, o restante sera processado como batch menor.
- **Por que**: Encoders visuais externos podem processar frames em batches fatiados para reduzir VRAM ao custo de velocidade.
- **Padrao**: `-1`

### `--crepa_use_backbone_features`

- **O que**: Pula o encoder externo e alinha um bloco estudante a um bloco professor dentro do modelo de difusao.
- **Por que**: Evita carregar DINOv2 quando o backbone ja tem uma camada semantica mais forte para supervisionar.
- **Padrao**: `false`

### `--crepa_feature_source`

- **O que**: Seleciona de onde o CREPA obtem o sinal de professor.
- **Por que**: Use `encoder` para o caminho classico com encoder externo, `backbone` para alinhamento interno bloco a bloco, ou `self_flow` para o professor EMA com visao mais limpa usado no Self-Flow.
- **Opcoes**: `encoder`, `backbone`, `self_flow`
- **Padrao**: `encoder`

### `--crepa_self_flow`

- **O que**: Alias booleano legado que ativa o modo Self-Flow.
- **Por que**: Configs antigas ainda podem usa-lo, mas configs novas devem preferir `crepa_feature_source=self_flow`.
- **Padrao**: `false`
- **Nota**: Entra em conflito com `crepa_use_backbone_features` e com `crepa_feature_source` apontando para outro modo.

### `--crepa_self_flow_mask_ratio`

- **O que**: Fracao de tokens que recebe o timestep alternativo no Self-Flow.
- **Por que**: Controla quanta assimetria de informacao existe entre tokens mais limpos e mais ruidosos. Valores altos fortalecem o sinal auto-supervisionado, mas podem desestabilizar o treino.
- **Padrao**: `0.1`
- **Faixa**: `0.0` a `0.5`

### `--crepa_teacher_block_index`

- **O que**: Indice do bloco professor ao usar features do backbone ou Self-Flow.
- **Por que**: Permite alinhar um bloco estudante mais cedo a um bloco professor mais profundo sem encoder externo. No Self-Flow ele e exigido explicitamente para que o professor EMA leia uma camada semantica mais profunda.
- **Padrao**: Usa `crepa_block_index` se nao for fornecido no modo backbone; e obrigatorio no modo Self-Flow.

### `--crepa_encoder_image_size`

- **O que**: Resolucao de entrada para o encoder.
- **Por que**: Modelos DINOv2 funcionam melhor na resolucao de treino. O modelo giant usa 518x518.
- **Padrao**: `518`

### `--crepa_sigma_scaling`

Ativa a ponderação de CREPA ou iREPA pelo nível de ruído em transformers que fornecem sigmas de treinamento (0 indica uma amostra limpa e 1 indica ruído). Desativada por padrão. O fator é aplicado a cada amostra antes da média. O aquecimento, o decaimento e o corte continuam valendo. Com os valores padrão e peso programado de `0.05`, os sigmas `0.6`, `0.7` e `0.8` geram pesos de `0.005`, `0.0275` e `0.05`.

### `--crepa_sigma_min`

Até este sigma, inclusive, usa-se a fração mínima. O padrão é `0.6`. Os limites devem estar em [0, 1] e o inferior deve ser menor que o superior.

### `--crepa_sigma_max`

O peso aumenta linearmente entre os limites. A partir deste sigma, aplica-se o peso programado integral. O padrão é `0.8`.

### `--crepa_sigma_floor`

Fração do peso programado mantida para amostras limpas, de 0 a 1. O padrão é `0.1`. Com `0`, essas amostras não contribuem para o gradiente de alinhamento.

### `--crepa_scheduler`

- **O que**: Agendamento para decaimento do coeficiente CREPA durante o treinamento.
- **Por que**: Permite reduzir a forca da regularizacao CREPA conforme o treinamento progride, prevenindo overfitting nas features profundas do encoder.
- **Opcoes**: `constant`, `linear`, `cosine`, `polynomial`
- **Padrao**: `constant`

### `--crepa_warmup_steps`

- **O que**: Numero de passos para aumentar linearmente o peso CREPA de 0 ate `crepa_lambda`.
- **Por que**: Aquecimento gradual pode ajudar a estabilizar o treinamento inicial antes da regularizacao CREPA entrar em acao.
- **Padrao**: `0`

### `--crepa_decay_steps`

- **O que**: Total de passos para decaimento (apos warmup). Defina como 0 para decair durante todo o treinamento.
- **Por que**: Controla a duracao da fase de decaimento. O decaimento comeca apos o warmup completar.
- **Padrao**: `0` (usa `max_train_steps`)

### `--crepa_lambda_end`

- **O que**: Peso CREPA final apos o decaimento completar.
- **Por que**: Definir como 0 efetivamente desabilita o CREPA no final do treinamento, util para text2video onde CREPA pode causar artefatos.
- **Padrao**: `0.0`

### `--crepa_power`

- **O que**: Fator de potencia para decaimento polinomial. 1.0 = linear, 2.0 = quadratico, etc.
- **Por que**: Valores maiores causam decaimento inicial mais rapido que desacelera no final.
- **Padrao**: `1.0`

### `--crepa_cutoff_step`

- **O que**: Passo de corte rigido apos o qual o CREPA e desabilitado.
- **Por que**: Util para desabilitar o CREPA apos o modelo convergir no alinhamento temporal.
- **Padrao**: `0` (sem corte baseado em passo)

### `--crepa_similarity_threshold`

- **O que**: Limiar de EMA de similaridade no qual o corte CREPA e acionado.
- **Por que**: Quando a media movel exponencial do score de alinhamento (`crepa_alignment_score`) atinge este valor, o CREPA e desabilitado para prevenir overfitting nas features profundas do encoder. Isto e particularmente util para treinamento text2video. O score pode passar de 1.0 se `crepa_normalize_neighbour_sum` nao estiver habilitado.
- **Padrao**: None (desabilitado)

### `--crepa_similarity_ema_decay`

- **O que**: Fator de decaimento da media movel exponencial para rastreamento de similaridade.
- **Por que**: Valores maiores fornecem rastreamento mais suave (0.99 ≈ janela de 100 passos), valores menores reagem mais rapido a mudancas.
- **Padrao**: `0.99`

### `--crepa_threshold_mode`

- **O que**: Comportamento quando o limiar de similaridade e atingido.
- **Opcoes**: `permanent` (CREPA permanece desligado apos atingir o limiar), `recoverable` (CREPA reabilita se a similaridade cair)
- **Padrao**: `permanent`

### Exemplo de configuracao

```toml
# Habilite CREPA para fine-tuning de video
crepa_enabled = true
crepa_block_index = 8          # Ajuste conforme seu modelo
crepa_lambda = 0.5
crepa_adjacent_distance = 1
crepa_adjacent_tau = 1.0
crepa_normalize_neighbour_sum = false
crepa_normalize_by_frames = true
crepa_spatial_align = true
crepa_encoder = "dinov2_vitg14"  # ou "qwen3-vl-4b" para features visuais Qwen-VL
crepa_encoder_frames_batch_size = -1
crepa_use_backbone_features = false
# crepa_teacher_block_index = 16
crepa_encoder_image_size = 518

# Agendamento CREPA (opcional)
# crepa_scheduler = "cosine"           # Tipo de decaimento: constant, linear, cosine, polynomial
# crepa_warmup_steps = 100             # Warmup antes do CREPA entrar em acao
# crepa_decay_steps = 1000             # Passos para decaimento (0 = treinamento inteiro)
# crepa_lambda_end = 0.0               # Peso final apos decaimento
# crepa_cutoff_step = 5000             # Passo de corte rigido (0 = desabilitado)
# crepa_similarity_threshold = 0.9    # Corte baseado em similaridade
# crepa_threshold_mode = "permanent"   # permanent ou recoverable
```

---

## 🎯 U-REPA (Alinhamento de Representacoes para UNet)

U-REPA e uma tecnica de regularizacao para modelos de difusao baseados em UNet (SDXL, SD1.5, Kolors). Ela alinha as features do mid-block da UNet com features visuais pre-treinadas e adiciona uma loss de manifold para preservar a estrutura de similaridade relativa.

### `--urepa_enabled`

- **O que**: Habilita U-REPA durante o treino.
- **Por que**: Adiciona alinhamento de representacoes para o mid-block da UNet usando um encoder visual congelado.
- **Padrao**: `false`
- **Nota**: So se aplica a modelos UNet (SDXL, SD1.5, Kolors).

### `--urepa_lambda`

- **O que**: Peso da loss de alinhamento U-REPA em relacao a loss principal.
- **Por que**: Controla a forca da regularizacao.
- **Padrao**: `0.5`

### `--urepa_manifold_weight`

- **O que**: Peso da loss de manifold em relacao a loss de alinhamento.
- **Por que**: Prioriza a estrutura de similaridade relativa (padrao do paper: 3.0).
- **Padrao**: `3.0`

### `--urepa_model`

- **O que**: Identificador do torch hub para o encoder visual congelado.
- **Por que**: Default e DINOv2 ViT-G/14; modelos menores (ex.: `dinov2_vits14`) sao mais rapidos.
- **Padrao**: `dinov2_vitg14`

### `--urepa_encoder_image_size`

- **O que**: Resolucao de entrada para o preprocessamento do encoder.
- **Por que**: Use a resolucao nativa do encoder (518 para DINOv2 ViT-G/14; 224 para ViT-S/14).
- **Padrao**: `518`

### `--urepa_use_tae`

- **O que**: Usa Tiny AutoEncoder em vez do VAE completo para decodificar.
- **Por que**: Mais rapido e economiza VRAM, mas com menor qualidade de decodificacao.
- **Padrao**: `false`

### `--urepa_scheduler`

- **O que**: Agenda de decaimento do coeficiente U-REPA.
- **Por que**: Permite reduzir a forca da regularizacao ao longo do treino.
- **Opcoes**: `constant`, `linear`, `cosine`, `polynomial`
- **Padrao**: `constant`

### `--urepa_warmup_steps`

- **O que**: Numero de passos para aumentar linearmente o peso de 0 ate `urepa_lambda`.
- **Por que**: Warmup ajuda a estabilizar o inicio do treino.
- **Padrao**: `0`

### `--urepa_decay_steps`

- **O que**: Total de passos de decaimento (apos o warmup). 0 significa decair ao longo de todo o treino.
- **Por que**: Controla a duracao do decaimento.
- **Padrao**: `0` (usa `max_train_steps`)

### `--urepa_lambda_end`

- **O que**: Peso final do U-REPA apos o decaimento.
- **Por que**: 0 desativa efetivamente o U-REPA no fim do treino.
- **Padrao**: `0.0`

### `--urepa_power`

- **O que**: Expoente do decaimento polinomial. 1.0 = linear, 2.0 = quadratic, etc.
- **Por que**: Valores maiores decaem mais rapido no inicio e mais lento no fim.
- **Padrao**: `1.0`

### `--urepa_cutoff_step`

- **O que**: Passo de corte apos o qual o U-REPA e desativado.
- **Por que**: Util para desligar apos a convergencia do alinhamento.
- **Padrao**: `0` (sem corte)

### `--urepa_similarity_threshold`

- **O que**: Limiar de similaridade (EMA) para desativar U-REPA.
- **Por que**: Quando a media movel de `urepa_similarity` atinge esse valor, o U-REPA e desativado para evitar overfitting.
- **Padrao**: None (desativado)

### `--urepa_similarity_ema_decay`

- **O que**: Fator de decaimento da media movel exponencial da similaridade.
- **Por que**: Valores maiores suavizam (0.99 ~ 100 passos), menores reagem mais rapido.
- **Padrao**: `0.99`

### `--urepa_threshold_mode`

- **O que**: Comportamento ao atingir o limiar.
- **Opcoes**: `permanent` (desliga para sempre), `recoverable` (reativa se a similaridade cair)
- **Padrao**: `permanent`

### Exemplo de configuracao

```toml
# Habilita U-REPA para fine-tuning de UNet (SDXL, SD1.5, Kolors)
urepa_enabled = true
urepa_lambda = 0.5
urepa_manifold_weight = 3.0
urepa_model = "dinov2_vitg14"
urepa_encoder_image_size = 518
urepa_use_tae = false

# U-REPA Scheduling (opcional)
# urepa_scheduler = "cosine"           # Tipo de decaimento: constant, linear, cosine, polynomial
# urepa_warmup_steps = 100             # Warmup antes do U-REPA
# urepa_decay_steps = 1000             # Passos de decaimento (0 = treino inteiro)
# urepa_lambda_end = 0.0               # Peso final apos o decaimento
# urepa_cutoff_step = 5000             # Corte rigido (0 = desativado)
# urepa_similarity_threshold = 0.9     # Corte baseado em similaridade
# urepa_threshold_mode = "permanent"   # permanent ou recoverable
```

---

## 🔄 Checkpointing e retomada

<a id="-checkpoint_step_interval"></a>

### `--checkpoint_step_interval` (alias: `--checkpointing_steps`)

- **O que**: Intervalo em que checkpoints de estado de treino sao salvos (em passos).
- **Por que**: Util para retomar treinamento e para inferencia. A cada *n* iteracoes, um checkpoint parcial e salvo em `.safetensors`, no layout do Diffusers.

---

## TwinFlow

### `--twinflow_enabled` {#-twinflow_enabled}

Ativa o treinamento experimental de consistência para geração em poucos passos com RCGM. Padrão: `false`. Consulte o [guia do TwinFlow](distillation/TWINFLOW.pt-BR.md) para ver uma configuração de flow matching e os requisitos para modelos de difusão.

### `--twinflow_target_step_count` {#-twinflow_target_step_count}

Define o número de passos de amostragem do TwinFlow na validação. O padrão é `1`, com valores típicos de `1` a `4`.

---

## Internal Guidance

Internal Guidance supervisiona um bloco inicial do diffusion transformer com o mesmo alvo de denoising da cabeça final. Consulte [Internal Guidance](experimental/INTERNAL_GUIDANCE.md).

### `--internal_guidance_enabled`

- **O que**: Ativa a cabeça e a loss auxiliar.
- **Suporte**: Diffusion transformers com LoRA PEFT padrão ou treino completo. UNet, autoregressivo e LyCORIS são rejeitados.
- **Padrão**: `false`

### `--internal_guidance_loss_weight`

- **O que**: Multiplicador da loss intermediária.
- **Padrão**: `0.5`; deve ser maior que zero.

### `--internal_guidance_block_index`

- **O que**: Bloco transformer com índice zero-based.
- **Padrão**: Um quarto da profundidade.

### `--validation_internal_guidance_scale`

- **O que**: Aplica `intermediate + scale * (final - intermediate)` na validation.
- **Padrão**: `1.0` (desativado); a referência usa `1.4`.

---

## Explorative Modeling (XM)

XM avalia varios candidatos de treino e retropropaga apenas o candidato que melhor explica cada amostra supervisionada ou bloco de tokens. Cada familia de modelo precisa implementar suporte para o alvo selecionado. Veja [Explorative Modeling](experimental/EXPLORATION_MODELING.pt-BR.md) para o guia do usuário.

### `--xm_enabled`

- **O que**: Habilita selecao de candidatos XM.
- **Padrao**: `false`

### `--xm_candidate_count`

- **O que**: Numero de ruidos ou rotas latentes candidatas por amostra.
- **Padrao**: `1`; deve ser pelo menos `2` quando XM esta habilitado.

### `--xm_training_target`

- **O que**: Tipo de candidato. Use `noise` para diffusion/flow e `route` para planners AR/RVQ.
- **Escolhas**: `noise`, `route`
- **Padrao**: `noise`

### `--xm_selection_scope`

- **O que**: Seleciona vencedores por `sample` ou por `block` de tokens/frames.
- **Padrao**: `sample`

### `--xm_block_size`

- **O que**: Tamanho do trecho de tokens ou frames para XM por blocos. `0` usa toda a sequencia supervisionada.
- **Padrao**: `0`

---

## NextLat

NextLat adiciona um pequeno preditor auxiliar que mapeia cada token oculto capturado para o proximo token oculto. Requer uma familia transformer que exponha hidden states pelo buffer do SimpleTuner. Veja [NextLat](experimental/NEXTLAT.pt-BR.md) para o guia do usuário.

### `--nextlat_enabled`

- **O que**: Habilita predicao de hidden states NextLat.
- **Padrao**: `false`

### `--nextlat_block_index`

- **O que**: Bloco transformer zero-based a capturar.
- **Padrao**: `-1`, que usa o ultimo bloco compativel.

### `--nextlat_weight`

- **O que**: Multiplicador da loss auxiliar NextLat.
- **Padrao**: `0.0`; deve ser maior que zero quando NextLat esta habilitado.

### `--nextlat_state_loss`

- **O que**: Distancia para prever o proximo hidden state.
- **Escolhas**: `smooth_l1`, `mse`
- **Padrao**: `smooth_l1`

### `--nextlat_kl_weight`

- **O que**: Peso KL opcional quando a familia de modelo fornece uma cabeca de logits para hidden states previstos.
- **Padrao**: `0.0`

---

## 🔁 LayerSync (Hidden State Self-Alignment)

LayerSync incentiva uma camada "estudante" a combinar com uma camada "professora" mais forte dentro do mesmo transformer, usando similaridade de cosseno sobre tokens ocultos.

### `--layersync_enabled`

- **O que**: Habilita alinhamento LayerSync de hidden states entre dois blocos transformer do mesmo modelo.
- **Notas**: Aloca um buffer de hidden states; falha no startup se flags obrigatorias faltarem.
- **Padrao**: `false`

### `--layersync_student_block`

- **O que**: Indice do bloco transformer tratado como ancora estudante.
- **Indexacao**: Aceita profundidades 1-based do paper LayerSync ou IDs 0-based; a implementacao tenta `idx-1` primeiro, depois `idx`.
- **Obrigatorio**: Sim quando LayerSync esta habilitado.

### `--layersync_teacher_block`

- **O que**: Indice do bloco transformer tratado como alvo professor (pode ser mais profundo que o estudante).
- **Indexacao**: Mesma logica 1-based primeiro, depois fallback 0-based do bloco estudante.
- **Padrao**: Usa o bloco estudante quando omitido para que a loss vire auto-similaridade.

### `--layersync_lambda`

- **O que**: Peso da loss de alinhamento por cosseno entre hidden states do estudante e professor (cosseno negativo).
- **Efeito**: Escala o regularizador auxiliar adicionado a loss base; valores maiores empurram tokens a alinhar mais fortemente.
- **Nome upstream**: `--reg-weight` na base de codigo LayerSync original.
- **Obrigatorio**: Deve ser > 0 quando LayerSync esta habilitado (caso contrario o treino aborta).
- **Padrao**: `0.2` quando LayerSync esta habilitado (igual ao repo de referencia), `0.0` caso contrario.

Mapeamento de opcoes upstream (LayerSync → SimpleTuner):
- `--encoder-depth` → `--layersync_student_block` (aceita profundidade 1-based ou indice 0-based)
- `--gt-encoder-depth` → `--layersync_teacher_block` (1-based preferido; padrao estudante quando omitido)
- `--reg-weight` → `--layersync_lambda`

> Notas: LayerSync sempre faz detach do hidden state professor antes da similaridade, como na implementacao de referencia. Depende de modelos que exponham hidden states (a maioria dos backbones transformer no SimpleTuner) e adiciona memoria por passo para o buffer; desabilite se a VRAM estiver apertada.

### `--checkpoint_epoch_interval`

- **O que**: Roda checkpointing a cada N epocas completas.
- **Por que**: Complementa checkpoints por passo garantindo captura nas fronteiras de epoca, mesmo quando o numero de passos varia por amostragem multi-dataset.

### `--resume_from_checkpoint`

- **O que**: Especifica se e de onde retomar o treinamento. Aceita `latest`, um nome/caminho local de checkpoint ou um URI S3/R2.
- **Por que**: Permite continuar de um estado salvo, manualmente ou do mais recente.
- **Retomada remota**: Forneca um URI completo (`s3://bucket/jobs/.../checkpoint-100`) ou uma chave relativa ao bucket (`jobs/.../checkpoint-100`).
- **Requisitos**: A retomada a partir de um URI S3/R2 precisa de uma entrada S3 em publishing_config (bucket + credenciais) que consiga ler o checkpoint.
- **Notas**: Checkpoints remotos devem incluir `checkpoint_manifest.json` (gerado por execucoes recentes do SimpleTuner). Um checkpoint e composto de um subdiretorio `unet` e opcionalmente `unet_ema`. O `unet` pode ser colocado em qualquer layout Diffusers SDXL para usar como modelo normal.

Com armazenamento gerenciado, `latest` escolhe o maior passo da sua última execução no mesmo ambiente e destino. A primeira execução começa do zero. Se o checkpoint solicitado faltar ou o da execução correspondente estiver inutilizável, a inicialização para. Escolha None para começar do zero. O orquestrador transmite o estado recebido ao worker atribuído. Um diretório local exige o mesmo worker principal. Para Hub ou S3/R2, ative a publicação de checkpoints em um destino confiável com acesso de leitura e escrita. O Hub salva o estado completo em `simpletuner-checkpoints/<job-id>/`. Use um repositório privado, atualize o worker e mantenha a topologia e as configurações do conjunto de dados.

Na interface web, escolha os workers e confira a execução de origem, o passo do checkpoint e o destino dos resultados. Se o checkpoint estiver indisponível, escolha uma execução anterior ou comece do zero. Alterar o destino mantém a origem selecionada. O destino vale apenas para esta execução, a menos que você peça para lembrá-lo. Os resultados retornam ao orquestrador após a conclusão bem-sucedida. Para retomar um treinamento interrompido, publique checkpoints durante o treinamento no S3/R2 ou ative explicitamente o estado completo em um destino privado do Hub. Publicar apenas checkpoints do modelo não ativa o envio do estado completo.

> ℹ️ Modelos transformer como PixArt, SD3 ou Hunyuan usam os subdiretorios `transformer` e `transformer_ema`.

### `--init_lora_step`

- **O que**: Continua a contagem do passo global a partir do adapter somente de modelo carregado por `--init_lora`.
- **Quando**: Use somente quando o checkpoint completo do trainer nao estiver disponivel, mas os pesos LoRA tiverem sobrevivido.
- **Inferencia automatica**: Quando esta opcao e omitida, o SimpleTuner usa o metadata `global_step` de um arquivo safetensors local fornecido por `--init_lora`, quando presente. Um valor explicito, incluindo `0`, substitui o metadata.
- **Requisitos**: Deve ser nao negativo e menor que `--max_train_steps`; exige `--init_lora` e nao pode ser combinado com `--resume_from_checkpoint`.
- **Estado**: A cadencia de checkpoints e validacao continua a partir desse passo, mas os estados do optimizer, sampler e RNG recomecam. Os schedules de learning rate `constant` e `constant_with_warmup` sao restaurados para o passo correspondente.

### `--init_lora_ema`

- **O que**: Carrega o estado raw `ema_model.pt` do SimpleTuner associado a `--init_lora`.
- **Requisitos**: Exige `--init_lora` e `--use_ema=true`.
- **Nota**: Espera o estado EMA raw salvo com o checkpoint, nao um arquivo safetensors LoRA EMA exportado.

### `--delete_invalid_checkpoints`

- **O que**: Remove checkpoints locais que nao podem ser carregados ao retomar.
- **Comportamento**: Com `--resume_from_checkpoint=latest`, o SimpleTuner remove checkpoints locais invalidos e tenta o proximo checkpoint mais recente. Checkpoints novos gravam um arquivo `.guard` depois que os arquivos necessarios para retomada sao salvos, entao um checkpoint mais novo sem esse guard pode ser descartado quando existe um checkpoint anterior com guard.
- **Seguranca**: Somente diretorios locais de checkpoint dentro de `output_dir` sao removidos. Caminhos explicitos de checkpoint ainda levantam a falha original de carregamento depois da remocao.
- **Padrao**: `false`

### `--disk_low_threshold`

- **O que**: Espaço mínimo livre em disco necessário antes de salvar checkpoints e compilar grafos com TorchInductor (incluindo recompilação).
- **Por que**: Detecta pouco espaço antecipadamente e aplica a ação configurada ao sistema de arquivos dos checkpoints ou do cache do compilador.
- **Formato**: String de tamanho como `100G`, `50M`, `1T`, `500K`, ou bytes simples.
- **Padrao**: Nenhum (funcionalidade desativada)
- **Escopo**: Cada processo que compila verifica `TORCHINDUCTOR_CACHE_DIR` (ou o padrão do PyTorch) e um `TRITON_CACHE_DIR` separado, quando configurado. É uma verificação prévia, não uma reserva: a compilação ainda pode esgotar o disco após iniciar, e a inicialização do backend pode escrever antes da verificação. Escolha um limite suficiente para compilar. As verificações não recuperam erros de falta de memória CUDA nem repetem compilações que falharam.

### `--disk_low_action`

- **O que**: Acao a tomar quando o espaco em disco esta abaixo do limite.
- **Opcoes**: `stop`, `wait`, `script`
- **Padrao**: `stop`
- **Comportamento**:
  - `stop`: Encerra o treinamento imediatamente com uma mensagem de erro.
  - `wait`: Faz loop a cada 30 segundos ate o espaco ficar disponivel. Pode esperar indefinidamente.
  - `script`: Executa o script especificado por `--disk_low_script` para liberar espaco.

### `--disk_low_script`

- **O que**: Caminho para um script de limpeza a executar quando o espaco em disco esta baixo.
- **Por que**: Permite limpeza automatizada (ex: remover checkpoints antigos, limpar cache) quando o espaco em disco esta baixo.
- **Notas**: Usado apenas quando `--disk_low_action=script`. O script deve ser executavel. Se o script falhar ou nao liberar espaco suficiente, o treinamento parara com um erro.
- **Padrao**: Nenhum

---

## 📊 Logging e monitoramento

### `--logging_dir`

- **O que**: Diretorio para logs do TensorBoard.
- **Por que**: Permite monitorar progresso e metricas de performance.

### `--report_to`

- **O que**: Especifica a plataforma para reportar resultados e logs.
- **Por que**: Habilita monitoramento local ou externo. `simpletuner` grava JSONL, manifesto, metadados de validacao e um relatorio HTML autonomo em `output_dir`. Use valores separados por virgula para multiplos trackers.
- **Opcoes**: simpletuner, wandb, tensorboard, swanlab, comet_ml, custom-tracker, none

### `--log_timestep_distribution`

Ativa o gráfico de dispersão dos passos de difusão no W&B ou no rastreador local do SimpleTuner. Por padrão, o treinamento evita copiar para a CPU o passo de difusão de cada amostra. Quando a opção está ativa, apenas o processo principal registra as amostras.

### `--validation_image_format`

- **O que**: Formato das imagens salvas em `output_dir/validation_images`.
- **Opcoes**: png, webp, jpeg, jxl
- **Padrao**: png

JPEG XL requer o extra `simpletuner[jxl]` e um navegador compatível com `image/jxl`.

### `--validation_image_quality`

- **O que**: Qualidade de WebP, JPEG e JPEG XL, de 1 a 100.
- **Padrao**: 90. Ignorado para PNG.

## Variaveis de configuracao do ambiente { #environment-configuration-variables }

As opcoes acima se aplicam em grande parte ao `config.json` — mas algumas entradas devem ser definidas no `config.env`.

- `TRAINING_NUM_PROCESSES` deve ser definido para o numero de GPUs no sistema. Para a maioria dos casos, isso basta para habilitar treino DDP. Use `num_processes` no `config.json` se preferir nao usar `config.env`.
- Use `accelerate_config` para indicar um arquivo de configuração do Accelerate. O [guia do FSDP2](FSDP2.pt-BR.md) descreve as opções de fragmentação e paralelismo de contexto, incluindo `fsdp_enable`, `context_parallel_size` e `context_parallel_comm_strategy`.
- Na WebUI, **Hardware → Training GPUs (process count)** controla quantas GPUs um host usa. Ative **Use global defaults** para herdar a seleção local de **Settings → GPU Workers**. Desative essa opção para definir a contagem do ambiente ou selecionar GPUs locais por ID. Grupos de workers determinam sua própria topologia. Um arquivo de configuração explícito do Accelerate tem prioridade. Para usar modelos diferentes de GPU CUDA no mesmo grupo, ative [Allow mixed GPU models](experimental/server/WORKERS.pt-BR.md).
- `TRAINING_DYNAMO_BACKEND` padrao e `no`, mas pode ser definido para qualquer backend suportado do torch.compile (ex.: `inductor`, `aot_eager`, `cudagraphs`) e combinado com `--dynamo_mode`, `--dynamo_fullgraph` ou `--dynamo_use_regional_compilation` para ajuste fino.
- Defina `SIMPLETUNER_RANK_LOCAL_INDUCTOR_CACHE_ROOT` em cada host para dar a cada rank local seu próprio cache do TorchInductor em `rank-<LOCAL_RANK>`. A cada início de treinamento, o worker cria um diretório temporário nessa raiz e o remove quando o processo termina. Os kernels são recompilados a cada execução para evitar a reutilização de bibliotecas incompletas de uma execução anterior.
- `SIMPLETUNER_LOG_LEVEL` padrao e `INFO`, mas pode ser definido para `DEBUG` para adicionar mais informacoes de issues no `debug.log`.
- `SIMPLETUNER_ALLOW_MODIFYING_BSZ=1` ignora a verificação de incompatibilidade de batch_size do sampler ao retomar de um checkpoint. Use apenas se intencionalmente alterou `train_batch_size` entre execuções e aceita o risco de estado inconsistente do sampler. Equivalente a `--i_know_what_i_am_doing`.
- `VENV_PATH` pode ser definido para o caminho do seu virtual env python, se nao estiver no local tipico `.venv`.
- `ACCELERATE_EXTRA_ARGS` pode ficar vazio ou conter argumentos extras como `--multi_gpu` ou flags especificas do FSDP.

---

Este e um panorama basico para ajudar voce a comecar. Para uma lista completa de opcoes e explicacoes mais detalhadas, consulte a especificacao completa:

## Referência da linha de comando

[Consulte a lista completa de argumentos](trainer-help.txt) ou exiba as opções e os valores aceitos pela versão instalada.

```bash
python -m simpletuner.train --help
```

<details markdown="1">
<summary>Ajuda completa do treinador</summary>

```text
--8<-- "documentation/trainer-help.txt"
```

</details>

### `--distillation_method=anyflow2`

O AnyFlow 2 treina uma LoRA PEFT padrão em modelos de fluxo compatíveis com os intervalos do AnyFlow v1. O Wan bidirecional de texto para vídeo e o Anima também aceitam conjuntos de dados apenas com legendas. [AnyFlow 2](experimental/ANYFLOW.pt-BR.md).

### `--distillation_method=assistant_lora`

`--distillation_method=assistant_lora` treina um adaptador auxiliar positivo com novas gerações do modelo base, desativando o adaptador e usando datasets de legendas. O suporte inicial é Qwen Image 2.1. `distillation_config.assistant_lora` aceita `num_inference_steps` (40), `resolutions` (`[[1024, 1024]]`, largura e altura, múltiplos de 32) e `seed` (42). Exige embeddings de texto pré-calculados; não armazena latentes finais. Consulte o [guia do Qwen](quickstart/QWEN_IMAGE_2-1.pt-BR.md).

Datasets de legendas aceitam `dataloader_prefetch: true` quando todos os datasets de treinamento salvam no checkpoint a posição dos lotes consumidos. Isso inclui datasets de legendas, o agendamento nativo do Webshart e os amostradores de imagem, vídeo e áudio que salvam a posição dos lotes consumidos. A retomada rejeita mudanças nos identificadores/textos, lote, repetições, embaralhamento, semente, acumulação ou configuração distribuída. Os checkpoints do auxiliar também rejeitam mudanças na semente de geração, na lista de resoluções ou no número de passos de inferência do professor.

Assistant LoRA e AnyFlow elevam temporariamente o limite do cache de compilação Dynamo por código para pelo menos 32, acomodando variantes do professor, treino e validação. Um limite maior do usuário é preservado; o original é restaurado ao sair, inclusive após erros.

### `--minimax_h3_prompt_expander_url`

Opcionalmente, defina `minimax_h3_prompt_expander_url` para um servidor compatível com OpenAI que hospede `MiniMaxAI/MiniMax-H3-Image-PE`. Os prompts oficiais de geração e edição expandem legendas positivas antes do cache, incluindo referências na edição. Para autenticação, use a variável `MINIMAX_H3_PROMPT_EXPANDER_API_KEY`. Deixe a URL vazia para manter as legendas originais. O treinamento LoRA de `h3_image` carrega automaticamente o assistente congelado de `SimpleTuner/minimax-h3-image-training-assistant` (`pytorch_lora_weights.safetensors`). Substitua-o com `assistant_lora_path` ou desative-o com `disable_assistant_lora=true`.

## Comandos de reparo de workers

Ao atualizar um worker de GPU supervisionado, selecione o branch de origin com `--branch` e fixe o SHA completo com `--expected-revision`. Na nova tentativa, exija esse SHA com `--require-revision`. Reutilize a mesma `--idempotency-key` para recuperar o ID da tentativa e use `--format json` em scripts.

[`simpletuner workers update`](experimental/server/WORKERS.md#update-a-workers-source) · [`simpletuner jobs retry`](JOB_QUEUE.md)

### `simpletuner worker --max-lifetime`

Define o prazo do checkpoint a partir do início do processo do worker. Por exemplo, use `--max-lifetime 5.9h` se um supervisor externo reinicia o worker a cada seis horas. A opção implica `--persistent` e a retomada automática exige um destino compartilhado compatível com S3.

[Reinícios programados de workers](experimental/server/WORKERS.pt-BR.md#scheduled-worker-restarts)

### `simpletuner worker --worker-token-file`

Em `simpletuner worker`, `--worker-token-file PATH` (ou `SIMPLETUNER_WORKER_TOKEN_FILE`) seleciona um arquivo privado de credenciais com permissão de escrita. No primeiro uso, o worker troca o ticket e substitui o arquivo. Consulte o [registro de workers](experimental/server/WORKERS.pt-BR.md#chat-enrollment).

### `simpletuner worker --transport`

O modo padrão é `direct` (HTTP/SSE). Para usar `cloudflare`, informe `--relay-url` e `--relay-token` junto com a credencial do worker. A opção `--worker-id` verifica a identidade registrada. Para enviar amostras de validação, adicione o bucket R2 vinculado como destino e habilite a publicação de validações.

`SIMPLETUNER_WORKER_TRANSPORT` · `SIMPLETUNER_CF_RELAY_URL` · `SIMPLETUNER_CF_RELAY_TOKEN` · `SIMPLETUNER_WORKER_ID` · [Cloudflare](experimental/cloud/CLOUDFLARE.md)

### `SIMPLETUNER_CF_VAST_IMAGE`

No orquestrador, fixe pelo resumo SHA-256 uma imagem confiável para o grupo da Vast.ai com suporte ao relé. A configuração só afeta inicializações do grupo via Cloudflare. [Cloudflare](experimental/cloud/CLOUDFLARE.md#vastai-image-setup)
