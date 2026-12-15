# Configuração

## Instalação

### Imagem Docker

Em uma máquina Linux x86-64 com o Docker configurado para usar uma GPU NVIDIA e um driver compatível com CUDA 13.2, baixe a [imagem pré-compilada do SimpleTuner](https://ghcr.io/bghira/simpletuner).

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

Consulte o [guia do Docker](DOCKER.pt-BR.md) para iniciar a interface web. No Windows, use o Docker com WSL2.

### Método de instalação via pip

Você pode instalar o SimpleTuner usando pip, o que é recomendado para a maioria dos usuários:

```bash
# for CUDA
pip install 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# for CUDA 13.2 / Blackwell (NVIDIA B-series GPUs)
pip install 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# for ROCm
pip install 'simpletuner[rocm]' --extra-index-url https://download.pytorch.org/whl/rocm10.0 --extra-index-url https://download.pytorch.org/whl/cpu
# for Apple Silicon
pip install 'simpletuner[apple]'
# for CPU-only (not recommended)
pip install 'simpletuner[cpu]'
# for JPEG XL support (optional)
pip install 'simpletuner[jxl]'

# development requirements (optional, only for submitting PRs or running tests)
pip install 'simpletuner[dev]'
```

Tanto `cuda` quanto `cuda13` selecionam PyTorch 2.15 com CUDA 13.2. Esses extras não oferecem mais suporte ao CUDA 12. Use um driver compatível com CUDA 13.2. As instalações Apple Silicon e CPU também exigem PyTorch 2.15; o TorchAO foi atualizado para 0.18. Os aliases nightly usam CUDA 13.2 e compartilham as configurações `SIMPLETUNER_CUDA_NIGHTLY_*`.

O extra ROCm seleciona o PyTorch 2.15.0 para ROCm 10.0 e o wheel TorchAO 0.17.0 contendo apenas Python (`+cpu`). As operações PyTorch/Triton do TorchAO continuam sendo executadas nas GPUs AMD. O PyTorch instala o pacote `triton-rocm` correspondente; não instale o `triton` genérico junto com ele.

Os extras `cuda` e `cuda13` incluem CUTLASS DSL, TVM FFI e Ninja para KohakuFA-CuTe. Tenha um compilador C++20 disponível; a extensão é compilada no primeiro uso.

#### Extensões CUDA {#cuda-extensions}

Se precisar compilar uma extensão CUDA, use uma imagem de desenvolvimento CUDA ou instale o toolkit que corresponde a `torch.version.cuda`. Os extras `cuda` e `cuda13` do SimpleTuner 5.2.0 instalam wheels para CUDA 13.2, então use o toolkit CUDA 13.2. Mantenha `nvcc` no `PATH` e defina `CUDA_HOME` se a compilação precisar do caminho do toolkit.

#### Transformer Engine FP8

O Transformer Engine é compilado com o PyTorch instalado. Primeiro instale o extra `cuda` acima e o kit de desenvolvimento CUDA 13.2; depois execute estes comandos no ambiente virtual ativo. Ajuste `CUDA_HOME` se o kit estiver instalado em outro local.

```bash
pip install setuptools wheel pybind11 cmake ninja
export CUDA_HOME=/usr/local/cuda-13.2
export CUDNN_PATH="$(python -c 'import nvidia.cudnn; print(next(iter(nvidia.cudnn.__path__)))')"
export CPLUS_INCLUDE_PATH="$(python -c 'import nvidia.nccl; print(next(iter(nvidia.nccl.__path__)))')/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
pip install --no-build-isolation 'simpletuner[cuda13-transformerengine]' --extra-index-url https://download.pytorch.org/whl/cu132
```

### Método via repositório Git

Para desenvolvimento local ou testes, você pode clonar o repositório SimpleTuner e configurar o venv do Python:

```bash
git clone --branch=release https://github.com/bghira/SimpleTuner.git

cd SimpleTuner

python3.13 -m venv .venv

source .venv/bin/activate
```

> ℹ️ Você pode usar seu próprio caminho de venv personalizado definindo `export VENV_PATH=/path/to/.venv` no arquivo `config/config.env`.

**Nota:** Estamos instalando a branch `release` aqui; a branch `main` pode conter recursos experimentais que talvez tenham melhores resultados ou menor uso de memória.

Instale o SimpleTuner com detecção automática de plataforma:

```bash
# Basic installation (auto-detects CUDA/ROCm/Apple)
pip install -e .

# With JPEG XL support
pip install -e .[jxl]
```

**Nota:** O setup.py detecta automaticamente sua plataforma (CUDA/ROCm/Apple) e instala as dependências apropriadas.

#### Etapas adicionais para NVIDIA Hopper / Blackwell

Opcionalmente, hardware Hopper (ou mais recente) pode usar o FlashAttention3 para melhorar o desempenho de inferência e treinamento ao usar `torch.compile`.

Você precisará executar a seguinte sequência de comandos no diretório do SimpleTuner, com seu venv ativo:

```bash
git clone https://github.com/Dao-AILab/flash-attention
pushd flash-attention
  pushd hopper
    python setup.py install
  popd
popd
```

> ⚠️ Gerenciar a build do flash_attn é pouco suportado no SimpleTuner no momento. Isso pode quebrar em atualizações, exigindo que você refaça esse procedimento manualmente de tempos em tempos.

#### Etapas adicionais para AMD ROCm

O seguinte deve ser executado para um AMD MI300X ser utilizável:

```bash
apt install amd-smi-lib
pushd /opt/rocm/share/amd_smi
  python3 -m pip install --upgrade pip
  python3 -m pip install .
popd
```

> ℹ️ **Padrões de aceleração ROCm**: Quando o SimpleTuner detecta um build do PyTorch com HIP habilitado ele exporta automaticamente `PYTORCH_TUNABLEOP_ENABLED=1` (a menos que você já tenha definido) para que os kernels TunableOp estejam disponíveis. Em dispositivos MI300/gfx94x também definimos `HIPBLASLT_ALLOW_TF32=1` por padrão, habilitando os caminhos TF32 do hipBLASLt sem exigir ajustes manuais de ambiente.

### Todas as plataformas

- 2a. **Opção Um (Recomendada)**: Execute `simpletuner configure`
- 2b. **Opção Dois**: Copie `config/config.json.example` para `config/config.json` e depois preencha os detalhes.

> ⚠️ Para usuários localizados em países onde o Hugging Face Hub não é facilmente acessível, você deve adicionar `HF_ENDPOINT=https://hf-mirror.com` ao seu `~/.bashrc` ou `~/.zshrc` dependendo de qual `$SHELL` seu sistema usa.

#### Treinamento com múltiplas GPUs {#multiple-gpu-training}

Na primeira abertura da WebUI, **GPU Configuration** mostra os dispositivos detectados. Em **GPU Launch Strategy**, escolha um modo para o treinamento local.

- **Single GPU only**. Inicia um processo de treinamento.
- **Auto-detect available GPUs**. Usa as GPUs detectadas.
- **Choose GPUs manually**. Selecione os IDs das GPUs ou informe o número de processos se nenhum dispositivo for detectado.
- **Use the GPU count specified in each environment**. Usa a quantidade de GPUs salva no ambiente de treinamento.

Para alterar o padrão, acesse **Settings → GPU Workers → Local GPU defaults**. Na aba **Hardware** do ambiente, mantenha **Use global defaults** marcado para herdar esse padrão. Desmarque a opção para escolher a quantidade ou os IDs das GPUs daquele ambiente. Em Settings, o modo por ambiente se chama **Use the GPU count from each environment**.

##### Configuração manual

Se não estiver usando a WebUI, você pode controlar a visibilidade das GPUs diretamente no seu `config.json`:

```json
{
  "accelerate_visible_devices": [0, 1, 2],
  "num_processes": 3
}
```

Isso restringirá o treinamento às GPUs 0, 1 e 2, iniciando 3 processos.

3. O padrão do monitoramento externo é `report_to: "none"`. Para usar o Weights & Biases, defina `"report_to": "wandb"` no `config.json` ou use `--report_to=wandb` e faça login:

```bash
wandb login
```

Siga as instruções exibidas para localizar sua chave de API e configurá-la.

Depois disso, todas as suas sessões de treinamento e dados de validação estarão disponíveis no Weights & Biases.

> ℹ️ Se você quiser desativar os relatórios do Weights & Biases ou do Tensorboard, use `--report_to=none`

4. Inicie o treinamento com simpletuner; os logs serão gravados em `debug.log`

```bash
simpletuner train
```

> ⚠️ Neste ponto, se você usou `simpletuner configure`, está pronto! Caso contrário, esses comandos funcionarão, mas é necessária configuração adicional. Veja [o tutorial](TUTORIAL.md) para mais informações.

### Executar testes unitários

Para executar testes unitários e garantir que a instalação foi concluída com sucesso:

```bash
python -m unittest discover tests/
```

## Avançado: múltiplos ambientes de configuração

Para usuários que treinam vários modelos ou precisam alternar rapidamente entre diferentes conjuntos de dados ou configurações, duas variáveis de ambiente são verificadas na inicialização.

Para usá-las:

```bash
simpletuner train env=default config_backend=env
```

- `env` terá como padrão `default`, que aponta para o diretório típico `SimpleTuner/config/` que este guia ajudou você a configurar
  - Usar `simpletuner train env=pixart` usará o diretório `SimpleTuner/config/pixart` para encontrar `config.env`
- `config_backend` terá como padrão `env`, que usa o arquivo `config.env` típico que este guia ajudou você a configurar
  - Opções suportadas: `env`, `json`, `toml` ou `cmd` se você depende de executar `train.py` manualmente
  - Usar `simpletuner train config_backend=json` procurará por `SimpleTuner/config/config.json` em vez de `config.env`
  - Da mesma forma, `config_backend=toml` usará `config.env`

Você pode criar `config/config.env` que contém um ou ambos estes valores:

```bash
ENV=default
CONFIG_BACKEND=json
```

Eles serão lembrados nas execuções subsequentes. Note que estes podem ser adicionados além das opções de multiGPU descritas [acima](#multiple-gpu-training).

## Dados de Treinamento

Um conjunto de dados publicamente disponível está disponível [no Hugging Face Hub](https://huggingface.co/datasets/bghira/pseudo-camera-10k) com aproximadamente 10k imagens com legendas como nomes de arquivo, prontas para uso com SimpleTuner.

Você pode organizar as imagens em uma única pasta ou organizá-las de forma ordenada em subdiretórios.

### Diretrizes de seleção de imagens

**Requisitos de qualidade:**
- Sem artefatos de JPEG ou imagens borradas - modelos modernos detectam isso
- Evite ruído granulado de sensor CMOS (aparecerá em todas as imagens geradas)
- Sem marcas d'água, selos ou assinaturas (serão aprendidos)
- Quadros de filme geralmente não funcionam devido à compressão (use stills de produção)

**Especificações técnicas:**
- Imagens idealmente divisíveis por 64 (permite reutilização sem redimensionar)
- Misture imagens quadradas e não quadradas para capacidades equilibradas
- Use conjuntos de dados variados e de alta qualidade para melhores resultados

### Geração de legendas

Gere legendas com o [CaptionFlow](CAPTIONFLOW.pt-BR.md). O treinador aceita as seguintes fontes de legendas.

- Nome do arquivo como legenda (padrão)
- Arquivos de texto com `--caption_strategy=textfile`
- JSONL, CSV ou arquivos de metadados avançados

**Ferramentas de legendagem recomendadas:**
- **InternVL2**: Melhor qualidade, mas lento (conjuntos pequenos)
- **BLIP3**: Melhor opção leve com boa aderência às instruções
- **Florence2**: Mais rápido, mas alguns não gostam dos resultados

### Tamanho do lote de treinamento

Seu tamanho máximo de lote depende de VRAM e resolução:
```
vram use = batch size * resolution + base_requirements
```

**Princípios-chave:**
- Use o maior tamanho de lote possível sem problemas de VRAM
- Maior resolução = mais VRAM = menor tamanho de lote
- Se o tamanho de lote 1 a 128x128 não funcionar, o hardware é insuficiente

#### Requisitos de dataset para múltiplas GPUs

Ao treinar com múltiplas GPUs, seu dataset precisa ser grande o suficiente para o **tamanho de lote efetivo**:
```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

**Exemplo:** Com 4 GPUs e `train_batch_size=4`, você precisa de pelo menos 16 amostras por bucket de proporção.

**Soluções para conjuntos de dados pequenos:**
- Use `--allow_dataset_oversubscription` para ajustar repetições automaticamente
- Defina `repeats` manualmente na configuração do dataloader
- Reduza o tamanho de lote ou a contagem de GPUs

Veja [DATALOADER.md](DATALOADER.md#multi-gpu-training-and-dataset-sizing) para detalhes completos.

## Publicando no Hugging Face Hub

Para enviar modelos ao Hub automaticamente ao finalizar, adicione ao `config/config.json`:

```json
{
  "push_to_hub": true,
  "hub_model_name": "your-model-name"
}
```

Faça login antes do treinamento:
```bash
huggingface-cli login
```

## Depuração

Ative logs detalhados adicionando ao `config/config.env`:

```bash
export SIMPLETUNER_LOG_LEVEL=DEBUG
export SIMPLETUNER_TRAINING_LOOP_LOG_LEVEL=DEBUG
```

Um arquivo `debug.log` será criado na raiz do projeto com todas as entradas de log.
