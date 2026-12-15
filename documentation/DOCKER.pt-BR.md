# Docker para SimpleTuner

Esta configuração Docker fornece um ambiente abrangente para executar o SimpleTuner em várias plataformas, incluindo Runpod, Vast.ai e outros hosts compatíveis com Docker. Ela é otimizada para facilidade de uso e robustez, integrando ferramentas e bibliotecas essenciais para projetos de machine learning.

## Baixar e executar a imagem publicada

Estes comandos baixam a imagem com CUDA 13.2 e iniciam a interface web em uma máquina Linux x86-64 com acesso à GPU NVIDIA pelo Docker.

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
docker run --gpus all -p 127.0.0.1:8001:8001 ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

Abra a [interface web](http://localhost:8001) na máquina que executa o Docker. Consulte as tags publicadas no [GitHub Container Registry](https://ghcr.io/bghira/simpletuner).

Selecione **Development** ao registrar um worker da Vast.ai ou em **GPU Workers → Configure Worker → Storage → Image profile**. Confira a versão antes de confirmar. A reconstrução do contêiner apaga arquivos fora dos volumes montados. Se a instância não existir mais, a escolha valerá para a próxima locação.

`ghcr.io/bghira/simpletuner-devel:5.2.0-cu132-vast.1` — Os dois repositórios oferecem a mesma imagem completa para esta primeira tag. As próximas versões usam uma imagem padrão menor.

## Recursos do contêiner

- Standard inclui o compilador CUDA para extensões de treinamento. Development acrescenta Nsight Systems, Nsight Compute, CUDA-GDB e Compute Sanitizer.
- Git, Git LFS, FFmpeg, SSH e o compilador necessário para extensões CUDA.
- Python 3.12 e as mesmas dependências PyTorch para CUDA 13.2 do extra CUDA do projeto. O build instala o checkout atual.
- As credenciais do Hugging Face e do W&B são lidas das variáveis de ambiente em tempo de execução.

## Primeiros passos

### Suporte a Windows via WSL (Experimental)

O guia a seguir foi testado em uma distribuição WSL2 com Dockerengine instalado.


### 1. Construindo o contêiner

Clone o repositório e navegue até o diretório que contém o Dockerfile. Construa a imagem Docker usando:

```bash
docker build --platform linux/amd64 -t simpletuner .
docker build --platform linux/amd64 --build-arg IMAGE_VARIANT=devel -t simpletuner-devel .
```

### 2. Executando o contêiner

Para executar o contêiner com suporte a GPU, execute:

```bash
docker run --gpus all -it -p 22:22 -p 127.0.0.1:8001:8001 simpletuner
```

O contêiner inicia a WebUI na porta 8001. Abra `http://localhost:8001` no host do Docker. A porta 22 fornece acesso SSH quando uma chave pública está configurada.

### 3. Variáveis de ambiente

Para facilitar a integração com ferramentas externas, o contêiner suporta variáveis de ambiente para os tokens do Hugging Face e WandB. Passe-as em tempo de execução da seguinte forma:

```bash
docker run --gpus all -e HF_TOKEN='your_token' -e WANDB_API_KEY='your_token' -it -p 22:22 -p 127.0.0.1:8001:8001 simpletuner
```

### 4. Volumes de dados

Para armazenamento persistente e compartilhamento de dados entre o host e o contêiner, monte um volume de dados:

```bash
docker run --gpus all -v /path/on/host:/workspace -it -p 22:22 -p 127.0.0.1:8001:8001 simpletuner
```

### 5. Acesso SSH

A imagem só inicia o SSH no modo servidor e se você fornecer uma chave pública. Use `SSH_PUBLIC_KEY` no Vast.ai ou `PUBLIC_KEY` no Runpod. Para comandos manuais, configure as credenciais no shell quando precisar.

### 6. Usando SimpleTuner

SimpleTuner já vem pré-instalado e pronto para uso. Você pode executar comandos de treinamento diretamente:

```bash
simpletuner configure
simpletuner train
```

Para configuração e setup, consulte a [documentação de instalação](INSTALL.md) e os [guias de início rápido](QUICKSTART.md).

### Executar a imagem como worker de GPU

Forneça a URL do orquestrador e a credencial do worker no ambiente do contêiner. O worker roda em primeiro plano sem iniciar a interface Web ou o SSH. Ele precisa de acesso de saída ao orquestrador, mas não de uma porta de entrada.

```bash
docker run --rm --gpus all --shm-size=16g \
  -e SIMPLETUNER_ORCHESTRATOR_URL \
  -e SIMPLETUNER_WORKER_TOKEN \
  simpletuner simpletuner worker
```

No Vast.ai, selecione o modo Entrypoint e use `simpletuner worker` como comando do contêiner. Os modos SSH e Jupyter substituem o entrypoint da imagem. No Runpod, use o mesmo comando no template do Pod.

Para alugar armazenamento em uma máquina específica, abra **GPU Workers → Configure Worker → Storage**. A Vast.ai começa a cobrar quando você confirma. Para um worker gerenciado, o SimpleTuner salva o novo volume para a próxima instância de substituição nessa máquina. Também é possível selecionar um volume existente desconectado. Reiniciar a instância ou recriar o contêiner mantém as montagens atuais. Limpar a seleção mantém a cobrança. Exclua volumes sem uso em **Vast.ai → Volumes**.

Na interface web, abra **Vast.ai → Volumes**, procure GPUs na máquina do volume e ative **Store dataset copies and training caches on this volume** ao implantar o worker. Essa opção usa a imagem 5.2.0. Ao iniciar o treino, escolha **Copy from this server** para transferir arquivos locais. O worker usa a pasta `simpletuner-data` em `/workspace` para cópias autorizadas e caminhos de cache local padrão e relativos dos conjuntos de dados gerenciados. Os caminhos absolutos, o armazenamento remoto e as configurações de saída permanecem iguais. O worker remove as cópias expiradas durante a limpeza. Os caches persistem após a exclusão da instância. Confira o espaço nos dois discos. A Vast cobra pelo volume separadamente até que você o exclua.

Use um host NVIDIA com driver compatível com CUDA 13.2. Teste a imagem na GPU desejada antes de adotá-la como padrão do provedor.

## Configuração adicional

### Scripts e configurações personalizadas

Se você quiser adicionar scripts de inicialização personalizados ou modificar configurações, estenda o script de entrada (`docker-start.sh`) para atender às suas necessidades específicas.

Se alguma capacidade não puder ser obtida por meio desta configuração, por favor abra uma nova issue.

### Docker Compose

O `docker-compose.yml` do repositório inicia a WebUI na porta 8001 e expõe o SSH na porta 2222 do host. Ele monta `./config`, `./datasets` e `./output` em `/workspace/simpletuner`. Execute os comandos na raiz do repositório.

```bash
docker compose up -d
docker compose exec simpletuner /bin/bash
```

> ⚠️ Tenha cuidado com o manuseio de seus tokens do WandB e Hugging Face! É recomendável não commitá-los nem mesmo em um repositório privado para garantir que não sejam vazados. Para casos de uso em produção, recomenda-se armazenamento de gerenciamento de chaves, mas isso está fora do escopo deste guia.
---

## Solução de problemas

### Incompatibilidade de versão do CUDA

**Sintoma**: A aplicação falha ao utilizar a GPU, ou aparecem erros relacionados a bibliotecas CUDA ao tentar executar tarefas aceleradas por GPU.

**Causa**: Este problema pode ocorrer se a versão do CUDA instalada dentro do contêiner Docker não corresponder à versão do driver CUDA disponível na máquina host.

**Solução**:
1. **Verifique a versão do driver CUDA no host**: Determine a versão do driver CUDA instalada na máquina host executando:
   ```bash
   nvidia-smi
   ```
   Este comando exibirá a versão do CUDA no canto superior direito da saída.

2. **Combine a versão do CUDA no contêiner**: Garanta que a versão do toolkit CUDA na sua imagem Docker seja compatível com o driver CUDA do host. A NVIDIA geralmente permite compatibilidade futura, mas verifique a matriz de compatibilidade específica no site da NVIDIA.

### Problemas de conexão SSH

**Sintoma**: Não é possível conectar ao contêiner via SSH.

**Causa**: Configuração incorreta das chaves SSH ou o serviço SSH não iniciando corretamente.

**Solução**:
1. **Verifique a configuração do SSH**: Certifique-se de que a chave pública SSH foi adicionada corretamente em `~/.ssh/authorized_keys` no contêiner. Além disso, verifique se o serviço SSH está em execução entrando no contêiner e executando:
   ```bash
   service ssh status
   ```
2. **Portas expostas**: Confirme que a porta SSH (22) está devidamente exposta e mapeada ao iniciar o contêiner, conforme mostrado nas instruções de execução:
   ```bash
   docker run --gpus all -it -p 22:22 -p 127.0.0.1:8001:8001 simpletuner
   ```

### Conselhos gerais

- **Logs e saída**: Revise os logs e a saída do contêiner em busca de mensagens de erro ou avisos que possam fornecer mais contexto sobre o problema.
- **Documentação e fóruns**: Consulte a documentação do Docker e do NVIDIA CUDA para mais dicas de solução de problemas. Fóruns da comunidade e issue trackers relacionados ao software ou às dependências específicas também podem ser recursos valiosos.
