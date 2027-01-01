# Sistema de Treinamento na Nuvem

> **Status:** Experimental
>
> **Disponivel em:** Web UI (aba Cloud)

O sistema de treinamento na nuvem do SimpleTuner permite rodar jobs de treino em provedores de GPU na nuvem sem configurar sua propria infraestrutura. O sistema e plugavel, permitindo que multiplos provedores sejam adicionados ao longo do tempo.

## Visao geral

O sistema de treinamento na nuvem oferece:

- **Rastreamento unificado de jobs** - acompanhe jobs locais e na nuvem em um unico lugar
- **Empacotamento automatico de dados** - datasets locais sao empacotados e enviados automaticamente
- **Entrega de resultados** - modelos treinados podem ser enviados para HuggingFace, S3 ou baixados localmente
- **Rastreamento de custos** - monitore gastos e custos por provedor com limites de gasto
- **Snapshots de config** - opcionalmente versiona configs de treino com git

## Git Mirror · Cloudflare Artifacts {#git-mirror-artifacts}

1. Em **Cloud → Cloudflare → Overview**, salve o ID da conta e um token de API com **Artifacts Read and Edit**. Mantenha as permissões que você usa para R2 ou Workers.
2. Ative **Git Mirror** em **Settings → Backups**. Abra o Git Mirror, inicialize o repositório local se necessário e selecione **Cloudflare Artifacts** em **Remote type**.
3. Informe o namespace e o nome do repositório. Marque **Create a new repository** apenas para um destino novo. A conexão substitui `origin` sem transferir commits.
4. Confira a branch e o histórico antes de compartilhá-los. Ative **Allow push/pull** para transferências manuais ou salve **Auto-commit on save** e **Push after snapshot** para envios automáticos. Cada transferência usa um token temporário do repositório. Se o envio falhar, o commit local será mantido.

## Limites de gastos compartilhados {#spending-limits}

Em **Cloud**, abra **Replicate → Manage limit** ou **Vast.ai → Configuration**. Um administrador pode definir um limite em USD por provedor para as últimas 24 horas, 7 dias ou 30 dias. Todos os usuários compartilham esse limite. As cotas individuais também somam gastos entre provedores. Limpar o histórico de tarefas preserva os gastos.

**Warn only** permite novas tarefas. **Block new spending** verifica os gastos acumulados e as reservas antes de aceitar novas tarefas. O SimpleTuner reserva o valor da duração estimada das previsões do Replicate ou de um minuto sem histórico. Para aluguéis, reserva um minuto pela tarifa cotada. As cobranças da Vast substituem as estimativas dos intervalos correspondentes dos recursos monitorados.

Por padrão, o trabalho em andamento continua. Com o bloqueio ativo, você pode optar por cancelar previsões ou parar instâncias gerenciadas quando o gasto acumulado atingir o limite. O progresso pode ser perdido. O armazenamento ainda pode gerar custos. O monitoramento exige um servidor ativo e acesso ao provedor. Cobranças atrasadas e tarefas longas podem ultrapassar o limite.

## Implantar um worker a partir de um grupo

Abra **Cloud → Worker Pools → Members** em qualquer provedor. Dê um nome ao primeiro grupo ou escolha **New pool** para criar outro. Selecione um host confiável da Vast.ai ou um perfil de hardware da Replicate e uma versão do Advanced Trainer compatível com workers. Ao adicionar o primeiro membro, você salva o grupo na sua conta. É possível combinar provedores. Conecte o Remote Access e configure as credenciais de cada provedor antes de iniciar um worker. A Replicate inicia uma predição de até seis horas.

Escolha **Pricing priority** para cada grupo. As alterações são salvas automaticamente.

- **Lowest estimated total** (padrão) soma a tarifa base por hora e o custo previsto das transferências.
- **Most GPU memory per dollar** divide a memória total de todas as GPUs pelo custo total estimado por hora. Por exemplo, 80 GiB a 2 USD/h equivalem a 40 GiB·h/USD e superam 24 GiB a 1 USD/h. A velocidade de treinamento depende da carga de trabalho.
- **Lowest base rate** compara os preços por hora antes das transferências.
- **Lowest estimated transfer cost** compara o custo previsto de uploads e downloads. A tarifa integral da Replicate conta como custo base. Sem tráfego, todas as estimativas de transferência são zero.

Em caso de empate, vence o menor total. O limite por hora começa no menor total estimado e sempre inclui as transferências. Aumente o limite para autorizar uma oferta mais cara. Cada implantação mantém a prioridade aprovada nas novas tentativas.

1. Em **Compare & start**, escolha o grupo, a quantidade de GPUs, a VRAM mínima por GPU e a duração mínima. Informe o tráfego previsto para incluir os custos de rede do Vast.ai. A Replicate usa a tarifa de hardware configurada e aceita até seis horas.
2. Selecione **Compare offers** e defina o preço máximo estimado por hora e o tempo limite de conexão. **Start paid worker** autoriza as ofertas elegíveis exibidas. O orquestrador verifica preços e disponibilidade antes de cada tentativa. Os custos de transferência podem variar.
3. Acompanhe a inicialização em **Launch history**. Se uma oferta for recusada, o SimpleTuner tenta a próxima oferta aprovada em ordem de prioridade. Se o worker não se conectar, o SimpleTuner confirma o fim do aluguel e ignora esse membro durante a implantação. Se o resultado for incerto, a substituição é suspensa. Consulte o provedor antes de tentar novamente.

**Cancel startup** interrompe as tentativas e libera o aluguel pendente. Fechar a janela mantém a inicialização em andamento. Após a conexão, escolha **Run** e selecione o worker em **GPU Workers**. Encerre o aluguel no provedor. A substituição cobre apenas a inicialização. Para volumes locais ou aluguel apenas de armazenamento, escolha uma oferta específica do Vast.ai.

## Buscar GPUs no Vast.ai

Abra **Cloud → Vast.ai → Find GPUs** e escolha o número de GPUs, a VRAM mínima por GPU e o tempo mínimo de locação. A busca mostra hosts sob demanda verificados que são compatíveis com a imagem oficial do worker com CUDA 13.2. O valor estimado por hora vale para a instância inteira com 60 GB de disco. A janela de locação mostra por quanto tempo o host está disponível no momento.

Defina **Min download** e **Min upload** separadamente em Mbps. Deixe o campo vazio ou digite zero para não exigir um mínimo nessa direção. Os workers ainda devem atender aos limites na implantação. A busca no grupo exclui provedores que não informam as velocidades solicitadas.

Informe o volume previsto de download e upload em TiB por hora do ponto de vista da instância. A tabela soma os dois custos ao preço base por hora. Deixe os dois valores em zero para comparar os preços base.

O Vast retorna até 20 ofertas com os menores preços base. A tabela começa ordenada pelo custo estimado por hora. Selecione o cabeçalho de uma coluna para ordenar por ela e selecione novamente para inverter a ordem. Combine o filtro de país com a caixa de pesquisa para filtrar os resultados de todas as páginas.

Expanda uma oferta para ver os IDs do host e da máquina, o período de aluguel e as tarifas de disco e rede. **Add to pool** salva o host. Escolha um **Worker pool** para pesquisar apenas nos hosts da Vast.ai daquele grupo. Gerencie os membros em **Worker Pools → Members**.

Marque ofertas em uma ou mais páginas, digite o nome de um novo grupo ou escolha um existente e clique em **Add selected to pool**. A caixa de seleção do cabeçalho seleciona apenas a página atual. As ofertas que não puderem ser adicionadas continuam marcadas para você tentar novamente.

Se você tiver permissão para gerenciar workers, as duas ações também registram cada máquina selecionada em **GPU Workers** para configuração manual. Copie cada novo token antes de fechar a janela. Adicionar a mesma máquina a outro grupo reutiliza seu worker e mantém o token. Nenhuma das ações aluga instâncias.

**Instances** lista os aluguéis atuais da conta Vast.ai conectada, incluindo instâncias paradas. **Launch history** mostra apenas os workers iniciados a partir de grupos. Escolha **Ban host** em uma oferta ou instância ou selecione um host conhecido em **Host bans**. Informe um motivo para excluí-lo de todos os seus grupos e de pesquisas futuras até o desbloqueio. Os aluguéis existentes continuam ativos.

Pesquise sem chave. **Configuration → Test access** verifica a chave ativa. Selecione **Register GPU worker** na oferta. **Register only** cria um token para a [configuração manual](../../DOCKER.pt-BR.md). Com o Remote Access conectado e uma chave do Vast, inicie uma instância paga ou marque **Deploy storage only** para solicitar uma instância parada com a imagem de treinamento. A imagem de treinamento ainda pode ser baixada na primeira inicialização. Há cobrança por armazenamento e transferências. Inicie a instância no Vast.ai quando houver GPUs disponíveis. Mantenha a janela aberta para acompanhar a conexão do worker. Quando o worker estiver pronto, escolha **Run** e selecione-o em **GPU Workers**. Destrua a instância no Vast.ai para encerrar a cobrança. Remover o worker ou bloquear o host mantém os aluguéis ativos.

Para um worker independente da Vast.ai, abra **GPU Workers → Configure Worker → Storage → Image profile**. Selecione **Standard** ou **Development**, confira **Version** e confirme a ação disponível. Se a instância já tiver sido excluída, **Save image** aplica a escolha ao próximo aluguel. O SimpleTuner pausa o agendamento durante a troca e mantém as pausas manuais. Se o worker perdeu as configurações de conexão, pare a instância, conecte o Remote Access e selecione **Repair worker** no aviso de falha na inicialização. Confirme a substituição do token e envie o trabalho novamente quando quiser. Antes de qualquer uma das ações, faça backup dos arquivos fora dos volumes anexados. A Vast.ai pode recriar o contêiner.

Escolha **Start paid GPU and run** para iniciar um worker parado. Se a Vast recusar a inicialização, o SimpleTuner verifica se há uma solicitação de GPU pendente e tenta interrompê-la até a Vast confirmar. Quando a fila esvazia, a GPU para e a cobrança pelo disco continua.

Para um worker independente, o SimpleTuner aguarda até 15 minutos para que a Vast aloque os recursos e carregue o contêiner. Quando a Vast informa que o contêiner está em execução, o worker tem cinco minutos para se conectar. Se o prazo de qualquer uma das etapas expirar, o SimpleTuner marca as tarefas em espera como falhas e solicita a parada da instância. Em **GPU Workers**, o estado do contêiner aparece abaixo do valor por hora. O worker exibe **stopping** até a Vast confirmar a parada.

Se você excluiu a instância, uma inicialização paga pode alugar a mesma máquina novamente dentro das tarifas salvas de GPU e disco. Workers antigos e tarifas maiores exigem uma nova cotação. Confira a quantidade de GPUs, a imagem, o volume e os custos no aviso. Escolha **Recreate and run** para aprovar esses limites e iniciar o trabalho enviado. O SimpleTuner verifica o preço novamente antes de alugar. O disco novo está vazio. O volume salvo precisa estar disponível para ser reconectado.

Em **GPU Workers**, expanda uma linha para ver a conexão e os custos por hora. As tarifas da Replicate são estimativas. Em uma instância independente da Vast parada, **Delete stopped instance** apaga o disco permanentemente e mantém o worker registrado. Volumes alugados separadamente continuam sendo cobrados.

A opção **Delete stopped instances** vem marcada em novos registros da Vast na interface web. Quando a fila esvazia, o SimpleTuner solicita a parada da instância e agenda a exclusão para 15 minutos depois. O orquestrador verifica o prazo ao conferir o estado dos workers. Iniciar outro trabalho cancela o temporizador. Desmarque a opção para manter o disco entre trabalhos. Os registros existentes permanecem inalterados.

Abra **Volumes** na aba Vast.ai para listar, alugar ou excluir volumes. O SimpleTuner usa `VAST_API_KEY` quando a variável está definida no servidor. Caso contrário, usa a chave pessoal salva na aba Vast.ai. **Find GPUs on this host** restringe a busca à máquina física do volume. Ao alugar a GPU no Vast.ai, vincule o volume e monte-o em `/workspace`. Excluir a instância não encerra a cobrança do volume.

Para continuar em outro host, publique um checkpoint completo, com manifesto e estado de treinamento, no Cloudflare R2. Use `provider: s3`, `region: auto`, o bucket privado e o endpoint S3 do R2. Forneça as credenciais S3 ao novo worker e a URI do checkpoint em `resume_from_checkpoint`. Mantenha o modelo, a configuração do dataset e a topologia de treinamento.

## Conceitos chave

Antes de usar treinamento na nuvem, entenda estas tres coisas:

### 1. O que acontece com seus dados

Quando voce envia um job na nuvem:

1. **Datasets sao empacotados** - datasets locais (`type: "local"`) sao zipados e voce ve um resumo
2. **Upload para o provedor** - o zip vai direto para o provedor na nuvem apos consentimento
3. **Treinamento roda** - o modelo pode precisar ser baixado antes das amostras serem treinadas nas GPUs da nuvem
4. **Dados sao apagados** - apos o treino, os dados enviados sao removidos dos servidores do provedor e seu modelo e entregue

**Limite de upload (Replicate):** Arquivos empacotados devem ter 100 MiB ou menos. Uploads maiores sao bloqueados antes do envio.

**Notas de seguranca:**
- Seu token de API nunca sai da sua maquina
- Arquivos sensiveis (.env, .git, credenciais) sao excluidos automaticamente
- Voce revisa e consente os uploads antes de cada job

### 2. Como voce recebe modelos treinados

O treinamento produz um modelo que precisa ir para algum lugar. Configure um dos seguintes:

| Destino | Setup | Melhor para |
|-------------|-------|----------|
| **HuggingFace Hub** | Defina env `HF_TOKEN`, habilite na aba Publishing | Compartilhar modelos, acesso facil |
| **Download local** | **Cloud → Replicate → Job updates → Cloudflare Tunnel** | Privacidade, fluxos locais |
| **Armazenamento S3** | Configure endpoint na aba Publishing | Acesso em equipe, arquivamento |

Veja [Recebendo modelos treinados](TUTORIAL.md#receiving-trained-models) para setup passo a passo.

### 3. Modelo de custos

O Replicate cobra por segundo de GPU:

| Hardware | VRAM | Custo | LoRA tipico (2000 steps) |
|----------|------|------|---------------------------|
| L40S | 48GB | ~$3.50/hr | $5-15 |

**A cobranca comeca** quando o treino inicia e **para** quando termina ou falha.

**Proteja-se:**
- Defina um limite de gasto nas configuracoes Cloud
- Estimativas de custo sao exibidas antes de cada envio
- Cancele jobs em execucao a qualquer momento (voce paga pelo tempo usado)

Veja [Custos](REPLICATE.md#costs) para precos e limites.

## Arquitetura

```
┌─────────────────────────────────────────────────────────────────┐
│                   Web UI (Cloud and Job Queue)                  │
├─────────────────────────────────────────────────────────────────┤
│ Cloud · Providers and spending │  Job Queue · Jobs and runtime  │
└─────────────────────────────────────────────────────────────────┘
                               │
                    ┌──────────┴──────────┐
                    │   Cloud API Routes  │
                    │   /api/cloud/*      │
                    └──────────┬──────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         │                     │                     │
┌────────▼────────┐   ┌────────▼────────┐   ┌────────▼────────┐
│    JobStore     │   │ Upload Service  │   │    Provider     │
│  (Persistence)  │   │ (Data Packaging)│   │   Clients       │
└─────────────────┘   └─────────────────┘   └─────────────────┘
                                                     │
                             ┌───────────────────────┤
                             │                       │
                   ┌─────────▼─────────┐   ┌─────────▼─────────┐
                   │     Replicate     │   │  SimpleTuner.io   │
                   │    Cog Client     │   │   (Coming Soon)   │
                   └───────────────────┘   └───────────────────┘
```

## Provedores suportados

| Provedor | Status | Recursos |
|----------|--------|----------|
| [Replicate](REPLICATE.md) | Suportado | Rastreamento de custo, logs ao vivo, webhooks |
| [Worker Orchestration](../server/WORKERS.md) | Suportado | Workers distribuidos auto-hospedados, qualquer GPU |
| SimpleTuner.io | Em breve | Servico gerenciado pela equipe SimpleTuner |

### Orquestracao de workers

Para treinamento distribuido auto-hospedado em multiplas maquinas, veja o [Guia de Orquestracao de Workers](../server/WORKERS.md). Workers podem rodar em:

- Servidores de GPU on-premise
- VMs na nuvem (qualquer provedor)
- Spot instances (RunPod, Vast.ai, Lambda Labs)

Workers registram-se no seu orquestrador SimpleTuner e recebem jobs automaticamente.

## Fluxo de dados

### Enviando um job

1. **Preparacao de config** - Seu config de treino e serializado
2. **Empacotamento de dados** - Datasets locais (com `type: "local"`) sao zipados
3. **Upload** - O zip e enviado para o hosting de arquivos do Replicate
4. **Envio** - Job e enviado ao provedor na nuvem
5. **Rastreamento** - O status do job e consultado e atualizado em tempo real

### Recebendo resultados

Resultados podem ser entregues via:

1. **HuggingFace Hub** - Envie o modelo treinado para sua conta HuggingFace
2. **Armazenamento S3 compativel** - Envie para qualquer endpoint S3 (AWS, MinIO, etc.)
3. **Download local** - O SimpleTuner inclui um endpoint S3 compativel embutido que recebe uploads localmente

## Privacidade de dados e consentimento

Quando voce envia um job na nuvem, o SimpleTuner pode fazer upload de:

- **Datasets de treinamento** - Imagens/arquivos de datasets com `type: "local"`
- **Configuracao** - Seus parametros de treino (learning rate, configuracoes do modelo, etc.)
- **Captions/metadata** - Quaisquer arquivos de texto associados aos seus datasets

Os dados sao enviados diretamente ao provedor da nuvem (ex.: hosting de arquivos do Replicate). Eles nao passam pelos servidores do SimpleTuner.

### Configuracoes de consentimento

Na aba Cloud, voce pode configurar o comportamento de upload de dados:

| Configuracao | Comportamento |
|---------|----------|
| **Always Ask** | Mostra um dialogo de confirmacao listando datasets antes de cada upload |
| **Always Allow** | Pula a confirmacao para workflows confiaveis |
| **Never Upload** | Desabilita treinamento na nuvem (apenas local) |

## Endpoint S3 local

O SimpleTuner inclui um endpoint S3 compativel embutido para receber modelos treinados:

```
PUT /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}  (list objects)
GET /api/cloud/storage  (list buckets)
```

Arquivos sao armazenados em `~/.simpletuner/cloud_outputs/` por padrao.

Voce pode configurar credenciais manualmente; se nao fizer, credenciais efemeras sao geradas automaticamente para cada job, que e o metodo recomendado.

Isso permite o modo "download only", onde voce:
1. Define uma URL de webhook apontando para sua instancia SimpleTuner local
2. O SimpleTuner auto-configura as configuracoes de publicacao S3
3. Modelos treinados sao enviados de volta para sua maquina

Em **Cloud → Replicate → Job updates**, abra **Cloudflare Tunnel** para conectar ou reutilizar o túnel do orquestrador. Clique em **Use tunnel for Replicate** para salvar a URL pública. Também é possível inserir uma origem HTTPS existente em **Public URL**. Clique em **Save URL** para aplicar um endereço digitado manualmente.

## Adicionando novos provedores

O sistema cloud foi projetado para extensibilidade. Para adicionar um novo provedor:

1. Crie uma nova classe client implementando `CloudTrainerService`:

```python
from .base import CloudTrainerService, CloudJobInfo, CloudJobStatus

class NewProviderClient(CloudTrainerService):
    @property
    def provider_name(self) -> str:
        return "new_provider"

    @property
    def supports_cost_tracking(self) -> bool:
        return True  # or False

    @property
    def supports_live_logs(self) -> bool:
        return True  # or False

    async def validate_credentials(self) -> Dict[str, Any]:
        # Validate API key and return user info
        ...

    async def list_jobs(self, limit: int = 50) -> List[CloudJobInfo]:
        # List recent jobs from the provider
        ...
```

## Arquivos e locais

O histórico de jobs, as entradas da fila e as configurações dos provedores ficam em `<state root>/cloud/jobs.db`. Consulte [Localização do banco de dados](OPERATIONS_TUTORIAL.md#database-location) para ver o caminho padrão de cada plataforma e as instruções de backup.

## Recuperação de jobs na nuvem

Antes de uma parada programada de um job em um worker gerenciado, [solicite um checkpoint durável](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint). Aguarde a confirmação do salvamento e confira se o worker substituto consegue ler o checkpoint completo. Defina `resume_from_checkpoint` com a URI e inicie o substituto com o mesmo modelo, a mesma configuração de datasets e a mesma topologia de treinamento. Se a execução já foi interrompida, use um checkpoint completo salvo antes da interrupção.

Os envios diretos à Replicate são jobs independentes. Se uma execução parar, envie um novo job com uma configuração compatível e um checkpoint completo acessível ao novo job. O failover e a restauração automática exigem orquestração adicional.
