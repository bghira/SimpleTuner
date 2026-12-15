# Orquestracao de workers

A orquestracao de workers do SimpleTuner permite distribuir jobs de treinamento entre varias maquinas com GPU. Workers se registram em um orquestrador central, recebem eventos de despacho em tempo real e reportam status de volta.

## Visao geral

A arquitetura orquestrador/worker permite:

- **Treinamento distribuido** - Rodar jobs em qualquer maquina com GPU, em qualquer lugar
- **Auto-descoberta** - Workers se auto-registram com capacidades de GPU
- **Despacho em tempo real** - Jobs despachados via SSE (Server-Sent Events)
- **Frota mista** - Combine workers efemeros em nuvem com maquinas on-prem persistentes
- **Tolerancia a falhas** - Jobs orfaos sao re-enfileirados automaticamente

## Tipos de worker

| Tipo | Ciclo de vida | Caso de uso |
|------|-----------|----------|
| **Efemero** | Desliga apos concluir o job | Instancias spot em nuvem (RunPod, Vast.ai) |
| **Persistente** | Permanece online entre jobs | GPUs on-prem, instancias reservadas |
| **Peer** | Vinculado a um job ativo | Monitorar outro nó de uma execução distribuída iniciada externamente |

## Inicio rapido

### 1. Inicie o orquestrador

Rode o servidor SimpleTuner na sua maquina central:

```bash
simpletuner server --host 0.0.0.0 --port 8001
```

Para producao, habilite SSL:

```bash
simpletuner server --host 0.0.0.0 --port 8001 --ssl
```

**Nome de host público opcional.** Crie uma conta de administrador em **Manage Users** e entre. Instale o `cloudflared` pelo Remote Access com Homebrew ou APT, ou siga o link de instalação manual. Em **GPU Workers → Remote access**, informe um token de provisionamento da Cloudflare e selecione **Find zones and check access**. Escolha a zona DNS, informe um nome de host disponível e conecte o túnel. Restrinja o token à conta e à zona de destino com as permissões Cloudflare Tunnel Edit e DNS Edit. O token do conector fica criptografado no cofre de credenciais. Salvar o token de provisionamento é opcional.

O link **Create a scoped token** também pré-seleciona permissões opcionais para listar buckets do R2, aplicativos do Access, certificados mTLS, assinaturas da conta e jobs do Logpush. A Cloudflare exige Logs Edit até para listar jobs do Logpush. Remova essa permissão ao criar o token se não precisar dessa verificação.

Depois de conectar, abra a WebUI no celular ou copie o comando de registro de um novo worker. A URL atende à WebUI e à API dos workers, incluindo o fluxo de eventos. O treinamento distribuído continua usando a rede entre os hosts de GPU. Desconectar encerra o conector local e mantém o túnel e o registro DNS.

Em **Check remote access**, **Check Access and routes** mostra a cobertura do Cloudflare Access para o login no navegador e o stream do worker. **Run connector diagnostics** verifica o túnel e a origem local.

### 2. Crie um token de worker

**Via Web UI:** GPU Workers → Add Worker → Create Worker

**Via API:**

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "gpu-worker-1",
    "worker_type": "persistent",
    "labels": {"location": "datacenter-a", "gpu_type": "a100"}
  }'
```

A resposta inclui o token (exibido apenas uma vez):

```json
{
  "worker_id": "w_abc123",
  "token": "wt_xxxxxxxxxxxx",
  "connection_command": "simpletuner worker --orchestrator-url https://orchestrator.example.com:8001 --worker-token wt_xxxxxxxxxxxx"
}
```

### Registro pelo chat do agente { #chat-enrollment }

Instale uma versão com registro por arquivo nos dois hosts. Transfira o ticket como arquivo privado (modo `0600`) para um diretório gravável no worker. Use um endereço HTTPS acessível do painel ou um túnel SSH para um endereço HTTP de loopback. Após o registro, mantenha o arquivo no worker e reinicie com o mesmo comando. Se o ticket expirar antes do uso, peça outro no chat.

```bash
simpletuner worker --orchestrator-url https://panel.example.com --worker-token-file ./worker.credential
```

### 3. Inicie o worker

Na maquina com GPU:

```bash
simpletuner worker \
  --orchestrator-url https://orchestrator.example.com:8001 \
  --worker-token wt_xxxxxxxxxxxx \
  --name gpu-worker-1 \
  --persistent
```

Ou via variaveis de ambiente:

```bash
export SIMPLETUNER_ORCHESTRATOR_URL=https://orchestrator.example.com:8001
export SIMPLETUNER_WORKER_TOKEN=wt_xxxxxxxxxxxx
export SIMPLETUNER_WORKER_NAME=gpu-worker-1
export SIMPLETUNER_WORKER_PERSISTENT=true

simpletuner worker
```

O worker vai:

1. Conectar ao orquestrador
2. Reportar capacidades de GPU (auto-detectadas)
3. Entrar no loop de despacho de jobs
4. Enviar heartbeats a cada 30 segundos

### 4. Envie jobs para workers

No treinador, selecione o ambiente e clique em **Run**. Para alterar os hosts salvos apenas nesta execução, escolha **Change workers for this run**, selecione os hosts em ordem de rank e clique em **Run on selected workers**.

**Via API:**

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-training-config",
    "target": "worker"
  }'
```

Opcoes de target:

| Target | Comportamento |
|--------|----------|
| `worker` | Despacha apenas para workers remotos |
| `local` | Roda nas GPUs do orquestrador |
| `auto` | Prefere worker se disponivel, fallback para local |

## Referencia de CLI

```
simpletuner worker [OPTIONS]

OPTIONS:
  --orchestrator-url URL   Orchestrator panel URL (or SIMPLETUNER_ORCHESTRATOR_URL)
  --worker-token TOKEN     Authentication token (or SIMPLETUNER_WORKER_TOKEN)
  --name NAME              Worker name (default: hostname)
  --persistent             Stay online between jobs (default: ephemeral)
  --max-lifetime DURATION  Salva um checkpoint e drena o worker após esse tempo (implica --persistent)
  -v, --verbose            Enable debug logging
```

### Modo efemero vs persistente

**Efemero (padrao):**
- Ao terminar o treinamento, o worker consulta a fila e desliga se não houver mais jobs aguardando por ele.
- Ideal para instancias spot em nuvem que cobram por minuto
- Orquestrador limpa workers efemeros offline apos 1 hora

**Persistente (`--persistent`):**
- Worker permanece online aguardando novos jobs
- Reconecta automaticamente se a conexao cair
- Use para GPUs on-prem ou instancias reservadas

### Reinícios programados de workers { #scheduled-worker-restarts }

Se um supervisor reinicia o host da GPU a cada seis horas, inicie o worker com `--max-lifetime 5.9h`. O tempo conta a partir do início do processo do worker, e não da última conexão. A opção implica `--persistent`. O SimpleTuner não reinicia o host.

Configure exatamente um destino externo compatível com S3 nas opções de publicação do job de treinamento. Ao atingir o limite, o worker para de aceitar novos jobs e solicita um checkpoint no fim da próxima etapa de treinamento. O treinamento pausa depois que o manifesto e os arquivos do checkpoint são enviados. Reserve tempo para o envio antes que o supervisor pare o worker. Quando o supervisor inicia um novo processo com a mesma credencial e seleção de GPUs, o mesmo job retoma do checkpoint com a configuração original dos datasets. Sem um checkpoint verificado, o job falha em vez de reiniciar do zero.

Use essa opção para jobs em um único worker, mesmo que usem várias GPUs no host. Ela não coordena reinícios de vários workers.

## Ciclo de vida do worker

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  CONNECTING │ ──▶ │    IDLE     │ ──▶ │    BUSY     │
└─────────────┘     └─────────────┘     └─────────────┘
                           │                   │
                           │                   │
                           ▼                   ▼
                    ┌─────────────┐     ┌─────────────┐
                    │  DRAINING   │     │   OFFLINE   │
                    └─────────────┘     └─────────────┘
```

| Status | Descricao |
|--------|-------------|
| `CONNECTING` | Worker estabelecendo conexao |
| `IDLE` | Pronto para receber jobs |
| `BUSY` | Rodando um job no momento |
| `DRAINING` | O orquestrador marcou o worker para drenagem |
| `OFFLINE` | Desconectado (timeout de heartbeat) |

## Monitoramento de health

O orquestrador monitora a saude dos workers:

- **Intervalo de heartbeat:** 30 segundos (worker → orquestrador)
- **Limite de timeout:** 120 segundos sem heartbeat em condições normais ou 20 minutos para um worker persistente executando um job
- **Loop de health check:** Roda a cada 60 segundos no orquestrador

### Tratamento de falhas

**Worker fica offline durante um job:**

O prazo para reconectar começa no último heartbeat ou, se ocorrer depois, quando o orquestrador sai da suspensão ou reinicia. O job continua atribuído durante esse prazo. Uma falha de treinamento reportada é tratada imediatamente. Se um worker individual ficar offline, seu job pode voltar à fila uma vez por padrão. Ao retornar, ele pode reassumir o job que ainda executa se estiver pendente e continuar atribuído a ele. Se um membro de um grupo multinó ficar offline durante o treinamento, o job falha e os demais workers recebem pedidos de cancelamento.

**Orquestrador reinicia:**

1. Workers reconectam automaticamente
2. Workers reportam quaisquer jobs em andamento
3. Orquestrador reconcilia o estado e retoma

## Matching de GPU

Workers reportam suas capacidades de GPU ao registrar:

```json
{
  "name": "gpu-worker-1",
  "gpu_info": {
    "count": 2,
    "name": "NVIDIA A100-SXM4-80GB",
    "vram_gb": 80,
    "accelerator": "cuda"
  }
}
```

Jobs podem especificar requisitos de GPU:

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-config",
    "target": "worker",
    "worker_labels": {"gpu_type": "a100*"}
  }'
```

O scheduler faz matching de jobs para workers com base em:

1. Requisitos de contagem de GPU
2. Matching de labels (suporte a glob)
3. Disponibilidade do worker (status IDLE)

## Iniciar um trabalho em vários workers

Para reutilizar um grupo, abra **Hardware** no ambiente. Feche a introdução se ela aparecer e use **Worker selection & multi-node setup**. Selecione os hosts, ordene-os com **Move up** e **Move down**, confira os caminhos dos dados e da saída compartilhada e clique em **Save**. **Run** usa o grupo salvo. **Change workers for this run** altera a seleção apenas para essa execução. O grupo aguarda se houver hosts ocupados. Reconecte ou substitua hosts indisponíveis. Cópias locais mantêm o grupo e exportações omitem os identificadores.

Filtre a lista por nome, ID, endereço, GPU, provedor, status ou destino de saída. Combine termos como `H200 busy` para refinar os resultados. Os workers ocultos mantêm a seleção e o rank. Para usar um worker sob demanda da Vast.ai individualmente, escolha **Run**. Para verificar se ele pode entrar em um grupo, conecte-o e clique em **Refresh**.

Por padrão, os workers usam seus próprios caminhos de dados. Para datasets locais pequenos, escolha **Local datasets → Copy from this server** em **Review worker launch**. Confira o tamanho por worker e escolha por quantas horas ou dias manter os arquivos após o treinamento. O padrão é um dia. Cada worker atribuído baixa as mídias e os arquivos `.txt` e `.caption` correspondentes. Os demais caminhos precisam estar acessíveis. **Test datasets** continua verificando os caminhos originais.

Use agentes atualizados em workers de sua propriedade e subpastas visíveis do diretório de datasets configurado no servidor. Varreduras incompletas e links simbólicos impedem a cópia. Mantenha a origem inalterada até que todos os workers terminem o download. A reutilização reinicia o prazo. As cópias em uso ficam protegidas. Agentes offline removem cópias expiradas ao se reconectar. Excluir uma instância pode apagar a cópia antes do prazo.

Para verificar os datasets antes do treinamento, selecione um ou mais workers em **Hardware → Worker selection & multi-node setup** e clique em **Test datasets**. O teste usa a configuração salva do ambiente e verifica cada host na ordem exibida. Salve as alterações dos datasets antes de testar. O botão **Datasets → Test connection** verifica o dataset a partir do orquestrador.

Também é possível executar `simpletuner workers test-datasets ENV WORKER_ID [WORKER_ID ...]`. Use `--format json` em scripts. Se algum host falhar ou estiver indisponível, o comando retorna um código diferente de zero. O worker usa a cópia gerenciada da configuração do dataset quando disponível e lê sua própria configuração nos demais casos. O teste verifica o acesso à origem e as permissões do cache local, incluindo a pasta pai existente mais próxima caso o cache ainda não exista. Testes de somente leitura podem deixar a escrita em caches remotos sem verificação. O teste não inicia o treinamento nem cria diretórios de cache local.

As verificações usam os mesmos marcadores de caminho e diretórios de cache padrão do treinador. Em uma execução distribuída, cada worker verifica os caminhos de todos os seus ranks de GPU locais. Um grupo sem topologia de execução distribuída ainda pode verificar caminhos comuns. Caminhos que dependem de um rank distribuído aparecem como indisponíveis.

Com todos os workers livres, **Test group** executa uma redução coletiva NCCL nas GPUs selecionadas e exibe o resultado por host e rank. O teste usa o endereço e a porta indicados sem carregar um modelo.

Em **Run**, selecione os hosts na ordem dos ranks das máquinas. O primeiro recebe o rank 0. O trabalho aguarda até que todos estejam livres. Cada host usa a mesma quantidade de GPUs do host com menos GPUs no grupo. Training Progress lista os workers juntos em ordem de rank.

Por padrão, os workers devem ter o mesmo modelo de GPU. Para combinar modelos CUDA como H100 e H200, marque **Allow mixed GPU models**. Salve a opção em **Hardware** para o ambiente ou selecione-a em **Run** para uma única execução. Escolha um tamanho de lote por GPU que caiba na placa com menos memória e use **Test group** para verificar a conectividade NCCL.

Atualize o agente em cada host. Os hosts devem conseguir se comunicar e resolver o nome do host de rank 0. Antes de iniciar o agente, você pode definir `SIMPLETUNER_WORKER_ADDRESS` com um nome ou IP acessível. Libere o tráfego do backend distribuído e a porta `main_process_port` (padrão 29500) no rank 0. Os caminhos dos dados devem funcionar em todos os hosts. Com saída local por nó, o DDP reúne o checkpoint completo no rank 0. Copie-o para o `output_dir` de cada nó antes de retomar com a mesma topologia. Checkpoints fragmentados de FSDP e DeepSpeed exigem armazenamento compartilhado. [DDP / FSDP / DeepSpeed](../../DISTRIBUTED.pt-BR.md)

Em **GPU Workers**, abra **Configure Worker** no host que pretende usar como rank 0. Informe um nome de host ou endereço IP acessível aos outros workers. O orquestrador salva esse endereço para os próximos testes de grupo e execuções em vários nós. Limpe o campo para voltar a usar o endereço informado pelo agente.

Em **Training GPU IDs**, selecione os dispositivos na ordem em que o worker deve usá-los. Os IDs correspondem aos dispositivos CUDA visíveis para esse agente. Limpe a seleção para restaurar os padrões do worker. O grupo usa o mesmo número de processos em cada host, usando as primeiras GPUs atribuídas até a menor contagem disponível no grupo. Ao selecionar workers remotos em **Hardware**, edite as atribuições em **GPU Workers**.

Em **Configure Worker**, use **GPU circuit breaker** para controlar o disjuntor de software nas próximas inicializações desse worker. Por padrão, ele vem ativado e dispara após uma leitura de desaceleração de hardware. Aumente **Consecutive hardware slowdown polls** para exigir leituras consecutivas de `hw_slowdown` da mesma GPU a cada cinco segundos. Com o disjuntor ativado, o freio de potência, o limite de erros ECC e temperaturas próximas ao desligamento ainda podem dispará-lo na primeira leitura. Use um agente atualizado.

O botão **Remove worker** verifica quais ambientes salvos e jobs de treinamento ativos usam o worker. Se o worker não tiver atribuições, marque a caixa de confirmação. Se a caixa de diálogo listar um ambiente ou job, revise-o e digite **DELETE** em maiúsculas. Remover um worker pode interromper o treinamento. Atualize a seleção de workers nos ambientes listados antes de iniciá-los novamente.

A aba **Checkpoints** acompanha automaticamente o ambiente de treinamento ativo. Em uma execução remota, os cartões mostram os checkpoints do diretório de saída do worker líder (rank 0 em jobs com vários nós). A aba usa a execução ativa, quando disponível, ou a última execução iniciada naquele ambiente. O agente líder precisa estar conectado. A consulta continua disponível após o fim da execução remota enquanto o worker mantiver a configuração do job e o diretório de saída.

Os seletores de retomada do modo fácil e do formulário completo usam a mesma origem de checkpoints da aba **Checkpoints**. Antes de iniciar o treinamento, selecione um worker ou um diretório compartilhado que tenha acesso ao checkpoint. A seleção não copia os arquivos. Para consultar uma execução específica, passe o `job_id` dela junto com `environment` para `GET /api/checkpoints`. Para jobs locais e de worker, o inventário corresponde ao diretório de saída registrado, que pode ser compartilhado com outras execuções.

O orquestrador salva a configuração de dados do worker líder com os campos de credenciais e a autenticação das URLs removidos. Em **Job Queue**, selecione um job encerrado e abra **Dataset configuration** para consultar o snapshot mesmo com o worker desconectado. Em jobs antigos sem snapshot, a interface pode exibir a configuração enviada no lançamento, quando disponível. O editor de datasets usa a configuração local quando a execução termina ou quando você habilita uma cópia local.

O histórico de métricas mantém até 720 amostras da atribuição mais recente de cada job, preservando as mais recentes e reduzindo a quantidade de amostras antigas. O orquestrador salva a primeira amostra, grava atualizações no máximo a cada 30 segundos durante o treinamento e grava as amostras restantes quando o worker informa conclusão, falha ou cancelamento. Uma interrupção inesperada do servidor pode perder as últimas amostras pendentes. A aba de métricas lista até 100 execuções remotas com histórico. O histórico de um job fica disponível até o registro do job ser removido.


## Monitorar outro nó de um trabalho distribuído

Após a atribuição do trabalho, crie um token de par para cada nó adicional. Use o ID do trabalho exibido na fila do orquestrador. Execute o comando de conexão retornado nesse nó. Cada par aparece em Workers e envia suas próprias métricas de GPU. O worker original controla o trabalho e informa o progresso do treinamento. Remover um par encerra o monitoramento desse nó.

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{"name":"node-2","worker_type":"peer","job_id":"<job-id>"}'
```

## Labels

Labels fornecem selecao flexivel de workers:

**Atribuir labels na criacao do worker:**

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{
    "name": "worker-1",
    "labels": {
      "location": "us-west",
      "gpu_type": "a100",
      "team": "nlp"
    }
  }'
```

**Selecionar workers por label:**

```bash
# Match workers with team=nlp
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"team": "nlp"}}'

# Match workers with gpu_type starting with "a100"
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"gpu_type": "a100*"}}'
```

## Operacoes admin

### Listar workers

```bash
curl -s http://localhost:8001/api/admin/workers | jq
```

Resposta:

```json
{
  "workers": [
    {
      "worker_id": "w_abc123",
      "name": "gpu-worker-1",
      "status": "idle",
      "worker_type": "persistent",
      "gpu_info": {"count": 2, "name": "A100"},
      "labels": {"location": "datacenter-a"},
      "provider": null,
      "current_job_id": null,
      "created_at": "2024-01-15T10:00:00Z",
      "connected_at": "2024-01-15T10:01:00Z",
      "connected": true,
      "last_heartbeat": "2024-01-15T10:30:00Z"
    }
  ],
  "total": 1
}
```

### Drenar um worker

Solicite a drenagem deste worker.

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/drain
```

A drenagem permite que o trabalho atual termine e impede novas atribuições individuais ou em grupo. A pausa persiste após heartbeats, reconexões e reinicializações do orquestrador. Use **Resume scheduling** em GPU Workers ou os comandos abaixo. Ao retomar, o host pode receber trabalhos quando estiver conectado e ocioso.

```bash
simpletuner workers drain WORKER_ID
simpletuner workers resume WORKER_ID
```

Use os IDs do inventário. A ordem dos workers no comando define os ranks das máquinas. A seleção vale apenas para essa execução e preserva o grupo salvo no ambiente.

```bash
simpletuner workers list
simpletuner workers configure WORKER_A --address gpu-a.internal --gpu-ids 0 1
simpletuner workers test-group WORKER_A WORKER_B
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B --dry-run
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B
```

### Atualizar o código de um worker { #update-a-workers-source }

Em **GPU Workers**, checkouts limpos com árvores Git idênticas aparecem como **Up to date**, mesmo que os IDs dos commits sejam diferentes após um merge. **Needs update** indica que o worker informou um commit anterior com conteúdo diferente ou uma versão anterior, ou que a conexão não oferece suporte à galeria de checkpoints. Passe o cursor sobre o indicador para ver a comparação. **Different build** pode indicar um checkout mais recente ou divergente. Para workers offline, a página mostra o último relatório. Aguarde o término do job em andamento antes de atualizar a instalação e reiniciar o worker. O indicador é atualizado após a reconexão.

Em um worker persistente sob sua gestão, defina `SIMPLETUNER_WORKER_UPDATE_CHECKOUT` para apontar para um checkout Git exclusivo e sem alterações locais. A partir desse checkout, instale o SimpleTuner no ambiente Python do worker com `python -m pip install -e .` e inicie o worker no modo persistente. Ative este recurso apenas se confiar nos administradores de workers do orquestrador para escolher código do remoto `origin`.

Um administrador com a permissão `admin.workers` pode executar:

```bash
simpletuner workers update WORKER_ID --branch BRANCH --expected-revision FULL_SHA
simpletuner workers revision WORKER_ID
```

A solicitação impede que o worker ocioso receba novas tarefas, verifica o commit exato na ponta do branch em `origin`, muda para um novo branch local ou avança o branch local existente até esse commit sem mesclar históricos e substitui o processo com a mesma invocação do Python. Ela não instala dependências. São recusados checkouts com alterações locais, branches com commits exclusivamente locais ou em uso em outra árvore de trabalho e workers com tarefas atribuídas. O worker permanece indisponível para novas tarefas em caso de sucesso ou falha.

Antes de retomar o agendamento com `simpletuner workers resume WORKER_ID`, confirme que `revision` corresponde ao SHA esperado, que `connected` é verdadeiro e que `session_id` é diferente do valor retornado pelo comando de atualização. Mudar apenas o checkout não confirma que o novo processo esteja em execução.

### Rotacionar token

Regenerar o token de autenticacao de um worker:

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/token
```

O token antigo e invalidado imediatamente. Atualize o worker com o novo token.

### Deletar um worker

```bash
curl -s -X DELETE http://localhost:8001/api/admin/workers/w_abc123
```

Um worker com treinamento atribuído deve terminar primeiro, salvo exclusão forçada. Um peer de monitoramento pode ser removido durante o job.

## Seguranca

### Autenticacao por token

- Workers autenticam via header `X-Worker-Token`
- Tokens sao hashed com SHA-256 antes do armazenamento
- As respostas de criação e rotação retornam o token em texto simples para registrar o agente.
- Rotacione tokens periodicamente por seguranca

### Seguranca de rede

Para producao:

1. Use a flag `--ssl` ou termine TLS em um reverse proxy
2. Restrinja o registro de workers a redes confiaveis
3. Use regras de firewall para limitar acesso a endpoints `/api/workers/*`

### Audit logging

Todas as acoes de worker sao registradas:

- Tentativas de registro (sucesso/falha)
- Eventos de despacho de job
- Transicoes de status
- Rotacoes de token
- Operacoes admin

Veja [Audit Guide](AUDIT.md) para acesso aos logs.

## Solucao de problemas

### Worker nao conecta

**"Connection refused"**
- Verifique URL e porta do orquestrador
- Verifique regras de firewall permitem conexoes de entrada
- Garanta que o orquestrador esteja rodando com `--host 0.0.0.0`

**"Invalid token"**
- O token pode ter sido rotacionado — solicite um novo
- Verifique espacos em branco na string do token

**"SSL certificate verify failed"**
- No worker, aponte `SSL_CERT_FILE` para um conjunto de CAs que valide o certificado do orquestrador.

### Worker fica offline inesperadamente

**Heartbeats não recebidos**
- Verifique estabilidade de rede entre worker e orquestrador
- Procure exaustao de recursos (CPU/memoria) no worker

**Process crash**
- Verifique logs do worker para excecoes Python
- Verifique drivers de GPU (`nvidia-smi`)
- Garanta espaco em disco suficiente para treinamento

### Jobs nao sao despachados para workers

**Sem workers ociosos**
- Verifique status do worker no painel admin
- Garanta que workers estejam conectados e IDLE
- Verifique mismatch de labels entre job e workers

**Requisitos de GPU nao atendidos**
- O job exige mais GPUs do que qualquer worker tem
- Ajuste `--num_processes` no config de treinamento

## Referencia de API

### Endpoints de worker (Worker → Orquestrador)

| Endpoint | Metodo | Descricao |
|----------|--------|-------------|
| `/api/workers/register` | POST | Registrar e reportar capacidades |
| `/api/workers/stream` | GET | Stream SSE para despacho de jobs |
| `/api/workers/heartbeat` | POST | Keepalive periodico |
| `/api/workers/queue?worker_id={id}` | GET | Verificar se um worker efêmero deve permanecer conectado para receber jobs da fila |
| `/api/workers/job/{id}/status` | POST | Reportar progresso de job |
| `/api/workers/job/{id}/validation` | POST | Publicar resultados da validação |
| `/api/workers/job/{id}/datasets` | POST | Enviar a configuração de datasets do job |
| `/api/workers/job/{id}/dataset-copy` | GET | Baixar os arquivos de dados aprovados para uma atribuição ativa |

### Endpoints admin (requer permissao `admin.workers`)

| Endpoint | Metodo | Descricao |
|----------|--------|-------------|
| `/api/admin/workers` | GET | Listar todos os workers |
| `/api/admin/workers` | POST | Criar token de worker |
| `/api/admin/workers/{id}` | PATCH | Configurar `gpu_ids` ou `distributed_address_override` |
| `/api/admin/workers/{id}` | DELETE | Remover worker |
| `/api/admin/workers/{id}/drain` | POST | Drenar worker |
| `/api/admin/workers/{id}/resume` | POST | Retomar a atribuição de trabalhos ao worker |
| `/api/admin/workers/{id}/token` | POST | Rotacionar token |

## Veja tambem

- [Enterprise Guide](ENTERPRISE.md) - SSO, cotas, workflows de aprovacao
- [Job Queue](../../JOB_QUEUE.md) - Agendamento de fila e prioridades
- [Cloud Training](../cloud/README.md) - Integracao com provedores de nuvem
- [API Tutorial](../../api/TUTORIAL.md) - Treinamento local via API REST
