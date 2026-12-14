# Agentes

O SimpleTuner Agents executa um assistente de programação no servidor do SimpleTuner. Use **Interact** para fazer perguntas, preparar configurações ou investigar um problema no chat. Use **Runs** para aplicar um modelo de prompt a um job de treinamento manualmente ou em resposta a um evento. O ID da conversa é diferente do ID de uma execução autônoma.

Em **Interact** ou no chat do terminal, você pode pedir ao agente que envie uma branch e abra um pull request. Use uma cópia local do repositório Git e autentique-se no Git e na CLI do GitHub (`gh`) com a conta que executa o SimpleTuner. O chat usa essas credenciais salvas e não herda as variáveis `GH_TOKEN` e `GITHUB_TOKEN` do servidor.

Em **Agents → Interact**, peça para provisionar e registrar um worker de GPU. Indique o script de provisionamento em um diretório de instruções configurado. O chat precisa de permissão para administrar workers. O agente transfere ao host um arquivo de registro válido por dez minutos. O worker o troca diretamente por sua credencial e o chat informa a conexão e as GPUs detectadas. [Registro pelo chat do agente](../experimental/server/WORKERS.pt-BR.md#chat-enrollment).

## Configurar a CLI { #setup }

Inicie `simpletuner server` se ainda não estiver em execução. Instale a CLI de programação no servidor e faça login com a conta que executa o SimpleTuner. Por exemplo, com o Codex instalado e autenticado:

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents interact --metadata
```

`config set` muda apenas as opções indicadas. Habilitar Agents não ativa os gatilhos dos modelos de prompt. Use `config set --model MODEL_ID` para selecionar um modelo ou deixe-o em branco para usar o padrão do backend, quando houver. O Ollama exige a seleção de um modelo e usa a CLI do Codex como ferramenta de programação. Liste os modelos Ollama do servidor com `simpletuner agents config models`.

O cliente usa `http://localhost:8001` por padrão. Para um servidor remoto, defina `SIMPLETUNER_HOST` e `SIMPLETUNER_PORT`. Para HTTPS, defina `SIMPLETUNER_SSL_ENABLED=true` e forneça uma chave de API de administrador em `SIMPLETUNER_API_KEY`. O backend roda no espaço de trabalho do servidor com suas próprias permissões de arquivos e shell. O agente só verá um caminho do cliente se o servidor também puder acessá-lo.

## Enviar um prompt { #prompt }

Use `--prompt` para um pedido curto e `--stdin` para um longo. `--json` grava um único resultado em stdout, com `reply`, `session_id` e `revision`. O progresso vai para stderr. Use `--env` para fornecer o contexto de um ambiente salvo **existente** e acrescente `--include-datasets` para compartilhar o resumo dos dados. Use `--template ID` na primeira interação para incluir um modelo de prompt como contexto.

```bash
simpletuner agents interact --env studio-portraits-sdxl \
  --prompt "Qual taxa de aprendizado foi salva e de onde veio esse valor?" --json

simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
simpletuner agents interact --session "$SESSION_ID" --env studio-portraits-sdxl \
  --prompt "Mostre como ficaria se esse valor mudasse para 0.0001, sem salvar."
```

Preencha `SESSION_ID` com o valor da primeira resposta ou de `--sessions`. Passe o mesmo `--env` nas interações que precisarem dos valores salvos. Use `--session "$SESSION_ID" --wait` para aguardar um evento pendente ou `--session "$SESSION_ID" --cancel-wait` para cancelar a espera sem interromper o treinamento.

## Criar um ambiente a partir de uma pasta de dados { #dataset-to-environment }

Este exemplo transforma uma pasta de imagens e legendas `.txt` correspondentes em um ambiente LoRA para SDXL. Substitua o caminho e o hardware pelos que o treinador pode acessar. Escolha um nome de ambiente ainda não usado. Não passe `--env` agora, pois o ambiente ainda não existe.

```bash
simpletuner agents interact --stdin <<'PROMPT'
Crie um ambiente salvo do SimpleTuner chamado studio-portraits-sdxl
para treinar um LoRA padrão de SDXL base em uma GPU CUDA de 24 GB.
O dataset está em /data/datasets/studio-portraits no servidor.

Inspecione as imagens, suas dimensões e os arquivos .txt correspondentes.
Use as legendas desses arquivos. Se faltarem legendas, pergunte antes
de mudar de estratégia. Consulte o guia de SDXL e a referência do
carregador de dados para conferir as opções aceitas nesta versão.

Salve config.json e multidatabackend.json completos em um novo subdiretório
do diretório de configuração ativo do servidor. Aponte data_backend_config
para o carregador com o dataset de imagens e os caches de VAE e de embeddings
de texto. Use valores conservadores para LoRA, lote, taxa de aprendizado,
checkpoints e validação, com um diretório de saída exclusivo para o ambiente.

Não altere o dataset, não sobrescreva ambientes nem inicie o treinamento.
Valide o que puder sem iniciar um job. Liste os arquivos salvos, os caminhos
de dados e saída, o que devo revisar e as verificações que ficaram pendentes.
Se não puder ler os dados ou escrever a configuração, explique o bloqueio
e entregue a proposta sem afirmar que os arquivos foram salvos.
PROMPT
```

Se o agente pedir informações, prossiga com o ID de sessão retornado ou abra a mesma conversa no terminal. Se só foi possível preparar um rascunho, revise e salve os arquivos no servidor. Com o ambiente salvo, confira se o SimpleTuner consegue carregá-lo sem enviar um job:

```bash
simpletuner jobs submit studio-portraits-sdxl --dry-run
```

Revise o modelo efetivo, a estratégia de legendas, os caminhos de cache e saída e o destino de execução. O teste a seco verifica a configuração salva e mostra informações da fila. Ele não percorre o dataset nem comprova que o lote cabe na memória. Consulte o [guia de SDXL](../quickstart/SDXL.pt-BR.md) e a [referência do carregador de dados](../DATALOADER.pt-BR.md).

## Usar o chat no terminal { #terminal-chat }

Execute `simpletuner agents interact` em um terminal sem uma opção de mensagem para abrir a TUI. Comece com um ambiente salvo ou reabra uma conversa iniciada com um prompt avulso:

```bash
simpletuner agents interact --env studio-portraits-sdxl --include-datasets
simpletuner agents interact --session "$SESSION_ID"
```

- Digite a mensagem e pressione **Enter**. Use `/help` para ver os comandos, `/sessions` para listar conversas, `/open ID` para retomar uma delas e `/new` para iniciar outra.
- Use `/envs` para listar ambientes, `/env NAME` para selecionar um e `/datasets on` para incluir o contexto dos dados. `/switch` aceita a sugestão do agente somente no chat. A seleção da WebUI não muda.
- Use `/fill` para responder ao formulário campo a campo. Para campos de caminho de dados, use `/browse FIELD [PATH]` para listar caminhos autorizados e `/more` para ver outra página.
- Use `/reload` se outro cliente atualizou a conversa. Saia com `/quit` ou **Ctrl+C**.

## Executar um prompt reutilizável em um job { #autonomous-runs }

Um modelo de prompt guarda as instruções de uma execução autônoma. Este exemplo cria um modelo de diagnóstico manual. Preencha `TEMPLATE_ID`, `JOB_ID` e `RUN_ID` com os IDs fornecidos pelos comandos de listagem e início.

```bash
cat > diagnosis.txt <<'PROMPT'
Inspecione os logs de {job_id} no ambiente {config_name}.
Explique a primeira causa respaldada pelos logs e sugira uma verificação.
Não edite arquivos, não tente treinar novamente e não publique nada.
PROMPT

simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
simpletuner agents runs jobs --env studio-portraits-sdxl
simpletuner agents templates render "$TEMPLATE_ID" --env studio-portraits-sdxl --job "$JOB_ID"
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
simpletuner agents runs log "$RUN_ID"
```

`templates render` mostra o prompt resolvido sem iniciar uma execução. Atualizar só o prompt preserva os metadados. `templates triggers` configura eventos automáticos e limites. Para reconhecer uma falha específica, passe o `failure_version` exibido em `runs show` para `runs acknowledge "$RUN_ID" --version VERSION`.
Para criar ou atualizar um modelo de prompt, use texto UTF-8 ou JSON de `templates export`. Omita `--job` para visualizar sem o contexto de um job. A visualização funciona mesmo com Agents desabilitado e pode incluir caminhos do servidor.

## Usar Agents na WebUI { #webui }

Para configurar o agente e conversar, consulte [Agentes no tutorial da WebUI](TUTORIAL.pt-BR.md#notification-agents).

- **Imagens de validação.** Use um modelo que aceite imagens. Depois das quatro primeiras, peça a próxima página. Para consultar um checkpoint remoto, mantenha o worker principal conectado.
- **Espera por eventos.** Peça ao agente para aguardar um checkpoint ou uma validação de um job específico. Reabra o chat para ver o resultado. Cancelar a espera mantém o treinamento em andamento.
- **Histórico.** Abra **Runs → View log** para ver a saída da ferramenta. Abrir os detalhes de uma execução com falha marca a atualização como vista para todos os administradores. O histórico e o arquivo mostram até 10 execuções por página, da mais recente à mais antiga. **Clear history** remove as execuções concluídas e com falha do histórico atual e exclui permanentemente os logs de sessão e a saída salva dessas execuções.
- **Tempo de espera do chat.** Cada atualização da ferramenta reinicia o prazo de 90 segundos de inatividade.
- **Falhas não lidas.** Em **Runs**, selecione **Mark all read** para marcar todas as falhas pendentes como lidas para todos os administradores.
