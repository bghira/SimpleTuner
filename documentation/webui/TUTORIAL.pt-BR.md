# Tutorial da WebUI do SimpleTuner

## Introducao

Este tutorial vai ajudar voce a começar com a interface web do SimpleTuner.

## Instalando requisitos

Para sistemas Ubuntu, comece instalando os pacotes necessarios:

```bash
apt -y install python3.13-venv python3.13-dev
apt -y install libopenmpi-dev openmpi-bin cuda-toolkit-12-8 libaio-dev # if you're using DeepSpeed
apt -y install ffmpeg # if training video models
```

## Criando um diretorio de workspace

Um workspace contem suas configuracoes, modelos de output, imagens de validacao e potencialmente seus datasets.

No Vast ou provedores similares, voce pode usar o diretorio `/workspace/simpletuner`:

```bash
mkdir -p /workspace/simpletuner
export SIMPLETUNER_WORKSPACE=/workspace/simpletuner
cd $SIMPLETUNER_WORKSPACE
```

Se voce quiser criar no seu home:
```bash
mkdir ~/simpletuner-workspace
export SIMPLETUNER_WORKSPACE=~/simpletuner-workspace
cd $SIMPLETUNER_WORKSPACE
```

## Instalando o SimpleTuner no workspace

Crie um virtualenv para instalar dependencias:

```bash
python3.13 -m venv .venv
. .venv/bin/activate
```

### Dependencias especificas CUDA

Usuarios NVIDIA devem usar o extra CUDA para instalar dependencias corretas:

```bash
pip install -e 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# CUDA 13 / Blackwell users (NVIDIA B-series GPUs):
# pip install -e 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# or, if you've cloned via git:
# pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
```

Ha outros extras para usuarios apple e rocm, veja as [instrucoes de instalacao](../INSTALL.md).

## Iniciando o servidor

Para iniciar o servidor com SSL na porta 8080:

```bash
# for DeepSpeed, we'll need CUDA_HOME pointing to the correct location
export CUDA_HOME=/usr/local/cuda-12.8
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LD_LIBRARY_PATH

simpletuner server --ssl --port 8080
```

Agora, visite https://localhost:8080 no seu navegador.

Voce pode precisar encaminhar a porta via SSH, por exemplo:

```bash
ssh -L 8080:localhost:8080 user@remote-server
```

> **Dica:** Se voce tiver um ambiente de configuracao existente (ex.: de uso anterior do CLI), pode iniciar o servidor com `--env` para iniciar o treinamento automaticamente quando o servidor ficar pronto:
>
> ```bash
> simpletuner server --ssl --port 8080 --env my-training-config
> ```
>
> Com `--env`, o treinamento começa assim que o servidor está pronto. Para iniciá-lo manualmente, selecione o ambiente na WebUI e clique em **Run**.

## Setup inicial: criando uma conta admin

O treinamento local pode usar o modo de usuário único. Para habilitar o acesso multiusuário ou um túnel gerenciado da Cloudflare, abra **Manage Users**, crie a primeira conta de administrador e entre com ela.

Informe seu email, username e uma senha segura. Essa conta tera privilegios administrativos completos.

### Gerenciando usuarios

Apos o setup, voce pode gerenciar usuarios na pagina **Manage Users** (acessivel pelo sidebar quando logado como admin):

- **Users tab**: Criar, editar e deletar contas. Atribuir niveis de permissao (viewer, researcher, lead, admin).
- **Levels tab**: Definir niveis de permissao customizados com controle fino.
- **Auth Providers tab**: Configurar autenticacao externa (OIDC, LDAP) para SSO.
- **Registration tab**: Controlar se novos usuarios podem se registrar (desabilitado por padrao).

### API keys para automacao

Usuarios podem gerar API keys para acesso via scripts no perfil ou painel admin. API keys usam o prefixo `st_` e podem ser usadas com o header `X-API-Key`:

```bash
curl -s http://localhost:8080/api/training/status \
  -H 'X-API-Key: st_your_key_here'
```

> **Nota:** Para deploys privados/internos, mantenha o registro publico desabilitado e crie contas manualmente pelo painel admin.

## Usando a WebUI

### Passos de onboarding

Assim que a pagina carregar, voce vera perguntas de onboarding para configurar seu ambiente.

Na etapa **Create Your First Environment**, você pode escolher **Set up with agent**. Se Agents estiver desativado, selecione uma ferramenta de programação instalada e habilite-a. Um chat flutuante abrirá com as opções do ambiente, e o agente perguntará o que falta para concluir a configuração.

#### Diretorio de configuracao

O valor especial de configuracao `configs_dir` aponta para uma pasta que contem todas as configuracoes do SimpleTuner, recomendadas para serem organizadas em subdiretorios - **a Web UI faz isso por voce**:

```
configs/
├── an-environment-named-something
│   ├── config.json
│   ├── lycoris_config.json
│   └── multidatabackend-DataBackend-Name.json
```

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/4be22081-f13d-4aed-a87c-2313ddefc8a4" />

##### Migrando do uso via linha de comando

Se voce ja usava o SimpleTuner sem WebUI, pode apontar para sua pasta config/ existente e todos os ambientes serao auto-descobertos.

#### Diretório de saída

Escolha onde o SimpleTuner salvará os resultados do treinamento, incluindo checkpoints e imagens de validação. Clique em **Save & Continue**.

[![Diretório de saída no assistente](screenshots/onboarding-output.png)](screenshots/onboarding-output.png)

#### Selecao e configuracao (multi-)GPU

Depois de configurar caminhos padrao, voce chegara a uma etapa onde multi-GPU pode ser configurado (na imagem, em um sistema NVIDIA)

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

Se voce tem varias GPUs e quer usar apenas a segunda, e aqui que voce faz isso.

Se usar várias GPUs, confira se o dataset comporta o [tamanho efetivo do lote](#multi-gpu-batch-size-considerations).

#### Criando seu primeiro ambiente de treinamento

Se nao houver configuracoes pre-existentes no seu `configs_dir`, voce sera solicitado a criar **seu primeiro ambiente de treinamento**.

Dê um nome ao ambiente e escolha a família e a variante do modelo. Para partir de uma configuração de exemplo, use **Bootstrap From Example**. Selecione **Create Environment** para salvar ou **Set up with agent** para continuar no chat.

[![Formulário do primeiro ambiente com opções de exemplo e agente](screenshots/onboarding-first-environment.png)](screenshots/onboarding-first-environment.png)

### Alternando entre ambientes de treinamento

Se voce tinha ambientes de configuracao pre-existentes, eles aparecerão nesse menu suspenso.

Caso contrario, a opcao que voce criou durante o onboarding ja estara selecionada e ativa.

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

Use **Manage Configs** para ir para a aba `Environment`, onde uma lista dos seus ambientes, dataloaders e outras configuracoes podem ser encontradas.

### Wizard de configuracao

Trabalhei bastante para fornecer um wizard de setup abrangente que ajuda a configurar alguns dos ajustes mais importantes em um bootstrap objetivo para comecar.

Em qualquer etapa, escolha **Send to agent** para continuar no chat flutuante com as opções já selecionadas. Se houver uma conversa ou um rascunho, você pode mantê-lo ou iniciar um novo chat para o assistente de configuração.

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

Abra **Wizard** na barra lateral. Em **Model Family**, escolha a arquitetura que deseja treinar. Se a família tiver várias variantes, escolha uma na etapa seguinte.

[![Famílias de modelos no assistente](screenshots/wizard-model-family.png)](screenshots/wizard-model-family.png)

#### Opcoes de modelo LoRA

Se voce quiser treinar uma LoRA, podera definir opcoes de quantizacao do modelo aqui.

Em geral, a menos que voce esteja treinando um modelo do tipo Stable Diffusion, int8-quanto e recomendado pois nao prejudica a qualidade e permite batch sizes maiores.

Alguns modelos pequenos como Cosmos2, Sana e PixArt realmente nao gostam de quantizacao.

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### Treinamento full-rank

Selecione **Full Model** e escolha **None**, **DeepSpeed** ou **FSDP2** em **Acceleration Strategy**. O assistente mostra os controles da opção escolhida. Para dividir o contexto de atenção entre GPUs, defina **Context Parallel Size** com um valor maior que 1.

[![Treinamento do modelo completo com FSDP2](screenshots/full-rank-strategy.png)](screenshots/full-rank-strategy.png)

#### Quanto tempo voce quer treinar?

Voce precisara decidir se quer medir tempo de treino em epocas ou steps. No fim e praticamente equivalente, embora algumas pessoas prefiram um ou outro.

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### Compartilhando seu modelo via Hugging Face Hub

Opcionalmente, voce pode publicar seus checkpoints finais *e* intermediarios no [Hugging Face Hub](https://hf.co), mas sera necessario ter uma conta — voce pode fazer login no hub via wizard ou na aba Publishing. De qualquer forma, voce sempre pode mudar de ideia e habilitar ou desabilitar.

Se voce optar por publicar seu modelo, lembre-se de selecionar `Private repo` se nao quiser que o modelo fique acessivel ao publico.

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

Para compactar o histórico de um modelo existente, abra **Publishing → Repository**, confira o ID completo e selecione **Super-squash history…**. Digite o ID completo para confirmar. O histórico da branch remota `main` é substituído imediatamente por um único commit e os arquivos atuais são mantidos. **Essa ação é irreversível.** Em instalações compartilhadas, apenas administradores podem executá-la.

#### Frequencia de checkpoints

Neste exemplo, um checkpoint é salvo a cada 100 passos e os cinco mais recentes são mantidos. Retome o treinamento a partir de um checkpoint salvo.

[![Intervalo de 100 passos e limite de cinco checkpoints](screenshots/checkpoint-frequency.png)](screenshots/checkpoint-frequency.png)

#### Validacoes do modelo

Ative as validações, escreva um prompt e escolha o intervalo entre amostras em passos de treinamento. Para usar vários prompts, adicione uma biblioteca em **Validations & Output** depois do assistente.

Para enviar imagens intermediárias a um webhook do tipo raw durante a validação, ative **Stream validation previews** e escolha o intervalo em passos de amostragem. Os modelos compatíveis incluem HDiT+, DeepFloyd IF, Flux, SDXL e SD3.

[![Prompt de validação e intervalo de prévia](screenshots/wizard-validation.png)](screenshots/wizard-validation.png)

Quando um checkpoint tiver amostras salvas, abra **Checkpoints**, selecione o passo e clique em uma miniatura na **Validation Gallery** para ver a imagem em tamanho real.

[![Galeria de validação com uma amostra de um lago alpino](screenshots/checkpoint-gallery.png)](screenshots/checkpoint-gallery.png)

Para scripts externos e ações ao salvar ou enviar um checkpoint, consulte as [opções e exemplos](../OPTIONS.pt-BR.md#-validation_external_script).

??? example "Como usar imagens de referência em uma biblioteca de prompts"

    Em modelos que aceitam imagens de referência, a biblioteca pode combinar prompts de texto e instruções de edição. Use `image_path` na entrada de edição para indicar um arquivo no worker. Caminhos relativos partem do diretório da biblioteca.

    ```json
    {"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
    ```

#### Logging de estatisticas de treinamento

Escolha **SimpleTuner (Local)** para salvar métricas e amostras de validação no diretório de saída. Abra **Metrics → Training Runs** para consultá-las. Também é possível escolher um serviço externo ou **None**.

[![Plataformas de registro com SimpleTuner (Local) selecionado](screenshots/wizard-logging.png)](screenshots/wizard-logging.png)

Nota: Nenhum dos seus dados pessoais, logs de treinamento, captions ou dados e **jamais** enviado aos desenvolvedores do projeto SimpleTuner. O controle dos seus dados esta em **suas** maos.

#### Configuracao de dataset

Escolha **Keep existing datasets** para manter a configuração atual ou **Create new dataset** para abrir o assistente de datasets.

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

##### Dataset Wizard

Se voce optou por criar um novo dataset, vera o wizard a seguir, que guia a adicao de um dataset local ou em nuvem.

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

Escolha o tipo de dataset e onde os dados estão armazenados. **Audio Dataset** aparece para modelos com suporte a áudio. Para imagens divididas em arquivos TAR ou Parquet, escolha **webshart dataset**.

[![Tipos de dataset e opções de armazenamento, incluindo webshart](screenshots/dataset-type.png)](screenshots/dataset-type.png)

Nas configurações de armazenamento do dataset, administradores autenticados podem usar **Browse Cloudflare R2 buckets** para selecionar um bucket da jurisdição desejada.

Para dados locais, abra **Browse directories**. Use **Use Current** para a pasta aberta ou clique em uma subpasta e confirme com **Select: nome da pasta**. Aqui também estão disponíveis **New Folder** e **Upload**.

[![Seletor de diretórios locais com a pasta portraits selecionada](screenshots/dataset-directory.png)](screenshots/dataset-directory.png)

Depois disso, voce sera guiado por configuracoes de resolucao e recorte.

Ao chegar na etapa de configurar captions, **considere cuidadosamente** qual opcao e correta.

Se voce quer usar apenas uma palavra de gatilho, essa sera a opcao **Instance Prompt**.

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### Opcional: enviar dataset pelo navegador

Se suas imagens e captions ainda nao estao na maquina, o wizard de dataset agora inclui um botao **Upload** ao lado de **Browse directories**. Voce pode:

- Criar uma nova subpasta sob seu diretorio de datasets configurado e enviar arquivos individuais ou um ZIP (imagens + metadados .txt/.jsonl/.csv sao aceitos).
- Deixar o SimpleTuner extrair o ZIP nessa pasta (dimensionado para backends locais; arquivos muito grandes sao rejeitados).
- Selecionar a pasta recem enviada no navegador e continuar o wizard sem sair da UI.

##### Editar a configuração de dados de um worker

Em **Dataset**, o nome do worker identifica a configuração somente leitura. Clique em **Pull locally** para copiá-la para o servidor.

[![Configuração somente leitura de studio-gpu com o botão Pull locally](screenshots/worker-dataset-pull.png)](screenshots/worker-dataset-pull.png)

Selecione **Enable local copy**, edite os datasets e salve. As alterações valem a partir do próximo treinamento. A varredura usa as credenciais de armazenamento do servidor e o treinamento remoto usa as do worker.

[![Cópia local disponível com o botão Enable local copy](screenshots/worker-dataset-enable.png)](screenshots/worker-dataset-enable.png)

#### Learning rate, batch size e otimizador

Escolha um preset para definir juntos o otimizador, a taxa de aprendizado, o tamanho do lote e a acumulação de gradientes. Use **Manual configuration** para ajustar cada valor.

[![Presets com taxa de aprendizado, tamanho do lote e acumulação de gradientes](screenshots/optimizer-presets.png)](screenshots/optimizer-presets.png)

##### Consideracoes de batch size multi-GPU { #multi-gpu-batch-size-considerations }

Ao treinar com multiplas GPUs, saiba que seu dataset deve acomodar o **batch size efetivo**:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

Se o seu dataset for menor do que esse valor, o SimpleTuner retornara um erro com orientacao especifica. Voce pode:

- Reduzir o batch size
- Aumentar `repeats` na configuracao do dataset
- Habilitar **Allow Dataset Oversubscription** nas configuracoes avancadas para ajustar repeats automaticamente

Veja [DATALOADER.md](../DATALOADER.md#multi-gpu-training-and-dataset-sizing) para mais detalhes sobre dimensionamento de dataset.

#### Presets de otimizacao de memoria

Abra **Model** e selecione **Full Form**. Em **Memory Optimisation**, escolha **Load Presets**.

[![Botão Load Presets nas configurações de memória da aba Model](screenshots/model-memory-section.png)](screenshots/model-memory-section.png)

Escolha um preset para o modelo, clique em **Apply to Form** e salve o ambiente com **Save**.

[![Preset Balanced de troca de blocos pronto para aplicar](screenshots/memory-presets.png)](screenshots/memory-presets.png)

#### Revisar e salvar

Confira o resumo. Use **Edit** para rever uma escolha e **Finish** para aplicar as configurações ao ambiente ativo.

[![Resumo do assistente com os controles Edit e Finish](screenshots/wizard-review.png)](screenshots/wizard-review.png)

Abra **Environment → Configurations** para gerenciar as configurações salvas. Filtre a lista por **Model**, **Dataloader**, **Webhook** ou **LyCORIS**. O selo **Active** identifica o ambiente que você está editando.

[![Configurações salvas com monet-512 marcado como Active](screenshots/training-environments.png)](screenshots/training-environments.png)

Em **Basic → Easy Mode**, revise **Dataset and checkpoints**. Para preencher as opções em branco com os valores do ambiente Default, mude para **Full Form**, expanda **Advanced** em **Project Settings** e ative **Use environment defaults**.

[![Opções de dados e checkpoints no Easy Mode com o botão Full Form no topo](screenshots/basic-easy-mode.png)](screenshots/basic-easy-mode.png)

### Monitorar um treinamento

Expanda **Training Events** no rodapé. Quando os logs dos workers aparecerem, selecione um nome em **Worker** para acompanhar aquela máquina. A seta no cabeçalho de **Training Progress** recolhe o cartão de progresso.

No canto inferior direito de cada cartão de **Training Progress**, **ETA** indica o tempo estimado para concluir os passos de treinamento, sem contar a validação. Aparece ao lado de **Updated** quando o treinador envia a primeira estimativa.

Durante a validação, **Training step** indica qual passo do treinamento está sendo validado. **Validation step** e a barra de progresso mostram o andamento da geração de amostras.

A notificação de validação mostra os prompts concluídos, o total e a porcentagem geral. Cada prompt conta uma vez por execução do adaptador, após a conclusão de todas as resoluções. A estimativa de tempo restante usa a duração dos últimos cinco prompts completos, inclusive os de rodadas anteriores da mesma sessão. A contagem regressiva começa quando o primeiro prompt termina e continua quando as etapas de amostragem recomeçam em outra resolução.

[![Eventos de validação filtrados pelo worker studio-gpu](screenshots/training-events-worker.png)](screenshots/training-events-worker.png)

Abra uma imagem de validação já gerada em **Training Events**. Use as setas para percorrer os resultados desse passo de treinamento. Arraste o controle **Step** para comparar os passos da mesma execução e do mesmo worker que ainda aparecem no painel. O visualizador mantém o mesmo prompt e número de saída quando disponíveis. Novos passos aparecem sem alterar a imagem que você está vendo.

Para mudar o tamanho do histórico, abra **Settings → Configuration → Training progress** e ajuste **Validation steps to keep**. Por padrão, o servidor mantém os últimos 32 passos entre todos os jobs. Vários prompts do mesmo job, worker e passo contam como um único passo. O servidor guarda no máximo 500 eventos de saída, então as execuções com muitos prompts podem mostrar menos passos.

Ao salvar um limite menor, as amostras mais antigas desaparecem imediatamente dos controles deslizantes abertos. Se o passo atual expirar, o visualizador muda para outro passo disponível da mesma execução ou se fecha. Reiniciar o servidor limpa esse histórico em memória. Os arquivos salvos em disco continuam disponíveis.

Para ver as imagens salvas, abra a [galeria de validação](#validacoes-do-modelo) do checkpoint. No terminal, `simpletuner monitor JOB_ID` mostra os logs, as validações e a configuração de dados do trabalho.

### Desligar o servidor

Clique em **Shutdown** para conferir quais trabalhos serão interrompidos. **Stop local jobs** vem marcado. Desmarque-o para manter os treinadores locais em execução e reconectá-los após reiniciar o servidor. Se quiser parar também o treinamento remoto, marque **Stop worker jobs** antes de confirmar.

## Agentes { #notification-agents }

- **Conecte uma ferramenta de programação.** Como administrador, abra **Administration → Agents → Configuration** e selecione **Set up an agent**. Escolha uma ferramenta instalada no servidor. Se ela exigir login, use a conta que executa o SimpleTuner. Depois, selecione **Continue → Enable agents**.

![Assistente de configuração com o Codex selecionado e o botão Continue disponível](screenshots/agents-setup.png)

- **Pergunte sobre o treinamento.** Abra **Interact** e pergunte “O que está em treinamento agora?” ou “Revise as últimas imagens de validação”. Deixe **Provide extra info to agent** ativado para compartilhar o contexto do ambiente selecionado. O botão com o robô abre o chat em outras páginas.

![Chat do Interact com uma pergunta sobre o treinamento atual pronta para enviar](screenshots/agents-interact.png)

- **Automatize uma tarefa.** Em **Templates**, revise ou crie instruções. As execuções automáticas vêm desativadas. Antes de ativar o modelo de reparo incluído, revise as instruções: ele pode alterar arquivos e abrir um pull request.
- **Confira o resultado.** Abra **Runs → View log** para ver o que a ferramenta fez naquele job.

Para conversar e gerenciar modelos de instruções pelo terminal, consulte o [guia de agentes](AGENTS_GUIDE.pt-BR.md).

## Métricas locais de treinamento

Abra **Metrics → Training Runs** e selecione o treinamento na lista. Neste exemplo, o gráfico mostra como `train_loss` variou ao longo de 100 passos.

Quando um worker retoma o treinamento a partir do checkpoint de um trabalho anterior, a lista mostra uma única execução com o número de trabalhos. O gráfico mantém as amostras originais até o checkpoint e usa as do trabalho retomado a partir daí. Um treinamento iniciado do zero aparece em uma execução separada.

[![Treinamento Alpine lake LoRA selecionado com a perda por passo global](screenshots/metrics-training-run.png)](screenshots/metrics-training-run.png)

Consulte [Métricas locais de treinamento](LOCAL_METRICS.pt-BR.md) para saber mais sobre relatórios offline e a API de métricas.
