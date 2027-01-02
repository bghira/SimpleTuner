# Métricas locais de treinamento

O SimpleTuner pode registrar métricas sem um serviço externo. Configure:

```json
{"report_to": "simpletuner"}
```

Use valores separados por virgula, como `report_to=simpletuner,wandb`, para ativar o tracker local junto com um externo. Ele funciona com todas as famílias de modelos e, em DDP, somente o processo principal grava os arquivos.

**Training Runs** também mostra o progresso informado pelos workers ativos, inclusive quando `report_to: none`. Selecione o job para ver gráficos de perda, taxa de aprendizado e rendimento. O servidor mantém as amostras recentes com resolução de cinco segundos quando disponíveis e espaça as amostras antigas à medida que o treinamento avança. As amostras salvas continuam disponíveis depois da reinicialização do servidor. Relatórios, mídias de validação e distribuições de timesteps continuam disponíveis na saída salva do ambiente.

## Mesclar ambientes

Em **Environment → Model**, marque dois ou mais ambientes salvos e clique em **Merge**. Aguarde a conclusão dos jobs na fila e em execução. Escolha o nome a manter. Se incluir `default`, esse nome será mantido. Para cada diferença, o valor inicial vem do ambiente modificado mais recentemente, inclusive **Not set**. Escolha outro valor ou use **Edit**. As configurações idênticas dispensam revisão.

**Merge** salva cópias das configurações originais em `environment-merges/` no diretório de estado da WebUI. Apenas o ambiente escolhido permanece na lista. Os dataloaders mantêm seus caminhos. O SimpleTuner combina os históricos locais no `output_dir` escolhido, copia as mídias de validação indexadas e recria o relatório. As execuções dos seus workers aparecem no ambiente escolhido e mantêm os IDs dos jobs.

Marque **Save each environment as a version** para ver a ordem de criação. Em **Version history**, cada ambiente original aparece com o nome e a data de criação, do mais recente ao mais antigo. Isso inclui o ambiente mantido antes de aplicar as configurações da mesclagem. Você pode comparar ou restaurar qualquer versão. Mantenha os backups locais em `environment-merges/` para acessar essas versões. Git e Git Mirror são opcionais. Os commits do Git existentes também aparecem no histórico.

Para reunir os checkpoints, selecione um `output_dir` salvo e marque **Move outputs and checkpoints here**. Caso contrário, os demais arquivos permanecem no local original. A movimentação exige diretórios locais separados sob a raiz de saída no mesmo sistema de arquivos. Nomes duplicados recebem um sufixo. As métricas e as mídias de validação originais permanecem no lugar.

## Arquivos de saída

- `training_metrics.jsonl`: escalares por etapa, somente anexados.
- `training_metrics.json`: manifesto atômico, status e nomes das métricas.
- `validation_media.jsonl`: índice de imagens, vídeos e áudios de validação.
- `timestep_distribution.jsonl`: amostras de passos de difusão agrupadas por etapa global quando `log_timestep_distribution` está ativo.
- `training_report.html`: relatório autônomo que abre sem servidor.

Ao retomar, novos registros são anexados. Arquive o HTML com o diretório de saída, pois os caminhos de mídia são relativos.

Quando um tracker não coleta telemetria do sistema nativamente, o SimpleTuner registra métricas numéricas de CPU, memória, disco, rede e GPU para esse tracker. O WandB é ignorado porque seu cliente já relata métricas do host.

## WebUI e API

Abra **Metrics** e **Training Runs** para selecionar escalares por etapa ou minutos, ver a distribuição de timesteps, revisar galerias de validação por etapa e abrir o relatório. Em **System**, use **Machine** para selecionar o orquestrador ou um worker que você possa visualizar. Workers atualizados enviam leituras da GPU e uso de CPU e RAM com seus heartbeats. O histórico das GPUs é separado por máquina. A página sinaliza leituras antigas e informa quando uma amostra ainda está pendente.

**Training timings** mostra a duração real da última etapa registrada, as taxas média e por janela de etapas, a taxa de amostras e o tempo restante estimado quando disponível. A duração das etapas, as taxas de etapas e o tempo restante estimado excluem o tempo gasto na geração de amostras de validação e no cálculo da perda de validação. Cada valor indica a etapa amostrada. Os jobs locais usam o tracker do SimpleTuner. Nos jobs multinó, os valores vêm do rank 0, não de cada GPU. O painel usa a telemetria existente e não ativa um perfilador.

Quando a validação gera amostras em dois passos de treinamento distintos, **Median validation interval** mostra a mediana do tempo decorrido entre rodadas de amostragem consecutivas. Cada passo conta uma só vez, independentemente do número de prompts ou resultados. O cálculo recomeça ao retomar o treinamento.

Em datasets remotos do Webshart com cache de shards de origem e uma versão compatível com as estatísticas de download, abra **Dataset runtime** abaixo dos tempos. O rank 0 mostra acertos, falhas e remoções do cache durante a sessão, tempo de preenchimento por motivo e downloads totais dos shards recentes. O motivo **carry over** vem do agendador de grupos por proporção da imagem. Uma falha de cache pode ser atendida com uma leitura parcial sem baixar o shard inteiro.

Para o Prometheus, ative **Workers** em **Metrics → System**. `/api/metrics/prometheus` exporta as amostras mais recentes de hardware visível e de treinamento ativo. As métricas usam `worker_id`, com `gpu_index` para dispositivos e `job_id` para treinamento. As métricas de horário indicam quando a última amostra chegou. Leituras de hardware antigas são omitidas.

```text
GET /api/metrics/training/runs
GET /api/metrics/training/jobs/{job_id}
GET /api/metrics/training/runs/{environment}?max_points=2000&metric=train_loss
GET /api/metrics/training/runs/{environment}/media/{path}
GET /api/metrics/training/runs/{environment}/report
```

Os endpoints de execuções locais resolvem apenas diretórios de ambientes configurados. Para reduzir o arquivo, use `validation_image_format=webp` e `validation_image_quality=90`; PNG continua sendo o padrão.

Para salvar em JPEG XL, defina `validation_image_format=jxl`. Instale o extra `simpletuner[jxl]` e abra a galeria ou o relatório em um navegador que decodifique `image/jxl`.
