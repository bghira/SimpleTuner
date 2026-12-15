# Integracao com Replicate

Replicate e uma plataforma de nuvem para rodar modelos de ML. O SimpleTuner usa o sistema de containers Cog da Replicate para rodar jobs de treinamento em GPUs na nuvem.

- **Modelo padrao:** `simpletuner/advanced-trainer-h100`
- **GPU padrao:** H100
- **Perfis selecionaveis:** `h100`, `h100-x2`, `h100-x4`, `h100-x8`, `l40s`, `l40s-x2`, `l40s-x4`, `l40s-x8`

## Inicio rapido

1. Crie uma [conta Replicate](https://replicate.com/signin) e obtenha um [token de API](https://replicate.com/account/api-tokens)
2. Defina a variavel de ambiente:
   ```bash
   export REPLICATE_API_TOKEN="r8_your_token_here"
   simpletuner server
   ```
3. Em **Cloud → Replicate**, clique no ícone de plugue para testar a conexão com a API. Conclua a configuração e defina o modelo e a quantidade padrão de GPUs em **Training defaults**.
4. Escolha **Run → Replicate**. Confirme o perfil de hardware salvo ou escolha outro para esta execução e selecione **Continue**.
5. Revise a estimativa de custo, os dados que serão enviados e o destino do modelo. Selecione **Submit Job** na última etapa do assistente ou **Submit** no modo Quick. O SimpleTuner valida a configuração de treinamento antes de enviar os dados. Corrija os erros antes de reenviar o job. Os avisos permitem prosseguir.

Para usar uma chave pessoal, salve-a com o provedor **Replicate** em **Cloud → Replicate → Account → My API Credentials**. Se houver uma única chave ativa, ela será usada automaticamente, qualquer que seja o nome. Se houver várias chaves do Replicate, dê o nome `api_token` à que quiser usar. Se não houver uma chave pessoal selecionada, o SimpleTuner ainda pode usar o token compartilhado do servidor.

## Fluxo de dados

| Tipo de dado | Destino | Retencao |
|-----------|-------------|-----------|
| Imagens de treinamento | Servidores de upload Replicate (GCP) | Deletado apos o job |
| Config de treinamento | API da Replicate | Armazenado com metadados do job |
| Token de API | Ambiente do servidor ou formulário **Save & Connect** | Tokens inseridos no formulário são salvos no arquivo de segredos do servidor |
| Modelo treinado | HuggingFace Hub, S3 ou local | Sob seu controle |
| Logs do job | Servidores da Replicate | 30 dias |

**Limite de upload:** A API de upload de arquivos da Replicate aceita arquivos de ate 100 MiB. O SimpleTuner bloqueia envios quando o arquivo compactado excede esse limite.

<details>
<summary>Detalhes do caminho de dados</summary>

1. **Upload:** Imagens locais → HTTPS POST → `api.replicate.com`
2. **Treinamento:** Replicate baixa dados para uma instancia GPU efemera
3. **Saida:** Modelo treinado → destino configurado por voce
4. **Limpeza:** Replicate deleta dados de treinamento apos a conclusao do job

Veja [Replicate Security Docs](https://replicate.com/docs/reference/security) para mais.

</details>

## Hardware e custos {#costs}

| Hardware | VRAM | Custo | Melhor para |
|----------|------|------|----------|
| H100 | 80GB | Veja os precos da Replicate | Modelos grandes, fine-tuning completo |
| L40S | 48GB | Veja os precos da Replicate | Treinamento LoRA menor |

**Don’t ask again** usa o padrão salvo nas próximas execuções e ainda abre a revisão do job. Para voltar a confirmar o hardware, ative **Confirm hardware on Run** em **Cloud → Replicate → Training defaults**.

Também é possível selecionar um perfil pela CLI.

```bash
simpletuner cloud jobs submit my-config --hardware-profile h100-x4
```

### Custos tipicos de treinamento

| Tipo de treinamento | Steps | Tempo | Custo |
|---------------|-------|------|------|
| LoRA (Flux) | 1000 | 30-60 min | $2-4 |
| LoRA (Flux) | 2000 | 1-2 horas | $4-8 |
| LoRA (SDXL) | 2000 | 45-90 min | $3-6 |
| Fine-tuning completo | 5000+ | 4-12 horas | $15-50 |

### Protecao de custos

A estimativa usa a quantidade de GPUs selecionada e a tarifa aplicável. Ao concluir, usa-se o tempo de previsão informado, se disponível. Consulte os [limites de gastos compartilhados](README.md#spending-limits) para configurar avisos, bloqueio e cancelamento opcional.

## Entrega de resultados

### Opcao 1: HuggingFace Hub (recomendado)

1. Defina a variavel de ambiente `HF_TOKEN`
2. Aba Publishing → habilite "Push to Hub"
3. Defina `hub_model_id` (ex.: `username/my-lora`)
   Um nome sem prefixo usa a conta do token de publicação. Um `namespace/name` explícito é mantido.

### Opcao 2: Download local via webhook

Em **Cloud → Replicate → Job updates**, abra **Cloudflare Tunnel** para conectar ou reutilizar o túnel do orquestrador. Clique em **Use tunnel for Replicate** para salvar a URL pública. Também é possível inserir uma origem HTTPS existente em **Public URL**. Clique em **Save URL** para aplicar um endereço digitado manualmente.

Modelos sao baixados para `~/.simpletuner/cloud_outputs/`

### Opcao 3: S3 externo

Configure a publicacao S3 na aba Publishing (AWS S3, MinIO, Backblaze B2, etc.).

## Configuracao de rede {#network}

### Endpoints de API {#api-endpoints}

O SimpleTuner se conecta a estes endpoints da Replicate:

| Destino | Proposito | Obrigatorio |
|-------------|---------|----------|
| `api.replicate.com` | Chamadas de API (envio de job, status) | Sim |
| `*.replicate.delivery` | Upload/download de arquivos | Sim |
| `www.replicatestatus.com` | API de pagina de status | Nao (degrada graciosamente) |
| `api.replicate.com/v1/webhooks/default/secret` | Segredo de assinatura de webhook | Para atualizações de predição assinadas |

### IPs de origem de webhook {#webhook-ips}

O orquestrador verifica a assinatura de cada callback de predição. Se também restringir os endereços de origem, confirme os intervalos do seu ambiente antes de habilitar a lista de permissões. [Replicate](https://replicate.com/docs/topics/webhooks/verify-webhook)

### Regras de firewall {#firewall}

**Outbound (SimpleTuner → Replicate):**

| Destino | Porta | Proposito |
|-------------|------|---------|
| `api.replicate.com` | 443 | Chamadas de API |
| `*.replicate.delivery` | 443 | Upload/download de arquivos |
| `replicate.com` | 443 | Metadados de modelo |

## Deploy em producao

Em **Cloud → Replicate → Job updates**, abra **Cloudflare Tunnel** para conectar o orquestrador ou reutilizar o túnel ativo. Selecione **Use tunnel for Replicate** para salvar a URL pública. Se o Cloudflare Access proteger o domínio, permita requisições de máquina para `/api/webhooks/replicate/prediction` e `/api/webhooks/replicate/probe`. O orquestrador verifica a assinatura da Replicate nas atualizações. A sonda apenas testa a conectividade.

Endpoint de webhook: **`POST /api/webhooks/replicate/prediction`**

Defina sua URL publica (sem path) na aba Cloud. O SimpleTuner anexa o path do webhook automaticamente.

Se gerenciar um proxy reverso, encaminhe os dois caminhos de callback acima ao orquestrador. Mantenha os controles de acesso da WebUI e das demais rotas da API. Para receber modelos localmente, encaminhe também `PUT /api/cloud/storage/{bucket}/{key}` para que o trabalho possa enviá-los com seu token.

<details>
<summary>Configuracao nginx</summary>

```nginx
upstream simpletuner {
    server 127.0.0.1:8080;
}

server {
    listen 443 ssl http2;
    server_name training.yourcompany.com;

    ssl_certificate     /etc/ssl/certs/training.crt;
    ssl_certificate_key /etc/ssl/private/training.key;

    location ~ ^/api/webhooks/replicate/(prediction|probe)$ {
        proxy_pass http://simpletuner;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location / {
        allow 10.0.0.0/8;
        allow 172.16.0.0/12;
        allow 192.168.0.0/16;
        deny all;

        proxy_pass http://simpletuner;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

</details>

<details>
<summary>Configuracao Caddy</summary>

```caddyfile
training.yourcompany.com {
    @webhook path /api/webhooks/replicate/prediction /api/webhooks/replicate/probe
    handle @webhook {
        reverse_proxy localhost:8080
    }

    @internal remote_ip 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16
    handle @internal {
        reverse_proxy localhost:8080
    }

    respond "Forbidden" 403
}
```

</details>

<details>
<summary>Configuracao Traefik (Docker)</summary>

```yaml
services:
  simpletuner:
    image: simpletuner:latest
    labels:
      - "traefik.enable=true"
      - "traefik.http.services.simpletuner.loadbalancer.server.port=8080"
      - "traefik.http.routers.webhook.rule=Host(`training.yourcompany.com`) && (Path(`/api/webhooks/replicate/prediction`) || Path(`/api/webhooks/replicate/probe`))"
      - "traefik.http.routers.webhook.tls=true"
```

</details>

## Eventos de webhook {#webhook-events}

O SimpleTuner solicita `start` e `completed` para os callbacks de predição gerenciados. A entrega `completed` contém o estado final da predição: `succeeded`, `failed` ou `canceled`. [Replicate](https://replicate.com/docs/topics/webhooks/setup-webhook)

## Solucao de problemas {#troubleshooting}

**"REPLICATE_API_TOKEN not set"**
- Exporte a variavel: `export REPLICATE_API_TOKEN="r8_..."`
- Reinicie o SimpleTuner apos definir

**"Invalid token" ou validacao falha**
- Token deve comecar com `r8_`
- Gere um novo token no [dashboard da Replicate](https://replicate.com/account/api-tokens)
- Verifique espacos ou quebras de linha extras

**Job travado em "queued"**
- Replicate coloca jobs em fila quando GPUs estao ocupadas
- Verifique a [pagina de status da Replicate](https://replicate.statuspage.io/)

**Treinamento falha com OOM**
- Reduza batch size
- Ative gradient checkpointing
- Use LoRA em vez de fine-tuning completo

**Webhook nao recebe eventos**
- Verifique se o tunel esta rodando e acessivel
- Verifique se a URL do webhook inclui `https://`
- Teste manualmente: `curl -X POST https://your-url/api/webhooks/replicate/probe -d '{}'`

**Problemas de conexao atraves de proxy**
```bash
# Test proxy connectivity to Replicate
curl -x http://proxy:8080 https://api.replicate.com/v1/account

# Check environment
env | grep -i proxy
```

## Referencia de API {#api-reference}

| Endpoint | Descricao |
|----------|-------------|
| `GET /api/cloud/providers/replicate/versions` | Listar versoes do modelo |
| `GET /api/cloud/providers/replicate/validate` | Validar credenciais |
| `GET /api/cloud/providers/replicate/billing` | Obter saldo de creditos |
| `PUT /api/cloud/providers/replicate/token` | Salvar token de API |
| `DELETE /api/cloud/providers/replicate/token` | Deletar token de API |
| `POST /api/cloud/jobs/submit` | Enviar job de treinamento |
| `POST /api/webhooks/replicate/prediction` | Receiver de webhook |

## Links

- [Documentacao da Replicate](https://replicate.com/docs)
- [SimpleTuner na Replicate](https://replicate.com/simpletuner/advanced-trainer-h100)
- [Tokens de API da Replicate](https://replicate.com/account/api-tokens)
- [Pagina de status da Replicate](https://replicate.statuspage.io/)
