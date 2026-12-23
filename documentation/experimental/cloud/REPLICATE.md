# Replicate Integration

Replicate is a cloud platform for running ML models. SimpleTuner uses Replicate's Cog container system to run training jobs on cloud GPUs.

- **Default model:** `simpletuner/advanced-trainer-h100`
- **Default GPU:** H100
- **Selectable profiles:** `h100`, `h100-x2`, `h100-x4`, `h100-x8`, `l40s`, `l40s-x2`, `l40s-x4`, `l40s-x8`

## Quick Start

1. Create a [Replicate account](https://replicate.com/signin) and get an [API token](https://replicate.com/account/api-tokens)
2. Set the environment variable:
   ```bash
   export REPLICATE_API_TOKEN="r8_your_token_here"
   simpletuner server
   ```
3. In **Cloud → Replicate**, click the plug icon to test the API connection. Finish setup and choose a default GPU model and count under **Training defaults**.
4. Choose **Run → Replicate**. Confirm the saved hardware profile or pick a different profile for this run, then select **Continue**.
5. Review the estimated cost, dataset uploads and delivery settings. Choose **Submit Job** on the last wizard step or **Submit** in Quick mode. SimpleTuner validates the selected training configuration before uploading data. Fix errors before resubmitting. Warnings allow the job to proceed.

To use a personal key instead, save it under **Cloud → Replicate → Account → My API Credentials** with the **Replicate** provider. A single active key is picked up automatically, whatever its name. If you have several Replicate keys, name the one you want to use `api_token`. Without a selected personal key, SimpleTuner can still use the shared server token.

## Data Flow

| Data Type | Destination | Retention |
|-----------|-------------|-----------|
| Training images | Replicate upload servers (GCP) | Deleted after job |
| Training config | Replicate API | Stored with job metadata |
| API token | Server environment or the WebUI’s **Save & Connect** form | Tokens entered in the form are saved in the server’s secrets file |
| Trained model | HuggingFace Hub, S3, or local | Your control |
| Job logs | Replicate servers | 30 days |

**Upload limit:** Replicate's file upload API accepts archives up to 100 MiB. SimpleTuner blocks submissions when the packaged archive exceeds this limit.

<details>
<summary>Data path details</summary>

1. **Upload:** Local images → HTTPS POST → `api.replicate.com`
2. **Training:** Replicate downloads data to ephemeral GPU instance
3. **Output:** Trained model → Your configured destination
4. **Cleanup:** Replicate deletes training data after job completion

See [Replicate Security Docs](https://replicate.com/docs/reference/security) for more.

</details>

## Hardware & Costs {#costs}

| Hardware | VRAM | Cost | Best For |
|----------|------|------|----------|
| H100 | 80GB | See Replicate pricing | Large models, full fine-tuning |
| L40S | 48GB | See Replicate pricing | Smaller LoRA training |

**Don’t ask again** uses your saved default for future runs and still opens job review. To restore the prompt, turn on **Confirm hardware on Run** in **Cloud → Replicate → Training defaults**.

You can also select a profile from the CLI.

```bash
simpletuner cloud jobs submit my-config --hardware-profile h100-x4
```

### Typical Training Costs

| Training Type | Steps | Time | Cost |
|---------------|-------|------|------|
| LoRA (Flux) | 1000 | 30-60 min | $2-4 |
| LoRA (Flux) | 2000 | 1-2 hours | $4-8 |
| LoRA (SDXL) | 2000 | 45-90 min | $3-6 |
| Full fine-tune | 5000+ | 4-12 hours | $15-50 |

### Cost Protection

The estimate uses the selected GPU count and rate. Completed predictions use reported prediction time when available. See [shared spending limits](README.md#spending-limits) for warning, blocking and optional cancellation.

## Results Delivery

### Option 1: HuggingFace Hub (Recommended)

1. Set `HF_TOKEN` environment variable
2. Publishing tab → enable "Push to Hub"
3. Set `hub_model_id` (e.g., `username/my-lora`)
   A bare name uses the account for the publishing token. An explicit `namespace/name` is kept as specified.

### Option 2: Local Download via Webhook

In **Cloud → Replicate → Job updates**, open **Cloudflare Tunnel** to connect or reuse the orchestrator’s tunnel. Click **Use tunnel for Replicate** to save its public URL. You can also enter an existing HTTPS origin in **Public URL**. Choose **Save URL** to apply a manually entered address.

Models download to `~/.simpletuner/cloud_outputs/`

### Option 3: External S3

Configure S3 publishing in the Publishing tab (AWS S3, MinIO, Backblaze B2, etc.).

## Network Configuration {#network}

### API Endpoints {#api-endpoints}

SimpleTuner connects to these Replicate endpoints:

| Destination | Purpose | Required |
|-------------|---------|----------|
| `api.replicate.com` | API calls (job submission, status) | Yes |
| `*.replicate.delivery` | File uploads/downloads | Yes |
| `www.replicatestatus.com` | Status page API | No (degrades gracefully) |
| `api.replicate.com/v1/webhooks/default/secret` | Webhook signing secret | For signed prediction updates |

### Webhook Source IPs {#webhook-ips}

The orchestrator verifies the signature on every prediction callback. If you also restrict source addresses, confirm the ranges for your deployment before enabling the allowlist. [Replicate](https://replicate.com/docs/topics/webhooks/verify-webhook)

### Firewall Rules {#firewall}

**Outbound (SimpleTuner → Replicate):**

| Destination | Port | Purpose |
|-------------|------|---------|
| `api.replicate.com` | 443 | API calls |
| `*.replicate.delivery` | 443 | File uploads/downloads |
| `replicate.com` | 443 | Model metadata |

## Production Deployment

In **Cloud → Replicate → Job updates**, select **Cloudflare Tunnel** to connect the orchestrator or reuse its connected hostname. Select **Use tunnel for Replicate** to save the public origin. If Cloudflare Access protects the hostname, allow machine requests to `/api/webhooks/replicate/prediction` and `/api/webhooks/replicate/probe`. The orchestrator verifies Replicate’s signature on prediction updates. The probe only tests reachability.

Webhook endpoint: **`POST /api/webhooks/replicate/prediction`**

Set your public URL (without path) in the Cloud tab. SimpleTuner appends the webhook path automatically.

For a manually managed reverse proxy, forward the two callback paths above to your orchestrator. Keep the existing access controls on the WebUI and other API routes. When using local model delivery, also forward `PUT /api/cloud/storage/{bucket}/{key}` so the training job can upload with its job token.

<details>
<summary>nginx configuration</summary>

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
<summary>Caddy configuration</summary>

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
<summary>Traefik configuration (Docker)</summary>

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

## Webhook Events {#webhook-events}

SimpleTuner requests `start` and `completed` for managed prediction callbacks. A `completed` delivery contains the final prediction status, which can be `succeeded`, `failed` or `canceled`. [Replicate](https://replicate.com/docs/topics/webhooks/setup-webhook)

## Troubleshooting {#troubleshooting}

**"REPLICATE_API_TOKEN not set"**
- Export the variable: `export REPLICATE_API_TOKEN="r8_..."`
- Restart SimpleTuner after setting it

**"Invalid token" or validation fails**
- Token should start with `r8_`
- Generate a new token from [Replicate dashboard](https://replicate.com/account/api-tokens)
- Check for extra spaces or newlines

**Job stuck in "queued"**
- Replicate queues jobs when GPUs are busy
- Check [Replicate status page](https://replicate.statuspage.io/)

**Training fails with OOM**
- Reduce batch size
- Enable gradient checkpointing
- Use LoRA instead of full fine-tuning

**Webhook not receiving events**
- Verify tunnel is running and accessible
- Check webhook URL includes `https://`
- Test manually: `curl -X POST https://your-url/api/webhooks/replicate/probe -d '{}'`

**Connection issues through proxy**
```bash
# Test proxy connectivity to Replicate
curl -x http://proxy:8080 https://api.replicate.com/v1/account

# Check environment
env | grep -i proxy
```

## API Reference {#api-reference}

| Endpoint | Description |
|----------|-------------|
| `GET /api/cloud/providers/replicate/versions` | List model versions |
| `GET /api/cloud/providers/replicate/validate` | Validate credentials |
| `GET /api/cloud/providers/replicate/billing` | Get credit balance |
| `PUT /api/cloud/providers/replicate/token` | Save API token |
| `DELETE /api/cloud/providers/replicate/token` | Delete API token |
| `POST /api/cloud/jobs/submit` | Submit training job |
| `POST /api/webhooks/replicate/prediction` | Webhook receiver |

## Links

- [Replicate Documentation](https://replicate.com/docs)
- [SimpleTuner on Replicate](https://replicate.com/simpletuner/advanced-trainer-h100)
- [Replicate API Tokens](https://replicate.com/account/api-tokens)
- [Replicate Status Page](https://replicate.statuspage.io/)
