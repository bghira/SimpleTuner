# Cloud Training Tutorial

This guide walks through running SimpleTuner training jobs on cloud GPU infrastructure. It covers both the Web UI and REST API workflows.

## Prerequisites

- SimpleTuner installed and server running (see the [local API tutorial](../../api/TUTORIAL.md#start-the-server))
- Datasets staged locally with captions (same [dataset requirements](../../api/TUTORIAL.md#optional-upload-datasets-over-the-api-local-backends) as local training)
- A cloud provider account (see [Supported Providers](#provider-setup))
- For API usage: a shell with `curl` and `jq`

## Provider Setup {#provider-setup}

Cloud training requires credentials for your chosen provider. Follow the setup guide for your provider:

| Provider | Setup Guide |
|----------|-------------|
| Replicate | [REPLICATE.md](REPLICATE.md#quick-start) |

After completing provider setup, return here to submit jobs.

## Quick Start

With your provider configured:

1. Open `http://localhost:8001` and go to the **Cloud** tab
2. Open **Replicate → Account** to check the API key.
3. Configure the job in **Model**, **Training** and **Dataset**.
4. Choose **Run → Replicate**. Confirm the saved hardware profile or pick a different profile for this run, then select **Continue**.
5. Review the estimated cost, dataset uploads and delivery settings. Choose **Submit Job** on the last wizard step or **Submit** in Quick mode.

**Upload limit (Replicate):** Packaged archives must be 100 MiB or smaller. Larger uploads are blocked before submission.

## Receiving Trained Models

After training completes, your model needs a destination. Configure one of these before your first job.

### Option 1: HuggingFace Hub (Recommended)

Push directly to your HuggingFace account:

1. Get a [HuggingFace token](https://huggingface.co/settings/tokens) with write access
2. Set the environment variable:
   ```bash
   export HF_TOKEN="hf_your_token_here"
   ```
3. In the **Publishing** tab, enable "Push to Hub" and set your repo name

### Option 2: Local Download via Webhook

Have models upload back to your machine. Requires exposing your server to the internet.

In **Cloud → Replicate → Job updates**, open **Cloudflare Tunnel** to connect or reuse the orchestrator’s tunnel. Click **Use tunnel for Replicate** to save its public URL. You can also enter an existing HTTPS origin in **Public URL**. Choose **Save URL** to apply a manually entered address.

Models land in `~/.simpletuner/cloud_outputs/`

### Option 3: External S3

Upload to any S3-compatible endpoint (AWS S3, MinIO, Backblaze B2, Cloudflare R2):

1. In the **Publishing** tab (or **Cloud → Cloudflare → Storage (R2)** for managed Cloudflare R2 buckets and lifecycle retention), configure S3 settings
2. Provide endpoint, bucket, access key, secret key

For remote GPU workers without exposing your orchestrator via a tunnel, see [Cloudflare Workers Relay & R2](CLOUDFLARE.md).

## Web UI Workflow

### Submitting Jobs

1. Configure the job in **Model**, **Training** and **Dataset**.
2. Choose **Run → Replicate**. Confirm the saved hardware profile or pick a different profile for this run, then select **Continue**.
3. You can also set a run name for tracking during review.
4. Review the estimated cost, dataset uploads and delivery settings. Choose **Submit Job** on the last wizard step or **Submit** in Quick mode.

**Don’t ask again** uses your saved default for future runs and still opens job review. To restore the prompt, turn on **Confirm hardware on Run** in **Cloud → Replicate → Training defaults**.

For Vast.ai, [register a Vast.ai GPU worker](README.md), then select it under **GPU workers** in **Run** and choose **Review worker launch**.

### Monitoring Jobs

Open **Job Queue** to monitor cloud and local jobs together.

- **Status indicator**: Queued → Running → Completed/Failed
- **Live progress**: Training step, loss values (when available)
- **Cost tracking**: Estimated cost based on GPU time

Click a job to see details:
- Job configuration snapshot
- Real-time logs (click **View Logs**)
- Actions: Cancel, Delete (after completion)

### Replicate dashboard

Choose the GPU model and count in **Training defaults**. The hourly price covers all selected GPUs. The browser remembers the selection for future runs.

Check the active configuration and training datasets. Open **Model delivery** to review the destination or **Job updates** to set a public webhook URL.

The footer shows spending for the selected period. **Manage limit** controls a separate shared budget. **Account** contains credentials and the guide. **Billing** opens Replicate in a new tab.

## API Workflow

### Submit a Job

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config_name_to_load": "my-training-config",
    "tracker_run_name": "api-test-run"
  }' | jq
```

Replace `PROVIDER` with your provider name (e.g., `replicate`).

Or submit with inline config:

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config": {
      "--model_family": "flux",
      "--model_type": "lora",
      "--pretrained_model_name_or_path": "black-forest-labs/FLUX.1-dev",
      "--output_dir": "/outputs/flux-lora",
      "--max_train_steps": 1000,
      "--lora_rank": 16
    },
    "dataloader_config": [
      {
        "id": "training-images",
        "type": "local",
        "dataset_type": "image",
        "instance_data_dir": "/data/datasets/my-dataset",
        "caption_strategy": "textfile",
        "resolution": 1024
      }
    ]
  }' | jq
```

### Monitor Job Status

```bash
# Get job details
curl -s http://localhost:8001/api/cloud/jobs/JOB_ID | jq

# List all jobs
curl -s 'http://localhost:8001/api/cloud/jobs?limit=10' | jq

# Sync status of active jobs from provider
curl -s 'http://localhost:8001/api/cloud/jobs?sync_active=true' | jq
```

### Fetch Job Logs

```bash
curl -s http://localhost:8001/api/cloud/jobs/JOB_ID/logs | jq '.logs'
```

### Cancel a Running Job

```bash
curl -s -X POST http://localhost:8001/api/cloud/jobs/JOB_ID/cancel | jq
```

### Delete a Completed Job

```bash
curl -s -X DELETE http://localhost:8001/api/cloud/jobs/JOB_ID | jq
```

## CI/CD Integration

### Idempotent Job Submission

Prevent duplicate jobs with idempotency keys:

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config_name_to_load": "my-config",
    "idempotency_key": "ci-build-12345"
  }' | jq
```

If the same key is submitted again within 24 hours, you get back the existing job instead of creating a duplicate.

### GitHub Actions Example

```yaml
name: Cloud Training

on:
  push:
    branches: [main]
    paths:
      - 'training-configs/**'

jobs:
  train:
    runs-on: ubuntu-latest
    env:
      SIMPLETUNER_URL: ${{ secrets.SIMPLETUNER_URL }}
      SIMPLETUNER_API_KEY: ${{ secrets.SIMPLETUNER_API_KEY }}
    steps:
      - uses: actions/checkout@v4

      - name: Submit Training Job
        run: |
          RESPONSE=$(curl -fsS -H "X-API-Key: $SIMPLETUNER_API_KEY" -X POST "$SIMPLETUNER_URL/api/cloud/jobs/submit?provider=replicate" \
            -H 'Content-Type: application/json' \
            -d '{
              "config_name_to_load": "production-lora",
              "idempotency_key": "gh-${{ github.run_id }}",
              "tracker_run_name": "gh-run-${{ github.run_number }}"
            }')

          if [ "$(jq -r '.status' <<< "$RESPONSE")" = "pending_approval" ]; then
            echo "pending_approval"
            exit 1
          fi
          JOB_ID=$(jq -er 'select(.success) | .job_id' <<< "$RESPONSE")
          echo "Submitted job: $JOB_ID"
          echo "JOB_ID=$JOB_ID" >> $GITHUB_ENV

      - name: Wait for Completion
        run: |
          while true; do
            STATUS=$(curl -fsS -H "X-API-Key: $SIMPLETUNER_API_KEY" "$SIMPLETUNER_URL/api/cloud/jobs/$JOB_ID" | jq -er '.job.status')
            echo "Job status: $STATUS"

            case $STATUS in
              completed) exit 0 ;;
              failed|cancelled) exit 1 ;;
              *) sleep 60 ;;
            esac
          done
```

### API Key Authentication

For automated pipelines, create API keys instead of session authentication.

Open **API Keys** in the account menu to create a key. For the API example below, sign in first and save your session cookie to `cookies.txt` as shown in the [API tutorial](../../api/TUTORIAL.md).

**Via API:**

```bash
curl -s -X POST 'http://localhost:8001/api/auth/api-keys' \
  -H 'Content-Type: application/json' \
  -b cookies.txt \
  -d '{
    "name": "ci-pipeline",
    "expires_days": 90,
    "scoped_permissions": ["job.submit", "job.view.own"]
  }'
```

The full key is only returned once. Store it securely.

**Using an API key:**

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -d '{...}'
```

**Scoped permissions:**

| Permission | Description |
|------------|-------------|
| `job.submit` | Submit new jobs |
| `job.view.own` | View own jobs |
| `job.cancel.own` | Cancel own jobs |
| `job.view.all` | View all jobs (admin) |

## Troubleshooting

For provider-specific issues (credentials, queuing, hardware), see your provider's documentation:

- [Replicate Troubleshooting](REPLICATE.md#troubleshooting)

### General Issues

**Data Upload Fails**
- Verify dataset paths exist and are readable
- Check available disk space for zip packaging
- Look for errors in the browser console or API response

**Webhook Not Receiving Events**
- Ensure your local instance is publicly accessible (tunnel running)
- Verify the webhook URL is correct (including https://)
- Check SimpleTuner's terminal output for webhook handling errors

## API Reference

### Provider-Agnostic Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/cloud/jobs` | GET | List jobs with optional filters |
| `/api/cloud/jobs/submit` | POST | Submit a new training job |
| `/api/cloud/jobs/sync` | POST | Sync jobs from provider |
| `/api/cloud/jobs/{id}` | GET | Get job details |
| `/api/cloud/jobs/{id}/logs` | GET | Fetch job logs |
| `/api/cloud/jobs/{id}/cancel` | POST | Cancel a running job |
| `/api/cloud/jobs/{id}` | DELETE | Delete a completed job |
| `/api/cloud/metrics` | GET | Get job and cost metrics |
| `/api/cloud/cost-limit/status?provider=replicate` / `/api/cloud/cost-limit/status?provider=vast` | GET | Get current cost limit status |
| `/api/cloud/providers/{provider}/config` | PUT | Update provider settings |
| `/api/cloud/storage/{bucket}/{key}` | PUT | S3-compatible upload endpoint |

For provider-specific endpoints, see:
- [Replicate API Reference](REPLICATE.md#api-reference)

For full schema details, see the OpenAPI docs at `http://localhost:8001/docs`.

## See Also

- [README.md](README.md) – Architecture overview and provider status
- [REPLICATE.md](REPLICATE.md) – Replicate provider setup and details
- [ENTERPRISE.md](../server/ENTERPRISE.md) – SSO, approvals, and governance
- [End-to-end cloud operations tutorial](OPERATIONS_TUTORIAL.md) – Production deployment and monitoring
- [End-to-end local API Tutorial](../../api/TUTORIAL.md) – Complete local training via API
- [Dataloader Configuration](../../DATALOADER.md) – Dataset setup reference
