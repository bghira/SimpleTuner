# Cloud Training System

> **Status:** Experimental
>
> **Available in:** Web UI (Cloud tab)

SimpleTuner's cloud training system enables you to run training jobs on cloud GPU providers without setting up your own infrastructure. The system is designed to be pluggable, allowing multiple providers to be added over time.

## Overview

The cloud training system provides:

- **Unified job tracking** - Track both local and cloud training jobs in one place
- **Automatic data packaging** - Local datasets are packaged and uploaded automatically
- **Results delivery** - Trained models can be sent to HuggingFace, S3, or downloaded locally
- **Cost tracking** - Monitor spending and job costs per provider with spending limits
- **Config snapshots** - Optionally version-control your training configs with git

## Git Mirror · Cloudflare Artifacts {#git-mirror-artifacts}

1. In **Cloud → Cloudflare → Overview**, save your account ID and an API token with **Artifacts Read and Edit**. Keep any permissions you already use for R2 or Workers.
2. Enable **Git Mirror** in **Settings → Backups**. Open Git Mirror, initialize the local repository if needed and select **Cloudflare Artifacts** under **Remote type**.
3. Enter the namespace and repository name. Select **Create a new repository** only for a new destination. Connecting replaces `origin` without transferring commits.
4. Check the branch and repository history before sharing it. Turn on **Allow push/pull** for manual transfers or save **Auto-commit on save** and **Push after snapshot** for automatic pushes. Each transfer uses a short-lived repository token. If a push fails, the local commit remains available.

## Shared spending limits {#spending-limits}

In **Cloud**, open **Replicate → Manage limit** or **Vast.ai → Configuration**. An administrator can set one USD limit per provider for the last 24 hours, 7 days or 30 days. All users share that limit. Individual cost quotas also apply across providers. Clearing job history preserves spending.

**Warn only** allows new work. **Block new spending** checks accrued costs and reservations before accepting new work. SimpleTuner reserves the estimated duration for Replicate predictions, or one minute without history. Rentals reserve one minute at the quoted rate. Reported Vast charges replace estimates for matching intervals on tracked resources.

Running work continues by default. With blocking enabled, you can separately opt in to cancel managed predictions or stop managed instances when accrued spend reaches the limit. Training progress may be lost. Storage can still cost money. Monitoring requires a running server and provider access. Delayed charges and longer jobs can take spending above the limit.

## Deploy one worker from a pool

Open **Cloud → Worker Pools → Members** from either provider. Name your first pool or select **New pool** to create another. Choose a trusted Vast.ai host or a Replicate hardware profile and a worker-compatible Advanced Trainer version. Adding the first member saves the pool to your account. You can mix providers. Connect Remote Access and configure credentials for each provider before starting a worker. Replicate starts a prediction that can run for up to six hours.

Choose a **Pricing priority** for each pool. Changes save automatically.

- **Lowest estimated total** (default) combines the hourly base rate and expected transfer costs.
- **Most GPU memory per dollar** divides total GPU memory across all cards by the estimated hourly total. For example, 80 GiB at 2 USD/hr gives 40 GiB·h/USD, ahead of 24 GiB at 1 USD/hr. Training speed depends on the workload.
- **Lowest base rate** compares hourly prices before transfers.
- **Lowest estimated transfer cost** compares the cost of expected uploads and downloads. Replicate’s full rate counts as base cost. With zero traffic, every transfer estimate is zero.

The lower total breaks ties. The hourly limit starts at the cheapest estimated total and always includes transfers. Raise it to approve a higher-priced offer. Each deployment keeps its approved priority for retries.

1. In **Compare & start**, choose the pool, GPU count, minimum VRAM per GPU and minimum rental window. Enter expected traffic to include Vast.ai network costs. Replicate uses the configured hardware rate and is eligible for windows up to six hours.
2. Select **Compare offers** and set a maximum estimated hourly price and connection timeout. **Start paid worker** authorizes the listed eligible offers. The orchestrator checks availability and pricing again before each attempt. Actual transfer costs can vary.
3. Follow startup in **Launch history**. A rejected offer lets SimpleTuner try the next approved offer in priority order. If the worker fails to connect, SimpleTuner verifies that the rental has ended and skips that member for this deployment. An uncertain launch pauses replacement. Check the provider before trying again.

**Cancel startup** stops further attempts and releases a pending rental. Closing the dialog keeps startup running. Once connected, choose **Run** and select the worker under **GPU Workers**. End the rental at the provider. Pool replacement covers startup only. For a host-local volume or storage-only rental, choose a specific Vast.ai offer.

## Browse Vast.ai GPUs

Open **Cloud → Vast.ai → Find GPUs** and choose a GPU count, minimum VRAM per GPU, and minimum rental window. The search lists verified on-demand hosts that match the official CUDA 13.2 worker image. The hourly estimate covers the whole instance with 60 GB of disk, and the rental window shows how long the host is currently available.

Set **Min download** and **Min upload** independently in Mbps. Leave either blank or enter zero for no minimum in that direction. Workers must still meet the limits at deployment. Pool searches exclude providers that do not report the requested speeds.

Enter the expected download and upload volumes in TiB per hour from the instance’s perspective. The table adds the cost of both transfers to the base hourly price. Leave both amounts at zero to compare base prices.

Vast returns up to 20 offers with the lowest base prices. The table initially sorts them by estimated hourly cost. Select a column heading to sort by that column, then select it again to reverse the order. Use the country filter and search box together to narrow the results across all pages.

Expand an offer to see host and machine IDs, the rental window and disk and network rates. **Add to pool** saves the host. Choose a **Worker pool** before searching to limit results to its Vast.ai hosts. Manage membership in **Worker Pools → Members**.

Check offers across pages, enter a new pool name or choose an existing one, then select **Add selected to pool**. The header checkbox selects only the current page. Failed offers stay checked for retry.

If you can manage workers, both actions also register each selected machine in **GPU Workers** for manual setup. Copy each new token before closing the dialog. Adding the same machine to another pool reuses your worker and keeps its token. Neither action rents an instance.

**Instances** lists current rentals on the connected Vast.ai account, including stopped instances. **Launch history** only tracks workers started from pools. Choose **Ban host** on an offer or instance, or select a known host under **Host bans**. Enter a reason to exclude that host from all your pools and future searches until you unban it. Existing rentals stay active.

Browse without a key. **Configuration → Test access** checks the active key. Select **Register GPU worker** on an offer. **Register only** creates a token for [manual setup](../../DOCKER.md). With Remote Access connected and a Vast key configured, you can start a paid instance or check **Deploy storage only** to request a stopped instance with the trainer image. The first start may still download the trainer image. Storage and transfers are billable. Start a stopped instance in Vast.ai when GPUs are available. Keep the dialog open to check the worker’s connection. When the worker is ready, choose **Run** and select it under **GPU Workers**. Destroy the instance in Vast.ai to end its charges. Removing the worker or banning the host leaves existing rentals running.

For a standalone Vast.ai worker, open **GPU Workers → Configure Worker → Storage → Image profile**. Choose **Standard** or **Development**, then review **Version** and confirm the available action. For an instance that no longer exists, **Save image** applies the choice to the next rental. SimpleTuner pauses scheduling during the change and preserves any manual drain. If the worker lost its connection settings, stop the instance, connect Remote Access and choose **Repair worker** in the launch alert. Confirm the token replacement, then submit the job again when ready. Back up files outside attached volumes before either action. Vast.ai may recreate the container.

Choose **Start paid GPU and run** to wake a stopped worker. If Vast declines the start, SimpleTuner checks for a pending GPU request and keeps trying to stop it until Vast confirms the stop. When the queue empties, the GPU stops and disk charges continue.

For a standalone worker, SimpleTuner allows up to 15 minutes for Vast to schedule and load the container. Once Vast reports it running, the worker has five minutes to connect. If either phase times out, SimpleTuner fails the waiting jobs and requests a stop. In **GPU Workers**, the state under the hourly rate shows the container status. The worker shows **stopping** until Vast confirms the stop.

If you deleted the instance, a paid launch can rent the same machine again within the saved GPU and disk rates. Older workers and higher rates require a fresh quote. Review the GPU count, image, volume and charges in the alert, then choose **Recreate and run** to approve those limits and start the submitted job. SimpleTuner checks the price again before renting. The new disk is empty. A saved volume must be available to reattach.

In **GPU Workers**, expand a row to see connection details and hourly charges. Replicate rates are estimates. For a stopped, standalone Vast instance, **Delete stopped instance** permanently erases its disk and keeps the worker registered. Separately rented volumes keep billing.

New Vast registrations in the WebUI have **Delete stopped instances** checked by default. Once the job queue drains, SimpleTuner requests a stop and schedules deletion for 15 minutes later. The orchestrator checks the deadline during worker health checks. Starting another job cancels the timer. Clear the checkbox to keep the disk between jobs. Existing registrations are unchanged.

### Keep data between workers

Open **Volumes** in the Vast.ai tab to list, rent, or delete volumes. SimpleTuner uses the server's `VAST_API_KEY` when set. Otherwise it uses the personal key saved in the Vast.ai tab. **Find GPUs on this host** limits the GPU search to a volume's physical host. When renting that GPU in Vast.ai, link the volume and mount it at `/workspace` to preserve the SimpleTuner workspace and Hugging Face cache. Deleting the GPU instance does not delete the volume or stop its storage charges.

For checkpoint recovery on another host, use an S3 publishing destination such as Cloudflare R2. You can connect your Cloudflare account, manage R2 buckets, configure validation media retention, or deploy an outbound Durable Objects worker relay under **Cloud → Cloudflare** (see [Cloudflare Integration](CLOUDFLARE.md)). Set `provider` to `s3`, `bucket` to your private bucket, `region` to `auto`, and `endpoint_url` to the S3 endpoint shown in your R2 dashboard. Supply the R2 S3 access key and secret to the worker, for example through `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. See [Publishing providers](../../publishing/README.md).

Publish a complete checkpoint directory, including its manifest and training state. A final LoRA file alone is not resumable. On another worker, use the same publishing configuration and set `resume_from_checkpoint` to the checkpoint URI, for example `r2://training-checkpoints/run/checkpoint-100`. Keep the model, dataset configuration, and training topology unchanged.

## Key Concepts

Before using cloud training, understand these three things:

### 1. What Happens to Your Data

When you submit a cloud job:

1. **Datasets are packaged** - Local datasets (`type: "local"`) are zipped and you'll see a summary
2. **Uploaded to provider** - The zip goes directly to the cloud provider after consenting
3. **Training runs** - The model may have to download before your samples are trained on cloud GPUs
4. **Data is deleted** - After training, uploaded data is removed from the provider servers and your model is delivered

**Upload limit (Replicate):** Packaged archives must be 100 MiB or smaller. Larger uploads are blocked before submission.

**Security notes:**
- Your API token never leaves your machine
- Sensitive files (.env, .git, credentials) are automatically excluded
- You review and consent to uploads before each job

### 2. How You Receive Trained Models

Training produces a model that needs somewhere to go. Configure one of:

| Destination | Setup | Best For |
|-------------|-------|----------|
| **HuggingFace Hub** | Set `HF_TOKEN` env var, enable in Publishing tab | Sharing models, easy access |
| **Local Download** | **Cloud → Replicate → Job updates → Cloudflare Tunnel** | Privacy, local workflows |
| **S3 Storage** | Configure endpoint in Publishing tab | Team access, archival |

See [Receiving Trained Models](TUTORIAL.md#receiving-trained-models) for step-by-step setup.

### 3. Cost Model

Replicate bills per second of GPU time:

| Hardware | VRAM | Cost | Typical LoRA (2000 steps) |
|----------|------|------|---------------------------|
| L40S | 48GB | ~$3.50/hr | $5-15 |

**Billing starts** when training begins and **stops** when it completes or fails.

**Protect yourself:**
- Set a spending limit in Cloud settings
- Cost estimates shown before every submission
- Cancel running jobs anytime (you pay for time used)

See [Costs](REPLICATE.md#costs) for pricing and limits.

## Architecture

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

## Supported Providers

| Provider | Status | Features |
|----------|--------|----------|
| [Replicate](REPLICATE.md) | Supported | Cost tracking, live logs, webhooks |
| [Worker Orchestration](../server/WORKERS.md) | Supported | Self-hosted distributed workers, any GPU |
| SimpleTuner.io | Coming Soon | Managed training service by the SimpleTuner team |

### Worker Orchestration

For self-hosted distributed training across multiple machines, see the [Worker Orchestration Guide](../server/WORKERS.md). Workers can run on:

- On-premise GPU servers
- Cloud VMs (any provider)
- Spot instances (RunPod, Vast.ai, Lambda Labs)

Workers register with your SimpleTuner orchestrator and receive jobs automatically.

## Data Flow

### Submitting a Job

1. **Config Preparation** - Your training config is serialized
2. **Data Packaging** - Local datasets (those with `type: "local"`) are zipped
3. **Upload** - The zip is uploaded to Replicate's file hosting
4. **Submission** - Job is submitted to the cloud provider
5. **Tracking** - Job status is polled and updated in real-time

### Receiving Results

Results can be delivered via:

1. **HuggingFace Hub** - Push trained model to your HuggingFace account
2. **S3-Compatible Storage** - Upload to any S3 endpoint (AWS, MinIO, etc.)
3. **Local Download** - SimpleTuner includes a built-in S3-compatible endpoint that receives uploads locally

## Data Privacy & Consent

When you submit a cloud job, SimpleTuner may upload:

- **Training datasets** - Images/files from datasets with `type: "local"`
- **Configuration** - Your training parameters (learning rate, model settings, etc.)
- **Captions/metadata** - Any text files associated with your datasets

Data is uploaded directly to the cloud provider (e.g., Replicate's file hosting). It is not routed through SimpleTuner's servers.

### Consent Settings

In the Cloud tab, you can configure data upload behavior:

| Setting | Behavior |
|---------|----------|
| **Always Ask** | Show a confirmation dialog listing datasets before each upload |
| **Always Allow** | Skip confirmation for trusted workflows |
| **Never Upload** | Disable cloud training (local only) |

## Local S3 Endpoint

SimpleTuner includes a built-in S3-compatible endpoint for receiving trained models:

```
PUT /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}  (list objects)
GET /api/cloud/storage  (list buckets)
```

Files are stored to `~/.simpletuner/cloud_outputs/` by default.

You can configure the credentials manually; if you don't, ephemeral credentials are auto-generated for each training job, which is the recommended approach.

This allows "download only" mode where you:
1. Set a webhook URL pointing to your local SimpleTuner instance
2. SimpleTuner auto-configures the S3 publishing settings
3. Trained models are uploaded back to your machine

In **Cloud → Replicate → Job updates**, open **Cloudflare Tunnel** to connect or reuse the orchestrator’s tunnel. Click **Use tunnel for Replicate** to save its public URL. You can also enter an existing HTTPS origin in **Public URL**. Choose **Save URL** to apply a manually entered address.

## Adding New Providers

The cloud system is designed for extensibility. To add a new provider:

1. Create a new client class implementing `CloudTrainerService`:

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

    async def run_job(self, config, dataloader, ...) -> CloudJobInfo:
        # Submit a new training job
        ...

    async def cancel_job(self, job_id: str) -> bool:
        # Cancel a running job
        ...

    async def get_job_logs(self, job_id: str) -> str:
        # Fetch logs for a job
        ...

    async def get_job_status(self, job_id: str) -> CloudJobInfo:
        # Get current status of a job
        ...
```

2. Register the provider in the cloud routes
3. Add UI elements for the new provider tab

## Files & Locations

Job history, queue entries and provider settings are stored together in `<state root>/cloud/jobs.db`. See [Database location](OPERATIONS_TUTORIAL.md#database-location) for platform defaults and backup instructions.

| Path | Description |
|------|-------------|
| `~/.simpletuner/cloud_outputs/` | Local S3 endpoint storage |

## Troubleshooting

### "REPLICATE_API_TOKEN not set"

Set the environment variable before starting SimpleTuner:

```bash
export REPLICATE_API_TOKEN="r8_..."
simpletuner server
```

### Data upload fails

- Check your internet connection
- Verify the dataset paths exist
- Look for errors in the browser console
- Ensure you have adequate credits and permissions on the cloud provider

### Webhook not receiving results

- Ensure your local instance is publicly accessible
- Check that the webhook URL is correct
- Verify firewall rules allow incoming connections

## Current Limitations

The cloud training system is designed for **single-shot training jobs**. The following features are not currently supported:

### Workflow / Pipeline Jobs (DAGs)

SimpleTuner does not support job dependencies or multi-step workflows where one job's output feeds into another. Each job is independent and self-contained.

**If you need workflows:**
- Use external orchestration tools (Airflow, Prefect, Dagster)
- Chain jobs via the REST API from your pipeline
- See [ENTERPRISE.md](../server/ENTERPRISE.md#external-orchestration-airflow) for an Airflow integration example

### Resuming Training Runs

For a managed worker job, [request a durable checkpoint](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint) before a planned stop. Wait for a successful receipt and check that the replacement can read the complete checkpoint. Set `resume_from_checkpoint` to its URI and launch the replacement with the same model, dataset configuration and training topology. For an interruption that has already happened, use a complete checkpoint saved before the interruption.

Direct Replicate submissions are independent jobs. If a run stops, submit a new job explicitly with a compatible training configuration and a complete checkpoint accessible to the new run. Treat automatic failover and checkpoint restoration as separate orchestration work.

## See Also

### Cloud Training

- [Cloud Training Tutorial](TUTORIAL.md) - Getting started guide
- [Replicate Integration](REPLICATE.md) - Replicate provider setup
- [Job Queue](../../JOB_QUEUE.md) - Job scheduling and concurrency
- [Operations Guide](OPERATIONS_TUTORIAL.md) - Production deployment

### Multi-User Features (applies to local and cloud)

- [Enterprise Guide](../server/ENTERPRISE.md) - SSO, approvals, and governance
- [External Authentication](../server/EXTERNAL_AUTH.md) - OIDC and LDAP setup
- [Audit Logging](../server/AUDIT.md) - Security event logging

### General

- [Local API Tutorial](../../api/TUTORIAL.md) - Local training via REST API
- [Datasets Documentation](../../DATALOADER.md) - Understanding dataloader configs
