# Worker Orchestration

SimpleTuner's worker orchestration allows you to distribute training jobs across multiple GPU machines. Workers register with a central orchestrator, receive job dispatch events in real-time, and report status back.

## Overview

The orchestrator/worker architecture enables:

- **Distributed training** - Run jobs on any machine with GPUs, anywhere
- **Auto-discovery** - Workers self-register with GPU capabilities
- **Real-time dispatch** - Jobs dispatched via SSE (Server-Sent Events) or an optional outbound-only [Cloudflare Durable Objects relay](../cloud/CLOUDFLARE.md)
- **Mixed fleet** - Combine cloud-launched ephemeral workers with persistent on-prem machines (direct SSE and Cloudflare-relay workers can run concurrently)
- **Fault tolerance** - Orphaned jobs are automatically requeued

## Worker Types

| Type | Lifecycle | Use Case |
|------|-----------|----------|
| **Ephemeral** | Shuts down after job completion | Cloud spot instances (RunPod, Vast.ai) |
| **Persistent** | Stays online between jobs | On-prem GPUs, reserved instances |
| **Peer** | Bound to a live job | Monitor another node in an externally launched distributed run |

## Quick Start

### 1. Start the Orchestrator

Run the SimpleTuner server on your central machine:

```bash
simpletuner server --host 0.0.0.0 --port 8001
```

For production, enable SSL:

```bash
simpletuner server --host 0.0.0.0 --port 8001 --ssl
```

**Optional public hostname.** Create an administrator in **Manage Users** and sign in. Install `cloudflared` from Remote Access using Homebrew or APT, or follow the manual installation link. In **GPU Workers → Remote access**, enter a Cloudflare provisioning token and choose **Find zones and check access**. Select the DNS zone, enter an unused hostname, and connect. Scope the token to the target account and zone with Cloudflare Tunnel Edit and DNS Edit. The connector token is encrypted in the credential vault. Remembering the provisioning token is optional.

The **Create a scoped token** link also preselects optional permissions to list R2 buckets, Access applications, mTLS certificates, account subscriptions, and Logpush jobs. Cloudflare requires Logs Edit even to list Logpush jobs. Remove it when creating the token if you don't need that check.

Once connected, open the public WebUI from your phone or copy a new worker enrollment command. The URL carries the WebUI and worker API traffic, including the event stream. Distributed training still uses the network between the GPU hosts. Disconnecting stops the local connector and preserves the tunnel and DNS record for reuse.

Under **Check remote access**, **Check Access and routes** shows Cloudflare Access coverage for the browser login and worker stream. **Run connector diagnostics** checks the tunnel and the local origin.

**Optional outbound-only Cloudflare Relay (no tunnel required).** If you prefer not to run `cloudflared` or expose an inbound hostname for GPU workers, open **Cloud → Cloudflare → Relay (Durable Objects)** to deploy the packaged Cloudflare Worker + SQLite Durable Objects relay and bind an optional R2 bucket for validation media. Set the platform default worker transport under **Cloud → Cloudflare → Overview** or override transport per worker (`inherit`, `direct`, or `cloudflare`) in **GPU Workers → Add Worker** and **Configure Worker → Network**. Changing transport never interrupts an active job; workers adopt the new transport on their next idle boundary. See the [Cloudflare Integration Guide](../cloud/CLOUDFLARE.md).

### 2. Create a Worker Token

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

Response includes the token (shown only once):

```json
{
  "worker_id": "w_abc123",
  "token": "wt_xxxxxxxxxxxx",
  "connection_command": "simpletuner worker --orchestrator-url https://orchestrator.example.com:8001 --worker-token wt_xxxxxxxxxxxx"
}
```

### Enrollment from agent chat { #chat-enrollment }

Install a version with file enrollment on both hosts. Transfer the ticket as a private file (mode `0600`) into a writable directory on the worker. Use the dashboard’s reachable HTTPS address or an SSH tunnel to a loopback HTTP address. After registration, keep the file on the worker and restart with the same command. If an unused ticket expires, request a new one in chat.

```bash
simpletuner worker --orchestrator-url https://panel.example.com --worker-token-file ./worker.credential
```

### 3. Start the Worker

On the GPU machine:

```bash
simpletuner worker \
  --orchestrator-url https://orchestrator.example.com:8001 \
  --worker-token wt_xxxxxxxxxxxx \
  --name gpu-worker-1 \
  --persistent
```

Or via environment variables:

```bash
export SIMPLETUNER_ORCHESTRATOR_URL=https://orchestrator.example.com:8001
export SIMPLETUNER_WORKER_TOKEN=wt_xxxxxxxxxxxx
export SIMPLETUNER_WORKER_NAME=gpu-worker-1
export SIMPLETUNER_WORKER_PERSISTENT=true

simpletuner worker
```

To connect via a deployed Cloudflare Relay instead of direct HTTP/SSE:

```bash
simpletuner worker \
  --transport cloudflare \
  --relay-url https://simpletuner-relay.example.workers.dev \
  --relay-token YOUR_RELAY_WORKER_SECRET \
  --worker-token wt_xxxxxxxxxxxx \
  --name gpu-worker-1 \
  --persistent
```

Or set `SIMPLETUNER_WORKER_TRANSPORT=cloudflare`, `SIMPLETUNER_CF_RELAY_URL`, and `SIMPLETUNER_CF_RELAY_TOKEN`.

The worker will:

1. Connect to the orchestrator
2. Report GPU capabilities (auto-detected)
3. Enter the job dispatch loop
4. Send heartbeats every 30 seconds

### 4. Submit Jobs to Workers

In the trainer, select the environment and click **Run**. To override its saved placement, choose **Change workers for this run**, select the hosts in rank order and click **Run on selected workers**.

**Via API:**

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-training-config",
    "target": "worker"
  }'
```

Target options:

| Target | Behavior |
|--------|----------|
| `worker` | Dispatch only to remote workers |
| `local` | Run on orchestrator's GPUs |
| `auto` | Prefer worker if available, fall back to local |

## CLI Reference

```
simpletuner worker [OPTIONS]

OPTIONS:
  --orchestrator-url URL   Orchestrator panel URL (or SIMPLETUNER_ORCHESTRATOR_URL)
  --worker-token TOKEN     Authentication token (or SIMPLETUNER_WORKER_TOKEN)
  --name NAME              Worker name (default: hostname)
  --persistent             Stay online between jobs (default: ephemeral)
  --max-lifetime DURATION  Checkpoint and drain after this process uptime (implies --persistent)
  -v, --verbose            Enable debug logging
```

### Ephemeral vs Persistent Mode

**Ephemeral (default):**
- After training ends, the worker checks the queue and shuts down if no jobs are waiting for it.
- Ideal for cloud spot instances that bill per minute
- Orchestrator cleans up offline ephemeral workers after 1 hour

**Persistent (`--persistent`):**
- Worker stays online waiting for new jobs
- Reconnects automatically if connection drops
- Use for on-prem GPUs or reserved instances

### Scheduled worker restarts { #scheduled-worker-restarts }

If a supervisor restarts your GPU host every six hours, start the worker with `--max-lifetime 5.9h`. The value is measured from the start of the worker process, not its last connection. It implies `--persistent`. SimpleTuner does not restart the host.

Configure exactly one external S3-compatible destination in the training job's publishing settings. When the limit is reached, the worker stops taking new jobs and requests a checkpoint at the next training step boundary. Training pauses after the manifest and checkpoint files are uploaded. Leave enough time for that upload before your supervisor stops the worker. When the supervisor starts a new process with the same worker credential and GPU selection, the same job resumes from that checkpoint with its original dataset configuration. Without a verified checkpoint, the job fails instead of starting over.

Use this for single-worker jobs, including jobs that use several GPUs on that host. It does not coordinate restarts across several workers.

## Worker Lifecycle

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

| Status | Description |
|--------|-------------|
| `CONNECTING` | Worker establishing connection |
| `IDLE` | Ready to receive jobs |
| `BUSY` | Currently running a job |
| `DRAINING` | The orchestrator has marked the worker as draining |
| `OFFLINE` | Disconnected (heartbeat timeout) |

## Health Monitoring

The orchestrator monitors worker health:

- **Heartbeat interval:** 30 seconds (worker → orchestrator)
- **Timeout threshold:** 120 seconds without a heartbeat under normal conditions, or 20 minutes for a persistent worker running a job
- **Health check loop:** Runs every 60 seconds on orchestrator

### Handling Failures

**Worker goes offline during a job:**

The reconnect window starts from the last heartbeat, or from when the orchestrator wakes up or restarts if that is later. The job stays assigned during the window. An explicit training failure is still handled immediately. If a single worker goes offline, its job can be requeued once by default. A returning worker still running that job can reclaim it while it is pending and still assigned to that worker. If a member of a managed multi-node group goes offline during training, the job fails and the remaining workers receive cancellation requests.

**Orchestrator restarts:**

1. Workers automatically reconnect
2. Workers report any in-progress jobs
3. Orchestrator reconciles state and resumes

## GPU Matching

Workers report their GPU capabilities on registration:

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

Choose IDs from the submitting account's launch inventory. Filter candidates such as A100 workers on the client. Pass a nonempty `worker_ids` list in machine-rank order with `target: "worker"`. [Preview and submit the selected workers](../../api/TUTORIAL.md#select-workers-by-id) using the same IDs for both requests.

## Launch a job on several workers

To reuse a group, open **Hardware** for the environment. Dismiss the introduction if it is shown, then use **Worker selection & multi-node setup**. Check the hosts, use **Move up** or **Move down** to set their ranks, review the dataset and shared output paths, then click **Save**. **Run** uses the saved hosts. **Change workers for this run** overrides them once. A busy group queues together. An unavailable rank must be reconnected or replaced. Local copies retain the group, while portable exports omit the worker IDs.

Filter the list by worker name, ID, address, GPU, provider, status or output destination. Combine terms such as `H200 busy` to narrow the list. Hidden workers keep their selections and ranks. For an on-demand Vast.ai worker, use **Run** for a single-worker launch or connect the worker and click **Refresh** to check group eligibility.

By default, workers use their own dataset paths. For small local datasets, choose **Local datasets → Copy from this server** in **Review worker launch**. Check the size per worker and choose how many hours or days to keep the files after training. The default is one day. Each assigned worker downloads media and matching `.txt` and `.caption` files. Other paths must already be accessible. **Test datasets** still checks the original paths.

Use updated agents on workers you own and visible subfolders of the server’s configured datasets directory. Incomplete scans and symbolic links disable copying. Keep the source unchanged until all workers have downloaded it. Reuse resets the timer. Active copies stay protected, and offline agents remove expired copies when they reconnect. Deleting a rental can erase its copy earlier.

To check datasets before training, select one or more workers in **Hardware → Worker selection & multi-node setup** and click **Test datasets**. The check uses the saved environment configuration and tests each host in the displayed rank order. Save dataset edits before testing. The **Datasets → Test connection** button checks the dataset from the orchestrator.

You can also run `simpletuner workers test-datasets ENV WORKER_ID [WORKER_ID ...]`. Add `--format json` for scripts. An unsuccessful or unavailable host result produces a nonzero exit status. The worker uses the managed dataset snapshot when present and reads its own dataset config otherwise. Checks cover source access and local cache permissions, including the nearest existing parent for a new cache directory. Remote cache write access may be unavailable to a read-only check. The probe does not start training or create local cache directories.

Checks use the trainer’s dataset placeholders and default cache directories. For a distributed launch, each worker checks the paths for all its local GPU ranks. A group without a distributed launch topology can still check ordinary paths. Paths that need a distributed rank are reported as unavailable.

With the selected workers idle, **Test group** runs a short NCCL all-reduce across the GPUs in the selection. The result lists each host by machine rank. The test uses the displayed rendezvous address and port and does not load a model.

In **Run**, select hosts in machine-rank order. The first checked host is rank 0. The job waits until every selected host is idle. Each host uses as many GPUs as the smallest host in the group. Training Progress lists the workers together in rank order.

By default, the workers must have the same GPU model. To combine CUDA models such as H100 and H200, select **Allow mixed GPU models**. Save the setting in **Hardware** for this environment, or select it in **Run** for one launch. Choose a per-GPU batch size that fits the smallest device and use **Test group** to check NCCL connectivity.

Run an up-to-date worker agent on each host. The hosts must be able to reach each other and resolve rank 0’s hostname. Set `SIMPLETUNER_WORKER_ADDRESS` on a worker before starting its agent to advertise a reachable hostname or IP. Allow the configured `main_process_port` (default 29500) on rank 0 and the traffic required by your distributed backend. Dataset paths must work on every host. With node-local DDP output, rank 0 collects the complete checkpoint. Copy it to each node’s `output_dir` before resuming with the same topology. Sharded FSDP and DeepSpeed checkpoints require shared storage. [DDP / FSDP / DeepSpeed](../../DISTRIBUTED.md)

In **GPU Workers**, open **Configure Worker** on the host you plan to use as rank 0. Enter a hostname or IP address reachable from the other workers. The orchestrator saves that address for subsequent group checks and multi-node launches. Clear the field to use the address reported by the agent again.

Under **Training GPU IDs**, select devices in the order you want the worker to use them. IDs refer to the CUDA devices visible to that agent. Clear all selections to restore worker defaults. A group uses the same process count on every host, taking the first assigned GPUs up to the smallest available count. When you select remote workers in **Hardware**, use **GPU Workers** to edit their assignments.

In **Configure Worker**, use **GPU circuit breaker** to control the software breaker for future launches on that worker. The default is enabled with one hardware slowdown poll. Raise **Consecutive hardware slowdown polls** to require repeated `hw_slowdown` readings from the same GPU at five-second intervals. Power-brake faults, the ECC error threshold, and temperatures near shutdown can still trip the enabled breaker on the first reading. Use an updated worker agent.

The **Remove worker** button checks which saved environments and active training jobs use the worker. If the worker has no assignments, tick the confirmation box. If the dialog lists an environment or job, review it and type **DELETE** in uppercase. Removing a worker can interrupt training. Update the worker selection in any listed environments before starting them again.

The **Checkpoints** tab follows the active training environment automatically. For a remote run, its cards show checkpoints from the lead worker’s output directory (rank 0 for multi-node jobs). The tab uses the active run when available, or the most recent run that started in that environment. The lead agent must be connected. Finished remote runs can be browsed while the worker retains the job config and output directory.

The Easy Mode and full-form resume selectors use the same checkpoint source as the **Checkpoints** tab. Select a worker or shared output directory that can access the checkpoint before starting training. Selecting a checkpoint does not copy its files. To browse a particular run, pass its `job_id` with `environment` to `GET /api/checkpoints`. For local and worker jobs, the inventory covers that job’s recorded output directory, which can be shared with other runs.

The orchestrator saves the lead worker’s dataset configuration with credential fields and URL authentication removed. In **Job Queue**, select a finished worker job and open **Dataset configuration** to inspect its snapshot while the worker is offline. Older jobs without a snapshot can show the dataset configuration bundled at launch, when available. The dataset editor continues to use the local configuration after the run ends or when you enable a local copy.

Worker metric history keeps up to 720 samples for each job’s latest assignment, preserving recent samples and thinning older ones. The orchestrator saves the first sample, saves updates at most every 30 seconds during training, and saves the remaining samples when the worker reports completion, failure, or cancellation. An unexpected server stop can lose the latest unsaved samples. The Metrics tab lists up to 100 worker runs with history. Job-specific history remains available until the job record is removed.


## Monitor another node in a distributed job

Create a peer token for each additional node after the job is assigned. Use the orchestrator job ID shown in the Job Queue. Run the returned connection command on that node. Each peer appears in Workers and reports its own GPU metrics. The original worker controls the job and reports training progress. Removing a peer stops monitoring that node.

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{"name":"node-2","worker_type":"peer","job_id":"<job-id>"}'
```

## Labels

Labels record details such as a worker's team or location.

**Assign labels on worker creation:**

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

Administrators can look up label values in `GET /api/admin/workers`. Filter the returned records in your client, for example by `labels.team == "nlp"` or by a `labels.gpu_type` prefix. Cross-check the resulting `worker_id` values against `GET /api/training/launch-workers` for the submitting account before choosing IDs. If there are no matches, stop. Follow the [preview and submission example](../../api/TUTORIAL.md#select-workers-by-id) with the chosen IDs.

## Admin Operations

### List Workers

```bash
curl -s http://localhost:8001/api/admin/workers | jq
```

Response:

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

### Drain a Worker

Request a drain for this worker.

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/drain
```

Drain lets the current job finish and prevents new single-worker and group assignments. Scheduling stays paused across heartbeats, reconnects and orchestrator restarts. Use **Resume scheduling** in GPU Workers, or run the commands below. Resuming makes the host eligible when it is connected and idle.

```bash
simpletuner workers drain WORKER_ID
simpletuner workers resume WORKER_ID
```

Use the worker IDs from the inventory. The order on the command line sets the machine ranks. A one-run selection leaves the environment’s saved group intact.

```bash
simpletuner workers list
simpletuner workers configure WORKER_A --address gpu-a.internal --gpu-ids 0 1
simpletuner workers test-group WORKER_A WORKER_B
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B --dry-run
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B
```

### Update a worker's source { #update-a-workers-source }

On **GPU Workers**, clean checkouts with identical Git trees show **Up to date**, even if their commit IDs differ after a merge. **Needs update** means the worker reported an older commit with different contents or an older release, or its connection lacks checkpoint gallery support. Hover over the indicator to see what was compared. **Different build** can mean a newer or divergent checkout. If the worker is offline, the page shows its last report. When an update is needed, let the worker finish its current job, update the installation, and restart the worker. The indicator refreshes after it reconnects.

On a persistent worker that you manage, set `SIMPLETUNER_WORKER_UPDATE_CHECKOUT` to its dedicated, clean Git checkout. Install SimpleTuner into the worker's Python environment with `python -m pip install -e .` from that checkout and launch the worker in persistent mode. Only opt in if you trust the orchestrator's worker administrators to choose code from the checkout's `origin`.

An administrator with `admin.workers` can run:

```bash
simpletuner workers update WORKER_ID --branch BRANCH --expected-revision FULL_SHA
simpletuner workers revision WORKER_ID
```

The update request drains the idle worker, verifies the exact tip of the named branch on `origin`, switches to a new local branch or fast-forwards the existing local branch to that commit, and replaces the worker process using the same Python invocation. It does not install dependencies. Dirty checkouts, branches with unique local commits or checked out in another worktree, and workers with active assignments are rejected. The worker stays drained on success or failure.

Before resuming scheduling with `simpletuner workers resume WORKER_ID`, check that `revision` matches the expected SHA, `connected` is true, and `session_id` differs from the one returned by the update command. A Git checkout change alone is not proof the new process is running.

### Rotate Token

Regenerate a worker's authentication token:

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/token
```

The old token is immediately invalidated. Update the worker with the new token.

### Delete a Worker

```bash
curl -s -X DELETE http://localhost:8001/api/admin/workers/w_abc123
```

A worker with an active training assignment must finish first unless deletion is forced. A monitoring peer can be removed during the job.

## Security

### Token Authentication

- Workers authenticate via `X-Worker-Token` header
- Tokens are SHA-256 hashed before storage
- The creation and rotation responses return the plaintext token for enrolling the agent.
- Rotate tokens periodically for security

### Network Security

For production:

1. Use `--ssl` flag or terminate TLS at a reverse proxy
2. Restrict worker registration to trusted networks
3. Use firewall rules to limit access to `/api/workers/*` endpoints

### Audit Logging

All worker actions are logged:

- Registration attempts (success/failure)
- Job dispatch events
- Status transitions
- Token rotations
- Admin operations

See [Audit Guide](AUDIT.md) for log access.

## Troubleshooting

### Worker Can't Connect

**"Connection refused"**
- Verify orchestrator URL and port
- Check firewall rules allow inbound connections
- Ensure orchestrator is running with `--host 0.0.0.0`

**"Invalid token"**
- Token may have been rotated—request a new one
- Check for whitespace in token string

**"SSL certificate verify failed"**
- Configure `SSL_CERT_FILE` on the worker to point to a CA bundle that trusts the orchestrator’s certificate.

### Worker Goes Offline Unexpectedly

**Missed heartbeats**
- Check network stability between worker and orchestrator
- Look for resource exhaustion (CPU/memory) on worker

**Process crash**
- Check worker logs for Python exceptions
- Verify GPU drivers are functioning (`nvidia-smi`)
- Ensure sufficient disk space for training

### Jobs Not Dispatching to Workers

**No idle workers**
- Check worker status in admin panel
- Verify workers are connected and IDLE
- Check for label mismatch between job and workers

**GPU requirements not met**
- Job requires more GPUs than any worker has
- Adjust `--num_processes` in training config

## API Reference

### Worker Endpoints (Worker → Orchestrator)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/workers/register` | POST | Register and report capabilities |
| `/api/workers/stream` | GET | SSE stream for job dispatch |
| `/api/workers/heartbeat` | POST | Periodic keepalive |
| `/api/workers/queue?worker_id={id}` | GET | Check whether an ephemeral worker should stay online for queued jobs |
| `/api/workers/job/{id}/status` | POST | Report job progress |
| `/api/workers/job/{id}/validation` | POST | Publish validation output |
| `/api/workers/job/{id}/datasets` | POST | Report the job’s dataset configuration |
| `/api/workers/job/{id}/dataset-copy` | GET | Download the approved dataset files for an active assignment |

### Admin Endpoints (Requires `admin.workers` permission)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/admin/workers` | GET | List all workers |
| `/api/admin/workers` | POST | Create worker token |
| `/api/admin/workers/{id}` | PATCH | Set `gpu_ids`, `distributed_address_override`, or `transport` (`inherit`/`direct`/`cloudflare`) |
| `/api/admin/workers/{id}/migrate-transport` | POST | Ask a connected worker to switch to its effective transport when idle |
| `/api/admin/workers/{id}` | DELETE | Remove worker |
| `/api/admin/workers/{id}/drain` | POST | Drain worker |
| `/api/admin/workers/{id}/resume` | POST | Resume worker scheduling |
| `/api/admin/workers/{id}/token` | POST | Rotate token |

## See Also

- [Enterprise Guide](ENTERPRISE.md) - SSO, quotas, approval workflows
- [Job Queue](../../JOB_QUEUE.md) - Queue scheduling and priorities
- [Cloud Training](../cloud/README.md) - Cloud provider integration
- [Cloudflare Relay & R2](../cloud/CLOUDFLARE.md) - Outbound Durable Objects worker relay and R2 validation media
- [API Tutorial](../../api/TUTORIAL.md) - Local training via REST API
