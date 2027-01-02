# Cloudflare Integration (Workers Relay, R2 & Git Mirror)

> **Status:** Experimental
>
> **Available in:** Web UI (**Cloud → Cloudflare**) and `simpletuner worker`

SimpleTuner's optional Cloudflare mode lets both a self-hosted or NAT'd orchestrator and remote GPU workers connect **outbound** to a user-deployed **Cloudflare Worker + SQLite Durable Objects** relay while streaming validation media and training artifacts through **Cloudflare R2** — with no inbound ports or `cloudflared` tunnel required.

Existing direct HTTP/SSE, `cloudflared` tunnel, and webhook flows remain fully supported. Direct and Cloudflare-relay workers can run concurrently on the same orchestrator.

---

## Architecture

- **Outbound-only control plane (`WorkerPoolDO`):** Both the orchestrator (`/ws/orchestrator`) and GPU workers (`/ws/worker/:workerId`) open outbound hibernatable WebSocket connections to the Durable Object. Neither host needs to accept inbound traffic.
- **Strongly consistent job state (`JobDO` SQLite):** Per-job status snapshots, one-shot control directives (`cancel`, `checkpoint`, `validation`, `runtime_config`), milestones, and `delivery_id`-idempotent validation manifests live in per-job Durable Object SQLite storage.
- **Local per-job worker SQLite stays local:** Ephemeral worker files (`job_dir/runtime.sqlite`, `output_dir/.artifact-listings/*.sqlite`, dataset caches) remain on the GPU host and are never moved to Cloudflare KV.
- **R2 transfers** use signed URLs. A worker uploads each validation image, video or audio file directly to `validations/<job_id>/step-<step>/<delivery_id>/<kind>-<index>/<filename>`. Only the manifest goes to the relay. If signing or uploading fails, check the worker log and the storage target. The worker never retries with inline media.
- The gallery, agent review and terminal monitor can read these samples after the worker disconnects. The orchestrator checks job access before issuing a five-minute download URL. Video and audio players can request byte ranges from R2.

---

## Cloud → Cloudflare Tab

Open **Cloud → Cloudflare** in the WebUI. The panel organizes all Cloudflare settings into four sub-tabs:

### 1. Overview & Platform Transport Default

- **Cloudflare account credentials:** Connect your 32-character Cloudflare Account ID and scoped API token once. The encrypted credential is shared across R2 bucket management, Workers/Durable Objects relay deployment, and Remote Access.
- **[Git Mirror](README.md#git-mirror-artifacts)** uses the saved account token with Artifacts Read and Edit. A tunnel connection alone cannot authorize Git transfers.
- **Capability probe:** **Verify permissions** checks Artifacts, R2, Workers, and Durable Objects permissions on the configured token.
- **Platform default worker transport:** Choose between:
  - **Direct (HTTP / SSE)** (default)
  - **Cloudflare Relay (Workers + Durable Objects)**
- Changing the platform default never interrupts active workers. Workers set to **Inherit platform default** adopt the change at their next idle/reconnect boundary; workers explicitly pinned to **Direct** or **Cloudflare** keep their override.

### 2. Storage (R2)

Bind a private bucket to the relay and add that same bucket as a storage target. Enable **Publish validation media** for samples and **Publish checkpoints** for checkpoints, final models and explicit archive returns. The relay needs the orchestrator connection to authorize transfers.

Enable **Stage approved dataset copies for relay workers** only if local training data may pass through this bucket. The worker still needs a reviewed dataset copy plan. Workers download approved copies and returned checkpoints from R2 and request deletion after use. Explicit returns to the orchestrator also stage parts through R2. Use an expiration rule on `transfers/` to clean up interrupted transfers. Keep this rule separate from validation retention.

- List R2 buckets by jurisdiction (`default`, `eu`, `us`, `fedramp`), create new buckets, and provision bucket-scoped S3 publishing targets linked with the existing storage destinations.
- **Validation media retention:** Set retention days (`0` to keep indefinitely, `1–3650` days to auto-expire) and click **Apply to** followed by the bound bucket name to apply an R2 lifecycle expiration rule scoped strictly to prefix `validations/` so published checkpoints and adapters are untouched.
- **Default R2 checkpoint publishing:** When enabled (default), newly created Cloudflare-transport workers with no explicit output destination automatically select your matching R2 publishing target.

### 3. Relay (Durable Objects)

Upgrade the orchestrator and worker agents together and redeploy the packaged relay for protocol v2. The orchestrator must be connected for registration, status updates and control requests. Health reports incomplete setup until an orchestrator, a worker and the R2 binding are present.

- **Deploy to Cloudflare:** Deploys the packaged Worker + SQLite Durable Objects (`simpletuner/cloudflare_relay/`) directly via the Cloudflare Workers API (applying the initial `new_sqlite_classes` migration on first deploy and optionally binding your R2 bucket as `ARTIFACTS`), generates random `ORCHESTRATOR_TOKEN` and `WORKER_SECRET` secrets, and stores them encrypted in the user credential vault. Redeploying the same Worker preserves its credentials. A different script or account gets new credentials. The deployment checks existing Durable Object bindings before uploading. For a jurisdiction-specific bucket, add its storage target under **Storage (R2)** before deployment. The relay uses that target’s jurisdiction.
- **Connect an existing `wrangler`-deployed relay:** You can alternatively deploy `simpletuner/cloudflare_relay/` yourself with Wrangler (`wrangler deploy` + `wrangler secret put ORCHESTRATOR_TOKEN` / `WORKER_SECRET`) and save the HTTPS URL and secrets manually. Enter the name of the bucket bound as `ARTIFACTS` in the Wrangler form. You can do this without connecting a Cloudflare API account. Rotate these secrets in Wrangler and save the new values here.
- **Test relay health** as the relay owner with permission to manage the platform configuration. Redeploy the packaged relay and reconnect an updated worker registered to your account. Enable validation media on the bound R2 target. The check writes a random 32-byte object under `health/`, verifies that the relay can see it, and asks one connected worker to read it through a signed URL. A healthy result requires the matching digest and successful deletion. If cleanup fails, the result identifies the key to remove. The check can run during training.
- **Rotate tokens:** Generates fresh `ORCHESTRATOR_TOKEN` and `WORKER_SECRET` values, redeploys the Cloudflare-managed relay, and reconnects the orchestrator bridge.
- **Disconnect relay:** Clears stored relay metadata and tokens and stops the outbound orchestrator bridge.

### 4. Tunnel / Access

Houses the existing `cloudflared` tunnel and Cloudflare Access controls for users who still want to expose the SimpleTuner WebUI or direct worker endpoints over a public hostname.

---

## Connecting GPU Workers via Cloudflare Relay

When creating a worker in **GPU Workers → Add Worker**, choose **Worker Transport**:

- **Inherit platform default** (`inherit`)
- **Direct (HTTP / SSE)** (`direct`)
- **Cloudflare Relay (Workers + Durable Objects)** (`cloudflare`)

The generated command includes the enrolled worker ID. Registration through the relay resolves this ID from the worker token and checks any supplied `--worker-id`. The relay secret and worker token serve different purposes. Keep both private.

```bash
simpletuner worker \
  --transport cloudflare \
  --relay-url https://simpletuner-relay.your-subdomain.workers.dev \
  --relay-token YOUR_RELAY_WORKER_SECRET \
  --worker-token YOUR_WORKER_TOKEN \
  --name gpu-worker-1 \
  --persistent
```

Or via environment variables:

```bash
export SIMPLETUNER_WORKER_TRANSPORT=cloudflare
export SIMPLETUNER_CF_RELAY_URL=https://simpletuner-relay.your-subdomain.workers.dev
export SIMPLETUNER_CF_RELAY_TOKEN=YOUR_RELAY_WORKER_SECRET
export SIMPLETUNER_WORKER_TOKEN=YOUR_WORKER_TOKEN
simpletuner worker
```

To migrate an existing connected worker between transports without interrupting training, change **Control-plane transport** under **GPU Workers → Configure Worker → Network** and click **Save transport and reconnect**. This saves only the selected transport. Idle workers reconnect immediately. Busy workers finish their active job before switching. A switch to Direct requires a panel address reachable from the worker.

---

## Start a worker from a GPU pool

1. Connect the relay and add its R2 bucket as a storage target for your account. Enable validation media. If automatic R2 publishing is on, also enable checkpoints for the bucket.
2. Open **Cloud → Worker Pools** and choose **Cloudflare** under **Worker transport**, or leave **Platform default** selected if it already shows Cloudflare. This selection applies to the new worker. It leaves the saved pool membership and existing workers unchanged.
3. Add a compatible member. On **Replicate**, choose a published Advanced Trainer version built with the updated Cog predictor. It must expose `worker_relay_url` and `worker_relay_token` alongside `worker_name` and `worker_token`. On **Vast.ai**, add the desired host and use the image setup below.
4. Select **Compare offers**, review the connection and hourly limit, then select **Start paid worker**. Check **Launch history** for the connection and rental status. The scheduler checks the approved transport again after each price refresh. If the inherited default changes before launch, compare offers again.

Both providers receive the worker credential and relay worker secret. Only rent hosts you trust. The relay URL and credentials reach the provider at launch without a tunnel, webhook or inbound orchestrator connection. The scheduler retains the transport choice without saving tokens in launch history.

### Vast.ai image setup

The pinned 5.2.0 container predates relay support. For Cloudflare launches, the server operator can set `SIMPLETUNER_CF_VAST_IMAGE` to a trusted, publicly pullable Linux AMD64 build of this repository's Dockerfile. Use an immutable reference of the form `registry.example.org/team/simpletuner@sha256:<64 lowercase hex digits>` in the orchestrator environment. Verify that the image runs `simpletuner worker --help` with the relay options. Without a compatible image, Cloudflare comparisons exclude Vast.ai offers. Direct rentals keep the standard image.

## API Reference

All routes are mounted under `/api/cloud/providers/cloudflare`:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/settings` | `GET` | Account status, default transport, R2 targets, lifecycle defaults, relay & bridge state |
| `/account` | `PUT` / `DELETE` | Save or clear shared Cloudflare account ID and API token |
| `/test-access` | `POST` | Probe R2, Workers, and Durable Objects API permissions |
| `/transport` | `PUT` | Update platform default worker transport (`direct` or `cloudflare`) |
| `/relay/deploy` | `POST` | Deploy or update the packaged Relay Worker + SQLite Durable Objects |
| `/relay` | `PUT` / `DELETE` | Connect a manual `wrangler`-deployed relay or clear relay config |
| `/relay/health` | `POST` | Run end-to-end health and auth check against the relay |
| `/relay/rotate-tokens` | `POST` | Rotate relay secrets and redeploy a Cloudflare-managed relay |
| `/storage/lifecycle` | `PUT` | Save validation retention/R2 defaults and optionally apply the `validations/` R2 lifecycle rule |
| `/jobs/{job_id}/validations` | `GET` | Fetch durable `JobDO` validation manifests with R2 media URLs |
| `/media/{key}` | `GET` | Redirect an authorized viewer to a signed R2 URL with byte-range support |

## See Also

- [Worker Orchestration](../server/WORKERS.md)
- [Cloud Training Overview](README.md)
- [Docker Worker Setup](../../DOCKER.md#run-the-image-as-a-gpu-worker)
