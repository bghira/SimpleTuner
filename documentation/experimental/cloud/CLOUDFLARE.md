# Cloudflare Integration (Workers Relay & R2)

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
- **R2 for binary data:** Validation images, videos, and audio upload directly to `validations/<job_id>/step-<step>/<delivery_id>/<filename>` via the relay's zero-buffer R2 proxy (with `Accept-Ranges: bytes` and `206 Partial Content` support), keeping galleries and `review_validation_images` available after ephemeral GPU workers shut down.

---

## Cloud → Cloudflare Tab

Open **Cloud → Cloudflare** in the WebUI. The panel organizes all Cloudflare settings into four sub-tabs:

### 1. Overview & Platform Transport Default

- **Cloudflare account credentials:** Connect your 32-character Cloudflare Account ID and scoped API token once. The encrypted credential is shared across R2 bucket management, Workers/Durable Objects relay deployment, and Remote Access.
- **Capability probe:** **Test access** checks R2, Workers, and Durable Objects permissions on the configured token.
- **Platform default worker transport:** Choose between:
  - **Direct (HTTP / SSE)** (default)
  - **Cloudflare Relay (Workers + Durable Objects)**
- Changing the platform default never interrupts active workers. Workers set to **Inherit platform default** adopt the change at their next idle/reconnect boundary; workers explicitly pinned to **Direct** or **Cloudflare** keep their override.

### 2. Storage (R2)

- List R2 buckets by jurisdiction (`default`, `eu`, `us`, `fedramp`), create new buckets, and provision bucket-scoped S3 publishing targets linked with the existing storage destinations.
- **Validation media retention:** Set retention days (`0` to keep indefinitely, `1–3650` days to auto-expire) and click **Apply R2 lifecycle rule** to apply an R2 lifecycle expiration rule scoped strictly to prefix `validations/` so published checkpoints and adapters are untouched.
- **Default R2 checkpoint publishing:** When enabled (default), newly created Cloudflare-transport workers with no explicit output destination automatically select your matching R2 publishing target.

### 3. Relay (Durable Objects)

- **Deploy to Cloudflare:** Deploys the packaged Worker + SQLite Durable Objects (`simpletuner/cloudflare_relay/`) directly via the Cloudflare Workers API (applying the initial `new_sqlite_classes` migration on first deploy and optionally binding your R2 bucket as `ARTIFACTS`), generates random `ORCHESTRATOR_TOKEN` and `WORKER_SECRET` secrets, and stores them encrypted in the user credential vault.
- **Connect an existing `wrangler`-deployed relay:** You can alternatively deploy `simpletuner/cloudflare_relay/` yourself with Wrangler (`wrangler deploy` + `wrangler secret put ORCHESTRATOR_TOKEN` / `WORKER_SECRET`) and save the HTTPS URL and secrets manually.
- **Test relay health:** Verifies `/health`, orchestrator token auth, connected worker count, and R2 binding status.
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

If the worker's effective transport is `cloudflare` and a relay is configured, the generated enrollment command includes `--transport cloudflare`, `--relay-url`, and `--relay-token`:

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

To migrate an existing connected worker between transports without interrupting training, change **Control-plane transport** under **GPU Workers → Configure Worker → Network** and click **Reconnect on new transport when idle**. Idle workers reconnect immediately; busy workers finish their active job before switching.

---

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
| `/media/{key}` | `GET` | Proxy Range-capable (`200`/`206`) R2 validation media streams |

## See Also

- [Worker Orchestration](../server/WORKERS.md)
- [Cloud Training Overview](README.md)
- [Docker Worker Setup](../../DOCKER.md#run-the-image-as-a-gpu-worker)
