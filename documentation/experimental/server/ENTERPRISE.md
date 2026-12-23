# Enterprise Guide

This document covers deploying SimpleTuner in multi-user environments with authentication, approval workflows, and quota management.

## 1. Deployment & Infrastructure

### Configuration Methods

Most enterprise features can be configured via the **Web UI** (Administration panel) or **REST API**. A few infrastructure-level settings require a config file or environment variables.

| Feature | Web UI | API | Config File |
|---------|--------|-----|-------------|
| OIDC/LDAP providers | ✓ | ✓ | ✓ |
| Users & roles | ✓ | ✓ | |
| Approval rules | ✓ | ✓ | |
| Quotas | ✓ | ✓ | |
| Notifications | ✓ | ✓ | |
| Network bypass (trusted proxies) | | | ✓ |
| Background job polling | | | ✓ |
| TLS settings | | | ✓ |

**Config file** (`simpletuner-enterprise.yaml` or `.json`) is only needed for infrastructure settings that must be known at startup. SimpleTuner searches these locations:

1. `$SIMPLETUNER_ENTERPRISE_CONFIG` (environment variable)
2. `./simpletuner-enterprise.yaml` (current directory)
3. `~/.config/simpletuner/enterprise.yaml`
4. `/etc/simpletuner/enterprise.yaml`

The file supports environment variable interpolation with `${VAR}` syntax.

### Quick Start Checklist

1. Start SimpleTuner with `simpletuner server`.
2. Open **Administration → Manage Users** to configure users and sign-in. Set quotas in **Administration → Quotas**.
3.  **Health Checks** (for production):
    *   Liveness: `GET /api/cloud/health/live` (200 OK)
    *   Readiness: `GET /api/cloud/health/ready` (200 OK)
    *   Replicate connectivity: `GET /api/cloud/health?include_replicate=true`

### Network Security & Authentication Bypass

<details>
<summary>Configuring trusted proxies and internal network bypass (config file required)</summary>

In corporate environments (VPNs, private VPCs), you may want to trust internal traffic or offload authentication to a gateway.

**simpletuner-enterprise.yaml:**

```yaml
network:
  # Trust headers from your load balancer (e.g., AWS ALB, Nginx)
  trust_proxy_headers: true
  trusted_proxies:
    - "10.0.0.0/8"
    - "192.168.0.0/16"

  # Optional: Trust specific internal subnets to bypass login
  bypass_auth_for_internal: true
  internal_networks:
    - "10.10.0.0/16"  # VPN Clients

auth:
  # Always allow health checks without auth
  bypass_paths:
    - "/health"
    - "/api/cloud/health"
    - "/api/cloud/metrics/prometheus"
```

</details>

### Load Balancer & TLS Configuration

SimpleTuner expects an upstream reverse proxy for TLS termination.

<details>
<summary>nginx reverse proxy example</summary>

```nginx
server {
    listen 443 ssl http2;
    server_name trainer.internal;

    ssl_certificate /etc/ssl/certs/simpletuner.crt;
    ssl_certificate_key /etc/ssl/private/simpletuner.key;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket support for real-time logs/SSE
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 86400;
    }
}
```

</details>

### Observability (Prometheus & Logging)

**Metrics:**
Scrape `GET /api/cloud/metrics/prometheus` for operational insights.
*   `simpletuner_jobs_active`: Current queue depth.
*   `simpletuner_cost_usd_total` — Rolling 30-day spend in USD (gauge).
*   `simpletuner_uptime_seconds`: Availability.

**Logging:**
Set `SIMPLETUNER_LOG_FORMAT=json` for ingestion into Splunk/Datadog/ELK.

<details>
<summary>Data Retention Configuration</summary>

Configure retention periods for compliance requirements via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `SIMPLETUNER_JOB_RETENTION_DAYS` | 90 | Days to retain completed job records |
| `SIMPLETUNER_AUDIT_RETENTION_DAYS` | 90 | Days to retain audit log entries |

```bash
# SOC 2 / HIPAA: 1 year retention
export SIMPLETUNER_JOB_RETENTION_DAYS=365
export SIMPLETUNER_AUDIT_RETENTION_DAYS=365

# Disable automatic cleanup (manual management)
export SIMPLETUNER_JOB_RETENTION_DAYS=0
```

Setting to `0` disables automatic cleanup. Cleanup runs daily.

</details>

---


## 2. Identity & Access Management (SSO)

SimpleTuner supports OIDC (OpenID Connect) and LDAP for SSO with Okta, Azure AD, Keycloak, and Active Directory.

### Configuring Providers

**Via Web UI:** Navigate to **Administration → Manage Users → Auth Providers** to add and configure providers.

**Via API:** See the [API Cookbook](#4-api-cookbook) for curl examples.

<details>
<summary>Via config file (for IaC/GitOps workflows)</summary>

Add to your `simpletuner-enterprise.yaml`:

```yaml
oidc:
  enabled: true
  provider: "okta"  # or "azure_ad", "google"

  client_id: "0oa1234567890abcdef"
  client_secret: "${OIDC_CLIENT_SECRET}"
  issuer_url: "https://your-org.okta.com/oauth2/default"

  scopes: ["openid", "email", "profile", "groups"]

  # Map Identity Provider groups to SimpleTuner Roles
  role_mapping:
    claim: "groups"
    admin_groups: ["ML-Platform-Admins"]
    user_groups: ["ML-Researchers"]
```

</details>

<details>
<summary>Cross-Worker OAuth State Validation</summary>

When using OIDC authentication in multi-worker deployments (e.g., behind a load balancer with multiple Gunicorn workers), OAuth state validation must work across all workers. SimpleTuner handles this automatically by storing OAuth state in the database.

**How it works:**

1. **State Generation**: When a user initiates OIDC login, a cryptographically random state token is generated and stored in the database with the provider name, redirect URI, and a 10-minute expiration.

2. **State Validation**: When the callback arrives (potentially to a different worker), the state is looked up and atomically consumed (single-use).

3. **Cleanup**: Expired states are automatically purged during normal operations.

No additional configuration is needed. OAuth state storage uses the same database as jobs and users.

**Troubleshooting "Invalid OAuth state" errors:**
1. Check if the callback arrived within 10 minutes of login initiation
2. Verify all workers share the same database path
3. Check database write permissions
4. Look for "Failed to store OAuth state" errors in logs

</details>

### User Management & Roles

SimpleTuner uses a hierarchical role system. Users can be managed via `GET/POST /api/users`.

| Role | Priority | Description |
|------|----------|-------------|
| **Viewer** | 0 | Read-only access to job history and logs. |
| **Researcher** | 10 | Standard access. Can submit jobs and manage their own API keys. |
| **Lead** | 50 | Can approve pending jobs and view team resource usage. |
| **Admin** | 100 | Full system access, including user management and rule configuration. |

---


## 3. Governance & Operations

### Approval Workflows

When an authenticated Replicate submission to `POST /api/cloud/jobs/submit` matches a rule or a `require_approval` quota, the response has `status: "pending_approval"`. SimpleTuner encrypts the submitted inputs and holds the request for up to 24 hours. No prediction runs and no concurrency slot stays reserved while it waits.

A different authorized reviewer can use **Job Queue → Approvals** or the API below. Quota exceptions require an administrator. Approval rechecks the submitter’s permissions, price, hardware, quotas and shared budget. A higher estimate requires a new review. Rejection or expiry ends the request without a launch.

```http
GET /api/approvals/requests?pending_only=true

POST /api/approvals/requests/{id}/approve
Content-Type: application/json

{}

POST /api/approvals/requests/{id}/reject
Content-Type: application/json

{"reason": "Over budget"}
```

<details>
<summary>Approval Rules Engine</summary>

The rules engine evaluates job submissions against configured rules. Rules are processed in priority order; the first matching rule triggers the approval requirement.

**Available Rule Conditions:**

| Condition | Description |
|-----------|-------------|
| `cost_exceeds` | Triggers when estimated cost exceeds threshold (USD) |
| `hardware_type` | Matches hardware type (glob pattern, e.g., `a100*`) |
| `daily_jobs_exceed` | Triggers when user's daily job count exceeds threshold |
| `first_job` | Triggers for a user's very first job |
| `config_pattern` | Matches config name patterns |
| `provider` | Matches specific provider name |
| `user_level` | Matches when the user lacks the named level |

**Example: Require approval for jobs over $50:**

```bash
curl -X POST http://localhost:8001/api/approvals/rules \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "high_cost",
    "condition": "cost_exceeds",
    "threshold": "50",
    "required_approver_level": "lead",
    "exempt_levels": ["admin"]
  }'
```

Rules can specify `exempt_levels` to allow certain users to bypass approval, and `applies_to_provider`/`applies_to_level` to scope rules.

</details>

Use the Web UI, CLI or API to decide requests. Email replies cannot authorize a launch. Vast.ai worker creation, wake and volume purchases go through spending checks outside this workflow. For webhook diagnostics use the direct test. The external Replicate test can cost money and requires `job.submit`, a configured `hardware_info.cpu.cost_per_second` and permission to spend without approval.

A worker retry (`POST /api/cloud/jobs/{job_id}/retry`) uses the worker scheduler. A Replicate retry through the submission API uses the same approval rules as a new submission. See [retry behavior](../cloud/IDEMPOTENCY_AND_QUOTAS.md) before changing keys.

### Job Queue & Concurrency

The scheduler manages fair usage of resources. See its [dedicated documentation](../../JOB_QUEUE.md) for details.

*   **Priority:** Admins > Leads > Researchers > Viewers.
*   **Concurrency:** Limits are enforced globally and per-user.
    *   Update limits via UI: **Job Queue → Scheduler → Limits** (admin only)
    *   Update limits via API: `POST /api/queue/concurrency` with `{"max_concurrent": 10, "user_max_concurrent": 3}`

### Job Status Polling (No Webhooks Required)

For secure environments where public webhooks are impossible, SimpleTuner includes a background poller.

Add to `simpletuner-enterprise.yaml`:

```yaml
background:
  job_status_polling:
    enabled: true
    interval_seconds: 30
```

This service queries the provider API every 30s and updates the local database, emitting real-time events to the UI via SSE.

### API Key Rotation

Securely manage cloud provider credentials. See **API Cookbook** for rotation scripts and provider-specific details in the [Cloud Training documentation](../cloud/README.md).

---


## 4. API Cookbook

<details>
<summary>OIDC/LDAP Configuration Examples</summary>

**Keycloak (OIDC):**
```bash
curl -X POST http://localhost:8001/api/auth/external/providers \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "keycloak",
    "provider_type": "oidc",
    "enabled": true,
    "config": {
      "issuer": "https://keycloak.example.com/realms/ml-training",
      "client_id": "simpletuner",
      "client_secret": "your-client-secret",
      "scopes": ["openid", "email", "profile", "roles"],
      "roles_claim": "realm_access.roles"
    }
  }'
```

**LDAP / Active Directory:**
```bash
curl -X POST http://localhost:8001/api/auth/external/providers \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "corporate-ad",
    "provider_type": "ldap",
    "enabled": true,
    "level_mapping": {
      "CN=ML-Admins,OU=Groups,DC=corp,DC=com": ["admin"]
    },
    "config": {
      "server": "ldaps://ldap.corp.com:636",
      "base_dn": "DC=corp,DC=com",
      "bind_dn": "CN=svc-simpletuner,OU=Service Accounts,DC=corp,DC=com",
      "bind_password": "service-account-password",
      "user_search_filter": "(sAMAccountName={username})",
      "use_ssl": true
    }
  }'
```

</details>

<details>
<summary>User Administration Examples</summary>

**Create a Researcher:**
```bash
curl -X POST http://localhost:8001/api/users \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "email": "researcher@company.com",
    "username": "jsmith",
    "password": "secure_password_123",
    "level_names": ["researcher"]
  }'
```

**Grant Custom Permission:**
```bash
curl -X POST http://localhost:8001/api/users/123/permissions \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"permission_name": "admin.approve", "granted": true}'
```

</details>

<details>
<summary>Credential Management</summary>

SimpleTuner includes credential lifecycle management for tracking, rotating, and auditing API credentials.

**Credential Resolution:** When submitting jobs, SimpleTuner checks per-user credentials first, then falls back to global credentials (environment variables).

| Scenario | Per-User | Global | Behavior |
|----------|----------|--------|----------|
| **Shared org key** | ❌ | ✅ | All users share the org's API key |
| **BYOK** | ✅ | ❌ | Each user provides their own key |
| **Hybrid** | Some | ✅ | Users with keys use theirs, others use global |

**Rotation:** Navigate to **Administration → Manage Users → Users** → user → **Cloud Provider Credentials** → **Rotate**. Stale credentials (>90 days) display a warning badge.

</details>

#### External Orchestration {#external-orchestration-airflow}

<details>
<summary>Airflow example</summary>

```python
def submit_and_wait(job_config, provider="replicate", **context):
    resp = requests.post(
        "http://localhost:8001/api/cloud/jobs/submit",
        params={"provider": provider},
        json={**job_config, "idempotency_key": context["run_id"]},
        headers={"X-API-Key": TOKEN}
    )
    resp.raise_for_status()
    result = resp.json()
    if not result["success"]:
        raise RuntimeError(result["error"])
    if result["status"] == "pending_approval":
        return result
    job_id = result["job_id"]

    while True:
        status = requests.get(f"http://localhost:8001/api/cloud/jobs/{job_id}", headers={"X-API-Key": TOKEN})
        status.raise_for_status()
        state = status.json()["job"]["status"]
        if state in ("completed", "failed", "cancelled"):
            return status.json()
        time.sleep(30)
```

</details>

---


## 5. Troubleshooting

**Health Check Failures**
*   `503 Service Unavailable`: Check database connectivity.
*   `Degraded`: Usually means an optional component (like a cloud provider API) is unreachable or unconfigured.

**Authentication Issues**
*   **OIDC Redirect Loop:** Verify `issuer_url` matches exactly what the provider expects (trailing slashes matter!).
*   **Internal Auth Bypass:** Check server logs for "Auth bypassed for IP..." to confirm your load balancer is passing the correct `X-Real-IP`.

**Job Updates Stalled**
*   If webhooks are blocked, ensure **Job Status Polling** is enabled in `simpletuner-enterprise.yaml`.
*   Check `GET /api/cloud/metrics/prometheus` for `simpletuner_jobs_active` to see if the internal state thinks jobs are running.

**Missing Metrics**
*   Ensure your Prometheus scraper is configured to hit `/api/cloud/metrics/prometheus` and not just `/metrics`.

---


## 6. Organizations & Team Quotas

SimpleTuner supports hierarchical organizations and teams with ceiling-based quota enforcement.

### Hierarchy

```
Organization (quota ceiling)
    └── Team (quota ceiling, bounded by org)
         └── User (limit, bounded by team and org)
```

### Ceiling Model

For each quota type the user’s own limit takes precedence, followed by the highest-priority applicable role and then the global default. Organization and team ceilings apply to **each member** across providers. Every applicable block still applies. With a warning at $10 and team blocks at $20 and $80, the user gets a warning at $10 and cannot spend past $20. Setting a team ceiling above its organization’s returns HTTP 400. Only the organization can set `local_gpus`, a shared count with action `block`.

Replicate and Vast.ai each have one shared USD budget across all users. Provider periods cover the last 24 hours, 7 days or 30 days. Admission includes reservations. Replicate uses the mean duration of completed jobs on the same profile over 90 days, or one minute without history. Rentals reserve one minute. The daily chart assigns completed job charges to their UTC completion date and splits metered intervals across days. Long runs and delayed bills can exceed the budget.

<details>
<summary>API Examples</summary>

**Create Organization:**
```bash
curl -X POST http://localhost:8001/api/orgs \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "ML Research", "slug": "ml-research"}'
```

**Set Org Quota Ceiling:**
```bash
curl -X POST http://localhost:8001/api/orgs/1/quotas \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"quota_type": "concurrent_jobs", "limit_value": 100, "action": "block"}'
```

**Create Team:**
```bash
curl -X POST http://localhost:8001/api/orgs/1/teams \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "NLP Team", "slug": "nlp"}'
```

**Add User to Team:**
```bash
curl -X POST http://localhost:8001/api/orgs/1/teams/1/members \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 123, "role": "member"}'
```

</details>

### Quota and Cost Limit Actions

`warn` and `notify` allow new spending. `block` refuses new spending. Running work continues unless an administrator separately enables `cost_limit_stop_running` on a blocking provider limit. Stopping can lose progress and storage charges can continue. Only quotas support `require_approval`. If an operation cannot request approval, exceeding that cost quota prevents the purchase.

Configure a channel and notification preferences. About every 30 seconds the server checks for warnings at 80% and overruns at 100%. A delivered alert repeats only after usage drops and rises again. Administrators need a matching subscription. The provider alert uses accrued spend, so reservations can block a purchase before the alert.

<details>
<summary>Cost Limit Configuration</summary>

Set the provider's shared cost limit in **Cloud → Replicate → Manage limit**, **Cloud → Vast.ai → Configuration** or through the provider config API.

```bash
curl -X PUT http://localhost:8001/api/cloud/providers/replicate/config \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "cost_limit_enabled": true,
    "cost_limit_amount": 500.00,
    "cost_limit_period": "monthly",
    "cost_limit_action": "block",
    "cost_limit_stop_running": false
  }'
```

Check status: `GET /api/cloud/cost-limit/status?provider=replicate` / `GET /api/cloud/cost-limit/status?provider=vast`

</details>

---


## 7. Limitations

### Workflow / Pipeline Jobs (DAGs)

SimpleTuner does not support job dependencies or multi-step workflows where one job's output feeds into another. Each cloud job is independent.

**Recommended approach:** Use external orchestration tools like Airflow, Prefect, or Dagster to chain jobs via the REST API. See the [Airflow example](#external-orchestration-airflow) in the API Cookbook above.

### Resuming Training Runs

For a managed worker job, [request a durable checkpoint](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint) before a planned stop. Wait for a successful receipt and check that the replacement can read the complete checkpoint. Set `resume_from_checkpoint` to its URI and launch the replacement with the same model, dataset configuration and training topology. For an interruption that has already happened, use a complete checkpoint saved before the interruption.

Direct Replicate submissions are independent jobs. If a run stops, submit a new job explicitly with a compatible training configuration and a complete checkpoint accessible to the new run. Treat automatic failover and checkpoint restoration as separate orchestration work.

<details>
<summary>UI Feature Reference</summary>

| Feature | UI Location | API |
|---------|-------------|-----|
| Organizations & Teams | Administration → Manage Users → Orgs | `/api/orgs` |
| Quotas | Administration → Quotas | `/api/quotas`, `/api/orgs/{id}/quotas`, `/api/orgs/{id}/teams/{team_id}/quotas` |
| OIDC/LDAP | Administration → Manage Users → Auth Providers | `/api/auth/external/providers` |
| Users | Administration → Manage Users → Users | `/api/users` |
| Audit Logs | Sidebar → Audit Log | `/api/audit` |
| Queue | Job Queue → Scheduler → Limits | `/api/queue/concurrency` |
| Approvals | Job Queue → Approvals | `/api/approvals/requests` |

The Administration section is visible when no auth is configured (single-user mode) or the user has admin privileges.

</details>

<details>
<summary>Enterprise Onboarding Flow</summary>

The Admin panel includes a guided onboarding that helps set up authentication, organizations, teams, quotas, and credentials in order.

| Step | Feature |
|------|---------|
| 1 | Authentication (OIDC/LDAP) |
| 2 | Organization |
| 3 | Teams |
| 4 | Quotas |
| 5 | Credentials |

Each step can be completed or skipped. State persists in browser localStorage.

</details>

---


## 8. Notification System

SimpleTuner includes a multi-channel notification system for job status, approvals, quotas, and system events.

| Channel | Use Case |
|---------|----------|
| **Email** | Approval requests, job completion (SMTP) |
| **Webhook** | CI/CD integration (JSON + HMAC signatures) |
| **Slack** | Team notifications (incoming webhooks) |

Configure via **Administration → Notifications** or API.

<details>
<summary>Event Types</summary>

| Category | Events |
|----------|--------|
| Approval | `approval.required`, `approval.granted`, `approval.rejected`, `approval.expired` |
| Job | `job.submitted`, `job.started`, `job.completed`, `job.failed`, `job.cancelled` |
| Quota | `quota.warning`, `quota.exceeded`, `cost.warning`, `cost.exceeded` |
| System | `system.provider_error`, `system.provider_degraded`, `system.webhook_failure` |
| Auth | `auth.login_failure`, `auth.new_device` |

</details>

<details>
<summary>Channel Configuration Examples</summary>

**Email:**
```bash
curl -X POST http://localhost:8001/api/cloud/notifications/channels \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "channel_type": "email",
    "name": "Primary Email",
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_use_tls": true
  }'
```

**Slack:**
```bash
curl -X POST http://localhost:8001/api/cloud/notifications/channels \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "channel_type": "slack",
    "name": "Training Alerts",
    "webhook_url": "https://hooks.slack.com/services/T00/B00/xxxx"
  }'
```

**Webhook:** Payloads signed with HMAC-SHA256 (`X-SimpleTuner-Signature` header).

</details>

---


## 9. Resource Rules

Resource rules provide fine-grained access control for configs, hardware types, and output paths using glob patterns.

| Type | Example Pattern |
|------|-----------------|
| `config` | `team-x-*`, `production-*` |
| `hardware` | `gpu-a100*`, `*-80gb` |
| `provider` | `replicate`, `runpod` |

Rules use **allow/deny** actions with "most permissive wins" logic. Configure via **Administration → Manage Users → Rules**.

<details>
<summary>Rule Examples</summary>

**Team Isolation:** Researchers can only use configs starting with "team-x-"
```
Level: researcher
Rules:
  - config: "team-x-*" → allow
  - config: "*" → deny
```

**Hardware Restrictions:** Researchers limited to T4/V100, leads can use any hardware
```
Level: researcher → hardware: "gpu-t4*" allow, "gpu-v100*" allow
Level: lead → hardware: "*" allow
```

</details>

---


## 10. Permission Matrix

<details>
<summary>Full Permission Matrix</summary>

### Job Permissions

| Permission | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `job.submit` | | ✓ | ✓ | ✓ |
| `job.view.own` | ✓ | ✓ | ✓ | ✓ |
| `job.view.all` | | | ✓ | ✓ |
| `job.cancel.own` | | ✓ | ✓ | ✓ |
| `job.cancel.all` | | | | ✓ |
| `job.priority.high` | | | ✓ | ✓ |
| `job.bypass.queue` | | | | ✓ |
| `job.bypass.approval` | | | | ✓ |

### Config Permissions

| Permission | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `config.view` | ✓ | ✓ | ✓ | ✓ |
| `config.create` | | ✓ | ✓ | ✓ |
| `config.edit.own` | | ✓ | ✓ | ✓ |
| `config.edit.all` | | | | ✓ |

### Admin Permissions

| Permission | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `admin.users` | | | | ✓ |
| `admin.approve` | | | ✓ | ✓ |
| `admin.audit` | | | ✓ | ✓ |
| `admin.config` | | | | ✓ |
| `queue.approve` | | | ✓ | ✓ |
| `queue.manage` | | | | ✓ |

### Org/Team Permissions

| Permission | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `org.view` | | | ✓ | ✓ |
| `org.create` | | | | ✓ |
| `team.view` | | | ✓ | ✓ |
| `team.create` | | | ✓ | ✓ |
| `team.manage.members` | | | ✓ | ✓ |

</details>

**Permission Overrides:** Individual users can have permissions granted or denied via **Administration → Manage Users → Users → Permission Overrides**.
