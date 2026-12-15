# 企业部署指南

本文介绍在多用户环境中部署 SimpleTuner，涵盖认证、审批流程与配额管理。

## 1. 部署与基础设施

### 配置方式

大多数企业功能可以通过 **Web UI**（Administration 面板）或 **REST API** 配置。少数基础设施级别的设置需要配置文件或环境变量。

| 功能 | Web UI | API | 配置文件 |
|---------|--------|-----|-------------|
| OIDC/LDAP 提供方 | ✓ | ✓ | ✓ |
| 用户与角色 | ✓ | ✓ | |
| 审批规则 | ✓ | ✓ | |
| 配额 | ✓ | ✓ | |
| 通知 | ✓ | ✓ | |
| 网络绕过（可信代理） | | | ✓ |
| 后台任务轮询 | | | ✓ |
| TLS 设置 | | | ✓ |

**配置文件**（`simpletuner-enterprise.yaml` 或 `.json`）仅用于必须在启动时确定的基础设施设置。SimpleTuner 按以下顺序查找：

1. `$SIMPLETUNER_ENTERPRISE_CONFIG`（环境变量）
2. `./simpletuner-enterprise.yaml`（当前目录）
3. `~/.config/simpletuner/enterprise.yaml`
4. `/etc/simpletuner/enterprise.yaml`

配置文件支持 `${VAR}` 语法的环境变量插值。

### 快速开始清单

1. 使用 `simpletuner server` 启动 SimpleTuner。
2. 打开 **Administration → Manage Users** 配置用户和登录方式。在 **Administration → Quotas** 中设置配额。
3.  **健康检查**（生产环境）：
    *   存活检查：`GET /api/cloud/health/live`（200 OK）
    *   就绪检查：`GET /api/cloud/health/ready`（200 OK）
    *   检查 Replicate 连通性：`GET /api/cloud/health?include_replicate=true`

### 网络安全与认证绕过

<details>
<summary>配置可信代理与内部网络绕过（需配置文件）</summary>

在企业环境（VPN、私有 VPC）中，可能需要信任内部流量或将认证交给网关。

**simpletuner-enterprise.yaml:**

```yaml
network:
  # 信任负载均衡头部（如 AWS ALB、Nginx）
  trust_proxy_headers: true
  trusted_proxies:
    - "10.0.0.0/8"
    - "192.168.0.0/16"

  # 可选：信任特定内部网段绕过登录
  bypass_auth_for_internal: true
  internal_networks:
    - "10.10.0.0/16"  # VPN 客户端

auth:
  # 健康检查始终不需要认证
  bypass_paths:
    - "/health"
    - "/api/cloud/health"
    - "/api/cloud/metrics/prometheus"
```

</details>

### 负载均衡与 TLS 配置

SimpleTuner 预期由上游反向代理进行 TLS 终止。

<details>
<summary>nginx 反向代理示例</summary>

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

        # WebSocket 支持（实时日志/SSE）
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 86400;
    }
}
```

</details>

### 可观测性（Prometheus 与日志）

**指标：**
抓取 `GET /api/cloud/metrics/prometheus` 获取运维指标。
*   `simpletuner_jobs_active`: 当前队列深度
*   `simpletuner_cost_usd_total` — 过去 30 天的支出（美元，仪表型指标）。
*   `simpletuner_uptime_seconds`: 运行时长

**日志：**
设置 `SIMPLETUNER_LOG_FORMAT=json` 便于接入 Splunk/Datadog/ELK。

<details>
<summary>数据保留配置</summary>

通过环境变量设置合规要求的保留期限：

| 变量 | 默认值 | 描述 |
|----------|---------|-------------|
| `SIMPLETUNER_JOB_RETENTION_DAYS` | 90 | 已完成任务保留天数 |
| `SIMPLETUNER_AUDIT_RETENTION_DAYS` | 90 | 审计日志保留天数 |

```bash
# SOC 2 / HIPAA：保留 1 年
export SIMPLETUNER_JOB_RETENTION_DAYS=365
export SIMPLETUNER_AUDIT_RETENTION_DAYS=365

# 禁用自动清理（手动管理）
export SIMPLETUNER_JOB_RETENTION_DAYS=0
```

设置为 `0` 将禁用自动清理。清理任务每日运行。

</details>

---


## 2. 身份与访问管理（SSO）

SimpleTuner 支持 OIDC（OpenID Connect）和 LDAP，可与 Okta、Azure AD、Keycloak、Active Directory 集成。

### 配置提供方

**Web UI：** 进入 **Administration → Manage Users → Auth Providers** 添加并配置。

**API：** curl 示例见 [API Cookbook](#4-api-cookbook)。

<details>
<summary>通过配置文件（IaC/GitOps）</summary>

在 `simpletuner-enterprise.yaml` 中添加：

```yaml
oidc:
  enabled: true
  provider: "okta"  # 或 "azure_ad", "google"

  client_id: "0oa1234567890abcdef"
  client_secret: "${OIDC_CLIENT_SECRET}"
  issuer_url: "https://your-org.okta.com/oauth2/default"

  scopes: ["openid", "email", "profile", "groups"]

  # 将身份提供方组映射到 SimpleTuner 角色
  role_mapping:
    claim: "groups"
    admin_groups: ["ML-Platform-Admins"]
    user_groups: ["ML-Researchers"]
```

</details>

<details>
<summary>跨 Worker 的 OAuth State 校验</summary>

在多 Worker 部署（例如负载均衡后的多 Gunicorn Worker）中，OIDC 的 OAuth state 校验必须跨 Worker 生效。SimpleTuner 通过将 OAuth state 存入数据库自动支持。

**工作机制：**

1. **State 生成**：用户发起 OIDC 登录时生成加密随机的 state token，并将提供方名、重定向 URI 与 10 分钟过期信息写入数据库。

2. **State 校验**：回调可能落到不同 Worker，系统会从数据库读取 state 并原子性消费（一次性）。

3. **清理**：过期 state 在正常运行中自动清理。

无需额外配置。OAuth state 与任务和用户共用同一数据库。

**排查 “Invalid OAuth state” 错误：**
1. 确认回调在登录发起后 10 分钟内到达
2. 确认所有 Worker 使用同一个数据库路径
3. 检查数据库写权限
4. 查看日志中是否有 “Failed to store OAuth state”

</details>

### 用户管理与角色

SimpleTuner 采用层级角色系统。用户可通过 `GET/POST /api/users` 管理。

| 角色 | 优先级 | 描述 |
|------|----------|-------------|
| **Viewer** | 0 | 只读访问任务历史与日志。 |
| **Researcher** | 10 | 标准访问。可提交任务并管理自己的 API Key。 |
| **Lead** | 50 | 可审批待处理任务并查看团队资源使用。 |
| **Admin** | 100 | 全部权限，包括用户管理与规则配置。 |

---


## 3. 治理与运维

### 审批流程

已认证用户通过 `POST /api/cloud/jobs/submit` 提交的 Replicate 任务若命中规则或 `require_approval` 配额，响应会包含 `status: "pending_approval"`。SimpleTuner 会加密提交的数据并等待审批，最长 24 小时。等待期间不会启动预测，也不会占用并发名额。

其他有权限的审核人可在**Job Queue → Approvals**中或通过以下 API 处理请求。超额申请需要管理员审批。批准时会重新检查提交者权限、价格、硬件、配额和共享预算。估价上涨需要重新审批。拒绝或过期的请求不会启动任务。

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
<summary>审批规则引擎</summary>

规则引擎按优先级评估任务提交，首条匹配规则触发审批要求。

**可用条件：**

| 条件 | 描述 |
|-----------|-------------|
| `cost_exceeds` | 预计成本超过阈值（USD）触发 |
| `hardware_type` | 匹配硬件类型（glob 模式） |
| `daily_jobs_exceed` | 用户每日任务数超过阈值触发 |
| `first_job` | 用户首次任务触发 |
| `config_pattern` | 匹配配置名称模式 |
| `provider` | 匹配指定提供方 |
| `user_level` | 用户不具备指定级别时匹配 |

**示例：超过 $50 的任务需要审批**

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

规则可通过 `exempt_levels` 允许某些用户免审，也可用 `applies_to_provider`/`applies_to_level` 限定范围。

</details>

请用 Web 界面、CLI 或 API 审批。回复邮件不能授权启动任务。Vast.ai 创建或唤醒工作节点、购买存储卷时会单独检查支出。诊断 Webhook 时请使用直接测试。Replicate 外部测试可能产生费用，要求拥有 `job.submit` 权限、配置 `hardware_info.cpu.cost_per_second` 并且无需审批即可支出。

工作节点重试（`POST /api/cloud/jobs/{job_id}/retry`）由工作节点调度器处理。通过提交 API 重新提交 Replicate 任务时适用与新提交相同的审批规则。更换键之前请阅读[重试说明](../cloud/IDEMPOTENCY_AND_QUOTAS.md)。

### 任务队列与并发

调度器管理资源的公平使用。详见 [专用文档](../../JOB_QUEUE.md)。

*   **优先级:** Admin > Lead > Researcher > Viewer
*   **并发限制:** 全局与用户级别
    *   UI 更新：**Job Queue → Scheduler → Limits**（仅管理员）
    *   API 更新：`POST /api/queue/concurrency`，例如 `{"max_concurrent": 10, "user_max_concurrent": 3}`

### 任务状态轮询（无需 Webhook）

对于无法公开 Webhook 的安全环境，SimpleTuner 提供后台轮询器。

在 `simpletuner-enterprise.yaml` 中添加：

```yaml
background:
  job_status_polling:
    enabled: true
    interval_seconds: 30
```

该服务每 30 秒调用提供方 API，更新本地数据库并通过 SSE 向 UI 发送实时事件。

### API Key 轮换

安全管理云提供方凭据。轮换脚本与提供方细节请参见 **API Cookbook** 与 [Cloud Training](../cloud/README.md)。

---


## 4. API Cookbook

<details>
<summary>OIDC/LDAP 配置示例</summary>

**Keycloak（OIDC）：**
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

**LDAP / Active Directory：**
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
<summary>用户管理示例</summary>

**创建 Researcher：**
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

**授予自定义权限：**
```bash
curl -X POST http://localhost:8001/api/users/123/permissions \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"permission_name": "admin.approve", "granted": true}'
```

</details>

<details>
<summary>凭据管理</summary>

SimpleTuner 提供 API 凭据的生命周期管理，用于跟踪、轮换与审计。

**凭据解析顺序：** 提交任务时，先检查用户级凭据，再回退到全局凭据（环境变量）。

| 场景 | 用户级 | 全局 | 行为 |
|----------|--------|--------|----------|
| **组织共享 Key** | ❌ | ✅ | 所有人共享组织 API Key |
| **BYOK** | ✅ | ❌ | 用户提供自己的 Key |
| **混合** | 部分 | ✅ | 有 Key 的用户用自己的，其他用全局 |

**轮换：** **Administration → Manage Users → Users** → 用户 → **Cloud Provider Credentials** → **Rotate**。超过 90 天的凭据会显示警告标记。

</details>

#### 外部编排 {#external-orchestration-airflow}

<details>
<summary>Airflow 示例</summary>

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


## 5. 故障排查

**健康检查失败**
*   `503 Service Unavailable`：检查数据库连接。
*   `Degraded`：通常表示某个可选组件（如云提供方 API）不可达或未配置。

**认证问题**
*   **OIDC 重定向循环：** 确认 `issuer_url` 完全匹配（尾部斜杠很重要）。
*   **内部认证绕过：** 查看日志中是否有 “Auth bypassed for IP...”，并确认负载均衡传递正确的 `X-Real-IP`。

**任务更新停滞**
*   若 Webhook 被阻止，确保在 `simpletuner-enterprise.yaml` 中启用 **Job Status Polling**。
*   查看 `GET /api/cloud/metrics/prometheus` 中的 `simpletuner_jobs_active`。

**指标缺失**
*   确认 Prometheus 抓取 `/api/cloud/metrics/prometheus` 而不仅是 `/metrics`。

---


## 6. 组织与团队配额

SimpleTuner 支持层级组织与团队，以及上限式配额（ceiling）。

### 层级结构

```
Organization (quota ceiling)
    └── Team (quota ceiling, bounded by org)
         └── User (limit, bounded by team and org)
```

### 上限模型

每种配额依次采用用户设置、适用角色中优先级最高的设置、全局默认值。组织和团队上限按**每位成员**跨提供商计算。所有阻止规则均有效。例如，警告阈值为 10 美元，所属团队的阻止上限分别为 20 和 80 美元，则达到 10 美元时警告，超过 20 美元的支出会被拒绝。设置高于组织上限的团队上限会返回 HTTP 400。只有组织能设置 `local_gpus`，按共享数量执行 `block`。

Replicate 和 Vast.ai 各有一个所有用户共享的美元预算，周期为最近 24 小时、7 天或 30 天。准入检查计入预留金额。Replicate 采用过去 90 天相同硬件配置下已完成任务的平均时长，无历史记录时预留 1 分钟。租赁也预留 1 分钟。日图将已完成任务的费用计入完成当天（UTC），并按天拆分计费区间。长时间运行和账单延迟可能导致超支。

<details>
<summary>API 示例</summary>

**创建组织：**
```bash
curl -X POST http://localhost:8001/api/orgs \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "ML Research", "slug": "ml-research"}'
```

**设置组织配额上限：**
```bash
curl -X POST http://localhost:8001/api/orgs/1/quotas \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"quota_type": "concurrent_jobs", "limit_value": 100, "action": "block"}'
```

**创建团队：**
```bash
curl -X POST http://localhost:8001/api/orgs/1/teams \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "NLP Team", "slug": "nlp"}'
```

**将用户加入团队：**
```bash
curl -X POST http://localhost:8001/api/orgs/1/teams/1/members \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 123, "role": "member"}'
```

</details>

### 配额与成本上限动作

`warn` 和 `notify` 允许新支出，`block` 会拒绝新支出。除非管理员在阻止型提供商限额上单独启用 `cost_limit_stop_running`，否则正在运行的任务会继续。停止可能丢失进度，存储费用也可能继续产生。只有配额支持 `require_approval`。无法申请审批的操作若超过此费用配额，购买会被拒绝。

请配置通知渠道和接收偏好。服务器约每 30 秒检查一次，达到 80% 时预警，达到 100% 时报告已达上限。成功送达后，仅在用量回落又再次上升时重复通知。管理员也需要订阅对应事件。提供商预警按已发生的支出计算，因此预留金额可能在预警前就阻止购买。

<details>
<summary>成本上限配置</summary>

在 **Cloud → Replicate → Manage limit**、**Cloud → Vast.ai → Configuration** 或通过提供商配置 API 设置共享费用上限。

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

查询状态：`GET /api/cloud/cost-limit/status?provider=replicate` / `GET /api/cloud/cost-limit/status?provider=vast`

</details>

---


## 7. 限制

### 工作流/流水线任务（DAG）

SimpleTuner 不支持任务依赖或多步骤工作流（一个任务输出作为另一个任务输入）。每个云任务都是独立的。

**建议：** 使用 Airflow、Prefect、Dagster 等外部编排工具通过 REST API 串联任务。见上方 [Airflow 示例](#external-orchestration-airflow)。

### 恢复训练

计划停止托管工作节点上的任务前，请[请求持久检查点](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint)。等待保存成功的回执，并确认替代节点能读取完整的检查点。将 `resume_from_checkpoint` 设置为该检查点的 URI，并使用相同的模型、数据集配置和训练拓扑启动替代节点。如果任务已经中断，请使用中断前保存的完整检查点。

直接提交给 Replicate 的任务彼此独立。运行停止后，请使用兼容的训练配置和新任务可访问的完整检查点，显式提交新任务。自动故障转移和检查点恢复需要额外的编排。

<details>
<summary>UI 功能参考</summary>

| 功能 | UI 位置 | API |
|---------|-------------|-----|
| 组织与团队 | Administration → Manage Users → Orgs | `/api/orgs` |
| 配额 | Administration → Quotas | `/api/quotas`, `/api/orgs/{id}/quotas`, `/api/orgs/{id}/teams/{team_id}/quotas` |
| OIDC/LDAP | Administration → Manage Users → Auth Providers | `/api/auth/external/providers` |
| 用户 | Administration → Manage Users → Users | `/api/users` |
| 审计日志 | Sidebar → Audit Log | `/api/audit` |
| 队列 | Job Queue → Scheduler → Limits | `/api/queue/concurrency` |
| 审批 | Job Queue → Approvals | `/api/approvals/requests` |

当未配置认证（单用户模式）或用户具备管理员权限时才会显示 Administration 区域。

</details>

<details>
<summary>企业版引导流程</summary>

Admin 面板包含引导式流程，按顺序协助配置认证、组织、团队、配额与凭据。

| 步骤 | 功能 |
|------|---------|
| 1 | 认证（OIDC/LDAP） |
| 2 | 组织 |
| 3 | 团队 |
| 4 | 配额 |
| 5 | 凭据 |

每一步可完成或跳过，状态保存在浏览器 localStorage。

</details>

---


## 8. 通知系统

SimpleTuner 提供多通道通知，用于任务状态、审批、配额与系统事件。

| 渠道 | 用途 |
|---------|----------|
| **Email** | 审批请求、任务完成（SMTP） |
| **Webhook** | CI/CD 集成（JSON + HMAC 签名） |
| **Slack** | 团队通知（Incoming Webhook） |

通过 **Administration → Notifications** 或 API 配置。

<details>
<summary>事件类型</summary>

| 分类 | 事件 |
|----------|--------|
| Approval | `approval.required`, `approval.granted`, `approval.rejected`, `approval.expired` |
| Job | `job.submitted`, `job.started`, `job.completed`, `job.failed`, `job.cancelled` |
| Quota | `quota.warning`, `quota.exceeded`, `cost.warning`, `cost.exceeded` |
| System | `system.provider_error`, `system.provider_degraded`, `system.webhook_failure` |
| Auth | `auth.login_failure`, `auth.new_device` |

</details>

<details>
<summary>渠道配置示例</summary>

**Email：**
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

**Slack：**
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

**Webhook：** 负载使用 HMAC-SHA256 签名（`X-SimpleTuner-Signature` 头）。

</details>

---


## 9. 资源规则

资源规则通过 glob 模式对配置、硬件类型与输出路径进行细粒度访问控制。

| 类型 | 示例模式 |
|------|----------------|
| `config` | `team-x-*`, `production-*` |
| `hardware` | `gpu-a100*`, `*-80gb` |
| `provider` | `replicate`, `runpod` |

规则使用 **allow/deny** 动作，采用“最宽松规则优先”的逻辑。通过 **Administration → Manage Users → Rules** 配置。

<details>
<summary>规则示例</summary>

**团队隔离：** Researcher 只能使用以 “team-x-” 开头的配置
```
Level: researcher
Rules:
  - config: "team-x-*" → allow
  - config: "*" → deny
```

**硬件限制：** Researcher 限制为 T4/V100，Lead 可使用任意硬件
```
Level: researcher → hardware: "gpu-t4*" allow, "gpu-v100*" allow
Level: lead → hardware: "*" allow
```

</details>

---


## 10. 权限矩阵

<details>
<summary>完整权限矩阵</summary>

### 任务权限

| 权限 | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `job.submit` | | ✓ | ✓ | ✓ |
| `job.view.own` | ✓ | ✓ | ✓ | ✓ |
| `job.view.all` | | | ✓ | ✓ |
| `job.cancel.own` | | ✓ | ✓ | ✓ |
| `job.cancel.all` | | | | ✓ |
| `job.priority.high` | | | ✓ | ✓ |
| `job.bypass.queue` | | | | ✓ |
| `job.bypass.approval` | | | | ✓ |

### 配置权限

| 权限 | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `config.view` | ✓ | ✓ | ✓ | ✓ |
| `config.create` | | ✓ | ✓ | ✓ |
| `config.edit.own` | | ✓ | ✓ | ✓ |
| `config.edit.all` | | | | ✓ |

### 管理权限

| 权限 | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `admin.users` | | | | ✓ |
| `admin.approve` | | | ✓ | ✓ |
| `admin.audit` | | | ✓ | ✓ |
| `admin.config` | | | | ✓ |
| `queue.approve` | | | ✓ | ✓ |
| `queue.manage` | | | | ✓ |

### 组织/团队权限

| 权限 | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `org.view` | | | ✓ | ✓ |
| `org.create` | | | | ✓ |
| `team.view` | | | ✓ | ✓ |
| `team.create` | | | ✓ | ✓ |
| `team.manage.members` | | | ✓ | ✓ |

</details>

**权限覆盖：** 可在 **Administration → Manage Users → Users → Permission Overrides** 为用户单独授予或拒绝权限。
