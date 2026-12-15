# Replicate 集成

Replicate 是用于运行机器学习模型的云平台。SimpleTuner 使用 Replicate 的 Cog 容器系统在云端 GPU 上运行训练任务。

- **默认模型：** `simpletuner/advanced-trainer-h100`
- **默认 GPU：** H100
- **可选配置：** `h100`, `h100-x2`, `h100-x4`, `h100-x8`, `l40s`, `l40s-x2`, `l40s-x4`, `l40s-x8`

## 快速开始

1. 创建 [Replicate 账号](https://replicate.com/signin) 并获取 [API Token](https://replicate.com/account/api-tokens)
2. 设置环境变量：
   ```bash
   export REPLICATE_API_TOKEN="r8_your_token_here"
   simpletuner server
   ```
3. 在 **Cloud → Replicate** 中，点击插头图标测试 API 连接。完成设置后，在 **Training defaults** 中选择默认 GPU 型号和数量。
4. 选择 **Run → Replicate**。确认已保存的硬件配置，或为本次运行选择其他配置，然后点击 **Continue**。
5. 检查预估费用、要上传的数据集和交付设置。在向导的最后一步点击 **Submit Job**，在 Quick 模式下点击 **Submit**。 SimpleTuner 会先验证所选训练配置，再上传数据。请修正错误后重新提交。如果只有警告，可以继续。

要使用个人密钥，请在 **Cloud → Replicate → Account → My API Credentials** 中选择 **Replicate** 提供商并保存密钥。如果只有一个有效密钥，SimpleTuner 会自动使用它，无论其名称是什么。如果有多个 Replicate 密钥，请将要使用的密钥命名为 `api_token`。没有选定个人密钥时，SimpleTuner 仍可使用服务器的共享令牌。

## 数据流向

| 数据类型 | 目的地 | 保留时间 |
|-----------|-------------|-----------|
| 训练图像 | Replicate 上传服务器（GCP） | 任务完成后删除 |
| 训练配置 | Replicate API | 随任务元数据存储 |
| API Token | 服务器环境变量或 WebUI 的 **Save & Connect** 表单 | 通过表单输入的令牌保存在服务器的密钥文件中 |
| 训练模型 | HuggingFace Hub、S3 或本地 | 由你控制 |
| 任务日志 | Replicate 服务器 | 30 天 |

**上传限制：** Replicate 的文件上传 API 仅支持最多 100 MiB 的归档文件。SimpleTuner 会在打包归档超过该限制时阻止提交。

<details>
<summary>数据路径细节</summary>

1. **上传：** 本地图像 → HTTPS POST → `api.replicate.com`
2. **训练：** Replicate 将数据下载到临时 GPU 实例
3. **输出：** 训练模型 → 你配置的目标
4. **清理：** 任务完成后 Replicate 删除训练数据

更多信息参见 [Replicate 安全文档](https://replicate.com/docs/reference/security)。

</details>

## 硬件与成本 {#costs}

| 硬件 | 显存 | 成本 | 适用场景 |
|----------|------|------|----------|
| H100 | 80GB | 参见 Replicate 价格 | 大模型、全量微调 |
| L40S | 48GB | 参见 Replicate 价格 | 较小的 LoRA 训练 |

勾选 **Don’t ask again** 后，后续运行将跳过硬件确认并使用默认配置。提交前仍需检查每个任务。要恢复提示，请在 **Cloud → Replicate → Training defaults** 中启用 **Confirm hardware on Run**。

也可以通过 CLI 选择硬件配置。

```bash
simpletuner cloud jobs submit my-config --hardware-profile h100-x4
```

### 典型训练成本

| 训练类型 | 步数 | 时间 | 成本 |
|---------------|-------|------|------|
| LoRA（Flux） | 1000 | 30-60 分钟 | $2-4 |
| LoRA（Flux） | 2000 | 1-2 小时 | $4-8 |
| LoRA（SDXL） | 2000 | 45-90 分钟 | $3-6 |
| 全量微调 | 5000+ | 4-12 小时 | $15-50 |

### 成本保护

估算依据所选 GPU 数量和费率。预测完成后，若有提供商报告的预测时长，则按该时长计算。有关警告、阻止和可选取消设置，请参阅[共享支出限额](README.md#spending-limits)。

## 结果交付

### 选项 1：HuggingFace Hub（推荐）

1. 设置 `HF_TOKEN` 环境变量
2. Publishing 选项卡 → 启用 “Push to Hub”
3. 设置 `hub_model_id`（例如 `username/my-lora`）
   只填写仓库名称时使用发布令牌所属的账号。显式指定的 `namespace/name` 不会被修改。

### 选项 2：通过 Webhook 本地下载

在 **Cloud → Replicate → Job updates** 中打开 **Cloudflare Tunnel**，连接或复用编排器的隧道。点击 **Use tunnel for Replicate** 保存公网 URL。已有 HTTPS 服务时，也可直接在 **Public URL** 中输入其源地址。手动输入地址后，点击 **Save URL** 使其生效。

模型下载到 `~/.simpletuner/cloud_outputs/`

### 选项 3：外部 S3

在 Publishing 选项卡配置 S3 发布（AWS S3、MinIO、Backblaze B2 等）。

## 网络配置 {#network}

### API 端点 {#api-endpoints}

SimpleTuner 会连接这些 Replicate 端点：

| 目的地 | 用途 | 必需 |
|-------------|---------|----------|
| `api.replicate.com` | API 调用（任务提交、状态） | 是 |
| `*.replicate.delivery` | 文件上传/下载 | 是 |
| `www.replicatestatus.com` | 状态页 API | 否（会优雅降级） |
| `api.replicate.com/v1/webhooks/default/secret` | Webhook 签名密钥 | 用于签名的预测更新 |

### Webhook 源 IP {#webhook-ips}

编排器会验证每次预测回调的签名。如需同时限制来源地址，请先确认部署所用的地址范围，再启用白名单。 [Replicate](https://replicate.com/docs/topics/webhooks/verify-webhook)

### 防火墙规则 {#firewall}

**出站（SimpleTuner → Replicate）：**

| 目的地 | 端口 | 用途 |
|-------------|------|---------|
| `api.replicate.com` | 443 | API 调用 |
| `*.replicate.delivery` | 443 | 文件上传/下载 |
| `replicate.com` | 443 | 模型元数据 |

## 生产部署

在 **Cloud → Replicate → Job updates** 中打开 **Cloudflare Tunnel**，连接编排器或复用已连接的隧道。选择 **Use tunnel for Replicate** 保存公网地址。如果该域名受 Cloudflare Access 保护，请允许机器访问 `/api/webhooks/replicate/prediction` 和 `/api/webhooks/replicate/probe`。编排器会验证预测状态更新的 Replicate 签名。探测端点仅用于检查连通性。

Webhook 端点：**`POST /api/webhooks/replicate/prediction`**

在 Cloud 选项卡中设置你的公网 URL（不含路径）。SimpleTuner 会自动追加 webhook 路径。

手动管理反向代理时，请将上述两个回调路径转发到编排器，并保留 WebUI 与其他 API 路由的访问控制。如需将模型传回本地，还须转发 `PUT /api/cloud/storage/{bucket}/{key}`，让训练作业使用自己的令牌上传结果。

<details>
<summary>nginx 配置</summary>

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
<summary>Caddy 配置</summary>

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
<summary>Traefik 配置（Docker）</summary>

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

## Webhook 事件 {#webhook-events}

SimpleTuner 为托管预测回调订阅 `start` 和 `completed`。`completed` 回调包含最终状态，即 `succeeded`、`failed` 或 `canceled`。 [Replicate](https://replicate.com/docs/topics/webhooks/setup-webhook)

## 故障排查 {#troubleshooting}

**"REPLICATE_API_TOKEN not set"**
- 导出变量：`export REPLICATE_API_TOKEN="r8_..."`
- 设置后重启 SimpleTuner

**"Invalid token" 或验证失败**
- Token 应以 `r8_` 开头
- 在 [Replicate 控制台](https://replicate.com/account/api-tokens) 生成新 token
- 检查是否有多余空格或换行

**任务卡在 "queued"**
- Replicate 在 GPU 繁忙时会排队
- 查看 [Replicate 状态页](https://replicate.statuspage.io/)

**训练 OOM 失败**
- 减小 batch size
- 启用梯度检查点
- 使用 LoRA 而不是全量微调

**Webhook 未收到事件**
- 确认隧道运行且可访问
- 检查 webhook URL 是否包含 `https://`
- 手动测试：`curl -X POST https://your-url/api/webhooks/replicate/probe -d '{}'`

**通过代理连接异常**
```bash
# 测试代理连通性
curl -x http://proxy:8080 https://api.replicate.com/v1/account

# 检查环境
env | grep -i proxy
```

## API 参考 {#api-reference}

| 端点 | 描述 |
|----------|-------------|
| `GET /api/cloud/providers/replicate/versions` | 列出模型版本 |
| `GET /api/cloud/providers/replicate/validate` | 验证凭据 |
| `GET /api/cloud/providers/replicate/billing` | 获取余额 |
| `PUT /api/cloud/providers/replicate/token` | 保存 API token |
| `DELETE /api/cloud/providers/replicate/token` | 删除 API token |
| `POST /api/cloud/jobs/submit` | 提交训练任务 |
| `POST /api/webhooks/replicate/prediction` | Webhook 接收端 |

## 链接

- [Replicate 文档](https://replicate.com/docs)
- [SimpleTuner on Replicate](https://replicate.com/simpletuner/advanced-trainer-h100)
- [Replicate API Tokens](https://replicate.com/account/api-tokens)
- [Replicate 状态页](https://replicate.statuspage.io/)
