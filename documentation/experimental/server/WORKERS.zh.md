# Worker 编排

SimpleTuner 的 Worker 编排允许将训练任务分发到多台 GPU 机器。Worker 会注册到中央编排器，实时接收任务并回报状态。

## 概览

编排器/Worker 架构支持：

- **分布式训练** - 在任意 GPU 机器上运行任务
- **自动发现** - Worker 自动上报 GPU 能力
- **实时分发** - 通过 SSE（Server-Sent Events）派发任务
- **混合资源池** - 云端短生命周期 Worker 与本地常驻机器混用
- **容错** - 孤立任务会自动重新入队

## Worker 类型

| 类型 | 生命周期 | 使用场景 |
|------|-----------|----------|
| **Ephemeral** | 任务完成后关闭 | 云端抢占式实例（RunPod、Vast.ai） |
| **Persistent** | 任务之间保持在线 | 本地 GPU、预留实例 |
| **Peer** | 绑定到运行中的任务 | 监控外部启动的分布式训练中的其他节点 |

## 快速开始

### 1. 启动编排器

在中央机器上启动 SimpleTuner 服务器：

```bash
simpletuner server --host 0.0.0.0 --port 8001
```

生产环境启用 SSL：

```bash
simpletuner server --host 0.0.0.0 --port 8001 --ssl
```

**可选的公网主机名。** 在 **Manage Users** 中创建管理员账户并登录。在 Remote Access 中使用 Homebrew 或 APT 安装 `cloudflared`，或打开手动安装链接。在 **GPU Workers → Remote access** 中输入 Cloudflare 配置令牌，点击 **Find zones and check access**。选择 DNS 区域，输入一个未使用的主机名并连接。将令牌限制在目标账户和区域，授予 Cloudflare Tunnel Edit 和 DNS Edit 权限。连接器令牌会加密保存在凭据库中。是否保存配置令牌由你决定。

**Create a scoped token** 链接也会预选用于列出 R2 存储桶、Access 应用、mTLS 证书、账户订阅和 Logpush 作业的可选权限。即使只是列出 Logpush 作业，Cloudflare 也要求 Logs Edit 权限。如果不需要这项检查，请在创建令牌时移除该权限。

连接后，你可以用手机打开公网 WebUI，也可以复制新工作节点的注册命令。该 URL 提供 WebUI 和工作节点 API，包括事件流。分布式训练仍使用 GPU 主机之间的网络。断开连接会停止本地连接器，并保留隧道和 DNS 记录以供下次使用。

在 **Check remote access** 中，**Check Access and routes** 显示 Cloudflare Access 对浏览器登录和工作节点事件流的覆盖情况。**Run connector diagnostics** 检查隧道和本地源站。

### 2. 创建 Worker Token

**Web UI：** GPU Workers → Add Worker → Create Worker

**API：**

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

响应中包含 token（仅显示一次）：

```json
{
  "worker_id": "w_abc123",
  "token": "wt_xxxxxxxxxxxx",
  "connection_command": "simpletuner worker --orchestrator-url https://orchestrator.example.com:8001 --worker-token wt_xxxxxxxxxxxx"
}
```

### 通过智能体聊天注册 { #chat-enrollment }

两台主机都要安装支持文件注册的版本。将票据作为私有文件（权限 `0600`）传到工作节点的可写目录。使用可访问的面板 HTTPS 地址，或通过 SSH 隧道连接到回环 HTTP 地址。注册后将文件保留在工作节点上，重启时使用相同命令。未使用的票据过期后可在聊天中重新申请。

```bash
simpletuner worker --orchestrator-url https://panel.example.com --worker-token-file ./worker.credential
```

### 3. 启动 Worker

在 GPU 机器上执行：

```bash
simpletuner worker \
  --orchestrator-url https://orchestrator.example.com:8001 \
  --worker-token wt_xxxxxxxxxxxx \
  --name gpu-worker-1 \
  --persistent
```

或者使用环境变量：

```bash
export SIMPLETUNER_ORCHESTRATOR_URL=https://orchestrator.example.com:8001
export SIMPLETUNER_WORKER_TOKEN=wt_xxxxxxxxxxxx
export SIMPLETUNER_WORKER_NAME=gpu-worker-1
export SIMPLETUNER_WORKER_PERSISTENT=true

simpletuner worker
```

Worker 将执行：

1. 连接编排器
2. 上报 GPU 能力（自动检测）
3. 进入任务分发循环
4. 每 30 秒发送心跳

### 4. 提交任务给 Worker

在训练器中选择环境并点击 **Run**。如需仅对此次训练更换主机，请选择 **Change workers for this run**，按 rank 顺序勾选主机，再点击 **Run on selected workers**。

**API：**

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-training-config",
    "target": "worker"
  }'
```

目标选项：

| 目标 | 行为 |
|--------|----------|
| `worker` | 仅派发到远程 Worker |
| `local` | 在编排器本机 GPU 上运行 |
| `auto` | 优先 Worker，无则本地 |

## CLI 参考

```
simpletuner worker [OPTIONS]

OPTIONS:
  --orchestrator-url URL   编排器面板 URL（或 SIMPLETUNER_ORCHESTRATOR_URL）
  --worker-token TOKEN     认证 token（或 SIMPLETUNER_WORKER_TOKEN）
  --name NAME              Worker 名称（默认：主机名）
  --persistent             任务之间保持在线（默认：ephemeral）
  --max-lifetime DURATION  进程运行指定时长后保存检查点并停止接收任务（隐含 --persistent）
  -v, --verbose            启用调试日志
```

### Ephemeral 与 Persistent

**Ephemeral（默认）：**
- 训练结束后，Worker 会检查队列。如果没有等待它执行的任务，就会关闭。
- 适合按分钟计费的云端实例
- 编排器会在 1 小时后清理离线的 ephemeral Worker

**Persistent（`--persistent`）：**
- 持续在线等待新任务
- 断线后自动重连
- 适合本地 GPU 或预留实例

### 按计划重启工作节点 { #scheduled-worker-restarts }

如果外部守护程序每六小时重启一次 GPU 主机，请使用 `--max-lifetime 5.9h` 启动工作节点。时长从工作节点进程启动时算起，而不是从最近一次连接时算起。该选项隐含 `--persistent`。SimpleTuner 不会重启主机。

请在训练任务的发布设置中配置且仅配置一个外部 S3 兼容存储目标。到达期限后，工作节点会停止接收新任务，并在下一个训练步结束时请求保存检查点。清单和检查点文件上传完毕后，训练暂停。请在守护程序停止工作节点之前为上传留足时间。守护程序使用相同的工作节点凭据和 GPU 选择启动新进程后，同一任务会使用原数据集配置从检查点继续训练。如果没有经过验证的检查点，任务会失败，而不是从头开始。

此选项适用于在单个工作节点上运行的任务，包括该主机使用多块 GPU 的情况。它不会协调多个工作节点的重启。

## Worker 生命周期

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

| 状态 | 描述 |
|--------|-------------|
| `CONNECTING` | Worker 正在建立连接 |
| `IDLE` | 已就绪等待任务 |
| `BUSY` | 正在运行任务 |
| `DRAINING` | 编排器已将 Worker 标记为排空中 |
| `OFFLINE` | 断开连接（心跳超时） |

## 健康监控

编排器监控 Worker 状态：

- **心跳间隔：** 30 秒（Worker → 编排器）
- **超时阈值：** 通常为 120 秒未收到心跳，正在运行任务的常驻 Worker 则为 20 分钟
- **健康检查循环：** 编排器每 60 秒执行一次

### 故障处理

**Worker 在任务中掉线：**

重连宽限期从最后一次心跳开始计算。如果编排器之后从挂起状态恢复或重启，则从恢复或重启时开始计算。宽限期内保留任务分配。收到明确的训练失败报告时仍会立即处理。单节点任务掉线后默认可重新排队一次。如果原节点仍在训练，且任务仍在等待并分配给它，重连时可以恢复运行状态。托管多节点训练中有一个节点掉线时，任务会失败，其余节点会收到取消请求。

**编排器重启：**

1. Worker 自动重连
2. Worker 报告进行中的任务
3. 编排器协调状态并继续

## GPU 匹配

Worker 在注册时上报 GPU 能力：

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

任务可指定 GPU 需求：

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-config",
    "target": "worker",
    "worker_labels": {"gpu_type": "a100*"}
  }'
```

调度器按以下规则匹配：

1. GPU 数量需求
2. 标签匹配（支持 glob 模式）
3. Worker 可用性（IDLE）

## 在多个工作节点上启动同一个任务

打开环境的 **Hardware** 标签页。如果显示介绍，请先关闭，然后在 **Worker selection & multi-node setup** 中勾选主机，用 **Move up** 和 **Move down** 调整排名，确认数据路径及共享输出目录后点击 **Save**。**Run** 将使用保存的主机。**Change workers for this run** 仅更改本次运行的主机。若有主机忙碌，整组任务会排队；不可用的主机需要重新连接或替换。本地复制环境时会保留该组，导出的配置会省略工作节点 ID。

可按工作节点名称、ID、地址、GPU、提供商、状态或输出位置筛选列表。组合使用多个关键词（例如 `H200 busy`）可以缩小范围。隐藏的节点会保留选中状态和排名。若要单独使用 Vast.ai 按需节点，请选择 **Run**。若要检查该节点能否加入组，请先连接节点，再点击 **Refresh**。

默认情况下，工作节点使用各自的数据集路径。对于小型本地数据集，在 **Review worker launch** 中选择 **Local datasets → Copy from this server**。查看每个节点的传输大小，并设置训练结束后保留文件的小时数或天数，默认为一天。每个分配到任务的节点都会下载媒体文件及对应的 `.txt` 和 `.caption` 文件。其他路径需要预先可访问。**Test datasets** 仍会检查原始路径。

请更新自己拥有的工作节点上的代理，并使用服务器所配置数据集目录下的非隐藏子目录。扫描不完整或存在符号链接时无法复制。所有节点下载完成前，请勿更改源文件。复用副本会重置计时，使用中的副本不会被删除。离线代理会在重新连接时删除过期副本。删除租用实例可能会提前清除副本。

训练前，可在 **Hardware → Worker selection & multi-node setup** 中选中一个或多个工作节点，然后点击 **Test datasets**。检查会使用环境中已保存的数据集配置，按界面中的排名顺序检查各主机。如有数据集编辑，请先保存。**Datasets → Test connection** 则从协调服务器检查连接。

也可以运行 `simpletuner workers test-datasets ENV WORKER_ID [WORKER_ID ...]`。用于脚本时可添加 `--format json`。任一主机检查失败或不可用时，命令会返回非零退出码。存在托管数据集快照时，工作节点使用该快照，否则读取节点自身的数据集配置。检查内容包括数据源访问及本地缓存权限，并会检查新缓存路径最近的现有父目录。只读检查可能无法确认远程缓存的写入权限。检查不会启动训练或创建本地缓存目录。

检查使用与训练器相同的数据集占位符和默认缓存目录。分布式运行时，每个工作节点都会检查其所有本地 GPU 进程对应的路径。即使所选节点无法组成分布式拓扑，也可以检查普通路径；需要分布式进程编号的路径将显示为不可用。

当所有选中的节点均空闲时，点击 **Test group**，即可使用显示的地址和端口在所选 GPU 上执行 NCCL 全归约，并按节点排名查看结果。测试无需加载模型。

在 **Run** 中按机器排名顺序选择主机。第一个勾选的主机为 rank 0。所有选中的主机都空闲后，任务才会启动。每台主机使用的 GPU 数量与组内 GPU 最少的主机相同。Training Progress 按排名顺序显示同一任务的所有节点。

默认情况下，各工作节点须使用相同型号的 GPU。要混用 H100 和 H200 等 CUDA GPU，请勾选 **Allow mixed GPU models**。在 **Hardware** 中保存此环境的设置，或在 **Run** 中仅为本次运行勾选。每张 GPU 的批量大小应能放入显存最小的设备，并可使用 **Test group** 检查 NCCL 连接。

在每台主机上运行最新版工作节点代理。各主机需要能够互相通信，并解析 rank 0 的主机名。可在启动代理前通过 `SIMPLETUNER_WORKER_ADDRESS` 指定可访问的主机名或 IP。允许分布式后端所需的通信，并在 rank 0 开放 `main_process_port`（默认 29500）。确保所有主机都能访问数据集路径。DDP 使用节点本地存储时，rank 0 会收集完整检查点。以相同拓扑恢复前，请将其复制到每个节点的 `output_dir`。FSDP 和 DeepSpeed 的分片检查点需要共享存储。 [DDP / FSDP / DeepSpeed](../../DISTRIBUTED.zh.md)

在 **GPU Workers** 中，找到要用作 rank 0 的主机，打开 **Configure Worker**。输入其他工作节点可以访问的主机名或 IP 地址。编排器会保存这个地址，供后续的组测试和多节点训练使用。清空该字段即可恢复使用代理上报的地址。

在 **Training GPU IDs** 中，按希望工作节点使用设备的顺序选择 GPU。ID 对应此代理可见的 CUDA 设备。清空选择即可恢复工作节点的默认设置。组内各主机使用相同的进程数，以可用 GPU 最少的主机为准，从各自分配的 GPU 中按顺序取用。在 **Hardware** 中选择远程工作节点后，请到 **GPU Workers** 修改各节点的 GPU 分配。

在 **Configure Worker** 中，使用 **GPU circuit breaker** 设置该工作节点后续启动时的软件熔断器。默认启用，并在首次检测到硬件降速时触发。提高 **Consecutive hardware slowdown polls**，可要求同一 GPU 每隔五秒连续报告 `hw_slowdown` 后才触发。启用熔断器时，电源制动、达到 ECC 错误阈值及接近关机温度仍可在首次检测到时触发。请使用已更新的工作节点代理。

**Remove worker** 按钮会检查哪些已保存的环境和正在运行的训练任务使用此工作节点。如果工作节点没有任何分配，请勾选确认框。如果对话框列出了环境或任务，请查看详情并输入全大写的 **DELETE**。移除工作节点可能会中断训练。重新启动列出的环境之前，请更新它们的工作节点选择。

**Checkpoints** 标签页会自动跟随当前的训练环境。对于远程运行，卡片会显示主 Worker 输出目录中的检查点，多节点作业使用 rank 0。标签页优先使用正在运行的作业，否则使用该环境中最近启动的作业。主节点代理必须保持连接。只要 Worker 保留了作业配置和输出目录，远程运行结束后仍可浏览检查点。

简易模式和完整表单中的恢复训练选择器使用与 **Checkpoints** 标签页相同的检查点来源。开始训练前，请选择可以访问该检查点的 Worker 或共享输出目录。选择检查点不会复制文件。要查看某次运行的检查点，请在 `GET /api/checkpoints` 中同时传入 `environment` 和该次运行的 `job_id`。对于本地和 Worker 作业，清单涵盖该作业记录的输出目录，该目录可能与其他运行共享。

编排器会移除凭据字段和 URL 认证信息，然后保存主 Worker 的数据集配置。在 **Job Queue** 中选择已结束的 Worker 作业并打开 **Dataset configuration**，即使 Worker 离线也能查看快照。对于没有快照的旧作业，如果启动时附带了数据集配置，则可以查看该配置。运行结束后，或启用本地副本后，数据集编辑器使用本地配置。

Worker 的指标历史为每个作业的最新分配保留最多 720 个样本，保留近期样本，并对旧样本进行稀疏采样。编排器保存第一个样本，训练期间最多每 30 秒保存一次更新，并在 Worker 报告完成、失败或取消时保存其余样本。服务器意外停止时可能丢失最近尚未保存的样本。Metrics 标签页最多列出 100 次有历史记录的 Worker 运行。作业历史保留至作业记录被删除。


## 监控分布式作业的其他节点

作业分配后，为每个额外节点创建一个对等节点令牌。使用编排器作业队列中显示的作业 ID，在该节点运行返回的连接命令。每个对等节点都会出现在 Workers 列表中，并报告自己的 GPU 指标。原工作节点负责控制作业和报告训练进度。移除对等节点会停止对该节点的监控。

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{"name":"node-2","worker_type":"peer","job_id":"<job-id>"}'
```

## 标签

标签用于灵活选择 Worker：

**创建 Worker 时设置标签：**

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

**按标签选择 Worker：**

```bash
# 匹配 team=nlp 的 Worker
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"team": "nlp"}}'

# 匹配 gpu_type 以 "a100" 开头的 Worker
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"gpu_type": "a100*"}}'
```

## 管理操作

### 列出 Worker

```bash
curl -s http://localhost:8001/api/admin/workers | jq
```

响应：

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

### Drain Worker

请求排空此 Worker。

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/drain
```

排空时会让当前作业运行完毕，并暂停新的单机或多机任务分配。心跳、重新连接或重启编排器都不会解除暂停。在 GPU Workers 中选择 **Resume scheduling**，或运行以下命令。恢复后，已连接且空闲的主机可以接收新任务。

```bash
simpletuner workers drain WORKER_ID
simpletuner workers resume WORKER_ID
```

使用列表中的 Worker ID。命令行中的顺序决定机器排名。本次运行的选择不会修改环境中保存的分组。

```bash
simpletuner workers list
simpletuner workers configure WORKER_A --address gpu-a.internal --gpu-ids 0 1
simpletuner workers test-group WORKER_A WORKER_B
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B --dry-run
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B
```

### 更新 Worker 的源代码 { #update-a-workers-source }

在 **GPU Workers** 中，如果工作节点和编排器的工作区均无源码改动，且 Git 树相同，即使合并后的提交 ID 不同，也会显示 **Up to date**。**Needs update** 表示工作节点使用的是内容不同的较早提交或较早的发布版本，或该连接不支持检查点图库。将鼠标悬停在标记上即可查看比较详情。**Different build** 也可能表示工作节点的提交更新或来自不同分支。节点离线时显示上次报告的信息。如需更新，请等待当前作业完成，再更新安装并重启工作节点。节点重新连接后，标记会随之刷新。

对于自行管理的持久 Worker，将 `SIMPLETUNER_WORKER_UPDATE_CHECKOUT` 设置为该 Worker 独占且没有本地修改的 Git 工作目录。在该目录中运行 `python -m pip install -e .`，将 SimpleTuner 安装到 Worker 的 Python 环境，然后以持久模式启动 Worker。只有在信任编排器的 Worker 管理员可以从该目录的 `origin` 选择代码时，才启用此功能。

具有 `admin.workers` 权限的管理员可以运行：

```bash
simpletuner workers update WORKER_ID --branch BRANCH --expected-revision FULL_SHA
simpletuner workers revision WORKER_ID
```

更新请求会让空闲的 Worker 停止接收新任务，验证 `origin` 上指定分支的最新提交与预期 SHA 完全一致，然后切换到指向该提交的新本地分支，或以快进方式更新并切换到已有本地分支，并用原来的 Python 启动方式替换 Worker 进程。此操作不安装依赖项。如果工作目录有本地更改、分支有仅存在于本地的提交、分支被另一个工作树使用，或 Worker 已获分配任务，则拒绝更新。无论更新成功还是失败，Worker 都不会自动恢复接收任务。

使用 `simpletuner workers resume WORKER_ID` 恢复调度前，确认 `revision` 匹配预期 SHA、`connected` 为 true，且 `session_id` 与更新命令返回的值不同。只有 Git 工作目录发生变化，并不能证明新进程已经运行。

### 轮换 Token

重新生成 Worker 认证 token：

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/token
```

旧 token 会立即失效，请在 Worker 端更新新 token。

### 删除 Worker

```bash
curl -s -X DELETE http://localhost:8001/api/admin/workers/w_abc123
```

有活动训练任务的工作节点须等到任务结束后才能删除，除非强制删除。监控用的对等节点可在任务运行时移除。

## 安全性

### Token 认证

- Worker 通过 `X-Worker-Token` 头认证
- Token 存储前会进行 SHA-256 哈希
- 创建或轮换令牌时，响应会返回明文令牌供代理注册。
- 建议定期轮换 token

### 网络安全

生产环境建议：

1. 使用 `--ssl` 或由反向代理终止 TLS
2. 限制 Worker 注册仅来自可信网络
3. 防火墙限制 `/api/workers/*` 端点访问

### 审计日志

所有 Worker 操作都会记录：

- 注册尝试（成功/失败）
- 任务分发事件
- 状态变化
- Token 轮换
- 管理操作

日志访问参见 [Audit Guide](AUDIT.md)。

## 故障排查

### Worker 无法连接

**“Connection refused”**
- 检查编排器 URL 与端口
- 确认防火墙允许入站连接
- 确认编排器使用 `--host 0.0.0.0` 启动

**“Invalid token”**
- Token 可能已轮换
- 检查 Token 字符串是否有空白

**“SSL certificate verify failed”**
- 将工作节点的 `SSL_CERT_FILE` 指向能够验证编排器证书的 CA 证书包。

### Worker 意外离线

**未收到心跳**
- 检查 Worker 与编排器之间的网络稳定性
- 检查 Worker 机器资源耗尽（CPU/内存）

**进程崩溃**
- 查看 Worker 日志中的 Python 异常
- 确认 GPU 驱动正常（`nvidia-smi`）
- 确保训练所需磁盘空间充足

### 任务未派发到 Worker

**无空闲 Worker**
- 在管理面板检查 Worker 状态
- 确认 Worker 已连接且处于 IDLE
- 检查任务与 Worker 标签是否匹配

**GPU 要求不满足**
- 任务需要的 GPU 数量超过任何 Worker
- 调整训练配置中的 `--num_processes`

## API 参考

### Worker 端点（Worker → 编排器）

| 端点 | 方法 | 描述 |
|----------|--------|-------------|
| `/api/workers/register` | POST | 注册并上报能力 |
| `/api/workers/stream` | GET | 任务分发 SSE 流 |
| `/api/workers/heartbeat` | POST | 周期性心跳 |
| `/api/workers/queue?worker_id={id}` | GET | 检查临时 Worker 是否应保持在线，以接收队列中的任务 |
| `/api/workers/job/{id}/status` | POST | 上报任务进度 |
| `/api/workers/job/{id}/validation` | POST | 发布验证结果 |
| `/api/workers/job/{id}/datasets` | POST | 上报任务的数据集配置 |
| `/api/workers/job/{id}/dataset-copy` | GET | 下载当前任务获准使用的数据集文件 |

### 管理端点（需要 `admin.workers` 权限）

| 端点 | 方法 | 描述 |
|----------|--------|-------------|
| `/api/admin/workers` | GET | 列出所有 Worker |
| `/api/admin/workers` | POST | 创建 Worker Token |
| `/api/admin/workers/{id}` | PATCH | 设置 `gpu_ids` 或 `distributed_address_override` |
| `/api/admin/workers/{id}` | DELETE | 删除 Worker |
| `/api/admin/workers/{id}/drain` | POST | Drain Worker |
| `/api/admin/workers/{id}/resume` | POST | 恢复向此工作节点分配任务 |
| `/api/admin/workers/{id}/token` | POST | 轮换 Token |

## 另请参阅

- [Enterprise Guide](ENTERPRISE.md) - SSO、配额、审批流程
- [Job Queue](../../JOB_QUEUE.md) - 队列调度与优先级
- [Cloud Training](../cloud/README.md) - 云提供方集成
- [API Tutorial](../../api/TUTORIAL.md) - REST API 本地训练
