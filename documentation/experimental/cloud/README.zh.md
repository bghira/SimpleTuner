# 云训练系统

> **状态：** Experimental
>
> **可用：** Web UI（Cloud 选项卡）

SimpleTuner 的云训练系统支持在云 GPU 提供商上运行训练作业，无需自建基础设施。系统采用可插拔设计，可随着时间增加更多提供商。

## 概述

云训练系统提供：

- **统一任务追踪** - 在一个地方追踪本地与云端训练任务
- **自动数据打包** - 本地数据集自动打包并上传
- **结果交付** - 训练模型可发送到 HuggingFace、S3 或本地下载
- **成本追踪** - 按提供商监控支出与任务成本，并设置花费上限
- **配置快照** - 可选用 git 对训练配置进行版本控制

## Git Mirror · Cloudflare Artifacts {#git-mirror-artifacts}

1. 在 **Cloud → Cloudflare → Overview** 中保存账户 ID 和具有 **Artifacts Read and Edit** 权限的 API 令牌。保留 R2 或 Workers 所需的权限。
2. 在 **Settings → Backups** 中启用 **Git Mirror**。打开 Git Mirror，按需初始化本地仓库，然后在 **Remote type** 中选择 **Cloudflare Artifacts**。
3. 输入命名空间和仓库名称。仅在新建仓库时选中 **Create a new repository**。连接会替换 `origin`，此时不会传输提交。
4. 共享前请检查分支和仓库历史。启用 **Allow push/pull** 可手动同步。要自动推送，请启用并保存 **Auto-commit on save** 和 **Push after snapshot**。每次传输都使用短期仓库令牌。推送失败时，本地提交仍会保留。

## 共享支出限额 {#spending-limits}

在 **Cloud** 中打开 **Replicate → Manage limit** 或 **Vast.ai → Configuration**。管理员可以为每个提供商设置过去 24 小时、7 天或 30 天的美元支出限额。所有用户共享该限额。个人费用配额还会合计不同提供商的支出。清除任务历史记录会保留支出记录。

**Warn only** 允许新任务继续运行。**Block new spending** 会先检查累计费用和预留金额。SimpleTuner 按 Replicate 预测的预计时长预留费用，没有历史记录时按一分钟计算。租用资源按报价预留一分钟费用。Vast 返回的账单会替换所跟踪资源对应时段的估算费用。

默认情况下，正在运行的任务会继续执行。启用阻止功能后，可另行选择在累计支出达到限额时取消托管的预测或停止托管的实例。这可能导致训练进度丢失。存储仍可能产生费用。监控需要服务器保持运行并能访问提供商。延迟入账和任务超时都可能导致实际支出超过限额。

## 从资源池部署一个工作节点

在任一提供商页面打开 **Cloud → Worker Pools → Members**。为第一个资源池命名，或选择 **New pool** 新建另一个池。选择可信的 Vast.ai 主机，或选择 Replicate 硬件配置和支持工作节点的 Advanced Trainer 版本。添加首个成员后，资源池会保存到你的账户。一个池可混用多个提供商。启动前请连接 Remote Access 并配置各提供商的凭据。Replicate 会启动一次最长六小时的预测任务。

为每个资源池选择 **Pricing priority**。更改会自动保存。

- **Lowest estimated total**（默认）优先选择每小时基础费用与预计传输费用之和最低的报价。
- **Most GPU memory per dollar** 将所有 GPU 的显存总量除以每小时预估总费用，按结果从高到低排序。例如，80 GiB、每小时 2 美元的报价为 40 GiB·h/美元，优先于 24 GiB、每小时 1 美元的报价。训练速度取决于具体工作负载。
- **Lowest base rate** 优先选择不含传输费用的每小时基础费率最低的报价。
- **Lowest estimated transfer cost** 优先选择预计上传和下载费用之和最低的报价。Replicate 的费率全部计入基础费用。预计流量为零时，所有报价的预估传输费用均为零。

若排名相同，则优先选择总费用较低的报价。每小时费用上限的初始值为最低预估总费用，判断是否超出上限时始终计入传输费用。要批准更贵的报价，请提高上限。每次部署在重试时都会保留批准时的优先级。

1. 在 **Compare & start** 中选择资源池、GPU 数量、每张卡的最低显存和最短租期。输入预期流量以计入 Vast.ai 网络费用。Replicate 使用已配置的硬件费率，租期最长为六小时。
2. 选择 **Compare offers**，设置每小时预估价格上限和连接超时时间。**Start paid worker** 会授权使用列表中符合条件的报价。编排器在每次尝试前重新检查价格和可用性。实际传输费用可能有所不同。
3. 在 **Launch history** 中查看启动进度。若某个报价被拒绝，SimpleTuner 会尝试优先级排序中的下一个已批准报价。若工作节点未能连接，系统会确认租用已结束，并在本次部署中跳过该成员。若无法确定启动结果，替换会暂停。重试前请先向提供商核实。

**Cancel startup** 会停止后续尝试并释放尚未连接的实例。关闭对话框后启动仍会继续。连接后点击 **Run**，在 **GPU Workers** 中选择该工作节点，并在提供商处结束租用。自动替换仅适用于启动阶段。使用主机本地卷或仅租用存储时，请选择具体的 Vast.ai 报价。

## 在 Vast.ai 上查找 GPU

打开 **Cloud → Vast.ai → Find GPUs**，选择 GPU 数量、每块 GPU 的最低显存和最短租用时长。搜索只显示与官方 CUDA 13.2 工作节点镜像兼容的已验证按需主机。每小时估价包含整个实例及 60 GB 磁盘，剩余租用时间表示当前还可以租用该主机多久。

在 **Min download** 和 **Min upload** 中分别设置最低下载和上传速度，单位为 Mbps。留空或输入 0 表示不限制该方向的速度。部署时会再次检查工作节点是否满足要求。资源池搜索会排除未报告所需速度的提供商。

分别输入实例每小时预计接收和发送的数据量（TiB）。表格会将两项传输费用加到每小时基础价格中。将两项均设为零即可比较基础价格。

Vast 最多返回基础价格最低的 20 条报价。表格默认按每小时估算总价排序。点击列标题可按该列排序，再次点击可反向排序。可以同时使用国家或地区筛选器和搜索框来筛选所有页面的结果。

展开报价可查看主机和机器 ID、租期以及磁盘和网络费率。使用 **Add to pool** 保存主机。搜索前选择 **Worker pool** 可将结果限定为该池中的 Vast.ai 主机。在 **Worker Pools → Members** 中管理成员。

你可以跨页勾选多个报价，输入新池的名称或选择已有的池，然后点击 **Add selected to pool**。表头的复选框只选中当前页的报价。添加失败的报价会保持勾选，方便重试。

如果你有管理工作节点的权限，这两种操作还会将选中的每台机器注册到 **GPU Workers**，供手动配置。请在关闭对话框之前复制每个新令牌。将同一台机器加入其他池时会复用你已有的工作节点，令牌保持不变。这两种操作都不会租用实例。

**Instances** 列出当前连接的 Vast.ai 账户租用的所有实例，包括已停止的实例。**Launch history** 仅记录从资源池启动的工作节点。可在报价或实例上选择 **Ban host**，也可在 **Host bans** 中选择已知主机。填写原因后，该主机将从所有资源池中移除，解除封禁前不会出现在搜索结果中。已有租约不受影响。

搜索无需密钥。通过 **Configuration → Test access** 验证当前密钥。选择报价中的 **Register GPU worker**。**Register only** 会创建用于[手动设置](../../DOCKER.zh.md)的令牌。连接 Remote Access 并配置 Vast 密钥后，可启动付费实例，或勾选 **Deploy storage only** 申请使用训练镜像的已停止实例。首次启动时仍可能需要下载训练镜像。存储和数据传输会计费。GPU 可用时在 Vast.ai 启动实例。保持对话框打开，查看工作节点的连接状态。工作节点就绪后，点击 **Run**，在 **GPU Workers** 中选择该节点。请在 Vast.ai 销毁实例以结束计费。移除工作节点或封禁主机后，已有租约仍会继续。

对于独立注册的 Vast.ai 工作节点，请打开 **GPU Workers → Configure Worker → Storage → Image profile**。选择 **Standard** 或 **Development**，检查 **Version**，然后确认可用的操作。如果实例已被删除，点击 **Save image** 可将所选镜像用于下次租用。SimpleTuner 会在更换镜像时暂停调度，并保留手动暂停状态。如果连接设置丢失，请先停止实例，连接 Remote Access，再在启动失败的提示中选择 **Repair worker**。确认更换令牌后，准备好时重新提交任务。Vast.ai 可能会重建容器，执行任一操作前请备份挂载卷以外的文件。

选择 **Start paid GPU and run** 启动已停止的工作节点。如果 Vast 拒绝启动，SimpleTuner 会检查是否仍有待处理的 GPU 请求，并持续尝试停止该请求，直到 Vast 确认。队列清空后，GPU 会停止，磁盘仍会计费。

对于独立工作节点，SimpleTuner 最多等待 15 分钟，让 Vast 调度资源并加载容器。Vast 报告容器正在运行后，工作节点有 5 分钟的时间建立连接。任一阶段超时，SimpleTuner 都会将等待中的作业标记为失败，并请求停止实例。在 **GPU Workers** 中，每小时费用下方显示容器状态。在 Vast 确认停止之前，工作节点的状态为 **stopping**。

如果你删除了实例，付费启动可以在已保存的 GPU 和磁盘费率上限内重新租用同一台机器。旧版工作节点或更高的费率需要重新报价。请在提示中核对 GPU 数量、镜像、卷和费用，然后选择 **Recreate and run** 确认这些上限并启动已提交的任务。SimpleTuner 会在租用前再次核对价格。新磁盘为空，原先保存的卷必须可用才能重新挂载。

在 **GPU Workers** 中展开一行即可查看连接详情和每小时费用。Replicate 费率为估算值。对于已停止的独立 Vast 实例，**Delete stopped instance** 会永久清除实例磁盘，但保留工作节点注册。单独租用的卷仍会计费。

在网页界面中新注册 Vast 工作节点时，默认勾选 **Delete stopped instances**。任务队列清空后，SimpleTuner 会请求停止实例，并安排在 15 分钟后删除。编排器会在工作节点健康检查时核对删除时间。启动新任务将取消计时。要在任务之间保留磁盘，请取消勾选。现有注册不受影响。

在 Vast.ai 选项卡中打开 **Volumes**，即可查看、租用或删除存储卷。如果服务器设置了 `VAST_API_KEY`，SimpleTuner 会使用该密钥。否则，它会使用在 Vast.ai 选项卡中保存的个人密钥。点击 **Find GPUs on this host** 可只搜索卷所在物理主机的 GPU。在 Vast.ai 租用实例时，关联该卷并将其挂载到 `/workspace`。删除 GPU 实例不会停止存储卷计费。

要更换主机后继续训练，可将包含清单和训练状态的完整检查点发布到 Cloudflare R2。设置 `provider: s3` 和 `region: auto`，并填写私有存储桶和 R2 的 S3 端点。给新工作节点提供 S3 凭据，并在 `resume_from_checkpoint` 中设置检查点 URI。保持模型、数据集配置和训练拓扑不变。

## 关键概念

使用云训练前，请先理解以下三点：

### 1. 你的数据会发生什么

提交云任务时：

1. **数据集打包** - 本地数据集（`type: "local"`）会被压缩并显示摘要
2. **上传到提供商** - 同意后压缩包直接上传到云提供商
3. **训练执行** - 模型可能需要先下载，再在云 GPU 上训练
4. **数据删除** - 训练后上传数据会从提供商服务器删除，并交付模型

**上传限制（Replicate）：** 打包后的归档文件需不超过 100 MiB。超过该上限的上传会在提交前被阻止。

**安全说明：**
- API token 不会离开你的机器
- 敏感文件（.env、.git、credentials）会自动排除
- 每次提交前你都会审阅并确认上传

### 2. 如何接收训练模型

训练产生的模型需要目标位置。配置以下之一：

| 目标 | 设置 | 最佳用途 |
|-------------|-------|----------|
| **HuggingFace Hub** | 设置 `HF_TOKEN` 环境变量，并在 Publishing 选项卡启用 | 共享模型、易访问 |
| **本地下载** | **Cloud → Replicate → Job updates → Cloudflare Tunnel** | 隐私、本地工作流 |
| **S3 存储** | 在 Publishing 选项卡配置端点 | 团队共享、归档 |

详细步骤请参见 [Receiving Trained Models](TUTORIAL.md#receiving-trained-models)。

### 3. 成本模型

Replicate 按 GPU 时间（秒）计费：

| 硬件 | VRAM | 成本 | 典型 LoRA（2000 steps） |
|----------|------|------|---------------------------|
| L40S | 48GB | ~$3.50/hr | $5-15 |

**计费开始** 于训练开始，**计费结束** 于完成或失败。

**保护自己：**
- 在 Cloud 设置中设置支出上限
- 每次提交前显示成本估算
- 可随时取消运行中的任务（只为已用时间付费）

价格与上限详见 [Costs](REPLICATE.md#costs)。

## 架构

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

## 支持的提供商

| 提供商 | 状态 | 特性 |
|----------|--------|----------|
| [Replicate](REPLICATE.md) | Supported | 成本追踪、实时日志、Webhook |
| [Worker Orchestration](../server/WORKERS.md) | Supported | 自托管分布式 worker、任意 GPU |
| SimpleTuner.io | Coming Soon | SimpleTuner 团队的托管训练服务 |

### Worker Orchestration

自托管多机分布式训练请参考 [Worker Orchestration Guide](../server/WORKERS.md)。Worker 可运行在：

- 本地 GPU 服务器
- 云 VM（任意提供商）
- 抢占式实例（RunPod、Vast.ai、Lambda Labs）

Worker 注册到 SimpleTuner orchestrator 后会自动接收任务。

## 数据流

### 提交任务

1. **配置准备** - 序列化训练配置
2. **数据打包** - 本地数据集（`type: "local"`）被压缩
3. **上传** - 压缩包上传至 Replicate 文件托管
4. **提交** - 将任务提交到云提供商
5. **追踪** - 轮询任务状态并实时更新

### 接收结果

结果可通过以下方式交付：

1. **HuggingFace Hub** - 推送训练模型到你的 HuggingFace 账户
2. **S3 兼容存储** - 上传到任意 S3 端点（AWS、MinIO 等）
3. **本地下载** - SimpleTuner 提供内置 S3 兼容端点用于本地接收

## 数据隐私与同意

提交云任务时，SimpleTuner 可能上传：

- **训练数据集** - `type: "local"` 的图片/文件
- **配置** - 训练参数（学习率、模型设置等）
- **字幕/元数据** - 与数据集关联的文本文件

数据会直接上传到云提供商（如 Replicate 的文件托管），不会经过 SimpleTuner 服务器。

### 同意设置

在 Cloud 选项卡中可配置数据上传行为：

| 设置 | 行为 |
|---------|----------|
| **Always Ask** | 每次上传前弹出确认对话框列出数据集 |
| **Always Allow** | 跳过确认（可信工作流） |
| **Never Upload** | 禁用云训练（仅本地） |

## 本地 S3 端点

SimpleTuner 内置 S3 兼容端点用于接收训练模型：

```
PUT /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}  (list objects)
GET /api/cloud/storage  (list buckets)
```

文件默认保存到 `~/.simpletuner/cloud_outputs/`。

你可以手动配置凭证；若不配置，会为每个训练任务自动生成临时凭证，这是推荐方式。

这使 “仅下载” 模式成为可能：
1. 设置 webhook URL 指向本地 SimpleTuner 实例
2. SimpleTuner 自动配置 S3 发布设置
3. 训练模型回传到本机

在 **Cloud → Replicate → Job updates** 中打开 **Cloudflare Tunnel**，连接或复用编排器的隧道。点击 **Use tunnel for Replicate** 保存公网 URL。已有 HTTPS 服务时，也可直接在 **Public URL** 中输入其源地址。手动输入地址后，点击 **Save URL** 使其生效。

## 添加新提供商

云系统可扩展。新增提供商需：

1. 创建实现 `CloudTrainerService` 的客户端类：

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

2. 在 cloud routes 中注册提供商
3. 为新提供商添加 UI 选项卡

## 文件与位置

任务历史、队列条目和提供商设置统一保存在 `<state root>/cloud/jobs.db` 中。各平台的默认路径和备份步骤请参阅[数据库位置](OPERATIONS_TUTORIAL.md#database-location)。

| 路径 | 说明 |
|------|-------------|
| `~/.simpletuner/cloud_outputs/` | 本地 S3 端点存储 |

## 排障

### "REPLICATE_API_TOKEN not set"

启动 SimpleTuner 前设置环境变量：

```bash
export REPLICATE_API_TOKEN="r8_..."
simpletuner server
```

### 数据上传失败

- 检查网络连接
- 确认数据集路径存在
- 查看浏览器控制台错误
- 确认云提供商余额与权限

### Webhook 未接收到结果

- 确保本地实例可公开访问
- 检查 webhook URL 是否正确
- 确认防火墙允许入站连接

## 当前限制

云训练系统面向 **一次性训练任务**。以下特性暂不支持：

### 工作流/管道任务（DAG）

SimpleTuner 不支持任务依赖或多步工作流（一个任务输出作为另一个任务输入）。每个任务独立自包含。

**若需要工作流：**
- 使用外部编排工具（Airflow、Prefect、Dagster）
- 通过 REST API 在管道中串联任务
- Airflow 集成示例见 [ENTERPRISE.md](../server/ENTERPRISE.md#external-orchestration-airflow)

### 恢复训练

计划停止托管工作节点上的任务前，请[请求持久检查点](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint)。等待保存成功的回执，并确认替代节点能读取完整的检查点。将 `resume_from_checkpoint` 设置为该检查点的 URI，并使用相同的模型、数据集配置和训练拓扑启动替代节点。如果任务已经中断，请使用中断前保存的完整检查点。

直接提交给 Replicate 的任务彼此独立。运行停止后，请使用兼容的训练配置和新任务可访问的完整检查点，显式提交新任务。自动故障转移和检查点恢复需要额外的编排。

## 参见

### 云训练

- [Cloud Training Tutorial](TUTORIAL.md) - 入门指南
- [Replicate Integration](REPLICATE.md) - Replicate 设置
- [Job Queue](../../JOB_QUEUE.md) - 任务调度与并发
- [Operations Guide](OPERATIONS_TUTORIAL.md) - 生产部署

### 多用户功能（本地与云通用）

- [Enterprise Guide](../server/ENTERPRISE.md) - SSO、审批与治理
- [External Authentication](../server/EXTERNAL_AUTH.md) - OIDC 与 LDAP 设置
- [Audit Logging](../server/AUDIT.md) - 安全事件审计

### 通用

- [Local API Tutorial](../../api/TUTORIAL.md) - 通过 REST API 进行本地训练
- [Datasets Documentation](../../DATALOADER.md) - 理解 dataloader 配置
