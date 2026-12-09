# 分布式训练（多节点）

本文记录了用于 SimpleTuner 的 4 路 8xH100 集群配置注意事项*。

> *本指南不包含完整的端到端安装流程，而是作为参考，在遵循 [INSTALL](INSTALL.md) 文档或 [quickstart](QUICKSTART.md) 指南时提供考虑点。

## 存储后端

多节点 DDP 也支持将检查点保存到节点本地磁盘。rank 0 收集各个 rank 的状态文件，并在自己的 `output_dir` 中生成完整检查点。使用相同拓扑恢复训练前，请将整个检查点目录复制到每个节点的 `output_dir` 中。FSDP 和 DeepSpeed 的分片检查点需要共享存储。

预计算 VAE 潜变量时，每个 rank 都必须能够读取每个数据集的 `cache_dir_vae`。默认路径位于 `output_dir` 下。使用自定义路径时，请使用 NFS 等共享存储，或通过 `image_embeds` 配置 S3 等共享缓存后端。启用 `vae_cache_ondemand` 后，各 rank 会在训练期间按需编码所需的潜变量。

启用预计算文本嵌入或条件图像嵌入缓存时，也需要使用所有 rank 均可读取的存储。


### Ubuntu NFS 示例

这是一个可用于入门的基础存储示例。

#### 在写入检查点的 “master” 节点上

**1. 安装 NFS 服务器包**

```bash
sudo apt update
sudo apt install nfs-kernel-server
```

**2. 配置 NFS 导出**

编辑 NFS 导出文件以共享目录：

```bash
sudo nano /etc/exports
```

在文件末尾添加以下行（将 `slave_ip` 替换为从节点的实际 IP）：

```
~/simpletuner/output slave_ip(rw,sync,no_subtree_check)
```

*若允许多个从节点或整个子网，可使用：*

```
~/simpletuner/output subnet_ip/24(rw,sync,no_subtree_check)
```

**3. 导出共享目录**

```bash
sudo exportfs -a
```

**4. 重启 NFS 服务**

```bash
sudo systemctl restart nfs-kernel-server
```

**5. 验证 NFS 服务状态**

```bash
sudo systemctl status nfs-kernel-server
```

---

#### 在发送优化器与其他状态的从节点上

**1. 安装 NFS 客户端包**

```bash
sudo apt update
sudo apt install nfs-common
```

**2. 创建挂载点目录**

确保目录存在（按你的设置通常已存在）：

```bash
sudo mkdir -p ~/simpletuner/output
```

*注记:* 如果目录已有数据请先备份，因为挂载后原内容会被隐藏。

**3. 挂载 NFS 共享**

将 master 的共享目录挂载到 slave 的本地目录（将 `master_ip` 替换为 master 的 IP）：

```bash
sudo mount master_ip:~/simpletuner/output ~/simpletuner/output
```

**4. 验证挂载**

```bash
mount | grep ~/simpletuner/output
```

**5. 测试写入权限**

创建测试文件以确认写权限：

```bash
touch ~/simpletuner/output/test_file_from_slave.txt
```

然后在 master 上检查 `~/simpletuner/output` 是否出现该文件。

**6. 设置开机自动挂载**

为了重启后仍保持挂载，将其加入 `/etc/fstab`：

```bash
sudo nano /etc/fstab
```

在末尾添加以下行：

```
master_ip:~/simpletuner/output ~/simpletuner/output nfs defaults 0 0
```

---

#### **其他注意事项：**

- **用户权限：** 确保 `ubuntu` 用户在两台机器上的 UID/GID 一致，保证文件权限一致。可用 `id ubuntu` 查看。

- **防火墙设置：** 若启用防火墙，需允许 NFS 流量。在 master 上运行：

  ```bash
  sudo ufw allow from slave_ip to any port nfs
  ```

- **时钟同步：** 分布式环境应保持系统时钟同步，可使用 `ntp` 或 `systemd-timesyncd`。

- **测试 DeepSpeed 检查点：** 运行一个小型 DeepSpeed 作业确认检查点正确写入 master 目录。


## 数据加载器配置

超大数据集的高效管理是一个挑战。SimpleTuner 会自动在各节点间对数据集分片，并将预处理分发到集群中每张 GPU，同时使用异步队列与线程保持吞吐。

### 多 GPU 训练的数据集规模

当跨多个 GPU 或节点训练时，数据集必须包含足够样本以满足**有效批大小**：

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

**计算示例：**

| 配置 | 计算 | 有效批大小 |
|--------------|-------------|---------------------|
| 1 节点、8 GPU、batch_size=4、grad_accum=1 | 4 × 8 × 1 | 32 样本 |
| 2 节点、16 GPU、batch_size=8、grad_accum=2 | 8 × 16 × 2 | 256 样本 |
| 4 节点、32 GPU、batch_size=8、grad_accum=1 | 8 × 32 × 1 | 256 样本 |

每个纵横比桶都必须包含至少这么多样本（考虑 `repeats`），否则训练会失败并给出详细错误信息。

#### 小数据集解决方案

若数据集小于有效批大小：

1. **降低批大小** - 减小 `train_batch_size` 以降低内存需求
2. **减少 GPU 数量** - 使用更少 GPU（训练会变慢）
3. **增加 repeats** - 在 [dataloader 配置](DATALOADER.md#repeats) 中设置 `repeats`
4. **启用自动超订** - 使用 `--allow_dataset_oversubscription` 自动调整 repeats

`--allow_dataset_oversubscription`（见 [OPTIONS.md](OPTIONS.md#--allow_dataset_oversubscription)）会自动计算并应用所需的最小 repeats，非常适合原型验证或小数据集实验。

纯音频训练也按数据并行进程划分每个时长桶。同一副本中的上下文并行进程共享分到的样本。若 VAE 准备阶段从训练索引中移除了样本，各进程会在采样前重新划分已保存的样本集合。

对于已建立索引且采用原生采样的 Webshart Parquet 采集数据集，每个进程打开预处理成员视图并按批读取样本引用。支持的图像裁剪几何信息按分片缓存在磁盘上。请将该缓存放在相应进程都可访问的存储上，并保持源对象和清单固定。从检查点恢复时请保持数据集规则、随机种子、采样策略、进程数、批大小和梯度累积设置一致。预取会缓冲批次，检查点记录训练已消耗的批次。

使用顺序 `shard_local` 时，各数据并行 rank 访问相同的分片窗口，各自读取批次中分配到的样本。原生采样器会将未填满的宽高比分桶保留到下一窗口。恢复时会重新打开保存的窗口，从上次实际消耗的批次之后继续读取。

### 图像扫描/发现过慢

**discovery** 后端目前限制纵横比桶数据采集为单节点。这在超大数据集中会非常慢，因为每张图像都必须从存储读取以获取几何信息。

为规避该问题，建议使用 [parquet metadata_backend](DATALOADER.md#parquet-caption-strategy-json-lines-datasets)。这样可按你的方式预处理数据。正如链接文档所示，parquet 表包含 `filename`、`width`、`height`、`caption` 列，可高效完成分桶。


### Webshart 缓存与启动调优 { #webshart-cache-and-startup }

在每个工作节点的本地 SSD 或 NVMe 上保留持久缓存，用来存放 Webshart 目录、提示词元数据、几何信息和已下载的分片。同一主机上的 rank 如果会复用相同的物理分片，就共享该数据集的缓存目录。检查点仍放在分布式作业的共享存储中。H200 训练的 DataComp 使用共享的顺序窗口，部分数据集则由各 rank 独占分片。单机 L40S 训练的大多数数据集使用共享的顺序窗口，包括配对的图像编辑数据。

#### 按需加载已建立索引的数据集

在所有工作节点上安装相同的 Webshart 版本。使用已包含图像尺寸和提示词的索引。对于 TAR，将 `source` 指向图像分片，`metadata` 指向对应的 Webshart 索引。对于内嵌图像的 Parquet，使用 `"format": "parquet"`，并将 `source` 指向 Hub 数据集或 S3 前缀。采集数据若有独立清单，请设置 `webshart.manifest`。列名不同时，请配置 `webshart.columns`。在各工作节点上配置凭据，例如用 `HF_TOKEN` 访问受限的 Hub 数据源，用 `AWS_PROFILE` 访问 S3 端点。数据源选项见[数据加载器参考](DATALOADER.md#webshart-datasets)。

在每个工作节点的环境中将 `WEBSHART_CACHE_ROOT` 设置为本地缓存路径，例如 `/mnt/nvme/webshart`。下面的 `multidatabackend.json` 示例使用 Hub 上的 TAR 数据和单独的元数据索引。请替换仓库 ID，并按实际分片大小设置缓存。需要指定索引字段时，可设置 `webshart.caption_key`，例如用 `json_label` 读取结构化提示词。

```json
[
  {
    "id": "training-images",
    "type": "webshart",
    "dataset_type": "image",
    "source": "your-org/image-shards",
    "metadata": "your-org/image-shard-index",
    "metadata_backend": "webshart",
    "caption_strategy": "webshart",
    "resolution": 512,
    "resolution_type": "pixel_area",
    "crop": false,
    "vae_cache_disable": true,
    "text_embeds": "online-text",
    "webshart": {
      "format": "tar",
      "cache_dir": "{env:WEBSHART_CACHE_ROOT}/training-images",
      "sampling_policy": "shard_local",
      "sampling_order": "sequential",
      "shard_cache_gb": 128,
      "parallel_downloads": 4
    }
  },
  {
    "id": "online-text",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "{env:WEBSHART_CACHE_ROOT}/online-text",
    "text_cache_encode_only": true
  }
]
```

在训练配置中设置正数 `max_train_steps` 和 `data_backend_sampling: "uniform"`，让符合条件的图像数据集在冷启动时逐个准备分片窗口。示例中的文本后端只对当前选中的批次进行编码。潜空间模型可用 `vae_cache_disable` 按需进行 VAE 编码。像素空间模型直接使用图像像素。在线编码能减少启动准备和编码产物的存储开销，但训练时会占用额外算力和内存。

启动时，在日志中查找 `Preparing Webshart geometry as training opens shard windows`。训练器仍会打开目录并读取经过的分片窗口的元数据。自动数据集加权、基于数据集的验证以及部分配对数据集需要完整视图，会使用索引准备流程。兼容的已有索引可以复用。冷启动时保留宽高比发现功能。从检查点恢复时，请保持源快照、采样设置、rank 布局及批量大小一致。按窗口准备时请留空 `max_num_samples`。如果希望验证时无需打开完整的数据集视图，可使用 `validation_prompt_library` 代替 `validation_using_datasets`。 若目录提供物理行数，严格限制轮数时也可按窗口读取。参见[采样条件](DATALOADER.zh.md#webshart-datasets)。

#### 分别计算磁盘缓存容量和预读额度

1. **估算每台主机的需求。** 从清单或源对象列表获取压缩后的分片大小。使用顺序 `shard_local` 时，各 rank 读取同一批分片窗口的不同样本。使用 `rank_shard_local` 时，计算该主机所有数据并行 rank 所拥有的分片并集。此策略要求每个数据并行 rank 至少分到一个分片。优先从每台主机共享一个目录开始。使用 `{global_rank}` 或各 rank 独立的分片顺序时，应分别计算每个缓存的预算，并计入重复下载。
2. **按复用范围确定容量。** 如果分配到的分片全部放得下，就将它们保留在缓存里。H200 每台主机的 Photo Aesthetics 分片占 87–95 GiB，因此预留了 96 GiB。更大的数据集可以按当前窗口、跨窗口保留的宽高比分桶和下一窗口所需的不同分片计量。字节数除以 `1024^3` 即为 GiB。将节点上各独立缓存目录的上限相加，并为锁定中的分片、临时下载、目录与几何数据、重新打包的 Parquet 副本，以及同盘上的检查点预留空间。
3. **设置预读额度。** 工作进程环境中的 `SIMPLETUNER_WEBSHART_PREFILL_GIB` 对每个 Webshart 数据集的推测性预取设限，与 `webshart.shard_cache_gb` 分开。即使设为 `0`，当前窗口只要放得下仍可预取。L40S 上最大的三个 DALL·E TAR 共约 28.2 GiB。29 GiB 的预读额度配合 128 GiB 的磁盘缓存，覆盖了当前、跨窗口保留和下一批分片。这些是实际测量值。请调整 `parallel_downloads` 或只控制后台下载的 `SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS`，让下一批分片提前到达。并发下载过多会与前台读取争抢资源，并占用更多临时磁盘空间。字节额度需要支持 `sequential_prefill(max_bytes=...)` 的 Webshart 版本。
4. **比较冷缓存与热缓存。** 检查各数据集的缓存增长或淘汰情况、远程传输字节数，以及最慢 rank 的批次耗时。设 `SIMPLETUNER_LOG_LEVEL=DEBUG` 可查看分片数、前台获取分片租约的等待时间和图像读取时间。缓存文件增长量不包含直接的范围读取流量。如果热缓存仍在反复下载同一批分片，先减少每批触及的分片数或降低推测性预取。两个训练作业都只对 LAION 使用 512 像素的正方形中心裁剪，改动后观测到的批次各只访问一个分片。能接受原始构图损失时才采用此方法。

整分片缓存可以在分片被反复使用时减少远程读取。冷缓存未命中需要下载整个分片，并占用本地磁盘。当复用率低或分片过大时，设 `shard_cache_gb: 0` 可使用带索引的范围读取。即使启用了整分片缓存，稀疏的 Parquet 批次也可以使用范围读取。恢复训练时若只需调整一个缓存的容量，可在工作节点环境中设置 `SIMPLETUNER_WEBSHART_SHARD_CACHE_GIB='{"training-images": 96}'`，并使用实际的数据集 ID。磁盘额度会改变，采样器检查点会保留。裁剪和采样策略会改变数据集布局，应在新的训练作业中测试。

### 存储空间

超大数据集（尤其使用 T5-XXL 文本编码器）会对原始数据、图像嵌入与文本嵌入占用巨量存储。

#### 云存储

使用 Cloudflare R2 等提供商可以以较低费用存储超大数据集。

关于在 `multidatabackend.json` 中配置 `aws` 类型，见 [dataloader 配置指南](DATALOADER.md#local-cache-with-cloud-dataset)。

- 图像数据可存于本地或 S3
  - 若在 S3，预处理速度受网络带宽影响
  - 若在本地，则**训练**时无法利用 NVMe 吞吐
- 图像嵌入与文本嵌入可分别存于本地或云端
  - 将嵌入放在云端对训练速率影响很小，因为会并行获取

理想情况下，所有图像与嵌入都存于云存储桶，可显著降低预处理与恢复训练的风险。

#### 按需 VAE 编码

当存储 VAE 潜变量缓存不现实（存储受限或共享存储访问慢）时，可使用 `--vae_cache_disable`。它会完全禁用 VAE 缓存，训练时按需编码图像。

这会增加 GPU 计算负载，但显著降低存储需求与缓存潜变量的网络 I/O。

#### 保留文件系统扫描缓存

如果数据集过大导致扫描新图像成为瓶颈，可在每个 dataloader 配置条目添加 `preserve_data_backend_cache=true`，避免重新扫描后端。

**注记**：此时应使用 `image_embeds` 数据后端类型（[详情](DATALOADER.md#local-cache-with-cloud-dataset)），以便在预处理被中断时将缓存列表独立保存。这将避免启动时重新扫描**图像列表**。

#### 数据压缩

在 `config.json` 中添加以下内容以启用数据压缩：

```json
{
    ...
    "--compress_disk_cache": true,
    ...
}
```

这会使用内联 gzip 减少大型文本/图像嵌入占用的磁盘空间。

## 通过 🤗 Accelerate 配置

使用 `accelerate config`（`~/.cache/huggingface/accelerate/default_config.yaml`）部署 SimpleTuner 时，这些设置会优先于 `config/config.env`。

一个不包含 DeepSpeed 的 Accelerate default_config 示例：

```yaml
# this should be updated on EACH node.
machine_rank: 0
# Everything below here is the same on EACH node.
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: MULTI_GPU
downcast_bf16: 'no'
dynamo_config:
  dynamo_backend: NO
enable_cpu_affinity: false
main_process_ip: 10.0.0.100
main_process_port: 8080
main_training_function: main
mixed_precision: bf16
num_machines: 4
num_processes: 32
rdzv_backend: static
same_network: false
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

### DeepSpeed

本文不展开太多细节，详见 [专页](DEEPSPEED.md)。

在多节点上使用 DeepSpeed 优化训练时，尽可能选择最低的 ZeRO 等级是**关键**。

例如，80G NVIDIA GPU 可使用 ZeRO 级别 1 的卸载来训练 Flux，从而显著降低开销。

添加如下行：

```yaml
# Update this from MULTI_GPU to DEEPSPEED
distributed_type: DEEPSPEED
deepspeed_config:
  deepspeed_multinode_launcher: standard
  gradient_accumulation_steps: 1
  gradient_clipping: 0.01
  zero3_init_flag: false
  zero_stage: 1
```

### torch compile 优化

为了获得额外性能（但可能带来兼容性问题），可在每个节点的 YAML 配置中添加如下内容启用 torch compile：

```yaml
dynamo_config:
  # Update this from NO to INDUCTOR
  dynamo_backend: INDUCTOR
  dynamo_mode: max-autotune
  dynamo_use_dynamic: false
  dynamo_use_fullgraph: false
```

## 预期性能

- 4 台 H100 SXM5 节点通过本地网络连接
- 每节点 1TB 内存
- 训练缓存来自同区域 S3 兼容数据后端（Cloudflare R2）的共享流式读取
- 每个加速器批大小 **8**，不使用梯度累积
  - 总有效批大小为 **256**
- 分辨率 1024px，并启用分桶
- **速度**：使用 1024x1024 数据全秩训练 Flux.1-dev（12B）时，每步约 15 秒

降低批大小、降低分辨率并启用 torch compile 可使速度达到**每秒迭代数**级别：

- 分辨率降至 512px 且禁用分桶（仅方形裁剪）
- 将 DeepSpeed 优化器从 AdamW 换为 Lion fused
- 启用 torch compile 的 max-autotune
- **速度**：每秒 2 次迭代

## GPU 健康监控

SimpleTuner 包含自动 GPU 健康监控功能，用于尽早检测硬件故障。这在分布式训练中尤为重要，因为单个 GPU 故障可能会浪费整个集群的计算时间和成本。

### GPU 断路器

**GPU 断路器** 始终启用并监控：

- **ECC 错误** - 检测不可纠正的内存错误（对 A100/H100 GPU 很重要）
- **温度** - 接近热关机阈值时发出警报
- **降频** - 检测因热或功率问题导致的硬件降速
- **CUDA 错误** - 捕获训练期间的运行时错误

当检测到 GPU 故障时：

1. 发送 `gpu.fault` webhook（如果已配置）
2. 断路器打开以防止在故障硬件上继续训练
3. 训练干净退出，以便编排器可以终止实例

### Webhook 配置

在 `config.json` 中配置 webhook 以接收 GPU 故障警报：

```json
{
  "--webhook_config": "config/webhooks.json"
}
```

Discord 警报的 `webhooks.json` 示例：

```json
{
  "webhook_url": "https://discord.com/api/webhooks/...",
  "webhook_type": "discord"
}
```

### 多节点注意事项

在多节点训练中：

- 每个节点运行自己的 GPU 健康监控
- 任何节点上的 GPU 故障都会从该节点触发 webhook
- 由于分布式通信失败，所有节点上的训练作业都会失败
- 编排器应监控集群中任何节点的故障

详细的 webhook 负载格式和编程访问，请参阅 [弹性基础设施](experimental/cloud/RESILIENCE.zh.md#gpu-circuit-breaker)。

## 分布式训练注意事项

- 每个节点必须拥有相同数量的加速器
- 仅 LoRA/LyCORIS 可量化，因此全量分布式模型训练需要 DeepSpeed
- 这是高成本操作，较大的批大小可能比预期更慢，需要增加 GPU 数量。应仔细平衡成本预算。
- （DeepSpeed）使用 ZeRO 3 训练时可能需要禁用验证
- （DeepSpeed）使用 ZeRO 3 保存时会生成分片检查点，但 ZeRO 1 和 2 的行为符合预期
- （DeepSpeed）需要使用 DeepSpeed 的 CPU 优化器，因为它负责处理优化器状态的分片与卸载
