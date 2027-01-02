# 本地训练指标

SimpleTuner 可以在不使用外部服务的情况下记录训练指标：

```json
{"report_to": "simpletuner"}
```

使用逗号分隔值（例如 `report_to=simpletuner,wandb`）可同时启用本地 tracker 和外部 tracker。它适用于所有模型系列；在 DDP 下仅主进程写入文件。

**Training Runs** 也会显示活跃 worker 上报的进度，包括使用 `report_to: none` 的任务。选择任务即可查看损失、学习率和吞吐量曲线。如果数据充足，服务器会以五秒的分辨率保留近期样本，并随着运行时间增加逐步降低较早样本的密度。服务器重启后仍可查看已保存的样本。离线报告、验证媒体和 timestep 分布仍从环境保存的输出中读取。

## 合并环境

等待排队和运行中的任务结束后，在 **Environment → Model** 中勾选两个或更多已保存的环境，点击 **Merge**。选择要保留的名称。如果选中了 `default`，则必须保留该名称。每项差异默认使用最近修改的环境中的值，包括 **Not set**（未设置）。可以选择其他环境的值或点击 **Edit** 编辑。相同的设置无需检查。

**Merge** 会在 WebUI 状态目录的 `environment-merges/` 下备份原始配置。列表中只保留选定的环境。数据加载器的路径保持不变。SimpleTuner 会将本地历史记录合并到选定的 `output_dir`，复制已索引的验证媒体并重新生成报告。你的 worker 运行记录会归入保留的环境，并保留原任务 ID。

勾选 **Save each environment as a version** 即可预览创建顺序。**Version history** 会按创建时间从新到旧显示每个原始环境的名称和创建日期，包括保留环境在应用合并设置前的配置。你可以比较或恢复任何版本。请保留 `environment-merges/` 下的本地备份，以便访问这些版本。无需安装 Git 或启用 Git Mirror。已有的 Git 提交也会显示在历史记录中。

如需集中存放检查点，请选择一个已保存的 `output_dir` 并勾选 **Move outputs and checkpoints here**。否则其他文件将保留在原处。移动操作要求各本地目录彼此独立，位于输出根目录下且属于同一文件系统。重名文件会添加后缀。源指标和验证媒体仍保留在原处。

## 输出文件

- `training_metrics.jsonl`：按 step 追加的标量记录。
- `training_metrics.json`：原子写入的运行清单、状态和指标名称。
- `validation_media.jsonl`：验证图像、视频和音频索引。
- `timestep_distribution.jsonl`：启用 `log_timestep_distribution` 后，按全局训练步分组记录的时间步样本。
- `training_report.html`：无需服务器即可打开的独立报告。

恢复训练时会追加记录。HTML 使用相对媒体路径，因此应与输出目录一起归档。

当 tracker 本身不收集系统遥测时，SimpleTuner 会为该 tracker 记录 CPU、内存、磁盘、网络和 GPU 的数值指标。WandB 会被跳过，因为它的客户端已经报告主机指标。

## WebUI 与 API

打开 **Metrics** 和 **Training Runs**，可按 step 或分钟查看标量、查看 timestep 分布、按 step 浏览验证图库并打开离线报告。在 **System** 中，使用 **Machine** 选择编排服务器或有权查看的 worker。更新后的 worker 会随心跳发送 GPU 读数、CPU 使用率和内存使用率。GPU 图表的历史记录按机器区分，页面会标明数据已过期或尚未收到。

**Training timings** 显示已有的最新单步实际耗时、平均和滚动窗口步率、样本速率及预计剩余时间。单步耗时、步率和预计剩余时间均不计入生成验证样本和计算验证损失所用的时间。每个数值旁边都会标明采样步数。本地运行使用 SimpleTuner 记录器。多节点作业的数值由 rank 0 上报，不是逐个 GPU 的测量结果。该面板使用现有遥测数据，不会启用性能分析器。

在两个不同的训练步生成验证样本后，**Median validation interval** 会显示相邻两轮验证采样完成时间之差的中位数。无论有多少条提示词或输出，每个训练步只计一次。恢复训练时会重新开始统计。

对于启用了源分片缓存、且所装 Webshart 支持下载统计的远程数据集，可展开计时下方的 **Dataset runtime**。Rank 0 上报会话内的缓存命中、未命中和淘汰次数、按原因汇总的填充耗时，以及近期分片的下载总次数。**carry over** 表示宽高比分桶调度器的结转请求。缓存未命中时也可能只读取所需范围，不一定下载整个分片。

要使用 Prometheus，请在 **Metrics → System** 中启用 **Workers** 类别。`/api/metrics/prometheus` 导出有权查看的 worker 的最新硬件读数和活跃训练样本。指标包含 `worker_id` 标签，设备使用 `gpu_index`，训练使用 `job_id`。时间戳指标表示最近一次收到样本的时间。过期的硬件读数会被省略。

```text
GET /api/metrics/training/runs
GET /api/metrics/training/jobs/{job_id}
GET /api/metrics/training/runs/{environment}?max_points=2000&metric=train_loss
GET /api/metrics/training/runs/{environment}/media/{path}
GET /api/metrics/training/runs/{environment}/report
```

本地运行的 API 只解析已配置 environment 的输出目录。若要减小归档大小，可设置 `validation_image_format=webp` 和 `validation_image_quality=90`；默认仍为 PNG。

将 `validation_image_format` 设置为 `jxl` 即可保存 JPEG XL。请安装 `simpletuner[jxl]` 可选依赖，并使用支持 `image/jxl` 的浏览器查看图库或报告。
