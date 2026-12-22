# SimpleTuner 的 Docker

此 Docker 配置为 SimpleTuner 提供了在 Runpod、Vast.ai 以及其他 Docker 兼容主机上运行的完整环境。它针对易用性与稳定性进行了优化，集成了机器学习项目所需的工具与库。

## 拉取并运行已发布的镜像

在 Docker 可以使用 NVIDIA GPU 的 Linux x86-64 主机上，运行以下命令即可拉取 CUDA 13.2 镜像并启动 WebUI。

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
docker run --gpus all -p 127.0.0.1:8001:8001 ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

在运行 Docker 的主机上打开 [WebUI](http://localhost:8001)。已发布的标签见 [GitHub Container Registry](https://ghcr.io/bghira/simpletuner)。

注册 Vast.ai 工作节点时可选择 **Development**，也可在 **GPU Workers → Configure Worker → Storage → Image profile** 中切换。确认前请检查版本。重建容器会删除已挂载卷之外的文件。如果实例已不存在，选择将在下次租用时生效。

`ghcr.io/bghira/simpletuner-devel:5.2.0-cu132-vast.1` — 两个仓库的首个同名标签指向同一个完整镜像。后续版本的标准镜像更小。

## 容器特性

- Standard 保留了编译训练扩展所需的 CUDA 编译器。Development 还包含 Nsight Systems、Nsight Compute、CUDA-GDB 和 Compute Sanitizer。
- 包含 Git、Git LFS、FFmpeg、SSH 和构建 CUDA 扩展所需的编译器。
- 使用 Python 3.12 及与项目 CUDA extra 相同的 CUDA 13.2 PyTorch 依赖。构建时安装当前检出的代码。
- Hugging Face 和 W&B 凭据在运行时从环境变量读取。

## 快速开始

### 通过 WSL 支持 Windows（实验性）

以下指南在安装了 Dockerengine 的 WSL2 发行版中测试。


### 1. 构建容器

克隆仓库并进入包含 Dockerfile 的目录，使用以下命令构建镜像：

```bash
docker build --platform linux/amd64 -t simpletuner .
docker build --platform linux/amd64 --build-arg IMAGE_VARIANT=devel -t simpletuner-devel .
```

### 2. 运行容器

以 GPU 支持运行容器：

```bash
docker run --gpus all -it -p 127.0.0.1:8001:8001 simpletuner
```

在 Docker 主机上打开 `http://localhost:8001` 即可使用 WebUI。要使用 SSH，请将容器的 22 端口映射到本地端口并提供公钥。

### 3. 环境变量

为便于与外部工具集成，容器支持 Huggingface 与 WandB 的 token 环境变量，运行时传入：

```bash
docker run --gpus all -e HF_TOKEN='your_token' -e WANDB_API_KEY='your_token' -it -p 127.0.0.1:8001:8001 simpletuner
```

### 4. 数据卷

为实现持久化存储与宿主机/容器数据共享，可挂载数据卷：

```bash
docker run --gpus all -v /path/on/host:/workspace -it -p 127.0.0.1:8001:8001 simpletuner
```

### 5. SSH 访问

按上述步骤构建的镜像在运行任何命令时都会启动 `sshd`。入口脚本运行 `ssh-keygen -A` 生成缺失的主机密钥，确保每个容器都有独立的身份。设置 `SIMPLETUNER_DISABLE_SSH=1` 可跳过 SSH 配置和启动。SimpleTuner 在 Vast.ai 上部署工作节点时会自动设置此变量。

登录需要公钥。可通过 `SSH_PUBLIC_KEY`（Vast.ai）或 `PUBLIC_KEY`（Runpod）提供公钥，也可将公钥文件挂载到容器内的 `~/.ssh/authorized_keys`。如果两个变量都未设置，可以在启动后添加公钥。密码登录已禁用。已发布的 `5.2.0-cu132-vast.1` 版本仅在设置了公钥变量并运行 `simpletuner server` 时启动 SSH。

在 Vast.ai 上，请选择 [Entrypoint 模式](https://docs.vast.ai/guides/instances/docker-environment#launch-modes)（`args`）以使用这些设置。SSH 和 Jupyter 模式会替换镜像的入口脚本。如果 Vast 报告 `no hostkeys available`，请在 **On-start Script** 中加入以下命令，生成主机密钥并重新尝试启动 SSH。

```bash
mkdir -p /etc/ssh /run/sshd && ssh-keygen -A && service ssh start
```

### 6. 使用 SimpleTuner

SimpleTuner 已预装，可直接运行训练命令：

```bash
simpletuner configure
simpletuner train
```

配置与设置请参考 [安装文档](INSTALL.md) 和 [quickstart 指南](QUICKSTART.md)。

### 将镜像作为 GPU 工作节点运行

此示例禁用 SSH，并在前台运行工作节点，不启动 WebUI。请提供编排器 URL 和工作节点凭据。工作节点只需向编排器发起出站连接。

```bash
docker run --rm --gpus all --shm-size=16g \
  -e SIMPLETUNER_DISABLE_SSH=1 \
  -e SIMPLETUNER_ORCHESTRATOR_URL \
  -e SIMPLETUNER_WORKER_TOKEN \
  simpletuner simpletuner worker
```

在 Vast.ai 上选择 Entrypoint 启动模式，并将容器命令设为 `simpletuner worker`。SSH 和 Jupyter 模式会替换镜像的入口点。在 Runpod 中使用相同的 Pod 模板命令。

要在指定机器上租用存储空间，请打开 **GPU Workers → Configure Worker → Storage**。确认后 Vast.ai 即开始计费。对于托管工作节点，SimpleTuner 会保存新卷的选择，等到下次在同一台机器上租用替代实例时再挂载。你也可以选择已有的未挂载卷。重启实例或重建容器会保留当前的挂载。取消选择后仍会计费。请在 **Vast.ai → Volumes** 中删除不再使用的卷。

在 WebUI 中打开 **Vast.ai → Volumes**，搜索卷所在机器上的 GPU，部署工作节点时勾选 **Store dataset copies and training caches on this volume**。该选项使用 5.2.0 镜像。启动训练时选择 **Copy from this server** 即可传输本地文件。工作节点将获准复制的数据以及托管数据集中采用默认路径或相对路径的本地缓存存放在 `/workspace` 下的 `simpletuner-data` 目录。绝对路径、远程存储和输出设置保持不变。工作节点执行清理时会删除过期的副本。删除实例后缓存仍然保留。请检查两块磁盘的可用空间。Vast 对卷单独计费，直到你删除该卷。

请选用驱动支持 CUDA 13.2 的 NVIDIA 主机。将镜像设为提供商的默认项之前，请在目标 GPU 上测试。

## 额外配置

### 自定义脚本与配置

如需添加自定义启动脚本或修改配置，可扩展入口脚本（`docker-start.sh`）以满足需求。

如果此配置无法满足某些能力，请提交新的 issue。

### Docker Compose

仓库中的 `docker-compose.yml` 在端口 8001 启动 WebUI，并通过主机端口 2222 提供 SSH。它将 `./config`、`./datasets` 和 `./output` 挂载到 `/workspace/simpletuner` 下。请在仓库根目录运行以下命令。

```bash
docker compose up -d
docker compose exec simpletuner /bin/bash
```

> ⚠️ 请谨慎处理 WandB 与 Hugging Face token！建议不要将其提交到版本库，即便是私有库也不安全。生产环境应使用密钥管理存储，但超出本指南范围。
---

## 故障排查

### CUDA 版本不匹配

**症状**：应用无法使用 GPU，或在运行 GPU 加速任务时出现 CUDA 库错误。

**原因**：容器内 CUDA 版本与宿主机 CUDA 驱动版本不匹配。

**解决方案**：
1. **检查宿主机 CUDA 驱动版本**：在宿主机运行：
   ```bash
   nvidia-smi
   ```
   输出右上角会显示 CUDA 版本。

2. **匹配容器 CUDA 版本**：确保 Docker 镜像中的 CUDA 工具包版本与宿主机驱动兼容。NVIDIA 通常支持前向兼容，但应查看 NVIDIA 官方兼容矩阵。

### SSH 连接问题

**症状**：无法通过 SSH 连接容器。

**原因**：SSH key 配置错误或 SSH 服务未正确启动。

**解决方案**：
1. **检查 SSH 配置**：确认 SSH 公钥已正确添加到容器内 `~/.ssh/authorized_keys`。进入容器后检查 SSH 服务状态：
   ```bash
   service ssh status
   ```
2. 如需从本机连接，请将容器的 22 端口发布到 Docker 主机的回环接口，然后在另一个终端运行 `ssh -p 2222 root@127.0.0.1`。
   ```bash
   docker run --gpus all -it -p 127.0.0.1:2222:22 -e SSH_PUBLIC_KEY="$(cat ~/.ssh/id_ed25519.pub)" simpletuner
   ```

### 通用建议

- **日志与输出**：查看容器日志与输出中的错误或警告信息，以获取更多上下文。
- **文档与论坛**：查阅 Docker 与 NVIDIA CUDA 文档。与你使用的软件或依赖相关的社区论坛和 issue tracker 也很有帮助。
