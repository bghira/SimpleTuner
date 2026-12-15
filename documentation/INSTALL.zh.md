# 设置

## 安装

### Docker 镜像

在 Linux x86-64 主机上，确认 Docker 可以使用 NVIDIA GPU，且显卡驱动支持 CUDA 13.2，然后拉取[预构建的 SimpleTuner 镜像](https://ghcr.io/bghira/simpletuner)。

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

启动 WebUI 的步骤见 [Docker 指南](DOCKER.zh.md)。在 Windows 上，请通过 WSL2 使用 Docker。

### Pip 安装方法

您可以通过 pip 简单地安装 SimpleTuner，这是大多数用户推荐的方式：

```bash
# for CUDA
pip install 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# for CUDA 13.2 / Blackwell (NVIDIA B-series GPUs)
pip install 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# for ROCm
pip install 'simpletuner[rocm]' --extra-index-url https://download.pytorch.org/whl/rocm10.0 --extra-index-url https://download.pytorch.org/whl/cpu
# for Apple Silicon
pip install 'simpletuner[apple]'
# for CPU-only (not recommended)
pip install 'simpletuner[cpu]'
# for JPEG XL support (optional)
pip install 'simpletuner[jxl]'

# development requirements (optional, only for submitting PRs or running tests)
pip install 'simpletuner[dev]'
```

`cuda` 和 `cuda13` 均选择 PyTorch 2.15 和 CUDA 13.2。这些扩展不再支持 CUDA 12，请使用兼容 CUDA 13.2 的驱动。Apple Silicon 和 CPU 安装也要求 PyTorch 2.15；TorchAO 已更新至 0.18。两个 nightly 别名均使用 CUDA 13.2，并共享 `SIMPLETUNER_CUDA_NIGHTLY_*` 覆盖设置。

ROCm 扩展选择 ROCm 10.0 的 PyTorch 2.15.0 和仅含 Python 的 TorchAO 0.17.0 wheel（`+cpu`）。TorchAO 的 PyTorch/Triton 运算仍在 AMD GPU 上运行。PyTorch 会安装匹配的 `triton-rocm` 包；请勿同时安装通用的 `triton` 包。

`cuda` 和 `cuda13` 扩展包含 KohakuFA-CuTe 所需的 CUTLASS DSL、TVM FFI 和 Ninja。请准备好 C++20 编译器；扩展模块将在首次使用时编译。

#### CUDA 扩展 {#cuda-extensions}

如果需要编译 CUDA 扩展，请使用 CUDA 开发镜像，或安装与 `torch.version.cuda` 一致的 CUDA 工具包。SimpleTuner 5.2.0 的 `cuda` 和 `cuda13` 扩展依赖会安装 CUDA 13.2 版 wheel，因此请使用 CUDA 13.2 工具包。把 `nvcc` 加入 `PATH`；如果构建过程需要工具包的安装路径，请设置 `CUDA_HOME`。

#### Transformer Engine FP8

Transformer Engine 需要针对已安装的 PyTorch 编译。请先安装上面的 `cuda` 扩展和 CUDA 13.2 开发工具包，然后在已激活的虚拟环境中运行以下命令。如果工具包安装在其他位置，请调整 `CUDA_HOME`。

```bash
pip install setuptools wheel pybind11 cmake ninja
export CUDA_HOME=/usr/local/cuda-13.2
export CUDNN_PATH="$(python -c 'import nvidia.cudnn; print(next(iter(nvidia.cudnn.__path__)))')"
export CPLUS_INCLUDE_PATH="$(python -c 'import nvidia.nccl; print(next(iter(nvidia.nccl.__path__)))')/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
pip install --no-build-isolation 'simpletuner[cuda13-transformerengine]' --extra-index-url https://download.pytorch.org/whl/cu132
```

### Git 仓库方法

对于本地开发或测试，您可以克隆 SimpleTuner 仓库并设置 Python 虚拟环境：

```bash
git clone --branch=release https://github.com/bghira/SimpleTuner.git

cd SimpleTuner

python3.13 -m venv .venv

source .venv/bin/activate
```

> ℹ️ 您可以通过在 `config/config.env` 文件中设置 `export VENV_PATH=/path/to/.venv` 来使用自定义的虚拟环境路径。

**注意：** 我们目前安装的是 `release` 分支；`main` 分支可能包含实验性功能，这些功能可能会有更好的效果或更低的内存使用。

使用自动平台检测安装 SimpleTuner：

```bash
# Basic installation (auto-detects CUDA/ROCm/Apple)
pip install -e .

# With JPEG XL support
pip install -e .[jxl]
```

**注意：** setup.py 会自动检测您的平台（CUDA/ROCm/Apple）并安装相应的依赖项。

#### NVIDIA Hopper / Blackwell 后续步骤

可选地，Hopper（或更新）设备可以使用 FlashAttention3 来改善使用 `torch.compile` 时的推理和训练性能。

您需要在 SimpleTuner 目录中激活虚拟环境后运行以下命令序列：

```bash
git clone https://github.com/Dao-AILab/flash-attention
pushd flash-attention
  pushd hopper
    python setup.py install
  popd
popd
```

> ⚠️ 目前 SimpleTuner 对 flash_attn 构建的管理支持不完善。这可能会在更新时出现问题，需要您不时手动重新运行此构建过程。

#### AMD ROCm 后续步骤

要使 AMD MI300X 可用，必须执行以下操作：

```bash
apt install amd-smi-lib
pushd /opt/rocm/share/amd_smi
  python3 -m pip install --upgrade pip
  python3 -m pip install .
popd
```

> ℹ️ **ROCm 加速默认设置**：当 SimpleTuner 检测到启用 HIP 的 PyTorch 构建时，它会自动导出 `PYTORCH_TUNABLEOP_ENABLED=1`（除非您已经设置过），以便 TunableOp 内核可用。在 MI300/gfx94x 设备上，我们还默认设置 `HIPBLASLT_ALLOW_TF32=1`，无需手动调整环境即可启用 hipBLASLt 的 TF32 路径。

### 所有平台

- 2a. **选项一（推荐）**：运行 `simpletuner configure`
- 2b. **选项二**：将 `config/config.json.example` 复制到 `config/config.json`，然后填写详细信息。

> ⚠️ 对于位于无法便捷访问 Hugging Face Hub 的国家/地区的用户，您应该在 `~/.bashrc` 或 `~/.zshrc` 中添加 `HF_ENDPOINT=https://hf-mirror.com`，具体取决于您的系统使用哪个 `$SHELL`。

#### 多 GPU 训练 {#multiple-gpu-training}

首次打开 WebUI 时，**GPU Configuration** 会显示检测到的设备。请在 **GPU Launch Strategy** 中为本地训练选择一种模式。

- **Single GPU only**. 启动一个训练进程。
- **Auto-detect available GPUs**. 使用检测到的 GPU。
- **Choose GPUs manually**. 选择 GPU ID；如果未检测到设备，可以指定进程数。
- **Use the GPU count specified in each environment**. 使用训练环境中保存的 GPU 数量。

之后可以在 **Settings → GPU Workers → Local GPU defaults** 中修改默认策略。在环境的 **Hardware** 选项卡中，保持勾选 **Use global defaults** 即可继承该策略。取消勾选后，可以为该环境指定 GPU 数量或 GPU ID。Settings 中按环境读取数量的选项名为 **Use the GPU count from each environment**。

##### 手动配置

如果不使用 WebUI，您可以直接在 `config.json` 中控制 GPU 可见性：

```json
{
  "accelerate_visible_devices": [0, 1, 2],
  "num_processes": 3
}
```

这将把训练限制在 GPU 0、1 和 2 上，启动 3 个进程。

3. 外部跟踪的默认值是 `report_to: "none"`。要使用 Weights & Biases，请在 `config.json` 中设置 `"report_to": "wandb"`，或传入 `--report_to=wandb`，然后登录：

```bash
wandb login
```

按照打印的说明找到您的 API 密钥并进行配置。

完成后，您的任何训练会话和验证数据都将在 Weights & Biases 上可用。

> ℹ️ 如果您想完全禁用 Weights & Biases 或 Tensorboard 报告，请使用 `--report_to=none`


4. 使用 simpletuner 启动训练；日志将写入 `debug.log`

```bash
simpletuner train
```

> ⚠️ 此时，如果您使用了 `simpletuner configure`，您就完成了！如果没有——这些命令可以工作，但需要进一步配置。有关更多信息，请参阅[教程](TUTORIAL.md)。

### 运行单元测试

运行单元测试以确保安装已成功完成：

```bash
python -m unittest discover tests/
```

## 高级：多配置环境

对于训练多个模型或需要在不同数据集或设置之间快速切换的用户，启动时会检查两个环境变量。

使用方法：

```bash
simpletuner train env=default config_backend=env
```

- `env` 默认为 `default`，指向本指南帮助您配置的典型 `SimpleTuner/config/` 目录
  - 使用 `simpletuner train env=pixart` 将使用 `SimpleTuner/config/pixart` 目录来查找 `config.env`
- `config_backend` 默认为 `env`，使用本指南帮助您配置的典型 `config.env` 文件
  - 支持的选项：`env`、`json`、`toml`，或者如果您依赖手动运行 `train.py` 则使用 `cmd`
  - 使用 `simpletuner train config_backend=json` 将搜索 `SimpleTuner/config/config.json` 而不是 `config.env`
  - 类似地，`config_backend=toml` 将使用 `config.env`

您可以创建包含以下一个或两个值的 `config/config.env`：

```bash
ENV=default
CONFIG_BACKEND=json
```

它们将在后续运行中被记住。请注意，这些可以与[上面](#multiple-gpu-training)描述的多 GPU 选项一起添加。

## 训练数据

[Hugging Face Hub 上](https://huggingface.co/datasets/bghira/pseudo-camera-10k)提供了一个公开可用的数据集，包含约 10k 张带有文件名作为描述的图片，可直接用于 SimpleTuner。

您可以将图片组织在单个文件夹中，或整齐地组织到子目录中。

### 图片选择指南

**质量要求：**
- 无 JPEG 伪影或模糊图片——现代模型会捕捉到这些
- 避免颗粒状的 CMOS 传感器噪点（会出现在所有生成的图片中）
- 无水印、徽章或签名（这些会被学习）
- 电影帧通常由于压缩而不起作用（请使用制作剧照代替）

**技术规格：**
- 图片最好能被 64 整除（允许无需调整大小即可重用）
- 混合使用方形和非方形图片以获得平衡的能力
- 使用多样化、高质量的数据集以获得最佳结果

### 描述（Captioning）

可以使用 [CaptionFlow](CAPTIONFLOW.zh.md) 生成描述。训练器支持以下描述来源。
- 文件名作为描述（默认）
- 使用 `--caption_strategy=textfile` 的文本文件
- JSONL、CSV 或高级元数据文件

**推荐的描述工具：**
- **InternVL2**：质量最佳但速度慢（小数据集）
- **BLIP3**：最佳轻量级选项，具有良好的指令遵循能力
- **Florence2**：最快但有些人不喜欢其输出

### 训练批次大小

您的最大批次大小取决于 VRAM 和分辨率：
```
vram use = batch size * resolution + base_requirements
```

**关键原则：**
- 使用最大的批次大小而不出现 VRAM 问题
- 更高的分辨率 = 更多 VRAM = 更小的批次大小
- 如果在 128x128 分辨率下批次大小为 1 都无法工作，则硬件不足

#### 多 GPU 数据集要求

使用多个 GPU 训练时，您的数据集必须足够大以满足**有效批次大小**：
```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

**示例：** 使用 4 个 GPU 和 `train_batch_size=4`，每个宽高比桶至少需要 16 个样本。

**小数据集的解决方案：**
- 使用 `--allow_dataset_oversubscription` 自动调整重复次数
- 在数据加载器配置中手动设置 `repeats`
- 减少批次大小或 GPU 数量

完整详情请参阅 [DATALOADER.md](DATALOADER.md#multi-gpu-training-and-dataset-sizing)。

## 发布到 Hugging Face Hub

要在完成时自动将模型推送到 Hub，请在 `config/config.json` 中添加：

```json
{
  "push_to_hub": true,
  "hub_model_name": "your-model-name"
}
```

训练前登录：
```bash
huggingface-cli login
```

## 调试

通过在 `config/config.env` 中添加以下内容来启用详细日志记录：

```bash
export SIMPLETUNER_LOG_LEVEL=DEBUG
export SIMPLETUNER_TRAINING_LOOP_LOG_LEVEL=DEBUG
```

将在项目根目录中创建一个包含所有日志条目的 `debug.log` 文件。
