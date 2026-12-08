# SimpleTuner Web 界面教程

## 简介

本教程将帮助您开始使用 SimpleTuner Web 界面。

## 安装依赖

对于 Ubuntu 系统，首先安装所需的软件包：

```bash
apt -y install python3.13-venv python3.13-dev
apt -y install libopenmpi-dev openmpi-bin cuda-toolkit-12-8 libaio-dev # 如果您使用 DeepSpeed
apt -y install ffmpeg # 如果训练视频模型
```

## 创建工作区目录

工作区包含您的配置、输出模型、验证图像，以及可能的数据集。

在 Vast 或类似的提供商上，您可以使用 `/workspace/simpletuner` 目录：

```bash
mkdir -p /workspace/simpletuner
export SIMPLETUNER_WORKSPACE=/workspace/simpletuner
cd $SIMPLETUNER_WORKSPACE
```

如果您想在主目录中创建：
```bash
mkdir ~/simpletuner-workspace
export SIMPLETUNER_WORKSPACE=~/simpletuner-workspace
cd $SIMPLETUNER_WORKSPACE
```

## 将 SimpleTuner 安装到您的工作区

创建虚拟环境以安装依赖：

```bash
python3.13 -m venv .venv
. .venv/bin/activate
```

### CUDA 特定依赖

NVIDIA 用户需要使用 CUDA extras 来获取所有正确的依赖：

```bash
pip install -e 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# CUDA 13 / Blackwell users (NVIDIA B-series GPUs):
# pip install -e 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# 或者，如果您通过 git 克隆：
# pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
```

Apple 和 ROCm 硬件用户还有其他 extras 可用，请参阅[安装说明](../INSTALL.md)。

## 启动服务器

使用 SSL 在端口 8080 上启动服务器：

```bash
# 对于 DeepSpeed，我们需要将 CUDA_HOME 指向正确的位置
export CUDA_HOME=/usr/local/cuda-12.8
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LD_LIBRARY_PATH

simpletuner server --ssl --port 8080
```

现在，在您的网页浏览器中访问 https://localhost:8080。

您可能需要通过 SSH 转发端口，例如：

```bash
ssh -L 8080:localhost:8080 user@remote-server
```

> **提示：** 如果您有现有的配置环境（例如，来自之前的命令行使用），您可以使用 `--env` 启动服务器，以便在服务器准备就绪后自动开始训练：
>
> ```bash
> simpletuner server --ssl --port 8080 --env my-training-config
> ```
>
> 这相当于启动服务器然后在 Web 界面中手动点击"开始训练"，但允许无人值守启动。

## 首次设置：创建管理员账户

本地训练可以使用单用户模式。如需多用户访问或托管的 Cloudflare Tunnel，请打开 **Manage Users**，创建首个管理员账户并登录。

输入您的电子邮件、用户名和安全密码。此账户将拥有完整的管理权限。

### 管理用户

设置完成后，您可以从**管理用户**页面管理用户（以管理员身份登录后可从侧边栏访问）：

- **用户**标签页：创建、编辑和删除用户账户。分配权限级别（查看者、研究员、负责人、管理员）。
- **级别**标签页：使用细粒度访问控制定义自定义权限级别。
- **认证提供者**标签页：配置外部认证（OIDC、LDAP）以实现单点登录。
- **注册**标签页：控制新用户是否可以自行注册（默认禁用）。

### 用于自动化的 API 密钥

用户可以从其个人资料或管理面板生成用于脚本访问的 API 密钥。API 密钥使用 `st_` 前缀，可以与 `X-API-Key` 标头一起使用：

```bash
curl -s http://localhost:8080/api/training/status \
  -H 'X-API-Key: st_your_key_here'
```

> **注意：** 对于私有/内部部署，请保持公开注册禁用，并通过管理面板手动创建用户账户。

## 使用 Web 界面

### 引导步骤

页面加载后，您将被询问引导问题以设置您的环境。

在 **Create Your First Environment** 步骤中，可以选择 **Set up with agent**。如果尚未启用 Agents，请选择一个已安装的编程工具并启用它。浮动聊天会带上你已选的环境设置，助手会询问完成配置所需的其他信息。

#### 配置目录

引入了特殊配置值 `configs_dir`，指向包含所有 SimpleTuner 配置的文件夹，建议将这些配置整理到子目录中 - **Web 界面将为您完成此操作**：

```
configs/
├── an-environment-named-something
│   ├── config.json
│   ├── lycoris_config.json
│   └── multidatabackend-DataBackend-Name.json
```

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/4be22081-f13d-4aed-a87c-2313ddefc8a4" />

##### 从命令行使用迁移

如果您之前在没有 Web 界面的情况下使用过 SimpleTuner，您可以指向现有的 config/ 文件夹，所有环境都将被自动发现。

#### 输出目录

选择 SimpleTuner 保存检查点和验证图像等训练输出的位置，然后点击 **Save & Continue**。

[![设置向导中的输出目录](screenshots/onboarding-output.png)](screenshots/onboarding-output.png)

#### 多 GPU 选择和配置

配置默认路径后，您将到达可以配置多 GPU 的步骤（在 NVIDIA 系统上的截图）

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

如果您有多个 GPU，只想使用第二个，这里就是您可以进行设置的地方。

> **多 GPU 用户注意：** 使用多个 GPU 训练时，您的数据集大小要求会成比例增加。有效批次大小计算为 `train_batch_size × num_gpus × gradient_accumulation_steps`。如果您的数据集小于此值，您需要在数据集配置中增加 `repeats` 设置，或在高级设置中启用 `--allow_dataset_oversubscription` 选项。有关更多详细信息，请参阅下面的[批次大小部分](#多-gpu-批次大小考虑)。

#### 创建您的第一个训练环境

如果在您的 `configs_dir` 中没有找到任何现有配置，您将被要求创建**您的第一个训练环境**。

为环境命名并选择模型家族和变体。要使用内置示例配置，请选择 **Bootstrap From Example**。点击 **Create Environment** 保存，或选择 **Set up with agent** 在聊天中继续。

[![创建第一个环境的表单及示例和智能体选项](screenshots/onboarding-first-environment.png)](screenshots/onboarding-first-environment.png)

### 切换训练环境

如果您有任何现有的配置环境，它们将显示在此下拉菜单中。

否则，我们在引导过程中刚创建的选项将已被选中并激活。

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

使用**管理配置**进入 `环境` 标签页，在那里可以找到您的环境、数据加载器和其他配置的列表。

### 配置向导

我努力提供了一个全面的设置向导，帮助您以简洁的方式配置一些最重要的设置以开始使用。

在任一步骤选择 **Send to agent**，即可带着当前选项在浮动聊天中继续设置。如果已有对话或草稿，你可以保留它，也可以为向导新建聊天。

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

从侧边栏打开 **Wizard**，在 **Model Family** 中选择要训练的架构。如果该家族有多个变体，请在下一步选择一个。

[![配置向导中的模型家族选项](screenshots/wizard-model-family.png)](screenshots/wizard-model-family.png)

#### LoRA 模型选项

如果您希望训练 LoRA，您可以在这里设置模型量化选项。

一般来说，除非您正在训练 Stable Diffusion 类型的模型，否则建议使用 int8-quanto，因为它不会损害质量，并允许更高的批次大小。

一些小型模型如 Cosmos2、Sana 和 PixArt 真的不喜欢被量化。

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### 全秩训练

选择 **Full Model**，然后在 **Acceleration Strategy** 下选择 **None**、**DeepSpeed** 或 **FSDP2**。向导会显示对应的设置。要跨 GPU 拆分注意力上下文，请将 **Context Parallel Size** 设为大于 1 的值。

[![全模型训练中选中的 FSDP2 策略](screenshots/full-rank-strategy.png)](screenshots/full-rank-strategy.png)

#### 您想训练多长时间？

您需要决定是以 epochs 还是 steps 来衡量训练时间。最终结果都差不多，尽管有些人会对其中一种方式产生偏好。

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### 通过 Hugging Face Hub 分享您的模型

可选地，您可以将最终*和*中间检查点发布到 [Hugging Face Hub](https://hf.co)，但您需要一个账户 - 您可以通过向导或发布标签页登录到 Hub。无论如何，您随时可以改变主意并启用或禁用它。

如果您选择发布模型，请注意选择 `私有仓库`，如果您不希望您的模型被公众访问。

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

#### 检查点频率

训练时，您的模型会定期保存到磁盘。保留更多检查点需要更多磁盘空间。

检查点允许稍后恢复训练，而无需重复所有步骤。保留几个检查点可以让您测试模型的多个版本，并保留最适合您的版本。

建议每 10% 保存一个检查点，不过这取决于您的训练数据量。对于小型数据集，您会希望更频繁地保存检查点，以确保没有过拟合。

极大型数据集适合使用更长的检查点间隔，以避免浪费时间写入磁盘。

<img width="508" height="485" alt="image" src="https://github.com/user-attachments/assets/c7b1cd0b-a1b9-47ec-87f9-1ecac2e0841a" />

#### 模型验证

如果您希望训练器定期生成图像，您可以在向导的这一步配置单个验证提示。向导完成后，可以在 `验证与输出` 标签页中配置多个提示库。

要在验证过程中将中间图像发送到已配置的 raw webhook，请启用 **Stream validation previews** 并设置采样步数间隔。支持的模型包括 HDiT+、DeepFloyd IF、Flux、SDXL 和 SD3。

[![验证提示词和中间预览间隔](screenshots/wizard-validation.png)](screenshots/wizard-validation.png)

对于支持参考图像的模型，用户提示库可以同时包含文本提示和图像编辑指令。在编辑条目中用 `image_path` 指定工作节点上的文件。相对路径以提示库所在目录为起点。

```json
{"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
```

想要将验证外包给您自己的脚本或服务？在向导完成后，在验证标签页中将**验证方法**切换为 `external-script` 并提供 `--validation_external_script`。您可以使用占位符将训练上下文传递到脚本中，如 `{local_checkpoint_path}`、`{global_step}`、`{tracker_run_name}`、`{tracker_project_name}`、`{model_family}`、`{huggingface_path}`，以及任何 `validation_*` 配置值（例如 `validation_num_inference_steps`、`validation_guidance`、`validation_noise_scheduler`）。启用 `--validation_external_background` 以即发即忘而不阻塞训练。

需要在检查点写入磁盘时立即触发钩子？使用 `--post_checkpoint_script` 在每次保存后立即触发脚本（在上传开始之前）。它接受相同的占位符，`{remote_checkpoint_path}` 留空。

如果您想保留 SimpleTuner 的内置发布提供者（或 Hugging Face Hub 上传），但仍想使用远程 URL 触发您自己的自动化，请改用 `--post_upload_script`。它在每次上传后运行一次，使用占位符 `{remote_checkpoint_path}`、`{local_checkpoint_path}`、`{global_step}`、`{tracker_run_name}`、`{tracker_project_name}`、`{model_family}`、`{huggingface_path}`。SimpleTuner 不捕获脚本的输出 - 直接从您的脚本发出任何跟踪器更新。

示例钩子：

```bash
--post_upload_script='/opt/hooks/notify.sh {remote_checkpoint_path} {tracker_project_name} {tracker_run_name}'
```

其中 `notify.sh` 将 URL 发布到您的跟踪器 Web API。随意适配到 Slack、自定义仪表板或任何其他集成。

工作示例：`simpletuner/examples/_shared/external-validation/replicate_post_upload.py` 演示了使用 `{remote_checkpoint_path}`、`{model_family}`、`{model_type}`、`{lora_type}` 和 `{huggingface_path}` 在上传后触发 Replicate 推理。

另一个示例：`simpletuner/examples/_shared/external-validation/wavespeed_post_upload.py` 调用 WaveSpeed API 并轮询结果，使用相同的占位符。

Flux 专用示例：`simpletuner/examples/_shared/external-validation/fal_post_upload.py` 调用 fal.ai Flux LoRA 端点；它需要 `FAL_KEY` 并且仅在 `model_family` 包含 `flux` 时运行。

本地 GPU 示例：`simpletuner/examples/_shared/external-validation/use_second_gpu.py` 在另一个 GPU 上运行 Flux LoRA 推理（默认为 `cuda:1`），即使没有上传发生也可以使用。

#### 记录训练统计

选择 **SimpleTuner (Local)**，将指标和验证样本保存到训练输出目录。打开 **Metrics → Training Runs** 即可查看。也可以选择外部跟踪服务或 **None**。

[![已选 SimpleTuner (Local) 的日志平台设置](screenshots/wizard-logging.png)](screenshots/wizard-logging.png)

注意：您的任何个人数据、训练日志、标题或数据都**永远不会**发送给 SimpleTuner 项目开发者。您的数据控制权在**您**手中。

#### 数据集配置

要继续使用当前配置，请选择 **Keep existing datasets**；要打开数据集向导，请选择 **Create new dataset**。

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

##### 数据集向导

如果您选择创建新数据集，您将看到以下向导，它将引导您完成添加本地或云数据集的过程。

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

选择数据集类型和存储位置。支持音频的模型会显示 **Audio Dataset**。对于 TAR 或 Parquet 格式的图像分片，请选择 **webshart dataset**。

[![数据集类型与存储选项，包括 webshart](screenshots/dataset-type.png)](screenshots/dataset-type.png)

已登录的管理员可在数据集的存储设置中打开 **Browse Cloudflare R2 buckets**，按管辖区域选择存储桶。

对于本地数据，请打开 **Browse directories**。选择 **Use Current** 使用当前文件夹，或单击子文件夹后选择 **Select: 文件夹名** 确认。这里也可以使用 **New Folder** 和 **Upload**。

[![本地目录选择器中选中的 portraits 文件夹](screenshots/dataset-directory.png)](screenshots/dataset-directory.png)

之后，您将被引导配置分辨率值和裁剪。

当您到达配置标题的步骤时，请**仔细考虑**哪个选项是正确的。

如果您只想使用单个触发词，那就是**实例提示**选项。

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### 可选：从浏览器上传数据集

如果您的图像和标题还没有在服务器上，数据集向导现在在**浏览目录**旁边包含一个**上传**按钮。您可以：

- 在配置的数据集目录下创建一个新的子文件夹，然后上传单个文件或 ZIP（接受图像以及 .txt/.jsonl/.csv 元数据）。
- 让 SimpleTuner 将 ZIP 解压到该文件夹中（适用于本地后端的大小；非常大的档案将被拒绝）。
- 立即在浏览器中选择刚上传的文件夹，无需离开界面即可继续向导。

##### 编辑工作节点的数据集配置

在 **Datasets** 中，只读配置旁会显示工作节点名称。选择 **Pull locally** 将配置复制到服务器。

[![studio-gpu 的只读配置和 Pull locally 按钮](screenshots/worker-dataset-pull.png)](screenshots/worker-dataset-pull.png)

选择 **Enable local copy**，编辑数据集并保存。更改会在下次运行时生效。扫描使用服务器的存储凭据，远程训练使用工作节点的凭据。

[![本地副本可用时显示的 Enable local copy 按钮](screenshots/worker-dataset-enable.png)](screenshots/worker-dataset-enable.png)

#### 学习率、批次大小和优化器

完成数据集向导后（或如果您选择保留现有数据集），您将获得优化器/学习率和批次大小的预设。

这些只是帮助新手在前几次训练运行中做出更好选择的起点 - 对于有经验的用户，使用**手动配置**获得完全控制。

**注意**：如果您计划稍后使用 DeepSpeed，这里的优化器选择并不重要。

##### 多 GPU 批次大小考虑 {#多-gpu-批次大小考虑}

使用多个 GPU 训练时，请注意您的数据集必须适应**有效批次大小**：

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

如果您的数据集小于此值，SimpleTuner 将引发错误并提供具体指导。您可以：
- 减少批次大小
- 增加数据集配置中的 `repeats` 值
- 在高级设置中启用**允许数据集超额订阅**以自动调整重复次数

有关数据集大小的更多详细信息，请参阅 [DATALOADER.md](../DATALOADER.md#multi-gpu-training-and-dataset-sizing)。

<img width="1118" height="1015" alt="image" src="https://github.com/user-attachments/assets/25d5650d-e77b-42fe-b749-06c0ec92b1e2" />

#### 内存优化预设

打开 **Model**。如果显示简易模式，请将其关闭以查看完整表单。在 **Memory Optimisation** 下选择 **Load Presets**。

[![Model 标签页内存优化设置中的 Load Presets 按钮](screenshots/model-memory-section.png)](screenshots/model-memory-section.png)

选择适合模型的预设，点击 **Apply to Form**，然后点击 **Save** 保存环境。

[![可应用到表单的 Balanced 块交换预设](screenshots/memory-presets.png)](screenshots/memory-presets.png)

#### 审查并保存

检查设置摘要。如需修改，请选择 **Edit**，然后点击 **Finish** 将设置应用到当前环境。

[![带 Edit 和 Finish 按钮的向导摘要](screenshots/wizard-review.png)](screenshots/wizard-review.png)

打开 **Environments** 管理已保存的配置。关闭介绍面板即可查看环境列表。

[![训练环境介绍和配置类别](screenshots/training-environments.png)](screenshots/training-environments.png)

首次打开 **Basic** 标签页时会显示 **Quick Start — Easy Mode**。关闭面板即可查看完整表单，在其中启用 **Use environment defaults** 可以继承 Default 环境的设置。

[![Basic 标签页中的快速入门面板](screenshots/basic-easy-mode.png)](screenshots/basic-easy-mode.png)

在 **Training Events** 中，可按工作节点筛选日志或在图库中打开已完成的验证图像。关闭服务器时默认选中 **Stop local jobs**，可另选 **Stop worker jobs**。取消勾选 **Stop local jobs** 可让本地训练继续，并在服务器重启后重新连接。

可使用标题栏的箭头折叠 **Training Progress**。对于远程训练，在 **Checkpoints** 中选择检查点并打开 **Validation Gallery**，即可浏览缩略图预览之外的图像。在终端运行 `simpletuner monitor JOB_ID` 可查看同一作业的日志、验证输出及数据集配置。

## 代理 { #notification-agents }

- **连接编程工具。** 以管理员身份打开 **Administration → Agents → Configuration**，点击 **Set up an agent**。选择服务器上已安装的工具。如果工具需要登录，请使用运行 SimpleTuner 的系统账户登录，然后依次点击 **Continue → Enable agents**。

![设置向导中已选中 Codex，可以点击 Continue 继续](screenshots/agents-setup.png)

- **询问训练情况。** 打开 **Interact**，试着问“现在正在训练什么？”或“帮我看看最新的验证图像”。开启 **Provide extra info to agent** 可分享所选环境的相关信息。在其他页面点击机器人按钮也能打开聊天。

![Interact 聊天框中已输入有关当前训练的问题，等待发送](screenshots/agents-interact.png)

- **自动执行任务。** 在 **Templates** 中查看或编写指令。默认关闭自动运行。内置修复模板可以修改文件并发起拉取请求，启用前请先阅读其指令。
- **查看结果。** 打开 **Runs → View log**，查看工具为该作业执行了哪些操作。

如需从终端聊天或管理模板，请参阅[代理指南](AGENTS_GUIDE.zh.md)。

## 本地训练指标

选择 **SimpleTuner (Local)** 作为 logging platform，然后打开 **Metrics → Training Runs**。文件格式、离线报告、压缩和 API 请参阅[本地训练指标](LOCAL_METRICS.md)。
