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

首次启动时，SimpleTuner 需要您创建一个管理员账户。当您首次访问 Web 界面时，您将看到一个设置屏幕，提示您创建第一个管理员用户。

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

对于新用户，配置和数据集的默认位置将是 `~/.simpletuner/`，建议将您的数据集移动到有更多空间的地方：

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/c5b3ab53-654e-4a9b-8e2d-7951f11619ef" />


#### 多 GPU 选择和配置

配置默认路径后，您将到达可以配置多 GPU 的步骤（在 NVIDIA 系统上的截图）

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

如果您有多个 GPU，只想使用第二个，这里就是您可以进行设置的地方。

> **多 GPU 用户注意：** 使用多个 GPU 训练时，您的数据集大小要求会成比例增加。有效批次大小计算为 `train_batch_size × num_gpus × gradient_accumulation_steps`。如果您的数据集小于此值，您需要在数据集配置中增加 `repeats` 设置，或在高级设置中启用 `--allow_dataset_oversubscription` 选项。有关更多详细信息，请参阅下面的[批次大小部分](#多-gpu-批次大小考虑)。

#### 创建您的第一个训练环境

如果在您的 `configs_dir` 中没有找到任何现有配置，您将被要求创建**您的第一个训练环境**：

<img width="500" height="640" alt="image" src="https://github.com/user-attachments/assets/2110287a-16fd-4f87-893b-86d2a555a10f" />

使用**从示例引导**选择一个示例配置作为起点，或者只需输入一个描述性名称并创建一个随机环境，如果您更喜欢使用设置向导。

### 切换训练环境

如果您有任何现有的配置环境，它们将显示在此下拉菜单中。

否则，我们在引导过程中刚创建的选项将已被选中并激活。

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

使用**管理配置**进入 `环境` 标签页，在那里可以找到您的环境、数据加载器和其他配置的列表。

### 配置向导

我努力提供了一个全面的设置向导，帮助您以简洁的方式配置一些最重要的设置以开始使用。

在任一步骤选择 **Send to agent**，即可带着当前选项在浮动聊天中继续设置。如果已有对话或草稿，你可以保留它，也可以为向导新建聊天。

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

在左上角导航菜单中，向导按钮将带您进入选择对话框：

<img width="448" height="440" alt="image" src="https://github.com/user-attachments/assets/68324fa8-3ca9-45b1-b947-1e7738fd1d8c" />

然后提供所有内置模型变体。每个变体将预先启用所需的设置，如注意力遮罩或扩展标记限制。

#### LoRA 模型选项

如果您希望训练 LoRA，您可以在这里设置模型量化选项。

一般来说，除非您正在训练 Stable Diffusion 类型的模型，否则建议使用 int8-quanto，因为它不会损害质量，并允许更高的批次大小。

一些小型模型如 Cosmos2、Sana 和 PixArt 真的不喜欢被量化。

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### 全秩训练

不鼓励全秩训练，因为对于相同的数据集，它通常比 LoRA/LyCORIS 花费更长时间且消耗更多资源。

但是，如果您确实希望训练完整检查点，您可以在这里配置 DeepSpeed ZeRO 阶段，这对于 Auraflow、Flux 等更大的模型是必需的。

支持 FSDP2，但在此向导中不可配置。只需保持 DeepSpeed 禁用，如果您希望使用它，稍后手动配置 FSDP2

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/88438f1c-b0a2-4249-afd0-7878aa1abada" />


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

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/e699ba57-526b-4f60-9e8c-0ba410761c9f" />

#### 记录训练统计

如果您希望将训练统计发送到目标 API，SimpleTuner 支持多个目标 API。

注意：您的任何个人数据、训练日志、标题或数据都**永远不会**发送给 SimpleTuner 项目开发者。您的数据控制权在**您**手中。

<img width="508" height="438" alt="image" src="https://github.com/user-attachments/assets/0f8d15c5-456f-4637-af7e-c2f5f31cb968" />

#### 数据集配置

此时，您可以决定是保留任何现有数据集，还是通过数据集创建向导创建新配置（保留任何其他配置不变），点击后将出现向导。

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

在 **Datasets** 中，从工作节点获取的配置为只读。依次选择 **Pull locally** 和 **Enable local copy** 即可编辑。扫描使用服务器的存储凭据，训练使用工作节点的凭据。保存的更改在下次运行时生效。对于 Cloudflare R2，已登录的管理员可在 **Browse Cloudflare R2 buckets** 中按管辖区域选择存储桶。

##### 数据集向导

如果您选择创建新数据集，您将看到以下向导，它将引导您完成添加本地或云数据集的过程。

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

<img width="508" height="508" alt="image" src="https://github.com/user-attachments/assets/c263f58e-fd85-437e-811a-967b94e309fd" />

对于本地数据集，您可以使用**浏览目录**按钮访问数据集浏览器模态框。

<img width="396" height="576" alt="image" src="https://github.com/user-attachments/assets/14c51685-3559-4d16-be59-ed4b0959ca32" />

如果您在引导过程中正确指向了数据集目录，您将在这里看到您的内容。

点击您希望添加的目录，然后点击**选择目录**。

<img width="454" height="356" alt="image" src="https://github.com/user-attachments/assets/1d482655-158a-4e3f-93b7-ef158396813c" />

之后，您将被引导配置分辨率值和裁剪。

当您到达配置标题的步骤时，请**仔细考虑**哪个选项是正确的。

如果您只想使用单个触发词，那就是**实例提示**选项。

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### 可选：从浏览器上传数据集

如果您的图像和标题还没有在服务器上，数据集向导现在在**浏览目录**旁边包含一个**上传**按钮。您可以：

- 在配置的数据集目录下创建一个新的子文件夹，然后上传单个文件或 ZIP（接受图像以及 .txt/.jsonl/.csv 元数据）。
- 让 SimpleTuner 将 ZIP 解压到该文件夹中（适用于本地后端的大小；非常大的档案将被拒绝）。
- 立即在浏览器中选择刚上传的文件夹，无需离开界面即可继续向导。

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

为了在消费级硬件上更容易设置，每个模型都包含自定义预设，允许选择轻度、平衡或激进的内存节省。

在**训练**标签页的**内存优化**部分，您将找到**加载预设**按钮：

<img width="1048" height="940" alt="image" src="https://github.com/user-attachments/assets/804e84f6-7eb8-493e-95d2-a89d930bafa5" />

这将打开此界面：

<img width="1048" height="940" alt="image" src="https://github.com/user-attachments/assets/775aaee5-c3c0-4659-bbea-ebb39e3eb098" />


#### 审查并保存

如果您对所有选定的值感到满意，请继续**完成**向导。

然后您将看到您的新环境已激活并准备好进行训练！

在大多数情况下，这些设置将是您需要配置的全部内容。您可能想要添加额外的数据集或调整其他设置。

<img width="1096" height="1403" alt="image" src="https://github.com/user-attachments/assets/29fd0bb3-aab2-4455-9612-583ed949ce64" />

在**环境**页面上，您将看到新配置的训练任务，以及下载或复制配置的按钮，如果您希望将其用作模板。

<img width="1881" height="874" alt="image" src="https://github.com/user-attachments/assets/33c0cafa-3fd8-40ee-b6fa-3704b6e698da" />

**注意**：**默认**环境是特殊的，不建议用作通用训练环境；它的设置可以自动合并到任何启用了**使用环境默认值**选项的环境中：

<img width="1521" height="991" alt="image" src="https://github.com/user-attachments/assets/9d18b0c1-608e-4ab2-be14-65b98907ec69" />

在 **Training Events** 中，可按工作节点筛选日志或在图库中打开已完成的验证图像。关闭服务器时默认选中 **Stop local jobs**，可另选 **Stop worker jobs**。取消勾选 **Stop local jobs** 可让本地训练继续，并在服务器重启后重新连接。

## 代理 { #notification-agents }

以服务器管理员身份打开 **Administration → Agents**。在 **Easy Mode** 中选择 **Set up an agent**，选择编码工具并确认服务器能找到它。请用运行 SimpleTuner 的账户登录该工具。确认步骤会列出可以自动运行的模板。首次安装时，**Enable agents** 仅启用手动运行。使用 **Run for a job** 选择训练环境，或使用 **Manage automatic runs** 配置触发条件。**Advanced settings** 打开完整表单，可指定自定义程序和指令目录。浏览器会记住你选择的视图。

首次打开时会显示 **Configuration**，以后会记住上次使用的标签页。启用已配置的编码工具后，即可使用 **Interact** 和 **Runs**。在 **Interact** 中可以咨询安装、环境配置和训练参数。发送首条消息前可选择一个模板作为对话背景。默认开启的 **Provide extra info to agent** 会在下一条消息中附上当前环境的名称以及与默认值不同的设置名称。关闭它即可省略这些信息。请助手查找参数时，如果只有一个匹配项，界面会自动打开它。如果有多个匹配项，光标会移到侧边栏的搜索框，方便你选择。发送下一条消息时，助手会收到这次搜索的结果。

启用 **Provide extra info to agent** 后，可以问“我当前的学习率是多少？”或“预览将学习率改为 0.0001 的差异”。聊天会显示已保存的值或 WebUI 默认值，并标明来源。预览只对比当前值和建议值，不会保存更改。支持数值、复选框和枚举选项。请求切换环境后，聊天会显示浏览器中的切换结果和当前环境，即使你为了保留未保存的修改而取消切换，也能看到结果。

询问“现在正在训练什么？”即可查看正在运行的任务，也可以提供运行 ID 来查看以前的任务。摘要会比较提交任务时保存的环境配置和当前保存的配置。每个训练进程都会报告实际使用的设备，以及是从头开始训练，还是从哪个检查点和步数恢复。较早的任务和尚未上报的进程可能缺少部分信息。

可以说“帮我查看最新的验证图像”，或指定运行 ID 和检查点名称。聊天会把最多四张样本拼成一张带编号的图，交给配置好的智能体。请选择支持图像输入的模型；如需查看更多样本，可以要求查看下一页。远程工作节点发回的验证图像在保存检查点之前就能查看。要查看远程检查点中的图像，主工作节点必须在线并支持图库浏览。在 **Checkpoints** 中，点击预览图即可打开图库。点击 **Load more validation media** 或查看器的下一张箭头，即可继续浏览后面的样本。

可以说“等待训练任务 JOB_ID 的下一次验证完成，最多等 30 分钟，然后查看新的样本”。智能体可以等待训练开始、完成、失败或取消，也可以等待检查点保存或验证完成。每次等待只针对一个任务和一个事件，最长 24 小时。事件发生或到达截止时间后，智能体会继续处理。要接收远程工作节点的检查点保存和验证完成事件，请同时更新服务器和这些工作节点。

两种聊天界面都会显示事件、任务 ID 和截止时间。服务器重启后仍会保留等待状态，不必一直开着浏览器。重新打开同一会话即可查看后续回复。点击 **Cancel wait** 或发送新消息可结束尚未触发的等待。取消等待不会停止训练。

自主运行的智能体也能等待训练事件。**Runs** 会显示 **Waiting** 状态和事件详情。事件发生或等待超时后，智能体会在同一次运行中继续，不会在运行历史中新增一条记录。

例如，可以说“切换到验证环境”，并给出环境选择器中显示的名称。切换会在当前浏览器中完成。如果有尚未保存的修改，浏览器会先请你确认是否放弃。

开启 **Provide extra info to agent** 后，聊天还会共享当前环境的数据加载器后端摘要，其中包括已配置的路径和分辨率。摘要不会包含存储凭据。在两种聊天视图中，智能体都可以通过一张表单询问多个问题。例如，数据集移动后，可以使用路径选择器在指定后端中选择文件或文件夹。核对后一次性提交答案即可继续对话。关闭表单后，也可以从最近一条回复重新打开。路径选择器可以浏览 WebUI 服务器上的文件以及已配置的 S3 兼容存储桶中的对象。其他后端可手动输入路径。

等待回复时，完整聊天页面和浮动聊天窗口都会显示 CLI 报告的活动。根据后端的不同，你可能会看到助手正在思考、使用工具或准备回复。此时也可以切换聊天视图。使用自定义可执行文件时，界面会显示等待状态，直到收到回复。

在 Agents 配置中填写 CLI 支持的模型 ID，留空则使用默认模型。自定义命令可通过参数中的 `{model}` 接收模型 ID。**Context settings** 可限制 Interact 每轮发送的输入量。SimpleTuner 会在能够检测到模型上限时应用该上限，并保守估算输入大小。空间不足时，会先从本轮输入中移除最早的对话，但仍保留聊天记录。如果指令和最新消息本身就超出上限，请缩短消息或调高上限。每轮都会启动新的 CLI 会话。Codex（包括使用 Ollama 时）和 Claude 会禁用 CLI 会话保存。Gemini、OpenCode 或自定义命令可能保留本地记录。

点击 Training Events 面板上方的 圆形机器人按钮（**Chat with agent**），即可在操作其他页面时与助手交谈。首次配置前，此按钮会打开 Agents 配置页；配置完成后，默认打开浮动聊天窗口。拖动标题栏可移动窗口，也可调整大小，或使用停靠按钮将窗口固定在内容区域右侧。点击 **View in Interact interface** 可在完整的 Agents 页面继续同一段对话。在 Easy Mode 中，可以使用 **Hide chat button** 或 **Show chat button** 隐藏或显示聊天按钮。在 **Advanced settings** 中，还可以设置按钮直接打开 Interact。 刷新同一浏览器标签页时，会恢复当前对话、聊天窗口的开关和停靠状态，以及浮动窗口的位置和大小。未发送的草稿和所选模板也会按账号保存在该标签页中。 在较窄的窗口中，点击 **Float Agent chat** 可将聊天移到右下角的小窗口，点击 **Expand Agent chat** 可恢复全宽显示。

在 Interact 或浮动窗口中选择 **Chats**，即可重新打开最近的对话。在 Interact 列表中，点击聊天旁的弹出图标即可在浮动窗口中直接打开该对话。点击当前聊天名称旁的铅笔可重命名，两个视图都会显示新名称。列表仅显示本账号过去 24 小时内仍保留的对话。

点击消息旁的铅笔可编辑文本并保留后续对话。要舍弃某条消息之后的对话，请选择 **Rewind to this message** 并确认。下一轮将使用保存后的记录。回退仅影响聊天记录，代理已修改的文件或已执行的操作会保留。

使用 Ollama 时，请从服务器列表中选择可用模型。启用代理后，可在 **Manage automatic runs** 中开启内置修复规则，并选择每次触发修复所需的失败次数。在 **Templates** 中编辑自定义事件和提示词。

Codex、Claude、Gemini 和 OpenCode 使用各自的工具和审批设置。Ollama 选项需要正在运行的本地 Ollama 模型以及提供编码工具的 Codex CLI。模型可留空以采用 CLI 默认值。自定义后端需指定可执行文件和包含 `{template}` 的参数，还可使用 `{model}` 和 `{workspace}`。启用模板前检查 CLI 的文件、终端、网络和发布权限。代理以服务器用户身份运行，并可修改工作区。

在 **Instruction directories** 中填写服务器上已存在的目录，用冒号分隔，例如 `instructions:team-instructions`。运行时会列出这些目录和工作区根目录直属的 `AGENTS.md` 和 `CLAUDE.md`。在 **Installation and workspace** 查看软件包位置和启动目录。从源码启动或使用可编辑安装时以源码仓库为工作区，使用已安装的软件包时以软件包目录为工作区。修复或提交拉取请求应使用匹配的源码仓库，而非软件包目录。**Trusted frontend URL** 留空时使用本地服务器，也可指定可信 HTTPS 源或本地 HTTP 源。

在 **Templates** 中编写诊断提示词、填写说明，然后选择 **Built-in** 或 **Custom**。点击 **Run manually**，按名称选择训练环境。如果该环境有多条运行记录，请选择其中一条。开始前可展开 **Template contents** 查看说明和提示词。手动运行不受事件阈值限制，但仍需启用全局执行。可用变量有 `{job_id}`、`{config_name}`、`{provider}`、`{status}`、`{worker_ids}`、`{event}`、`{run_id}`、`{api_url}`、`{install_kind}`、`{install_version}`、`{install_revision}`、`{package_path}`、`{workspace}` 和 `{instruction_files}`。

> 阅读 {instruction_files}，在 {api_url} 查看任务 {job_id} 的日志。总结失败原因并建议一项测试。不要编辑文件、发布改动、重启或重试任务。

要自动运行，请启用模板的事件触发器并选择事件。阈值按模板、任务所有者、提供商和训练配置统计每种选定的事件，每个任务的同一种事件最多统计一次。没有配置名称时，按任务 ID 分开计数。`job.failed` 的阈值为 2 时，同一组中的第 2 次、第 4 次等偶数次失败会触发代理。即使未选中 `job.completed`，它也会重置失败计数。重试任务不会自动触发代理。**Runs → View run** 显示任务 ID、运行 ID、触发原因、时间、结果和 CLI 输出的末尾。刷新可查看进度。

SimpleTuner 会向每个模板追加相同的结果报告说明。只有观察到重试运行越过原来的失败点，才能将该修复标为成功，无需等待整个训练结束。**Runs** 显示代理尝试次数、结果以及报告的拉取请求或提交。最新的未读失败或受阻运行会让 **Runs** 标签显示警告。打开该次运行的详情后，这条失败会为所有管理员标为已读，刷新列表不会标记已读。同一训练任务的下一次尝试会收到先前的交接说明（`last_context`）和可用的引用。请保持说明简洁，并只使用相对于仓库的路径。自定义 CLI 必须按追加说明将最终 JSON 报告写入标准输出。退出码为零并不代表任务成功。

**Run history** 显示环境名称和代理运行的创建时间。**View run** 提供分页的会话输出。即使 CLI 将消息封装在 JSON 中，消息的换行也会保留。

**Runs → View log** 按顺序显示完整的会话输出，包括纯文本和原始 JSON，并遮盖已识别的凭据。可在 **Readable events**（汇总已识别的 JSON 事件，可展开详情）和 **Raw output**（显示原始文本）之间切换。日志较长时可使用分页控件，点击 **Refresh log** 可查看新输出。在 **Configuration → Advanced settings** 中设置保留会话日志的不同训练任务数（默认 20）。任务按代理最近一次开始会话的时间排序。日志过期会删除完整日志，但不会删除运行历史。引入完整会话日志之前的运行只能在 **View run** 中查看原有输出。

停用模板会取消其排队中的自动运行。删除模板还会取消排队中的手动运行。运行历史保留每次运行记录的模板名称。

每次运行都会获得短期 SimpleTuner 凭据，可读取绑定任务及其日志，访问本次运行创建的重试，并对指定工作节点执行更新、查询版本和恢复调度。凭据不提供通用管理员 API 权限。凭据还可用于请求关闭编排器，同时保留运行中的任务。修复模板指示代理首先确认进程管理器会重新启动服务。API 范围不会约束 CLI 自身对文件系统或 GitHub 的访问。启用内置 **Repair a failed training job** 之前请检查提示词，它会要求 CLI 使用服务器已配置的 `gh` 发布拉取请求。

修复时应使用干净的专用仓库为每个[持久工作节点](../experimental/server/WORKERS.md#update-a-workers-source)启用更新。提交分支和完整提交 SHA，并确认所有原工作节点均以该精确 SHA 在新会话中重新连接，再恢复调度。重试保留原始 rank 顺序和工作节点，写入新的输出目录。任务必须有启动记录和可验证的数据集配置。它会拒绝 `latest` 等不明确的检查点；对于明确记录的本地检查点，只验证原路径仍然存在，不检查文件内容。通过返回的任务 ID 跟踪重试，并使用代理运行 ID 作为幂等键。

```bash
simpletuner jobs retry "$JOB_ID" --require-revision "$FIX_SHA" --idempotency-key "$RUN_ID" --format json
```

### 通过命令行使用代理

CLI 会连接到正在运行的 SimpleTuner 服务器，默认地址为 `http://localhost:8001`。连接远程服务器时，请设置 `SIMPLETUNER_HOST` 和 `SIMPLETUNER_PORT`，使用 HTTPS 时设置 `SIMPLETUNER_SSL_ENABLED=true`，并通过 `SIMPLETUNER_API_KEY` 提供管理员 API 密钥。

`config set` 只修改指定的设置。用 `config models` 列出服务器上的 Ollama 模型，用 `config launcher` 查看或修改聊天启动器设置。`templates create` 和 `templates update` 接受 UTF-8 提示词文件和元数据选项，也接受由 `templates export` 导出的 JSON 文件。仅更新提示词时，其他字段不变。用 `templates triggers` 配置自动触发事件和失败次数阈值。

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
```

`templates render` 使用服务器上下文展开已保存的模板，并附加结果报告说明。它不会启动代理或创建运行记录，代理功能关闭时也可使用。不传 `--job` 时不包含作业专属信息，传入时必须使用指定环境中的作业。生成的提示词可能包含服务器路径。要实际运行，请使用 `runs start`，再用 `runs show` 查看详情或用 `runs log` 读取保留的日志。要将某次失败标记为已查看，请将 `runs show` 返回的 `failure_version` 传给 `runs acknowledge ID --version VERSION`。

```bash
simpletuner agents templates render "$TEMPLATE_ID" --env my-environment
simpletuner agents runs jobs --env my-environment
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
```

在终端运行 `simpletuner agents interact` 可打开交互式聊天。使用 `--prompt` 或 `--stdin` 发送单轮消息，使用 `--json` 输出供自动化程序读取。用 `--session` 恢复会话，用 `--history` 查看带索引的消息，并用 `--wait` 或 `--cancel-wait` 管理事件等待。`--env` 为本轮指定训练环境，`--include-datasets` 则附加数据集上下文。

```bash
simpletuner agents interact --env my-environment --prompt "What is my learning rate?" --json
simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
```

在终端聊天中，用 `/help` 查看命令、用 `/fill` 填写表单、用 `/switch` 采纳聊天的环境建议。终端聊天不会切换 WebUI 的环境。

## 本地训练指标

选择 **SimpleTuner (Local)** 作为 logging platform，然后打开 **Metrics → Training Runs**。文件格式、离线报告、压缩和 API 请参阅[本地训练指标](LOCAL_METRICS.md)。
