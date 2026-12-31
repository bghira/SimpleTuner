# SimpleTuner 训练脚本选项

## 概览

本指南以易读方式介绍 SimpleTuner `train.py` 中可用的命令行选项。这些选项提供高度可定制性，使你能按需求训练模型。

### 云端支出

使用 `simpletuner cloud cost-limit set --provider vast --amount 50 --period monthly --action block` 设置共享限额。Replicate 使用 `--provider replicate`。只有在允许中断训练时，才将 `--stop-running` 与 `--action block` 一起使用。请参阅[支出限额](experimental/cloud/README.md#spending-limits)。

### Kubeflow 单 GPU 服务器选项

可选的 Kubeflow 集成将 GPU 准入委托给 Kueue，并通过 Kubeflow Trainer 创建一次性 Worker。使用 `pip install 'simpletuner[kubernetes]'` 安装，然后在集群内运行服务器：

```bash
simpletuner server --mode trainer --kubeflow \
  --kubeflow-namespace training \
  --kubeflow-runtime simpletuner-worker \
  --kubeflow-queue gpu-training \
  --kubeflow-worker-image registry.example.com/simpletuner:latest \
  --kubeflow-orchestrator-url http://simpletuner-server.training.svc:8001
```

`--kubeflow-poll-interval` 控制 TrainJob 调谐频率，默认为五秒。集群管理员负责提供 TrainingRuntime、Kueue 队列、ServiceAccount 权限、镜像拉取配置以及共享模型/数据存储。

### JSON 配置文件格式

默认 JSON 文件名为 `config.json`，键名与下方 `--arguments` 一致。JSON 中不需要前导 `--`，但也可以保留。

需要可直接运行的示例？请查看 [simpletuner/examples/README.md](https://github.com/bghira/SimpleTuner/blob/main/simpletuner/examples/README.zh.md) 中的预置。

### 简易配置脚本（***推荐***）

可使用 `simpletuner configure` 命令生成包含理想默认值的 `config.json`。

#### 修改现有配置

`configure` 可接收一个兼容的 `config.json`，以交互方式修改训练设置：

```bash
simpletuner configure config/foo/config.json
```

其中 `foo` 为你的配置环境；若未使用环境，直接用 `config/config.json`。

<img width="1484" height="560" alt="image" src="https://github.com/user-attachments/assets/67dec8d8-3e41-42df-96e6-f95892d2814c" />

> ⚠️ 若所在地区无法方便访问 Hugging Face Hub，请在 `~/.bashrc` 或 `~/.zshrc`（取决于你的 `$SHELL`）中添加 `HF_ENDPOINT=https://hf-mirror.com`。

---

## 🌟 核心模型配置

### `--model_type`

必须在训练配置或命令行中显式设置此选项。使用 `lora` 训练适配器，或使用 `full` 微调模型权重。WebUI 字段的初始值为 `full`，所选预设或已保存的配置可覆盖该值。LoRA 预设显式选择 `lora`。

若使用 lora，`--lora_type` 决定使用 PEFT 还是 LyCORIS。部分模型（PixArt）仅支持 LyCORIS 适配器。

### `--model_family`

- **内容**：指定训练的模型架构。
- 使用已注册的系列 ID，例如 `pixart`、`cosmos`、`hdit_plus` 或 `z_image`。训练器帮助的 `--model_family` 条目列出了可用 ID。

`--model_family=qwen4` — 为 `Qwen/Qwen4-35B-A3B` 设置 `--model_type=lora --lora_type=standard`。仅对可信检查点启用 `--trust_remote_code`。使用[文本数据集](DATALOADER.zh.md#text)。训练会导出 PEFT 适配器并禁用扩散验证。

使用 **Basic → Training Data → Context length** 或 `--tokenizer_max_length`（默认 16,384，范围 2 至 1,048,576）。媒体词元也计入限制，超限会报错。索引注意力每次处理 512 个查询位置，反向传播时重新计算掩码。这能降低峰值内存，但计算量仍随长度呈平方增长。建议先把批大小设为 1 进行测试。

如需使用 LyCORIS LoKr，请设置 `--model_type=lora --lora_type=lycoris --lycoris_config=config/lycoris_config.json`，并将 `{"algo":"lokr","multiplier":1.0,"linear_alpha":1,"full_matrix":true,"factor":16}` 保存到 `config/lycoris_config.json`。默认情况下，LoKr 仅训练语言模型的注意力投影。在 `apply_preset.target_module` 中同时指定 `Attention` 和 `FeedForward`，即可一并训练共享专家的投影。加载适配器时，请将 `pytorch_lora_weights.safetensors` 和 `lycoris_config.json` 放在同一目录下。

Qwen4 的 LoRA 和 LoKr 支持将 `--base_model_precision` (`int8-quanto`, `int8-torchao`, `int8-sdnq`) 与 `--quantize_via` (`cpu`, `accelerator`, `pipeline`) 搭配使用。解码器的投影和打包的专家权重以 INT8 存储。启用 `--gradient_checkpointing` 可减少展开专家权重时的内存占用。不支持自定义量化配置和 FSDP。

使用 `--musubi_blocks_to_swap` (1–39) 卸载解码器块，或在 CUDA/ROCm 上使用 `--ramtorch` 按需传输解码器线性层。两者都会将 n-gram 表保留在 CPU 上，只传输所需的行。选择 `--quantize_via=cpu` 可避免先将整个未量化的基础模型加载到加速器。

对于 Qwen4，`--attention_mechanism=kohaku-fa-auto` 会在受支持的 NVIDIA GPU 上对兼容的训练操作使用 KohakuFA-CuTe。若要强制使用 KohakuFA，请设置 `--attention_mechanism=kohaku-fa` 并使用 BF16 或 FP16。CuTe 让 16 个查询头共享 2 个键值头，并保留索引器生成的布尔掩码。视觉注意力也使用所选后端。循环线性注意力保持不变。两种 Kohaku 模式均可使用相同的 CuTe 依赖在 B200/B300 上训练 Qwen4。对于 513 到 8192 个词元的序列，CuTe 每层只需调用一次即可处理所有索引查询。对于更长的序列，注意力计算分块进行，以限制掩码占用的显存。

在使用 Triton 的 CUDA 环境中，训练 Qwen4 时若冻结 BF16 输出层，则分块计算交叉熵并以 FP32 累加损失。

使用 `--dynamo_backend=inductor --dynamo_use_regional_compilation --dynamo_wrapper=cpp` 编译 Qwen4 解码器中重复的层。视觉编码器和语言模型输出层仍以即时模式运行。如果不同批次的序列长度不同，可启用 `--dynamo_dynamic` 减少重新编译。使用 RamTorch 时，请关闭 `--dynamo_fullgraph`，以便在编译后的图之外运行预取钩子。

`--model_family=clef2` — 设置 `--model_type=full` 仅训练联合决策头，或设置 `--model_type=lora` 训练 Qwen4 主干适配器。PEFT LoRA 使用 `--lora_type=standard`，LoKr 使用 `--lora_type=lycoris` 并提供 LoKr 配置。启用 `--trust_remote_code` 前，请检查 `Cloudflare/clef-2` 固定版本的代码。 [Clef-2](quickstart/CLEF2.zh.md) · [决策记录](DATALOADER.zh.md#decision)

### `--model_flavour`

选择 `--model_family` 中的检查点变体。`qwen_image` 的默认值是 `v2.1`（`Qwen/Qwen-Image-2.1`）。若要训练旧架构，请明确设置 `v1.0`、`v2.0` 或现有的 `edit-*` 版本；适配器、嵌入缓存和潜变量缓存不能与 2.1 互换。参阅 [Qwen Image 快速入门](quickstart/QWEN_IMAGE_2-1.zh.md)。

对于 `hdit_plus`，选择 `128px-edit-dca` 可在图像 Transformer 中启用 DeepCrossAttention。每个分辨率阶段分别为查询、键和值学习如何组合先前的残差更新。`128px-edit` 使用常规残差连接。要在已有训练中启用 DCA 并继续训练，需要迁移检查点中的模型、优化器和 EMA 状态。

使用 `model_family: "flux3_image"` 训练 5.6B 参数的图像 Transformer。默认变体 `klein-base` 加载 `black-forest-labs/flux-3-image-klein-base`；`klein` 加载蒸馏模型 `black-forest-labs/flux-3-image-klein`。下载前请先取得所选仓库的访问权限。参见 [FLUX [Kom]munity 许可证](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE)。

`moss_image` 默认的 `sft` 变体加载 `OpenMOSS-Team/MOSS-Image-SFT`。使用 `OpenMOSS-Team/MOSS-Image-Base` 时，设置 `model_flavour: "base"`。训练示例采用 512×512 等效面积。参阅 [MOSS-Image 快速入门](quickstart/MOSS_IMAGE.zh.md)。

选择 `model_flavour: "sft-edit"` 或 `"base-edit"`，即可使用参考图像训练。这两个变体从对应的 SFT 或 Base 检查点开始，通过适配器学习参考图像条件。可从 `simpletuner/examples/moss_image/sft-edit/default/peft-lora` 或 `moss_image/base-edit/default/peft-lora` 开始；两者均采用每批一个目标、512 等效分辨率训练、REPA 和数据集验证。

`ideogram` 的默认变体是 `4.6`（BF16）。如需加载较小的 4.6 检查点，可选择 `4.6-fp8` 或 `4.6-nf4`。三者均支持可选的参考图和 `lora_format=comfyui`。标准 LoRA 训练默认加载冻结的辅助适配器，设置 `disable_assistant_lora=true` 可跳过加载。显式选择 `fp8` 或 `nf4` 仍会加载 4.0。 [Ideogram 4.6 Dev](quickstart/IDEOGRAM4.zh.md).

### `--hdit_coarse_loops`

设置 `hdit_coarse_loops: 2` 可在每个去噪步骤中用同一组权重运行两次低分辨率阶段。新模型默认运行一次，省略此项时沿用检查点中的设置。多次循环会在瓶颈层的图像词元之间启用排他自注意力。训练时将各中间 RGB 预测的平均流匹配损失加到最终损失上。采样时仅解码最后一次循环的输出。向管线传入 `coarse_loops=1` 可评估第一次循环的结果。

### `--hdit_expert_routing`

对于以完整去噪器为专家的 MoE 检查点，`fixed` 按保存的 sigma 边界选择专家。使用默认流采样器时，每个数据副本用整个本地批次训练一个专家，每张图像在该区间内独立采样 sigma。各副本随训练步轮换概率分层，从而保留偏移后的 logit-normal、CosMap 和低噪声混合分布。显式时间步计划仍按原方式采样。`learned` 使用以文本和时间步为条件的路由器。省略此选项将沿用检查点设置。固定路由会启用 DDP 的未使用参数检测。

### `--hdit_cosmap_probability`

HDiT+ 使用默认的 logit-normal 分布训练时，此选项指定每个样本从 CosMap 分布抽取时间步的概率。设为 `0.01` 表示混入 1%，设为 `0`（默认值）则使用原采样器。两种分布均使用数据集的时间步偏移和配置的流偏移。验证调度器单独配置。

### `--lora_type`

使用 `lora_type: "standard"` 时，通过 `lora_rank` 设置适配器容量（默认 `16`），通过 `lora_alpha` 设置缩放（通常与秩相同），通过 `lora_dropout` 设置正则化（默认 `0.1`）。使用 `lora_type: "lycoris"` 时，将 `lycoris_config` 指向适配器的 JSON 配置文件。网络设置与示例见 [LyCORIS 指南](LYCORIS.zh.md)。

### `--lora_format`

- **内容**：选择 LoRA 检查点的加载/保存键格式。
- **选项**：`diffusers`（默认），`comfyui`
- **说明**：
  - `diffusers` 为标准 PEFT/Diffusers 格式。
  - `comfyui` 会转换为 ComfyUI 风格键（`diffusion_model.*`，含 `lora_A/lora_B` 与 `.alpha` 张量）。Flux、Flux2、Lumina2、Z-Image 即便保持 `diffusers` 也会自动识别 ComfyUI 输入，但若希望保存时强制 ComfyUI 输出，请设为 `comfyui`。

### `--minimax_h3_reference_mode` {#-minimax_h3_reference_mode}

选择 MiniMax-H3 处理参考输入的方式。`vanilla`（默认）使用标准的打包注意力。`cached_kv` 仅用于无梯度实验性推理，它保持文本和参考条件固定，并复用相应的键和值投影。

### `--minimax_h3_target_mode`

- **内容**：控制 MiniMax-H3 是否包含目标音频行。
- **选项**：`auto`, `video`, `av`
- **默认**：`auto`
- **说明**：
  - `auto` 在检测到已启用的音频数据时解析为 `av`，否则解析为 `video`。验证使用相同的数据检测默认值。
  - 如需让 auto-split 或显式音频 backend 进行联合音视频训练，请在 data backend 条目中将 `minimax_h3_target_mode` 或 `h3_target_mode` 设为 `av`。

### `--minimax_h3_sparse_attention`

- **内容**：为 MiniMax-H3 目标视频 token 启用实验性的、training-aware 的 3D block sparse attention。
- **选项**：`disabled`、`moba3d`
- **默认值**：`disabled`
- **相关选项**：
  - `minimax_h3_sparse_block_shape`：用逗号或 `x` 分隔的 `(T,H,W)` 维度，乘积必须为 128。默认值：`1,8,16`。
  - `minimax_h3_sparse_video_kv_fraction`：每个目标视频 query block 选择的目标视频 KV blocks 比例。默认值：`0.5`。
  - `minimax_h3_sparse_share_heads`：在 attention heads 之间共享路由。默认值：`false`。
  - `minimax_h3_sparse_start_layer`：保持更早的 transformer layers 使用 dense attention。默认值：`0`。
- **说明**：
  - 文本、音频、reference context 和非目标 queries 保持 dense。
  - 需要 CUDA FlexAttention。Ulysses context parallelism 支持 `context_parallel_strategy=alltoall`；ring context parallelism 和 TREAD 不兼容。
  - MiniMax 尚未公开 H3 的精确 sparse routing 配置。该近似实现用于可控 fine-tuning 实验，不保证性能提升。

### `--fuse_qkv_projections`

- **内容**：融合注意力块中的 QKV 投影，提高硬件效率。
- **说明**：仅在手动安装 Flash Attention 3 的 NVIDIA H100 或 H200 上可用。

### `--offload_during_startup`

- **内容**：在 VAE 缓存期间将文本编码器权重卸载到 CPU。
- **原因**：对 HiDream、Wan 2.1 等大模型，加载 VAE 缓存时可能 OOM。该选项不影响训练质量，但在超大文本编码器或慢 CPU 下可能显著延长启动时间，故默认关闭。

### `--offload_during_save`

- **内容**：在 `save_hooks.py` 准备检查点时，将整条管线临时迁移到 CPU，确保 FP8/量化权重在设备外写入。
- **原因**：保存 fp8-quanto 可能导致显存突增（例如 `state_dict()` 序列化时）。该选项在训练期间保持模型在加速器上，仅在触发保存时短暂卸载以避免 CUDA OOM。
- **提示**：仅在保存因 OOM 失败时启用；保存后模型会自动迁回以继续训练。

### `--delete_model_after_load`

- **内容**：模型加载进内存后，从 Hugging Face 缓存中删除模型文件。
- **原因**：减少按 GB 计费的存储开销。模型加载到 VRAM/RAM 后，磁盘缓存直到下次运行前都不需要。以牺牲后续运行的网络带宽来换取存储节省。
- **说明**：
  - 启用验证时不会删除 VAE，因为生成验证图像需要它。
  - 文本编码器在数据后端工厂完成启动（嵌入缓存后）被删除。
  - Transformer/UNet 在加载后立即删除。
  - 多节点环境下，仅每个节点的 local-rank 0 执行删除。为处理共享网络存储中的竞态，删除失败会被静默忽略。
  - 不影响训练检查点，仅影响预训练基础模型缓存。

### `--text_encoder_batch_size` {#-text_encoder_batch_size}

预计算文本嵌入时，每次前向传播处理的未缓存描述数量。默认值为 `1`。较大的批次可以提高吞吐量，也会增加峰值显存占用。

### `--text_embed_full_cache`

- **内容**：在 text embed cache 中保存完整的 raw text encoder 输出。
- **默认值**：`False`
- **原因**：默认情况下，官方 Ideogram 4.0 和 4.6 模型使用各自独立的冻结投影组件，在写入缓存前压缩 Qwen 的 13 层特征。自定义 4.6 检查点和非 `main` 修订版本使用各自的投影权重。
- **何时使用**：调试缓存兼容性或使用可训练的投影层从头训练时启用。训练文本编码器或对 `llm_cond_norm` 或 `llm_cond_proj` 应用 LoRA 时，SimpleTuner 会自动保留原始特征。

### `--text_cache_ondemand`

- **内容**：跳过完整的文本缓存预计算，在训练或验证请求缺失的提示词嵌入时再进行编码。
- **默认值**：`False`
- **行为**：仍会读取已有缓存条目，并写入新编码的缺失条目。文本编码器会保持加载，因为启动后仍需要使用。
- **数据加载器覆盖**：`text_embeds` 后端可通过 `"text_cache_ondemand": true` 独立启用。

### `--cosmos3_reasoner_component`

- **内容**：Cosmos3 冻结 reasoner 组件的 Hugging Face repo id 或本地路径。
- **默认值**：`auto`
- **用途**：Cosmos3 文本缓存使用此组件写入逐层 reasoner K/V 条目。
- **自动选项**：`SimpleTuner/cosmos3-component-reasoning-layers-bf16-edge`、`SimpleTuner/cosmos3-component-reasoning-layers-bf16-nano`、`SimpleTuner/cosmos3-component-reasoning-layers-bf16-super`、`SimpleTuner/cosmos3-component-reasoning-layers-bf16-super-i2v`、`SimpleTuner/cosmos3-component-reasoning-layers-bf16-super-t2i`。
- **说明**：Cosmos3 会强制使用按需文本缓存，因为 reasoner 缓存键包含样本几何信息。

### `--cosmos3_generator_component`

- **内容**：Cosmos3 仅生成 transformer 组件的 Hugging Face repo id 或本地路径。
- **默认值**：`auto`
- **用途**：`auto` 会选择匹配的 Edge、Nano、Super、Super-I2V 或 Super-T2I 组件。
- **自动选项**：`SimpleTuner/cosmos3-component-generation-layers-bf16-edge`、`SimpleTuner/cosmos3-component-generation-layers-bf16-nano`、`SimpleTuner/cosmos3-component-generation-layers-bf16-super`、`SimpleTuner/cosmos3-component-generation-layers-bf16-super-i2v`、`SimpleTuner/cosmos3-component-generation-layers-bf16-super-t2i`。
- **说明**：该组件省略 transformer 内部的 reasoner 权重，并需要 reasoner K/V 条目。

### `--text_cache_disable`

- **内容**：禁止所有文本嵌入缓存写入，同时保留对已有条目的读取。
- **默认值**：`False`
- **行为**：隐含启用 `--text_cache_ondemand`；缺失嵌入会在请求时编码，但不会存储。
- **数据加载器覆盖**：当全局选项为 false 时，可在单个 `text_embeds` 后端设置 `"text_cache_disable": true`。

### `--trust_remote_code`

- **内容**：当 checkpoint 依赖上游自定义类时，允许 Transformers 和 tokenizer 执行模型仓库中的自定义 Python 代码。
- **默认值**：`False`
- **原因**：ACE-Step v1.5 checkpoint 需要它，因为上游仓库包含自定义的 `AutoModel` 和 tokenizer 代码。
- **警告**：仅对你信任的模型仓库启用此选项。

### `--diffusion_blocks_config`

- **作用**：JSON 对象或 JSON 文件路径，用于启用 diffusion Transformer 分块训练。
- **必填键**：`layers_per_block` 设置每个噪声区间执行的最大连续 denoiser 层数。
- **可选键**：`overlap`（默认 `0.05`）、`blocks_to_train`、`block_paths`、`timestep_boundaries`。
- **行为**：每个 batch 采样一个噪声块，只执行对应层组，并为 DDP 自动启用 unused-parameter 检测。
- **限制**：仅支持 Transformer denoiser。详见 [DiffusionBlocks](experimental/DIFFUSION_BLOCKS.zh.md)。

### `--musubi_blocks_to_swap`

- **内容**：为 LongCat-Video、Wan、LTXVideo、Kandinsky5-Video、Qwen-Image、Qwen4、Flux、Flux.2、zlab i1、Cosmos2Image、HunyuanVideo、Krea 2 提供 Musubi 块交换。将最后 N 个 Transformer 块保留在 CPU，并在前向中按块流式加载权重。
- **默认**：`0`（禁用）
- **说明**：块交换以吞吐量为代价节省显存。Qwen4 支持在启用梯度的适配器训练中交换块。
- **说明**：Musubi 风格权重卸载，通过降低吞吐换取显存节省；启用梯度时会跳过。

### `--musubi_block_swap_device`

- **内容**：存放交换的 Transformer 块的设备字符串（如 `cpu`、`cuda:0`）。
- **默认**：`cpu`
- **说明**：仅当 `--musubi_blocks_to_swap` > 0 时生效。

### `--ramtorch`

- **内容**：将 `nn.Linear` 层替换为 RamTorch 的 CPU 流式实现。
- **原因**：在 CPU 内存共享 Linear 权重并流式传到加速器，以降低显存压力。
- **说明**：
  - 需要 CUDA 或 ROCm（不支持 Apple/MPS）。
  - 自动启用 `--set_grads_to_none`。

### `--ramtorch_target_modules`

- **内容**：逗号分隔的 glob 模式，用于限制哪些 Linear 模块转换为 RamTorch。
- **默认**：未提供模式时转换所有 Linear 层。
- **说明**：
  - 使用 `fnmatch` glob 语法匹配完整模块名或类名。
  - 模式必须包含末尾的 `.*` 通配符才能匹配块内的层。例如，`transformer_blocks.0.*` 匹配块 0 内的所有层，而 `transformer_blocks.*` 匹配所有 transformer 块。不带 `.*` 的裸名称如 `transformer_blocks.0` 也可以工作（会自动展开），但建议使用明确的通配符形式以提高清晰度。
  - 示例：`"transformer_blocks.*,single_transformer_blocks.0.*,single_transformer_blocks.1.*"`

### `--ramtorch_text_encoder`

- **内容**：对所有文本编码器 Linear 层应用 RamTorch 替换。
- **默认**：`False`

### `--ramtorch_vae`

- **内容**：仅对 VAE 的 mid-block Linear 层进行 RamTorch 转换（实验性）。
- **默认**：`False`
- **说明**：VAE 的上下采样卷积块保持不变。

### `--ramtorch_controlnet`

- **内容**：训练 ControlNet 时对其 Linear 层应用 RamTorch 替换。
- **默认**：`False`

### `--ramtorch_transformer_percent`

- **内容**：使用 RamTorch 卸载的 transformer Linear 层的百分比（0-100）。
- **默认**：`100`（所有符合条件的层）
- **原因**：允许部分卸载以平衡显存节省与性能。较低的值保留更多层在 GPU 上以加快训练，同时仍减少内存使用。
- **说明**：层按模块遍历顺序从头开始选择。可与 `--ramtorch_target_modules` 结合使用。

### `--ramtorch_text_encoder_percent`

- **内容**：使用 RamTorch 卸载的文本编码器 Linear 层的百分比（0-100）。
- **默认**：`100`（所有符合条件的层）
- **原因**：当启用 `--ramtorch_text_encoder` 时，允许部分卸载文本编码器。
- **说明**：仅在启用 `--ramtorch_text_encoder` 时适用。

### `--ramtorch_disable_sync_hooks`

- **内容**：禁用 RamTorch 层后添加的 CUDA 同步钩子。
- **默认**：`False`（同步钩子已启用）
- **原因**：同步钩子修复了 RamTorch 乒乓缓冲系统中可能导致非确定性输出的竞争条件。禁用可能提高性能，但有结果不正确的风险。
- **说明**：仅在同步钩子出现问题或想要测试时才禁用。

### `--ramtorch_disable_extensions`

- **内容**：仅对 Linear 层应用 RamTorch，跳过 Embedding/RMSNorm/LayerNorm/Conv。
- **默认**：`True`（扩展已禁用）
- **原因**：SimpleTuner 将 RamTorch 扩展到 Linear 层之外，包括 Embedding、RMSNorm、LayerNorm 和 Conv 层。使用此选项禁用这些扩展，仅卸载 Linear 层。
- **说明**：可能减少显存节省，但有助于调试扩展层类型的问题。

### `--pretrained_model_name_or_path`

- **内容**：预训练模型路径或 <https://huggingface.co/models> 上的标识符。
- **原因**：指定训练起点的基础模型。可用 `--revision` 与 `--variant` 选择仓库中的特定版本。也支持 SDXL、Flux、SD3.x 的单文件 `.safetensors` 路径。

### `--pretrained_transformer_model_name_or_path`

- **内容**：可选的预训练 transformer 权重路径，或 <https://huggingface.co/models> 上的标识符。
- **默认**：`None`（对于支持此覆盖项的加载器，transformer 来源仍跟随 `--pretrained_model_name_or_path`）
- **原因**：当 transformer 组件位于独立仓库、本地目录或不同于基础模型包的 checkpoint 中时使用。
- **说明**：如果 transformer 权重位于该路径下的子目录中，请与 `--pretrained_transformer_subfolder` 配合使用。

### `--pretrained_t5_model_name_or_path`

- **内容**：预训练 T5 模型路径或 <https://huggingface.co/models> 上的标识符。
- **原因**：训练 PixArt 时，可指定 T5 权重来源，以避免切换基础模型时重复下载。

### `--pretrained_gemma_model_name_or_path`

- **内容**：预训练 Gemma 模型路径或 <https://huggingface.co/models> 上的标识符。
- **原因**：训练 Gemma 系模型（例如 LTX-2、Sana、Lumina2）时，可单独指定 Gemma 权重来源，而无需更换基础扩散模型路径。

### `--qwen_text_encoder_model_name_or_path`

- **内容**：预训练 Qwen 文本编码器模型路径，或 <https://huggingface.co/models> 上的标识符。
- **默认**：`None`（使用所选模型定义的 Qwen 文本编码器来源）。
- **原因**：用于在 Qwen 系模型家族中共享或替换 Qwen 文本编码器，而无需编辑 Hugging Face 缓存。
- **说明**：此选项适用于只有一个 Qwen 文本编码器的模型家族。如果某个模型家族定义了多个 Qwen 编码器，该选项会被忽略，SimpleTuner 会记录警告。

### `--max_grounding_entities`
- 每张图像用于 GLIGEN 风格空间标注的最大 grounding 实体数。默认值：0（禁用）。典型值：4-16。

### `--pretrained_grounding_model_name_or_path`
- 用于按实体提取图像特征的可选预训练模型。默认值：None。

### `--custom_text_encoder_intermediary_layers`

- **内容**：覆盖 FLUX.2 模型中从文本编码器提取的隐藏状态层。
- **格式**：层索引的 JSON 数组，例如 `[10, 20, 30]`
- **默认值**：未设置时使用模型特定默认值：
  - FLUX.2-dev (Mistral-3)：`[10, 20, 30]`
  - FLUX.2-klein (Qwen3)：`[9, 18, 27]`
- **原因**：允许尝试不同的文本编码器隐藏状态组合，用于自定义对齐或研究目的。
- **注意**：此选项为实验性功能，仅适用于 FLUX.2 模型。更改层索引会使已缓存的文本嵌入失效，需要重新生成。层数必须与模型期望的输入一致（3 层）。

### `--gradient_checkpointing`

- **内容**：训练过程中按层计算并累积梯度，以降低显存峰值，但训练会变慢。

### `--gradient_checkpointing_interval`

- **内容**：transformer block checkpointing 的模型相关 interval。1 基本等同于启用 `--gradient_checkpointing`。
- **说明**：Flux、Flux.2、Flux.3 Image Klein、Krea 2、LTXVideo2、MageFlow、Qwen4、Qwen Image 2.1、Z-Image 和 Wan 在 whole-block 路径上使用连续的 *n* 个 block chunk。其他支持此选项的模型族可能仍使用旧的“每第 *n* 个 block checkpoint”行为。更大的连续分组保存更少的边界状态，但仍需重算 checkpoint 内的 block。请测量速度与峰值显存的取舍，参见 [Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.zh.md#qwen-image-21)。

### `--gradient_checkpointing_segment_stride`

- **内容**：在支持 segmented whole-block 路径的模型上，每隔 *n* 个 block 启动一个 checkpointed segment。
- **示例**：设置 `--gradient_checkpointing_interval=2` 且 `--gradient_checkpointing_segment_stride=4` 时，SimpleTuner 会 checkpoint 两个 block，然后正常运行接下来的两个 block，如此重复。
- **说明**：仅在已安装的 SimpleTuner 版本中暴露 segmented whole-block 支持的模型族上生效。不支持的模型族会记录 warning 并忽略该值。stride 必须大于或等于 interval。参见 [Segmented Checkpointing](experimental/SEGMENTED_CHECKPOINTING.md)。

### `--gradient_checkpointing_backend`

- **选项**：`torch`、`torch-ffn`、`unsloth`、`unsloth-ffn`
- **内容**：选择 gradient checkpointing 的实现方式和范围。
  - `torch`（默认）：checkpoint 整个受支持 block，并在 backward 重算 activation。
  - `torch-ffn`：在有清晰 FFN 边界的模型上，只 checkpoint feed-forward 部分。
  - `unsloth`：checkpoint 整个受支持 block，并把保存的 tensor 卸载到 CPU。
  - `unsloth-ffn`：只 checkpoint feed-forward 部分，并把保存的 tensor 卸载到 CPU。
- **说明**：仅在启用 `--gradient_checkpointing` 时生效。`unsloth` 变体需要 CUDA。FFN-only 变体目前支持 Chroma、Flux、Krea 2、Kandinsky 6 Video、LTXVideo2、MageFlow、Qwen4、Wan 和 Z-Image；模型不支持该 scope 时会直接报错。实测 tradeoff 见 [Unsloth-style checkpointing](experimental/UNSLOTH_CHECKPOINTING.md)。

### `--gradient_checkpointing_offload_attention`

- **内容**：在有清晰 attention/FFN 边界的模型上，把 attention 侧保存的 activations 卸载到 CPU。
- **原因**：当传输比重算 attention 更便宜时，可降低 VRAM，且不需要支付完整 attention 重算成本。
- **说明**：它可以单独启用。也可与模型支持的任意 checkpoint backend 组合。仅在已安装的 SimpleTuner 版本中暴露清晰 attention/FFN 边界的模型族上生效；不支持的模型会直接报错。

### `--gradient_checkpointing_offload_pin_memory_max_buckets`

- **默认值**：`12`
- **内容**：activation offload 可使用的 pinned CPU tensor bucket 最大数量。
- **原因**：pinned memory 有利于 CPU/GPU 传输，但可变分辨率和文本长度会产生少见 tensor 形状。达到上限后，新的 bucket 形状会改用普通 CPU memory。
- **说明**：设为 `0` 可关闭 activation offload 的 pinned-memory pooling。

### `--gradient_checkpointing_offload_prefetch`

这项实验功能默认关闭（`false`）。训练器会学习恢复激活值的顺序，分别测量开启和关闭预取时前向和反向传播的总耗时。预取使耗时缩短超过 2% 时，训练器会保留预取。使用锁页内存进行异步复制。

在 Qwen4 上，使用 `unsloth` 或 `unsloth-ffn` 检查点后端，或者将 `--qwen4_offload_intermediate_layers` 设为正数。其他模型需要 `--gradient_checkpointing_offload_attention`。

### `--qwen4_keep_indexed_layers`

将最后 N 个索引注意力层的激活值保留在 GPU 上。这会减少重算，提高显存峰值。在 Qwen4-35B-A3B 上设为 `4` 可跳过第 28、32、36 和 40 层的重算。使用 `torch` 或 `unsloth` 逐层设置检查点，不设置检查点间隔和分段步幅。默认值为 `0`。

### `--qwen4_gdn_budget_layers`

对 n-gram 查表之后符合条件的前 N 个 Gated DeltaNet 层使用单独的 Inductor 计算图。设置 `--dynamo_backend=inductor` 和 `--dynamo_use_regional_compilation`，关闭梯度检查点和块交换。需要支持 `torch.autograd.graph.region_activation_memory_budget` 的 PyTorch 版本。默认值 `0` 表示关闭这项实验功能。

### `--qwen4_gdn_memory_budget`

Inductor 只对 `--qwen4_gdn_budget_layers` 选中的层应用该比例。值越小，重算越多。取值范围为 `0` 到 `1`，默认值为 `0.60`。该比例针对每个区域内保存的激活值。显存总用量还包括权重、梯度和工作区。

### `--qwen4_offload_intermediate_layers`

将解码器第 1 至第 N 层保存的 MoE 行数据和 Gated DeltaNet 状态卸载到 CPU。只处理检查点分段以外的层。在 CUDA 上使用 Inductor 区域编译，关闭块交换。可以关闭检查点，也可以把分段步幅设为大于检查点间隔的值，在各段之间留出空隙。默认值 `0` 表示关闭卸载。可尝试 `--gradient_checkpointing_offload_prefetch`，使数据恢复与反向传播重叠。

### `--refiner_training`

- **内容**：启用自定义混合专家模型系列训练。详情参见 [Mixture-of-Experts](MIXTURE_OF_EXPERTS.md)。

## 精度

### `--quantize_via`

- **选项**：`cpu`、`accelerator`、`pipeline`
  - `accelerator` 可能稍快，但在 Flux 等大模型上 24G 卡可能 OOM。
  - `cpu` 量化约需 30 秒。（**默认**）
  - `pipeline` 将量化交给 Diffusers，通过 `--quantization_config` 或管线可用的预设（如 `nf4-bnb`、`int8-torchao` `fp8-torchao`、`int8-quanto`、`.gguf` 检查点）。
  - Qwen4 通过 Transformers 加载三种 INT8 预设。

### `--adapter_model_precision`

- **可选值**：`no_change`（默认）、`fp32`。
- `no_change` 保留现有适配器精度行为。`fp32` 将可训练的 LoRA/LyCORIS 参数和辅助可训练模块存储为 FP32，冻结的基础模型权重保持配置的精度。启用训练的文本编码器适配器也会转换为 FP32。
- FP32 可以保留在 BF16 中因舍入而丢失的小幅更新，但会增加适配器、梯度和优化器状态的内存占用。前向计算的混合精度仍由 `--mixed_precision` 控制。
- 需要 `--model_type=lora` 和支持 FP32 参数的优化器，如 `torch-adamw` 或 `optimi-adamw`。不兼容 `adamw_bf16`。此选项不会量化适配器。

### `--text_encoder_1_precision`

使用 `--text_encoder_1_precision`、`--text_encoder_2_precision`、`--text_encoder_3_precision` 或 `--text_encoder_4_precision` 设置所选模型使用的各个文本编码器的精度。默认值均为 `no_change`。使用受支持的量化精度可降低编码器的内存占用。对于 Z-Image 等单编码器模型，请设置 `--text_encoder_1_precision`。

### `--base_model_precision`

- **内容**：降低模型精度并用更少内存训练。支持三种量化后端：BitsAndBytes（pipeline）、TorchAO（pipeline 或手动）、Optimum Quanto（pipeline 或手动）。

#### Diffusers 管线预设

- `nf4-bnb` 通过 Diffusers 加载 4-bit NF4 BitsAndBytes 配置（仅 CUDA）。需要 `bitsandbytes` 与支持 BnB 的 diffusers。
- `int4-torchao`、`int8-torchao` `fp8-torchao`、`fp8wo-torchao` 通过 Diffusers 使用 TorchAoConfig（CUDA）。需要 `torchao` 与较新的 diffusers/transformers。
- `int8-quanto`、`int4-quanto`、`int2-quanto`、`fp8-quanto`、`fp8uz-quanto` 通过 Diffusers 使用 QuantoConfig。Diffusers 会将 FP8-NUZ 映射为 float8 权重；如需 NUZ 变体请使用手动 quanto 量化。
- `.gguf` 检查点会被自动检测，并在可用时使用 `GGUFQuantizationConfig` 加载。需安装较新的 diffusers/transformers 以支持 GGUF。

#### Optimum Quanto

由 Hugging Face 提供的 optimum-quanto 在所有支持平台上表现可靠。

- `int8-quanto` 兼容性最好，通常效果也最佳
  - 在 RTX4090 及其它 GPU 上训练最快
  - CUDA 设备对 int8/int4 使用硬件加速 matmul
    - int4 仍然非常慢
  - 支持 `TRAINING_DYNAMO_BACKEND=inductor`（`torch.compile()`）
- `fp8uz-quanto` 是 CUDA 与 ROCm 的实验性 fp8 变体
  - 在 AMD Instinct 等新架构上支持更好
  - 在 4090 上训练可能略快于 `int8-quanto`，但推理更慢（慢 1 秒）
  - 支持 `TRAINING_DYNAMO_BACKEND=inductor`（`torch.compile()`）
- `fp8-quanto` 目前不使用 fp8 matmul，且在 Apple 系统不可用
  - CUDA/ROCm 仍缺少硬件 fp8 matmul，可能明显慢于 int8
    - 使用 MARLIN 内核进行 fp8 GEMM
  - 与 dynamo 不兼容，尝试组合时会自动禁用 dynamo

#### TorchAO

PyTorch 的新库 AO，可将线性层与 2D 卷积（如 unet 结构）替换为量化版本。
<!-- Additionally, it provides an experimental CPU offload optimiser that essentially provides a simpler reimplementation of DeepSpeed. -->

- `int8-torchao` 将内存占用降低到与 Quanto 各精度级别相当
  - 撰写时在 Apple MPS 上略慢（11s/iter），Quanto 为 9s/iter
  - 不使用 `torch.compile` 时，在 CUDA 上与 `int8-quanto` 速度与内存相当，ROCm 速度未知
  - 使用 `torch.compile` 时慢于 `int8-quanto`
- `fp8-native` and `fp8-torchao` 需要支持 FP8 scaled matmul 的 Ada Lovelace（RTX 40/L40S）、Hopper（H100/H200）或更新的加速器
- `fp8-transformerengine` 会把符合条件的 Linear 层替换为 TransformerEngine FP8 模块，并用 TE FP8 autocast 包装模型 forward。使用 `pip install 'simpletuner[transformerengine]'` 安装；此 preset 面向 Ada Lovelace、Hopper 或更新的 CUDA 加速器。

##### 优化器

TorchAO 提供通用 4bit/8bit 优化器：`ao-adamw8bit`、`ao-adamw4bit`

还提供面向 Hopper（H100 或更高）的优化器：`ao-adamfp8`、`ao-adamwfp8`

#### SDNQ（SD.Next Quantization Engine）

[SDNQ](https://github.com/disty0/sdnq) 是针对训练优化的量化库，支持 AMD（ROCm）、Apple（MPS）、NVIDIA（CUDA）。它提供随机舍入与量化优化器状态，实现高效量化训练。

##### 推荐精度等级

##### 推荐精度等级

**全量微调**（更新模型权重）：
- `uint8-sdnq` - 内存节省与训练质量的最佳平衡
- `uint16-sdnq` - 更高精度，追求最高质量（例如 Stable Cascade）
- `int16-sdnq` - 有符号 16-bit 备选
- `fp16-sdnq` - 量化 FP16，结合 SDNQ 优势的最高精度
- `fp8-sdnq` - 使用 SDNQ 原生 FP8 matmul 的 FP8 权重，面向 H100/H200 级加速器

**LoRA 训练**（冻结基础模型权重）：
- `int8-sdnq` - 有符号 8-bit，通用选择
- `int6-sdnq`, `int5-sdnq` - 更低精度，更小内存
- `uint5-sdnq`, `uint4-sdnq`, `uint3-sdnq`, `uint2-sdnq` - 激进压缩

**注记：** `int7-sdnq` 可用但不推荐（慢，且比 int8 小不了多少）。

**重要：** 低于 5-bit 精度时，SDNQ 会自动启用 8 步 SVD（奇异值分解）以保持质量。SVD 量化更慢且非确定，因此 Disty0 在 Hugging Face 提供预量化的 SVD 模型。SVD 在训练中增加计算开销，所以对权重会更新的全量微调应避免使用。

**关键特性：**
- 跨平台：在 AMD、Apple、NVIDIA 上表现一致
- 训练优化：使用随机舍入减少量化误差累积
- 内存高效：支持量化优化器状态缓冲
- 解耦矩阵乘：权重精度与 matmul 精度独立（支持 INT8/FP8/FP16 matmul）

##### SDNQ Native Matmul 选项

- `--sdnq_weights_dtype`{#-sdnq_weights_dtype} - 覆盖 SDNQ 存储 dtype，例如 `float8_e4m3fn`、`int8` 或 `uint4`。
- `--sdnq_quantized_matmul_dtype`{#-sdnq_quantized_matmul_dtype} - Matmul dtype：`auto`、`int8`、`float8_e4m3fn`、`fp8`、`float16` 或 `fp16`。
- `--sdnq_group_size`{#-sdnq_group_size} - 量化 group size。`-1` 表示整张量 static matmul；`fp8-sdnq` 默认使用 `-1`。
- `--sdnq_use_quantized_matmul`{#-sdnq_use_quantized_matmul} - 启用或禁用 SDNQ quantized matmul。未设置时，`fp8-sdnq` 仅在 SDNQ compile 模式和 FP8 matmul 支持都可用时使用原生 FP8 matmul；其他 preset 跟随 SDNQ compile 可用性。
- `--sdnq_compile_mode`{#-sdnq_compile_mode} - `auto`、`compile` 或 `eager`。控制 SDNQ 内部 `torch.compile` 的使用。目前 SDNQ quantized matmul 需要 compile 模式；eager 模式使用 dequantized matmul。
- `--sdnq_use_static_quantization`{#-sdnq_use_static_quantization}、`--sdnq_use_stochastic_rounding`{#-sdnq_use_stochastic_rounding}、`--sdnq_dequantize_fp32`{#-sdnq_dequantize_fp32} - 覆盖 SDNQ 训练量化默认值。
- `--sdnq_use_svd`{#-sdnq_use_svd}、`--sdnq_svd_rank`{#-sdnq_svd_rank}、`--sdnq_svd_steps`{#-sdnq_svd_steps} - 配置低 bit SDNQ preset 的 SVDQuant。
- `--sdnq_use_hadamard`{#-sdnq_use_hadamard}、`--sdnq_hadamard_group_size`{#-sdnq_hadamard_group_size} - 启用并配置 SDNQ Hadamard rotation。
- `--sdnq_modules_to_not_convert`{#-sdnq_modules_to_not_convert}、`--sdnq_modules_to_not_use_matmul`{#-sdnq_modules_to_not_use_matmul} - JSON 数组、文件路径或逗号分隔的 module pattern。
- `--sdnq_modules_dtype_dict`{#-sdnq_modules_dtype_dict}、`--sdnq_modules_quant_config`{#-sdnq_modules_quant_config} - 用于逐模块 dtype/quantization 覆盖的 JSON 对象或文件路径。

##### SDNQ 优化器

SDNQ 提供可选量化状态缓冲的优化器以进一步节省内存：

- `sdnq-adamw` - 带量化状态缓冲的 AdamW（uint8，group_size=32）
- `sdnq-adamw+no_quant` - 不量化状态的 AdamW（对比用）
- `sdnq-adafactor` - 带量化状态缓冲的 Adafactor
- `sdnq-came` - 带量化状态缓冲的 CAME
- `sdnq-lion` - 带量化状态缓冲的 Lion
- `sdnq-muon` - 带量化状态缓冲的 Muon
- `sdnq-muon+quantized_matmul` - Muon 在 zeropower 计算中使用 INT8 matmul

所有 SDNQ 优化器默认使用随机舍入，可通过 `--optimizer_config` 设置如 `use_quantized_buffers=false` 以禁用状态量化。

**Muon 特定选项：**
- `use_quantized_matmul` - 在 zeropower_via_newtonschulz5 中启用 INT8/FP8/FP16 matmul
- `quantized_matmul_dtype` - matmul 精度：`int8`（消费级 GPU）、`fp8`（数据中心）、`fp16`
- `zeropower_dtype` - zeropower 计算精度（当 `use_quantized_matmul=True` 时忽略）
- 使用 `muon_` 或 `adamw_` 前缀为 Muon 与 AdamW 回退设置不同值

**预量化模型：** Disty0 在 [huggingface.co/collections/Disty0/sdnq](https://huggingface.co/collections/Disty0/sdnq) 提供预量化 uint4 SVD 模型。正常加载后，在导入 SDNQ 后调用 `convert_sdnq_model_to_training()` 进行转换（必须在加载前导入 SDNQ 以注册 Diffusers）。

**检查点说明：** SDNQ 训练模型会同时保存为训练恢复用的 PyTorch 原生格式（`.pt`）与推理用的 safetensors 格式。由于 SDNQ 的 `SDNQTensor` 使用自定义序列化，恢复训练必须使用原生格式。

**磁盘节省提示：** 可仅保留量化权重，需要推理时使用 SDNQ 的 [dequantize_sdnq_training.py](https://github.com/Disty0/sdnq/blob/main/scripts/dequantize_sdnq_training.py) 进行反量化。

### `--quantization_config`

- **内容**：在 `--quantize_via=pipeline` 时，用于覆盖 Diffusers `quantization_config` 的 JSON 对象或文件路径。
- **方式**：接受内联 JSON（或文件）定义组件级配置，键可包含 `unet`、`transformer`、`text_encoder` 或 `default`。
- **示例**：

```json
{
  "unet": {"load_in_4bit": true, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "bfloat16"},
  "text_encoder": {"quant_type": {"group_size": 128}}
}
```

该示例在 UNet 上启用 4-bit NF4 BnB，并在文本编码器上启用 TorchAO int4。

#### Torch Dynamo

在 WebUI 中启用 `torch.compile()`，前往 **Hardware → Accelerate (advanced)** 并将 **Torch Dynamo Backend** 设为你偏好的编译器（如 *inductor*）。额外开关可选择优化 **mode**、启用 **dynamic shape** 防护，或开启 **regional compilation** 以加快深层 Transformer 的冷启动。

相同配置可在 `config/config.env` 中表达：

```bash
TRAINING_DYNAMO_BACKEND=inductor
```

可选与 `--dynamo_mode=max-autotune` 或 UI 中暴露的其他 Dynamo 参数搭配以细调。

注意训练前几个步骤会比平时慢，因为后台正在编译。

要将设置持久化到 `config.json`，添加等效键：

```json
{
  "dynamo_backend": "inductor",
  "dynamo_mode": "max-autotune",
  "dynamo_fullgraph": false,
  "dynamo_dynamic": false,
  "dynamo_use_regional_compilation": true
}
```

省略你希望继承 Accelerate 默认值的项（例如省略 `dynamo_mode` 以使用自动选择）。

### `--dynamo_wrapper`

选择 TorchInductor 的 host wrapper。`cpp` 为默认值并减少调度开销；`python` 保留旧版本行为。该选择会写入 Mega-Cache 文件名和 manifest。

### `--dynamo_cache_export`

累积 PyTorch Mega-Cache blob 的可选路径。SimpleTuner 会在编译前加载兼容 blob，在第一个成功的优化器步骤后导出，并在每次 checkpoint 和关闭时检查新的 artifact key。`<路径>.manifest.json` 会记录 PyTorch/Triton/GPU 运行时和 SHA256。未覆盖的 shape 会正常编译，其产物会加入下一次导出。只应加载可信的缓存 blob。
当该值是目录、以路径分隔符结尾或没有扩展名时，SimpleTuner 会根据模型、运行时、加速器和影响计算图的配置生成稳定文件名，并在 Hub 上查找同名文件。

### `--dynamo_cache_export_after_first_step`

为 `true`（默认）时，在第一个成功的优化器步骤后导出 Mega-Cache。设为 `false` 只会跳过这次早期导出；checkpoint 和训练结束导出仍会执行。

### `--dynamo_hub_repo_id`

用于获取和发布 `--dynamo_cache_export` blob 的可选 Hugging Face 仓库。Blob 与 manifest 会在一次 commit 中上传；不存在的仓库会创建为 private。Hub 故障不会中止训练，本地导出仍会保留。

### `--attention_mechanism`

支持多种注意力机制，兼容性与权衡不同：

- `diffusers` 使用 PyTorch 原生 SDPA 内核。
- `xformers` 在模型暴露 `enable_xformers_memory_efficient_attention` 时启用 Meta 的 [xformers](https://github.com/facebookresearch/xformers) 注意力内核（训练+推理）。
- `flash-attn`、`flash-attn-2`、`flash-attn-3`、`flash-attn-3-varlen` 接入 Diffusers 的 `attention_backend`，将注意力路由到 FlashAttention v1/2/3 内核。需安装对应的 `flash-attn` / `flash-attn-interface`，且 FA3 目前需要 Hopper GPU。
- `flex` 选择 PyTorch 2.5 的 FlexAttention 后端（CUDA 上 FP16/BF16）。需单独编译/安装 Flex 内核，见 [documentation/attention/FLEX.md](attention/FLEX.md)。
- `kohaku-fa` 在 A100（sm_80）、SM86 Ampere（RTX 30 系列/A40）、Ada（RTX 40 系列/L40S，sm_89）、Hopper（sm_90）、RTX Blackwell（sm_120）和 GB10（DGX / RTX Spark，sm_121）上使用内置 CuTe 内核。在 B200/B300（sm_100/sm_103）上，Qwen4 使用 CuTe，其他模型使用内置 [KohakuFA](https://github.com/KohakuBlueleaf/KohakuFA) 的 Gluon 后端。`cuda` 和 `cuda13` 扩展包含标准 CuTe 依赖：PyTorch >= 2.11、CUTLASS DSL >= 4.8、TVM FFI >= 0.1.14、Ninja >= 1.11 和 C++17 编译器；原生扩展在首次使用时编译。Gluon 需要 PyTorch >= 2.9 和 Triton >= 3.7。支持 FP16/BF16 Q/K/V、布尔掩码、1..512 的头维度和分组查询注意力。CuTe 分别保存未缩放的分数最大值和对数归一化，将 P 和 dS 各舍入一次到输入类型，以 FP32 累加，并在累加后缩放 dQ/dK。反向传播的 delta 使用实际舍入后的前向输出。超过 65,535 的 batch/head 乘积采用展平启动网格。所选调度遵循 PyTorch 当前的确定性策略：无序原子反向传播在严格模式下报错，在仅警告模式下发出警告。Linux ARM64 上的 GB10 需要支持 CUDA 的 ARM64 PyTorch、`python -m pip install 'nvidia-cutlass-dsl[cu13]>=4.8,<4.9'` 和 `export CUTE_DSL_ARCH=sm_121a`。可选的限定 FA4 调度需要精确匹配[上游验证的安装环境](https://github.com/SimpleTuner-io/KohakuFA-CuTe#install)；标准 CuTe 路径不需要外部注意力包。
- `kohaku-fa-auto` 是默认训练策略。依赖已安装时，sm_80/sm_86/sm_89/sm_90/sm_120/sm_121 上的兼容调用使用 CuTe。CPU/MPS、不支持的 GPU、B200/B300（Qwen4 除外）、FP32 输入、dropout、加性掩码、不支持的形状、上下文并行和 MiniMax-H3 稀疏注意力使用原生 SDPA。评估也使用原生注意力。所选内核的导入、编译和执行错误会直接抛出。显式选择原生 SDPA 请使用 `diffusers`。注意力调用的基准结果不代表完整训练的加速。
- `metal-flash-attention` 在 Apple Silicon 上使用 Universal Metal Flash Attention 的 PyTorch custom-op 后端。请先安装 UMFA 的 `examples/pytorch-custom-op-ffi` 包；SimpleTuner 通过 PyTorch 的 MPS SDPA dispatcher 路由注意力，当前 UMFA build 会注册该 dispatcher。符合条件的 MPS FP32/FP16/BF16 4D SDPA 调用 —— 任意 head 数量（含 single-head）、任意 sequence length、transposed FLUX-style layouts、最多 4D 的 bool/additive masks、以及 causal 调用（含训练 —— causal backward 通过精确梯度一致性验证） —— 会直接编码进 PyTorch 的 MPS command stream，没有每次调用的同步；FP16/BF16 输入使用原生低精度 kernel，不会提升为 FP32。带 dropout 或 `enable_gqa` 的调用会 fallback 到 PyTorch SDPA；旧的 `PrivateUse1` build 会被 `torch.device("mps")` tensors 绕过。SimpleTuner 会在启动时做 FP32/FP16/BF16 forward 和 autograd 数值一致性检查，以及 causal forward parity，并拒绝数值不匹配或不暴露 `get_dispatch_stats()` 的 UMFA build。`metal-flash-attention-int8` 和 `metal-flash-attention-int4` 会通过 `set_quantization_mode(ext.QUANT_INT8, ext.QUANT_BLOCK_WISE)` 或 `set_quantization_mode(ext.QUANT_INT4, ext.QUANT_BLOCK_WISE)` 设置 UMFA 的全局 blockwise quantization mode，切换 backend 时清除该模式，并需要额外的启动检查来确认输出连接 autograd、multi-head 梯度有限、dispatcher-level bool/additive mask 支持且没有 PyTorch fallback。运行中可使用 `metal_sdpa_extension.get_dispatch_stats()` 确认 `fp32_instream`（量化别名则为 `quantized_autograd`）增加且 `pytorch_fallback` 保持为 `0`；all-true bool masks 还会增加 `mask_all_true_skipped`。扩展还提供 `rope_scaled_dot_product_attention`，一个符合 FLUX.1/FLUX.2/Krea2/Z-Image interleaved-pair rotary 约定的融合 RoPE+SDPA 入口；训练走融合 autograd（backward 中对 dQ/dK 应用逆旋转）；需要梯度的带 mask 或 GQA 调用则 fallback 到 eager 旋转。
- `native-efficient`、`native-flash`、`native-math`、`native-npu` 和 `native-xla` 选择对应的原生注意力后端。训练和推理均禁用 cuDNN SDPA，因为包括 cuDNN 9.27 在内的版本可能从有限输入产生 NaN 梯度。`cudnn` 和 `native-cudnn` 会被拒绝；请改用 `kohaku-fa-auto` 或 `native`。
- `sla` 启用 [Sparse–Linear Attention (SLA)](https://github.com/thu-ml/SLA)，提供可调的稀疏/线性混合内核，训练与验证均可使用。
  - 选择该后端前请安装 SLA 包（例如 `pip install -e ~/src/SLA`）。
  - SimpleTuner 会将 SLA 学到的投影权重保存到每个检查点内的 `sla_attention.pt`，恢复与推理时需保留该文件以保持 SLA 状态。
  - 由于骨干网络围绕 SLA 的混合稀疏/线性行为进行调优，推理时也需要 SLA。详见 `documentation/attention/SLA.md`。
  - 如需实验，可使用 `--sla_config '{"topk":0.15,"blkq":32,"tie_feature_map_qk":false}'`（JSON 或 Python dict）覆盖 SLA 默认运行时设置。
- `sageattention`、`sageattention-int8-fp16-triton`、`sageattention-int8-fp16-cuda`、`sageattention-int8-fp8-cuda` 包装对应的 [SageAttention](https://github.com/thu-ml/SageAttention) 内核。这些面向推理，必须配合 `--sageattention_usage` 防止误用于训练。
  - 简单来说，SageAttention 可降低推理计算量。

内置 CuTe 包还导出 `neighborhood_attention(q, k, v, spatial_shape=(height, width), window_size=(window_h, window_w), scale=None)`，用于无需 NATTEN 的显式二维邻域注意力。它要求形状相同的 FP16/BF16 CUDA 张量 `[batch, heads, height*width, 64]`，步长和膨胀率均为一，且窗口不能超过空间尺寸。边界窗口向内平移，偶数大小的窗口也如此。默认缩放为 `0.125`；支持 autograd 和 `torch.compile`。此 API 独立于 SDPA 后端选择和 LTX 解码器的三维邻域内核。

> ℹ️ Flash/Flex/PyTorch 后端选择依赖 Diffusers 的 `attention_backend` 分发器，因此目前主要受益于已启用该路径的 Transformer 风格模型（Flux、Wan 2.x、LTXVideo、QwenImage 等）。经典 SD/SDXL UNet 仍直接使用 PyTorch SDPA。

使用 `--sageattention_usage` 启用 SageAttention 训练需谨慎，因为其自定义 CUDA 实现不会为 QKV 线性层追踪或传播梯度。

- 这会导致这些层完全未训练，可能引发模型崩塌，或仅在短期训练中带来轻微改善。

---

## 📰 Publishing


### `--hf_dataset_token_names`

数据集下载席位. 按顺序列出席位名称的 JSON 数组。Webshart 和 Hugging Face 数据集读取会轮流使用这些席位。在 Publishing → Authentication 中保存每个席位的只读令牌。托管作业会在启动时收到所选令牌。CLI 作业从工作节点的环境变量读取令牌，例如 `SIMPLETUNER_HF_TOKEN_TRANSFER2`。上传仍使用发布账户。

```json
{"hf_dataset_token_names": ["transfer", "transfer2", "transfer3"]}
```

### `--push_to_hub`

- **内容**：提供后，训练完成会将模型上传至 [Hugging Face Hub](https://huggingface.co)。使用 `--push_checkpoints_to_hub` 还会推送每个中间检查点。

### `--push_checkpoints_to_hub`

在训练过程中将中间检查点上传到同一个 Hugging Face 仓库。默认情况下，每次上传都会更新仓库根目录，并在 `checkpoint-<step>/` 中保存一份副本。启用 `--push_to_hub` 但不启用此选项时，只会在训练结束后上传模型。

### `--hub_checkpoint_root_only`

同时启用 `--push_to_hub` 和 `--push_checkpoints_to_hub` 时，开启此选项可在每次上传检查点时仅更新仓库根目录。默认关闭。此选项不会删除远程仓库中已有的检查点目录，也不会影响本地检查点的保留策略。

```json
{
  "push_to_hub": true,
  "push_checkpoints_to_hub": true,
  "hub_checkpoint_root_only": true
}
```

### `--push_to_hub_background`

- **内容**：使用后台工作线程上传至 Hugging Face Hub，使检查点推送不会暂停训练循环。
- **原因**：Hub 上传异步进行，同时训练与验证继续运行。最终上传仍会在结束前等待，以确保失败可见。

### `--webhook_config`

- **内容**：Webhook 目标配置（如 Discord、自定义端点），用于实时接收训练事件。
- **原因**：允许通过外部工具和看板监控训练进度，在关键阶段接收通知。
- **说明**：可在训练前设置 `SIMPLETUNER_JOB_ID` 环境变量以填充 webhook payload 的 `job_id` 字段：
  ```bash
  export SIMPLETUNER_JOB_ID="my-training-run-name"
  python train.py
  ```
对接多个训练任务的监控工具可据此识别事件来源。若未设置 SIMPLETUNER_JOB_ID，webhook payload 中 job_id 为 null。

### `--return_worker_outputs`

向 GPU 工作节点提交任务时，在 Publishing 中启用 **Return Remote Worker Outputs**。训练成功后，工作节点会通过已有的认证 URL 分块将输出文件发送给协调器。可在任务详情中下载完整归档。此功能不需要对象存储，也不会在训练过程中复制检查点。本地训练不受此选项影响。

启动 GPU 工作节点前，WebUI 会检查结果的保存位置。使用 Vast.ai 时，请选择返回协调器、带写入令牌的 Hub 仓库或带访问密钥的 S3/R2 存储桶。对于自管理的工作节点，还可以明确选择将文件保留在节点上。协调器将返回的文件解包到 `output_dir/<job-id>`，以便断开连接后仍能在 Checkpoints 中查看。请为归档及解包后的文件预留磁盘空间。

### `--publishing_config`

- **内容**：可选 JSON/dict/文件路径，描述非 Hugging Face 的发布目标（S3 兼容存储、Backblaze B2、Azure Blob Storage、Dropbox）。
- **原因**：与 `--webhook_config` 解析方式一致，可将产物分发到 Hub 之外。发布在验证后由主进程使用当前 `output_dir` 执行。
- **说明**：这些目标可与 `--push_to_hub` 叠加使用。启用前请在 `.venv` 中安装相应 SDK（例如 `boto3`、`azure-storage-blob`、`dropbox`）。完整示例见 `documentation/publishing/README.md`。

### `--hub_model_id`

- **内容**：Hugging Face Hub 模型名称与本地结果目录名。
- **原因**：该值用作 `--output_dir` 下的目录名称。若设置 `--push_to_hub`，这将成为 Hugging Face Hub 上的模型名。

### `--model_card_base_model`

- **作用**：在生成的模型卡和通用 LoRA 推理示例中使用的 Hugging Face 基础模型仓库 ID。
- **默认值**：未设置；当 `--pretrained_model_name_or_path` 是 Hub ID 时使用该值。本地路径会替换为 `<model_family>/unknown-model`。
- **适用情况**：从本地或容器内置检查点训练且已知原始仓库时设置。此选项只更改发布的元数据，不会改变训练时加载的权重。请使用 `black-forest-labs/flux-3-image-klein-base` 这样的仓库 ID，而不是文件路径或 URL。

### `--modelspec_comment`

- **内容**：嵌入到 safetensors 文件元数据中的文本，键为 `modelspec.comment`
- **默认值**：None（禁用）
- **说明**：
  - 在外部模型查看器（ComfyUI、模型信息工具）中可见
  - 接受字符串或字符串数组（用换行符连接）
  - 支持 `{env:VAR_NAME}` 占位符用于环境变量替换
  - 在写入元数据时支持 `{current_step}`、`{current_epoch}` 和 `{timestamp}`
  - `{timestamp}` 使用 UTC ISO 8601 值
  - 每个检查点使用保存时的当前配置值

**示例（字符串）**：
```json
{
  "modelspec_comment": "在我的自定义数据集 v2.1 上训练"
}
```

**示例（数组，多行）**：
```json
{
  "modelspec_comment": [
    "训练运行：experiment-42",
    "数据集：custom-portraits-v2",
    "备注：{env:TRAINING_NOTES}"
  ]
}
```

### `--disable_benchmark`

- **内容**：禁用启动时在 step 0 的验证/基准测试。其输出会拼接到训练模型验证图像的左侧。

## 📂 数据存储与管理

### `--data_backend_config`

- **内容**：SimpleTuner 数据集配置路径。
- **原因**：可将不同存储介质上的多个数据集组合到同一训练会话中。
- **说明**：
  - 从 `config.json` 和 `config.toml` 读取的字符串值支持 `{env:VAR_NAME}`
  - 被引用的 `multidatabackend.json` 内部字符串值也支持 `{env:VAR_NAME}`
- **示例**：配置示例见 [multidatabackend.json.example](https://github.com/bghira/SimpleTuner/blob/main/config/multidatabackend.json.example)，更多信息见 [此文档](DATALOADER.md)。

### `--override_dataset_config`

- **内容**：提供后允许 SimpleTuner 忽略缓存配置与当前配置之间的差异。
- **原因**：SimpleTuner 首次在数据集上运行时会创建缓存文档，其中包含数据集配置（包括 `crop` 与 `resolution` 等）。随意或误改这些值可能导致训练随机崩溃，因此不建议使用该参数，最好通过其他方式解决配置差异。

### `--data_backend_sampling`

- **内容**：多数据后端时可选择不同采样策略。
- **选项**：
  - `round-robin` - 按配置顺序从每个活跃数据集轮流取一个批次。第一个启用的数据集必须始终活跃，其长度决定每轮训练的长度。较短的数据集按需重复。概率设为 1 表示启用，设为 0 表示跳过。不支持滑块分组和概率衰减。
  - `uniform` 按活动数据集的 `probability` 权重抽样。权重相同，各数据集每次被选中的概率就相同。
  - `auto-weighting`（默认）将各数据集的 `probability` 乘以其训练批次数。`probability` 相同时，批次数翻倍，抽样权重也翻倍。`disable_after_epoch_step` 可在轮内逐渐降低该权重。

### `--native_pass_seed_stride`

使用 Webshart 原生采样器进行 `round-robin` 混合时，较短的数据集每重复一轮，其采样种子就增加这个正整数，并对 2⁶⁴ 取模。默认值为 `1`。首轮使用原始种子。恢复训练时请保持增量一致。显式设置的 `webshart.shuffle_seed` 仍独立决定分片遍历顺序。

### `--vae_enable_tiling`

使用 `--vae_enable_tiling=true` 可从启动时启用 VAE 分块。即使此选项为 false，支持分块且尚未分块的 CUDA VAE 在编码或解码时发生显存不足后，也会自动启用分块并重试一次。后续调用继续使用分块。如果分块已启用、不受支持，或重试仍失败，错误将继续抛出。其他错误和非 CUDA 内存不足错误不会重试。

### `--vae_cache_scan_behaviour`

- **内容**：配置完整性扫描的行为。
- **原因**：数据集可能在多个训练阶段被错误配置，例如误删 `.json` 缓存并改用方形裁剪配置，导致缓存不一致。可在 `multidatabackend.json` 中设置 `scan_for_errors=true` 进行修复。扫描时会根据 `--vae_cache_scan_behaviour` 决定如何修复不一致：`recreate`（默认）删除异常缓存以重建，`sync` 则更新桶元数据以匹配真实样本。推荐值：`recreate`。

### `--enable_nsfw_check`

- **内容**：在 VAE 缓存预处理期间启用 NSFW 分类器强制检查。
- **默认值**：`false`。
- **说明**：只扫描 VAE 缓存即将处理的未缓存样本。已有 VAE 缓存和 `skip_file_discovery=vae` 会被信任，不会重新扫描。
- **更多信息**：隐私和责任说明见 [NSFW.zh.md](NSFW.zh.md)，VAE 缓存细节见 [DATALOADER.zh.md#nsfw-classifier-checks-during-vae-caching](DATALOADER.zh.md#nsfw-classifier-checks-during-vae-caching)。

### `--nsfw_check_models`

- **内容**：Hugging Face Transformers 图像分类模型的 CSV 列表。可用 `:threshold=0.5` 为单个模型指定阈值。
- **默认值**：`Falconsai/nsfw_image_detection:threshold=0.5,AdamCodd/vit-base-nsfw-detector:threshold=0.5`。
- **说明**：仅支持标准 Transformers 模型。不会启用 `trust_remote_code`，也不会加载依赖 `timm` 的分类器。

### `--nsfw_check_min_votes`

- **内容**：一帧被拒绝前，必须返回 NSFW 结果的分类器数量。
- **默认值**：`2`。
- **说明**：必须至少为 `1`，且不能大于已配置分类器数量。

### `--nsfw_check_backend_types`

- **内容**：需要扫描的数据后端 `type` 值 CSV 列表。
- **默认值**：`all`。
- **示例**：`local,huggingface,csv,aws`。

### `--nsfw_check_sample_types`

- **内容**：需要扫描的数据集 `dataset_type` 值 CSV 列表。
- **默认值**：`image,conditioning`。
- **说明**：评估数据集不会被扫描。

### `--delete_nsfw_images`

- **内容**：后端支持删除时，删除被 NSFW 分类器拒绝的源样本。
- **默认值**：`false`。
- **说明**：禁用时，拒绝样本只会从当前运行的元数据中移除，源数据集文件保留。

### `--nsfw_check_video_frame_count`

- **内容**：从视频或多帧 conditioning 输入中抽样的帧数。
- **默认值**：`3`。

### `--nsfw_check_video_frame_selection`

- **内容**：视频 NSFW 检查的帧选择模式。
- **默认值**：`uniform`。
- **选项**：`uniform`、`first`、`middle`。

### `--nsfw_check_video_min_flagged_frames`

- **内容**：拒绝整个样本前，必须被拒绝的已检查视频帧数。
- **默认值**：`1`。

### `--dataloader_prefetch`

- **内容**：提前加载批次。
- **原因**：当批次较大时，从磁盘（即使是 NVMe）加载会导致训练“停顿”，影响 GPU 利用率。启用预取会保持批次缓冲，便于即时加载。

> ⚠️ 这主要适用于 H100 或更高、低分辨率且 I/O 成为瓶颈的场景。对大多数用途而言属于不必要的复杂度。

### `--dataloader_prefetch_qlen`

- **内容**：增减内存中缓存的批次数。
- **原因**：启用预取后，默认每个 GPU/进程保留 10 个条目。该值可调以增加或减少预取批次数。

### `--dataloader_prefetch_device_threshold_mb`

- **内容**：指定 dataloader 预取进行页锁定并通过专用 CUDA 流传输的最小 CPU 唯一批次载荷（MiB）。`0` 表示禁用设备暂存。
- **原因**：非常大的缓存嵌入可能会使主机到设备的传输与模型计算串行执行。此选项让传输与 GPU 计算重叠。
- **内存**：每个暂存的队列条目都会同时消耗固定主机内存和加速器内存。请从 `dataloader_prefetch_qlen: 2` 开始，并在增大前进行性能分析。
- **兼容性**：需要 `dataloader_prefetch: true` 和 CUDA。不支持与上下文并行同时使用。

### `--compress_disk_cache`

- **内容**：压缩磁盘上的 VAE 与文本嵌入缓存。
- **原因**：DeepFloyd、SD3、PixArt 使用的 T5 编码器生成的文本嵌入很大，短或重复字幕会产生大量空白。启用 `--compress_disk_cache` 可节省最多 75% 空间，平均约 40%。

> ⚠️ 需要手动删除已有缓存目录，以便训练器以压缩方式重建。

---

## 🌈 图像与文本处理

许多设置通过 [dataloader 配置](DATALOADER.md) 控制，但以下设置为全局生效。

### `--resolution_type`

- **内容**：指定 SimpleTuner 使用 `area` 面积计算还是 `pixel` 边长计算。`pixel_area` 为混合方式，用像素代替百万像素表示 `area`。
- **选项**：
  - `resolution_type=pixel_area`
    - `resolution` 设为 1024 时，会内部映射为准确面积以便高效分桶。
    - 结果尺寸示例：1024x1024、1216x832、832x1216
  - `resolution_type=pixel`
    - 数据集内所有图像会将短边缩放到该分辨率，可能导致较高显存占用。
    - 结果尺寸示例：1024x1024、1766x1024、1024x1766
  - `resolution_type=area`
    - **已弃用**。请使用 `pixel_area`。

### `--resolution`

- **内容**：输入图像分辨率（短边像素长度）
- **默认**：1024
- **说明**：若数据集未设置分辨率，该值为全局默认。

### 验证调度与提示词

`validation_step_interval`（别名为 `validation_steps`）指定每训练 N 步运行一次验证（默认 `100`）。也可通过 `validation_epoch_interval` 按已完成的轮次调度。设置 `validation_disable: true` 跳过样本生成。通过 `validation_prompt` 使用固定提示词，通过 `num_validation_images` 指定每个提示词的样本数量（默认 `1`）。

在 WebUI 中，**Settings → Configuration → Validation steps to keep**（`validation_history_steps`）控制 **Training Events** 在内存中为所有作业合计保留多少个已完成的验证步。默认保留 32 步。管理员可设置为 1 到 500 步，所有作业共用 500 条输出事件的上限。此设置不会改变验证计划或已保存的文件。

#### 为每个提示词设置管线选项

在 `user_prompt_library` 的 JSON 文件中为条目添加 `pipeline_options`，或在提示词编辑器中展开 **Pipeline options**。在内置验证和检查点推理时，SimpleTuner 会将该对象的每个键值对作为关键字参数传给管线。下例中，第二个提示词使用 `guidance_scale=4` 和 `num_inference_steps=30`，第一个提示词沿用本次训练的默认值。

```json
{
  "fox": "A fox in a pine forest",
  "fox_cfg4": {
    "prompt": "A fox in a pine forest",
    "pipeline_options": {"guidance_scale": 4, "num_inference_steps": 30}
  }
}
```

请使用管线支持的参数名。嵌套对象会原样保留。只接受显式参数的管线会忽略未知键。SimpleTuner 保留 `generator`、`callback` 和 `callback_on_step_end`。

### `--validation_resolution`

- **内容**：输出图像分辨率（像素），或 `widthxheight` 格式（如 `1024x1024`）。可用逗号分隔多个分辨率。
- **原因**：验证阶段生成的所有图像都将使用该分辨率。适用于训练分辨率与验证分辨率不同的场景。

### `--validation_method`

- **内容**：选择验证运行方式。
- **选项**：`simpletuner-local`（默认）使用内置管线；`external-script` 运行用户提供的可执行文件。
- **原因**：可将验证交给外部系统，无需本地管线暂停训练。

### `--validation_external_script`

- **内容**：当 `--validation_method=external-script` 时运行的可执行命令。使用 shell 风格切分，请正确引用命令字符串。
- **占位符**：可嵌入这些 token（`.format` 格式）以传递训练上下文。缺失值默认替换为空字符串（除非另有说明）：
  - `{local_checkpoint_path}` → `output_dir` 下最新检查点目录（至少存在一个检查点）。
  - `{local_checkpoint_path}` → `output_dir` 下最新检查点目录（至少存在一个检查点）。
  - `{global_step}` → 当前全局步数。
  - `{tracker_run_name}` → `--tracker_run_name` 的值。
  - `{tracker_project_name}` → `--tracker_project_name` 的值。
  - `{model_family}` → `--model_family` 的值。
  - `{model_type}` / `{lora_type}` → 模型类型与 LoRA 变体。
  - `{huggingface_path}` → `--hub_model_id` 的值（若已设置）。
  - `{remote_checkpoint_path}` → 最近一次上传的远程 URL（验证钩子为空）。
  - 任意 `validation_*` 配置值（例如 `validation_num_inference_steps`、`validation_guidance`、`validation_noise_scheduler`）。
- **示例**：`--validation_external_script="/opt/tools/validate.sh {local_checkpoint_path} {global_step}"`

### `--validation_external_background`

- **内容**：启用后，`--validation_external_script` 会在后台启动（fire-and-forget）。
- **原因**：无需等待外部脚本即可继续训练；该模式不检查退出码。

### `--post_upload_script`

- 每次内置验证完成后（WebUI 手动验证、定时验证或基础模型基准测试），如果未配置发布提供者，也会运行此脚本。此时，`{local_checkpoint_path}` 为 `output_dir`（无需检查点），`{remote_checkpoint_path}` 为空。已配置的提供者仍在每次成功上传后运行一次钩子，并使用其返回的路径；上传失败不会触发本地钩子。跳过、失败或中止的验证，以及外部脚本的启动，都不会触发此完成钩子。
- **内容**：每个发布目标与 Hugging Face Hub 上传完成后运行的可执行脚本（最终模型与检查点上传）。异步运行，不阻塞训练。
- **占位符**：与 `--validation_external_script` 相同的替换，加上 `{remote_checkpoint_path}`（提供者返回的 URI），可用于将发布 URL 传递给下游系统。
- **说明**：
  - 脚本按提供者/上传逐次运行；错误会记录但不会中止训练。
  - 即使没有远程上传也会调用，可用于本地自动化（例如在另一块 GPU 上推理）。
  - SimpleTuner 不会读取脚本结果；如需记录指标或图像，请直接写入你的追踪器。
- **示例**：
  ```bash
  --post_upload_script='/opt/hooks/notify.sh {remote_checkpoint_path} {tracker_project_name} {tracker_run_name}'
  ```
  `/opt/hooks/notify.sh` 向追踪系统提交的示例：
  ```bash
  #!/usr/bin/env bash
  REMOTE="$1"
  PROJECT="$2"
  RUN="$3"
  curl -X POST "https://tracker.internal/api/runs/${PROJECT}/${RUN}/artifacts" \
       -H "Content-Type: application/json" \
       -d "{\"remote_uri\":\"${REMOTE}\"}"
  ```
- **可用示例**：
  - `simpletuner/examples/_shared/external-validation/replicate_post_upload.py` 展示 Replicate 钩子，使用 `{remote_checkpoint_path}`、`{model_family}`、`{model_type}`、`{lora_type}`、`{huggingface_path}` 在上传后触发推理。
  - `simpletuner/examples/_shared/external-validation/wavespeed_post_upload.py` 展示 WaveSpeed 钩子，使用相同占位符并包含异步轮询。
  - `simpletuner/examples/_shared/external-validation/fal_post_upload.py` 展示 fal.ai Flux LoRA 钩子（需要 `FAL_KEY`）。
  - `simpletuner/examples/_shared/external-validation/use_second_gpu.py` 在第二块 GPU 上运行 Flux LoRA 推理，即使没有远程上传也能工作。

### `--post_checkpoint_script`

- **内容**：每个检查点目录写入磁盘后立即运行的可执行文件（在任何上传开始之前）。在主进程中异步运行。
- **占位符**：与 `--validation_external_script` 相同的替换，包括 `{local_checkpoint_path}`、`{global_step}`、`{tracker_run_name}`、`{tracker_project_name}`、`{model_family}`、`{model_type}`、`{lora_type}`、`{huggingface_path}` 以及任何 `validation_*` 值。该钩子中 `{remote_checkpoint_path}` 为空。
- **说明**：
  - 对定期/手动/滚动检查点都会触发，保存完成即执行。
  - 适合触发本地自动化（复制到其他卷、运行评估作业），无需等待上传完成。
- **示例**：
  ```bash
  --post_checkpoint_script='/opt/hooks/run_eval.sh {local_checkpoint_path} {global_step}'
  ```

### `--deepfloyd_validation_pipeline_mode`

- **内容**：控制 DeepFloyd 验证时的阶段串联方式。
- **选项**：`auto`, `trained-stage`, `full-pipeline`
- **默认值**：`auto`
- **原因**：`auto` 在提示词验证中运行 DeepFloyd stage I → stage II；显式使用数据集图片验证时只运行正在训练的阶段。需要保持单阶段验证时使用 `trained-stage`，需要强制加载前后固定阶段时使用 `full-pipeline`。

### `--deepfloyd_validation_stage1_model`

- **内容**：通过完整管线验证正在训练的 stage II 时使用的固定 stage I 模型。
- **默认值**：`DeepFloyd/IF-I-XL-v1.0`

### `--deepfloyd_validation_stage2_model`

- **内容**：通过完整管线验证正在训练的 stage I 时使用的固定 stage II 模型。
- **默认值**：`DeepFloyd/IF-II-M-v1.0`

### `--deepfloyd_validation_stage3_mode`

- **内容**：DeepFloyd stage II 之后可选的最终放大器。
- **选项**：`none`, `sd-x4-upscaler`
- **默认值**：`none`
- **原因**：DeepFloyd 未发布的 stage III 本质上是 4x 放大器。`sd-x4-upscaler` 使用 `stabilityai/stable-diffusion-x4-upscaler` 承担这个角色。

### `--deepfloyd_validation_stage3_model`

- **内容**：当 `--deepfloyd_validation_stage3_mode=sd-x4-upscaler` 时使用的模型仓库。
- **默认值**：`stabilityai/stable-diffusion-x4-upscaler`

### `--deepfloyd_validation_stage1_num_inference_steps`

- **内容**：可选的 stage I 验证步数覆盖。
- **默认值**：使用 `--validation_num_inference_steps`，stage I 最多 30 步。

### `--deepfloyd_validation_stage2_num_inference_steps`

- **内容**：可选的 stage II 验证步数覆盖。
- **默认值**：使用 `--validation_num_inference_steps`

### `--deepfloyd_validation_stage1_guidance`

- **内容**：可选的 stage I 验证 guidance 覆盖。
- **默认值**：使用 `--validation_guidance`

### `--deepfloyd_validation_stage2_guidance`

- **内容**：可选的 stage II 验证 guidance 覆盖。
- **默认值**：使用 `--validation_guidance`

### `--deepfloyd_validation_stage3_guidance`

- **内容**：可选的 SD x4 放大器 guidance 覆盖。
- **默认值**：使用 `--validation_guidance`

### `--deepfloyd_validation_stage3_noise_level`

- **内容**：传给 SD x4 放大器的噪声级别。
- **默认值**：`100`

### `--wan_validation_load_other_stage`

- **内容**：验证时加载 Wan 2.2 的相反阶段。
- **默认值**：`false`
- **原因**：Wan 2.2 以及 AnimeGen 等兼容的分阶段模型可以单独训练任一阶段。启用后会加载固定的配对阶段，使验证使用完整的双阶段管线，并在配置的边界处切换 denoiser。

### `--sdxl_validation_pipeline_mode`

- **选项**：`trained-stage`, `full-pipeline`
- **默认值**：`trained-stage`
- **内容**：选择 SDXL 验证只运行已训练阶段，还是运行拆分的 base/refiner 管线。
- **原因**：`full-pipeline` 会让 stage 1 以 latent 输出运行到 `1 - refiner_training_strength`，然后从同一 schedule 边界继续运行 stage 2。

### `--sdxl_validation_stage1_model`

- **内容**：full-pipeline 验证使用已训练 stage 2 模型进行 refine 时加载的固定 SDXL stage 1/base 模型。
- **默认值**：从所选 SDXL 版本推断，通常是 `stabilityai/stable-diffusion-xl-base-1.0`

### `--sdxl_validation_stage2_model`

- **内容**：full-pipeline 验证先运行已训练 stage 1 模型时加载的固定 SDXL stage 2/refiner 模型。
- **默认值**：从所选 SDXL 版本推断，通常是 `stabilityai/stable-diffusion-xl-refiner-1.0`

### `--pixart_validation_pipeline_mode`

- **选项**：`trained-stage`, `full-pipeline`
- **默认值**：`trained-stage`
- **内容**：选择 PixArt 验证只运行已训练阶段，还是运行 v0.7 拆分管线。
- **原因**：`full-pipeline` 会让 stage 1 以 latent 输出运行到 `1 - refiner_training_strength`，然后从同一 schedule 边界继续运行 stage 2。

### `--pixart_validation_stage1_model`

- **内容**：full-pipeline 验证使用已训练 stage 2 模型进行 refine 时加载的固定 PixArt stage 1 模型。
- **默认值**：`terminusresearch/pixart-900m-1024-ft-v0.7-stage1`

### `--pixart_validation_stage2_model`

- **内容**：full-pipeline 验证先运行已训练 stage 1 模型时加载的固定 PixArt stage 2 模型。
- **默认值**：`terminusresearch/pixart-900m-1024-ft-v0.7-stage2`

### `--validation_adapter_path`

- **内容**：在计划验证时临时加载单个 LoRA 适配器。
- **格式**：
  - Hugging Face 仓库：`org/repo` 或 `org/repo:weight_name.safetensors`（默认 `pytorch_lora_weights.safetensors`）。
  - 指向 safetensors 适配器的本地文件或目录路径。
- **说明**：
  - 与 `--validation_adapter_config` 互斥，同时提供会报错。
  - 适配器仅在验证运行期间挂载（基线训练权重不变）。

### `--validation_adapter_name`

- **内容**：对 `--validation_adapter_path` 加载的临时适配器指定可选标识。
- **原因**：控制日志/Web UI 中的标注方式，保证多个适配器顺序测试时名称可预测。

### `--validation_adapter_strength`

- **内容**：启用临时适配器时的强度倍率（默认 `1.0`）。
- **原因**：无需改变训练状态即可在验证中尝试更轻/更重的 LoRA 缩放；接受任意大于零的值。

### `--validation_adapter_mode`

- **选项**：`adapter_only`、`comparison`、`none`
- **内容**：
  - `adapter_only`：仅用临时适配器运行验证。
  - `comparison`：同时生成基础模型与启用适配器的样本，便于并排对比。
  - `none`：跳过适配器挂载（保留 CLI 参数但禁用功能）。

### `--validation_adapter_config`

- **内容**：描述多个验证适配器组合的 JSON 文件或内联 JSON。
- **格式**：可为数组，或包含 `runs` 数组的对象。每个条目可包含：
  - `label`: 在日志/UI 中显示的友好名称。
  - `path`: Hugging Face 仓库 ID 或本地路径（同 `--validation_adapter_path`）。
  - `adapter_name`: 每个适配器的可选标识。
  - `strength`: 可选标量覆盖。
  - `target_stage`: 此适配器的可选多阶段验证目标。支持的别名取决于模型；常见值包括 `one`、`two`、`stage1`、`stage2` 以及 Wan 的 `high`/`low`。
  - `adapters`/`paths`: 在同一次运行中加载多个适配器的对象/字符串数组。
- **说明**：
  - 提供该配置后，单适配器选项（`--validation_adapter_path`、`--validation_adapter_name`、`--validation_adapter_strength`、`--validation_adapter_mode`）在 UI 中会被忽略/禁用。
  - 每个 run 会逐个加载，并在下一个 run 开始前完全卸载。

### `--validation_preview`

- **内容**：在采样过程中向已配置的 `raw` Webhook 发送中间验证图像。
- **默认**：False
- **原因**：HDiT+ 发送经过引导的干净 RGB 估计图像。DeepFloyd IF 的阶段 I 和 II 发送当前的去噪中间图像。可选的阶段 III 超分辨率模型不发送预览。
- **说明**：
  - Cosmos2、Flux、SDXL 和 SD3 等潜空间模型使用已注册的 Tiny AutoEncoder。
  - 需要 webhook 配置以接收预览图像
  - 使用 `--validation_preview_steps` 控制预览频率

### `--validation_preview_steps`

- **内容**：验证预览解码与流式输出的间隔
- **默认**：1
- **原因**：控制验证采样中解码中间潜变量的频率。设为更高值（如 3）可减少 Tiny AutoEncoder 解码开销。
- **示例**：采样 20 步且间隔为 5 时，在第 1、5、10、15 和 20 步发送预览。

### `--evaluation_type`

- Clef-2 保留 `--evaluation_type=none`。设置 `--eval_dataset_id` 和评估间隔以按记录计算损失和准确率。评估不生成文本。
- 图像模型可使用 `clip` 衡量生成图像与提示词的一致性。建议使用多个提示词进行比较。
- Qwen4 选择 `text` 时会报告下一词元准确率、受监督词元数和困惑度（平均交叉熵的指数）。选择 `none` 时仅计算损失。每个受监督词元权重相同，跳过被屏蔽的提示词和填充。默认同时显示各数据集和汇总结果。启用 `--eval_dataset_pooling` 可仅显示汇总结果。
- **调度**：使用 `--eval_steps_interval` 进行步数调度，或 `--eval_epoch_interval` 进行 epoch 调度（如 `0.5` 表示每个 epoch 多次）。若两者都设定，训练器会记录警告并同时运行。

如需单独生成回复，请设置 `--validation_prompt` 和 `--validation_step_interval`。Qwen4 将提示词作为用户消息，最多生成 `--validation_num_inference_steps` 个新词元，回复保存在输出目录下的 `validation_text/` 中。未设置提示词或提示词库时，仅按计划评估损失。

启用 `--validation_preview` 可向 raw webhook 和 WebUI 流式发送回复。设置 `--validation_preview_steps=1` 可逐词元更新。在 SSE 频道 `callback:validation` 中，按 `data.stream_id` 对 `validation.text` 事件分组，依次拼接 `data.delta`。每个事件均含 `data.token_ids`。末次事件包含 `data.done=true`、完整的 `data.text` 以及 `data.finish_reason`（`stop` 或 `length`）。

### `--eval_loss_disable`

- **内容**：在验证期间禁用评估损失计算。
- **原因**：配置评估数据集后会自动计算损失；若启用 CLIP 评估，两者都会运行。此标志可在保留 CLIP 的同时关闭评估损失。

### `--validation_using_datasets`

- **内容**：使用训练数据集中的图像进行验证，而非纯文本到图像生成。
- **原因**：启用图像到图像（img2img）或图像到视频（i2v）验证模式，模型使用训练图像作为条件输入。适用于：
  - 测试需要输入图像的编辑/修复模型
  - 评估模型对图像结构的保留程度
  - 支持双重文本到图像和图像到图像工作流的模型（如 Flux2、LTXVideo2）
  - **I2V 视频模型**（HunyuanVideo、WAN、Kandinsky5Video）：使用图像数据集中的图像作为视频生成验证的首帧条件输入
- **注意**：
  - 需要模型注册 `IMG2IMG` 或 `IMG2VIDEO` 管线
  - 可与 `--eval_dataset_id` 结合从特定数据集获取图像
  - 对于 i2v 模型，这允许使用简单的图像数据集进行验证，而无需设置训练时使用的复杂条件数据集配对
  - Flux Kontext 不使用此标志进行验证；请保持其关闭，并使用 `--eval_dataset_id` 选择编辑数据集，Kontext 会自动加载其配对的参考数据集
  - 去噪强度由正常的验证时间步设置控制

### `--validation_input`

- **内容**：验证输入图像路径和提示词的 JSON 列表，例如 `[{"path": "/data/val/frame.png", "prompt": "缓慢向前推进的镜头"}]`。
- **原因**：无需创建验证数据集即可进行图像条件验证。
- **注意**：
  - 每个条目必须包含 `path` 和 `prompt`；可选的 `shortname` 或 `name` 用于控制输出标签。
  - 准备验证提示词时，图像路径必须在本地存在。
  - 设置后，这些条目会作为验证输入图像使用，而不是从数据集中发现验证样本。

### `--eval_dataset_id`

即使关闭评估，Qwen4 也会将这些文本数据集排除在训练之外。可重复使用该参数或在 JSON 中提供数组。至少保留一个启用的文本训练集。评估按顺序读取每个数据集的前 `--num_eval_images` 条记录（默认 4 条），不打乱、不重复。

- **内容**：用于评估/验证图像来源的特定数据集 ID。
- **原因**：使用 `--validation_using_datasets` 或基于条件的验证时，控制哪个数据集提供输入图像：
  - 无此选项时，从所有训练数据集随机选择图像
  - 有此选项时，仅使用指定数据集进行验证输入
- **注意**：
  - 数据集 ID 必须与数据加载器配置中的已配置数据集匹配
  - 适用于使用专用评估数据集保持评估一致性
  - 对于条件模型，数据集的条件数据（如有）也会被使用
  - 对于 Flux Kontext，这是选择验证数据集的正确方式；不要启用 `--validation_using_datasets`

---

## 理解条件化和验证模式

SimpleTuner 为使用条件输入（参考图像、控制信号等）的模型支持三种主要范式：

### 1. 需要条件化的模型

部分模型没有条件输入无法运行：

- **Flux Kontext**：编辑式训练始终需要参考图像
- **ControlNet 训练**：需要控制信号图像

对于这些模型，条件数据集是强制性的。WebUI 将条件选项显示为必需，没有它们训练将失败。
Flux Kontext 的验证也始终走这条基于条件的路径。使用 `--eval_dataset_id` 选择用于验证的编辑数据集，并保持 `--validation_using_datasets` 为关闭状态。

### 2. 支持可选条件化的模型

部分模型可在文本到图像和图像到图像两种模式下运行：

- **Flux2**：支持可选参考图像的双重 T2I/I2I 训练
- **LTXVideo2**：支持可选首帧条件的 T2V 和 I2V（图像到视频）
- **LongCat-Video**：支持可选帧条件
- **HunyuanVideo i2v**：支持首帧条件的 I2V（型号：`i2v-480p`、`i2v-720p` 等）
- **WAN i2v**：支持首帧条件的 I2V
- **Kandinsky5Video i2v**：支持首帧条件的 I2V

对于这些模型，你可以添加条件数据集但不是必需的。WebUI 将条件选项显示为可选。

**I2V 验证快捷方式**：对于 i2v 视频模型，你可以使用 `--validation_using_datasets` 配合图像数据集（通过 `--eval_dataset_id` 指定）直接获取验证条件图像，而无需设置训练时使用的完整条件数据集配对。

### 3. 验证模式

| 模式 | 标志 | 行为 |
|------|------|------|
| **文本到图像/视频** | （默认） | 仅从文本提示生成 |
| **基于数据集（img2img）** | `--validation_using_datasets` | 对数据集中的图像部分去噪 |
| **基于数据集（i2v）** | `--validation_using_datasets` | 对于 i2v 视频模型，使用图像作为首帧条件 |
| **基于条件** | （配置条件时自动） | 验证时使用条件输入 |

**组合模式**：当模型支持条件化且 `--validation_using_datasets` 已启用时：
- 验证系统从数据集获取图像
- 如果这些数据集有条件数据，会自动使用
- 使用 `--eval_dataset_id` 控制哪个数据集提供输入

**I2V 模型与 `--validation_using_datasets`**：对于 i2v 视频模型（HunyuanVideo、WAN、Kandinsky5Video），启用此标志允许你使用简单的图像数据集进行验证。图像作为首帧条件输入用于生成验证视频，无需复杂的条件数据集配对设置。

**Flux Kontext 与 `--validation_using_datasets`**：不要启用此标志。Kontext 是纯编辑模型，验证会通过其常规的成对图像 + 条件数据集路径运行。请改用 `--eval_dataset_id` 选择编辑数据集。

### 条件数据类型

不同模型期望不同的条件数据：

| 类型 | 模型 | 数据集设置 |
|------|------|-----------|
| `conditioning` | ControlNet, Control | 数据集配置中 `type: conditioning` |
| `image` | Flux Kontext | `type: image`（标准图像数据集） |
| `latents` | Flux, Flux2 | 条件自动 VAE 编码 |

---

### `--caption_strategy`

- **内容**：派生图像字幕的策略。**选项**：`textfile`, `filename`, `parquet`, `instanceprompt`
- **原因**：决定训练图像的字幕生成方式。
  - `textfile` 使用与图像同名的 `.txt` 文件内容
  - `filename` 对文件名做清理后作为字幕
  - `parquet` 需要数据集中存在 parquet 文件，默认使用 `caption` 列，除非指定 `parquet_caption_column`。如未提供 `parquet_fallback_caption_column`，所有字幕都必须存在。
  - `instanceprompt` 使用数据集配置中的 `instance_prompt` 作为所有图像的提示词。

### `--conditioning_multidataset_sampling` {#--conditioning_multidataset_sampling}

- **内容**：多条件数据集的采样方式。**选项**：`combined`, `random`
- **原因**：当训练使用多个条件数据集（如多参考图或控制信号）时，决定如何使用它们：
  - `combined` 将条件输入拼接在一起，训练时同时展示。适用于多图合成任务。
  - `random` 每个样本随机选择一个条件数据集，在训练中切换条件。
- **说明**：使用 `combined` 时不能在条件数据集中定义单独的 `captions`，会使用源数据集的字幕。
- **另见**：[DATALOADER.md](DATALOADER.md#conditioning_data) 获取多条件数据集配置说明。

### `--flux3_prompt_upsample` {#--flux3_prompt_upsample}

**默认值:** `false`

此选项默认关闭。启用后，SimpleTuner 会下载独立的 Qwen3.5-9B 模型（权重约 19 GB），在缓存文本嵌入之前扩写正向提示词。编辑任务会使用配对参考图。负向提示词、dropout 空描述和原始描述文件均保持不变。

请预留额外系统内存和预处理时间。扩写模型与文本编码器轮流使用 GPU，生成的嵌入会在训练中复用。SimpleTuner 将扩写嵌入与原始嵌入分别保存，再次选择相同参考图时可复用缓存结果。

<a id="-moss_image_auto_json"></a>

### `--moss_image_auto_json` {#--moss_image_auto_json}

使用 MOSS-Image 原生 `summary`/`items` JSON 布局格式编码正向描述。默认值：**false**。普通描述会封装为 JSON，不会凭空添加物体位置；现有布局会被验证并序列化。空提示词和负向提示词保持不变。

<a id="-moss_image_prompt_upsample"></a>

### `--moss_image_prompt_upsample` {#--moss_image_prompt_upsample}

在缓存文本嵌入前，使用视觉语言模型将正向描述扩写为详细的原生 JSON 布局。默认值：**false**。根据训练图像生成描述和边界框，并使用实际分桶尺寸。验证提示词也会扩写，同时启用原生 JSON 转换。

<a id="-moss_image_prompt_upsampler_model_id"></a>

### `--moss_image_prompt_upsampler_model_id` {#--moss_image_prompt_upsampler_model_id}

描述模型的仓库或本地路径。默认值：**Qwen/Qwen3.5-27B**。与 `moss_image_prompt_upsample` 配合使用。默认模型需要 80 GB GPU 和额外系统内存，与文本编码器轮流使用 GPU。更换模型或启用 JSON 后会使用独立的嵌入缓存。

<a id="-moss_image_validation_shift"></a>

### `--moss_image_validation_shift` {#--moss_image_validation_shift}

MOSS-Image 验证时的推理流偏移，默认 **5.0**。偏移仅应用一次，基础网格从噪声均匀下降到零；偏移为 1 的四步网格为 `[1, 0.75, 0.5, 0.25, 0]`，与 AnyFlow 训练轨迹一致。训练使用未偏移的 1,000 点网格，以及[技术报告附录 A.2](https://github.com/OpenMOSS/MOSS-Image/blob/main/paper/MOSS_Image_Technical_Report.pdf)中的截断、重新缩放 logit-normal 分布和 1% 均匀混合。`flow_sigmoid_scale` 乘以原生标准差 0.95；设为零时使用点质量分布加均匀混合。仍可显式选择均匀、beta、三次密度或自定义时间步方案。

<a id="-moss_image_uncond_skip_layers"></a>

### `--moss_image_uncond_skip_layers` {#--moss_image_uncond_skip_layers}

在 MOSS-Image 负向 CFG 分支跳过的 Transformer 层 JSON 列表，层号从零开始，范围为 0 至 41。默认值：**[22]**，遵循项目采样配方。设为 `[]` 使用标准 CFG。正向分支通过 `validation_guidance_skip_layers` 和 `validation_guidance_skip_scale` 单独配置。

<a id="-krea2_reference_latents"></a>

### `--krea2_reference_latents` {#--krea2_reference_latents}

- **内容**：启用 Krea 2 reference dataset 训练。
- **原因**：启用后，Krea 2 在缓存 Qwen3VL prompt embeddings 时使用配对的条件图像，并在训练时把该条件图像的 clean VAE latents 追加到 transformer token 序列中。
- **数据集设置**：主 image dataset 的 `conditioning_data` 应指向配对的 conditioning dataset。目标图像和参考图像的文件名必须匹配。
- **范围**：这是 Krea 2 的模型侧选项。它不会生成 conditioning datasets；请使用常规 dataloader reference-dataset 设置。

### LTX-2 验证选项

#### `--ltx2_validation_pipeline_mode` {#-ltx2_validation_pipeline_mode}

选择 LTX-2 validation 只运行 trained model（`trained-stage`），还是运行两阶段 spatial upscaler validation pipeline（`spatial-upscale`）。

- **spatial-upscale 的行为**：Stage 1 以请求的验证分辨率一半生成 video latents，spatial upsampler 将 latents 放大 2 倍，stage 2 使用 LTX-2 stage-2 sigma schedule 在请求分辨率重新去噪。
- **限制**：Spatial-upscale validation 只用于 video；`--validation_audio_only` 会保持常规单阶段 validation 路径。

#### `--ltx2_validation_spatial_upsampler_model` {#-ltx2_validation_spatial_upsampler_model}

LTX-2 spatial latent upsampler 的 Hugging Face repo、本地目录或本地 `.safetensors` 文件。默认 `Lightricks/LTX-2.3`。

#### `--ltx2_validation_spatial_upsampler_filename` {#-ltx2_validation_spatial_upsampler_filename}

当 model 选项指向 repo 或目录时使用的 upsampler 文件名。默认 `ltx-2.3-spatial-upscaler-x2-1.1.safetensors`。

#### `--ltx2_validation_audio_guidance` {#-ltx2_validation_audio_guidance}

验证时用于 LTX-2 音频 latents 的可选独立 CFG guidance scale。未设置时复用 `--validation_guidance`；需要 Comfy 风格 dual CFG 的视频/音频独立 scale 时设置它。

<a id="ltx-2-intrinsic-and-reference-conditioning"></a>

### LTX-2 条件选项

这些是 LTX-2 训练的可选高级设置。可以在 JSON/TOML 配置中使用下面的名称，也可以使用对应的 CLI flag，例如 `--ltx2_first_frame_conditioning_probability`。

- **目标 token 内在条件**：选中的目标视频 token 会从 clean latent 复制，token timestep 设为 `0`，并从 video loss 中排除。
  - `ltx2_intrinsic_conditioning`：条件对象的 JSON 数组，例如 `[{"type":"first_frame","probability":1.0}]`。支持的 `type` 值为 `first_frame`、`prefix`、`suffix`、`spatial_crop`、`mask`。
  - 简写键：`ltx2_first_frame_conditioning_probability`、`ltx2_prefix_conditioning_probability`、`ltx2_prefix_conditioning_frames`、`ltx2_suffix_conditioning_probability`、`ltx2_suffix_conditioning_frames`、`ltx2_mask_conditioning_probability`。
  - 对于 `mask`，值 `1` 表示 clean conditioning/no loss；值 `0` 表示正常 noisy training。
- **IC-LoRA 参考缩放**：`ltx2_reference_spatial_scale_factor` 和 `ltx2_reference_temporal_scale_factor` 调整参考 token 坐标。未设置时会从 reference/target latent 尺寸推断空间缩放。
- **IC-LoRA 验证参考**：`validation_ltx2_video_conditioning` 是用于验证的本地 reference video JSON 列表，例如 `[{"path":"data/reference.mp4","strength":1.0}]`。
- **范围**：这些设置只控制模型侧的 LTX-2 条件行为。Dataset pairing、mask files、reference datasets、WebUI controls、dataset templates 需要单独配置。

---

## 🎛 训练参数

### `--num_train_epochs`

- **内容**：训练轮数（全图像被看到的次数）。设为 0 时由 `--max_train_steps` 优先。
- **原因**：决定图像重复次数，影响训练时长。更多 epoch 更易过拟合，但可能需要以学习目标概念。合理范围通常为 5–50。

### `--max_train_steps`

- **内容**：训练步数上限。设为 0 时由 `--num_train_epochs` 优先。
- **原因**：用于缩短训练时长。

### `--strict_epoch_limit`

- **内容**：当 epoch 计数达到 `--num_train_epochs` 时停止训练，即使尚未达到 `--max_train_steps`。
- **原因**：对于显式设置 `--max_train_steps`、并希望继续经过额外 epoch 直到达到步数上限的训练，请关闭此选项。`--max_train_steps=0` 的训练始终按 epoch 驱动，并使用严格 epoch 上限。

### `--learning_rate`

- **内容**：潜在 warmup 后的初始学习率。
- **原因**：学习率类似于梯度更新的“步长”。太高会越过解，太低则无法到达理想解。`full` 调优的最小值可能低至 `1e-7`，最大约 `1e-6`；`lora` 调优最小 `1e-5`，最大可到 `1e-3`。高学习率时建议配合 EMA 与 warmup（见 `--use_ema`、`--lr_warmup_steps`、`--lr_scheduler`）。

### `--lr_scheduler`

- **内容**：随时间调整学习率的方式。
- **选项**：constant, constant_with_warmup, cosine, cosine_with_restarts, **polynomial**（推荐）, linear
- **原因**：模型受益于持续的学习率调整以探索损失景观。默认使用 cosine，可在两个极值间平滑过渡。恒定学习率易过高导致发散或过低导致陷入局部最小。polynomial 与 warmup 配合最佳，会逐渐接近 `learning_rate`，随后减速并在末尾接近 `--lr_end`。

### `--optimizer`

- **内容**：训练使用的优化器。
- **选项**：adamw_bf16, ao-adamw8bit, ao-adamw4bit, ao-adamfp8, ao-adamwfp8, adamw_schedulefree, adamw_schedulefree+aggressive, adamw_schedulefree+no_kahan, optimi-stableadamw, optimi-adamw, optimi-lion, optimi-radam, optimi-ranger, optimi-adan, optimi-adam, optimi-sgd, soap, bnb-adagrad, bnb-adagrad8bit, bnb-adam, bnb-adam8bit, bnb-adamw, bnb-adamw8bit, bnb-adamw-paged, bnb-adamw8bit-paged, bnb-lion, bnb-lion8bit, bnb-lion-paged, bnb-lion8bit-paged, bnb-ademamix, bnb-ademamix8bit, bnb-ademamix-paged, bnb-ademamix8bit-paged, prodigy

> 注记：部分优化器在非 NVIDIA 硬件上可能不可用。

对于 已设置 µP 基础形状的 BF16 模型，使用 `--optimizer=adamw_bf16 --optimizer_config=mup=true` 可按宽度缩放更新，并使用随机舍入和补偿求和。 要使用带 µP 缩放的 PyTorch AdamW，请选择 `--optimizer=mup-adamw`。

设置 `mup=true` 后，`adamw_bf16` 会在支持原生 BF16 且装有 Triton 的 NVIDIA GPU 上自动融合符合条件的更新。参数、梯度和优化器状态必须是同一 GPU 上连续的 BF16 张量。其余更新使用常规实现。未启用 µP 时，融合默认关闭。

使用 `--optimizer_config=mup=true,fused=false` 可关闭融合。无论是否启用 µP，设置 `fused=true` 都会要求对每个有梯度的参数进行融合。从优化器检查点恢复时可以更改此设置。

如果所有进程都未使用某个专家，`--set_grads_to_none` 还会跳过该专家的矩估计、权重衰减和步数更新。这会改变训练行为，与是否启用融合无关。

### `--optimizer_config`

- **内容**：调整优化器设置。
- **原因**：优化器设置众多，无法为每个提供单独 CLI 参数。可用逗号分隔的键值覆盖默认设置。
- **示例**：为 **prodigy** 设置 `d_coef`：`--optimizer_config=d_coef=0.1`

> 注记：优化器 betas 使用专用参数 `--optimizer_beta1` 与 `--optimizer_beta2` 覆盖。

### `--train_batch_size`

- **内容**：训练数据加载器的全局默认批大小。主要数据集可以用自己的 `train_batch_size` 覆盖采样器微批大小；没有覆盖值的数据集使用此值。
- **原因**：影响内存消耗、收敛质量与训练速度。批越大结果通常越好，但过大可能导致过拟合或训练不稳定，并延长训练时间。需要实验，通常希望在不降低训练速度的前提下尽量用满显存。
- **静态配置**：训练器级学习率缩放，以及其他必须使用单个固定批大小的配置或报告，即使数据集覆盖了微批大小，也仍使用此全局值。
- **梯度累积**：当选中的数据集具有不同的解析后微批大小时，一次优化器更新的全局样本总数，是所有累积微步和所有数据并行 rank 上实际本地微批大小之和。被选中且没有覆盖值的数据集在对应 rank 上使用此全局默认值。常用的全局/有效批大小公式仍是配置参考值，而不是每次更新的准确样本数。梯度检查点不改变这一计算方式。

### `--gradient_accumulation_steps`

- **内容**：在执行反向/更新前累积的更新步数，相当于将工作分摊到多个批次以节省内存，但增加训练耗时。
- **原因**：适用于更大的模型或数据集。

> 注记：使用梯度累积时，不要为任何优化器启用 fused backward pass。

### `--allow_dataset_oversubscription` {#--allow_dataset_oversubscription}

- **内容**：当某个纵横比桶小于该数据集的 bucket 大小要求时，自动调整 `repeats`。
- **原因**：避免多 GPU 配置下因数据集不足而训练失败。
- **工作方式**：
  - 计算每个数据集的 bucket 大小要求：`解析后的数据集 train_batch_size × num_gpus × gradient_accumulation_steps`
  - 若某些纵横比桶样本数少于该数据集的 bucket 大小要求，则自动增加 `repeats`
  - 仅在数据集配置未显式设置 `repeats` 时生效
  - 记录警告说明调整原因与结果
- **适用场景**：
  - 小数据集（< 100 张）+ 多 GPU
  - 试验不同 batch 大小而无需重配数据集
  - 在收集完整数据集前做原型验证
- **示例**：25 张图像、8 GPU、`train_batch_size=4` 时，该数据集的 bucket 大小要求为 32。该标志会自动设定 `repeats=1`，提供 50 样本（25 × 2）。
- **说明**：不会覆盖 dataloader 配置中手动设置的 `repeats`。与 `--disable_bucket_pruning` 类似，此标志在不产生意外行为的前提下提供便利。

更多关于多 GPU 数据集规模的细节见 [DATALOADER.md](DATALOADER.md#automatic-dataset-oversubscription)。

---

## 🛠 高级优化

### `--use_ema`

- **内容**：在训练期间维护权重的指数移动平均，相当于定期将模型“回合并”到自身。
- **原因**：可提升训练稳定性，但会增加系统资源开销，并略微增加训练时间。

### `--ema_device`

- **选项**：`cpu`, `accelerator`；默认：`cpu`
- **内容**：选择 EMA 权重在更新间存放的位置。
- **原因**：放在加速器上更新最快但占用显存；放在 CPU 上可降低显存压力，但除非设置 `--ema_cpu_only`，否则会产生权重传输。

### `--ema_cpu_only`

- **内容**：当 `--ema_device=cpu` 时，阻止 EMA 权重在更新时搬回加速器。
- **原因**：节省大规模 EMA 的主机-设备传输时间与显存占用。若 `--ema_device=accelerator` 则无效，因为权重已在加速器上。

### `--ema_foreach_disable`

### `--ema_foreach_disable`

- **内容**：禁用 EMA 更新中对 `torch._foreach_*` 内核的使用。
- **原因**：某些后端或硬件组合在 foreach 操作上有问题。禁用后回退到标量实现，更新会略慢。

### `--ema_update_interval`

- **内容**：降低 EMA 影子参数的更新频率。
- **原因**：对许多工作流而言每步更新并不必要。例如 `--ema_update_interval=100` 仅每 100 个优化步更新一次 EMA，可减少 `--ema_device=cpu` 或 `--ema_cpu_only` 时的开销。

### `--ema_decay`

- **内容**：控制 EMA 更新时的平滑系数。
- **原因**：较高值（例如 `0.999`）响应更慢但更稳定；较低值（例如 `0.99`）更快适应新信号。

### `--ema_warmup_steps`

- **内容**：在配置的 optimizer step 之前把当前权重复制到 EMA，然后直接切换到 `--ema_decay`。
- **原因**：匹配那些推迟 EMA smoothing、但不希望 EMA 停留在初始化权重上的训练配方。默认值 `0` 保留 SimpleTuner 现有的 EMA ramp。

### `--snr_gamma`

- **内容**：使用 min-SNR 加权损失因子。
- **原因**：Minimum SNR gamma 按时间步位置调整损失权重。噪声较大的时间步贡献降低，噪声较小的时间步贡献提高。原论文推荐值为 **5**，但可用 **1** 到 **20**。通常 **20** 被视为上限，超过 20 数学上变化不大。**1** 为最强权重。

### `--use_soft_min_snr`

- **内容**：使用更渐进的损失权重进行训练。
- **原因**：像素扩散模型若不使用特定损失权重会退化。对 DeepFloyd 而言，soft-min-snr-gamma 基本必需。潜在扩散模型可能也有效，但小规模实验中可能产生模糊结果。

### `--flow_cubic_schedule_weights`

- **内容**：根据 0 到 1 之间等距点上的非负权重定义密度，并从中采样流匹配时间步。可使用 JSON 数组或逗号分隔值。零个或一个权重表示均匀分布，两个权重表示线性密度，三个及以上使用单调三次 Hermite 插值。
- **原因**：无需把调度离散为固定时间步，即可将训练集中在指定噪声区域。模型原生时间步约定和已配置的 flow schedule shift 仍然生效。
- **冲突**：不能与 `--flow_use_uniform_schedule`、`--flow_use_beta_schedule`、`--flux_fast_schedule` 或 `--flow_custom_timesteps` 同时使用。
- **示例**：`"flow_cubic_schedule_weights": [0.1, 1.0, 0.3, 2.0]`

### `--diff2flow_enabled`

- **内容**：为 epsilon 或 v-prediction 模型启用 Diffusion-to-Flow 桥接。
- **原因**：允许以标准扩散目标训练的模型在不改变架构的情况下使用流匹配目标（noise - latents）。
- **说明**：实验性功能。

### `--diff2flow_loss`

- **内容**：使用 Flow Matching 损失替代原生预测损失进行训练。
- **原因**：与 `--diff2flow_enabled` 一起启用时，将损失计算于 flow 目标（noise - latents），而非模型原生目标（epsilon 或 velocity）。
- **说明**：需要 `--diff2flow_enabled`。

### `--mixflow_enabled`

- **内容**：为 Flow Matching 模型启用 MixFlow 减速插值后训练。
- **原因**：在不改变模型架构的情况下调整时间步采样和插值速度。
- **说明**：不能与其他时间步调度同时使用。参见 [MixFlow 指南](experimental/MIXFLOW.zh.md)。

### `--mixflow_gamma`

- **内容**：控制 MixFlow 减速插值范围。
- **范围**：`0.0` 到 `1.0`；默认值：`0.8`。
- **说明**：`0.0` 保留标准插值，但仍使用 MixFlow 时间步采样。

### `--scheduled_sampling_max_step_offset`

- **内容**：训练中“rollout”的最大步数。
- **原因**：启用计划采样（Rollout），让模型在训练过程中生成自身输入数步，帮助纠正错误并减少暴露偏差。
- **默认**：0（禁用）。设置为正整数（如 5 或 10）启用。

### `--scheduled_sampling_step_stride`

正整数，默认为 `1`。指定每步 rollout 跨越的训练刻度数，与验证设置无关。流匹配有 1000 个刻度时，步幅为 32、最大偏移为 1，只需一次前向传播即可将噪声比例从 0.512 降到 0.480。离散扩散使用调度器索引。若起点超过噪声上限，则缩短第一步。

### `--scheduled_sampling_strategy`

- **内容**：选择 rollout 偏移的策略。
- **选项**：`uniform`, `biased_early`, `biased_late`。
- **默认**：`uniform`。
- **原因**：控制 rollout 长度分布。`uniform` 均匀采样；`biased_early` 偏短；`biased_late` 偏长。

### `--scheduled_sampling_probability`

- **内容**：对某个样本应用非零 rollout 偏移的概率。
- **默认**：0.0。
- **原因**：控制计划采样的应用频率。0.0 即使 `max_step_offset` > 0 也会禁用；1.0 表示每个样本都应用。

### `--scheduled_sampling_prob_start`

- **内容**：概率爬坡起始值。
- **默认**：0.0。

### `--scheduled_sampling_prob_end`

- **内容**：概率爬坡终止值。
- **默认**：0.5。

### `--scheduled_sampling_ramp_steps`

- **内容**：从 `prob_start` 过渡到 `prob_end` 的步数。
- **默认**：0（无爬坡）。

### `--scheduled_sampling_start_step`

- **内容**：开始计划采样爬坡的全局步数。
- **默认**：0.0。

### `--scheduled_sampling_ramp_shape`

- **内容**：概率爬坡形状。
- **选项**：`linear`, `cosine`。
- **默认**：`linear`。

### `--scheduled_sampling_sampler`

DDPM 使用所选求解器。流匹配和 EDM 在噪声比例空间中使用欧拉法。
- **选项**：`unipc`, `euler`, `dpm`。
- **默认**：`unipc`。

### `--scheduled_sampling_order`

- **内容**：rollout 使用的求解器阶数。
- **默认**：2。

### `--scheduled_sampling_reflexflow`

ReflexFlow 仅用于执行了 rollout 的样本。流匹配默认启用。预测 epsilon、v 或干净样本时，设置 `scheduled_sampling_reflexflow=true` 即可启用。

SimpleTuner 将预测转换为朝向噪声的速度来对齐方向。对 rollout 状态的原生损失，权重为 1 加上 alpha 乘以归一化的速度差绝对值，再将结果平方。参考预测不参与反向传播。这种 [ReflexFlow](https://arxiv.org/abs/2512.04904) 变体只需一次带梯度的前向传播。
- **默认**：当 `--scheduled_sampling_max_step_offset` > 0 时，对 flow-matching 模型自动启用；可用 `--scheduled_sampling_reflexflow=false` 覆盖。

### `--scheduled_sampling_reflexflow_alpha`

- **内容**：来自暴露偏差的频率补偿权重缩放系数。
- **默认**：1.0。
- **原因**：值越大，rollout 中暴露偏差更大的区域权重越高。

### `--scheduled_sampling_reflexflow_beta1`

- **内容**：ReflexFlow 抗漂移（方向）正则项的权重。
- **默认**：10.0。
- **原因**：控制 flow-matching 模型在计划采样中预测方向与目标干净样本对齐的强度。

### `--scheduled_sampling_reflexflow_beta2`

- **内容**：ReflexFlow 频率补偿（损失重加权）项的权重。
- **默认**：1.0。
- **原因**：缩放重加权后的 flow-matching 损失，对应 ReflexFlow 论文中的 β₂。

---

## 🎯 iREPA（改进的表示对齐）

iREPA 使用卷积投影器和逐帧空间归一化，在表示对齐中保留空间结构。它改进 Transformer 的 CREPA 和 UNet 的 U-REPA。参见 [iREPA 指南](experimental/IREPA.zh.md)。

### `--irepa_enabled`

- **类型**：布尔标志
- **默认值**：`false`
- **作用**：使用 iREPA 空间操作升级已启用的 CREPA 或 U-REPA 路径。
- **说明**：Transformer 还需启用 `crepa_enabled`，UNet 还需启用 `urepa_enabled`。
- **训练模式**：完整模型或标准 PEFT LoRA。LyCORIS 无法保存辅助投影器，因此不受支持。

### `--irepa_spatial_norm_alpha`

- **类型**：浮点数
- **默认值**：`0.6`
- **作用**：在除以空间标准差之前，缩放教师特征的均值减法。
- **说明**：`0.6` 是 latent-diffusion 参考设置；`1.0` 会完全中心化每个通道。

### `--irepa_projector_kernel_size`

- **类型**：整数（`1`、`3`、`5` 或 `7`）
- **默认值**：`3`
- **作用**：设置对齐投影器的空间卷积核。

---

## 🎯 CREPA（Cross-frame Representation Alignment）

CREPA 是一种用于视频扩散模型微调的正则化技术，通过将隐藏状态与相邻帧的预训练视觉特征对齐来提升时间一致性。基于论文 ["Cross-Frame Representation Alignment for Fine-Tuning Video Diffusion Models"](https://arxiv.org/abs/2506.09229)。

### `--crepa_enabled`

- **内容**：训练时启用 CREPA 正则化。
- **原因**：通过将 DiT 隐藏状态与相邻帧的 DINOv2 特征对齐，提高视频帧之间的语义一致性。
- **默认**：`false`
- **注意**：仅适用于 Transformer 扩散模型（DiT 风格）。UNet 模型（SDXL、SD1.5、Kolors）请使用 U-REPA。

### `--crepa_block_index`

- **内容**：用于对齐的 Transformer 块隐藏状态索引。
- **原因**：论文建议 CogVideoX 使用块 8，Hunyuan Video 使用块 10。较早的块往往效果更好，因为它们充当 DiT 的“编码器”部分。
- **必需**：启用 CREPA 时必需。

### `--crepa_lambda`

- **内容**：CREPA 对齐损失相对于主训练损失的权重。
- **原因**：控制对齐正则对训练的影响强度。论文对 CogVideoX 使用 0.5，对 Hunyuan Video 使用 1.0。
- **默认**：`0.5`

<a id="-crepa_cumulative_neighbors"></a>

### `--crepa_adjacent_distance`

- **内容**：邻帧对齐距离 `d`。
- **原因**：按论文公式 6，$K = \{f-d, f+d\}$ 定义要对齐的邻帧。`d=1` 时，每帧与其相邻帧对齐。
- **默认**：`1`

### `--crepa_adjacent_tau`

- **内容**：指数距离权重的温度系数。
- **原因**：通过 $e^{-|k-f|/\tau}$ 控制对齐权重随帧距的衰减速度。值越小越强调近邻帧。
- **默认**：`1.0`

### `--crepa_normalize_neighbour_sum`

- **内容**：按帧权重和对邻帧加权和进行归一化。
- **原因**：使 `crepa_alignment_score` 保持在 [-1, 1] 并让损失尺度更直观。这是对论文公式 (6) 的实验性偏离。
- **默认**：`false`

### `--crepa_normalize_by_frames`

- **内容**：按帧数对对齐损失归一化。
- **原因**：保证不同视频长度下损失尺度一致。禁用时更长视频会获得更强对齐信号。
- **默认**：`true`

### `--crepa_spatial_align`

- **内容**：当 DiT 与编码器 token 数不同，使用空间插值对齐。
- **原因**：DiT 隐藏状态与 DINOv2 特征可能具有不同空间分辨率。启用后使用双线性插值对齐，禁用则回退到全局池化。
- **默认**：`true`

<a id="-crepa_model"></a>

### `--crepa_encoder` {#-crepa_encoder}

- **内容**：用于特征提取的预训练编码器。
- **原因**：论文使用 DINOv2-g（ViT-Giant）。更小的 DINO 变体占用更少内存，而 Qwen-VL 教师可提供更强的语义视觉特征。
- **默认**：`dinov2_vitg14`
- **选项**：`dinov2_vitg14`, `dinov2_vitb14`, `dinov2_vits14`, `qwen3-vl-4b`, `qwen2.5-vl-7b`，或 Hugging Face Qwen-VL 模型 ID。

### `--crepa_drop_vae_encoder` {#-crepa_drop_vae_encoder}

如果 CREPA 只需解码潜变量，可释放 VAE 编码器以节省内存。仅在所需潜变量全部可用且训练无需编码像素时启用。默认值为 `false`。

### `--crepa_use_tae` {#-crepa_use_tae}

在 Wan 等受支持的模型系列上用 Tiny AutoEncoder 解码帧。它可降低内存开销，可能提升速度，但重建质量会下降。默认值为 `false`。

### `--crepa_encoder_frames_batch_size`

- **内容**：外部特征编码器并行处理的帧数。0 或负数表示整批全部帧同时处理；若不能整除，剩余会作为更小批次处理。
- **原因**：外部视觉编码器可通过切片批处理帧来减少显存占用（速度降低）。
- **默认**：`-1`

### `--crepa_use_backbone_features`

- **内容**：跳过外部编码器，在扩散模型内部将学生块与教师块对齐。
- **原因**：当主干已经包含更强语义层可监督时，可避免加载 DINOv2。
- **默认**：`false`

### `--crepa_feature_source`

- **内容**：选择 CREPA 的教师信号来源。
- **原因**：`encoder` 用于经典外部编码器路径，`backbone` 用于内部块到块对齐，`self_flow` 用于 Self-Flow 的更干净 EMA 教师视图。
- **选项**：`encoder`, `backbone`, `self_flow`
- **默认**：`encoder`

### `--crepa_self_flow`

- **内容**：启用 Self-Flow 模式的旧布尔别名。
- **原因**：为了兼容旧配置而保留，但新配置更推荐使用 `crepa_feature_source=self_flow`。
- **默认**：`false`
- **注意**：它与 `crepa_use_backbone_features` 冲突，也会与指向其他模式的 `crepa_feature_source` 冲突。

### `--crepa_self_flow_mask_ratio`

- **内容**：在 Self-Flow 中接收替代 timestep 的 token 比例。
- **原因**：控制更干净 token 与更高噪声 token 之间的信息不对称程度。较高数值会增强自监督信号，但也可能让训练不稳定。
- **默认**：`0.1`
- **范围**：`0.0` 到 `0.5`

### `--crepa_teacher_block_index`

- **内容**：使用主干特征或 Self-Flow 时的教师块索引。
- **原因**：无需外部编码器即可让早期学生块对齐到更深教师块。Self-Flow 明确要求它，以便 EMA 教师读取更深的语义层。
- **默认**：在 backbone 模式下未提供时使用 `crepa_block_index`；在 Self-Flow 模式下为必填。

### `--crepa_encoder_image_size`

- **内容**：编码器输入分辨率。
- **原因**：DINOv2 在训练分辨率上效果最好。巨型模型使用 518x518。
- **默认**：`518`

### `--crepa_sigma_scaling`

对于提供训练 sigma 的 Transformer，按噪声强度调整 CREPA 或 iREPA 的权重（0 表示干净样本，1 表示纯噪声）。默认关闭。先对每个样本加权，再求平均。预热、衰减和截止规则仍然生效。使用默认参数时，如果调度权重为 `0.05`，则 sigma 为 `0.6`、`0.7` 和 `0.8` 时的权重分别为 `0.005`、`0.0275` 和 `0.05`。

### `--crepa_sigma_min`

sigma 小于或等于此值时使用最低比例。默认值为 `0.6`。上下限均须在 [0, 1] 内，且下限须小于上限。

### `--crepa_sigma_max`

权重在两个阈值之间线性增加。sigma 达到或超过此值时使用完整调度权重。默认值为 `0.8`。

### `--crepa_sigma_floor`

干净样本保留的调度权重比例，取值为 0 到 1，默认为 `0.1`。设置为 `0` 可使这些样本不产生对齐梯度。

### `--crepa_scheduler`

- **内容**：训练过程中 CREPA 系数的衰减调度方式。
- **原因**：允许在训练进行时逐渐降低 CREPA 正则化强度，防止对深层编码器特征过拟合。
- **选项**：`constant`、`linear`、`cosine`、`polynomial`
- **默认**：`constant`

### `--crepa_warmup_steps`

- **内容**：将 CREPA 权重从 0 线性升至 `crepa_lambda` 的步数。
- **原因**：渐进预热有助于在 CREPA 正则化生效前稳定早期训练。
- **默认**：`0`

### `--crepa_decay_steps`

- **内容**：衰减总步数（预热后）。设为 0 则在整个训练过程中衰减。
- **原因**：灵活控制衰减的时间跨度。
- **默认**：`0`（使用 `max_train_steps`）

### `--crepa_lambda_end`

- **内容**：衰减完成后的最终 CREPA 权重。
- **原因**：设为 0 可在训练末期有效禁用 CREPA，适用于 text2video 等可能产生伪影的场景。
- **默认**：`0.0`

### `--crepa_power`

- **内容**：多项式衰减的幂因子。1.0 = 线性，2.0 = 二次，以此类推。
- **原因**：控制衰减曲线形状。
- **默认**：`1.0`

### `--crepa_cutoff_step`

- **内容**：硬截止步数，超过此步后禁用 CREPA。
- **原因**：适用于模型时序对齐收敛后禁用 CREPA 的场景。
- **默认**：`0`（无基于步数的截止）

### `--crepa_similarity_threshold`

- **内容**：触发 CREPA 截止的相似度 EMA 阈值。
- **原因**：当对齐分数（`crepa_alignment_score`）的指数移动平均达到此值时，CREPA 被禁用以防止对深层编码器特征过拟合。对于 text2video 训练尤其有用。除非启用 `crepa_normalize_neighbour_sum`，否则对齐分数可能超过 1.0。
- **默认**：None（禁用）

### `--crepa_similarity_ema_decay`

- **内容**：相似度跟踪的指数移动平均衰减因子。
- **原因**：控制相似度指标的平滑程度。
- **默认**：`0.99`

### `--crepa_threshold_mode`

- **内容**：达到相似度阈值后的行为。
- **选项**：`permanent`（一旦达到阈值，CREPA 保持关闭）、`recoverable`（若相似度下降，CREPA 重新启用）
- **默认**：`permanent`

### 配置示例

```toml
# 启用 CREPA 用于视频微调
crepa_enabled = true
crepa_block_index = 8          # 根据模型调整
crepa_lambda = 0.5
crepa_adjacent_distance = 1
crepa_adjacent_tau = 1.0
crepa_normalize_neighbour_sum = false
crepa_normalize_by_frames = true
crepa_spatial_align = true
crepa_encoder = "dinov2_vitg14"  # 或使用 "qwen3-vl-4b" 获取 Qwen-VL 视觉特征
crepa_encoder_frames_batch_size = -1
crepa_use_backbone_features = false
# crepa_teacher_block_index = 16
crepa_encoder_image_size = 518

# CREPA 调度（可选）
# crepa_scheduler = "cosine"           # 衰减类型：constant、linear、cosine、polynomial
# crepa_warmup_steps = 100             # CREPA 生效前的预热步数
# crepa_decay_steps = 1000             # 衰减步数（0 = 整个训练过程）
# crepa_lambda_end = 0.0               # 衰减后的最终权重
# crepa_cutoff_step = 5000             # 硬截止步数（0 = 禁用）
# crepa_similarity_threshold = 0.9    # 基于相似度的截止
# crepa_threshold_mode = "permanent"   # permanent 或 recoverable
```

---

## 🎯 U-REPA（UNet 表征对齐）

U-REPA 是用于 UNet 扩散模型（SDXL、SD1.5、Kolors）的正则化方法。它将 UNet 中间块特征与预训练视觉特征对齐，并加入流形损失以保持相对相似性结构。

### `--urepa_enabled`

- **内容**：训练时启用 U-REPA 正则化。
- **原因**：使用冻结的视觉编码器对齐 UNet 中间块特征。
- **默认**：`false`
- **注意**：仅适用于 UNet 模型（SDXL、SD1.5、Kolors）。

### `--urepa_lambda`

- **内容**：U-REPA 对齐损失权重（相对于主训练损失）。
- **原因**：控制对齐正则强度。
- **默认**：`0.5`

### `--urepa_manifold_weight`

- **内容**：流形损失相对于对齐损失的权重。
- **原因**：强调特征相对相似性结构（论文默认 3.0）。
- **默认**：`3.0`

### `--urepa_model`

- **内容**：冻结视觉编码器的 torch hub 标识符。
- **原因**：默认 DINOv2 ViT-G/14；较小模型（如 `dinov2_vits14`）速度更快。
- **默认**：`dinov2_vitg14`

### `--urepa_encoder_image_size`

- **内容**：视觉编码器预处理的输入分辨率。
- **原因**：使用编码器原生分辨率（DINOv2 ViT-G/14 为 518，ViT-S/14 为 224）。
- **默认**：`518`

### `--urepa_use_tae`

- **内容**：使用 Tiny AutoEncoder 代替完整 VAE 解码。
- **原因**：更快、显存占用更低，但解码质量较低。
- **默认**：`false`

### `--urepa_scheduler`

- **内容**：U-REPA 系数随训练衰减的调度方式。
- **原因**：允许训练过程中逐渐降低 U-REPA 强度。
- **选项**：`constant`、`linear`、`cosine`、`polynomial`
- **默认**：`constant`

### `--urepa_warmup_steps`

- **内容**：将 U-REPA 权重从 0 线性升至 `urepa_lambda` 的步数。
- **原因**：渐进预热有助于稳定早期训练。
- **默认**：`0`

### `--urepa_decay_steps`

- **内容**：衰减总步数（预热之后）。设为 0 表示在整个训练过程中衰减。
- **原因**：控制衰减阶段的持续时间。
- **默认**：`0`（使用 `max_train_steps`）

### `--urepa_lambda_end`

- **内容**：衰减完成后的最终 U-REPA 权重。
- **原因**：设为 0 可在训练末期有效禁用 U-REPA。
- **默认**：`0.0`

### `--urepa_power`

- **内容**：多项式衰减的幂指数。1.0 = 线性，2.0 = 二次等。
- **原因**：更高值会在早期衰减更快、后期更慢。
- **默认**：`1.0`

### `--urepa_cutoff_step`

- **内容**：超过该步数后硬截止禁用 U-REPA。
- **原因**：当模型收敛后可关闭 U-REPA。
- **默认**：`0`（无步数截止）

### `--urepa_similarity_threshold`

- **内容**：触发 U-REPA 截止的相似度 EMA 阈值。
- **原因**：当相似度（`urepa_similarity`）的指数移动平均达到该值时禁用 U-REPA，以防止过拟合。
- **默认**：None（禁用）

### `--urepa_similarity_ema_decay`

- **内容**：相似度跟踪的指数移动平均衰减因子。
- **原因**：较高值更平滑（0.99 ≈ 100 步窗口），较低值响应更快。
- **默认**：`0.99`

### `--urepa_threshold_mode`

- **内容**：达到相似度阈值后的行为。
- **选项**：`permanent`（一旦达到阈值，U-REPA 保持关闭）、`recoverable`（若相似度下降，U-REPA 重新启用）
- **默认**：`permanent`

### 配置示例

```toml
# 启用 U-REPA 用于 UNet 微调（SDXL、SD1.5、Kolors）
urepa_enabled = true
urepa_lambda = 0.5
urepa_manifold_weight = 3.0
urepa_model = "dinov2_vitg14"
urepa_encoder_image_size = 518
urepa_use_tae = false

# U-REPA 调度（可选）
# urepa_scheduler = "cosine"           # 衰减类型：constant、linear、cosine、polynomial
# urepa_warmup_steps = 100             # U-REPA 生效前的预热步数
# urepa_decay_steps = 1000             # 衰减步数（0 = 整个训练过程）
# urepa_lambda_end = 0.0               # 衰减后的最终权重
# urepa_cutoff_step = 5000             # 硬截止步数（0 = 禁用）
# urepa_similarity_threshold = 0.9     # 基于相似度的截止
# urepa_threshold_mode = "permanent"   # permanent 或 recoverable
```

---

## 🔄 检查点与恢复

<a id="-checkpoint_step_interval"></a>

### `--checkpoint_step_interval`（别名：`--checkpointing_steps`）

- **内容**：保存训练状态检查点的间隔（步数）。
- **原因**：有助于恢复训练与推理。每 *n* 次迭代会通过 Diffusers 文件布局保存 `.safetensors` 部分检查点。

---

## TwinFlow

### `--twinflow_enabled` {#-twinflow_enabled}

启用基于递归一致性梯度匹配（RCGM）的实验性少步生成一致性训练。默认值为 `false`。流匹配配置示例和扩散模型的要求见 [TwinFlow 指南](distillation/TWINFLOW.zh.md)。

### `--twinflow_target_step_count` {#-twinflow_target_step_count}

设置 TwinFlow 验证时的采样步数。默认值为 `1`，常用范围为 `1` 到 `4`。

---

## Internal Guidance

Internal Guidance 使用与最终 output head 相同的 denoising target 监督早期 diffusion-transformer block。参见 [Internal Guidance](experimental/INTERNAL_GUIDANCE.md)。

### `--internal_guidance_enabled`

- **作用**：启用辅助 denoising head 和 loss。
- **支持**：使用标准 PEFT LoRA 或完整训练的 diffusion transformer。不支持 UNet、autoregressive 和 LyCORIS。
- **默认**：`false`

### `--internal_guidance_loss_weight`

- **作用**：Intermediate loss 权重。
- **默认**：`0.5`，必须大于 0。

### `--internal_guidance_block_index`

- **作用**：从 0 开始的 transformer block。
- **默认**：Transformer 深度的四分之一。

### `--validation_internal_guidance_scale`

- **作用**：Validation sampling 时应用 `intermediate + scale * (final - intermediate)`。
- **默认**：`1.0`（禁用）；参考实现使用 `1.4`。

---

## Explorative Modeling (XM)

XM 会评估多个训练候选，并只对最能解释每个监督样本或 token block 的候选进行反向传播。所选 target 需要对应模型家族实现支持。用户指南见 [Explorative Modeling](experimental/EXPLORATION_MODELING.zh.md)。

### `--xm_enabled`

- **作用**：启用 XM 候选选择。
- **默认**：`false`

### `--xm_candidate_count`

- **作用**：每个样本要评分的 noise 或 route latent 候选数量。
- **默认**：`1`；启用 XM 时必须至少为 `2`。

### `--xm_training_target`

- **作用**：候选类型。Diffusion/flow 模型使用 `noise`，AR/RVQ planner 使用 `route`。
- **选项**：`noise`、`route`
- **默认**：`noise`

### `--xm_selection_scope`

- **作用**：按 `sample` 或 token/frame `block` 选择获胜候选。
- **默认**：`sample`

### `--xm_block_size`

- **作用**：Block-level XM 使用的 token 或 frame span。`0` 表示使用完整监督序列。
- **默认**：`0`

---

## NextLat

NextLat 添加一个小型辅助 predictor，把每个捕获的 hidden token 映射到下一个 hidden token。它要求 transformer 模型家族能通过 SimpleTuner hidden-state buffer 暴露 hidden states。用户指南见 [NextLat](experimental/NEXTLAT.zh.md)。

### `--nextlat_enabled`

- **作用**：启用 NextLat hidden-state prediction。
- **默认**：`false`

### `--nextlat_block_index`

- **作用**：要捕获的 0-based transformer block。
- **默认**：`-1`，表示使用最后一个支持的 block。

### `--nextlat_weight`

- **作用**：NextLat 辅助 loss 的权重。
- **默认**：`0.0`；启用 NextLat 时必须大于 0。

### `--nextlat_state_loss`

- **作用**：预测下一个 hidden state 的距离函数。
- **选项**：`smooth_l1`、`mse`
- **默认**：`smooth_l1`

### `--nextlat_kl_weight`

- **作用**：当模型家族为预测 hidden state 提供 logits head 时使用的可选 KL 一致性权重。
- **默认**：`0.0`

---

## 🔁 LayerSync（隐藏状态自对齐）

LayerSync 通过在同一 Transformer 内让“学生”层对齐更强的“教师”层，使用隐藏 token 的余弦相似度进行对齐。

### `--layersync_enabled`

- **内容**：启用同一模型内两个 Transformer 块之间的 LayerSync 隐藏状态对齐。
- **备注**：会分配隐藏状态缓冲区；若缺少必需参数，启动时会报错。
- **默认**：`false`

### `--layersync_student_block`

- **内容**：作为学生锚点的 Transformer 块索引。
- **索引**：接受 LayerSync 论文式 1-based 深度或 0-based 层编号；实现会先尝试 `idx-1`，再尝试 `idx`。
- **必需**：启用 LayerSync 时必需。

### `--layersync_teacher_block`

- **内容**：作为教师目标的 Transformer 块索引（可以比学生更深）。
- **索引**：与学生块一致，优先 1-based，再回退 0-based。
- **默认**：未设置时使用学生块，使损失变为自相似。

### `--layersync_lambda`

- **内容**：LayerSync 学生/教师隐藏状态之间的余弦对齐损失权重（负余弦相似度）。
- **影响**：缩放叠加在主损失上的辅助正则项；值越大越推动学生 token 向教师 token 对齐。
- **上游名称**：原始 LayerSync 代码库中的 `--reg-weight`。
- **必需**：启用 LayerSync 时必须大于 0（否则训练终止）。
- **默认**：启用 LayerSync 时为 `0.2`（与参考仓库一致），否则为 `0.0`。

上游选项映射（LayerSync → SimpleTuner）:
- `--encoder-depth` → `--layersync_student_block`（上游接受 1-based 深度，也可 0-based 层索引）
- `--gt-encoder-depth` → `--layersync_teacher_block`（推荐 1-based；未设置时默认为学生）
- `--reg-weight` → `--layersync_lambda`

> 注记：LayerSync 在计算相似度前总是先对教师隐藏状态执行 detach，与参考实现一致。它依赖能输出 Transformer 隐藏状态的模型（SimpleTuner 中的大多数 Transformer 主干），并在每个步骤增加隐藏状态缓冲区的内存开销；显存紧张时请禁用。

### `--checkpoint_epoch_interval`

- **内容**：每完成 N 个 epoch 进行检查点保存。
- **原因**：补充按步保存，确保在多数据集采样导致步数变化时，仍能在 epoch 边界捕获状态。

### `--resume_from_checkpoint`

- **内容**：指定是否以及从何处恢复训练。接受 `latest`、本地检查点名称/路径或 S3/R2 URI。
- **原因**：允许从已保存的状态继续训练，可手动指定或使用最新可用检查点。
- **远程恢复**：提供完整 URI (`s3://bucket/jobs/.../checkpoint-100`) 或相对 bucket 的 key (`jobs/.../checkpoint-100`)。
- **要求**：从 S3/R2 URI 恢复需要在 publishing_config 中提供可读取检查点的 S3 配置（bucket + credentials）。
- **注意**：远程检查点必须包含 `checkpoint_manifest.json`（由较新的 SimpleTuner 运行生成）。检查点由 `unet` 与可选 `unet_ema` 子目录组成。`unet` 可直接放入 Diffusers 布局的 SDXL 模型中，像普通模型一样使用。

使用托管存储时，`latest` 选择同一环境和目标下本人最近一次运行中步数最大的检查点。首次运行从头开始。指定的检查点不存在或匹配运行的检查点不可用时，启动会中止。选择 None 可从头开始。协调器将返回的状态流式传输到分配的工作节点。使用节点目录时，主节点必须相同。使用 Hub 或 S3/R2 时，请启用检查点发布并选择可信且可读写的目标。Hub 将完整训练状态保存到 `simpletuner-checkpoints/<job-id>/`。请使用私有仓库，更新工作节点软件，并保持训练拓扑和数据集设置不变。

在 WebUI 中选择工作节点后，可一起确认恢复来源、检查点步数和输出目标。如果找不到检查点，可以选择更早的运行或重新开始。更改输出目标会保留已选的恢复来源。默认仅将目标用于本次运行，也可选择记住它。只有训练成功结束后才会将输出传回编排器。要恢复中断的训练，请在训练期间将检查点发布到 S3/R2，或在私有 Hub 目标上明确启用完整训练状态上传。仅发布模型检查点不会启用完整状态上传。

> ℹ️ PixArt、SD3、Hunyuan 等 Transformer 模型使用 `transformer` 与 `transformer_ema` 子目录名称。

### `--init_lora_step`

- **内容**：从 `--init_lora` 加载的纯模型 adapter 继续全局步数计数。
- **使用时机**：仅在完整 trainer checkpoint 不可用、但 LoRA 权重仍然保留时使用。
- **自动推断**：省略此选项时，如果本地 `--init_lora` safetensors 文件包含 `global_step` metadata，SimpleTuner 会使用该值。显式值（包括 `0`）会覆盖 metadata。
- **要求**：必须为非负数且小于 `--max_train_steps`；需要 `--init_lora`，且不能与 `--resume_from_checkpoint` 同时使用。
- **状态**：checkpoint 与 validation 的节奏从该步数继续，但 optimizer、sampler 和 RNG state 会重新开始。`constant` 与 `constant_with_warmup` learning-rate schedule 会恢复到对应步数。

### `--init_lora_ema`

- **内容**：加载与 `--init_lora` 对应的 SimpleTuner 原始 `ema_model.pt` state。
- **要求**：需要 `--init_lora` 和 `--use_ema=true`。
- **注意**：这里需要的是 checkpoint 保存的原始 EMA state，而不是导出的 EMA LoRA safetensors 文件。

### `--delete_invalid_checkpoints`

- **内容**：恢复时删除无法加载的本地检查点。
- **行为**：使用 `--resume_from_checkpoint=latest` 时，SimpleTuner 会删除无效的本地检查点并尝试下一个最新检查点。新的检查点会在保存恢复所需文件后写入 `.guard` 文件，因此当存在较旧的 guarded 检查点时，可以丢弃缺少该 guard 的较新检查点。
- **安全性**：只会删除 `output_dir` 下的本地检查点目录。显式检查点路径在删除后仍会抛出原始加载失败。
- **默认**：`false`

### `--disk_low_threshold`

- **内容**：检查点保存和 TorchInductor 图编译（包括重新编译）前所需的最小可用磁盘空间。
- **原因**：提前检测空间不足，并对检查点或编译器缓存所在的文件系统执行配置的操作。
- **格式**：大小字符串，如 `100G`、`50M`、`1T`、`500K`，或纯字节数。
- **默认**：无（功能禁用）
- **范围**：每个执行编译的进程都会检查 `TORCHINDUCTOR_CACHE_DIR`（或 PyTorch 默认目录），以及配置的独立 `TRITON_CACHE_DIR`。这只是预检查，不会预留空间：编译开始后仍可能耗尽空间，后端初始化也可能在检查前写入。请设置足够支持编译的阈值。磁盘检查不会恢复 CUDA 内存不足错误，也不会重试失败的编译。

### `--disk_low_action`

- **内容**：磁盘空间低于阈值时采取的操作。
- **选项**：`stop`、`wait`、`script`
- **默认**：`stop`
- **行为**：
  - `stop`：立即停止训练并显示错误消息。
  - `wait`：每 30 秒循环检查直到空间可用。可能无限等待。
  - `script`：运行 `--disk_low_script` 指定的脚本以释放空间。

### `--disk_low_script`

- **内容**：磁盘空间不足时运行的清理脚本路径。
- **原因**：允许在磁盘空间不足时自动清理（如删除旧检查点、清除缓存）。
- **注意**：仅在 `--disk_low_action=script` 时使用。脚本必须可执行。如果脚本失败或未能释放足够空间，训练将停止并报错。
- **默认**：无

---

## 📊 日志与监控

### `--logging_dir`

- **内容**：TensorBoard 日志目录。
- **原因**：便于监控训练进度与性能指标。

### `--report_to`

- **内容**：指定结果与日志的上报平台。
- **原因**：启用本地或外部监控。`simpletuner` 会在 `output_dir` 中写入 JSONL、运行清单、验证媒体元数据和独立 HTML 报告。多个 tracker 使用逗号分隔。
- **选项**：simpletuner, wandb, tensorboard, swanlab, comet_ml, custom-tracker, none

### `--log_timestep_distribution`

为 W&B 或 SimpleTuner 本地跟踪器启用时间步散点图。默认情况下，训练时会跳过将每个样本的时间步复制到 CPU 的操作。启用后，仅主进程记录样本。

### `--validation_image_format`

- **内容**：保存到 `output_dir/validation_images` 的图像格式。
- **选项**：png, webp, jpeg, jxl
- **默认值**：png

JPEG XL 需要安装 `simpletuner[jxl]` 可选依赖，并使用支持 `image/jxl` 的浏览器。

### `--validation_image_quality`

- **内容**：WebP、JPEG 和 JPEG XL 的质量，范围 1 到 100。
- **默认值**：90。PNG 会忽略此项。

## 环境配置变量 { #environment-configuration-variables }

上述选项大多适用于 `config.json`，但有些条目必须在 `config.env` 中设置。

- `TRAINING_NUM_PROCESSES` 应设置为系统中的 GPU 数量。多数场景下已足够启用 DistributedDataParallel（DDP）。如果不想使用 `config.env`，可在 `config.json` 中设置 `num_processes`。
- 通过 `accelerate_config` 指定 Accelerate 配置文件。分片和上下文并行选项（包括 `fsdp_enable`、`context_parallel_size` 和 `context_parallel_comm_strategy`）见 [FSDP2 指南](FSDP2.zh.md)。
- 在 WebUI 中，**Hardware → Training GPUs (process count)** 控制单机使用的 GPU 数量。勾选 **Use global defaults** 可继承 **Settings → GPU Workers** 中的本地 GPU 设置。取消勾选后可为当前环境指定数量或本地 GPU ID。工作节点组根据成员确定拓扑。显式指定的 Accelerate 配置文件优先。 要在同一组中使用不同型号的 CUDA GPU，请启用 [Allow mixed GPU models](experimental/server/WORKERS.zh.md)。
- `TRAINING_DYNAMO_BACKEND` 默认 `no`，但可设置为任意支持的 torch.compile 后端（例如 `inductor`, `aot_eager`, `cudagraphs`），并与 `--dynamo_mode`、`--dynamo_fullgraph` 或 `--dynamo_use_regional_compilation` 配合微调。
- 在每台主机上设置 `SIMPLETUNER_RANK_LOCAL_INDUCTOR_CACHE_ROOT`，即可让每个本地训练进程在 `rank-<LOCAL_RANK>` 下使用独立的 TorchInductor 缓存。每次启动训练时，工作节点都会在此根目录下创建一个临时目录，并在进程退出时将其删除。每次训练都会重新编译内核，以免复用上次运行留下的不完整的库文件。
- `SIMPLETUNER_LOG_LEVEL` 默认 `INFO`，设置为 `DEBUG` 可在 `debug.log` 中记录更多问题报告信息。
- `SIMPLETUNER_ALLOW_MODIFYING_BSZ=1` 在从检查点恢复时跳过采样器 batch_size 不匹配检查。仅在您有意在不同训练轮次间更改 `train_batch_size` 并接受采样器状态不一致的风险时使用。等效于 `--i_know_what_i_am_doing`。
- `VENV_PATH` 可设置为 Python 虚拟环境的位置（如果不在常见 `.venv` 目录）。
- `ACCELERATE_EXTRA_ARGS` 可留空，或包含额外参数，例如 `--multi_gpu` 或 FSDP 专用标志。

---

这是一个基础概览，旨在帮助你快速上手。完整选项列表与更详细说明请参阅完整规范：

## 命令行参考

可[查看完整训练参数列表](trainer-help.txt)，或运行以下命令查看已安装版本的选项及可用值。

```bash
python -m simpletuner.train --help
```

<details markdown="1">
<summary>完整训练器帮助</summary>

```text
--8<-- "documentation/trainer-help.txt"
```

</details>

### `--distillation_method=anyflow2`

AnyFlow 2 可在支持 AnyFlow v1 时间区间的流匹配模型上训练标准 PEFT LoRA。双向 Wan 文生视频模型和 Anima 还支持仅含文本描述的数据集。 [AnyFlow 2](experimental/ANYFLOW.zh.md).

### `--distillation_method=assistant_lora`

选择 `--distillation_method=assistant_lora`，使用字幕数据集和禁用适配器后新生成的基础模型输出训练正向辅助适配器。目前支持 Qwen Image 2.1。`distillation_config.assistant_lora` 接受 `num_inference_steps`（40）、`resolutions`（`[[1024, 1024]]`，宽在前、高在后，均为 32 的倍数）和 `seed`（42）。需要预缓存文本嵌入，不缓存终态潜变量。参见 [Qwen 指南](quickstart/QWEN_IMAGE_2-1.zh.md)。

当所有训练数据集都在检查点中记录已消费批次的位置时，描述数据集可以使用 `dataloader_prefetch: true`。这包括描述数据集、Webshart 原生调度，以及保存已消费批次位置的传统图像、视频和音频采样器。恢复时若字幕标识或内容、批量、重复次数、打乱设置、种子、梯度累积或分布式布局发生变化，将报错。 辅助 LoRA 检查点同样拒绝更改生成种子、分辨率列表或教师推理步数。

Assistant LoRA 和 AnyFlow 会临时将 Dynamo 每段代码的编译缓存上限提高到至少 32，以容纳教师、训练和验证变体。用户设置的更高上限会保留；退出时（包括发生错误时）恢复原来的上限。

### `--minimax_h3_prompt_expander_url`

可选设置 `minimax_h3_prompt_expander_url`，连接部署 `MiniMaxAI/MiniMax-H3-Image-PE` 的 OpenAI 兼容服务。缓存前使用官方文生图或编辑提示词扩展正向描述，编辑请求包含参考图像。需要认证时设置环境变量 `MINIMAX_H3_PROMPT_EXPANDER_API_KEY`。URL 留空可保留数据集原始描述。`h3_image` LoRA 训练会自动加载并冻结 `SimpleTuner/minimax-h3-image-training-assistant` 中的辅助模型（`pytorch_lora_weights.safetensors`）。使用 `assistant_lora_path` 指定其他辅助模型，或设置 `disable_assistant_lora=true` 禁用。

## Worker 修复命令

更新受监督的 GPU worker 时，用 `--branch` 选择 origin 分支，用 `--expected-revision` 指定完整的 Git SHA。重试任务时可用 `--require-revision` 要求相同版本。重复使用同一个 `--idempotency-key` 可取回同一重试任务的 ID，脚本可选用 `--format json`。

[`simpletuner workers update`](experimental/server/WORKERS.md#update-a-workers-source) · [`simpletuner jobs retry`](JOB_QUEUE.md)

### `simpletuner worker --max-lifetime`

从工作节点进程启动时起计算检查点期限。例如，外部守护程序每六小时重启一次工作节点时，使用 `--max-lifetime 5.9h`。该选项隐含 `--persistent`，自动续训需要共享的 S3 兼容存储。

[按计划重启工作节点](experimental/server/WORKERS.zh.md#scheduled-worker-restarts)

### `simpletuner worker --worker-token-file`

运行 `simpletuner worker` 时，使用 `--worker-token-file PATH`（或 `SIMPLETUNER_WORKER_TOKEN_FILE`）指定可写的私有凭据文件。首次使用时，工作节点会兑换注册票据并替换文件。详见[工作节点注册](experimental/server/WORKERS.zh.md#chat-enrollment)。

### `simpletuner worker --transport`

默认模式为 `direct`（HTTP/SSE）。使用 `cloudflare` 时，除了工作节点凭据，还需提供 `--relay-url` 和 `--relay-token`。可选的 `--worker-id` 用于核对注册身份。要上传验证样本，请将绑定的 R2 存储桶添加为存储目标，并启用验证样本发布。

`SIMPLETUNER_WORKER_TRANSPORT` · `SIMPLETUNER_CF_RELAY_URL` · `SIMPLETUNER_CF_RELAY_TOKEN` · `SIMPLETUNER_WORKER_ID` · [Cloudflare](experimental/cloud/CLOUDFLARE.md)

### `SIMPLETUNER_CF_VAST_IMAGE`

在编排器上，通过 SHA-256 摘要指定支持中继的可信 Vast.ai 工作池镜像。此设置仅影响通过 Cloudflare 启动的工作池节点。 [Cloudflare](experimental/cloud/CLOUDFLARE.md#vastai-image-setup)
