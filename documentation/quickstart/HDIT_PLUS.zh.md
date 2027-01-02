# HDiT+ 快速入门

HDiT+ 是一个在像素空间进行文本条件图像生成的开源研究实现。它以 Katherine Crowson、Stefan Andreas Baumann、Alex Birch、Tanishq Mathew Abraham、Daniel Z. Kaplan 和 Enrico Shippole 提出的 **Hourglass Diffusion Transformer** 为基础。原版 HDiT 用邻域注意力处理细节，合并 token 后在较低分辨率上执行全局注意力，再通过解码器和跳跃连接恢复细节。原论文包括类别条件 ImageNet 和无条件 FFHQ 实验。[HDiT 论文](https://proceedings.mlr.press/v235/crowson24a.html) · [原始实现](https://github.com/crowsonkb/k-diffusion)

我们的目标是用研究预算从零训练文本条件模型，并提供可公开检查的实现。低分辨率试验之后，主训练从 256 px 提升到 512 px，并扩展到四台各有 8 张 H200 的主机。另一台配有 8 张 L40S 的主机用于研究图像编辑。沙漏结构、区域编译和本地 Webshart 缓存有助于降低训练开销。[文本生成图像检查点](https://huggingface.co/SimpleTuner/hdit-plus-512px) · [图像编辑检查点](https://huggingface.co/SimpleTuner/hdit-plus-512px-edit)

## 模型和训练设计

- **RGB 流匹配。** 模型从带噪 RGB 图块预测干净的 RGB。训练时，SimpleTuner 将预测转换为速度以计算流匹配损失。推理时，Skrample 的 Euler 采样器沿偏移后的噪声调度直接使用应用引导后的干净 RGB 预测。精细层采用 4×4 图块和邻域注意力。每 2×2 个 token 合并后，瓶颈的 token 数量降至四分之一。图像宽高都应为 8 的倍数。
- **双文本编码器。** 冻结的 SigLIP 2 So400m Long 和 UMT5 Base 分别提供最多 256 和 512 个 token。当前模型分别投影两者的倒数第二层特征，拼接带掩码的 token，并在每个块中做交叉注意力。使用 JSON 提示词时，SigLIP 读取 `high_level_description`，UMT5 读取限制在 512 个 token 以内的 JSON 对象。训练可以丢弃其中一路，`256px` 还使用整条提示词的 dropout 来训练 CFG。[SigLIP Long](https://huggingface.co/fancyfeast/so400m-long) · [UMT5 Base](https://huggingface.co/google/umt5-base)
- **瓶颈循环。** `hdit_coarse_loops: 2` 让同一组粗粒度层权重运行两次。训练期间用共享解码器监督每一轮。采样时解码最后一轮。循环增加计算量，参数量保持不变。[Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)
- **H100 SXM 上的文本注意力。** 对于每张 GPU 处理 32 张图像、文本序列有 768 个位置的受支持 BF16 批次，`kohaku-fa-auto` 会将可见的词元排在一起，并跳过完全被掩码遮蔽的计算块。如果教师模型的瓶颈层包含 16 个块并循环两次，则可在同一次无梯度前向传播中复用文本的键和值。这会额外占用 2.25 GiB 显存。学生模型在每次循环中都会重新计算这些投影。
- **iREPA。** 将选定粗粒度块的特征投影后，与冻结的 DINOv2 从干净 RGB 图像提取的特征做空间对齐。[iREPA 论文](https://arxiv.org/abs/2512.10794) · [指南](../experimental/IREPA.md)
- **探索式建模（XM）。** 编辑实验为同一图像在同一时间步选择两个噪声候选。训练选取损失最低的候选，也将该选择用于循环损失。推理仍通过 Euler 采样。[XM 论文](https://arxiv.org/abs/2607.27372) · [指南](../experimental/EXPLORATION_MODELING.md)
- **优化和编辑。** 使用 µP 初始化、带补偿的 BF16 AdamW、EMA 和区域编译。编辑模型添加一个零初始化的投影来接收对齐的 RGB 参考图。`128px-edit-dca` 还将最近的层更新混入图像注意力。[DeepCrossAttention](https://arxiv.org/abs/2502.06785)

## 完整去噪器专家

512px MoE 检查点为每张图像选择十个完整 HDiT+ 去噪器中的一个。路由器以 `expert_sigma_boundaries` 中的九个噪声水平为初始边界，使用应用了掩码的 SigLIP 和 UMT5 嵌入，在当前区间及其相邻区间中选择专家。训练时，5% 的样本还会由相邻专家处理同一张带噪图像，两者的重建误差为路由器提供监督。CFG 的两次计算都使用正面提示所选的专家。

该检查点将 `near_clean_probability` 设为 0.1。默认流采样器会从第一个边界（σ = 0.25）以下的区间均匀抽取 10% 的样本。以下示例可加载原始权重或 EMA 权重。

```python
import torch
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel

repo = "SimpleTuner/hdit-plus-512px-moe-10e"
denoiser = HDiTPlusTransformer2DModel.from_pretrained(repo, subfolder="transformer_ema", torch_dtype=torch.bfloat16)
```

**在搭载 Apple 芯片的 Mac 上推理。** 先运行 `denoiser.eval().to("mps")`，将输入张量也移到 `"mps"`，再在 `torch.inference_mode()` 或 `torch.no_grad()` 中调用去噪器。HDiT+ 使用 Metal 计算局部注意力。对于形状受支持的 FP32 张量，还会融合其他运算。训练仍需要 CUDA 和 KohakuFA-CuTe。

## 开始全模型训练

使用包含 HDiT+ 的 SimpleTuner、支持 KohakuFA-CuTe 邻域注意力的 CUDA 环境，以及每台工作节点上的 Webshart 0.9.10 或更高版本。示例从零初始化去噪器，并下载冻结的文本编码器和 DINOv2 教师模型。它用 `256px` 架构在 512 px 的目标像素面积下训练。根据硬件调整 `train_batch_size` 和启动进程数。[安装](../INSTALL.md) · [分布式训练](../DISTRIBUTED.zh.md#webshart-cache-and-startup)

```bash
python -m pip install "webshart[hub]>=0.9.10"
simpletuner train example=hdit_plus/256px/default/public-webshart-full
```

如果要先编辑 `config.json` 或 `multidatabackend.json`，运行 `simpletuner examples copy hdit_plus/256px/default/public-webshart-full --dest config`。托管训练可先注册工作节点，再在编排器中选择此示例。[训练 API](../api/TUTORIAL.md)

示例使用按分片顺序采样和在线文本编码。训练按步数限制，让符合条件的数据集按窗口准备元数据。它启用两轮循环、iREPA 与 EMA，每 1,000 步验证，每 10,000 步保存检查点。要尝试 XM，请设置 `xm_enabled: true`、`xm_training_target: "noise"` 和 `xm_candidate_count: 2`，并为额外计算调整批量大小。示例的每台主机分片缓存预算共 576 GiB，请将缓存放在本地磁盘并按实际分片大小调整。只有 LAION Aesthetics 使用正方形中心裁剪。

启用 `dataloader_prefetch` 后，HDiT+ 会在 CPU 线程上准备未经裁剪的 RGB 像素，同时在加速器上编码图像描述。这要求数据集按批次在线编码文本，且不使用条件图像。

## 像素画检查点

请使用训练时在 Transformer 配置中设置了正整数 `pixel_size` 的文生图检查点。值为 4 时，每个网格单元包含 4×4 个 RGB 像素。请在每张图的元数据中提供 `pixel_size`。如果缺少该值，加载器可从清晰的网格推断尺寸。请按原始比例裁剪，或使用已达到目标尺寸的图像。宽高都必须能被 8 和单元尺寸整除。此模式不支持 RGB 参考图。

训练会惩罚单元内的颜色差异，同时保留原始预测。在验证提示中设置 `"pipeline_options": {"pixel_size": 4}` 可覆盖检查点的默认值。管线在最后一步采样后对各单元取平均值。在 `pipeline_options` 中添加 `"enforce_pixel_grid": false` 可查看未经平均的结果。

## 数据集

示例中的独立数据集在 Hugging Face 上公开提供图像字节和匹配的 Webshart 元数据。使用前请查看各数据集的条款。

| 数据集 | 图像来源 | Webshart 索引 |
| --- | --- | --- |
| Midjourney V6 Recap | [Photoroom/midjourney-v6-recap](https://huggingface.co/datasets/Photoroom/midjourney-v6-recap) | [webshart/midjourney-v6-recap-metadata](https://huggingface.co/datasets/webshart/midjourney-v6-recap-metadata) |
| DALL·E 3 High Quality Captions | [ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions](https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions) | [webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata](https://huggingface.co/datasets/webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata) |
| CC12M structured captions | [laion/conceptual-captions-12m-webdataset](https://huggingface.co/datasets/laion/conceptual-captions-12m-webdataset) | [webshart/cc12m-structured-captions](https://huggingface.co/datasets/webshart/cc12m-structured-captions) |
| e621 2024 WebP | [NebulaeWis/e621-2024-webp-4Mpixel](https://huggingface.co/datasets/NebulaeWis/e621-2024-webp-4Mpixel) | [webshart/e621-2024-webp-4Mpixel-webshart-indices](https://huggingface.co/datasets/webshart/e621-2024-webp-4Mpixel-webshart-indices) |
| Terminus Photo Aesthetics | [webshart/terminusresearch-photo-aesthetics](https://huggingface.co/datasets/webshart/terminusresearch-photo-aesthetics) | 图像与元数据 |
| Terminus Photo Anatomy | [webshart/terminusresearch-photo-anatomy](https://huggingface.co/datasets/webshart/terminusresearch-photo-anatomy) | 图像与元数据 |
| LAION Aesthetics 512 | [limingcv/LAION_Aesthetics_512](https://huggingface.co/datasets/limingcv/LAION_Aesthetics_512) | [webshart/LAION_Aesthetics_512-metadata](https://huggingface.co/datasets/webshart/LAION_Aesthetics_512-metadata) |

H200 研究训练还使用了存放在私有 S3 上的重新标注版 [DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) 图像采集数据。公开示例要求可下载的图像分片，因此未包含 DataComp。编辑实验使用了 [ScaleEdit-12M](https://huggingface.co/datasets/InternVL-U/ScaleEdit-12M) 及其 [Webshart 元数据](https://huggingface.co/datasets/webshart/ScaleEdit-12M-metadata)，还有 [MultiGen depth](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth)、[DW Pose](https://huggingface.co/datasets/dimitribarbot/dw_pose_controlnet) 和 [OpenPose](https://huggingface.co/datasets/raulc0399/open_pose_controlnet)，以及在本地转换的 [Danbooru OpenPose](https://huggingface.co/datasets/heziiiii/danbooru_openpose)。这些数据要求编辑架构和对齐的输入、目标图像对。
