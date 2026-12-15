# FlexAttention 指南

**FlexAttention 需要 CUDA 设备。**

FlexAttention 是 PyTorch 2.5.0 中引入的块级注意力内核。它将 SDPA 计算改写为可编程循环，使你无需编写 CUDA 就能表达掩码策略。Diffusers 通过新的 `attention_backend` 分发器暴露该能力，SimpleTuner 则将其连接到 `--attention_mechanism=flex`。

> ⚠️ FlexAttention 在上游仍标记为 “prototype”。当你更换驱动、CUDA 版本或 PyTorch 构建时，可能需要重新编译。

## 前置条件

1. **Ampere+ GPU** – 支持 NVIDIA SM80（A100）、Ada（4090/L40S）或 Hopper（H100/H200）。旧卡会在内核注册时失败。
2. 编译前请参阅 [CUDA 扩展](../INSTALL.zh.md#cuda-extensions)，并使用与 PyTorch wheel 匹配的工具链。

## 构建内核

PyTorch 会在运行已编译的注意力函数时编译内核。训练前，请在 CUDA 机器上的 SimpleTuner 环境中运行以下命令，检查是否有编译错误。

```bash
python - <<'PYCODE'
import torch
from torch.nn.attention.flex_attention import flex_attention

run_attention = torch.compile(flex_attention)
sample = torch.randn(1, 1, 128, 64, device="cuda", dtype=torch.bfloat16)
output = run_attention(sample, sample, sample)
torch.cuda.synchronize()
print(output.shape)
PYCODE
```

## 在 SimpleTuner 中启用 FlexAttention

在 `config.json` 中选择此后端。

```json
{
  "attention_mechanism": "flex"
}
```

你可以预期：

- 只有启用 Diffusers `attention_backend` 的 Transformer 块（Flux、Wan 2.2、LTXVideo、QwenImage 等）才会走该路径。经典 SD/SDXL UNet 仍会直接调用 PyTorch SDPA，因此不会生效。
- FlexAttention 目前只支持 BF16/FP16 张量。若使用 FP32 或 FP8 权重会触发 `ValueError: Query, key, and value must be either bfloat16 or float16`。
- 该后端仅支持 `is_causal=False`。传入 mask 会转换为内核所需的块掩码，但任意 ragged mask 仍不支持（与上游一致）。

## 排障清单

| 症状 | 解决办法 |
| --- | --- |
| `RuntimeError: Flex Attention backend 'flex' is not usable because of missing package` | PyTorch 版本 < 2.5 或不含 CUDA。安装新的 CUDA wheel。 |
| `Could not compile flex_attention kernels` | 编译前请参阅 [CUDA 扩展](../INSTALL.zh.md#cuda-extensions)，并使用与 PyTorch wheel 匹配的工具链。 |
| `ValueError: Query, key, and value must be on a CUDA device` | FlexAttention 仅支持 CUDA。Apple/ROCm 运行时请移除该后端设置。 |
| 训练始终未切换到该后端 | 请确认模型家族已使用 Diffusers 的 `dispatch_attention_fn`（Flux/Wan/LTXVideo）。标准 SD UNet 无论选择何种后端仍使用 PyTorch SDPA。 |

更深入的内部机制与 API 标志请参考上游文档：[PyTorch FlexAttention docs](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html)。
