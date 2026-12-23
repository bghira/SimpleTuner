import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextConfig,
    Qwen4MoeTextGatedDeltaNet,
    torch_chunk_gated_delta_rule,
)

from simpletuner.helpers.models.qwen4.context_parallel import _linear_attention
from simpletuner.helpers.models.qwen4.gated_delta import chunk_gated_delta_rule


class Qwen4GatedDeltaTests(unittest.TestCase):
    def compare(self, length, heads, key_width, value_width, device="cpu", candidate=chunk_gated_delta_rule):
        torch.manual_seed(42)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        def samples(n, width):
            return torch.randn(2, n, length, width, device=device, dtype=dtype).transpose(1, 2)

        inputs = (
            samples(heads, key_width),
            samples(heads, key_width),
            samples(4, value_width),
            -torch.rand(2, length, 4, device=device) * 0.01,
            torch.rand(2, length, 4, dtype=dtype, device=device),
        )
        for x in inputs:
            x.requires_grad_()
        with torch.autocast(device, enabled=device == "cuda", dtype=dtype):
            expected, _ = torch_chunk_gated_delta_rule(*inputs, use_qk_l2norm_in_kernel=True)
            actual = candidate(*inputs)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(expected)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad))

    def test_grouped_heads_padding_and_different_value_width(self):
        for length in (1, 64, 65, 511):
            with self.subTest(length=length):
                self.compare(length, 2, 16, 24)

    def test_recompute(self):
        self.compare(201, 4, 16, 16, candidate=lambda *args: checkpoint(chunk_gated_delta_rule, *args, use_reentrant=False))

    def test_full_graph_backward(self):
        self.compare(193, 4, 16, 16, candidate=torch.compile(chunk_gated_delta_rule, backend="aot_eager", fullgraph=True))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Requires BF16 CUDA")
    def test_cuda_bf16(self):
        self.compare(1025, 2, 128, 128, "cuda")
        with patch("simpletuner.helpers.models.qwen4.gated_delta.is_triton_available", return_value=False):
            self.compare(1025, 2, 128, 128, "cuda")

    def test_masked_layer_training_and_evaluation(self):
        torch.manual_seed(17)
        config = Qwen4MoeTextConfig(
            hidden_size=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
        )
        layer = Qwen4MoeTextGatedDeltaNet(config, 0).train()
        hidden = torch.randn(2, 91, 64, requires_grad=True)
        mask = torch.ones(2, 91, dtype=torch.long)
        mask[0, :7] = 0
        expected = layer(hidden, attention_mask=mask)
        actual = _linear_attention(layer, hidden, attention_mask=mask)
        torch.testing.assert_close(actual, expected)
        params = (hidden, *layer.parameters())
        grad = torch.randn_like(expected)
        torch.testing.assert_close(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad))
        layer.eval()
        with patch("simpletuner.helpers.models.qwen4.context_parallel.chunk_gated_delta_rule") as scan:
            torch.testing.assert_close(_linear_attention(layer, hidden, attention_mask=mask), expected)
            scan.assert_not_called()
