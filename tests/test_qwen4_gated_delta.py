import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextConfig,
    Qwen4MoeTextGatedDeltaNet,
    torch_chunk_gated_delta_rule,
)
from transformers.utils import is_triton_available

from simpletuner.helpers.models.qwen4 import gated_delta
from simpletuner.helpers.models.qwen4.context_parallel import _linear_attention
from simpletuner.helpers.models.qwen4.gated_delta import chunk_gated_delta_rule
from simpletuner.helpers.training.kohaku_fa_cute import qwen4

requires_hopper = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0) and is_triton_available(),
    "Hopper and Triton",
)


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

    def test_fused_graph_shapes_and_saved_states(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(), patch.object(gated_delta, "_supports_fusion", return_value=True):
            q, k, v = torch.empty(2, 65, 8, 128, dtype=torch.bfloat16).split((2, 2, 4), dim=2)
            g = torch.empty(2, 65, 4)
            inputs = tuple(x.requires_grad_() for x in (q, k, v, g, g.bfloat16()))
            with patch.object(gated_delta, "_scan_buffers", wraps=gated_delta._scan_buffers) as buffers:
                with torch.no_grad():
                    inference = chunk_gated_delta_rule(*inputs)
                buffers.assert_not_called()
                output = chunk_gated_delta_rule(*inputs)
                buffers.assert_called_once()
            for result in (inference, output):
                self.assertEqual((result.shape, result.dtype), (v.shape, v.dtype))
            grads = torch.autograd.grad(output, inputs, torch.empty_like(output))
            for x, grad in zip(inputs, grads, strict=True):
                self.assertEqual((grad.shape, grad.dtype), (x.shape, x.dtype))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Requires BF16 CUDA")
    def test_cuda_bf16(self):
        self.compare(1025, 2, 128, 128, "cuda")
        with patch("simpletuner.helpers.models.qwen4.gated_delta.is_triton_available", return_value=False):
            self.compare(1025, 2, 128, 128, "cuda")

    @requires_hopper
    def test_batched_unit_lower_and_adjoint(self):
        torch.manual_seed(215)
        a = (torch.randn(9, 64, 64, device="cuda") * 0.03).requires_grad_()
        b = torch.randn(9, 128, 64, device="cuda").transpose(1, 2).requires_grad_()
        expected = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
        actual = gated_delta._blocked_solve(a, b, False)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(expected)
        torch.testing.assert_close(torch.autograd.grad(actual, (a, b), grad), torch.autograd.grad(expected, (a, b), grad))

    @requires_hopper
    def test_fused_packed_heads_and_training(self):
        torch.manual_seed(257)

        def run(*args):
            return chunk_gated_delta_rule(*args, kernels=qwen4)

        compiled = torch.compile(run, backend="aot_eager", fullgraph=True)
        for length, group, candidate in (
            (1, 2, run),
            (128, 1, run),
            (129, 2, lambda *xs: checkpoint(run, *xs, use_reentrant=False)),
            (193, 2, compiled),
        ):
            with self.subTest(length=length, group=group):
                heads = 2 * group
                packed = torch.randn(2, length, 4 + heads, 128, device="cuda", dtype=torch.bfloat16)
                q, k, v = packed.split((2, 2, heads), dim=2)
                g = -torch.rand(2, length, heads, device="cuda")
                beta = torch.rand_like(g, dtype=torch.bfloat16)
                if length == 129:
                    q[:, :3].zero_()
                    g[:, 7] = -40
                    beta = beta.float().repeat_interleave(2, dim=2)[:, :, ::2]
                    beta[:, 5] = 0
                inputs = tuple(x.requires_grad_() for x in (q, k, v, g, beta))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    with patch.object(gated_delta, "_supports_fusion", return_value=False):
                        expected = run(*inputs)
                    actual = candidate(*inputs)
                    with torch.no_grad():
                        inference = run(*inputs)
                self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(inference, expected, atol=0, rtol=0)
                grad = torch.randn_like(expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)
                )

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
