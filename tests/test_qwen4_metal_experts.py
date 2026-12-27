import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextConfig, Qwen4MoeTextExperts

from simpletuner.helpers.models.qwen4 import metal_experts
from simpletuner.helpers.models.qwen4.experts import install_expert_kernels
from simpletuner.helpers.models.qwen4.kernels import metal_enabled


@unittest.skipUnless(metal_enabled(), "requires Apple M3 or M5")
class Qwen4MetalExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(381)
        config = Qwen4MoeTextConfig(hidden_size=2048, moe_intermediate_size=512, num_experts=15, num_experts_per_tok=8)
        config._experts_implementation = "auto"
        m = Qwen4MoeTextExperts(config).to("mps", torch.bfloat16).requires_grad_(False)
        for weight in m.parameters():
            weight.normal_(std=weight.size(-1) ** -0.5)
        self.native = m.forward
        install_expert_kernels([SimpleNamespace(mlp=SimpleNamespace(experts=m))])
        self.experts = m
        self.x = torch.randn(2, 17, 2048, device="mps", dtype=torch.bfloat16).flatten(0, 1)
        self.weights = torch.randn(34, 8, device="mps").softmax(-1).bfloat16()
        # Empty expert 13, partial tiles, and exact tile boundaries.
        ids = torch.arange(8).repeat(34, 1)
        for i, rows in enumerate((1, 15, 16, 17, 32)):
            ids[:rows, i] = 8 + i
        ids[0, 5] = 14
        self.ids = ids.to("mps")

    def test_skewed_routes_and_checkpointed_adapter_gradients(self):
        x, ids, weights = self.x.requires_grad_(), self.ids, self.weights.requires_grad_()
        grad = torch.randn(2048, len(x), device="mps", dtype=x.dtype).T
        expected = self.native(x, ids, weights)
        native_dx, native_dw = torch.autograd.grad(expected, (x, weights), grad)
        with patch.object(metal_experts, "forward", wraps=metal_experts.forward) as run:
            with torch.no_grad():
                head_only = self.experts.eval()(x, ids, weights)
            out = checkpoint(self.experts.train(), x, ids, weights, use_reentrant=False)
            dx, dw = torch.autograd.grad(out, (x, weights), grad)
            self.assertGreaterEqual(run.call_count, 3)
        for actual, reference in ((head_only, expected), (out, expected), (dw, native_dw)):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertLess(((dx - native_dx).float().norm() / native_dx.float().norm()).item(), 0.005)

        # Isolate each route's gradient and sum in FP32 to avoid native BF16 scatter-add rounding.
        pairs = x.detach().repeat_interleave(8, dim=0).requires_grad_()
        routed = self.native(pairs, ids.reshape(-1, 1), weights.detach().reshape(-1, 1))
        (pair_grad,) = torch.autograd.grad(routed, pairs, grad.repeat_interleave(8, dim=0))
        reference = pair_grad.view(-1, 8, 2048).float().sum(1)
        torch.testing.assert_close(dx, reference.bfloat16(), rtol=0, atol=0)

    def test_unsupported_layouts_and_trainable_weights_keep_native_dispatch(self):
        x, ids, weights = self.x, self.ids, self.weights
        with patch.object(metal_experts, "forward", side_effect=AssertionError):
            for sample in (x.T.contiguous().T, x[:4], x.float()):
                args = sample, ids[: len(sample)], weights[: len(sample)]
                torch.testing.assert_close(self.experts(*args), self.native(*args))
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                torch.testing.assert_close(self.experts(x, ids, weights), self.native(x, ids, weights))
            self.experts.down_proj.requires_grad_(True)
            self.experts(x, ids, weights).sum().backward()
            self.assertIsNotNone(self.experts.down_proj.grad)
