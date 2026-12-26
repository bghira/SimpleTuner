import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

from simpletuner.helpers.models.qwen4 import metal_norm
from simpletuner.helpers.models.qwen4.kernels import metal_enabled


class Qwen4GroupedNormTests(unittest.TestCase):
    def test_install_only_replaces_matching_norms_and_keeps_weights(self):
        layers = torch.nn.ModuleList(
            [
                Qwen4MoeTextRMSNorm(4096, group_size=2048),
                Qwen4MoeTextRMSNorm(4096, group_size=2048, eps=1e-5),
                Qwen4MoeTextRMSNorm(4096, group_size=1024),
                Qwen4MoeTextRMSNorm(4096),
            ]
        )
        keys = list(layers.state_dict())
        metal_norm.install_grouped_norms(layers)
        self.assertEqual(list(layers.state_dict()), keys)
        self.assertEqual([i for i, m in enumerate(layers) if "forward" in vars(m)], [0])
        x = torch.randn(2, 3, 4096, requires_grad=True)
        with patch.object(metal_norm, "_run", side_effect=AssertionError):
            torch.testing.assert_close(layers[0](x), Qwen4MoeTextRMSNorm.forward(layers[0], x))
            layers[0](x).sum().backward()
        self.assertIsNotNone(layers[0].weight.grad)

    @unittest.skipUnless(metal_enabled(), "requires Apple M3 or M5")
    def test_frozen_grouped_norm_and_input_gradient(self):
        torch.manual_seed(412)
        for streams in (1, 4):
            width = streams * 2048
            m = Qwen4MoeTextRMSNorm(width, group_size=2048).to("mps", torch.bfloat16).requires_grad_(False)
            m.weight.normal_(std=0.6)
            metal_norm.install_grouped_norms(m)
            x = torch.randn(2, 256 // streams + 1, width, device="mps", dtype=torch.bfloat16)
            x[0, 0].zero_()
            x[1, 1].mul_(1e-4)
            x.requires_grad_()
            grad = torch.randn_like(x.transpose(1, 2).contiguous()).transpose(1, 2)
            expected = Qwen4MoeTextRMSNorm.forward(m, x)
            (dx,) = torch.autograd.grad(expected, x, grad)
            with patch.object(metal_norm, "_run", wraps=metal_norm._run) as run:
                with torch.no_grad():
                    y = m.eval()(x)
                output = checkpoint(m.train(), x, use_reentrant=False)
                (actual,) = torch.autograd.grad(output, x, grad)
                self.assertGreaterEqual(run.call_count, 3)
            for a in (y, output):
                torch.testing.assert_close(a, expected, rtol=0, atol=0)
            self.assertEqual(actual.dtype, dx.dtype)
            self.assertLess(((actual - dx).float().norm() / dx.float().norm()).item(), 2e-4)

    @unittest.skipUnless(metal_enabled(), "requires Apple M3 or M5")
    def test_trainable_weight_and_unsupported_layouts_use_native_norm(self):
        m = Qwen4MoeTextRMSNorm(2048, group_size=2048).to("mps", torch.bfloat16)
        metal_norm.install_grouped_norms(m)
        x = torch.randn(2, 257, 2048, device="mps", dtype=torch.bfloat16)
        with patch.object(metal_norm, "_run", side_effect=AssertionError):
            m(x).sum().backward()
            self.assertIsNotNone(m.weight.grad)
            m.requires_grad_(False)
            for sample in (x.transpose(0, 1), x.float(), x[0, :3]):
                torch.testing.assert_close(m(sample), Qwen4MoeTextRMSNorm.forward(m, sample))
            with self.assertRaisesRegex(RuntimeError, "cannot reshape"):
                m(x[:, :0])
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                torch.testing.assert_close(m(x), Qwen4MoeTextRMSNorm.forward(m, x))
