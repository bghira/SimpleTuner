"""Training coverage for HDiT+ residual RMSNorm on Metal."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from simpletuner.helpers.models.hdit_plus import mps_block


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal shaders required")
class HDiTPlusBlockTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def test_geglu_backward_and_second_derivatives(self):
        for width in (128, 512):
            with self.subTest(width=width), torch.device("mps"):
                x = torch.randn(2, 37, 6 * width, requires_grad=True)
                upstream = torch.randn(2, 3 * width, 37).transpose(1, 2)
                signal, gate = x.chunk(2, -1)
                expected = signal * torch.nn.functional.gelu(gate, approximate="tanh")
                actual = mps_block.training_geglu(x)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                with patch.object(mps_block, "_block_shader", wraps=mps_block._block_shader) as shader:
                    grad = torch.autograd.grad(actual, x, upstream, retain_graph=True)[0]
                    shader.assert_called_once_with(width)
                ref = torch.autograd.grad(expected, x, upstream, create_graph=True)[0]
                torch.testing.assert_close(grad, ref, atol=1e-5, rtol=1e-5)
                first = torch.autograd.grad(actual, x, upstream, create_graph=True)[0]
                torch.testing.assert_close(torch.autograd.grad(first.sum(), x)[0], torch.autograd.grad(ref.sum(), x)[0])

    def test_residual_and_normalized_gradients(self):
        for batch, tokens, width, add, scaled in (
            (2, 64, 512, False, True),
            (2, 80, 512, True, False),
            (2, 256, 128, True, True),
            (2, 129, 256, True, True),
            (2, 517, 64, False, False),
            (1, 64, 512, False, True),
            (1, 256, 128, True, True),
            (1, 255, 256, True, False),
            (1, 513, 64, True, True),
            (1, 511, 128, True, True),
            (1, 512, 128, True, True),
        ):
            with self.subTest(batch=batch, tokens=tokens, width=width, add=add, scaled=scaled), torch.device("mps"):
                norm = nn.RMSNorm(width)
                x = torch.randn(batch, tokens, width)
                x[0, 0] = 0
                x.requires_grad_()
                update = torch.randn_like(x, requires_grad=True) if add else None
                modulation = torch.randn(batch, width, requires_grad=True) if scaled else None
                inputs = tuple(v for v in (x, update, norm.weight, modulation) if v is not None)
                residual = x + update if add else x
                normalized = norm(residual + 0 if add else residual)
                if scaled:
                    normalized = normalized * (1 + modulation[:, None])
                expected = residual, normalized
                actual = mps_block.residual_norm(x, update, norm, modulation)
                self.assertIs(actual[0].grad_fn, actual[1].grad_fn)
                upstream = tuple(torch.randn(batch, width, tokens).transpose(1, 2) for _ in actual)
                got = torch.autograd.grad(actual, inputs, upstream)
                ref = torch.autograd.grad(expected, inputs, upstream)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                for a, b in zip(got, ref):
                    torch.testing.assert_close(a, b, atol=5e-5, rtol=1e-4)

    def test_second_derivatives(self):
        with torch.device("mps"):
            norm = nn.RMSNorm(128)
            x, update = (torch.randn(2, 256, 128, requires_grad=True) for _ in range(2))
            modulation = torch.randn(2, 128, requires_grad=True)
            inputs = x, update, norm.weight, modulation
            upstream = torch.randn_like(x), torch.randn_like(x)

            def second(outputs):
                grads = torch.autograd.grad(outputs, inputs, upstream, create_graph=True)
                return torch.autograd.grad(sum(g.square().mean() for g in grads), inputs)

            actual = second(mps_block.residual_norm(x, update, norm, modulation))
            residual = x + update
            expected = second((residual, norm(residual) * (1 + modulation[:, None])))
            for got, ref in zip(actual, expected):
                torch.testing.assert_close(got, ref, atol=2e-5, rtol=1e-4)

    def test_hooks_and_unsupported_inputs_use_pytorch(self):
        with torch.device("mps"), patch.object(mps_block, "_training_norm_shader") as shader:
            x = torch.randn(2, 256, 128, requires_grad=True)
            norm = nn.RMSNorm(128)
            with norm.register_forward_hook(lambda module, args, out: out * 0.5):
                _, got = mps_block.residual_norm(x, None, norm)
            torch.testing.assert_close(got, norm(x) * 0.5)
            with norm.register_full_backward_hook(lambda module, gi, go: (gi[0] * 0.5,)):
                _, out = mps_block.residual_norm(x, None, norm)
                grad = torch.autograd.grad(out.sum(), x)[0]
            torch.testing.assert_close(grad, torch.autograd.grad(norm(x).sum(), x)[0] * 0.5)
            strided = torch.randn(2, 128, 256, requires_grad=True).transpose(1, 2)
            for value in (x[:1], strided, x.half(), x.detach()):
                layer = nn.RMSNorm(128, dtype=value.dtype)
                residual, got = mps_block.residual_norm(value, None, layer)
                self.assertEqual(residual.requires_grad, value.requires_grad)
                torch.testing.assert_close(got, layer(value))
            with torch.autocast("mps", dtype=torch.float16):
                _, got = mps_block.residual_norm(x, None, norm)
                torch.testing.assert_close(got, norm(x))
            shader.assert_not_called()
