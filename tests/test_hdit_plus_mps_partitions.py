"""Batch-one HDiT+ Metal projections and partitioned text attention."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from simpletuner.helpers.models.hdit_plus import mps_block, mps_sdpa, transformer


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal shaders required")
class HDiTPlusPartitionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_partitioned_gradients_with_trailing_rows(self):
        for tokens in (257, 517):
            with self.subTest(tokens=tokens):
                q = torch.randn(1, 2, tokens, 64, requires_grad=True)
                k = torch.randn(1, 2, 64, 64, requires_grad=True)
                v = torch.randn(1, 64, 2, 64).transpose(1, 2).requires_grad_()
                mask = torch.rand(1, 1, 1, 64) > 0.25
                upstream = torch.randn(1, 2, 64, tokens).transpose(-1, -2)
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                ref = torch.autograd.grad(expected, (q, k, v), upstream)
                gpu = tuple(x.detach().to("mps").requires_grad_() for x in (q, k, v))
                actual = mps_sdpa.train_dense_attention(*gpu, mask.to("mps"))
                grads = torch.autograd.grad(actual, gpu, upstream.to("mps"))
                self.assertTrue(grads[2].transpose(1, 2).is_contiguous())
                for result, want in zip((actual, *grads), (expected, *ref)):
                    torch.testing.assert_close(result.cpu(), want, atol=1e-5, rtol=1e-4)

    def test_projection_gradients_and_hooks(self):
        layer = torch.nn.Linear(128, 128, bias=False, device="mps")
        for shape in ((1, 128), (1, 257, 128)):
            with self.subTest(shape=shape):
                x = torch.randn(shape, device="mps", requires_grad=True)
                upstream = torch.randn_like(x.mT.contiguous()).mT
                inputs = x, layer.weight
                y = mps_block.training_projection(layer, x)
                ref = layer(x)
                torch.testing.assert_close(y, ref)
                for a, b in zip(torch.autograd.grad(y, inputs, upstream), torch.autograd.grad(ref, inputs, upstream)):
                    torch.testing.assert_close(a, b)
        with patch.object(mps_block._TrainProjection, "apply", wraps=mps_block._TrainProjection.apply) as project:
            mps_block.training_projection(layer, x)
            project.assert_called_once()
            project.reset_mock()
            with layer.register_forward_hook(lambda module, args, out: out + 1):
                torch.testing.assert_close(mps_block.training_projection(layer, x), layer(x))
            with layer.register_full_backward_hook(lambda module, inputs, outputs: None):
                mps_block.training_projection(layer, x)
            project.assert_not_called()

    def test_score_query_fusion_on_partial_grid(self):
        for keys in (768, 1025):
            with self.subTest(keys=keys):
                tokens = 1025
                q = torch.randn(1, 8, tokens, 64, requires_grad=True)
                k = torch.randn(1, 8, keys, 64, requires_grad=True)
                v = torch.randn(1, keys, 8, 64).transpose(1, 2).requires_grad_()
                upstream = torch.randn(1, 8, 64, tokens).transpose(-1, -2)
                mask = torch.rand(1, 1, 1, keys) > 0.25 if keys != tokens else None
                if mask is not None:
                    mask[..., 32:96] = False
                    mask[..., -64:] = False
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                ref = torch.autograd.grad(expected, (q, k, v), upstream)
                gpu = tuple(x.detach().to("mps").requires_grad_() for x in (q, k, v))
                output = mps_sdpa.train_dense_attention(*gpu, mask.to("mps") if mask is not None else None)
                grads = torch.autograd.grad(output, gpu, upstream.to("mps"))
                for a, b in zip((output, *grads), (expected, *ref)):
                    torch.testing.assert_close(a.cpu(), b, atol=1e-5, rtol=1e-4)

    def test_projected_geglu_partial_tiles(self):
        for tokens, width in ((1025, 512), (4100, 128)):
            with self.subTest(tokens=tokens, width=width):
                layer = torch.nn.Linear(width, 6 * width, bias=False, device="mps")
                down = torch.nn.Linear(3 * width, width, bias=False, device="mps")
                x = torch.randn(1, tokens, width, device="mps", requires_grad=True)
                skip = torch.randn_like(x, requires_grad=True)
                g = torch.randn(1, width, tokens, device="mps").transpose(1, 2) * 0.1

                def reference():
                    signal, gate = layer(x).chunk(2, -1)
                    return skip + down(signal * F.gelu(gate, approximate="tanh"))

                actual = mps_block.training_mlp(skip, x, layer, down)
                expected = reference()
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                params = skip, x, layer.weight, down.weight
                for a, b in zip(torch.autograd.grad(actual, params, g), torch.autograd.grad(expected, params, g)):
                    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
                with layer.register_forward_hook(lambda module, args, result: result + 1):
                    torch.testing.assert_close(mps_block.training_mlp(skip, x, layer, down), reference())

    def test_paired_projection_partial_rows(self):
        layer = torch.nn.Linear(512, 512, bias=False, device="mps")
        for tokens in (768, 1025, 1036):
            with self.subTest(tokens=tokens):
                x = torch.randn(1, tokens, 512, device="mps", requires_grad=True)
                upstream = torch.randn_like(x)
                params = (x, layer.weight)
                y = mps_block.training_projection(layer, x)
                expected = layer(x)
                grads = torch.autograd.grad(y, params, upstream)
                reference = torch.autograd.grad(expected, params, upstream)
                for a, b in zip((y, *grads), (expected, *reference)):
                    torch.testing.assert_close(a, b, atol=2e-4, rtol=1e-4)

    def test_shared_projections_and_split_weight_reduction(self):
        for tokens, width, shared in ((4100, 128, True), (1025, 512, True), (768, 512, False)):
            with self.subTest(tokens=tokens, width=width):
                layer = transformer.HDiTPlusAttention(width).to("mps")
                x = torch.randn(1, tokens, width, device="mps", requires_grad=True)
                q = x if shared else torch.randn(1, 1025, width, device="mps", requires_grad=True)
                projections = (layer.to_q, layer.to_k, layer.to_v)
                params = (x,) if shared else (q, x)
                params += tuple(projection.weight for projection in projections)
                outputs = mps_block.training_heads(layer, q, x)
                expected = tuple(proj(t) for proj, t in zip(projections, (q, x, x)))
                upstream = tuple(torch.randn_like(y.mT.contiguous()).mT * 0.1 for y in outputs)
                grads = torch.autograd.grad(outputs, params, upstream)
                reference = torch.autograd.grad(expected, params, upstream)
                for a, b in zip((*outputs, *grads), (*expected, *reference)):
                    torch.testing.assert_close(a, b, atol=2e-4, rtol=1e-4)
                with layer.to_k.register_forward_hook(lambda module, args, result: result + 1):
                    self.assertIsNone(mps_block.training_heads(layer, q, x))
                with layer.to_q.register_forward_hook(lambda module, args, result: result + 1):
                    self.assertIsNone(mps_block.training_heads(layer, q, x))

    def test_modulation_outer_product(self):
        for width in (128, 512):
            layer = torch.nn.Linear(384, width, bias=False, device="mps")
            x = torch.randn(1, 384, device="mps", requires_grad=True)
            g = torch.randn(1, width, device="mps")
            actual = torch.autograd.grad(mps_block.training_projection(layer, x), (x, layer.weight), g)
            expected = torch.autograd.grad(layer(x), (x, layer.weight), g)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)
