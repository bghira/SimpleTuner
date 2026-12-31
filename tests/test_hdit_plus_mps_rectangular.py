"""Check the incomplete Metal attention tiles used by rectangular HDiT+ grids."""

import unittest

import torch
import torch.nn.functional as F

from simpletuner.helpers.models.hdit_plus import mps_sdpa, transformer


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal shaders required")
class HDiTPlusRectangularAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_incomplete_image_and_text_tiles(self):
        for queries, keys in ((260, 260), (260, 768), (1025, 1025), (1036, 1036), (1025, 768), (4100, 768)):
            with self.subTest(queries=queries, keys=keys):
                q = torch.randn(2, 2, queries, 64, requires_grad=True)
                k = torch.randn(2, 2, keys, 64, requires_grad=True)
                v = torch.randn(2, keys, 2, 64).transpose(1, 2).requires_grad_()
                mask = None
                if queries != keys:
                    mask = torch.zeros(2, 1, 1, keys, dtype=torch.bool)
                    mask[0, ..., 1::3] = True
                upstream = torch.randn(2, 2, 64, queries).transpose(-1, -2)
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                reference = torch.autograd.grad(expected, (q, k, v), upstream)
                inputs = tuple(t.detach().to("mps").requires_grad_() for t in (q, k, v))
                output = mps_sdpa.train_dense_attention(*inputs, mask.to("mps") if mask is not None else None)
                self.assertIsNotNone(output)
                self.assertTrue(output.transpose(1, 2).is_contiguous())
                grads = torch.autograd.grad(output, inputs, upstream.to("mps"))
                for actual, want in zip((output, *grads), (expected, *reference)):
                    torch.testing.assert_close(actual.cpu(), want, atol=1e-5, rtol=1e-4)

    def test_text_attention_device_round_trip(self):
        layer = transformer.HDiTPlusAttention(128)
        hidden = torch.randn(1, 1025, 128)
        context = torch.randn(1, 768, 128)
        mask = torch.rand(1, 1, 1, 768) > 0.25
        upstream = torch.randn_like(hidden)

        def run(device):
            layer.to(device)
            x, c = (t.to(device).requires_grad_() for t in (hidden, context))
            output = layer(x, c, mask=mask.to(device))
            grads = torch.autograd.grad(output, (x, c, *layer.parameters()), upstream.to(device))
            return tuple(t.detach().cpu() for t in (output, *grads))

        reference = run("cpu")
        for device in ("mps", "cpu", "mps"):
            with self.subTest(device=device):
                for actual, want in zip(run(device), reference):
                    torch.testing.assert_close(actual, want, atol=2e-4, rtol=1e-3)
