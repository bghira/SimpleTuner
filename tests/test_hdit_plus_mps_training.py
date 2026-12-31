"""Gradient coverage for the HDiT+ Metal attention kernels."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from simpletuner.helpers.models.hdit_plus import mps_sdpa, mps_window, transformer
from tests.test_hdit_plus import reference_neighborhood


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal shaders required")
class HDiTPlusMetalTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def test_dense_attention_and_vjps(self):
        for heads, queries, keys in (
            (8, 64, 64), (8, 64, 768), (2, 256, 768), (1, 16, 32),
            (2, 48, 128), (2, 48, 256), (2, 48, 512), (2, 48, 1024),
        ):
            with self.subTest(heads=heads, queries=queries, keys=keys), torch.device("mps"):
                q = torch.randn(2, heads, queries, 64, requires_grad=True)
                k = torch.randn(2, heads, keys, 64, requires_grad=True)
                v = torch.randn(2, keys, heads, 64).transpose(1, 2).requires_grad_()
                mask = None
                if queries != keys:
                    mask = torch.zeros(2, 1, 1, keys, dtype=torch.bool)
                    mask[0, :, :, 1::3] = True
                actual = mps_sdpa.train_dense_attention(q, k, v, mask)
                self.assertIsNotNone(actual)
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                upstream = torch.randn(2, heads, 64, queries).transpose(-1, -2)
                got = torch.autograd.grad(actual, (q, k, v), upstream)
                ref = torch.autograd.grad(expected, (q, k, v), upstream)
                self.assertTrue(actual.transpose(1, 2).is_contiguous())
                self.assertTrue(got[2].transpose(1, 2).is_contiguous())
                for a, b in zip((actual, *got), (expected, *ref)):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    def test_dense_training_dispatch_and_layouts(self):
        with torch.device("mps"):
            attention = transformer.HDiTPlusAttention(128)
            hidden = torch.randn(1, 32, 128, requires_grad=True)
            context = torch.randn(1, 64, 128, requires_grad=True)
            mask = torch.rand(1, 1, 1, 128) > 0.25
            with patch.object(mps_sdpa, "_training_shader", wraps=mps_sdpa._training_shader) as shader:
                actual = attention(hidden, context, mask=mask[..., :64])
                shader.assert_called_once_with(64)
                shader.reset_mock()
                with patch.object(attention, "_fuse_training", False):
                    expected = attention(hidden, context, mask=mask[..., :64])
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                for x, y, m in (
                    (hidden[:, :-1], context, None),
                    (hidden, context[:, :-1], None),
                    (hidden, context, mask[..., ::2]),
                    (hidden, context, mask[..., :64].float()),
                ):
                    actual = attention(x, y, mask=m)
                    with patch.object(attention, "_fuse_training", False):
                        expected = attention(x, y, mask=m)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                with attention.to_v.register_forward_hook(lambda _, args, v: v.mT.contiguous().mT):
                    actual = attention(hidden, context)
                    with patch.object(attention, "_fuse_training", False):
                        expected = attention(hidden, context)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
                    attention(hidden, context)
                    sdpa.assert_called_once()
                shader.assert_not_called()

    def test_image_attention_backward_tiles(self):
        for tokens in (1032, 1040, 1056):
            with self.subTest(tokens=tokens):
                q, k = (torch.randn(2, 2, tokens, 64, requires_grad=True) for _ in range(2))
                v = torch.randn(2, tokens, 2, 64).transpose(1, 2).requires_grad_()
                inputs = q, k, v
                gpu = tuple(x.detach().to("mps").requires_grad_() for x in inputs)
                upstream = torch.randn(2, 2, 64, tokens).transpose(-1, -2)
                expected = ((q @ k.mT) * 0.125).softmax(-1) @ v
                ref = torch.autograd.grad(expected, inputs, upstream)
                with patch.object(mps_sdpa, "_score_backward_shader", wraps=mps_sdpa._score_backward_shader) as shader:
                    actual = mps_sdpa.train_dense_attention(*gpu, None)
                    got = torch.autograd.grad(actual, gpu, upstream.to("mps"))
                    shader.assert_called_once()
                for a, b in zip((actual, *got), (expected, *ref)):
                    torch.testing.assert_close(a.cpu(), b, atol=1e-5, rtol=1e-5)

    def test_long_image_attention_guards(self):
        with torch.device("mps"):
            q, k = (torch.randn(1, 2, 1040, 64, requires_grad=True) for _ in range(2))
            v = torch.randn(1, 1040, 2, 64).transpose(1, 2)
            mask = torch.ones(1, 1, 1, 1040, dtype=torch.bool)
            self.assertIsNone(mps_sdpa.train_dense_attention(q, k, v, mask))
            self.assertIsNone(mps_sdpa.train_dense_attention(q, k, v.contiguous(), None))
            self.assertIsNone(mps_sdpa.train_dense_attention(q[:, :, :1024].contiguous(), k, v, None))
            self.assertIsNone(mps_sdpa.train_dense_attention(q.detach(), k.detach(), v, None))
            self.assertIsNone(mps_sdpa.train_dense_attention(q.half(), k.half(), v.half(), None))
            self.assertIsNone(mps_sdpa.train_dense_attention(q.cpu(), k.cpu(), v.cpu(), None))

    def test_dense_second_derivatives(self):
        with torch.device("mps"):
            q, k = (torch.randn(1, 2, 32, 64, requires_grad=True) for _ in range(2))
            v = torch.randn(1, 32, 2, 64).transpose(1, 2).requires_grad_()
            mask = torch.rand(1, 1, 1, 32) > 0.5
            upstream = torch.randn_like(q)

            def second(out):
                grads = torch.autograd.grad(out, (q, k, v), upstream, create_graph=True)
                return torch.autograd.grad(sum(g.square().mean() for g in grads), (q, k, v))

            actual = second(mps_sdpa.train_dense_attention(q, k, v, mask))
            expected = second(F.scaled_dot_product_attention(q, k, v, attn_mask=mask))
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_qk_rotary_and_strided_key_gradients(self):
        for heads, queries, keys, windowed in ((8, 64, 768, False), (2, 35, 35, True), (1, 36, 36, False)):
            with self.subTest(heads=heads, queries=queries, keys=keys):
                rotary = transformer._rotary(1, queries, torch.device("mps")) if queries == keys else None
                q, k = (torch.randn(2, n, heads * 64, device="mps") for n in (queries, keys))
                k[0, 0] = 0
                k[0, 1] *= 1e-5
                wq, wk = (torch.randn(64, device="mps") for _ in range(2))
                inputs = tuple(x.requires_grad_() for x in (q, k, wq, wk))
                actual = mps_window.mps_prepare_qk(*inputs, rotary, windowed=windowed)
                expected = []
                for x, weight in ((q, wq), (k, wk)):
                    y = F.rms_norm(x.unflatten(-1, (heads, 64)).transpose(1, 2), (64,), weight)
                    if rotary is not None:
                        y = transformer._rotate(y, rotary)
                    expected.append(y.bfloat16() if windowed else y)
                gq = torch.randn_like(actual[0])
                gk = torch.randn(2, heads, 64, keys, device="mps", dtype=gq.dtype).transpose(-1, -2)
                for got, ref in zip(actual, expected):
                    torch.testing.assert_close(got, ref)
                grad = torch.autograd.grad(actual, inputs, (gq, gk))
                ref_grad = torch.autograd.grad(expected, inputs, (gq, gk))
                for got, ref in zip(grad, ref_grad):
                    torch.testing.assert_close(got, ref, atol=2e-4, rtol=1e-4)

    def test_window_gradients_at_shifted_boundaries(self):
        for height, width, window in ((16, 16, 5), (20, 20, 5), (5, 5, 5), (5, 9, 4), (3, 4, 1)):
            with self.subTest(height=height, width=width, window=window), torch.device("mps"):
                tokens = height * width
                q, k = (torch.randn(1, 2, tokens, 64, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
                v = torch.randn(1, tokens, 2, 64).transpose(1, 2).requires_grad_()
                options = dict(spatial_shape=(height, width), window_size=window)
                actual = mps_window.mps_window_attention(q, k, v, **options)
                expected = reference_neighborhood(q, k, v.bfloat16(), **options).float()
                grad = torch.randn_like(v)
                grads = torch.autograd.grad(actual, (q, k, v), grad)
                refs = torch.autograd.grad(expected, (q, k, v), grad)
                for got, ref in zip((actual, *grads), (expected, *refs)):
                    torch.testing.assert_close(got, ref, atol=2e-5, rtol=8e-3)

    def test_norm_hooks_autocast_and_opt_out(self):
        attention = transformer.HDiTPlusAttention(128).to("mps")
        hidden = torch.randn(2, 35, 128, device="mps", requires_grad=True)
        upstream = torch.randn_like(hidden)

        def run():
            out = attention(hidden, hidden)
            return out, *torch.autograd.grad(out, (hidden, *attention.parameters()), upstream)

        def compare():
            with patch.object(attention, "_fuse_training", False):
                expected = run()
            for got, ref in zip(run(), expected):
                torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)

        with patch.object(transformer, "mps_prepare_qk", wraps=mps_window.mps_prepare_qk) as prepare:
            compare()
            prepare.assert_called_once()
            prepare.reset_mock()
            with attention.q_norm.register_forward_hook(lambda module, args, out: out * 0.5):
                compare()
            with attention.k_norm.register_full_backward_hook(lambda module, gi, go: (gi[0] * 0.5,)):
                compare()
            with torch.autocast("mps", dtype=torch.float16):
                compare()
            prepare.assert_not_called()

    def test_higher_order_window_gradients(self):
        with torch.device("mps"):
            inputs = tuple(torch.randn(1, 1, 35, 64, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
            upstream = torch.randn_like(inputs[0])

            def derivatives(attend):
                out = attend(*inputs, spatial_shape=(5, 7), window_size=5)
                grads = torch.autograd.grad(out, inputs, upstream, create_graph=True)
                return torch.autograd.grad(sum(g.float().square().mean() for g in grads), inputs)

            actual = derivatives(mps_window.mps_window_attention)
            expected = derivatives(reference_neighborhood)
            for got, ref in zip(actual, expected):
                torch.testing.assert_close(got, ref, atol=2e-5, rtol=8e-3)
