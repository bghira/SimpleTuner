"""Compare the fixed-storage text path with masked HDiT+ attention."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from simpletuner.helpers.models.hdit_plus import packed_text, transformer
from simpletuner.helpers.training.kohaku_fa_cute import automatic_scaled_dot_product_attention


def _reference(q, k, v, starts, offsets, max_q, max_k):
    outputs = []
    for a, b, c, d in zip(starts[:-1], starts[1:], offsets[:-1], offsets[1:], strict=True):
        assert 0 < b - a <= max_q and 0 < d - c <= max_k
        z = F.scaled_dot_product_attention(q[a:b].transpose(0, 1), k[c:d].transpose(0, 1), v[c:d].transpose(0, 1))
        outputs.append(z.transpose(0, 1))
    return torch.cat(outputs)


class PackedTextTests(unittest.TestCase):
    def test_offsets_keep_order_and_constant_storage(self):
        text = torch.arange(12).reshape(3, 4, 1)
        mask = torch.tensor([[1, 0, 1, 0], [1, 1, 1, 1], [0, 0, 0, 1]], dtype=torch.bool)
        packed = packed_text.pack_text(text, mask)
        self.assertEqual(packed.offsets.tolist(), [0, 2, 6, 7, 10, 11, 15])
        self.assertEqual(packed.offsets.dtype, torch.int32)
        self.assertEqual(packed.values.flatten()[:7].tolist(), [0, 2, 4, 5, 6, 7, 11])
        self.assertEqual(packed.values.shape, packed_text.pack_text(text, torch.ones_like(mask)).values.shape)

    def _compare(self, device, dtype):
        torch.manual_seed(91)
        model = transformer.HDiTPlusTransformer2DModel(
            width_multiplier=1, base_widths=(64, 128, 128), local_depth=1, coarse_depth=1
        ).to(device=device, dtype=dtype)
        att = model.encoder[0].text_attention
        hidden = torch.randn(4, 64, 64, device=device, dtype=dtype, requires_grad=True)
        siglip = torch.randn(4, 3, 1152, device=device, dtype=dtype, requires_grad=True)
        umt5 = torch.randn(4, 5, 768, device=device, dtype=dtype, requires_grad=True)
        sm = torch.arange(3, device=device)[None] < torch.tensor([3, 1, 0, 0], device=device)[:, None]
        um = torch.arange(5, device=device)[None] < torch.tensor([5, 3, 5, 0], device=device)[:, None]
        grad = torch.randn_like(hidden)

        def evaluate():
            ctx, mask = model._context(hidden, siglip, sm, umt5, um)
            out = att(hidden, ctx, mask=mask)
            inputs = (
                hidden,
                siglip,
                umt5,
                model.null_text,
                *att.parameters(),
                *model.siglip_proj.parameters(),
                *model.umt5_proj.parameters(),
            )
            return (out, *torch.autograd.grad(out, inputs, grad))

        expected = evaluate()
        with patch.object(transformer, "use_packed_text", return_value=True):
            actual = evaluate()
        for a, e in zip(actual, expected, strict=True):
            if dtype == torch.float32:
                torch.testing.assert_close(a, e, atol=5e-6, rtol=1e-4)
            else:
                self.assertLess((a.float() - e.float()).norm().item(), 0.025 * e.float().norm().item() + 1e-6)
        self.assertEqual(actual[2][~sm].count_nonzero().item(), 0)
        self.assertEqual(actual[3][~um].count_nonzero().item(), 0)

    def test_padding_and_encoder_dropout_preserve_outputs_and_gradients(self):
        with patch.object(packed_text, "varlen_attn", _reference):
            self._compare("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), "Requires Hopper")
    def test_hopper_flash_gradients(self):
        self._compare("cuda", torch.bfloat16)

    def test_native_attention_and_cpu_are_unchanged(self):
        self.assertFalse(packed_text.use_packed_text(torch.zeros(1)))
        with patch.object(F, "scaled_dot_product_attention", automatic_scaled_dot_product_attention):
            self.assertFalse(packed_text.use_packed_text(torch.zeros(1, dtype=torch.bfloat16)))


class CompactedContextTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            encoder=[transformer.HDiTPlusBlock(64, 64, text_width=2)],
            coarse=[],
            decoder=[],
            local_width=384,
            width=1536,
            siglip_proj=torch.nn.Identity(),
            umt5_proj=torch.nn.Identity(),
            null_text=torch.full((1, 1, 2), -1.0, requires_grad=True),
        )
        self.model._can_compact_text = transformer.HDiTPlusTransformer2DModel._can_compact_text.__get__(self.model)

    def prepare(self, batch=32, length=16416, *, packed=True, both=True):
        hidden = torch.zeros(batch, 1, 384).expand(batch, length, -1)
        a = torch.arange(batch * 256 * 2, dtype=torch.float).view(batch, 256, 2).requires_grad_()
        b = torch.arange(batch * 512 * 2, dtype=torch.float).view(batch, 512, 2).requires_grad_()
        left, right = torch.zeros(batch, 256, dtype=torch.bool), torch.zeros(batch, 512, dtype=torch.bool)
        left[0, (7, 251)] = True
        right[0, (2, 511)] = True
        left[-1], right[-1] = True, True
        left[2] = True
        right[3] = True
        streams = (a, left, b, right) if both else (a, left, None, None)
        with patch.object(transformer, "use_packed_text", return_value=packed):
            result = transformer.HDiTPlusTransformer2DModel._context(self.model, hidden, *streams)
        if isinstance(result[0], packed_text.CompactedText):
            self.assertIsNone(result[1])
            result = result[0]
        return result, (a, left, b, right)

    def test_mask_order_null_and_gradients(self):
        (values, mask), (a, left, b, right) = self.prepare()
        self.assertEqual(values.shape, (32, 768, 2))
        self.assertEqual(mask.shape, (32, 1, 1, 768))
        expected = torch.cat((a[0, left[0]], b[0, right[0]]))
        torch.testing.assert_close(expected, values[0, :4])
        torch.testing.assert_close(values[1, :1], self.model.null_text[0])
        torch.testing.assert_close(values[-1], torch.cat((a[-1], b[-1])))
        self.assertEqual(mask[:, 0, 0].sum(1).tolist()[:4], [4, 1, 256, 512])
        self.assertTrue(mask[0, 0, 0, :4].all())
        self.assertFalse(mask[0, 0, 0, 4:].any())
        values.sum().backward()
        torch.testing.assert_close(a.grad, left[..., None].expand_as(a).float())
        torch.testing.assert_close(b.grad, right[..., None].expand_as(b).float())
        torch.testing.assert_close(self.model.null_text.grad, torch.full_like(self.model.null_text, 28))

    def test_qualified_lengths_and_fallbacks(self):
        for length in (768, 4096, 16384, 16896):
            (values, mask), _ = self.prepare(length=length)
            self.assertIsInstance(values, torch.Tensor)
            self.assertEqual(mask.shape[-1], 768)
        for kwargs in (dict(batch=4), dict(length=767), dict(length=16897), dict(both=False)):
            (values, mask), _ = self.prepare(**kwargs)
            self.assertIsInstance(values, packed_text.PackedText)
            self.assertIsNone(mask)
        (values, mask), _ = self.prepare(packed=False)
        self.assertTrue(mask[0, 0, 0, 7])
        self.assertFalse(mask[0, 0, 0, 0])
        self.assertEqual(values.shape, (32, 768, 2))
        with patch.object(transformer, "use_packed_text", return_value=True):
            empty, mask = transformer.HDiTPlusTransformer2DModel._context(
                self.model, torch.zeros(32, 1, 384), None, None, None, None
            )
        self.assertEqual(empty.shape, (32, 1, 2))
        self.assertIsNone(mask)

    def test_adapters_and_hooks_keep_the_existing_calls(self):
        layer = self.model.encoder[0].text_attention
        hidden = torch.zeros(32, 1, 384).expand(32, 768, -1)

        def check_fallback():
            with torch.no_grad(), patch.object(transformer, "use_packed_text", return_value=True):
                null, _ = transformer.HDiTPlusTransformer2DModel._context(self.model, hidden, None, None, None, None)
            self.assertIsInstance(null, torch.Tensor)
            self.assertIsInstance(self.prepare()[0][0], packed_text.PackedText)

        with layer.to_q.register_forward_hook(lambda *args: None):
            check_fallback()
        with layer.k_norm.register_forward_pre_hook(lambda *args: None):
            check_fallback()
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            check_fallback()
        self.assertTrue(self.model._can_compact_text(hidden))
        torch.nn.utils.parametrize.register_parametrization(layer.to_v, "weight", torch.nn.Identity())
        check_fallback()
        torch.nn.utils.parametrize.remove_parametrizations(layer.to_v, "weight")
        layer.to_out = torch.nn.Sequential(layer.to_out, torch.nn.Dropout())
        check_fallback()

    def test_projection_layout_and_gradients(self):
        torch.manual_seed(124)
        layer = transformer.HDiTPlusAttention(128, context_width=64)
        hidden = torch.randn(3, 29, 128, requires_grad=True)
        embeddings = torch.randn(3, 19, 64, requires_grad=True)
        valid = torch.rand(3, 19) > 0.4
        valid[:, 0] = True
        grad = torch.randn_like(hidden)

        def run(compact):
            if compact:
                text = packed_text.CompactedText(*transformer.compact_text_context(embeddings, valid))
                output = layer(hidden, text)
            else:
                output = layer(hidden, embeddings, mask=valid[:, None, None])
            return (output, *torch.autograd.grad(output, (hidden, embeddings, *layer.parameters()), grad))

        for actual, expected in zip(run(True), run(False), strict=True):
            torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-4)

    def test_null_teacher_is_broadcast_only_without_gradients(self):
        layer = transformer.HDiTPlusAttention(128, context_width=2)
        torch.manual_seed(97)
        x = torch.randn(32, 13, 128)
        hidden = torch.zeros(32, 1, 384).expand(32, 768, -1)

        def get_context():
            return transformer.HDiTPlusTransformer2DModel._context(self.model, hidden, None, None, None, None)[0]

        with patch.object(transformer, "use_packed_text", return_value=True):
            context = get_context()
            self.assertIsInstance(context, torch.Tensor)
            expected = layer(x, context)
            self.assertTrue(all(g is not None for g in torch.autograd.grad(expected.sum(), tuple(layer.parameters()))))
            with torch.no_grad():
                null = get_context()
                self.assertIsInstance(null, packed_text.NullText)
                torch.testing.assert_close(layer(x, null), expected)
                self.assertEqual(layer(x, null).stride(1), 0)
        with torch.no_grad(), patch.object(transformer, "use_packed_text", return_value=False):
            self.assertIsInstance(get_context(), torch.Tensor)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), "Requires Hopper")
    @torch.no_grad()
    def test_hopper_nonzero_null_projection(self):
        torch.manual_seed(187)
        with patch.object(F, "scaled_dot_product_attention", automatic_scaled_dot_product_attention):
            for width, length in ((384, 16416), (1536, 4104)):
                layer = transformer.HDiTPlusAttention(width, context_width=1536).cuda().bfloat16()
                x = torch.randn(32, length, width, device="cuda", dtype=torch.bfloat16)
                learned = torch.randn(1, 1, 1536, device="cuda", dtype=x.dtype).expand(32, 1, -1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    expected = layer(x, learned)
                    actual = layer(x, packed_text.NullText(learned))
                self.assertEqual(actual.stride(1), 0)
                self.assertTrue(torch.equal(expected, expected[:, :1].expand_as(expected)))
                v = layer.to_v(learned)
                reference = F.linear(v.double(), layer.to_out.weight.double())
                for value in (actual, expected):
                    residual = (value[:, :1].double() - reference).norm(dim=-1)
                    self.assertTrue(torch.all(residual <= 0.01 * reference.norm(dim=-1)))


class RepeatedTextTests(unittest.TestCase):
    def test_reuse_only_within_a_two_loop_teacher(self):
        torch.manual_seed(345)
        blocks = [transformer.HDiTPlusBlock(64, 64, text_width=16) for _ in range(16)]
        model = SimpleNamespace(coarse=blocks, config=SimpleNamespace(deep_cross_attention=False))
        prepare = transformer.HDiTPlusTransformer2DModel._coarse_text.__get__(model)
        values = torch.randn(2, 9, 16)
        text = packed_text.CompactedText(values, torch.rand(2, 1, 1, 9) > 0.3)
        self.assertIs(prepare(text, 2), text)
        with torch.no_grad():
            self.assertIs(prepare(text, 1), text)
            self.assertIs(prepare(text, 3), text)
            absent = packed_text.NullText(values[:, :1])
            self.assertIs(prepare(absent, 2), absent)
            with blocks[1].register_forward_pre_hook(lambda *args: None):
                self.assertIs(prepare(text, 2), text)
            saved = prepare(text, 2)
            self.assertIsInstance(saved, packed_text.CoarseText)
            self.assertEqual(len(saved.layers), 16)
            for block, projected in zip(blocks, saved.layers, strict=True):
                layer, query = block.text_attention, torch.randn(2, 7, 64)
                self.assertIs(projected.mask, text.mask)
                torch.testing.assert_close(layer(query, projected), layer(query, text), atol=0, rtol=0)
            blocks[1].text_attention.to_k.weight.zero_()
            values.add_(1)
            again = prepare(text, 2)
            self.assertFalse(again.layers[1].key.count_nonzero())
            self.assertFalse(torch.equal(again.layers[0].value, saved.layers[0].value))
            model.config.deep_cross_attention = True
            self.assertIs(prepare(text, 2), text)

    @torch.no_grad()
    def test_two_loop_teacher_reuses_projections_and_preserves_early_exit(self):
        from tests.test_hdit_plus import reference_neighborhood

        torch.manual_seed(912)
        model = transformer.HDiTPlusTransformer2DModel(
            width_multiplier=1, base_widths=(64, 64, 64), local_depth=1, coarse_depth=16, coarse_loops=2, patch_size=4
        )
        model.rgb_out.weight.normal_(std=0.01)
        inputs = (
            torch.randn(2, 3, 24, 32),
            torch.tensor([0.1, 0.7]),
            torch.randn(2, 256, 1152),
            torch.rand(2, 256) > 0.5,
            torch.randn(2, 512, 768),
            torch.rand(2, 512) > 0.5,
        )
        calls = {p: 0 for b in model.coarse for p in (b.text_attention.to_k, b.text_attention.to_v)}
        linear = torch.nn.Linear.forward

        def count_projection(layer, x):
            if layer in calls:
                calls[layer] += 1
            return linear(layer, x)

        # Exercise the same block and loop routing on a small CPU model.
        with (
            patch.object(transformer, "neighborhood_attention", reference_neighborhood),
            patch.object(transformer, "use_packed_text", return_value=True),
            patch.object(model, "_can_compact_text", return_value=True),
        ):
            states = {}
            with patch.object(model, "_coarse_text", lambda context, loops: context):
                expected = model(*inputs, hidden_states_buffer=states)
            with patch.object(torch.nn.Linear, "forward", count_projection):
                actual = model(*inputs)
                self.assertEqual(set(calls.values()), {1})
                tapped = model(*inputs, return_coarse_layer=5)
                self.assertEqual(set(calls.values()), {2})
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(tapped, states["layer_5"], rtol=0, atol=0)
