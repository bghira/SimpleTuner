"""Selection and cached launches for HDiT+ text attention on a full H100 SXM."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from simpletuner.helpers.training.kohaku_fa_cute import automatic_scaled_dot_product_attention, h100_image, h100_text


class TextPolicyTests(unittest.TestCase):
    def setUp(self):
        self.gpu = SimpleNamespace(
            name="NVIDIA H100 80GB HBM3", major=9, minor=0, multi_processor_count=132, total_memory=85_000_000_000
        )
        self.enterContext(patch.object(torch.cuda, "get_device_properties", return_value=self.gpu))

    def selected(self, mode="backward", *, heads=24, kv=None, mask=torch.bool, stride=(-1, 0, 0, 1), **changes):
        def layout(heads):
            return torch.bfloat16, (32, heads, -1, 64), (-8, -8, -8, 1), 16

        layouts = [layout(heads)] * 14
        layouts[1] = layouts[2] = layout(kv or heads)
        layouts[3] = (mask, (32, heads, -1, -1), stride, 16)
        args = dict(
            device=0,
            mode=mode,
            causal=False,
            layouts=layouts,
            configuration=(64, 64, 4, True, mode == "backward", True, True),
            kv_configuration=(64, 64, 4, True, True, True, True),
            vector=8,
            base_vector=8,
        )
        return h100_text.eligible(**(args | changes))

    def test_only_shared_boolean_key_masks(self):
        for mode in ("forward", "backward"):
            self.assertTrue(self.selected(mode, heads=6))
            self.assertTrue(self.selected(mode, heads=24))
            for change in (
                dict(heads=8),
                dict(kv=6),
                dict(causal=True),
                dict(mask=torch.int32),
                dict(stride=(-1, -1, 0, 1)),
                dict(stride=(-1, 0, -1, 1)),
                dict(stride=(-1, 0, 0, 0)),
                dict(vector=4),
                dict(base_vector=4),
            ):
                with self.subTest(mode=mode, change=change):
                    self.assertFalse(self.selected(mode, **change))
        self.gpu.multi_processor_count = 66
        self.assertFalse(self.selected())

    def test_specialization_leaves_the_original_masked_program_intact(self):
        original = SimpleNamespace(
            query=SimpleNamespace(key_padding=False), keyvalue=SimpleNamespace(masked=True, key_padding=False)
        )
        text = h100_text.text_tiles(original, "backward")
        self.assertTrue(original.keyvalue.masked)
        self.assertFalse(original.query.key_padding or original.keyvalue.key_padding)
        self.assertTrue(text.query.key_padding and text.keyvalue.key_padding)
        self.assertTrue(text.keyvalue.stage_statistics)
        self.assertFalse(text.keyvalue.masked)


@unittest.skipUnless(
    torch.cuda.is_available() and h100_image.is_full_h100(torch.cuda.get_device_properties(torch.cuda.current_device())),
    "Requires a full H100 SXM",
)
class TextAttentionTests(unittest.TestCase):
    def test_cached_lengths_and_hidden_gradients(self):
        from simpletuner.helpers.training.kohaku_fa_cute import kernels, native

        def reset():
            native.extension().clear_cache()
            kernels._compile_kernel.cache_clear()

        def projected(length):
            return torch.randn(1, length, 24, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)

        def attention(q, k, v, dout, mask, scale):
            inputs = [x.detach().requires_grad_() for x in (q, k, v)]
            out = automatic_scaled_dot_product_attention(*inputs, attn_mask=mask, scale=scale)
            return out.detach(), *torch.autograd.grad(out, inputs, dout)

        torch.manual_seed(432)
        reset()
        self.addCleanup(reset)
        cases = []
        for n, slots in ((191, 768), (192, 768), (193, 768), (256, 767), (257, 769), (4224, 768), (4225, 768)):
            i = torch.arange(slots, device="cuda")
            mask = ((i < 80) | ((i >= 256) & (i < 668)))[None, None, None]
            scale = {192: 0.0, 193: -0.125}.get(n, 0.125)
            cases.append((projected(n), projected(slots), projected(slots), projected(n), mask, scale))
        with patch.object(h100_text, "eligible", return_value=False):
            control = [attention(*args) for args in cases]
        reset()
        with patch.object(h100_text, "text_tiles", wraps=h100_text.text_tiles) as select:
            for args, expected in zip(cases, control, strict=True):
                actual = attention(*args)
                for got, ref in zip(actual, expected, strict=True):
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)
                for grad in actual[2:]:
                    self.assertEqual(grad.masked_select(~args[4].transpose(-1, -2)).count_nonzero().item(), 0)
            self.assertCountEqual([call.args[1] for call in select.call_args_list], ["forward", "backward"])
