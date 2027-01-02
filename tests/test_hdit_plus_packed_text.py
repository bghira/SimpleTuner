"""Compare the fixed-storage text path with masked HDiT+ attention."""

import unittest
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
