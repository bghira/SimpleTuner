"""Metal inference coverage for HDiT+ attention and feed-forward tiles."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from simpletuner.helpers.models.hdit_plus import transformer
from simpletuner.helpers.models.hdit_plus.mps_block import residual_mlp
from simpletuner.helpers.models.hdit_plus.mps_sdpa import dense_attention
from simpletuner.helpers.models.hdit_plus.mps_window import mps_rotary, mps_window_attention, project_window


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal shaders required")
class HDiTPlusMetalTests(unittest.TestCase):
    @torch.no_grad()
    def test_project_window_interleaves_heads_within_each_batch(self):
        grid = (6, 12)
        projection = nn.Linear(128, 128, bias=False, device="mps")
        q, k = torch.randn(2, 2, 2, 72, 64, device="mps", dtype=torch.bfloat16)
        v = torch.randn(2, 2, 72, 64, device="mps")
        attended = mps_window_attention(q, k, v, spatial_shape=grid, window_size=5)
        expected = projection(attended.transpose(1, 2).flatten(2))
        actual = project_window(q, k, v, grid, 5, projection)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        with projection.register_forward_hook(lambda *args: None):
            self.assertIsNone(project_window(q, k, v, grid, 5, projection))

    @torch.no_grad()
    def test_dense_partitions_and_masked_rows(self):
        q = torch.randn(2, 2, 16, 64)
        for keys in (64, 96, 768, 800):
            with self.subTest(keys=keys):
                k, v = torch.randn(2, 2, 2, keys, 64)
                mask = torch.zeros(2, 1, 1, keys, dtype=torch.bool)
                mask[0, :, :, ::3] = True
                mask[0, :, :, :64] = False
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                actual = dense_attention(q.to("mps"), k.to("mps"), v.to("mps"), mask.to("mps"))
                torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_text_attention_with_eight_and_sixteen_token_projection_tiles(self):
        attention = transformer.HDiTPlusAttention(128, 256).eval()
        context = torch.randn(2, 96, 256)
        mask = torch.ones(2, 1, 1, 96, dtype=torch.bool)
        mask[0, :, :, :32] = False
        mask[1, :, :, 11::2] = False
        for tokens in (16, 24):
            with self.subTest(tokens=tokens):
                hidden = torch.randn(2, tokens, 128)
                expected = attention.cpu()(hidden, context, mask=mask)
                actual = attention.to("mps")(hidden.to("mps"), context.to("mps"), mask=mask.to("mps"))
                torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_depth_mixer_keeps_split_text_attention(self):
        block = transformer.HDiTPlusBlock(128, 192, text_width=256, history_size=1).eval().to("mps")
        hidden = torch.randn(1, 64, 128, device="mps")
        time = torch.randn(1, 192, device="mps")
        context = torch.randn(1, 96, 256, device="mps")
        mask = torch.ones(1, 1, 1, 96, dtype=torch.bool, device="mps")
        with (
            patch.object(transformer, "dense_attention", wraps=dense_attention) as fused,
            patch.object(transformer, "split_attention", wraps=transformer.split_attention) as split,
        ):
            out = block(hidden, time, mps_rotary(8, 8, hidden.device), (8, 8), context, mask, history=(hidden,))
        self.assertTrue(torch.isfinite(out).all())
        fused.assert_not_called()
        split.assert_called_once()

    @torch.no_grad()
    def test_residual_mlp_preserves_projection_hooks(self):
        up = nn.Linear(128, 768, bias=False, device="mps")
        down = nn.Linear(384, 128, bias=False, device="mps")
        hidden, x = torch.randn(2, 2, 16, 128, device="mps")
        signal, gate = up(x).chunk(2, dim=-1)
        expected = hidden + down(signal * F.gelu(gate, approximate="tanh"))
        torch.testing.assert_close(residual_mlp(hidden, x, up, down), expected, atol=1e-5, rtol=1e-5)
        with up.register_forward_hook(lambda module, args, output: torch.zeros_like(output)):
            self.assertTrue(torch.equal(residual_mlp(hidden, x, up, down), hidden))
