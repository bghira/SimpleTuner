"""Metal inference coverage for HDiT+ attention and feed-forward tiles."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from simpletuner.helpers.models.hdit_plus import mps, mps_sdpa, mps_window, transformer
from simpletuner.helpers.models.hdit_plus.mps_block import residual_mlp
from simpletuner.helpers.models.hdit_plus.mps_sdpa import dense_attention
from simpletuner.helpers.models.hdit_plus.mps_window import mps_rotary, mps_window_attention, project_window
from tests.test_hdit_plus import reference_neighborhood


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal shaders required")
class HDiTPlusMetalTests(unittest.TestCase):
    @torch.no_grad()
    def test_shifted_windows_match_masked_attention_at_edges(self):
        grid = (8, 12)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            inputs = torch.randn(3, 2, 96, 3, 64).transpose(2, 3)
        for dtype, window in ((torch.float16, 4), (torch.bfloat16, 7)):
            with self.subTest(dtype=dtype, window=window):
                q, k, v = inputs.to(dtype)
                expected = reference_neighborhood(q.float(), k.float(), v.float(), spatial_shape=grid, window_size=window)
                actual = mps_window_attention(q.to("mps"), k.to("mps"), v.to("mps"), spatial_shape=grid, window_size=window)
                self.assertEqual(actual.dtype, dtype)
                torch.testing.assert_close(actual.cpu().float(), expected, atol=1e-5, rtol=torch.finfo(dtype).eps)

    @torch.no_grad()
    def test_denoiser_with_padded_text_and_spatial_self_flow(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23)
            model = transformer.HDiTPlusTransformer2DModel(local_depth=1, coarse_depth=1).eval()
            nn.init.normal_(model.rgb_out.weight, std=0.01)
            nn.init.normal_(model.null_text)
            image = torch.randn(1, 3, 32, 64)
            siglip, umt5 = torch.randn(1, 256, 1152), torch.randn(1, 512, 768)
        spatial = torch.full((1, 1, 32, 64), 0.25)
        spatial[:, :, :, 32:] = 0.75
        for sigma, empty in ((torch.tensor([0.25]), False), (spatial, True)):
            with self.subTest(spatial=sigma.ndim == 4, empty=empty):
                sm = torch.arange(256)[None] < (0 if empty else 173)
                um = torch.arange(512)[None] < (0 if empty else 89)
                args = (image, sigma, siglip, sm, umt5, um)
                with patch.object(transformer, "neighborhood_attention", reference_neighborhood):
                    expected = model.cpu()(*args)
                self.assertGreater(expected.abs().max().item(), 0.01)
                with patch.object(mps, "query_attention", wraps=mps.query_attention) as paired:
                    actual = model.to("mps")(*(x.to("mps") for x in args))
                self.assertEqual(paired.call_count, 0 if sigma.ndim == 4 else 3)
                torch.testing.assert_close(actual.cpu(), expected, atol=2e-3, rtol=2e-3)

    def test_gradient_enabled_window_uses_differentiable_path(self):
        attention = transformer.HDiTPlusAttention(64).to("mps")
        hidden = torch.randn(1, 32, 64, device="mps", requires_grad=True)
        with patch.object(transformer, "neighborhood_attention", side_effect=lambda q, k, v, **kwargs: v) as window:
            attention(hidden, hidden, grid=(4, 8), window=3).sum().backward()
        window.assert_called_once()
        self.assertIsNotNone(hidden.grad)
        self.assertIsNotNone(attention.to_v.weight.grad)

    def test_spatial_self_flow_trains_with_metal_windows(self):
        block = transformer.HDiTPlusBlock(128, 192, window=5).to("mps")
        hidden = torch.randn(1, 35, 128, device="mps", requires_grad=True)
        pair = torch.randn(1, 2, 192, device="mps", requires_grad=True)
        select = torch.arange(35, device="mps").view(1, 35, 1) >= 17
        rotary = transformer._rotary(5, 7, hidden.device)
        with patch.object(mps_window, "mps_window_attention", wraps=mps_window_attention) as window:
            output = block(hidden, (pair, select), rotary, (5, 7))
            window.assert_called_once()
            output.square().mean().backward()
        self.assertTrue((pair.grad.norm(dim=-1) > 0).all())
        attention = block.attention
        for tensor in (hidden, attention.to_q.weight, attention.to_k.weight, attention.to_v.weight):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.norm().item(), 0)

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
            patch.object(mps_sdpa, "dense_attention", wraps=dense_attention) as fused,
            patch.object(mps_sdpa, "split_attention", wraps=mps_sdpa.split_attention) as split,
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
