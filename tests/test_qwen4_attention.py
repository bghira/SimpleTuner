import os
import unittest
from unittest.mock import Mock, patch

import torch
from transformers.masking_utils import build_selection_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextConfig,
    select_compression_indices,
)

from simpletuner.helpers.models.qwen4 import indexed_attention as tiled


class Qwen4IndexedAttentionTests(unittest.TestCase):
    def attention(self, length, device="cpu", dtype=torch.float32):
        torch.manual_seed(42)
        config = Qwen4MoeTextConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            indexer_n_heads=4,
            indexer_head_dim=16,
            indexer_budget=8,
            indexer_compress_ratio=4,
            attention_dropout=0.0,
        )
        config._attn_implementation = "sdpa"
        module = Qwen4MoeTextAttention(config, 0).to(device=device, dtype=dtype)
        hidden = torch.randn(2, length, 64, device=device, dtype=dtype, requires_grad=True)
        angles = torch.randn(2, length, 8, device=device, dtype=dtype)
        counts = torch.arange(length + 1, device=device).repeat(2, 1)
        counts[1].clamp_(max=length - 5)
        return module, hidden, (angles.cos(), angles.sin()), counts

    def compare(self, length, device="cpu", dtype=torch.float32):
        module, hidden, positions, counts = self.attention(length, device, dtype)
        params = [hidden, *module.parameters()]
        ref = module(hidden, positions, counts)[0]
        grad = torch.randn_like(ref)
        expected = torch.autograd.grad(ref, params, grad, allow_unused=True)
        saved = []
        with (
            patch.object(tiled, "QUERY_TILE", 16),
            patch.object(tiled, "_selection_mask", wraps=tiled._selection_mask) as masks,
            torch.autograd.graph.saved_tensors_hooks(lambda x: saved.append(x.shape) or x, lambda x: x),
        ):
            actual = tiled.tiled_attention(module, hidden, positions, counts)[0]
            grads = torch.autograd.grad(actual, params, grad, allow_unused=True)
        self.assertTrue(masks.called)
        self.assertTrue(all(call.args[0].shape[1] <= 16 for call in masks.call_args_list))
        self.assertFalse(any(len(shape) == 4 and shape[-2:] == (length, length) for shape in saved))
        tol = 1e-5 if dtype == torch.float32 else 0.02
        torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)
        for actual_grad, ref_grad in zip(grads, expected, strict=True):
            torch.testing.assert_close(actual_grad, ref_grad, atol=tol, rtol=tol)

    def test_gqa_partial_groups_padding_and_backward_replay(self):
        for length in (33, 47, 48):
            with self.subTest(length=length):
                self.compare(length)

    def test_no_index_projection_when_only_partial_group_exceeds_budget(self):
        module, hidden, positions, counts = self.attention(35)
        module.indexer.token_budget = 32
        counts[1] = torch.nn.functional.pad((torch.arange(35) % 3 != 0).cumsum(0), (1, 0))
        expected = module(hidden, positions, counts)[0]
        with patch.object(tiled, "QUERY_TILE", 16), patch.object(tiled, "_index_projections") as project:
            actual = tiled.tiled_attention(module, hidden, positions, counts)[0]
            grads = torch.autograd.grad(actual.sum(), hidden)
            project.assert_not_called()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(grads, torch.autograd.grad(expected.sum(), hidden))

    def test_packed_attention_batches_tiles_without_changing_visibility_or_gradients(self):
        module, hidden, positions, counts = self.attention(47)
        module.indexer.token_budget = 16
        counts[1] = torch.nn.functional.pad((torch.arange(47) % 5 != 1).cumsum(0), (1, 0))
        params = [hidden, *module.parameters()]
        grad = torch.randn_like(hidden)
        expected = module(hidden, positions, counts)[0]
        gradients = torch.autograd.grad(expected, params, grad, allow_unused=True)

        def reference(q, k, v, groups, valid, mapping, *, group_size, scale):
            mask = tiled._selection_mask(groups, valid, mapping, group_size, k.shape[-2])
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask.unsqueeze(1), scale=scale, enable_gqa=True
            )

        for limit in (47, 46):
            packed = Mock(side_effect=reference)
            with (
                self.subTest(limit=limit),
                patch.object(tiled, "QUERY_TILE", 16),
                patch.object(tiled, "MAX_PACKED_LENGTH", limit),
                patch.object(tiled, "_packed_backend", return_value=packed),
                patch.object(tiled, "_select_groups", wraps=tiled._select_groups) as select,
            ):
                actual = tiled.tiled_attention(module, hidden, positions, counts)[0]
                self.assertEqual(select.call_count, 2)  # First tile is entirely inside the budget.
                self.assertEqual(
                    [call.args[0].shape[-2] for call in packed.call_args_list], [47] if limit == 47 else [16, 16, 15]
                )
                actual_grads = torch.autograd.grad(actual, params, grad, allow_unused=True)
                if limit == 47:
                    packed.assert_called_once()
                    self.assertEqual(select.call_count, 2)
                else:
                    self.assertGreater(packed.call_count, 3)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                for g, ref in zip(actual_grads, gradients, strict=True):
                    torch.testing.assert_close(g, ref, rtol=1e-5, atol=1e-5)

    def test_group_mask_with_holes_ties_and_causal_tails(self):
        torch.manual_seed(1)
        length = 2113
        counts = torch.randint(0, 2, (3, length)).cumsum(1)
        counts[0] = torch.arange(1, length + 1)
        counts[2].zero_()
        counts = torch.nn.functional.pad(counts, (1, 0))
        positions = tiled._token_positions(counts)
        for size, budget in ((2, 16), (4, 2048), (8, 32)):
            for start, stop in ((0, 9), (497, 513), (2097, length)):
                with self.subTest(size=size, start=start):
                    scores = torch.randint(0, 4, (3, stop - start, -(-length // size))).float()
                    expected = select_compression_indices(scores, counts[:, : stop + 1], budget, size)
                    groups, valid = tiled._select_groups(scores, counts[:, start : stop + 1], budget, size)
                    mask = tiled._selection_mask(groups, valid, positions, size, stop)
                    torch.testing.assert_close(mask, build_selection_mask(expected, stop))

    @unittest.skipUnless(torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1", "Requires Triton execution")
    def test_fused_group_expansion(self):
        from simpletuner.helpers.models.qwen4.selection_mask import selection_mask

        device = "cuda" if torch.cuda.is_available() else "cpu"
        counts = torch.tensor([[0, 1, 3, 5], [7, 256, 2048, 2051]], device=device)
        positions = torch.arange(2051, device=device, dtype=torch.int32).repeat(2, 1)
        positions[1] += 2
        groups = torch.arange(512, device=device).expand(2, 4, -1)
        groups = groups.masked_fill(groups >= counts[..., None] // 4, -1)
        groups[:, :, 2] = -1
        actual = selection_mask(groups, counts, positions, 4, 2053)
        rank = torch.arange(2053, device=device).repeat(2, 1)
        rank[1] -= 2
        expected = (rank[:, None, :] < counts[..., None]) & (rank[:, None, :] >= 0) & (rank[:, None, :] // 4 != 2)
        torch.testing.assert_close(actual, expected)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() in ((9, 0), (10, 0), (10, 3)),
        "Hopper or datacenter Blackwell required",
    )
    def test_indexed_cute_skips_dense_masks_and_matches_dense_backward(self):
        from simpletuner.helpers.training import kohaku_fa_cute as cute

        module, hidden, positions, counts = self.attention(579, "cuda", torch.bfloat16)
        args = module, hidden, positions, counts
        params = [hidden, *module.parameters()]
        grad = torch.randn_like(hidden)

        # The same CuTe kernels with dense boolean masks are the rounding reference.
        def dense(q, k, v, groups, valid, mapping, *, group_size, scale):
            mask = tiled._selection_mask(groups, valid, mapping, group_size, k.shape[-2])
            return cute.attention(q, k, v, mask=mask.unsqueeze(1), scale=scale)

        def step():
            out = tiled.tiled_attention(*args)[0]
            return out, *torch.autograd.grad(out, params, grad, allow_unused=True)

        with patch.object(torch.nn.functional, "scaled_dot_product_attention", cute.scaled_dot_product_attention):
            with patch.object(cute, "indexed_attention", side_effect=dense) as calls:
                expected = step()
                calls.assert_called_once()
            for backend in (cute.scaled_dot_product_attention, cute.automatic_scaled_dot_product_attention):
                with (
                    patch.object(torch.nn.functional, "scaled_dot_product_attention", backend),
                    patch.object(tiled, "_selection_mask", side_effect=AssertionError("dense mask allocated")),
                ):
                    actual = step()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_mixed_precision(self):
        self.compare(47, "cuda", torch.float16)
