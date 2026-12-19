import os
import unittest
from unittest.mock import patch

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
                    mask = tiled._selection_mask(scores, counts[:, start : stop + 1], positions, budget, size, stop)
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

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_mixed_precision(self):
        self.compare(47, "cuda", torch.float16)
