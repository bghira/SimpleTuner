import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from simpletuner.helpers.models.qwen4 import gated_delta, kernels, metal_conv, metal_delta
from simpletuner.helpers.models.qwen4.context_parallel import install_linear_attention


class MetalDeltaDispatchTests(unittest.TestCase):
    def test_other_devices_and_compiled_graphs_keep_native_dispatch(self):
        x = SimpleNamespace(is_mps=True)
        with patch.object(kernels, "metal_enabled", return_value=False):
            self.assertFalse(gated_delta.use_metal_delta(x, 128, 128))
            self.assertIsNone(kernels.metal_conv_kernel(x, None))
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            self.assertFalse(gated_delta.use_metal_delta(x, 128, 128))
            self.assertIsNone(kernels.metal_conv_kernel(x, None))
        self.assertFalse(gated_delta.use_metal_delta(x, 64, 128))

    def test_vector_alignment_for_contiguous_slices(self):
        x = torch.arange(32)
        aligned = x[4:]
        self.assertIs(kernels.metal_contiguous(aligned), aligned)
        for view in (x[1:], x[1::2], x.view(4, 8).T):
            packed = kernels.metal_contiguous(view)
            self.assertEqual(packed.storage_offset() % 4, 0)
            self.assertTrue(packed.is_contiguous())
            torch.testing.assert_close(packed, view)


    def test_metal_family_gates_m3_and_m5_only(self):
        for name, expected in (
            ("Apple M3 Max", "m3"),
            ("Apple M5 Pro", "m5"),
            ("Apple M4 Max", None),
            ("Apple M2 Ultra", None),
        ):
            kernels.metal_family.cache_clear()
            with (
                patch.object(torch.backends.mps, "is_available", return_value=True),
                patch.object(torch.backends.mps, "get_name", return_value=name),
            ):
                self.assertEqual(kernels.metal_family(), expected)
                self.assertEqual(kernels.metal_enabled(), expected is not None)
                self.assertEqual(kernels.metal_is_m5(), expected == "m5")
        kernels.metal_family.cache_clear()


@unittest.skipUnless(kernels.metal_enabled(), "requires Apple M3 or M5")
class MetalDeltaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(49)

    def test_grouped_delta_and_all_gradients_against_fp32(self):
        for length, key_heads, value_heads, dtype in (
            (1, 4, 4, torch.float32),
            (65, 2, 4, torch.float32),
            (211, 2, 4, torch.bfloat16),
            (33, 8, 16, torch.bfloat16),
        ):
            with self.subTest(length=length, value_heads=value_heads):

                def sample(n):
                    return torch.randn(2, n, length, 128, device="mps", dtype=dtype).transpose(1, 2)

                q, k, v = sample(key_heads), sample(key_heads), sample(value_heads)
                g = -torch.rand(2, length, value_heads, device="mps") * 0.05
                beta = torch.rand_like(g, dtype=dtype)
                if length > 1:
                    beta[:, 1] = 0
                    g[:, 5] = -40
                    q[0, :3] = 0
                inputs = tuple(x.requires_grad_() for x in (q, k, v, g, beta))
                # Grouped query and key gradients accumulate in FP32 before casting back to BF16.
                reference = tuple(x.detach().float().requires_grad_() for x in inputs)
                expected, _ = hf.torch_chunk_gated_delta_rule(*reference, use_qk_l2norm_in_kernel=True)
                actual = gated_delta.chunk_gated_delta_rule(*inputs)
                grad = sample(value_heads)
                expected_grads = torch.autograd.grad(expected, reference, grad.float())
                actual_grads = torch.autograd.grad(actual, inputs, grad)
                self.assertEqual(actual_grads[3][:, 0].count_nonzero().item(), 0)
                for got, ref in zip((actual, *actual_grads), (expected, *expected_grads), strict=True):
                    if got.dtype == torch.bfloat16:
                        torch.testing.assert_close(got, ref.bfloat16())
                    else:
                        torch.testing.assert_close(got, ref, atol=1e-5, rtol=2e-5)

    def test_frozen_eval_and_checkpointed_lora(self):
        from peft import LoraConfig, inject_adapter_in_model

        config = hf.Qwen4MoeTextConfig(
            hidden_size=128,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
        )
        layer = hf.Qwen4MoeTextGatedDeltaNet(config, 0).to("mps", torch.bfloat16).requires_grad_(False)
        native = layer.forward
        install_linear_attention([SimpleNamespace(layer_type="linear_attention", linear_attn=layer)])
        x = torch.randn(2, 91, 128, device="mps", dtype=torch.bfloat16, requires_grad=True)
        mask = torch.ones((2, 91), device="mps", dtype=torch.long)
        mask[0, :7] = 0
        with (
            patch.object(metal_delta, "recurrent_delta", wraps=metal_delta.recurrent_delta) as delta,
            patch.object(metal_conv, "causal_conv1d_silu", wraps=metal_conv.causal_conv1d_silu) as conv,
        ):
            with torch.no_grad():
                head_only = layer.eval()(x, attention_mask=mask)
                reference = native(x, attention_mask=mask)
                torch.testing.assert_close(head_only, reference, rtol=0, atol=0)
                cache = hf.DynamicCache(config=config)
                torch.testing.assert_close(layer(x, cache=cache, attention_mask=mask), reference)
                self.assertIsNotNone(cache.get_recurrent_state(0))
                self.assertEqual((delta.call_count, conv.call_count), (0, 0))
            adapter = LoraConfig(r=4, lora_alpha=4, target_modules=["in_proj_qkv", "out_proj"], init_lora_weights=False)
            inject_adapter_in_model(adapter, layer)
            params = (x, *(p for p in layer.parameters() if p.requires_grad))
            self.assertEqual(len(params), 5)
            layer.train()
            for amp in (False, True):
                with self.subTest(amp=amp):
                    with torch.autocast("mps", enabled=amp, dtype=torch.bfloat16):
                        expected = native(x, attention_mask=mask)
                        actual = checkpoint(layer, x, attention_mask=mask, use_reentrant=False)
                    grad = torch.randn_like(x)
                    actual_grads = torch.autograd.grad(actual, params, grad)
                    expected_grads = torch.autograd.grad(expected, params, grad)
                    for got, ref in zip((actual, *actual_grads), (expected, *expected_grads), strict=True):
                        self.assertEqual(got.dtype, ref.dtype)
                        relative_error = (got - ref).float().norm() / ref.float().norm()
                        self.assertLess(relative_error.item(), 0.01 if amp else 0.007)
            self.assertGreaterEqual(delta.call_count, 4)
            self.assertGreaterEqual(conv.call_count, 4)

    def test_convolution_boundary_and_unaligned_weights(self):
        for dtype in (torch.float32, torch.bfloat16):
            for channels in (128, 130):
                x = torch.randn(2, 17, channels + 4, device="mps", dtype=dtype)[..., 1 : channels + 1].requires_grad_()
                w = torch.randn(channels * 4 + 1, device="mps", dtype=dtype)[1:].view(channels, 4).requires_grad_()
                expected = hf.causal_conv1d_fn(x.transpose(1, 2), w.clone(), activation="silu").transpose(1, 2)
                actual = metal_conv.causal_conv1d_silu(x, w)
                grad = torch.randn_like(x)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, (x, w), grad), torch.autograd.grad(expected, (x, w), grad)
                )

    def test_installed_ple_dilated_convolution_and_cache(self):
        config = hf.Qwen4MoeTextConfig(
            hidden_size=64, ple_embed_dim=64, ple_layer_ids=[2], ngram_vocab_size_base=256, eos_token_id=248044
        )
        ple = hf.Qwen4MoeTextPLELayer(config, 1, 0).to("mps", torch.bfloat16)
        x = torch.randn(2, ple.conv1d.in_channels, 13, device="mps", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
        expected = ple._short_conv(x, None)
        kernels.install_ple_kernels([SimpleNamespace(ple=ple)])
        with patch.object(metal_conv, "causal_conv1d_silu", wraps=metal_conv.causal_conv1d_silu) as conv:
            with torch.no_grad():
                torch.testing.assert_close(ple.eval()._short_conv(x, None), expected)
            actual = ple.train()._short_conv(x, None)
            conv.assert_called_once()
            self.assertEqual(conv.call_args.kwargs["dilation"], 3)
            cache = Mock()
            cache.update_conv_state.return_value = x.transpose(1, 2)
            torch.testing.assert_close(ple._short_conv(x, cache), expected)
            conv.assert_called_once()
            cache.update_conv_state.assert_called_once()
        params = (x, ple.conv1d.weight)
        grad = torch.randn_like(x)
        torch.testing.assert_close(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad))
