import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.utils import is_triton_available

from simpletuner.helpers.models.qwen4 import gated_delta, kernels
from simpletuner.helpers.models.qwen4.context_parallel import _linear_attention
from simpletuner.helpers.training import kohaku_fa_cute as cute
from simpletuner.helpers.training.kohaku_fa_cute import qwen4
from simpletuner.helpers.training.kohaku_fa_cute.qwen4 import causal_conv1d_silu, gdn_l2_norm, gdn_solve, ple_rms_norm


class Qwen4Contracts(unittest.TestCase):
    def test_invalid_shapes_and_dilation(self):
        with self.assertRaisesRegex(ValueError, "dilation"):
            causal_conv1d_silu(torch.empty(1, 2, 3), torch.empty(3, 4), 2)
        with self.assertRaisesRegex(ValueError, "channels"):
            causal_conv1d_silu(torch.empty(1, 2, 3), torch.empty(4, 4))
        with self.assertRaisesRegex(ValueError, "128"):
            gdn_l2_norm(torch.empty(2, 64))
        with self.assertRaisesRegex(ValueError, "streams"):
            ple_rms_norm(torch.empty(2, 2048), torch.empty(4096))
        with self.assertRaisesRegex(ValueError, "batches"):
            gdn_solve(torch.empty(2, 64, 64), torch.empty(1, 64, 128))

    def test_fake_forward_and_backward(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            x = torch.empty(1, 33, 2048, dtype=torch.bfloat16, requires_grad=True)
            w = x.new_empty((2048, 4), requires_grad=True)
            norm = x.new_empty((2048,), requires_grad=True)
            a = torch.empty(2, 64, 64, requires_grad=True)
            b = a.new_empty((2, 64, 128), requires_grad=True)
            ops = torch.ops.simpletuner_cute_attention
            h = ops.qwen4_normalize(x.view(-1, 2048), norm.view(1, -1), None)
            y, _ = ops.conv_silu(h.view_as(x), w, 3)
            q = ops.qwen4_normalize(b.view(-1, 128), None, None)
            z = ops.gdn_solve(a, q.view_as(b), False)
            params = (x, w, norm, a, b)
            grads = torch.autograd.grad((y, z), params, (torch.empty_like(y), torch.empty_like(z)))
            for t, g in zip(params, grads, strict=True):
                self.assertEqual((t.shape, t.dtype), (g.shape, g.dtype))


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
class Qwen4Kernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(118)

    def check(self, y, expected, *inputs, tol=0.005):
        grad = torch.randn_like(y)
        actual = (y, *torch.autograd.grad(y, inputs, grad))
        reference = (expected, *torch.autograd.grad(expected, inputs, grad))
        for a, b in zip(actual, reference, strict=True):
            self.assertEqual(a.dtype, b.dtype)
            err = (a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)
            self.assertLess(err.item(), tol)

    def test_causal_taps_and_gradient_direction(self):
        for d, n in ((1, 17), (3, 49), (3, 2)):
            with self.subTest(dilation=d, tokens=n):
                x = torch.randn(2, n, 163, dtype=torch.bfloat16, device="cuda")[:, :, :131].requires_grad_()
                w = torch.randn(4, 131, dtype=x.dtype, device="cuda").T.requires_grad_()
                padded = F.pad(x.double(), (0, 0, 3 * d, 0))
                z = sum(padded[:, i * d : i * d + n] * w.double()[:, i] for i in range(4)).bfloat16()
                self.check(causal_conv1d_silu(x, w, d), F.silu(z.double()).bfloat16(), x, w)

    def test_normalizations(self):
        x = torch.randn(3, 8, 128, device="cuda").transpose(0, 1)
        x[0].zero_()
        x.requires_grad_()
        ref = x.double() * torch.rsqrt(x.double().square().sum(-1, keepdim=True) + 1e-6)
        self.check(gdn_l2_norm(x), ref.float(), x, tol=2e-6)
        for dtype in (torch.bfloat16, torch.float32):
            h = torch.randn(1, 3, 8192, device="cuda", dtype=dtype, requires_grad=True)
            w = torch.randn(8192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v = h.double().view(-1, 2048)
            ref = (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)).view_as(h) * (1 + w.double())
            self.check(ple_rms_norm(h, w), ref.to(dtype), h, w)

    def test_unit_lower_and_transpose(self):
        a = (torch.randn(2, 3, 64, 64, device="cuda") * 0.035).requires_grad_()
        b = torch.randn(2, 3, 128, 64, device="cuda").transpose(-1, -2).requires_grad_()
        ref = torch.linalg.solve_triangular(a.double(), b.double(), upper=False, unitriangular=True)
        self.check(gdn_solve(a, b), ref.float(), a, b, tol=2e-6)

    def test_compiled_training(self):
        def f(x, w, a, b):
            y = causal_conv1d_silu(x, w)
            return ple_rms_norm(y, b), gdn_solve(a, gdn_l2_norm(y.float().view(2, 64, 128)))

        args = [
            torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
            for shape, dtype in (
                ((1, 8, 2048), torch.bfloat16),
                ((2048, 4), torch.bfloat16),
                ((2, 64, 64), torch.float32),
                ((2048,), torch.bfloat16),
            )
        ]
        args[2].detach().mul_(0.01)
        compiled = torch.compile(f, fullgraph=True, backend="aot_eager")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actual = compiled(*args)
            expected = f(*args)
            grads = tuple(torch.randn_like(t) for t in actual)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, args, grads), torch.autograd.grad(expected, args, grads))
        torch.cuda.current_stream().wait_stream(stream)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() in ((8, 9), (9, 0)), "Ada or Hopper"
    )
    def test_training_layers_match_native_with_a_partial_chunk(self):
        config = _config()
        gdn = hf.Qwen4MoeTextGatedDeltaNet(config, 0)
        gdn.dt_bias.detach().fill_(-3)
        ple = hf.Qwen4MoeTextPLELayer(config, 1, 0)
        kernels.install_ple_kernels([SimpleNamespace(ple=ple)])
        for module in (gdn, ple):
            module.cuda().bfloat16().requires_grad_(False)
        ids = torch.randint(0, config.vocab_size, (1, 130), device="cuda")
        x = torch.randn(1, 130, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        h = torch.randn(1, 130, config.hidden_size * config.hc_count, device="cuda", dtype=x.dtype, requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reference = _linear_attention(gdn, x), ple(h, ids, None)
            with (
                patch.object(F, "scaled_dot_product_attention", cute.automatic_scaled_dot_product_attention),
                patch.object(qwen4, "causal_conv1d_silu", wraps=causal_conv1d_silu) as conv,
                patch.object(qwen4, "gdn_solve", wraps=gdn_solve) as solve,
                patch.object(qwen4, "gdn_l2_norm", wraps=gdn_l2_norm) as norm,
                patch.object(gated_delta, "_prepare_fused", wraps=gated_delta._prepare_fused) as prepare,
                patch.object(qwen4, "ple_rms_norm", wraps=ple_rms_norm) as rms,
            ):
                actual = _linear_attention(gdn, x), ple(h, ids, None)
                fused = torch.cuda.get_device_capability() == (9, 0) and is_triton_available()
                self.assertEqual([op.call_count for op in (conv, solve, rms)], [2, 2, 3])
                self.assertEqual((prepare.call_count, norm.call_count), (1, 0) if fused else (0, 2))
        self.check(actual[0], reference[0], x)
        self.check(actual[1], reference[1], h)


def _config():
    return hf.Qwen4MoeTextConfig(
        ple_embed_dim=2048, ple_layer_ids=[2], ngram_vocab_size_base=16384, eos_token_id=248044, output_gate_type="sigmoid"
    )


class Qwen4LayerDispatch(unittest.TestCase):
    def test_layer_requirements(self):
        weight = SimpleNamespace(is_cuda=True, device=torch.device("cuda"), dtype=torch.bfloat16)
        self.assertFalse(kernels.supports_layer_kernels(weight))
        for backend in (cute.scaled_dot_product_attention, cute.automatic_scaled_dot_product_attention):
            with (
                patch.object(F, "scaled_dot_product_attention", backend),
                patch.object(torch.cuda, "get_device_capability") as sm,
            ):
                sm.return_value = (8, 0)
                self.assertFalse(kernels.supports_layer_kernels(weight))
                for device in ((8, 9), (9, 0)):
                    sm.return_value = device
                    self.assertTrue(kernels.supports_layer_kernels(weight))
                self.assertFalse(kernels.supports_layer_kernels(torch.empty(1, dtype=torch.bfloat16)))
                with patch.object(weight, "dtype", torch.float16):
                    self.assertFalse(kernels.supports_layer_kernels(weight))

    def test_ple_hooks_are_local_and_keep_cache_and_eval(self):
        config = _config()
        config.ple_embed_dim = 64
        config.ngram_vocab_size_base = 256
        ple = hf.Qwen4MoeTextPLELayer(config, 1, 0)
        keys = list(ple.state_dict())
        original = type(ple)._short_conv
        kernels.install_ple_kernels([SimpleNamespace(ple=ple)])
        self.assertIs(type(ple)._short_conv, original)
        self.assertEqual(list(ple.state_dict()), keys)
        x = torch.randn(1, 4, ple.conv1d.in_channels)
        expected = original(ple, x, None)
        torch.testing.assert_close(ple._short_conv(x, None), expected)
        with patch.object(kernels, "layer_kernels") as select:
            cache = Mock()
            cache.update_conv_state.return_value = x.transpose(1, 2)
            torch.testing.assert_close(ple._short_conv(x, cache), expected)
            cache.update_conv_state.assert_called_once()
            ple.eval()
            torch.testing.assert_close(ple._short_conv(x, None), expected)
            torch.testing.assert_close(ple.norm_key(x), type(ple.norm_key).forward(ple.norm_key, x))
            select.assert_not_called()

    def test_regional_precision_scope(self):
        from transformers.modeling_layers import GradientCheckpointingLayer

        from simpletuner.helpers.models.qwen4.checkpointing import compile_decoder_layers

        class Decoder(GradientCheckpointingLayer):
            layer_type = "linear_attention"

            def forward(self, x):
                return x

        plain, ple, gdn = Decoder(), Decoder(), Decoder()
        plain.layer_type = ple.layer_type = "indexed_attention"
        plain.ple = gdn.ple = None
        ple.ple = gdn.linear_attn = SimpleNamespace(conv1d=SimpleNamespace(weight=object()))
        with (
            patch.object(kernels, "supports_layer_kernels", return_value=True),
            patch.object(torch, "compile") as compile_fn,
        ):
            compile_decoder_layers([plain, ple, gdn], options={"cpp_wrapper": True})
            regular, gated, recurrent = compile_fn.call_args_list
            self.assertEqual(gated.kwargs, recurrent.kwargs)
            self.assertEqual(regular.kwargs["options"], {"cpp_wrapper": True})
            self.assertEqual(gated.kwargs["options"], {"cpp_wrapper": True, "emulate_precision_casts": True})
            compile_decoder_layers([ple], mode="reduce-overhead")
            self.assertEqual(
                compile_fn.call_args.kwargs["options"], {"triton.cudagraphs": True, "emulate_precision_casts": True}
            )
            compile_decoder_layers([ple], backend="aot_eager")
            self.assertNotIn("options", compile_fn.call_args.kwargs)
