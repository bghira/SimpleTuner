import inspect
import unittest
from importlib.metadata import version
from unittest.mock import patch

import torch
import torch.nn.functional as F
from lycoris import LokrModule
from lycoris.functional import lokr

from simpletuner.helpers.training import lycoris_lokr


class LoKrReductionTests(unittest.TestCase):
    def test_higher_order_gradient(self):
        x = torch.randn(2, 4, 32, requires_grad=True)
        w = torch.randn(2, 4, requires_grad=True)
        dy = torch.randn(2, 32, 2)

        def gradients(fn):
            dw = torch.autograd.grad(fn(x.mT, w), w, dy, create_graph=True)[0]
            return dw, torch.autograd.grad(dw.sum(), x)[0]

        torch.testing.assert_close(gradients(lycoris_lokr._KronMix.apply), gradients(F.linear))

    def test_skip_newer_releases(self):
        with (
            patch.object(lycoris_lokr, "_HAS_CUDA_BMM_OUT_DTYPE", True),
            patch.object(lycoris_lokr, "version", return_value="4.2.0"),
        ):
            with patch.object(lokr, "_kron_bypass", new=lambda: None, create=True) as original:
                lycoris_lokr.patch_lokr_bypass([LokrModule("test", torch.nn.Linear(64, 64), factor=4, bypass_mode=True)])
                self.assertIs(lokr._kron_bypass, original)


@unittest.skipUnless(version("lycoris-lora") == "4.1.3", "backport targets LyCORIS 4.1.3")
class LoKrBypassTests(unittest.TestCase):
    def setUp(self):
        self.original = inspect.unwrap(lokr._kron_bypass)
        self.enterContext(patch.object(lokr, "_kron_bypass", self.original))
        self.adapter = LokrModule("test", torch.nn.Linear(64, 64), factor=4, bypass_mode=True)

    def test_only_patch_bypass_once(self):
        with patch.object(lycoris_lokr, "_HAS_CUDA_BMM_OUT_DTYPE", True):
            self.adapter.bypass_mode = False
            lycoris_lokr.patch_lokr_bypass([self.adapter])
            self.assertIs(lokr._kron_bypass, self.original)
            self.adapter.bypass_mode = True
            with patch.object(lokr, "_mix_groups", create=True):
                lycoris_lokr.patch_lokr_bypass([self.adapter])
                self.assertIs(lokr._kron_bypass, self.original)
            lycoris_lokr.patch_lokr_bypass([self.adapter])
            patched = lokr._kron_bypass
            self.assertIsNot(patched, self.original)
            lycoris_lokr.patch_lokr_bypass([self.adapter])
            self.assertIs(lokr._kron_bypass, patched)

        with patch.object(lycoris_lokr._KronMix, "apply", side_effect=AssertionError):
            self.adapter.bypass_forward_diff(torch.randn(4, 64)).sum().backward()

    requires_cuda = unittest.skipUnless(
        lycoris_lokr._HAS_CUDA_BMM_OUT_DTYPE and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "requires CUDA BF16 and bmm with FP32 output",
    )

    @requires_cuda
    def test_inductor_cpp_wrapper_group_gradient(self):
        from torch._inductor import config

        x = torch.randn(32, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(4, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x.mT)
        with config.patch(cpp_wrapper=True):
            mix = torch.compile(lycoris_lokr._KronMix.apply, fullgraph=True)
            dx, dw = torch.autograd.grad(mix(x.mT, w), (x, w), dy)
        torch.testing.assert_close(dx, (dy @ w).mT)
        expected = (dy.mT.double() @ x.mT.double()).sum(0)
        torch.testing.assert_close(dw, expected.bfloat16())

    @requires_cuda
    def test_factorized_adapter_keeps_forward_and_projection_gradients(self):
        adapter = LokrModule(
            "test", torch.nn.Linear(64, 512), factor=4, lora_dim=1, decompose_both=True, bypass_mode=True
        ).cuda()
        with torch.no_grad():
            adapter.lokr_w2_b.normal_()
        x = torch.randn(2048, 64, device="cuda", requires_grad=True)
        dy = torch.randn(2048, 512, dtype=torch.bfloat16, device="cuda")

        def run():
            with torch.autocast("cuda", torch.bfloat16):
                out = adapter.bypass_forward_diff(x, scale=0.5)
            return out, torch.autograd.grad(out, (x, adapter.lokr_w2_a, adapter.lokr_w2_b), dy)

        with patch.dict("os.environ", LYCORIS_KERNEL_BACKEND="torch"):
            reference = run()
            lycoris_lokr.patch_lokr_bypass([adapter])
            with patch.object(lycoris_lokr._KronMix, "apply", wraps=lycoris_lokr._KronMix.apply) as mix:
                torch.testing.assert_close(run(), reference, atol=0, rtol=0)
                mix.assert_called_once()

    @requires_cuda
    def test_cuda_mixed_precision_bypass(self):
        lycoris_lokr.patch_lokr_bypass([self.adapter])
        torch.manual_seed(17)
        x = torch.randn(2, 1025, 64, device="cuda", requires_grad=True)
        w1 = torch.randn(2, 4, device="cuda", requires_grad=True)
        w2 = torch.randn(128, 16, device="cuda", requires_grad=True)
        dy = torch.randn(2, 1025, 256, device="cuda", dtype=torch.bfloat16)

        def bypass(x, w1, w2):
            return lokr.kron_bypass(x, w1, None, None, w2, None, None, backend="torch")

        with torch.autocast("cuda", torch.bfloat16):
            h = F.linear(x.unflatten(-1, (4, 16)), w2)
            ref = F.linear(h.mT, w1).mT.flatten(-2)
        dx, dw2 = torch.autograd.grad(ref, (x, w2), dy)
        dw1 = (dy.unflatten(-1, (2, 128)).double() @ h.detach().mT.double()).sum((0, 1))

        with patch.object(lycoris_lokr._KronMix, "apply", wraps=lycoris_lokr._KronMix.apply) as mix:
            with torch.autocast("cuda", torch.bfloat16):
                bypass(x[:, :1023], w1, w2)
                bypass(x, w1.detach(), w2)
                mix.assert_not_called()
                bypass(x, w1, w2)
                mix.assert_called_once()

        for fn in (bypass, torch.compile(bypass, fullgraph=True, backend="aot_eager")):
            with torch.autocast("cuda", torch.bfloat16):
                out = fn(x, w1, w2)
            grads = torch.autograd.grad(out, (x, w1, w2), dy)
            torch.testing.assert_close(out, ref)
            torch.testing.assert_close(grads[0], dx)
            torch.testing.assert_close(grads[2], dw2)
            self.assertEqual(grads[1].dtype, w1.dtype)
            self.assertLess(((grads[1] - dw1).norm() / dw1.norm()).item(), 0.004)
