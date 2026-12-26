import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from simpletuner.helpers.training.kohaku_fa_cute import qwen4_moe as moe


def reference(x, ids, w, gate_up, down):
    ordered, perm = ids.flatten().sort()
    ends = torch.histc(ordered.int(), bins=256, min=0, max=255).cumsum(0, dtype=torch.int32)
    pre = F.grouped_mm(x[perm // 8].bfloat16(), gate_up.transpose(1, 2), offs=ends)
    gate, value = pre.chunk(2, dim=-1)
    rows = F.grouped_mm(F.silu(gate) * value, down.transpose(1, 2), offs=ends)
    rows = torch.empty_like(rows).index_copy_(0, perm, rows)
    return (rows.view(8192, 8, 2048) * w[..., None]).sum(1).to(x.dtype)


class Qwen4DispatchTests(unittest.TestCase):
    def test_cpu_rejected_without_loading_cuda(self):
        x = torch.zeros(1)
        with patch.object(moe, "_extension") as build:
            self.assertFalse(moe.supports_qwen4_moe(x, x, x, x, x))
            with self.assertRaisesRegex(ValueError, "Hopper"):
                moe.qwen4_moe(x, x, x, x, x)
            build.assert_not_called()

    def test_contract(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(), torch.device("cuda"), patch.object(moe, "_hopper", return_value=True):
            x = torch.empty(8192, 2048)
            ids = torch.empty(8192, 8, dtype=torch.long)
            w = torch.empty(8192, 8, dtype=torch.bfloat16)
            gate = torch.empty(256, 1024, 2048, dtype=torch.bfloat16)
            down = torch.empty(256, 2048, 512, dtype=torch.bfloat16)
            args = [x, ids, w, gate, down]
            self.assertTrue(moe.supports_qwen4_moe(*args))
            with patch.object(moe, "_extension"):
                result = moe.qwen4_moe(*args)
            self.assertEqual((result.shape, result.dtype), (x.shape, x.dtype))
            for index, bad in (
                (0, torch.empty(4096, 2048)),
                (1, torch.empty(8192, 4, dtype=torch.long)),
                (2, torch.empty(8192, 8)),
                (3, torch.empty_strided(gate.shape, (2097152, 1, 1024), dtype=gate.dtype)),
                (4, torch.empty_like(down, requires_grad=True)),
            ):
                with self.subTest(index=index):
                    other = args.copy()
                    other[index] = bad
                    self.assertFalse(moe.supports_qwen4_moe(*other))

    def test_int8_layout(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(), torch.device("cuda"), patch.object(moe, "_hopper", return_value=True):
            x = torch.empty(8192, 2048)
            ids = torch.empty(8192, 8, dtype=torch.long)
            w = torch.empty(8192, 8, dtype=torch.bfloat16)
            a = torch.empty(256, 1024, 2048, dtype=torch.int8)
            b = torch.empty(256, 2048, 512, dtype=torch.int8)
            sa = torch.empty(256, 1024, 1)
            sb = torch.empty(256, 2048, 16)
            self.assertFalse(moe.supports_qwen4_moe(x, ids, w, a, b))
            y = moe.qwen4_moe_int8(x, ids, w, a, b, sa, sb)
            self.assertEqual((y.shape, y.dtype), (x.shape, x.dtype))
            # Expose the BF16 result to AOTAutograd even with FP32 residuals.
            raw = moe._experts(x, ids, w, a, b, False, True, sa, sb)[0]
            self.assertEqual(raw.dtype, torch.bfloat16)
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                self.assertEqual(moe.qwen4_moe_int8(x, ids, w, a, b, sa, sb).dtype, x.dtype)
            for bad in (
                torch.empty(0),
                torch.empty_like(sa, dtype=torch.float16),
                torch.empty_strided(sa.shape, (1, 256, 1)),
                torch.empty_like(sa, requires_grad=True),
            ):
                with self.assertRaises(ValueError):
                    moe.qwen4_moe_int8(x, ids, w, a, b, bad, sb)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), "Requires SM90")
class Qwen4HopperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(174)
        cls.gate = torch.randn(256, 1024, 2048, device="cuda", dtype=torch.bfloat16).mul_(0.02)
        cls.down = torch.randn(256, 2048, 512, device="cuda", dtype=torch.bfloat16).mul_(0.02)
        cls.weights = torch.rand(8192, 8, device="cuda", dtype=torch.bfloat16)
        cls.hidden = torch.randn(8192, 2048, device="cuda")
        cls.ids = torch.randint(256, (8192, 8), device="cuda")

    def test_replay_and_tails(self):
        ids = self.ids.clone()
        x = self.hidden.bfloat16()
        args = x, ids, self.weights, self.gate, self.down
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                moe.qwen4_moe(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = moe.qwen4_moe(*args)
        for mode in ("random", "empty", "partial"):
            if mode == "empty":
                ids.copy_(torch.arange(8, device="cuda").expand_as(ids))
            elif mode == "partial":
                for col, n in enumerate((1, 63, 64, 65, 127, 128, 129, 257)):
                    ids[:n, col] += 8
            x.neg_()
            graph.replay()
            torch.testing.assert_close(out, reference(*args), atol=0, rtol=0)

    def test_gradients_and_fullgraph(self):
        x = self.hidden.detach().requires_grad_()
        weights = self.weights.detach().requires_grad_()
        grad = torch.randn_like(x)

        def run(fn):
            out = fn(x, self.ids, weights, self.gate, self.down)
            return (out.detach(), *torch.autograd.grad(out, (x, weights), grad))

        for compiled in (False, True):

            def prepare(fn):
                if compiled:
                    return torch.compile(fn, fullgraph=True, options={"emulate_precision_casts": True})
                return fn

            expected = run(prepare(reference))
            actual = run(prepare(moe.qwen4_moe))
            torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
            for result, target in zip(actual[1:], expected[1:]):
                # Compiler fusion can change the order of the reductions.
                self.assertLess(((result.float() - target.float()).norm() / target.float().norm()).item(), 0.001)

    def test_deterministic_compiled_sum_pairs_opposite_slots(self):
        from simpletuner.helpers.training.kohaku_fa_cute._qwen4_kernels import combine

        rows = torch.zeros((65536, 2048), dtype=torch.bfloat16, device="cuda")
        rows[0, 0], rows[1, 0], rows[4, 0] = 2**24, 1, -(2**24)
        perm = torch.arange(65536, device="cuda")
        out = combine(rows, torch.ones_like(self.weights), perm, compiled=True, deterministic=True)
        self.assertEqual(out[0, 0].item(), 1.0)

    def test_frozen_int8_experts(self):
        def pack(t, group):
            q = torch.randint(-128, 128, t.shape, device=t.device, dtype=torch.int8)
            s = torch.rand(q.numel() // group, 1, device=t.device).mul_(0.0003)
            dense = (q.view(-1, group).float() * s).bfloat16().view_as(t)
            return q, s, dense

        h = self.hidden.detach().requires_grad_()
        w = self.weights.detach().requires_grad_()
        dy = torch.randn_like(h)
        for grouped in (False, True):
            a, sa, da = pack(self.gate, 32 if grouped else 2048)
            b, sb, db = pack(self.down, 32 if grouped else 512)
            options = {"deterministic": True, "emulate_precision_casts": True}
            for compiled in (False, True):
                with self.subTest(grouped=grouped, compiled=compiled):
                    baseline = reference
                    kernel = moe.qwen4_moe_int8
                    if compiled:
                        baseline = torch.compile(baseline, fullgraph=True, dynamic=False, options=options)
                        kernel = torch.compile(kernel, fullgraph=True, dynamic=False, options=options)
                    expected = baseline(h, self.ids, w, da, db)
                    actual = kernel(h, self.ids, w, a, b, sa, sb)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    for x, y in zip(torch.autograd.grad(actual, (h, w), dy), torch.autograd.grad(expected, (h, w), dy)):
                        self.assertLess(((x.float() - y.float()).norm() / y.float().norm()).item(), 0.001)

    def test_compiled_int8_residual_injection_gradient(self):
        def block(op, x, ids, weights, gate, down, shared, scales, inject, *rest):
            routed = op(x, ids, weights, gate, down, *rest)
            mlp = routed + shared * scales.sigmoid()
            return mlp[:, None, :] * (2 * (inject / 4).sigmoid())[..., None]

        def pack(t):
            q = torch.randint(-128, 128, t.shape, device=t.device, dtype=torch.int8)
            scale = torch.rand(t.shape[:2], device=t.device).mul_(0.0003)
            return q, scale, (q.float() * scale[..., None]).bfloat16()

        a, sa, gate = pack(self.gate)
        b, sb, down = pack(self.down)
        x = self.hidden.detach().requires_grad_()
        shared = torch.randn_like(x, dtype=torch.bfloat16, requires_grad=True)
        scales = torch.randn_like(shared[:, :1], requires_grad=True)
        inject = torch.randn_like(shared[:, :4], requires_grad=True)
        dy = torch.randn(8192, 4, 2048, device=x.device)
        options = {"deterministic": True, "emulate_precision_casts": True}
        compiled = torch.compile(block, fullgraph=True, dynamic=False, options=options)
        residual = (shared, scales, inject)
        expected = compiled(reference, x, self.ids, self.weights, gate, down, *residual)
        actual = compiled(moe.qwen4_moe_int8, x, self.ids, self.weights, a, b, *residual, sa, sb)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        (want,) = torch.autograd.grad(expected, inject, dy)
        (got,) = torch.autograd.grad(actual, inject, dy)
        torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_int8_replay_with_changed_routes(self):
        q1 = torch.randint(-128, 128, self.gate.shape, dtype=torch.int8, device="cuda")
        q2 = torch.randint(-128, 128, self.down.shape, dtype=torch.int8, device="cuda")
        s1 = torch.full((256, 1024, 1), 0.00015, dtype=torch.bfloat16, device="cuda")
        s2 = torch.full((256, 2048, 1), 0.0003, dtype=torch.bfloat16, device="cuda")
        ids = self.ids.clone()
        args = self.hidden, ids, self.weights, q1, q2, s1, s2
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                moe.qwen4_moe_int8(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = moe.qwen4_moe_int8(*args)
        for n in (0, 127, 129):
            ids.copy_(torch.arange(8, device="cuda").expand_as(ids))
            ids[:n] += 8
            graph.replay()
            expected = reference(self.hidden, ids, self.weights, q1 * s1, q2 * s2)
            torch.testing.assert_close(y, expected, rtol=0, atol=0)
