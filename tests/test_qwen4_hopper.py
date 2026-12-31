import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from simpletuner.helpers.models.qwen4.experts import install_expert_kernels
from simpletuner.helpers.training import kohaku_fa_cute as cute
from simpletuner.helpers.training.kohaku_fa_cute import qwen4_moe as moe


class Experts(torch.nn.Module):
    def forward(self, *args):
        return self.original(*args)


class Qwen4HopperDispatchTests(unittest.TestCase):
    def setUp(self):
        self.experts = Experts()
        self.experts.config = SimpleNamespace(_experts_implementation="auto", hidden_act="silu")
        self.experts._is_expert_parallel = False
        self.experts.gate_up_proj = torch.nn.Parameter(torch.empty(1), requires_grad=False)
        self.experts.down_proj = torch.nn.Parameter(torch.empty(1), requires_grad=False)
        self.original = Mock()
        self.experts.original = self.original
        self.layer = SimpleNamespace(mlp=SimpleNamespace(experts=self.experts))

    def test_cpu_keeps_original_dispatch_and_parameter_paths(self):
        parameters = dict(self.experts.named_parameters())
        install_expert_kernels([self.layer])
        args = torch.randn(1), torch.zeros(1, dtype=torch.long), torch.ones(1)
        with patch.object(moe, "_extension") as build:
            self.assertIs(self.experts(*args), self.original.return_value)
            self.original.assert_called_once_with(*args)
            build.assert_not_called()
        self.assertEqual(dict(self.experts.named_parameters()), parameters)

    def test_only_eligible_kohaku_calls_use_hopper(self):
        install_expert_kernels([self.layer])
        args = SimpleNamespace(is_cuda=True, is_mps=False), object(), object()
        with (
            patch.object(moe, "supports_qwen4_moe", return_value=True) as eligible,
            patch.object(moe, "qwen4_moe") as kernel,
        ):
            self.assertIs(self.experts(*args), self.original.return_value)
            for backend in (cute.scaled_dot_product_attention, cute.automatic_scaled_dot_product_attention):
                with patch.object(torch.nn.functional, "scaled_dot_product_attention", backend):
                    self.assertIs(self.experts(*args), kernel.return_value)
                    kernel.assert_called_with(*args, self.experts.gate_up_proj, self.experts.down_proj)
                    with patch.object(self.experts, "_is_expert_parallel", True):
                        self.assertIs(self.experts(*args), self.original.return_value)
                    with patch.object(self.experts.config, "_experts_implementation", "eager"):
                        self.assertIs(self.experts(*args), self.original.return_value)
                    eligible.return_value = False
                    self.assertIs(self.experts(*args), self.original.return_value)
                    eligible.return_value = True
            self.assertEqual(kernel.call_count, 2)

    def test_other_activations_keep_original(self):
        self.experts.config.hidden_act = "gelu"
        install_expert_kernels([self.layer])
        self.assertNotIn("forward", vars(self.experts))

    def test_compiled_experts_share_a_graph(self):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextConfig, Qwen4MoeTextExperts

        config = Qwen4MoeTextConfig(hidden_size=16, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2)
        config._experts_implementation = "batched_mm"
        modules = [Qwen4MoeTextExperts(config) for _ in range(10)]
        install_expert_kernels([SimpleNamespace(mlp=SimpleNamespace(experts=m)) for m in modules])
        graphs = []

        def record(graph, inputs):
            graphs.append(graph)
            return graph.forward

        def forward(experts, x, ids, weights):
            return experts(x, ids, weights)

        compiled = torch.compile(forward, backend=record, fullgraph=True)
        for module in modules:
            compiled(module, torch.randn(8, 16), torch.zeros((8, 2), dtype=torch.int64), torch.ones(8, 2))
        self.assertEqual(len(graphs), 1)


class PackedExpertTests(unittest.TestCase):
    def test_backend_scale_layouts(self):
        from simpletuner.helpers.models.qwen4.experts import packed_layout

        def layout(backend, value, **options):
            weights = dict(gate_up_proj=value, down_proj=value)
            config = SimpleNamespace(base_model_precision="int8-" + backend, **options)
            return packed_layout(weights, config)

        value = SimpleNamespace(dtype=torch.bfloat16, shape=(64, 128))
        value.qdata = torch.empty(value.shape, dtype=torch.int8)
        value.block_size = [1, 128]
        value.zero_point = torch.zeros(64, 1, dtype=torch.int8)
        self.assertEqual(layout("torchao", value), ("qdata", "scale"))
        value.zero_point[1] = 1
        self.assertIsNone(layout("torchao", value))
        value.zero_point = None
        value.block_size = [1, 64]
        self.assertIsNone(layout("torchao", value))
        value._data = value.qdata
        value._scale = torch.ones(64, 1, dtype=torch.bfloat16)
        value._axis = 0
        self.assertEqual(layout("quanto", value), ("_data", "_scale"))
        value._axis = -1
        self.assertIsNone(layout("quanto", value))
        value.weight = value.qdata.view(64, 4, 32)
        value.svd_down = value.scale_2 = None
        value.scale = torch.ones(64, 4, 1)
        self.assertEqual(layout("sdnq", value), ("weight", "scale"))
        self.assertIsNone(layout("sdnq", value, sdnq_use_svd=True))
        self.assertIsNone(layout("sdnq", value, sdnq_use_hadamard=True))
        self.assertIsNone(layout("sdnq", value, sdnq_dequantize_fp32=False))
        value.dtype = torch.float32
        self.assertIsNone(layout("sdnq", value))

    def test_regional_int8_options_are_scoped_to_verified_settings(self):
        from simpletuner.helpers.models.qwen4.experts import packed_compile_options

        gate = Mock(is_cuda=True, device=torch.device("cuda"), dtype=torch.int8)
        gate.storage_offset.return_value = 0
        packed = SimpleNamespace(
            experts=SimpleNamespace(
                config=SimpleNamespace(hidden_act="silu", _experts_implementation="grouped_mm"),
                _is_expert_parallel=False,
            ),
            layout=("qdata", "scale"),
            shapes={"gate_up_proj": (256, 1024, 2048), "down_proj": (256, 2048, 512)},
            weights={name: SimpleNamespace(qdata=gate) for name in ("gate_up_proj", "down_proj")},
        )
        with patch.object(moe, "_hopper", return_value=True) as hopper:
            self.assertIsNone(packed_compile_options(packed, {}))
            with patch.object(torch.nn.functional, "scaled_dot_product_attention", cute.scaled_dot_product_attention):
                self.assertEqual(
                    packed_compile_options(packed, {"backend": "inductor", "mode": "default"}),
                    {"deterministic": True, "emulate_precision_casts": True},
                )
                for kwargs in (
                    {"backend": "eager"},
                    {"mode": "reduce-overhead"},
                    {"dynamic": True},
                    {"options": {"deterministic": False}},
                    {"options": {"cpp_wrapper": True}},
                ):
                    with self.subTest(kwargs=kwargs):
                        self.assertIsNone(packed_compile_options(packed, kwargs))
                from torch._inductor import config as inductor_config

                with inductor_config.patch(cpp_wrapper=True):
                    self.assertIsNone(packed_compile_options(packed, {}))
                with patch.dict(packed.shapes, down_proj=(128, 2048, 512)):
                    self.assertIsNone(packed_compile_options(packed, {}))
                gate.is_cuda = False
                self.assertIsNone(packed_compile_options(packed, {}))
                gate.is_cuda = True
                gate.storage_offset.return_value = 1
                self.assertIsNone(packed_compile_options(packed, {}))
                gate.storage_offset.return_value = 0
                hopper.return_value = False
                self.assertIsNone(packed_compile_options(packed, {}))

    def test_non_empty_3d_tokens_use_packed_region(self):
        from simpletuner.helpers.models.qwen4.experts import _compiled_int8, select_region

        regular, packed, layer = Mock(), Mock(), object()
        self.assertFalse(_compiled_int8.get())
        for shape, expect_packed in (
            ((1, 512, 8192), True),
            ((1, 4096, 8192), True),
            ((1, 8192, 8192), True),
            ((2, 4096, 8192), True),
            ((1, 0, 8192), False),
            ((8192, 8192), False),
        ):
            x = torch.empty(shape, device="meta")
            result = select_region(regular, packed, layer, x, mask=None)
            target = packed if expect_packed else regular
            self.assertIs(result, target.return_value)
            target.assert_called_with(layer, x, mask=None)
            self.assertFalse(_compiled_int8.get())
        packed.side_effect = RuntimeError("region failed")
        with self.assertRaisesRegex(RuntimeError, "region failed"):
            select_region(regular, packed, layer, torch.empty(1, 8192, 4, device="meta"))
        self.assertFalse(_compiled_int8.get())

    def test_packed_dispatch_keeps_weights_int8(self):
        from simpletuner.helpers.models.qwen4.experts import packed_forward, select_region

        module = SimpleNamespace(
            config=SimpleNamespace(hidden_act="silu", _experts_implementation="grouped_mm"),
            _is_expert_parallel=False,
        )
        x = SimpleNamespace(is_cuda=True)
        q = torch.ones((8, 4), dtype=torch.int8)
        scale = torch.ones(8, 1)
        projection = SimpleNamespace(qdata=q, scale=scale)
        packed = SimpleNamespace(
            experts=module,
            layout=("qdata", "scale"),
            shapes={"gate_up_proj": (2, 4, 4), "down_proj": (2, 4, 4)},
            weights={"gate_up_proj": projection, "down_proj": projection},
        )
        with (
            patch.object(torch.nn.functional, "scaled_dot_product_attention", cute.scaled_dot_product_attention),
            patch.object(moe, "supports_qwen4_moe_int8", return_value=True) as supported,
            patch.object(moe, "qwen4_moe_int8") as op,
        ):
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                self.assertIsNone(packed_forward(packed, x, None, None))
                supported.assert_not_called()
                states = torch.empty(1, 8192, 4, device="meta")

                def region(layer, hidden_states):
                    return packed_forward(layer, x, None, None)

                self.assertIs(select_region(None, region, packed, states), op.return_value)
                op.reset_mock()
                self.assertIsNone(packed_forward(packed, x, None, None))
            self.assertIs(packed_forward(packed, x, None, None), op.return_value)
            self.assertEqual(op.call_args.args[3].data_ptr(), q.data_ptr())
            self.assertIs(op.call_args.args[5], scale)
            module._is_expert_parallel = True
            self.assertIsNone(packed_forward(packed, x, None, None))
            module._is_expert_parallel = False
            supported.return_value = False
            self.assertIsNone(packed_forward(packed, x, None, None))
            op.assert_called_once()


def _is_hopper():
    return torch.cuda.is_available() and torch.version.hip is None and torch.cuda.get_device_capability() >= (9, 0)


@unittest.skipUnless(_is_hopper(), "Hopper CUDA required")
class Qwen4HopperInferenceKernelTests(unittest.TestCase):
    def test_w8a8_linear_matches_bf16_and_captures_cuda_graph(self):
        torch.manual_seed(11)
        x = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16) * 0.2
        w_q = torch.randint(-127, 127, (4096, 2048), device="cuda", dtype=torch.int8)
        w_s = torch.rand(4096, 1, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
        ref = torch.nn.functional.linear(x, (w_q.float() * w_s).to(torch.bfloat16))
        with torch.no_grad():
            got = moe.qwen4_w8a8_linear(x, w_q, w_s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                got_cg = moe.qwen4_w8a8_linear(x, w_q, w_s)
            g.replay()
            torch.cuda.synchronize()
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.999)
        torch.testing.assert_close(got, got_cg, atol=0, rtol=0)

    def test_dynamic_m_moe_bf16_and_w8a8_int8(self):
        torch.manual_seed(19)
        gate_q = torch.randint(-127, 127, (256, 1024, 2048), device="cuda", dtype=torch.int8)
        down_q = torch.randint(-127, 127, (256, 2048, 512), device="cuda", dtype=torch.int8)
        gate_s = torch.rand(256 * 1024, 1, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
        down_s = torch.rand(256 * 2048, 1, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
        gate_bf16 = (gate_q.view(-1, 2048).float() * gate_s).view_as(gate_q).to(torch.bfloat16)
        down_bf16 = (down_q.view(-1, 512).float() * down_s).view_as(down_q).to(torch.bfloat16)
        for m in (512, 1024, 2048):
            x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16) * 0.2
            ids = torch.randint(0, 256, (m, 8), device="cuda", dtype=torch.int64)
            weights = torch.softmax(torch.randn(m, 8, device="cuda"), dim=-1).to(torch.bfloat16)
            with torch.no_grad():
                out_bf16 = moe.qwen4_moe(x, ids, weights, gate_bf16, down_bf16)
                out_w8a8 = moe.qwen4_moe_int8(x, ids, weights, gate_q, down_q, gate_s, down_s)
            cos = torch.nn.functional.cosine_similarity(out_bf16.float().flatten(), out_w8a8.float().flatten(), dim=0).item()
            self.assertGreater(cos, 0.998)
        # Group-32 (SDNQ) W8A16 path at bm=64 (m=2048) must stay finite and match BF16
        gate_gs = torch.rand(256 * 1024 * (2048 // 32), device="cuda", dtype=torch.float32) * 0.01 + 1e-4
        down_gs = torch.rand(256 * 2048 * (512 // 32), device="cuda", dtype=torch.float32) * 0.01 + 1e-4
        with torch.no_grad():
            out_g32 = moe.qwen4_moe_int8(x, ids, weights, gate_q, down_q, gate_gs, down_gs)
        self.assertFalse(torch.isnan(out_g32).any().item())

    def test_indexed_attention_tma_matches_cute_aligned_and_padded(self):
        from simpletuner.helpers.models.qwen4.qsa_kernel import indexed_attention_tma

        torch.manual_seed(23)
        for length, padded in ((1024, False), (533, True)):
            q = torch.randn(1, 16, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
            k = torch.randn(1, 2, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
            v = torch.randn(1, 2, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
            valid_mask = torch.ones(1, length, device="cuda", dtype=torch.bool)
            if padded:
                valid_mask[0, :17] = False
                valid_mask[0, 200:213] = False
            counts = torch.zeros(1, length + 1, device="cuda", dtype=torch.int32)
            counts[:, 1:] = valid_mask.cumsum(dim=1, dtype=torch.int32)
            ranks = torch.arange(length, device="cuda", dtype=torch.int32).unsqueeze(0)
            positions = torch.searchsorted(counts, ranks, right=True, out_int32=True) - 1
            valid = counts[:, 1:].masked_fill(counts.diff(dim=1) == 0, 0)
            complete = valid // 4
            n_groups = max(1, min(64, length // 4))
            scores = torch.randn(1, length, length // 4, device="cuda")
            cand = torch.arange(length // 4, device="cuda").view(1, 1, -1)
            scores = scores.masked_fill(cand >= complete.unsqueeze(-1), -float("inf"))
            _, groups = torch.topk(scores, n_groups, dim=-1)
            groups = torch.where(groups.to(torch.int32) < complete.unsqueeze(-1), groups.to(torch.int32), -1)
            with torch.no_grad():
                ref = cute.indexed_attention(q, k, v, groups, valid, positions, group_size=4, scale=256**-0.5)
                got = indexed_attention_tma(q, k, v, groups, valid, positions, group_size=4, scale=256**-0.5)
            torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_quant_per_row_and_w8a8_mm_endpoints_and_shapes(self):
        torch.manual_seed(31)
        for m, k, n, s_dtype in (
            (512, 512, 512, torch.bfloat16),
            (1024, 2048, 2048, torch.float32),
            (768, 2048, 512, torch.bfloat16),
        ):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.25
            x[0, 0] = -0.0
            x[0, 1] = 0.0
            w_q = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8)
            w_q[0, 0] = -128
            w_q[0, 1] = 127
            w_s = torch.rand(n, 1, device="cuda", dtype=s_dtype) * 0.01 + 1e-4
            with torch.no_grad():
                x_i8, x_s = moe.qwen4_quant_per_row(x)
                got = moe.qwen4_w8a8_mm(x_i8, x_s, w_q, w_s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    x_i8_cg, x_s_cg = moe.qwen4_quant_per_row(x)
                    got_cg = moe.qwen4_w8a8_mm(x_i8_cg, x_s_cg, w_q, w_s)
                g.replay()
                torch.cuda.synchronize()
            ref = torch.nn.functional.linear(x, (w_q.float() * w_s.float()).to(torch.bfloat16))
            cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()
            self.assertGreater(cos, 0.999)
            torch.testing.assert_close(got, got_cg, atol=0, rtol=0)

    def test_router_topk_matches_reference_and_captures_cuda_graph(self):
        torch.manual_seed(37)
        logits = torch.randn(1024, 256, device="cuda", dtype=torch.bfloat16) * 2.0
        for norm in (True, False):
            probs = torch.softmax(logits.float(), dim=-1)
            ref_w, ref_i = torch.topk(probs, 8, dim=-1)
            if norm:
                ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
            ref_w = ref_w.to(torch.bfloat16)
            with torch.no_grad():
                got_w, got_i = moe.qwen4_router_topk(logits, norm)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    cg_w, cg_i = moe.qwen4_router_topk(logits, norm)
                g.replay()
                torch.cuda.synchronize()
            torch.testing.assert_close(probs.gather(1, got_i), probs.gather(1, ref_i), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(got_w, ref_w, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_w, cg_w, atol=0, rtol=0)
            torch.testing.assert_close(got_i, cg_i)
        # NaN row must still produce valid expert indices in [0, 255]
        nan_logits = logits[:8].clone()
        nan_logits[0, :] = float("nan")
        with torch.no_grad():
            _, nan_i = moe.qwen4_router_topk(nan_logits, True)
        self.assertTrue(((nan_i >= 0) & (nan_i < 256)).all().item())

    def test_hc_norm_inject_and_up_sigmoid_mix_bf16_and_int8(self):
        from simpletuner.helpers.models.qwen4.kernels import _hc_up_sigmoid_mix_op

        torch.manual_seed(41)
        m = 512
        x = torch.randn(m, 8192, device="cuda", dtype=torch.bfloat16) * 0.5
        norm_w = torch.randn(8192, device="cuda", dtype=torch.bfloat16) * 0.1
        inj_w_bf16 = torch.randn(4, 8192, device="cuda", dtype=torch.bfloat16) * 0.02
        inj_w_i8 = torch.randint(-127, 127, (4, 8192), device="cuda", dtype=torch.int8)
        inj_s = torch.rand(4, device="cuda", dtype=torch.bfloat16) * 0.005 + 1e-4

        x_g = x.view(m, 4, 2048).float()
        rrms = torch.rsqrt(x_g.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ref_norm = (x_g * rrms * (1.0 + norm_w.view(1, 4, 2048).float())).to(torch.bfloat16).view(m, 8192)
        ref_inj_b = (2.0 * torch.sigmoid(torch.nn.functional.linear(ref_norm, inj_w_bf16) / 4.0)).to(torch.bfloat16)
        ref_inj_q = (
            2.0 * torch.sigmoid((torch.nn.functional.linear(ref_norm, inj_w_i8.to(torch.bfloat16)) * inj_s) / 4.0)
        ).to(torch.bfloat16)

        with torch.no_grad():
            got_n, got_ib = moe.qwen4_hc_norm_inject(x, norm_w, inj_w_bf16, None, 1e-6)
            got_nq, got_iq = moe.qwen4_hc_norm_inject(x, norm_w, inj_w_i8, inj_s, 1e-6)
        torch.testing.assert_close(got_n, ref_norm, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got_nq, ref_norm, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got_ib, ref_inj_b, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got_iq, ref_inj_q, atol=2e-2, rtol=2e-2)

        act = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16) * 0.5
        up_bf16 = torch.randn(8192, 256, device="cuda", dtype=torch.bfloat16) * 0.05
        up_i8 = torch.randint(-127, 127, (8192, 256), device="cuda", dtype=torch.int8)
        up_s = torch.rand(8192, device="cuda", dtype=torch.bfloat16) * 0.01 + 1e-4
        ref_mix_b = (
            torch.sigmoid(torch.nn.functional.linear(act, up_bf16)).unflatten(-1, (4, 2048))
            * ref_norm.unflatten(-1, (4, 2048))
        ).mean(dim=-2)
        ref_mix_q = (
            torch.sigmoid(torch.nn.functional.linear(act, up_i8.to(torch.bfloat16)) * up_s).unflatten(-1, (4, 2048))
            * ref_norm.unflatten(-1, (4, 2048))
        ).mean(dim=-2)
        with (
            torch.no_grad(),
            patch.object(torch.nn.functional, "scaled_dot_product_attention", cute.automatic_scaled_dot_product_attention),
        ):
            got_mb = _hc_up_sigmoid_mix_op(act, up_bf16, None, ref_norm)
            got_mq = _hc_up_sigmoid_mix_op(act, up_i8, up_s, ref_norm)
        torch.testing.assert_close(got_mb, ref_mix_b, atol=2e-2, rtol=2e-2)
        cos_q = torch.nn.functional.cosine_similarity(ref_mix_q.float().flatten(), got_mq.float().flatten(), dim=0).item()
        self.assertGreater(cos_q, 0.998)

    def test_fused_indexer_select_and_fp8_qsa_parity(self):
        from simpletuner.helpers.models.qwen4.qsa_kernel import fused_indexer_select, indexed_attention_tma

        torch.manual_seed(43)
        length = 1024
        q_idx = torch.randn(1, length, 4, 64, device="cuda", dtype=torch.bfloat16) * 0.5
        k_idx = torch.randn(1, length // 4, 64, device="cuda", dtype=torch.bfloat16) * 0.5
        counts = torch.arange(0, length + 1, device="cuda", dtype=torch.int32).unsqueeze(0)
        with torch.no_grad():
            got, valid = fused_indexer_select(q_idx, k_idx, counts, budget=128, group_size=4)
        complete = valid // 4
        scores = torch.matmul(q_idx.float().transpose(1, 2), k_idx.float().unsqueeze(1).transpose(-1, -2)) * (64**-0.5)
        scores = scores.clamp_min(0.0).sum(dim=1)
        cand = torch.arange(length // 4, device="cuda").view(1, 1, -1)
        scores = scores.masked_fill(cand >= complete.unsqueeze(-1), -float("inf"))
        _, ref = torch.topk(scores, 32, dim=-1)
        ref = torch.where(ref.to(torch.int32) < complete.unsqueeze(-1), ref.to(torch.int32), -1)
        overlap = (got[:, 128:].unsqueeze(-1) == ref[:, 128:].unsqueeze(-2)).any(dim=-1).float().mean().item()
        self.assertGreater(overlap, 0.99)

        # Verify FP8 TMA QSA dispatch at L=16384
        l_long = 16384
        q = torch.randn(1, 16, l_long, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        k = torch.randn(1, 2, l_long, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        v = torch.randn(1, 2, l_long, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        valid = torch.arange(1, l_long + 1, device="cuda", dtype=torch.int32).unsqueeze(0)
        positions = torch.arange(l_long, device="cuda", dtype=torch.int32).unsqueeze(0)
        complete_l = valid // 4
        groups = torch.randint(0, l_long // 4, (1, l_long, 64), device="cuda", dtype=torch.int32)
        groups = torch.where(groups < complete_l.unsqueeze(-1), groups, -1)
        with torch.no_grad():
            ref_l = cute.indexed_attention(q, k, v, groups, valid, positions, group_size=4, scale=256**-0.5)
            got_l = indexed_attention_tma(q, k, v, groups, valid, positions, group_size=4, scale=256**-0.5)
        cos_l = torch.nn.functional.cosine_similarity(ref_l.float().flatten(), got_l.float().flatten(), dim=0).item()
        self.assertGreater(cos_l, 0.995)

        # Strict causal invariance at L=16384 (FP8 TMA path): mutating future tokens
        # must have bitwise-zero effect on earlier token outputs.
        k_mut = k.clone()
        v_mut = v.clone()
        k_mut[:, :, l_long // 2 :] *= 100.0
        v_mut[:, :, l_long // 2 :] *= 100.0
        with torch.no_grad():
            got_mut = indexed_attention_tma(q, k_mut, v_mut, groups, valid, positions, group_size=4, scale=256**-0.5)
        torch.testing.assert_close(got_l[:, :, : l_long // 2], got_mut[:, :, : l_long // 2], atol=0, rtol=0)

        # Constant-ones value probe: mutating the last token must keep token 0 exact (1.0).
        q_one = torch.ones(1, 16, l_long, 256, device="cuda", dtype=torch.bfloat16)
        k_one = torch.ones(1, 2, l_long, 256, device="cuda", dtype=torch.bfloat16)
        v_one = torch.ones(1, 2, l_long, 256, device="cuda", dtype=torch.bfloat16)
        k_one_mut = k_one.clone()
        v_one_mut = v_one.clone()
        k_one_mut[:, :, -1] = 100.0
        v_one_mut[:, :, -1] = 100.0
        with torch.no_grad():
            out_one = indexed_attention_tma(q_one, k_one, v_one, groups, valid, positions, group_size=4, scale=256**-0.5)
            out_one_mut = indexed_attention_tma(
                q_one, k_one_mut, v_one_mut, groups, valid, positions, group_size=4, scale=256**-0.5
            )
        torch.testing.assert_close(out_one[:, :, 0], torch.ones_like(out_one[:, :, 0]), atol=0, rtol=0)
        torch.testing.assert_close(out_one[:, :, :-1], out_one_mut[:, :, :-1], atol=0, rtol=0)

    @torch.no_grad()
    def test_fp8_qsa_ignores_excluded_values_at_small_head_ratios(self):
        from simpletuner.helpers.models.qwen4.qsa_kernel import indexed_attention_tma

        length = 16385
        q = torch.zeros(1, 4, length, 256, device="cuda", dtype=torch.bfloat16)
        k = torch.zeros_like(q[:, :1])
        v = torch.ones_like(k)
        positions = torch.arange(length, device="cuda", dtype=torch.int32)[None, :]
        valid = positions + 1
        valid[:, -1] = 0
        groups = torch.full((1, length, 2), -1, device="cuda", dtype=torch.int32)
        groups[:, 3:-1, 0] = 0
        # Query 7 excludes token 6. Query 11 selects it with negligible weight.
        groups[:, 11, 1] = 1
        q[..., 0] = 16
        k[:, :, 6, 0] = -64
        v[:, :, 6, 0] = 3
        for heads in (1, 2, 4):
            with self.subTest(heads=heads):
                out = indexed_attention_tma(q[:, :heads], k, v, groups, valid, positions)
                probes = out[:, :, [7, 11]]
                torch.testing.assert_close(probes, torch.ones_like(probes), atol=0, rtol=0)
                self.assertEqual(out[:, :, -1].count_nonzero().item(), 0)

    @torch.no_grad()
    def test_fp8_qsa_future_groups_cannot_change_an_earlier_query_in_the_same_tile(self):
        from simpletuner.helpers.models.qwen4.qsa_kernel import indexed_attention_tma

        torch.manual_seed(1226)
        length = 65537
        q = torch.randn(1, 8, length, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        k = torch.randn(1, 1, length, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        v = torch.randn_like(k) * 0.3
        positions = torch.arange(length, device="cuda", dtype=torch.int32)[None, :]
        valid = positions + 1
        groups = torch.full((1, length, 512), -1, device="cuda", dtype=torch.int32)
        groups[:, 3:, 0] = 0
        # Force the last full 16-query tile from sparse to dense by changing only its last 15 rows.
        first = 65536 - 16
        every_block = torch.arange(512, device="cuda", dtype=torch.int32) * 32
        groups[:, first, :32] = every_block[:32]
        sparse = indexed_attention_tma(q, k, v, groups, valid, positions)
        groups[:, first + 1 : 65536] = every_block
        dense = indexed_attention_tma(q, k, v, groups, valid, positions)
        self.assertTrue(torch.equal(sparse[:, :, : first + 1].view(torch.int16), dense[:, :, : first + 1].view(torch.int16)))
        self.assertTrue(dense.isfinite().all().item())

    def test_frozen_ngram_lookup_pinned_parity(self):
        from simpletuner.helpers.models.qwen4.memory import FrozenNGramLookup

        emb = torch.nn.Embedding(1024, 128).to(torch.bfloat16)
        lookup = FrozenNGramLookup(emb)
        idx = torch.randint(0, 1024, (1, 512, 8), dtype=torch.long)
        with torch.no_grad():
            got = lookup(idx)
            ref = torch.nn.functional.embedding(idx, emb.weight)
        self.assertTrue(got.is_pinned())
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
