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

    def test_only_8192_local_tokens_use_packed_region(self):
        from simpletuner.helpers.models.qwen4.experts import _compiled_int8, select_region

        regular, packed, layer = Mock(), Mock(), object()
        self.assertFalse(_compiled_int8.get())
        for batch, length in ((1, 8192), (2, 4096), (1, 4096), (2, 8192)):
            x = torch.empty((batch, length, 8192), device="meta")
            result = select_region(regular, packed, layer, x, mask=None)
            target = packed if batch * length == 8192 else regular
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
