import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from simpletuner.helpers.models.qwen4.experts import install_hopper_experts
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
        install_hopper_experts([self.layer])
        args = torch.randn(1), torch.zeros(1, dtype=torch.long), torch.ones(1)
        with patch.object(moe, "_extension") as build:
            self.assertIs(self.experts(*args), self.original.return_value)
            self.original.assert_called_once_with(*args)
            build.assert_not_called()
        self.assertEqual(dict(self.experts.named_parameters()), parameters)

    def test_only_eligible_kohaku_calls_use_hopper(self):
        install_hopper_experts([self.layer])
        args = SimpleNamespace(is_cuda=True), object(), object()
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
        install_hopper_experts([self.layer])
        self.assertNotIn("forward", vars(self.experts))

    def test_compiled_experts_share_a_graph(self):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextConfig, Qwen4MoeTextExperts

        config = Qwen4MoeTextConfig(hidden_size=16, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2)
        config._experts_implementation = "batched_mm"
        modules = [Qwen4MoeTextExperts(config) for _ in range(10)]
        install_hopper_experts([SimpleNamespace(mlp=SimpleNamespace(experts=m)) for m in modules])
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
