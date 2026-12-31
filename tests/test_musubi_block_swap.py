import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager, _module_on_device, prepare_musubi_model_for_ddp


class _QuantizedBuffer(torch.Tensor):
    @staticmethod
    def __new__(cls, weight: torch.Tensor, scale: torch.Tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            weight.shape,
            strides=weight.stride(),
            storage_offset=weight.storage_offset(),
            dtype=weight.dtype,
            device=weight.device,
        )

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        self.weight = weight
        self.scale = scale

    def __tensor_flatten__(self):
        return ["weight", "scale"], None

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, _metadata, outer_size=None, outer_stride=None):
        del outer_size, outer_stride
        return cls(inner_tensors["weight"], inner_tensors["scale"])

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise NotImplementedError(f"{cls.__name__} does not implement {func}")


_QuantizedBuffer.__module__ = "sdnq.testing"


class MusubiBlockSwapTests(unittest.TestCase):
    def test_repeated_checkpointed_stream_in_keeps_the_active_ring_slot(self):
        block = nn.Linear(2, 2).requires_grad_(False)
        device = torch.device("cuda")
        manager = MusubiBlockSwapManager([0], torch.device("cpu"), logging.getLogger(__name__))
        state = SimpleNamespace()

        def init_state(owner, _device):
            return manager._h2d_block_states.setdefault(id(owner), state)

        with (
            patch("simpletuner.helpers.musubi_block_swap._module_has_cpu_h2d_payload", side_effect=[True, False]),
            patch.object(manager, "_h2d_state", side_effect=init_state),
            patch.object(manager, "_load_h2d_state") as load,
            patch.object(manager, "_release_h2d_state") as release,
            patch.object(manager, "move_module") as move,
            patch("simpletuner.helpers.musubi_block_swap._module_on_device", return_value=True),
        ):
            manager.stream_in(block, device, checkpointed=True)
            manager.stream_in(block, device, checkpointed=True)
            manager.stream_out(block)

        self.assertEqual(load.call_count, 2)
        release.assert_called_once_with(state)
        move.assert_not_called()

    def test_prepare_for_ddp_ignores_only_frozen_state(self):
        module = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
        module[0].weight.requires_grad_(False)
        module[0].bias.requires_grad_(False)
        module.register_buffer("frozen_scale", torch.ones(1))

        moved, ignored = prepare_musubi_model_for_ddp(module, torch.device("cpu"))

        self.assertEqual(moved, 0)
        self.assertEqual(ignored, 3)
        self.assertEqual(
            module._ddp_params_and_buffers_to_ignore,
            {"0.weight", "0.bias", "frozen_scale"},
        )

    def test_prepare_for_ddp_preserves_existing_ignore_names(self):
        module = nn.Linear(4, 4)
        module.weight.requires_grad_(False)
        module._ddp_params_and_buffers_to_ignore = {"existing"}

        _moved, ignored = prepare_musubi_model_for_ddp(module, torch.device("cpu"))

        self.assertEqual(ignored, 1)
        self.assertEqual(module._ddp_params_and_buffers_to_ignore, {"existing", "weight"})

    def _accelerator_device(self):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        self.skipTest("No accelerator device available for block swap transfer tests")

    def test_quanto_qlinear_streams_without_apply_swap(self):
        try:
            from optimum.quanto import freeze, qint8, quantize
            from optimum.quanto.nn.qlinear import QLinear
        except ImportError as exc:
            self.skipTest(f"Quanto int8 quantization is unavailable: {exc}")

        device = self._accelerator_device()
        block = nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 4))
        quantize(block, weights=qint8)
        freeze(block)
        qlinear = block[0]
        self.assertIsInstance(qlinear, QLinear)

        manager = MusubiBlockSwapManager(
            block_indices=[0],
            offload_device=torch.device("cpu"),
            logger=logging.getLogger(__name__),
        )

        with patch.object(QLinear, "_apply", side_effect=RuntimeError("_apply(): Couldn't swap QLinear.weight")):
            manager.stream_in(block, device)
            self.assertTrue(_module_on_device(block, device))
            self.assertEqual(qlinear.weight.device.type, device.type)
            self.assertEqual(qlinear.weight._data.device.type, device.type)
            self.assertEqual(qlinear.weight._scale.device.type, device.type)
            output = block(torch.randn(2, 4, device=device))
            self.assertEqual(output.device.type, device.type)

            manager.stream_out(block)
            self.assertTrue(_module_on_device(block, torch.device("cpu")))
            self.assertEqual(qlinear.weight.device.type, "cpu")
            self.assertEqual(qlinear.weight._data.device.type, "cpu")
            self.assertEqual(qlinear.weight._scale.device.type, "cpu")

    def test_sdnq_module_streams_without_apply_swap(self):
        device = self._accelerator_device()

        class FakeSDNQLinear(nn.Linear):
            pass

        FakeSDNQLinear.__module__ = "sdnq.training.layers.linear"
        block = nn.Sequential(FakeSDNQLinear(4, 4), nn.SiLU(), FakeSDNQLinear(4, 4))
        for param in block.parameters():
            param.requires_grad_(False)
            param.sdnq_dequantizer = object()
            param.weight = param.detach().clone()
            param.scale = torch.ones(param.shape[0], 1, device=param.device)
        block.to(device)

        manager = MusubiBlockSwapManager(
            block_indices=[0],
            offload_device=torch.device("cpu"),
            logger=logging.getLogger(__name__),
        )

        with patch.object(FakeSDNQLinear, "_apply", side_effect=RuntimeError("_apply(): Couldn't swap SDNQLinear.weight")):
            manager.stream_out(block)
            self.assertTrue(_module_on_device(block, torch.device("cpu")))
            self.assertEqual(block[0].weight.device.type, "cpu")
            self.assertEqual(block[0].weight.scale.device.type, "cpu")

            manager.stream_in(block, device)
            self.assertTrue(_module_on_device(block, device))
            self.assertEqual(block[0].weight.device.type, device.type)
            self.assertEqual(block[0].weight.scale.device.type, device.type)
            output = block(torch.randn(2, 4, device=device))
            self.assertEqual(output.device.type, device.type)

    def test_torchao_payload_leaves_move_to_cpu_before_ring_initialization(self):
        try:
            from torchao.prototype.quantized_training import int8_weight_only_quantized_training
            from torchao.quantization import Float8WeightOnlyConfig, quantize_
        except ImportError as exc:
            self.skipTest(f"TorchAO quantization is unavailable: {exc}")

        device = self._accelerator_device()
        for config in (int8_weight_only_quantized_training(), Float8WeightOnlyConfig()):
            with self.subTest(config=type(config).__name__):
                block = nn.Sequential(nn.Linear(32, 32, dtype=torch.bfloat16))
                quantize_(block, config)
                block[0].weight.requires_grad_(False)
                block.to(device)
                bias = block[0].bias
                weight = block[0].weight
                leaf_names, _ = weight.__tensor_flatten__()
                expected = {name: getattr(weight, name).cpu().float() for name in leaf_names}
                manager = MusubiBlockSwapManager([0], torch.device("cpu"), logging.getLogger(__name__))

                manager.stream_out(block)
                state = manager._h2d_state(block, torch.device("cpu"))

                self.assertIs(block[0].bias, bias)
                self.assertEqual(bias.device.type, device.type)
                self.assertFalse(block[0].weight.requires_grad)
                self.assertTrue(all(leaf.device.type == "cpu" for leaf in state.cpu_leaves))
                for name, original in expected.items():
                    leaf = getattr(block[0].weight, name)
                    self.assertEqual(leaf.device.type, "cpu")
                    torch.testing.assert_close(leaf.float(), original)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA host transfers")
    def test_frozen_block_offload_pins_only_a_single_managed_block(self):
        device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            for count in (1, 2):
                with self.subTest(blocks=count):
                    blocks = [nn.Linear(256, 256).requires_grad_(False) for _ in range(count)]
                    manager = MusubiBlockSwapManager(list(range(count)), torch.device("cpu"), logging.getLogger(__name__))
                    manager.activate(blocks, device, grad_enabled=False)
                    for block in blocks:
                        expected = block.weight.clone()
                        for _ in range(2):
                            block(torch.ones(1, 256, device=device))
                            self.assertTrue(block.weight.is_cpu)
                            self.assertEqual(block.weight.is_pinned(), count == 1)
                            torch.testing.assert_close(block.weight, expected, rtol=0, atol=0)

    def test_stream_out_keeps_trainable_params_on_accelerator(self):
        device = self._accelerator_device()
        block = nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 4))
        for param in block.parameters():
            param.requires_grad_(False)
        block.register_parameter("adapter_weight", nn.Parameter(torch.ones(4, device=device)))
        block.register_buffer("adapter_scalar", torch.ones((), device=device))
        block.to(device)

        manager = MusubiBlockSwapManager(
            block_indices=[0],
            offload_device=torch.device("cpu"),
            logger=logging.getLogger(__name__),
        )

        manager.stream_out(block)

        self.assertEqual(block.adapter_weight.device.type, device.type)
        self.assertEqual(block.adapter_scalar.device.type, device.type)
        self.assertEqual(block[0].weight.device.type, "cpu")

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA is required for the block-swap training lifecycle test",
    )
    def test_checkpointed_training_reoffloads_frozen_blocks_after_backward(self):
        device = torch.device("cuda")

        class AdapterBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Linear(64, 64, bias=False)
                self.adapter_down = nn.Linear(64, 8, bias=False)
                self.adapter_up = nn.Linear(8, 64, bias=False)
                self.base.weight.requires_grad_(False)

            def forward(self, hidden_states):
                return torch.nn.functional.silu(self.base(hidden_states) + self.adapter_up(self.adapter_down(hidden_states)))

        blocks = nn.ModuleList([AdapterBlock().to(device) for _ in range(3)])
        manager = MusubiBlockSwapManager(
            block_indices=list(range(len(blocks))),
            offload_device=torch.device("cpu"),
            logger=logging.getLogger(__name__),
        )
        manager.activate(blocks, device, grad_enabled=True)
        optimizer = torch.optim.SGD(
            [parameter for block in blocks for parameter in block.parameters() if parameter.requires_grad],
            lr=0.01,
        )

        hidden_states = torch.randn(2, 16, 64, device=device, requires_grad=True)
        for block in blocks:
            manager.stream_in(block, device)
            hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
            manager.stream_out(block)

        self.assertTrue(all(block.base.weight.device.type == "cpu" for block in blocks))
        loss = hidden_states.square().mean()
        loss.backward()

        self.assertTrue(all(block.base.weight.device.type == "cpu" for block in blocks))
        self.assertTrue(all(block.adapter_down.weight.device.type == "cuda" for block in blocks))
        self.assertTrue(all(block.adapter_up.weight.device.type == "cuda" for block in blocks))
        self.assertTrue(all(block.adapter_down.weight.grad is not None for block in blocks))
        self.assertTrue(all(block.adapter_up.weight.grad is not None for block in blocks))
        optimizer.step()

    def test_checkpointed_non_ring_defers_offload_until_backward(self):
        device = torch.device("cpu")
        for early_stop in (True, False):
            with self.subTest(early_stop=early_stop):
                block = nn.Linear(8, 8)
                block.weight.requires_grad_(False)
                manager = MusubiBlockSwapManager([0], device, logging.getLogger(__name__))
                manager._ensure_lifecycle_hooks([block], device, grad_enabled=True)
                value = torch.randn(2, 8, requires_grad=True)
                with patch.object(manager, "stream_out", wraps=manager.stream_out) as offload:
                    manager.stream_in(block, device, checkpointed=True)
                    with set_checkpoint_early_stop(early_stop):
                        output = checkpoint(block, value, use_reentrant=False)
                    offload.assert_not_called()
                    manager.stream_out(block)
                    offload.assert_called_once_with(block)

                    output.square().mean().backward()
                    self.assertIsNotNone(value.grad)
                    self.assertEqual(offload.call_count, 2)
                    offload.assert_called_with(block)

                    offload.reset_mock()
                    manager.stream_in(block, device, checkpointed=False)
                    block(value)
                    offload.assert_called_once_with(block)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the H2D ring test")
    def test_checkpointed_blocks_reuse_h2d_ring_storage(self):
        device = torch.device("cuda")

        class AdapterBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Linear(64, 64, bias=False)
                self.adapter = nn.Linear(64, 64, bias=False)
                self.base.weight.requires_grad_(False)

            def forward(self, hidden_states):
                return torch.nn.functional.silu(self.base(hidden_states) + self.adapter(hidden_states))

        blocks = nn.ModuleList([AdapterBlock().to(device) for _ in range(2)])
        manager = MusubiBlockSwapManager(
            block_indices=[0, 1],
            offload_device=torch.device("cpu"),
            logger=logging.getLogger(__name__),
        )
        manager.activate(blocks, device, grad_enabled=True)

        hidden_states = torch.randn(2, 8, 64, device=device, requires_grad=True)
        ring_pointers = []
        for block in blocks:
            manager.stream_in(block, device, checkpointed=True)
            state = manager._h2d_block_states[id(block)]
            ring_pointers.append(state.slot.leaves[0].data_ptr())
            self.assertEqual(state.slot.flat.untyped_storage().data_ptr(), state.slot.leaves[0].untyped_storage().data_ptr())
            self.assertFalse(state.cpu_flat.is_pinned())
            hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
            manager.stream_out(block)

        self.assertEqual(ring_pointers[0], ring_pointers[1])
        copier = manager._h2d_copiers[device]
        self.assertTrue(all(staging.is_pinned() for pool in copier._staging.values() for staging in pool))
        self.assertTrue(all(block.base.weight.device.type == "cpu" for block in blocks))
        hidden_states.square().mean().backward()
        self.assertTrue(all(block.base.weight.device.type == "cpu" for block in blocks))
        self.assertTrue(all(block.adapter.weight.grad is not None for block in blocks))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the quantized H2D ring test")
    def test_checkpointed_quanto_payload_uses_h2d_ring(self):
        try:
            from optimum.quanto import freeze, qint8, quantize
        except ImportError as exc:
            self.skipTest(f"Quanto int8 quantization is unavailable: {exc}")

        device = torch.device("cuda")

        class QuantizedAdapterBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Sequential(nn.Linear(32, 32, bias=False))
                self.adapter = nn.Linear(32, 32, bias=False)

            def forward(self, hidden_states):
                return self.base(hidden_states) + self.adapter(hidden_states)

        block = QuantizedAdapterBlock()
        quantize(block.base, weights=qint8)
        freeze(block.base)
        block.adapter.to(device)
        _moved, ignored = prepare_musubi_model_for_ddp(block, device)
        self.assertIn("base.0.weight", block._ddp_params_and_buffers_to_ignore)
        self.assertGreaterEqual(ignored, 1)
        manager = MusubiBlockSwapManager(
            block_indices=[0],
            offload_device=torch.device("cpu"),
            logger=logging.getLogger(__name__),
        )
        manager.activate([block], device, grad_enabled=True)

        hidden_states = torch.randn(2, 8, 32, device=device, requires_grad=True)
        manager.stream_in(block, device, checkpointed=True)
        self.assertEqual(block.base[0].weight.device.type, "cuda")
        self.assertEqual(block.base[0].weight._data.device.type, "cuda")
        hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
        manager.stream_out(block)
        self.assertEqual(block.base[0].weight.device.type, "cpu")
        self.assertEqual(block.base[0].weight._data.device.type, "cpu")

        hidden_states.square().mean().backward()
        self.assertEqual(block.base[0].weight.device.type, "cpu")
        self.assertIsNotNone(block.adapter.weight.grad)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the quantized H2D ring test")
    def test_checkpointed_quantized_buffer_payload_uses_h2d_ring(self):
        device = torch.device("cuda")

        class QuantizedAdapterBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "quantized_weight",
                    _QuantizedBuffer(torch.randn(32, 32), torch.ones(32, 1)),
                )
                self.adapter = nn.Linear(32, 32, bias=False)

            def forward(self, hidden_states):
                base = hidden_states @ self.quantized_weight.weight.t()
                return base * self.quantized_weight.scale.mean() + self.adapter(hidden_states)

        block = QuantizedAdapterBlock()
        block.adapter.to(device)
        manager = MusubiBlockSwapManager(
            block_indices=[0],
            offload_device=torch.device("cpu"),
            logger=logging.getLogger(__name__),
        )
        manager.activate([block], device, grad_enabled=True)

        hidden_states = torch.randn(2, 8, 32, device=device, requires_grad=True)
        manager.stream_in(block, device, checkpointed=True)
        self.assertEqual(block.quantized_weight.weight.device.type, "cuda")
        self.assertEqual(block.quantized_weight.scale.device.type, "cuda")
        hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
        manager.stream_out(block)
        self.assertEqual(block.quantized_weight.weight.device.type, "cpu")
        self.assertEqual(block.quantized_weight.scale.device.type, "cpu")

        hidden_states.square().mean().backward()
        self.assertEqual(block.quantized_weight.weight.device.type, "cpu")
        self.assertIsNotNone(block.adapter.weight.grad)


if __name__ == "__main__":
    unittest.main()
