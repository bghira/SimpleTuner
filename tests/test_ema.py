import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from simpletuner.helpers.training import ema as ema_module
from simpletuner.helpers.training.ema import EMAModel


class TestEMAModel(unittest.TestCase):
    def setUp(self):
        # Set up a simple model and its parameters
        self.model = torch.nn.Linear(10, 5)  # Simple linear model
        self.args = type(
            "Args",
            (),
            {"ema_update_interval": None, "ema_device": "cpu", "ema_cpu_only": True},
        )
        self.accelerator = None  # For simplicity, assuming no accelerator in tests
        self.ema_model = EMAModel(
            args=self.args,
            accelerator=self.accelerator,
            parameters=self.model.parameters(),
            decay=0.999,
            min_decay=0.999,  # Force decay to be 0.999
            update_after_step=-1,  # Ensure decay is used from step 1
            use_ema_warmup=False,  # Disable EMA warmup
            foreach=False,
        )

    def test_ema_initialization(self):
        """Test that the EMA model initializes correctly."""
        self.assertEqual(len(self.ema_model.shadow_params), len(list(self.model.parameters())))
        for shadow_param, model_param in zip(self.ema_model.shadow_params, self.model.parameters()):
            self.assertTrue(torch.equal(shadow_param, model_param))

    def test_ema_step(self):
        """Test that the EMA model updates correctly after a step."""
        # Perform a model parameter update
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        dummy_input = torch.randn(1, 10)  # Adjust to match input size
        dummy_output = self.model(dummy_input)
        loss = dummy_output.sum()  # A dummy loss function
        loss.backward()
        optimizer.step()

        # Save a copy of the model parameters after the update but before the EMA update.
        model_params = [p.clone() for p in self.model.parameters()]
        # Save a copy of the shadow parameters before the EMA update.
        shadow_params_before = [p.clone() for p in self.ema_model.shadow_params]

        # Perform an EMA update
        self.ema_model.step(self.model.parameters(), global_step=1)
        decay = self.ema_model.cur_decay_value  # This should be 0.999

        # Verify that the decay used is as expected
        self.assertAlmostEqual(decay, 0.999, places=6, msg="Decay value is not as expected.")

        # Verify shadow parameters have changed
        for shadow_param, shadow_param_before in zip(self.ema_model.shadow_params, shadow_params_before):
            self.assertFalse(
                torch.equal(shadow_param, shadow_param_before),
                "Shadow parameters did not update correctly.",
            )

        # Compute and check expected shadow parameter values
        for shadow_param, shadow_param_before, model_param in zip(
            self.ema_model.shadow_params, shadow_params_before, self.model.parameters()
        ):
            expected_shadow = decay * shadow_param_before + (1 - decay) * model_param
            self.assertTrue(
                torch.allclose(shadow_param, expected_shadow, atol=1e-6),
                f"Shadow parameter does not match expected value.",
            )

    def test_copy_through_warmup_then_fixed_decay(self):
        parameter = torch.nn.Parameter(torch.tensor([0.0]))
        ema_model = EMAModel(
            args=self.args,
            accelerator=None,
            parameters=[parameter],
            decay=0.9,
            warmup_steps=3,
            foreach=False,
        )

        with torch.no_grad():
            parameter.fill_(1.0)
        ema_model.step([parameter], global_step=1)
        self.assertEqual(ema_model.cur_decay_value, 0.0)
        self.assertTrue(torch.equal(ema_model.shadow_params[0], parameter))

        with torch.no_grad():
            parameter.fill_(2.0)
        ema_model.step([parameter], global_step=2)
        self.assertEqual(ema_model.cur_decay_value, 0.0)
        self.assertTrue(torch.equal(ema_model.shadow_params[0], parameter))

        with torch.no_grad():
            parameter.fill_(3.0)
        ema_model.step([parameter], global_step=3)
        self.assertEqual(ema_model.cur_decay_value, 0.9)
        self.assertTrue(torch.allclose(ema_model.shadow_params[0], torch.tensor([2.1])))

        state_dict = ema_model.state_dict(exclude_params=True)
        self.assertEqual(state_dict["warmup_steps"], 3)

    def test_low_precision_parameters_accumulate_small_updates_in_fp32(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            for dtype in (torch.bfloat16, torch.float16):
                for foreach in (False, True):
                    with self.subTest(device=device, dtype=dtype, foreach=foreach):
                        parameter = torch.nn.Parameter(torch.ones(4, dtype=dtype, device=device))
                        frozen = torch.nn.Parameter(torch.ones(4, dtype=dtype, device=device), requires_grad=False)
                        ema_model = EMAModel(
                            args=self.args,
                            accelerator=None,
                            parameters=[parameter, frozen],
                            decay=0.995,
                            min_decay=0.995,
                            foreach=foreach,
                        )
                        with torch.no_grad():
                            parameter.add_(torch.finfo(dtype).eps)
                            frozen.fill_(2.0)
                        expected = torch.ones(4, dtype=torch.float32, device=device)
                        with patch("torch._foreach_sub_", wraps=torch._foreach_sub_) as foreach_sub:
                            for step in range(2, 130):
                                expected.sub_(0.005 * (expected - parameter.float()))
                                ema_model.step([parameter, frozen], global_step=step)

                        self.assertEqual(ema_model.shadow_params[0].dtype, torch.float32)
                        torch.testing.assert_close(ema_model.shadow_params[0], expected, rtol=0, atol=1e-7)
                        self.assertTrue(torch.all(ema_model.shadow_params[0] > 1.0))
                        torch.testing.assert_close(ema_model.shadow_params[1], frozen.float())
                        self.assertEqual(foreach_sub.call_count, 128 if foreach else 0)
                        self.assertEqual(parameter.dtype, dtype)

    def test_device_transfers_preserve_fp32_accumulator(self):
        parameter = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        ema_model = EMAModel(args=self.args, accelerator=None, parameters=[parameter])
        ema_model.shadow_params[0].fill_(1.001)

        self.assertIs(ema_model.cpu(), ema_model)
        self.assertIs(ema_model.to(device="cpu", non_blocking=True), ema_model)

        self.assertEqual(ema_model.shadow_params[0].dtype, torch.float32)
        torch.testing.assert_close(ema_model.shadow_params[0], torch.full((4,), 1.001))

    def test_validation_copy_and_restore_preserve_model_dtype_and_ema_precision(self):
        for foreach in (False, True):
            with self.subTest(foreach=foreach):
                parameter = torch.nn.Parameter(torch.full((4,), 2.0, dtype=torch.bfloat16))
                ema_model = EMAModel(args=self.args, accelerator=None, parameters=[parameter], foreach=foreach)
                ema_model.shadow_params[0].fill_(1.001)
                shadow_before = ema_model.shadow_params[0].clone()
                original = parameter.detach().clone()

                ema_model.store([parameter])
                ema_model.copy_to([parameter])
                self.assertEqual(parameter.dtype, torch.bfloat16)
                torch.testing.assert_close(parameter, shadow_before.to(torch.bfloat16))
                ema_model.restore([parameter])

                torch.testing.assert_close(parameter, original)
                self.assertEqual(ema_model.shadow_params[0].dtype, torch.float32)
                torch.testing.assert_close(ema_model.shadow_params[0], shadow_before, rtol=0, atol=0)

    def test_device_snapshot_does_not_move_or_alias_student_weights(self):
        param = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        ema = EMAModel(args=self.args, accelerator=None, parameters=[param])
        ema.shadow_params[0].zero_()
        with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("Unexpected CPU transfer")):
            ema.store([param], on_device=True)
            ema.copy_to([param])
            torch.testing.assert_close(param, torch.zeros_like(param))
            ema.restore([param])
        torch.testing.assert_close(param, torch.ones_like(param))
        self.assertIsNone(ema.temp_stored_params)

    def test_checkpoint_resume_preserves_fp32_and_loads_legacy_bf16_shadows(self):
        for saved_dtype in (torch.float32, torch.bfloat16):
            with self.subTest(saved_dtype=saved_dtype), tempfile.TemporaryDirectory() as temp_dir:
                parameter = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
                ema_model = EMAModel(args=self.args, accelerator=None, parameters=[parameter], foreach=False)
                state = ema_model.state_dict()
                state["shadow_params.0"] = torch.full((4,), 1.001, dtype=saved_dtype)
                state["optimization_step"] = 37000
                state["decay"] = 0.995
                path = os.path.join(temp_dir, "ema.pt")
                torch.save(state, path)

                ema_model.load_state_dict(path)
                self.assertEqual(ema_model.optimization_step, 37000)
                self.assertEqual(ema_model.shadow_params[0].dtype, torch.float32)
                torch.testing.assert_close(ema_model.shadow_params[0], state["shadow_params.0"].float(), rtol=0, atol=0)

                with torch.no_grad():
                    parameter.fill_(1.0078125)
                expected = state["shadow_params.0"].float()
                expected = expected - 0.005 * (expected - parameter.float())
                ema_model.step([parameter], global_step=37001)
                torch.testing.assert_close(ema_model.shadow_params[0], expected, rtol=0, atol=1e-7)

                ema_model.save_state_dict(path)
                saved = torch.load(path, weights_only=True)
                self.assertEqual(saved["shadow_params.0"].dtype, torch.float32)
                torch.testing.assert_close(saved["shadow_params.0"], expected, rtol=0, atol=1e-7)

    def test_save_and_load_state_dict(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "ema_model_state.pth")
            self.ema_model.warmup_steps = 7

            # Save the state
            self.ema_model.save_state_dict(temp_path)

            # Create a new EMA model and load the state
            new_ema_model = EMAModel(
                args=self.args,
                accelerator=self.accelerator,
                parameters=self.model.parameters(),
                decay=0.999,
            )
            new_ema_model.load_state_dict(temp_path)

            # Check that the new EMA model's shadow parameters match the saved state
            for shadow_param, new_shadow_param in zip(self.ema_model.shadow_params, new_ema_model.shadow_params):
                self.assertTrue(torch.equal(shadow_param, new_shadow_param))
            self.assertEqual(new_ema_model.warmup_steps, 7)

    def test_load_state_dict_normalises_warmup_steps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "ema_model_state.pth")
            state_dict = self.ema_model.state_dict()
            state_dict["warmup_steps"] = -4
            torch.save(state_dict, temp_path)

            self.ema_model.load_state_dict(temp_path)

            self.assertEqual(self.ema_model.warmup_steps, 0)

    def test_state_dict_gathers_dtensor_before_detach(self):
        class FakeDTensor:
            def __init__(self):
                self.full_tensor_called = False

            def full_tensor(self):
                self.full_tensor_called = True
                return torch.ones(2, 2)

            def detach(self):
                raise AssertionError("DTensor detach should not be called before materialization.")

        fake_dtensor = FakeDTensor()
        original_dtensor = ema_module.DTensor
        try:
            ema_module.DTensor = FakeDTensor
            self.ema_model.shadow_params = [fake_dtensor]

            state_dict = self.ema_model.state_dict()
        finally:
            ema_module.DTensor = original_dtensor

        self.assertTrue(fake_dtensor.full_tensor_called)
        self.assertTrue(torch.equal(state_dict["shadow_params.0"], torch.ones(2, 2)))

    def test_copy_to_handles_reordered_parameters(self):
        class MixedParamModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight_a = torch.nn.Parameter(torch.zeros(2, 2))
                self.weight_b = torch.nn.Parameter(torch.zeros(1, 1, 1, 3))

        model = MixedParamModule()
        args = type(
            "Args",
            (),
            {"ema_update_interval": None, "ema_device": "cpu", "ema_cpu_only": True},
        )
        ema_model = EMAModel(
            args=args,
            accelerator=None,
            parameters=model.parameters(),
            decay=0.5,
            foreach=True,
            update_after_step=-1,
        )

        with torch.no_grad():
            ema_model.shadow_params[0].fill_(3.0)
            ema_model.shadow_params[1].fill_(7.0)

        ema_model.copy_to(reversed(list(model.parameters())))

        self.assertTrue(torch.allclose(model.weight_a, torch.full_like(model.weight_a, 3.0)))
        self.assertTrue(torch.allclose(model.weight_b, torch.full_like(model.weight_b, 7.0)))

    def test_copy_to_subset_of_parameters(self):
        class SmallModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight_a = torch.nn.Parameter(torch.zeros(2, 2))
                self.weight_b = torch.nn.Parameter(torch.zeros(1, 1, 1, 3))

        model = SmallModule()
        args = type(
            "Args",
            (),
            {"ema_update_interval": None, "ema_device": "cpu", "ema_cpu_only": True},
        )
        ema_model = EMAModel(
            args=args,
            accelerator=None,
            parameters=model.parameters(),
            decay=0.5,
            foreach=False,
            update_after_step=-1,
        )

        with torch.no_grad():
            ema_model.shadow_params[0].fill_(5.0)
            ema_model.shadow_params[1].fill_(9.0)

        # Only copy the second parameter (subset of tracked params).
        ema_model.copy_to([model.weight_b])

        self.assertTrue(torch.allclose(model.weight_a, torch.zeros_like(model.weight_a)))
        self.assertTrue(torch.allclose(model.weight_b, torch.full_like(model.weight_b, 9.0)))

    def test_copy_to_ignores_untracked_superset_parameters(self):
        class PartialModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight_a = torch.nn.Parameter(torch.zeros(2, 2))
                self.weight_b = torch.nn.Parameter(torch.zeros(1, 1, 1, 3))

        model = PartialModule()
        args = type(
            "Args",
            (),
            {"ema_update_interval": None, "ema_device": "cpu", "ema_cpu_only": True},
        )

        # Track only one parameter in EMA (simulating LoRA-only or frozen base weights).
        ema_model = EMAModel(
            args=args,
            accelerator=None,
            parameters=[model.weight_a],
            decay=0.5,
            foreach=False,
            update_after_step=-1,
        )

        with torch.no_grad():
            ema_model.shadow_params[0].fill_(4.0)

        # Pass the full parameter list (tracked + untracked); only tracked params should update.
        ema_model.copy_to(model.parameters())

        self.assertTrue(torch.allclose(model.weight_a, torch.full_like(model.weight_a, 4.0)))
        self.assertTrue(torch.allclose(model.weight_b, torch.zeros_like(model.weight_b)))

    def test_store_and_restore_with_reordered_parameters(self):
        class SmallModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight_a = torch.nn.Parameter(torch.ones(2, 2))
                self.weight_b = torch.nn.Parameter(torch.ones(1, 1, 1, 3))

        model = SmallModule()
        original_params = [param.clone() for param in model.parameters()]
        args = type(
            "Args",
            (),
            {"ema_update_interval": None, "ema_device": "cpu", "ema_cpu_only": True},
        )
        ema_model = EMAModel(
            args=args,
            accelerator=None,
            parameters=model.parameters(),
            decay=0.5,
            foreach=False,
            update_after_step=-1,
        )

        ema_model.store(model.parameters())
        with torch.no_grad():
            for param in model.parameters():
                param.add_(5.0)

        ema_model.restore(reversed(list(model.parameters())))

        for param, expected in zip(model.parameters(), original_params):
            self.assertTrue(torch.equal(param, expected))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA for mixed-device EMA handling.")
    def test_mixed_device_parameters_disable_foreach(self):
        mixed_model = torch.nn.Module()
        mixed_model.register_parameter("cpu_weight", torch.nn.Parameter(torch.ones(2, 2, device="cpu")))
        mixed_model.register_parameter("cuda_weight", torch.nn.Parameter(torch.ones(2, 2, device="cuda")))

        args = type(
            "Args",
            (),
            {"ema_update_interval": None, "ema_device": "cpu", "ema_cpu_only": True},
        )
        ema_model = EMAModel(
            args=args,
            accelerator=None,
            parameters=mixed_model.parameters(),
            decay=0.5,
            foreach=True,
            update_after_step=-1,
        )
        ema_model.to(device="cpu")

        # Ensure the EMA step does not raise due to mixed CPU/CUDA parameters.
        ema_model.step(mixed_model.parameters(), global_step=2)

        self.assertIsNotNone(ema_model.cur_decay_value)
        self.assertTrue(all(param.device.type == "cpu" for param in ema_model.shadow_params))


if __name__ == "__main__":
    unittest.main()
