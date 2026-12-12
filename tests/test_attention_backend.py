import os
import shutil
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from simpletuner.helpers.training import attention_backend as attention_backend_module
from simpletuner.helpers.training.attention_backend import (
    AttentionBackendController,
    AttentionPhase,
    PackedAttentionBackend,
    maybe_metal_flash_rope_attention,
    use_native_sdpa,
)


class TestAttentionBackendPersistence(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self._reset_controller()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        self._reset_controller()

    def _reset_controller(self):
        AttentionBackendController.restore_default()
        AttentionBackendController._active_backend = None
        AttentionBackendController._active_phase = AttentionPhase.TRAIN
        AttentionBackendController._sla_cache = {}
        AttentionBackendController._sla_settings = None
        AttentionBackendController._optimizer = None
        AttentionBackendController._parameter_sink = None
        AttentionBackendController._sink_param_ids = set()
        AttentionBackendController._optimizer_param_ids = set()
        AttentionBackendController._attention_logit_consumer = None
        AttentionBackendController._sla_state_store = {}
        AttentionBackendController._diffusers_backend_context = None
        AttentionBackendController._diffusers_backend_name = None
        AttentionBackendController._metal_flash_attention_extension = None
        AttentionBackendController._metal_flash_attention_health_checked = set()
        attention_backend_module.get_packed_attention_backend.cache_clear()
        attention_backend_module.get_metal_flash_attention_unavailable_reason.cache_clear()
        attention_backend_module._metal_flash_attention_runtime_error.cache_clear()
        attention_backend_module._metal_quantized_flash_attention_runtime_error.cache_clear()

    def test_native_sdpa_restores_backend_on_decode_error(self):
        functional = torch.nn.functional
        native = functional.scaled_dot_product_attention
        with (
            patch.object(functional, "scaled_dot_product_attention_sdpa", native, create=True),
            patch.object(functional, "scaled_dot_product_attention") as active,
        ):
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                with use_native_sdpa():
                    self.assertIs(functional.scaled_dot_product_attention, native)
                    raise RuntimeError("decode failed")
            self.assertIs(functional.scaled_dot_product_attention, active)

    def test_metal_flash_attention_availability_false_when_package_missing(self):
        def fake_import(name):
            if name == "pytorch_custom_op_ffi":
                raise ImportError(name)
            return __import__(name)

        with patch.object(attention_backend_module.importlib, "import_module", side_effect=fake_import):
            self.assertFalse(attention_backend_module.is_metal_flash_attention_available())

    def test_metal_flash_attention_availability_false_when_runtime_parity_fails(self):
        package = SimpleNamespace(is_metal_sdpa_available=lambda: True)
        extension = SimpleNamespace(
            metal_flash_attention_autograd=lambda query, key, value, is_causal=False, scale=0.0: query,
            clear_quantization_mode=lambda: None,
            get_dispatch_stats=lambda: {},
        )

        def fake_import(name):
            if name == "pytorch_custom_op_ffi":
                return package
            if name == "metal_sdpa_extension":
                return extension
            return __import__(name)

        with (
            patch.object(attention_backend_module.importlib, "import_module", side_effect=fake_import),
            patch.object(attention_backend_module, "_metal_flash_attention_runtime_error", return_value="parity failed"),
        ):
            self.assertFalse(attention_backend_module.is_metal_flash_attention_available())
            self.assertIn(
                "parity failed",
                attention_backend_module.get_metal_flash_attention_unavailable_reason(),
            )

    def test_metal_flash_attention_int8_requires_quantization_mode_controls(self):
        package = SimpleNamespace(is_metal_sdpa_available=lambda: True)
        extension = SimpleNamespace(
            metal_quantized_flash_attention_autograd=lambda query, key, value, is_causal=False, scale=0.0: query,
            clear_quantization_mode=lambda: None,
            get_dispatch_stats=lambda: {},
        )

        def fake_import(name):
            if name == "pytorch_custom_op_ffi":
                return package
            if name == "metal_sdpa_extension":
                return extension
            return __import__(name)

        with patch.object(attention_backend_module.importlib, "import_module", side_effect=fake_import):
            self.assertFalse(attention_backend_module.is_metal_flash_attention_available("metal-flash-attention-int8"))
            self.assertIn(
                "set_quantization_mode",
                attention_backend_module.get_metal_flash_attention_unavailable_reason("metal-flash-attention-int8"),
            )

    def test_metal_flash_attention_int8_requires_quantization_constants(self):
        package = SimpleNamespace(is_metal_sdpa_available=lambda: True)
        extension = SimpleNamespace(
            metal_quantized_flash_attention_autograd=lambda query, key, value, is_causal=False, scale=0.0: query,
            clear_quantization_mode=lambda: None,
            set_quantization_mode=lambda precision, mode: None,
            get_dispatch_stats=lambda: {},
        )

        def fake_import(name):
            if name == "pytorch_custom_op_ffi":
                return package
            if name == "metal_sdpa_extension":
                return extension
            return __import__(name)

        with patch.object(attention_backend_module.importlib, "import_module", side_effect=fake_import):
            self.assertFalse(attention_backend_module.is_metal_flash_attention_available("metal-flash-attention-int8"))
            self.assertIn(
                "QUANT_INT8",
                attention_backend_module.get_metal_flash_attention_unavailable_reason("metal-flash-attention-int8"),
            )

    def test_metal_flash_attention_int8_requires_dispatch_stats(self):
        package = SimpleNamespace(is_metal_sdpa_available=lambda: True)
        extension = SimpleNamespace(
            metal_quantized_flash_attention_autograd=lambda query, key, value, is_causal=False, scale=0.0: query,
            clear_quantization_mode=lambda: None,
            set_quantization_mode=lambda precision, mode: None,
            QUANT_INT8=3,
            QUANT_TENSOR_WISE=0,
        )

        def fake_import(name):
            if name == "pytorch_custom_op_ffi":
                return package
            if name == "metal_sdpa_extension":
                return extension
            return __import__(name)

        with patch.object(attention_backend_module.importlib, "import_module", side_effect=fake_import):
            self.assertFalse(attention_backend_module.is_metal_flash_attention_available("metal-flash-attention-int8"))
            self.assertIn(
                "get_dispatch_stats",
                attention_backend_module.get_metal_flash_attention_unavailable_reason("metal-flash-attention-int8"),
            )

    def test_metal_flash_attention_requires_dispatch_stats(self):
        package = SimpleNamespace(is_metal_sdpa_available=lambda: True)
        extension = SimpleNamespace(
            metal_flash_attention_autograd=lambda query, key, value, is_causal=False, scale=0.0: query,
            clear_quantization_mode=lambda: None,
        )

        def fake_import(name):
            if name == "pytorch_custom_op_ffi":
                return package
            if name == "metal_sdpa_extension":
                return extension
            return __import__(name)

        with patch.object(attention_backend_module.importlib, "import_module", side_effect=fake_import):
            self.assertFalse(attention_backend_module.is_metal_flash_attention_available())
            self.assertIn(
                "get_dispatch_stats",
                attention_backend_module.get_metal_flash_attention_unavailable_reason(),
            )

    def test_maybe_metal_flash_rope_attention_dispatches_bshd_layout(self):
        calls = []

        def fake_rope_sdpa(query, key, value, cos, sin, attn_mask, is_causal, scale):
            calls.append((query, key, value, cos, sin, attn_mask, is_causal, scale))
            return query + 1

        extension = SimpleNamespace(rope_scaled_dot_product_attention=fake_rope_sdpa)
        query = torch.zeros(2, 3, 4, 6)
        key = torch.zeros_like(query)
        value = torch.zeros_like(query)
        cos = torch.ones(3, 6)
        sin = torch.zeros(3, 6)

        with patch.object(attention_backend_module.importlib, "import_module", return_value=extension):
            output = maybe_metal_flash_rope_attention(
                query,
                key,
                value,
                (cos, sin),
                backend="metal-flash-attention",
                layout="bshd",
                scale=0.25,
            )

        self.assertIsNotNone(output)
        self.assertEqual(tuple(output.shape), tuple(query.shape))
        self.assertEqual(len(calls), 1)
        self.assertEqual(tuple(calls[0][0].shape), (2, 4, 3, 6))
        self.assertIs(calls[0][3], cos)
        self.assertIs(calls[0][4], sin)
        self.assertFalse(calls[0][6])
        self.assertEqual(calls[0][7], 0.25)

    def test_maybe_metal_flash_rope_attention_converts_complex_tables(self):
        calls = []

        def fake_rope_sdpa(query, key, value, cos, sin, attn_mask, is_causal, scale):
            calls.append((cos, sin))
            return query

        extension = SimpleNamespace(rope_scaled_dot_product_attention=fake_rope_sdpa)
        query = torch.zeros(1, 2, 3, 4)
        rotary = torch.tensor([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]])

        with patch.object(attention_backend_module.importlib, "import_module", return_value=extension):
            output = maybe_metal_flash_rope_attention(
                query,
                query,
                query,
                rotary,
                backend="metal-flash-attention",
                layout="bhsd",
            )

        self.assertIsNotNone(output)
        self.assertEqual(len(calls), 1)
        cos, sin = calls[0]
        self.assertTrue(torch.equal(cos, torch.tensor([[1, 1, 3, 3], [5, 5, 7, 7]], dtype=cos.dtype)))
        self.assertTrue(torch.equal(sin, torch.tensor([[2, 2, 4, 4], [6, 6, 8, 8]], dtype=sin.dtype)))

    def test_maybe_metal_flash_rope_attention_skips_when_logit_consumer_active(self):
        query = torch.zeros(1, 2, 3, 4)
        rotary = (torch.ones(2, 4), torch.zeros(2, 4))
        AttentionBackendController.register_attention_logit_consumer(lambda payload: None)

        with patch.object(attention_backend_module.importlib, "import_module") as import_module:
            output = maybe_metal_flash_rope_attention(
                query,
                query,
                query,
                rotary,
                backend="metal-flash-attention",
                layout="bhsd",
            )

        self.assertIsNone(output)
        import_module.assert_not_called()

    def test_metal_flash_attention_installs_sdpa_wrapper(self):
        calls = []
        quantization_mode_calls = []

        def fake_original(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            calls.append((query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa))
            return query + 1

        extension = SimpleNamespace(
            clear_quantization_mode=lambda: quantization_mode_calls.append("clear"),
        )
        config = type("Config", (object,), {"attention_mechanism": "metal-flash-attention"})()

        with (
            patch.object(AttentionBackendController, "_load_metal_flash_attention_extension", return_value=extension),
            patch.object(AttentionBackendController, "_metal_flash_attention_should_fallback", return_value=False),
        ):
            AttentionBackendController.apply(config, AttentionPhase.TRAIN)
            query = torch.zeros(1, 1, 2, 4)
            key = torch.zeros_like(query)
            value = torch.zeros_like(query)
            with patch.object(torch.nn.functional, "scaled_dot_product_attention_sdpa", fake_original, create=True):
                output = torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True, scale=0.5)

        self.assertEqual(AttentionBackendController._active_backend, "metal-flash-attention")
        self.assertTrue(torch.equal(output, torch.ones_like(query)))
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0][3])
        self.assertEqual(calls[0][4], 0.0)
        self.assertTrue(calls[0][5])
        self.assertEqual(calls[0][6], 0.5)
        self.assertFalse(calls[0][7])
        self.assertEqual(quantization_mode_calls, ["clear"])

    def test_metal_flash_attention_int8_configures_quantized_dispatcher(self):
        calls = []
        quantization_mode_calls = []

        def fake_original(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            calls.append((query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa))
            return query + 1

        extension = SimpleNamespace(
            set_quantization_mode=lambda precision, mode: quantization_mode_calls.append((precision, mode)),
            clear_quantization_mode=lambda: quantization_mode_calls.append("clear"),
            QUANT_INT8=30,
            QUANT_TENSOR_WISE=10,
        )
        config = type("Config", (object,), {"attention_mechanism": "metal-flash-attention-int8"})()

        with (
            patch.object(AttentionBackendController, "_load_metal_flash_attention_extension", return_value=extension),
            patch.object(AttentionBackendController, "_metal_flash_attention_should_fallback", return_value=False),
        ):
            AttentionBackendController.apply(config, AttentionPhase.TRAIN)
            query = torch.zeros(1, 1, 2, 4)
            key = torch.zeros_like(query)
            value = torch.zeros_like(query)
            with patch.object(torch.nn.functional, "scaled_dot_product_attention_sdpa", fake_original, create=True):
                output = torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True, scale=0.5)

        self.assertEqual(AttentionBackendController._active_backend, "metal-flash-attention-int8")
        self.assertTrue(torch.equal(output, torch.ones_like(query)))
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0][3])
        self.assertEqual(calls[0][4], 0.0)
        self.assertTrue(calls[0][5])
        self.assertEqual(calls[0][6], 0.5)
        self.assertFalse(calls[0][7])
        self.assertEqual(quantization_mode_calls, [(30, 10)])

    def test_restore_default_clears_metal_flash_attention_quantization_mode(self):
        quantization_mode_calls = []

        def fake_quantized_sdpa(query, key, value, is_causal=False, scale=0.0, target_precision=0, quant_mode=0):
            return query

        extension = SimpleNamespace(
            metal_quantized_flash_attention_autograd=fake_quantized_sdpa,
            set_quantization_mode=lambda precision, mode: quantization_mode_calls.append((precision, mode)),
            clear_quantization_mode=lambda: quantization_mode_calls.append("clear"),
            QUANT_INT8=3,
            QUANT_TENSOR_WISE=0,
        )
        config = type("Config", (object,), {"attention_mechanism": "metal-flash-attention-int8"})()

        with (
            patch.object(AttentionBackendController, "_load_metal_flash_attention_extension", return_value=extension),
            patch.object(AttentionBackendController, "_metal_flash_attention_should_fallback", return_value=False),
        ):
            AttentionBackendController.apply(config, AttentionPhase.TRAIN)
            AttentionBackendController.restore_default()

        self.assertEqual(quantization_mode_calls, [(3, 0), "clear"])
        self.assertIsNone(AttentionBackendController._metal_flash_attention_extension)

    def test_metal_flash_attention_int4_profile_uses_target_precision_4(self):
        profile = attention_backend_module._METAL_FLASH_ATTENTION_PROFILES["metal-flash-attention-int4"]

        self.assertEqual(profile.target_precision, 4)
        self.assertEqual(profile.quant_mode, 0)
        self.assertEqual(profile.target_precision_constant, "QUANT_INT4")
        self.assertEqual(profile.quant_mode_constant, "QUANT_TENSOR_WISE")

    def test_metal_flash_attention_wrapper_falls_back_when_unsupported(self):
        calls = []

        def fake_metal_sdpa(query, key, value, is_causal=False, scale=0.0):
            calls.append((query, key, value, is_causal, scale))
            return query + 1

        def fake_original(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            return query + 2

        extension = SimpleNamespace(metal_flash_attention_autograd=fake_metal_sdpa)
        config = type("Config", (object,), {"attention_mechanism": "metal-flash-attention"})()

        with (
            patch.object(AttentionBackendController, "_load_metal_flash_attention_extension", return_value=extension),
            patch.object(AttentionBackendController, "_metal_flash_attention_should_fallback", return_value=True),
        ):
            AttentionBackendController.apply(config, AttentionPhase.TRAIN)
            query = torch.zeros(1, 1, 2, 4)
            key = torch.zeros_like(query)
            value = torch.zeros_like(query)
            with patch.object(torch.nn.functional, "scaled_dot_product_attention_sdpa", fake_original, create=True):
                output = torch.nn.functional.scaled_dot_product_attention(query, key, value, dropout_p=0.1)

        self.assertTrue(torch.equal(output, torch.full_like(query, 2)))
        self.assertEqual(calls, [])

    def test_call_original_sdpa_uses_keyword_only_arguments(self):
        query = torch.zeros(1, 1, 2, 4)

        output = AttentionBackendController._call_original_sdpa(
            query,
            query,
            query,
            None,
            0.0,
            False,
            None,
            False,
        )

        self.assertEqual(output.shape, query.shape)

    def test_metal_flash_attention_runtime_check_reports_failure(self):
        result = SimpleNamespace(returncode=1, stdout="extension crashed", stderr="")

        with patch.object(attention_backend_module.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "runtime check failed"):
                AttentionBackendController._check_metal_flash_attention_runtime()

        self.assertEqual(AttentionBackendController._metal_flash_attention_health_checked, set())

    def test_metal_flash_attention_fallback_conditions(self):
        query = torch.zeros(1, 1, 2, 4)

        self.assertTrue(
            AttentionBackendController._metal_flash_attention_should_fallback(
                query,
                query,
                query,
                None,
                0.0,
                False,
                False,
            )
        )
        self.assertTrue(
            AttentionBackendController._metal_flash_attention_should_fallback(
                query,
                query,
                query,
                None,
                0.1,
                False,
                False,
            )
        )

    @unittest.skipUnless(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        "Requires MPS.",
    )
    def test_metal_flash_attention_dispatches_only_verified_fp32_mps_shape(self):
        query = torch.zeros(1, 4, 64, 64, device="mps", dtype=torch.float32)
        transposed_query = torch.zeros(1, 64, 4, 64, device="mps", dtype=torch.float32).transpose(1, 2)
        single_head_query = torch.zeros(1, 1, 8, 16, device="mps", dtype=torch.float32)
        fp16_query = torch.zeros_like(query, dtype=torch.float16)
        bf16_query = torch.zeros_like(query, dtype=torch.bfloat16)
        mask = torch.zeros(1, 1, 64, 64, device="mps", dtype=torch.bool)
        two_dimensional_query = torch.zeros(2, 4, device="mps", dtype=torch.float32)

        self.assertFalse(
            AttentionBackendController._metal_flash_attention_should_fallback(
                query,
                query,
                query,
                None,
                0.0,
                False,
                False,
            )
        )
        self.assertFalse(
            AttentionBackendController._metal_flash_attention_should_fallback(
                transposed_query,
                transposed_query,
                transposed_query,
                None,
                0.0,
                False,
                False,
            )
        )
        self.assertFalse(
            AttentionBackendController._metal_flash_attention_should_fallback(
                single_head_query,
                single_head_query,
                single_head_query,
                None,
                0.0,
                False,
                False,
            )
        )
        self.assertFalse(
            AttentionBackendController._metal_flash_attention_should_fallback(
                fp16_query,
                fp16_query,
                fp16_query,
                None,
                0.0,
                False,
                False,
            )
        )
        self.assertFalse(
            AttentionBackendController._metal_flash_attention_should_fallback(
                bf16_query,
                bf16_query,
                bf16_query,
                None,
                0.0,
                False,
                False,
            )
        )
        self.assertFalse(
            AttentionBackendController._metal_flash_attention_should_fallback(
                query,
                query,
                query,
                mask,
                0.0,
                False,
                False,
            )
        )
        self.assertFalse(
            AttentionBackendController._metal_flash_attention_should_fallback(
                query,
                query,
                query,
                None,
                0.0,
                True,
                False,
            )
        )
        # Causal training is eligible: UMFA's causal backward passes exact
        # parity for both transposed masking codegen paths.
        causal_training_query = query.detach().clone().requires_grad_(True)
        self.assertFalse(
            AttentionBackendController._metal_flash_attention_should_fallback(
                causal_training_query,
                causal_training_query,
                causal_training_query,
                None,
                0.0,
                True,
                False,
            )
        )
        with torch.no_grad():
            self.assertFalse(
                AttentionBackendController._metal_flash_attention_should_fallback(
                    causal_training_query,
                    causal_training_query,
                    causal_training_query,
                    None,
                    0.0,
                    True,
                    False,
                )
            )
        self.assertTrue(
            AttentionBackendController._metal_flash_attention_should_fallback(
                query.to(torch.int32),
                query.to(torch.int32),
                query.to(torch.int32),
                None,
                0.0,
                False,
                False,
            )
        )
        self.assertTrue(
            AttentionBackendController._metal_flash_attention_should_fallback(
                two_dimensional_query,
                two_dimensional_query,
                two_dimensional_query,
                None,
                0.0,
                False,
                False,
            )
        )

    def test_save_checkpoint_no_state(self):
        AttentionBackendController._active_backend = "sla"
        AttentionBackendController.on_save_checkpoint(self.tmpdir, is_main_process=True)
        self.assertFalse(os.path.exists(os.path.join(self.tmpdir, "sla_attention.pt")))

    def test_round_trip_serialization(self):
        sample_state = {"proj_l.weight": torch.ones(1, 1), "proj_l.bias": torch.zeros(1)}
        AttentionBackendController._sla_state_store = {(128, "bf16"): sample_state}
        AttentionBackendController._sla_settings = {
            "topk": 0.2,
            "feature_map": "softmax",
            "blkq": 64,
            "blkk": 64,
        }
        AttentionBackendController._active_backend = "sla"

        AttentionBackendController.on_save_checkpoint(self.tmpdir, is_main_process=True)
        payload_path = os.path.join(self.tmpdir, "sla_attention.pt")
        self.assertTrue(os.path.exists(payload_path))

        AttentionBackendController._sla_state_store = {}
        AttentionBackendController._sla_settings = None
        AttentionBackendController.on_load_checkpoint(self.tmpdir)

        self.assertIn((128, "bf16"), AttentionBackendController._sla_state_store)
        restored = AttentionBackendController._sla_state_store[(128, "bf16")]
        self.assertTrue(torch.equal(restored["proj_l.weight"], sample_state["proj_l.weight"]))
        self.assertTrue(torch.equal(restored["proj_l.bias"], sample_state["proj_l.bias"]))
        self.assertEqual(
            AttentionBackendController._sla_settings,
            {
                "topk": 0.2,
                "feature_map": "softmax",
                "blkq": 64,
                "blkk": 64,
            },
        )

    def test_force_proj_fp32(self):
        class DummyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj_l = torch.nn.Linear(4, 4, dtype=torch.bfloat16)

        module = DummyModule()
        AttentionBackendController._force_proj_fp32(module)
        self.assertEqual(module.proj_l.weight.dtype, torch.float32)
        self.assertEqual(module.proj_l.bias.dtype, torch.float32)

    def test_enable_diffusers_backend_context(self):
        if not attention_backend_module._DIFFUSERS_BACKEND_ALIASES:
            self.skipTest("Diffusers attention backend helpers unavailable in this environment.")

        config = type("Config", (object,), {"attention_mechanism": "native-math"})()
        AttentionBackendController.apply(config, AttentionPhase.TRAIN)
        self.assertEqual(AttentionBackendController._diffusers_backend_name, "native-math")
        AttentionBackendController.restore_default()
        self.assertIsNone(AttentionBackendController._diffusers_backend_name)

    def test_native_math_controls_legacy_diffusers_processor(self):
        from diffusers.models.attention_processor import Attention, AttnProcessor2_0

        attention = Attention(query_dim=32, heads=4, dim_head=8, processor=AttnProcessor2_0())
        hidden_states = torch.randn(1, 8, 32, requires_grad=True)
        config = SimpleNamespace(attention_mechanism="native-math")
        AttentionBackendController.apply(config, AttentionPhase.TRAIN)

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            attention(hidden_states).sum().backward()

        operators = {event.key for event in profile.key_averages()}
        self.assertIn("aten::_scaled_dot_product_attention_math", operators)
        self.assertFalse(any("flash_attention" in operator for operator in operators))
        self.assertTrue(torch.isfinite(hidden_states.grad).all())

    def test_native_math_restores_sdpa_selection_on_backend_switch(self):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            AttentionBackendController.apply(SimpleNamespace(attention_mechanism="native-math"), AttentionPhase.TRAIN)
            self.assertTrue(torch.backends.cuda.math_sdp_enabled())
            self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
            AttentionBackendController.apply(SimpleNamespace(attention_mechanism="native"), AttentionPhase.TRAIN)
            self.assertFalse(torch.backends.cuda.math_sdp_enabled())
            self.assertTrue(torch.backends.cuda.flash_sdp_enabled())
            AttentionBackendController.restore_default()

    def test_native_sdpa_variants_restore_selection_across_phases(self):
        enabled = {
            "native-math": torch.backends.cuda.math_sdp_enabled,
            "native-flash": torch.backends.cuda.flash_sdp_enabled,
            "native-efficient": torch.backends.cuda.mem_efficient_sdp_enabled,
            "native-cudnn": torch.backends.cuda.cudnn_sdp_enabled,
        }
        original = {name: check() for name, check in enabled.items()}
        for backend in ("native-math", "native-flash", "native-efficient"):
            with self.subTest(backend=backend):
                config = SimpleNamespace(attention_mechanism=backend)
                for phase in (AttentionPhase.TRAIN, AttentionPhase.EVAL, AttentionPhase.TRAIN):
                    AttentionBackendController.apply(config, phase)
                    self.assertEqual(
                        {name: check() for name, check in enabled.items()}, {name: name == backend for name in enabled}
                    )
                AttentionBackendController.restore_default()
                self.assertEqual({name: check() for name, check in enabled.items()}, original)

    def test_cudnn_selection_is_rejected(self):
        for backend in ("cudnn", "native-cudnn", "native_cudnn", "_native_cudnn"):
            with self.subTest(backend=backend):
                torch.backends.cuda.enable_cudnn_sdp(True)
                with self.assertRaisesRegex(ValueError, "cuDNN SDPA is disabled"):
                    AttentionBackendController.apply(SimpleNamespace(attention_mechanism=backend), AttentionPhase.TRAIN)
                self.assertFalse(torch.backends.cuda.cudnn_sdp_enabled())
                self.assertIsNone(AttentionBackendController._resolve_diffusers_backend(backend))

    def test_default_and_phase_switches_keep_cudnn_disabled(self):
        for backend in ("native", "diffusers", "kohaku-fa-auto"):
            with (
                self.subTest(backend=backend),
                patch.object(attention_backend_module, "get_kohaku_fa_unavailable_reason", return_value="No CUDA GPU"),
            ):
                for phase in (AttentionPhase.TRAIN, AttentionPhase.EVAL, AttentionPhase.TRAIN):
                    torch.backends.cuda.enable_cudnn_sdp(True)
                    AttentionBackendController.apply(SimpleNamespace(attention_mechanism=backend), phase)
                    self.assertFalse(torch.backends.cuda.cudnn_sdp_enabled())
                torch.backends.cuda.enable_cudnn_sdp(True)
                AttentionBackendController.restore_default()
                self.assertFalse(torch.backends.cuda.cudnn_sdp_enabled())

    def test_context_cleanup_does_not_restore_cudnn(self):
        torch.backends.cuda.enable_cudnn_sdp(True)
        context = torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        context.__enter__()
        AttentionBackendController._diffusers_backend_context = context

        AttentionBackendController.restore_default()

        self.assertFalse(torch.backends.cuda.cudnn_sdp_enabled())

    def test_cli_and_webui_choices_exclude_cudnn(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import field_registry

        field = field_registry.get_field("attention_mechanism")
        self.assertNotIn("cudnn", [choice["value"] for choice in field.choices])
        action = get_argument_parser()._option_string_actions["--attention_mechanism"]
        self.assertNotIn("cudnn", action.choices)

    def test_hub_backend_omits_empty_kernel_user_agent(self):
        if not attention_backend_module._DIFFUSERS_BACKEND_ALIASES:
            self.skipTest("Diffusers attention backend helpers unavailable in this environment.")

        calls = []
        kernels_module = ModuleType("kernels")
        kernels_utils_module = ModuleType("kernels.utils")

        def fake_hf_api(*args, **kwargs):
            calls.append(dict(kwargs))
            return object()

        kernels_module.get_kernel = lambda *args, **kwargs: object()
        kernels_utils_module.get_kernel = lambda *args, **kwargs: object()
        kernels_utils_module.HfApi = fake_hf_api

        class DummyContext:
            def __enter__(self):
                kernels_utils_module.HfApi(library_name="kernels", user_agent="")

            def __exit__(self, *args):
                return None

        with (
            patch.dict(sys.modules, {"kernels": kernels_module, "kernels.utils": kernels_utils_module}),
            patch.object(attention_backend_module, "_check_attention_backend_requirements"),
            patch.object(attention_backend_module, "diffusers_attention_backend", return_value=DummyContext()),
        ):
            AttentionBackendController._enable_diffusers_backend(
                "flash-attn-3-hub",
                object(),
                trust_remote_code=True,
            )

        self.assertEqual(calls, [{"library_name": "kernels", "user_agent": None}])
        self.assertIs(kernels_utils_module.HfApi, fake_hf_api)

    def test_packed_backend_dispatches_fixed_qkvpacked(self):
        class DummyKernel:
            @staticmethod
            def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False):
                return qkv[:, :, 0]

        backend = PackedAttentionBackend("dummy", DummyKernel())
        qkv = torch.randn(2, 4, 3, 2, 8)

        output = backend.qkvpacked(qkv)

        self.assertTrue(torch.equal(output, qkv[:, :, 0]))

    def test_packed_backend_dispatches_varlen_qkvpacked_with_bool_mask(self):
        calls = {}

        class DummyKernel:
            @staticmethod
            def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False):
                return qkv[:, :, 0]

            @staticmethod
            def flash_attn_varlen_qkvpacked_func(
                qkv, cu_seqlens, max_seqlen, dropout_p=0.0, softmax_scale=None, causal=False
            ):
                calls["qkv"] = qkv
                calls["cu_seqlens"] = cu_seqlens
                calls["max_seqlen"] = max_seqlen
                return qkv[:, 0]

        backend = PackedAttentionBackend("dummy", DummyKernel())
        qkv = torch.arange(2 * 4 * 3 * 1 * 2, dtype=torch.float32).view(2, 4, 3, 1, 2)
        mask = torch.tensor([[1, 1, 0, 1], [0, 1, 1, 0]], dtype=torch.bool)

        output = backend.qkvpacked(qkv, attention_mask=mask)

        expected = torch.zeros(2, 4, 1, 2)
        expected[mask] = qkv[:, :, 0][mask]
        self.assertTrue(torch.equal(output, expected))
        self.assertTrue(torch.equal(calls["cu_seqlens"].cpu(), torch.tensor([0, 3, 5], dtype=torch.int32)))
        self.assertEqual(calls["max_seqlen"], 3)
        self.assertEqual(calls["qkv"].shape, (5, 3, 1, 2))

    def test_packed_backend_dispatches_varlen_unpacked_when_qkvpacked_unavailable(self):
        calls = {}

        class DummyKernel:
            @staticmethod
            def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False):
                return qkv[:, :, 0]

            @staticmethod
            def flash_attn_varlen_func(
                query,
                key,
                value,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                dropout_p=0.0,
                softmax_scale=None,
                causal=False,
            ):
                calls["query"] = query
                calls["key"] = key
                calls["value"] = value
                calls["cu_seqlens_q"] = cu_seqlens_q
                calls["cu_seqlens_k"] = cu_seqlens_k
                calls["max_seqlen_q"] = max_seqlen_q
                calls["max_seqlen_k"] = max_seqlen_k
                return query

        backend = PackedAttentionBackend("dummy", DummyKernel())
        qkv = torch.arange(2 * 4 * 3 * 1 * 2, dtype=torch.float32).view(2, 4, 3, 1, 2)
        mask = torch.tensor([[1, 1, 0, 1], [0, 1, 1, 0]], dtype=torch.bool)

        output = backend.qkvpacked(qkv, attention_mask=mask)

        expected = torch.zeros(2, 4, 1, 2)
        expected[mask] = qkv[:, :, 0][mask]
        self.assertTrue(torch.equal(output, expected))
        self.assertTrue(torch.equal(calls["cu_seqlens_q"].cpu(), torch.tensor([0, 3, 5], dtype=torch.int32)))
        self.assertTrue(torch.equal(calls["cu_seqlens_k"].cpu(), torch.tensor([0, 3, 5], dtype=torch.int32)))
        self.assertEqual(calls["max_seqlen_q"], 3)
        self.assertEqual(calls["max_seqlen_k"], 3)
        self.assertEqual(calls["query"].shape, (5, 1, 2))
        self.assertTrue(torch.equal(calls["key"], qkv[:, :, 1][mask]))
        self.assertTrue(torch.equal(calls["value"], qkv[:, :, 2][mask]))

    def test_packed_backend_varlen_unpacked_supports_fa3_signature_without_dropout(self):
        calls = {}

        class DummyKernel:
            @staticmethod
            def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False):
                return qkv[:, :, 0]

            @staticmethod
            def flash_attn_varlen_func(
                query,
                key,
                value,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                seqused_q=None,
                seqused_k=None,
                softmax_scale=None,
                causal=False,
            ):
                calls["seqused_q"] = seqused_q
                calls["seqused_k"] = seqused_k
                calls["softmax_scale"] = softmax_scale
                calls["causal"] = causal
                return value

        backend = PackedAttentionBackend("dummy-fa3", DummyKernel())
        qkv = torch.arange(2 * 4 * 3 * 1 * 2, dtype=torch.float32).view(2, 4, 3, 1, 2)
        mask = torch.tensor([[1, 1, 0, 1], [0, 1, 1, 0]], dtype=torch.bool)

        output = backend.qkvpacked(qkv, attention_mask=mask, causal=True, softmax_scale=0.5)

        expected = torch.zeros(2, 4, 1, 2)
        expected[mask] = qkv[:, :, 2][mask]
        self.assertTrue(torch.equal(output, expected))
        self.assertIsNone(calls["seqused_q"])
        self.assertIsNone(calls["seqused_k"])
        self.assertEqual(calls["softmax_scale"], 0.5)
        self.assertTrue(calls["causal"])

    def test_auto_packed_backend_prefers_fa2_hub_for_varlen_qkvpacked(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        ):
            self.assertEqual(
                attention_backend_module._select_packed_backend(None, require_varlen_qkvpacked=True),
                "flash2-hub",
            )
            self.assertEqual(attention_backend_module._select_packed_backend(None), "flash3-hub")

    def test_packed_backend_accepts_config_fa2_hub_varlen_alias(self):
        self.assertEqual(
            attention_backend_module._select_packed_backend("flash-attn-varlen-hub"),
            "flash-attn-varlen-hub",
        )

    def test_packed_hub_backend_passes_trust_remote_code_without_touching_telemetry(self):
        calls = []
        constants_module = ModuleType("huggingface_hub.constants")
        constants_module.HF_HUB_DISABLE_TELEMETRY = True
        kernels_module = ModuleType("kernels")

        class DummyKernel:
            @staticmethod
            def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False):
                return qkv[:, :, 0]

        def fake_get_kernel(target, **kwargs):
            calls.append((target, dict(kwargs), constants_module.HF_HUB_DISABLE_TELEMETRY))
            return DummyKernel()

        kernels_module.get_kernel = fake_get_kernel

        with patch.dict(
            sys.modules,
            {
                "huggingface_hub.constants": constants_module,
                "kernels": kernels_module,
            },
        ):
            backend = attention_backend_module.get_packed_attention_backend("flash-attn-varlen-hub")

        self.assertEqual(backend.name, "flash-attn-varlen-hub")
        self.assertEqual(calls, [("kernels-community/flash-attn2", {"trust_remote_code": True, "version": 3}, True)])
        self.assertTrue(constants_module.HF_HUB_DISABLE_TELEMETRY)

    def test_packed_hub_backend_omits_unknown_kernel_version(self):
        calls = []
        kernels_module = ModuleType("kernels")

        class DummyKernel:
            @staticmethod
            def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False):
                return qkv[:, :, 0]

        def fake_get_kernel(target, **kwargs):
            calls.append((target, dict(kwargs)))
            return DummyKernel()

        kernels_module.get_kernel = fake_get_kernel

        with patch.dict(sys.modules, {"kernels": kernels_module}):
            kernel = attention_backend_module._get_hub_kernel("example/custom-kernel")

        self.assertIsInstance(kernel, DummyKernel)
        self.assertEqual(calls, [("example/custom-kernel", {"trust_remote_code": True})])
