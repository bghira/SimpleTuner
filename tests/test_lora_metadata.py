import os
import tempfile
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from accelerate.utils import DistributedType
from safetensors import safe_open
from safetensors.torch import save_file

from simpletuner.helpers.models.common import ModelFoundation, ModelTypes, PipelineTypes
from simpletuner.helpers.models.sdxl.model import SDXL
from simpletuner.helpers.training.save_hooks import (
    MODEL_SPEC_VERSION,
    SaveHookManager,
    _materialize_fsdp2_state_dict_for_save,
    _materialize_state_dict_for_save,
)


class _DummyAccelerator:
    is_main_process = True
    distributed_type = DistributedType.NO
    device = torch.device("cpu")
    state = None

    def unwrap_model(self, model):
        return model

    def get_state_dict(self, model, unwrap=False):
        return model.state_dict()


class _DummyBaseModule:
    def __init__(self, name):
        self.name = name
        self.peft_config = {
            "default": SimpleNamespace(to_dict=lambda: {"name": name}),
        }


class _DummyTrainedComponent(_DummyBaseModule):
    def parameters(self):
        return []


class _DummyControlNet(_DummyTrainedComponent):
    pass


class _DummyTextEncoder(_DummyBaseModule):
    pass


class _DummyModel:
    MODEL_CLASS = _DummyTrainedComponent
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: object(),
        PipelineTypes.IMG2IMG: object(),
        PipelineTypes.CONTROLNET: object(),
    }

    def __init__(self, trained_component, text_encoder=None):
        self._trained_component = trained_component
        self._text_encoders = {0: text_encoder} if text_encoder is not None else {}
        self.save_lora_weights = MagicMock()

    def get_trained_component(self, unwrap_model=False, base_model=False):
        return self._trained_component

    def get_text_encoder(self, index: int):
        return self._text_encoders.get(index)


class _DummyExportPipeline:
    transformer_name = "transformer"

    @classmethod
    def save_pretrained(cls, *args, **kwargs):
        return None


class _DummyBrokenExportPipeline(_DummyExportPipeline):
    transformer_name = ""


class _DummyExportComponent(torch.nn.Module):
    def __init__(self, width=2):
        super().__init__()
        self.config = SimpleNamespace(width=width)
        self.weight = torch.nn.Parameter(torch.arange(float(width)).reshape(1, width))
        self.bias = torch.nn.Parameter(torch.ones(width))
        self.frozen = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    @classmethod
    def from_config(cls, config):
        return cls(width=config.width)


class _DummyFullModel(_DummyModel):
    MODEL_CLASS = _DummyExportComponent
    MODEL_TYPE = ModelTypes.TRANSFORMER
    DEFAULT_PIPELINE_TYPE = PipelineTypes.TEXT2IMG

    def __init__(self, trained_component, pipeline_class=_DummyExportPipeline, controlnet=False):
        super().__init__(trained_component=trained_component)
        self.config = SimpleNamespace(controlnet=controlnet)
        self.PIPELINE_CLASSES = {
            PipelineTypes.TEXT2IMG: pipeline_class,
            PipelineTypes.IMG2IMG: pipeline_class,
            PipelineTypes.CONTROLNET: pipeline_class,
        }


class _DummySavePipeline:
    @classmethod
    def save_lora_weights(
        cls,
        save_directory,
        transformer_lora_layers=None,
        save_function=None,
        weight_name=None,
        safe_serialization=True,
        **kwargs,
    ):
        if save_function is None:
            raise ValueError("save_function is required for this test pipeline")
        filename = os.path.join(save_directory, weight_name or "pytorch_lora_weights.safetensors")
        packed = {f"transformer.{key}": value for key, value in (transformer_lora_layers or {}).items()}
        save_function(packed, filename)


class _DummyDiffusersSavePipeline(_DummySavePipeline):
    @classmethod
    def save_lora_weights(cls, save_directory, transformer_lora_layers=None, save_function=None, **kwargs):
        filename = os.path.join(save_directory, kwargs.get("weight_name") or "pytorch_lora_weights.safetensors")
        packed = {f"transformer.{key}": value for key, value in (transformer_lora_layers or {}).items()}
        (save_function or save_file)(packed, filename)


class _DummySDXLSavePipeline:
    @classmethod
    def save_lora_weights(
        cls,
        save_directory,
        unet_lora_layers=None,
        text_encoder_lora_layers=None,
        text_encoder_2_lora_layers=None,
        save_function=None,
        weight_name=None,
        safe_serialization=True,
        **kwargs,
    ):
        if save_function is None:
            raise ValueError("save_function is required for this test pipeline")
        filename = os.path.join(save_directory, weight_name or "pytorch_lora_weights.safetensors")
        packed = {}
        packed.update({f"unet.{key}": value for key, value in (unet_lora_layers or {}).items()})
        packed.update({f"text_encoder.{key}": value for key, value in (text_encoder_lora_layers or {}).items()})
        packed.update({f"text_encoder_2.{key}": value for key, value in (text_encoder_2_lora_layers or {}).items()})
        save_function(packed, filename)


class _DummySaveModel:
    PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: _DummySavePipeline, PipelineTypes.CONTROLNET: _DummySavePipeline}
    COMFYUI_LORA_PRESERVE_COMPONENT_PREFIXES = None
    _convert_lora_state_dict_to_comfyui = ModelFoundation._convert_lora_state_dict_to_comfyui

    def __init__(self, model_family, lora_format="comfyui", controlnet=False):
        self.config = SimpleNamespace(model_family=model_family, lora_format=lora_format, controlnet=controlnet)


class _DummySDXLSaveModel(_DummySaveModel):
    PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: _DummySDXLSavePipeline, PipelineTypes.CONTROLNET: _DummySDXLSavePipeline}
    _convert_lora_state_dict_to_comfyui = SDXL._convert_lora_state_dict_to_comfyui


class _DummyArtifactModel(_DummyModel):
    """Routes _save_lora through the real ModelFoundation.save_lora_weights so a file is written."""

    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: _DummyDiffusersSavePipeline,
        PipelineTypes.CONTROLNET: _DummyDiffusersSavePipeline,
    }

    def __init__(self, trained_component, text_encoder=None):
        super().__init__(trained_component=trained_component, text_encoder=text_encoder)
        self.config = SimpleNamespace(model_family="sdxl", lora_format="diffusers", controlnet=False)
        self.save_lora_weights = lambda *args, **kwargs: ModelFoundation.save_lora_weights(self, *args, **kwargs)


class _DummyLoadPipeline:
    @staticmethod
    def lora_state_dict(_input_dir):
        return {"transformer.bad_adapter.lora_A.weight": torch.ones(1, 1)}


class _DummyLoadModel:
    PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: _DummyLoadPipeline}
    MODEL_TYPE = SimpleNamespace(value="transformer")
    CONTROLNET_LORA_STATE_DICT_PREFIX = "controlnet"
    AUTO_LORA_FORMAT_DETECTION = False
    _collect_wrapped_component_classes = ModelFoundation._collect_wrapped_component_classes
    _convert_lora_state_dict_from_comfyui = ModelFoundation._convert_lora_state_dict_from_comfyui

    def __init__(self):
        self.model = torch.nn.Linear(1, 1)
        self.controlnet = None
        self.text_encoders = []
        self.config = SimpleNamespace(controlnet=False, lora_format="diffusers", train_text_encoder=False)

    def unwrap_model(self, model):
        return model

    def _apply_alpha_scaling(self, *_args, **_kwargs):
        return None


_ema_stub = SimpleNamespace(
    store=lambda *args, **kwargs: None, copy_to=lambda *args, **kwargs: None, restore=lambda *args, **kwargs: None
)


class SaveHookMetadataTests(unittest.TestCase):
    def _make_manager(self, args_overrides=None, text_encoder=None):
        args = {
            "use_ema": False,
            "model_type": "lora",
            "lora_type": "standard",
            "controlnet": False,
            "validation_using_datasets": False,
        }
        if args_overrides:
            args.update(args_overrides)
        args = SimpleNamespace(**args)

        trained_component = _DummyTrainedComponent("transformer")
        model = _DummyModel(trained_component=trained_component, text_encoder=text_encoder)

        accelerator = _DummyAccelerator()
        manager = SaveHookManager(
            args=args,
            model=model,
            ema_model=_ema_stub,
            accelerator=accelerator,
            use_deepspeed_optimizer=False,
        )
        return manager, model, trained_component

    def test_manager_rejects_invalid_default_pipeline_type(self):
        args = SimpleNamespace(
            use_ema=False,
            model_type="lora",
            lora_type="standard",
            controlnet=False,
            validation_using_datasets=False,
        )
        trained_component = _DummyTrainedComponent("transformer")
        model = _DummyModel(trained_component=trained_component)
        model.DEFAULT_PIPELINE_TYPE = None

        with self.assertRaisesRegex(ValueError, "DEFAULT_PIPELINE_TYPE"):
            SaveHookManager(
                args=args,
                model=model,
                ema_model=_ema_stub,
                accelerator=_DummyAccelerator(),
                use_deepspeed_optimizer=False,
            )

    def test_materialize_state_dict_for_save_expands_dtensor_like_values(self):
        class DTensor:
            def __init__(self):
                self.full_tensor_called = False

            def full_tensor(self):
                self.full_tensor_called = True
                return torch.tensor([[1.0, 2.0]], device="cpu")

        dtensor = DTensor()
        regular = torch.tensor([3.0], requires_grad=True)

        materialized = _materialize_state_dict_for_save({"dtensor": dtensor, "regular": regular})

        self.assertTrue(dtensor.full_tensor_called)
        self.assertEqual(materialized["dtensor"].device.type, "cpu")
        self.assertFalse(materialized["regular"].requires_grad)
        self.assertTrue(materialized["regular"].is_contiguous())
        self.assertIsNot(materialized["regular"], regular)

    def test_peer_restores_replicated_ema_from_main_rank_checkpoint(self):
        from simpletuner.helpers.training.ema import EMAModel

        manager, model, _ = self._make_manager(args_overrides={"use_ema": True, "model_type": "full"})
        model.fuse_qkv_projections = MagicMock()
        parameter = torch.nn.Parameter(torch.ones(2))
        manager.ema_model = EMAModel(manager.args, manager.accelerator, [parameter])
        manager.ema_model.optimization_step = 17
        with tempfile.TemporaryDirectory() as tmpdir:
            manager._save_ema_state(tmpdir, is_main_process=True)
            manager.accelerator.is_main_process = False
            manager.ema_model.shadow_params[0].zero_()
            manager.ema_model.optimization_step = 0
            manager._load_ema_state(tmpdir)
        torch.testing.assert_close(manager.ema_model.shadow_params[0], torch.ones(2))
        self.assertEqual(manager.ema_model.optimization_step, 17)

    def test_ema_checkpoint_errors_propagate(self):
        manager, model, _ = self._make_manager(args_overrides={"use_ema": True, "model_type": "full"})
        model.fuse_qkv_projections = MagicMock()
        manager.ema_model = MagicMock()
        manager.ema_model.save_state_dict.side_effect = OSError("disk full")
        manager.ema_model.load_state_dict.side_effect = ValueError("invalid shadow weights")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(OSError, "disk full"):
                manager._save_ema_state(directory, is_main_process=True)
            with self.assertRaisesRegex(ValueError, "invalid shadow weights"):
                manager._load_ema_state(directory)

    def test_fsdp2_ema_save_uses_distributed_checkpoint(self):
        manager, _, _ = self._make_manager(args_overrides={"use_ema": True, "model_type": "full"})
        manager.accelerator.distributed_type = DistributedType.FSDP
        manager.accelerator.state = SimpleNamespace(fsdp_plugin=SimpleNamespace(fsdp_version=2))
        manager.ema_model = SimpleNamespace(
            shadow_params=[torch.ones(2), torch.zeros(3)],
            state_dict=lambda exclude_params=False: {"decay": 0.95, "optimization_step": 12},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("simpletuner.helpers.training.save_hooks.dcp.save") as save_checkpoint:
                manager._save_ema_state(tmpdir, is_main_process=True)

            ema_dir = os.path.join(tmpdir, "transformer_ema")
            save_checkpoint.assert_called_once()
            self.assertEqual(save_checkpoint.call_args.kwargs["checkpoint_id"], ema_dir)
            self.assertEqual(list(save_checkpoint.call_args.args[0].keys()), ["shadow_params.0", "shadow_params.1"])
            metadata = torch.load(os.path.join(ema_dir, "ema_metadata.pt"), map_location="cpu", weights_only=True)

        self.assertEqual(metadata["decay"], 0.95)
        self.assertEqual(metadata["optimization_step"], 12)

    def test_fsdp2_ema_load_uses_distributed_checkpoint_and_metadata(self):
        manager, _, _ = self._make_manager(args_overrides={"use_ema": True, "model_type": "full"})
        manager.accelerator.distributed_type = DistributedType.FSDP
        manager.accelerator.state = SimpleNamespace(fsdp_plugin=SimpleNamespace(fsdp_version=2))
        manager.ema_model = SimpleNamespace(shadow_params=[torch.ones(2)], decay=0.1, optimization_step=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ema_dir = os.path.join(tmpdir, "transformer_ema")
            os.makedirs(ema_dir, exist_ok=True)
            torch.save({"decay": 0.99, "optimization_step": 42}, os.path.join(ema_dir, "ema_metadata.pt"))

            with patch("simpletuner.helpers.training.save_hooks.dcp.load") as load_checkpoint:
                manager._load_ema_state(tmpdir)

            load_checkpoint.assert_called_once()
            self.assertEqual(load_checkpoint.call_args.kwargs["checkpoint_id"], ema_dir)
            self.assertEqual(list(load_checkpoint.call_args.args[0].keys()), ["shadow_params.0"])

        self.assertEqual(manager.ema_model.decay, 0.99)
        self.assertEqual(manager.ema_model.optimization_step, 42)

    def test_validate_fsdp2_pipeline_export_rejects_old_accelerate(self):
        trained_component = _DummyExportComponent()
        model = _DummyFullModel(trained_component=trained_component)
        manager = SaveHookManager(
            args=SimpleNamespace(
                use_ema=False,
                model_type="full",
                lora_type="standard",
                controlnet=False,
                validation_using_datasets=False,
            ),
            model=model,
            ema_model=_ema_stub,
            accelerator=_DummyAccelerator(),
            use_deepspeed_optimizer=False,
        )
        manager.accelerator.distributed_type = DistributedType.FSDP
        manager.accelerator.state = SimpleNamespace(fsdp_plugin=SimpleNamespace(fsdp_version=2))

        with patch("simpletuner.helpers.training.save_hooks.compare_versions", return_value=False) as compare_versions:
            with self.assertRaisesRegex(RuntimeError, "accelerate>=1.8.0"):
                manager.validate_fsdp2_pipeline_export()

        compare_versions.assert_called_once_with("accelerate", ">=", "1.8.0")
        self.assertIsNone(manager.fsdp2_pipeline_export_spec)

    def test_validate_fsdp2_pipeline_export_populates_spec(self):
        trained_component = _DummyExportComponent(width=3)
        trained_component.nextlat_predictor = torch.nn.Linear(3, 3)
        model = _DummyFullModel(trained_component=trained_component)
        manager = SaveHookManager(
            args=SimpleNamespace(
                use_ema=False,
                model_type="full",
                lora_type="standard",
                controlnet=False,
                validation_using_datasets=False,
            ),
            model=model,
            ema_model=_ema_stub,
            accelerator=_DummyAccelerator(),
            use_deepspeed_optimizer=False,
        )
        manager.accelerator.distributed_type = DistributedType.FSDP
        manager.accelerator.state = SimpleNamespace(fsdp_plugin=SimpleNamespace(fsdp_version=2))

        with patch("simpletuner.helpers.training.save_hooks.compare_versions", return_value=True) as compare_versions:
            manager.validate_fsdp2_pipeline_export()

        compare_versions.assert_called_once_with("accelerate", ">=", "1.8.0")
        self.assertIsNotNone(manager.fsdp2_pipeline_export_spec)
        self.assertEqual(manager.fsdp2_pipeline_export_spec.pipeline_type, PipelineTypes.TEXT2IMG)
        self.assertEqual(manager.fsdp2_pipeline_export_spec.component_name, "transformer")
        self.assertIs(manager.fsdp2_pipeline_export_spec.model_class, _DummyExportComponent)
        self.assertEqual(manager.fsdp2_pipeline_export_spec.model_config.width, 3)

    def test_validate_fsdp2_pipeline_export_rejects_invalid_component_registration(self):
        trained_component = _DummyExportComponent()
        model = _DummyFullModel(trained_component=trained_component, pipeline_class=_DummyBrokenExportPipeline)
        manager = SaveHookManager(
            args=SimpleNamespace(
                use_ema=False,
                model_type="full",
                lora_type="standard",
                controlnet=False,
                validation_using_datasets=False,
            ),
            model=model,
            ema_model=_ema_stub,
            accelerator=_DummyAccelerator(),
            use_deepspeed_optimizer=False,
        )
        manager.accelerator.distributed_type = DistributedType.FSDP
        manager.accelerator.state = SimpleNamespace(fsdp_plugin=SimpleNamespace(fsdp_version=2))

        with patch("simpletuner.helpers.training.save_hooks.compare_versions", return_value=True) as compare_versions:
            with self.assertRaisesRegex(RuntimeError, "registered pipeline component"):
                manager.validate_fsdp2_pipeline_export()

        compare_versions.assert_called_once_with("accelerate", ">=", "1.8.0")

    def test_ema_export_keeps_training_heads_in_resume_state(self):
        from diffusers import UNet2DModel

        from simpletuner.helpers.training.ema import EMAModel

        component = UNet2DModel(
            sample_size=8,
            block_out_channels=(8,),
            down_block_types=("DownBlock2D",),
            up_block_types=("UpBlock2D",),
            norm_num_groups=4,
        )
        component.conv_in.bias.requires_grad_(False)
        component.nextlat_predictor = torch.nn.Linear(8, 8)
        component.crepa_projector = torch.nn.Linear(8, 8)
        manager, model, _ = self._make_manager(
            args_overrides={"model_type": "full", "use_ema": True, "ema_device": "cpu", "ema_cpu_only": True}
        )
        model._trained_component = component
        # Deliberately track in a different order from the inference model.
        params = [p for p in reversed(list(component.parameters())) if p.requires_grad]
        manager.ema_model = EMAModel(
            manager.args, None, parameters=params, model_cls=UNet2DModel, model_config=component.config
        )
        expected = component.conv_in.weight.detach().clone()
        with torch.no_grad():
            component.conv_in.weight.add_(1)
        with tempfile.TemporaryDirectory() as root, patch.object(manager, "_build_modelspec_metadata", return_value={}):
            output = os.path.join(root, "checkpoint-1")
            os.makedirs(output)
            manager._save_full_model([], [], output, distributed_type=DistributedType.NO)
            directory = os.path.join(output, manager.ema_model_subdir)
            exported, info = UNet2DModel.from_pretrained(directory, output_loading_info=True)
            self.assertFalse(info["unexpected_keys"])
            self.assertFalse(info["missing_keys"])
            torch.testing.assert_close(exported.conv_in.weight, expected)
            torch.testing.assert_close(exported.conv_in.bias, component.conv_in.bias)
            state = torch.load(os.path.join(directory, "ema_model.pt"), weights_only=True)
            self.assertEqual(sum(key.startswith("shadow_params.") for key in state), len(params))

    def test_materialize_fsdp2_state_dict_for_save_applies_ema_weights(self):
        component = _DummyExportComponent(width=2)
        accelerator = _DummyAccelerator()
        accelerator.distributed_type = DistributedType.FSDP
        accelerator.state = SimpleNamespace(fsdp_plugin=SimpleNamespace(fsdp_version=2))
        ema_weight = torch.full_like(component.weight, 9.0)
        ema_bias = torch.full_like(component.bias, 7.0)
        ema_model = SimpleNamespace(
            shadow_params=[ema_weight, ema_bias],
            _tracked_param_ids=[id(component.weight), id(component.bias)],
        )

        state_dict = _materialize_fsdp2_state_dict_for_save(accelerator, component, ema_model=ema_model)

        self.assertEqual(state_dict["weight"].device.type, "cpu")
        self.assertTrue(torch.equal(state_dict["weight"], ema_weight))
        self.assertTrue(torch.equal(state_dict["bias"], ema_bias))
        self.assertTrue(torch.equal(state_dict["frozen"], component.frozen.detach().cpu()))

    def test_save_hook_collects_metadata_for_transformer_and_text_encoder(self):
        text_encoder = _DummyTextEncoder("text_encoder")
        manager, model, trained_component = self._make_manager(text_encoder=text_encoder)

        lora_state = {"weight": torch.tensor([1.0])}
        with (
            patch("simpletuner.helpers.training.save_hooks.get_peft_model_state_dict", return_value=lora_state),
            patch(
                "simpletuner.helpers.training.save_hooks.convert_state_dict_to_diffusers",
                side_effect=lambda sd, original_type=None: sd,
            ),
        ):
            with tempfile.TemporaryDirectory() as tmpdir:
                models = [trained_component, text_encoder]
                weights = [object() for _ in models]
                manager._save_lora(models=models, weights=weights, output_dir=tmpdir)

        call_args = model.save_lora_weights.call_args
        self.assertIsNotNone(call_args, "save_lora_weights was not invoked")
        kwargs = call_args.kwargs

        self.assertIn("transformer_lora_adapter_metadata", kwargs)
        self.assertEqual(kwargs["transformer_lora_adapter_metadata"], {"name": "transformer"})

        self.assertIn("text_encoder_lora_adapter_metadata", kwargs)
        self.assertEqual(kwargs["text_encoder_lora_adapter_metadata"], {"name": "text_encoder"})

        self.assertNotIn("text_encoder_2_lora_adapter_metadata", kwargs)
        self.assertIn("transformer_lora_layers", kwargs)

    def test_save_hook_handles_controlnet_metadata(self):
        text_encoder = _DummyTextEncoder("text_encoder")
        manager, model, trained_component = self._make_manager(
            args_overrides={"controlnet": True}, text_encoder=text_encoder
        )
        controlnet_module = _DummyControlNet("controlnet")

        lora_state = {"weight": torch.tensor([2.0])}
        with (
            patch("simpletuner.helpers.training.save_hooks.get_peft_model_state_dict", return_value=lora_state),
            patch(
                "simpletuner.helpers.training.save_hooks.convert_state_dict_to_diffusers",
                side_effect=lambda sd, original_type=None: sd,
            ),
        ):
            with tempfile.TemporaryDirectory() as tmpdir:
                models = [controlnet_module, text_encoder]
                weights = [object() for _ in models]
                manager._save_lora(models=models, weights=weights, output_dir=tmpdir)

        kwargs = model.save_lora_weights.call_args.kwargs
        self.assertIn("controlnet_lora_adapter_metadata", kwargs)
        self.assertEqual(kwargs["controlnet_lora_adapter_metadata"], {"name": "controlnet"})
        self.assertNotIn("transformer_lora_adapter_metadata", kwargs)
        self.assertIn("text_encoder_lora_adapter_metadata", kwargs)

    def test_save_hook_writes_denoiser_lora_in_peft_naming(self):
        manager, model, trained_component = self._make_manager()

        lora_state = {
            "transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(4, 8),
            "transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 4),
            "transformer_blocks.0.ff.up.lora_A.weight": torch.zeros(4, 8),
            "transformer_blocks.0.ff.up.lora_B.weight": torch.zeros(8, 4),
        }
        with patch("simpletuner.helpers.training.save_hooks.get_peft_model_state_dict", return_value=lora_state):
            with tempfile.TemporaryDirectory() as tmpdir:
                manager._save_lora(models=[trained_component], weights=[object()], output_dir=tmpdir)

        written = model.save_lora_weights.call_args.kwargs["transformer_lora_layers"]
        self.assertEqual(set(written), set(lora_state))
        for key in written:
            self.assertTrue(key.endswith((".lora_A.weight", ".lora_B.weight")), key)
            self.assertNotIn(".lora.down", key)
            self.assertNotIn(".lora.up", key)

    def test_save_hook_never_writes_a_mixed_naming_scheme(self):
        lora_state = {
            "transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(4, 8),
            "transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 4),
            "transformer_blocks.0.ff.up.lora_A.weight": torch.zeros(4, 8),
            "transformer_blocks.0.ff.up.lora_B.weight": torch.zeros(8, 4),
        }

        for use_ema in (False, True):
            with self.subTest(use_ema=use_ema):
                manager, model, trained_component = self._make_manager(args_overrides={"use_ema": use_ema})
                with patch("simpletuner.helpers.training.save_hooks.get_peft_model_state_dict", return_value=lora_state):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        manager._save_lora(models=[trained_component], weights=[object()], output_dir=tmpdir)

                calls = model.save_lora_weights.call_args_list
                self.assertEqual(len(calls), 2 if use_ema else 1)
                for call in calls:
                    written = call.kwargs["transformer_lora_layers"]
                    schemes = {"peft" if (".lora_A." in key or ".lora_B." in key) else "diffusers" for key in written}
                    self.assertEqual(schemes, {"peft"}, written)

    def test_saved_denoiser_file_uses_peft_naming(self):
        args = SimpleNamespace(
            use_ema=False,
            model_type="lora",
            lora_type="standard",
            controlnet=False,
            validation_using_datasets=False,
            model_family="sdxl",
            model_flavour="base-1.0",
            tracker_run_name="run-name",
            resolution=1024,
        )
        trained_component = _DummyTrainedComponent("transformer")
        manager = SaveHookManager(
            args=args,
            model=_DummyArtifactModel(trained_component=trained_component),
            ema_model=_ema_stub,
            accelerator=_DummyAccelerator(),
            use_deepspeed_optimizer=False,
        )

        lora_state = {
            "transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(4, 8),
            "transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 4),
            "transformer_blocks.0.ff.up.lora_A.weight": torch.zeros(4, 8),
            "transformer_blocks.0.ff.up.lora_B.weight": torch.zeros(8, 4),
        }
        with patch("simpletuner.helpers.training.save_hooks.get_peft_model_state_dict", return_value=lora_state):
            with tempfile.TemporaryDirectory() as tmpdir:
                manager._save_lora(models=[trained_component], weights=[object()], output_dir=tmpdir)
                lora_path = os.path.join(tmpdir, "pytorch_lora_weights.safetensors")
                with safe_open(lora_path, framework="pt", device="cpu") as handle:
                    written = list(handle.keys())

        self.assertEqual(len(written), len(lora_state))
        for key in written:
            self.assertTrue(key.endswith((".lora_A.weight", ".lora_B.weight")), key)

    def test_load_lora_rejects_when_every_denoiser_tensor_is_unexpected(self):
        model = _DummyLoadModel()

        with (
            patch("diffusers.utils.convert_unet_state_dict_to_peft", side_effect=lambda state_dict: state_dict),
            patch(
                "peft.utils.set_peft_model_state_dict",
                return_value=SimpleNamespace(unexpected_keys=["bad_adapter.lora_A.weight"]),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "rejected every denoiser tensor"):
                ModelFoundation.load_lora_weights(model, [model.model], "unused")

    def test_save_hook_peft_output_loads_through_diffusers_with_model_prefix(self):
        from diffusers.loaders.peft import PeftAdapterMixin
        from peft import LoraConfig, inject_adapter_in_model
        from peft.utils import get_peft_model_state_dict

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.to_gate = torch.nn.Linear(8, 8, bias=False)
                self.to_q = torch.nn.Linear(8, 8, bias=False)

        class Denoiser(PeftAdapterMixin, torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.transformer = torch.nn.Module()
                self.model.transformer.foo = Block()

        class Pipeline:
            pass

        class Model:
            MODEL_CLASS = Denoiser
            MODEL_SUBFOLDER = "model"
            PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: Pipeline}

            def __init__(self, trained_component):
                self.trained_component = trained_component
                self.saved_lora_layers = None

            def get_trained_component(self, unwrap_model=False, base_model=False):
                return self.trained_component

            def get_text_encoder(self, index):
                return None

            def save_lora_weights(self, output_dir, **kwargs):
                self.saved_lora_layers = kwargs["model_lora_layers"]

        def make_trained_component():
            component = Denoiser()
            inject_adapter_in_model(
                LoraConfig(r=2, lora_alpha=2, target_modules=["to_gate", "to_q"]),
                component,
                adapter_name="default",
            )
            return component

        def load_with_diffusers_from_safetensors(state_dict):
            target = Denoiser()
            with tempfile.TemporaryDirectory() as tmpdir:
                save_file(state_dict, os.path.join(tmpdir, "pytorch_lora_weights.safetensors"))
                target.load_lora_adapter(
                    tmpdir,
                    prefix=None,
                    weight_name="pytorch_lora_weights.safetensors",
                    use_safetensors=True,
                    adapter_name="loaded",
                )
            return sorted(name for name, module in target.named_modules() if hasattr(module, "lora_A"))

        expected_modules = ["model.transformer.foo.to_gate", "model.transformer.foo.to_q"]
        raw_peft_state = get_peft_model_state_dict(make_trained_component())
        self.assertEqual(load_with_diffusers_from_safetensors(raw_peft_state), expected_modules)

        trained_component = make_trained_component()
        model = Model(trained_component)
        manager = SaveHookManager(
            args=SimpleNamespace(use_ema=False, controlnet=False, validation_using_datasets=False),
            model=model,
            ema_model=_ema_stub,
            accelerator=_DummyAccelerator(),
            use_deepspeed_optimizer=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            manager._save_lora(models=[trained_component], weights=[object()], output_dir=tmpdir, write=True)

        self.assertEqual(load_with_diffusers_from_safetensors(model.saved_lora_layers), expected_modules)

    def test_legacy_mixed_checkpoint_normalises_for_resume(self):
        from diffusers.utils import convert_unet_state_dict_to_peft

        mixed = {
            "transformer_blocks.0.attn.to_gate.lora_A.weight": torch.zeros(4, 8),
            "transformer_blocks.0.attn.to_gate.lora_B.weight": torch.zeros(8, 4),
            "transformer_blocks.0.attn.to_q.lora.down.weight": torch.zeros(4, 8),
            "transformer_blocks.0.attn.to_q.lora.up.weight": torch.zeros(8, 4),
        }

        # safetensors sorts keys, and diffusers' loader gates conversion on the first one alone.
        self.assertIn("lora_A", sorted(mixed)[0])

        converted = convert_unet_state_dict_to_peft(mixed)

        self.assertEqual(len(converted), len(mixed))
        for key in converted:
            self.assertTrue(key.endswith((".lora_A.weight", ".lora_B.weight")), key)
        self.assertEqual(
            {key.rsplit(".lora_", 1)[0] for key in converted},
            {"transformer_blocks.0.attn.to_gate", "transformer_blocks.0.attn.to_q"},
        )

    def test_models_spec_metadata_written_to_lora_file(self):
        manager, _, _ = self._make_manager(
            args_overrides={
                "tracker_run_name": "run-name",
                "model_family": "sdxl",
                "model_flavour": "base-1.0",
                "resolution": 1024,
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            lora_path = os.path.join(tmpdir, "pytorch_lora_weights.safetensors")
            save_file({"weight": torch.tensor([1.0])}, lora_path, metadata={"format": "pt"})

            with patch("simpletuner.helpers.training.save_hooks.StateTracker.get_global_step", return_value=321):
                manager._apply_modelspec_metadata_to_lora(tmpdir)

            with safe_open(lora_path, framework="pt", device="cpu") as handle:
                metadata = handle.metadata()

        self.assertEqual(metadata.get("modelspec.sai_model_spec"), MODEL_SPEC_VERSION)
        self.assertEqual(metadata.get("modelspec.implementation"), "diffusers")
        self.assertEqual(metadata.get("modelspec.architecture"), "sdxl-base-1.0/lora")
        self.assertEqual(metadata.get("modelspec.title"), "run-name")
        self.assertEqual(metadata.get("modelspec.resolution"), "1024x1024")
        self.assertEqual(metadata.get("global_step"), "321")

    def test_models_spec_comment_runtime_templates_resolve_on_save(self):
        manager, _, _ = self._make_manager(
            args_overrides={
                "tracker_run_name": "run-name",
                "model_family": "sdxl",
                "model_flavour": "base-1.0",
                "resolution": 1024,
                "modelspec_comment": "step={current_step} epoch={current_epoch} ts={timestamp}",
            }
        )

        with (
            patch("simpletuner.helpers.training.save_hooks.StateTracker.get_global_step", return_value=456),
            patch("simpletuner.helpers.training.save_hooks.StateTracker.get_epoch", return_value=9),
            patch(
                "simpletuner.helpers.configuration.template_vars.datetime",
                wraps=datetime,
            ) as mock_datetime,
        ):
            mock_datetime.now.return_value = datetime(2026, 4, 2, 12, 34, 56, tzinfo=timezone.utc)
            metadata = manager._build_modelspec_metadata()

        self.assertEqual(
            metadata.get("modelspec.comment"),
            "step=456 epoch=9 ts=2026-04-02T12:34:56+00:00",
        )
        self.assertEqual(metadata.get("global_step"), "456")


class PipelineLoraLoadingTests(unittest.TestCase):
    def test_pixart_loads_named_weights_from_a_subfolder(self):
        from simpletuner.helpers.models.pixart.pipeline import PixArtSigmaPipeline

        weights = {"controlnet.blocks.0.to_q.lora_A.weight": torch.ones(2, 4)}
        with tempfile.TemporaryDirectory() as directory:
            os.mkdir(os.path.join(directory, "adapters"))
            save_file(weights, os.path.join(directory, "adapters", "control.safetensors"))
            loaded = PixArtSigmaPipeline.lora_state_dict(
                directory, subfolder="adapters", weight_name="control.safetensors", local_files_only=True
            )

        torch.testing.assert_close(loaded, weights)

    def test_sdxl_returns_file_metadata_separately_from_network_alphas(self):
        from simpletuner.helpers.models.sdxl.pipeline import StableDiffusionXLPipeline

        weights = {"unet.to_q.lora_A.weight": torch.ones(2, 4)}
        with tempfile.TemporaryDirectory() as directory:
            save_file(
                weights,
                os.path.join(directory, "pytorch_lora_weights.safetensors"),
                metadata={"lora_adapter_metadata": '{"unet.lora_alpha": 8}'},
            )
            loaded, alphas, metadata = StableDiffusionXLPipeline.lora_state_dict(
                directory, local_files_only=True, return_lora_metadata=True
            )

        torch.testing.assert_close(loaded, weights)
        self.assertIsNone(alphas)
        self.assertEqual(metadata, {"unet.lora_alpha": 8})

    def test_minimax_keeps_explicit_metadata_for_in_memory_weights(self):
        from simpletuner.helpers.models.minimaxh3.modular_pipeline import MiniMaxH3ModularPipeline

        weights = {"transformer.to_q.lora_A.weight": torch.ones(2, 4)}
        loaded, metadata = MiniMaxH3ModularPipeline.lora_state_dict(
            weights, metadata={"transformer.lora_alpha": 8}, return_lora_metadata=True
        )
        torch.testing.assert_close(loaded, weights)
        self.assertEqual(metadata, {"transformer.lora_alpha": 8})


class FluxPipelineMetadataTests(unittest.TestCase):
    def test_flux_pipeline_save_lora_weights_injects_metadata(self):
        from simpletuner.helpers.models.flux.pipeline import FluxPipeline

        def fake_pack(data, prefix):
            return {f"{prefix}.{key}": value for key, value in data.items()}

        transformer_weights = {"lora_down.weight": torch.tensor([3.0])}
        adapter_metadata = {"r": 4, "lora_alpha": 8}

        with (
            patch.object(FluxPipeline, "pack_weights", side_effect=fake_pack) as mock_pack,
            patch.object(FluxPipeline, "write_lora_layers") as mock_write,
        ):
            FluxPipeline.save_lora_weights(
                save_directory="/tmp/out",
                transformer_lora_layers=transformer_weights,
                transformer_lora_adapter_metadata=adapter_metadata,
            )

        mock_pack.assert_called()
        self.assertTrue(mock_write.called, "write_lora_layers should be invoked")

        _, kwargs = mock_write.call_args
        self.assertIn("state_dict", kwargs)
        self.assertIs(kwargs["state_dict"]["transformer.lora_down.weight"], transformer_weights["lora_down.weight"])

        self.assertIn("lora_adapter_metadata", kwargs)
        self.assertEqual(kwargs["lora_adapter_metadata"]["transformer.r"], 4)
        self.assertEqual(kwargs["lora_adapter_metadata"]["transformer.lora_alpha"], 8)


class ComfyUILoraPrefixTests(unittest.TestCase):
    def test_sdxl_models_write_kohya_comfyui_keys(self):
        unet_weights = {
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.down.weight": torch.zeros(4, 8),
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.up.weight": torch.zeros(8, 4),
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0.lora.down.weight": torch.zeros(4, 8),
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_out.0.lora.up.weight": torch.zeros(8, 4),
        }
        text_encoder_weights = {
            "text_model.encoder.layers.0.self_attn.q_proj.lora.down.weight": torch.zeros(4, 8),
            "text_model.encoder.layers.0.self_attn.q_proj.lora.up.weight": torch.zeros(8, 4),
        }
        text_encoder_2_weights = {
            "text_model.encoder.layers.0.self_attn.k_proj.lora.down.weight": torch.zeros(4, 8),
            "text_model.encoder.layers.0.self_attn.k_proj.lora.up.weight": torch.zeros(8, 4),
        }
        model = _DummySDXLSaveModel(model_family="sdxl")

        with tempfile.TemporaryDirectory() as tmpdir:
            ModelFoundation.save_lora_weights(
                model,
                save_directory=tmpdir,
                unet_lora_layers=unet_weights,
                text_encoder_lora_layers=text_encoder_weights,
                text_encoder_2_lora_layers=text_encoder_2_weights,
                unet_lora_adapter_metadata={"lora_alpha": 8},
                text_encoder_lora_adapter_metadata={"lora_alpha": 4},
                text_encoder_2_lora_adapter_metadata={"lora_alpha": 6},
            )

            lora_path = os.path.join(tmpdir, "pytorch_lora_weights.safetensors")
            with safe_open(lora_path, framework="pt", device="cpu") as handle:
                keys = list(handle.keys())
                unet_alpha = handle.get_tensor("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_k.alpha")
                text_encoder_alpha = handle.get_tensor("lora_te1_text_model_encoder_layers_0_self_attn_q_proj.alpha")
                text_encoder_2_alpha = handle.get_tensor("lora_te2_text_model_encoder_layers_0_self_attn_k_proj.alpha")

        self.assertIn(
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_k.lora_down.weight",
            keys,
        )
        self.assertIn(
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_k.lora_up.weight",
            keys,
        )
        self.assertIn(
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_out_0.lora_down.weight",
            keys,
        )
        self.assertIn("lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight", keys)
        self.assertIn("lora_te2_text_model_encoder_layers_0_self_attn_k_proj.lora_up.weight", keys)
        self.assertFalse(any(key.startswith("diffusion_model.down_blocks.") for key in keys))
        self.assertEqual(unet_alpha.item(), 8)
        self.assertEqual(text_encoder_alpha.item(), 4)
        self.assertEqual(text_encoder_2_alpha.item(), 6)

    def test_non_native_transformer_models_write_diffusion_model_prefix(self):
        weights = {
            "blocks.0.attn.to_q.lora.down.weight": torch.zeros(4, 8),
            "blocks.0.attn.to_q.lora.up.weight": torch.zeros(8, 4),
            "context_refiner.blocks.0.attn.to_k.lora.down.weight": torch.zeros(4, 8),
            "context_refiner.blocks.0.attn.to_k.lora.up.weight": torch.zeros(8, 4),
            "noise_refiner.blocks.0.attn.to_v.lora.down.weight": torch.zeros(4, 8),
            "noise_refiner.blocks.0.attn.to_v.lora.up.weight": torch.zeros(8, 4),
        }

        for model_family in ("z_image", "qwen_image"):
            with self.subTest(model_family=model_family):
                model = _DummySaveModel(model_family=model_family)

                with tempfile.TemporaryDirectory() as tmpdir:
                    ModelFoundation.save_lora_weights(
                        model,
                        save_directory=tmpdir,
                        transformer_lora_layers=weights,
                    )

                    lora_path = os.path.join(tmpdir, "pytorch_lora_weights.safetensors")
                    with safe_open(lora_path, framework="pt", device="cpu") as handle:
                        keys = list(handle.keys())

                self.assertTrue(keys)
                self.assertTrue(all(key.startswith("diffusion_model.") for key in keys))
                self.assertIn("diffusion_model.blocks.0.attn.to_q.lora_A.weight", keys)
                self.assertIn("diffusion_model.blocks.0.attn.to_q.alpha", keys)
                self.assertIn("diffusion_model.context_refiner.blocks.0.attn.to_k.lora_A.weight", keys)
                self.assertIn("diffusion_model.context_refiner.blocks.0.attn.to_k.alpha", keys)
                self.assertIn("diffusion_model.noise_refiner.blocks.0.attn.to_v.lora_B.weight", keys)
                self.assertIn("diffusion_model.noise_refiner.blocks.0.attn.to_v.alpha", keys)
                self.assertFalse(any(key.startswith("transformer.") for key in keys))


if __name__ == "__main__":
    unittest.main()
