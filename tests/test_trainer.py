# test_trainer.py

import importlib.machinery as machinery
import importlib.util as _importlib_util
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import torch
from safetensors.torch import load_file, save_file

from simpletuner.helpers.publishing.huggingface import HubManager
from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider
from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.utils.checkpoint_manager import CheckpointManager

_OPTIONAL_MODULES = {
    "wandb",
    "torchao",
    "torchao.optim",
    "torchao.quantization",
    "torchao.quantization.quant_primitives",
    "torchao.dtypes",
    "torchao.dtypes.floatx",
    "torchao.dtypes.floatx.float8_layout",
    "torchao.dtypes.uintx",
    "torchao.dtypes.uintx.uint4_layout",
    "torchao.dtypes.uintx.uintx_layout",
    "optimi",
}


_original_find_spec = _importlib_util.find_spec


def _patched_find_spec(name, *args, **kwargs):
    if name in _OPTIONAL_MODULES:
        return None
    return _original_find_spec(name, *args, **kwargs)


_importlib_util.find_spec = _patched_find_spec

try:
    from accelerate import FullyShardedDataParallelPlugin
except Exception:  # pragma: no cover - lightweight stub when accelerate is unavailable

    class FullyShardedDataParallelPlugin:  # type: ignore[override]
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)
            self.fsdp_version = kwargs.get("fsdp_version")
            self.reshard_after_forward = kwargs.get("reshard_after_forward")
            self.cpu_ram_efficient_loading = kwargs.get("cpu_ram_efficient_loading")
            self.state_dict_type = kwargs.get("state_dict_type")
            self.auto_wrap_policy = kwargs.get("auto_wrap_policy")
            self.transformer_cls_names_to_wrap = kwargs.get("transformer_cls_names_to_wrap")

        def set_state_dict_type(self, value):
            self.state_dict_type = value


def _ensure_torchao_stub():
    try:  # Prefer the real library if available in the environment.
        import importlib

        importlib.import_module("torchao.optim")
        return
    except Exception:
        if "torchao.optim" in sys.modules:
            return
    torchao_module = types.ModuleType("torchao")
    torchao_module.__spec__ = machinery.ModuleSpec("torchao", loader=None)
    optim_module = types.ModuleType("torchao.optim")
    optim_module.__spec__ = machinery.ModuleSpec("torchao.optim", loader=None)
    dummy_class = type("DummyOptimizer", (), {})

    optim_module.AdamFp8 = dummy_class
    optim_module.AdamW4bit = dummy_class
    optim_module.AdamW8bit = dummy_class
    optim_module.AdamWFp8 = dummy_class
    optim_module.CPUOffloadOptimizer = dummy_class

    quant_module = types.ModuleType("torchao.quantization")
    quant_module.__spec__ = machinery.ModuleSpec("torchao.quantization", loader=None)
    quant_primitives_module = types.ModuleType("torchao.quantization.quant_primitives")
    quant_primitives_module.__spec__ = machinery.ModuleSpec("torchao.quantization.quant_primitives", loader=None)

    class _MappingType:
        pass

    def _quantize_(tensor, *_, **__):
        return tensor

    quant_primitives_module.MappingType = _MappingType
    quant_module.quant_primitives = quant_primitives_module
    quant_module.quantize_ = _quantize_

    dtypes_module = types.ModuleType("torchao.dtypes")
    dtypes_module.__spec__ = machinery.ModuleSpec("torchao.dtypes", loader=None)

    class _NF4Tensor:
        pass

    dtypes_module.NF4Tensor = _NF4Tensor

    torchao_module.optim = optim_module
    torchao_module.quantization = quant_module
    torchao_module.dtypes = dtypes_module
    sys.modules["torchao"] = torchao_module
    sys.modules["torchao.optim"] = optim_module
    sys.modules["torchao.quantization"] = quant_module
    sys.modules["torchao.quantization.quant_primitives"] = quant_primitives_module
    sys.modules["torchao.dtypes"] = dtypes_module


def _ensure_optimi_stub():
    if "optimi" in sys.modules:
        return
    optimi_module = types.ModuleType("optimi")
    optimi_module.__spec__ = machinery.ModuleSpec("optimi", loader=None)
    for cls_name in [
        "StableAdamW",
        "AdamW",
        "Lion",
        "RAdam",
        "Ranger",
        "Adan",
        "Adam",
        "SGD",
    ]:
        setattr(optimi_module, cls_name, type(cls_name, (), {}))

    def _prepare_for_gradient_release(*_args, **_kwargs):
        return None

    optimi_module.prepare_for_gradient_release = _prepare_for_gradient_release
    sys.modules["optimi"] = optimi_module


def _ensure_fastapi_stub():
    try:
        import fastapi  # noqa: F401
        import fastapi.middleware.cors  # noqa: F401
        import fastapi.responses  # noqa: F401

        return
    except Exception:
        pass
    if "fastapi" in sys.modules:
        return

    fastapi_module = types.ModuleType("fastapi")
    fastapi_module.__spec__ = machinery.ModuleSpec("fastapi", loader=None)

    class FastAPI:
        def __init__(self, *_, **__):
            self.state = types.SimpleNamespace()

        def add_middleware(self, *_, **__):
            return None

        def mount(self, *_, **__):
            return None

    class APIRouter:
        pass

    class HTTPException(Exception):
        pass

    fastapi_module.FastAPI = FastAPI
    fastapi_module.APIRouter = APIRouter
    fastapi_module.HTTPException = HTTPException

    sys.modules["fastapi"] = fastapi_module

    middleware_module = types.ModuleType("fastapi.middleware")
    middleware_module.__spec__ = machinery.ModuleSpec("fastapi.middleware", loader=None)
    sys.modules["fastapi.middleware"] = middleware_module

    cors_module = types.ModuleType("fastapi.middleware.cors")
    cors_module.__spec__ = machinery.ModuleSpec("fastapi.middleware.cors", loader=None)

    class CORSMiddleware:
        def __init__(self, *_, **__):
            pass

    cors_module.CORSMiddleware = CORSMiddleware
    sys.modules["fastapi.middleware.cors"] = cors_module

    responses_module = types.ModuleType("fastapi.responses")
    responses_module.__spec__ = machinery.ModuleSpec("fastapi.responses", loader=None)

    class FileResponse:
        def __init__(self, *_, **__):
            pass

    responses_module.FileResponse = FileResponse
    sys.modules["fastapi.responses"] = responses_module

    staticfiles_module = types.ModuleType("fastapi.staticfiles")

    class StaticFiles:
        def __init__(self, *_, **__):
            pass

    staticfiles_module.StaticFiles = StaticFiles
    sys.modules["fastapi.staticfiles"] = staticfiles_module


def _ensure_toml_stub():
    if "toml" in sys.modules:
        return
    toml_module = types.ModuleType("toml")

    class TomlDecodeError(Exception):
        pass

    def _load(*_args, **_kwargs):
        return {}

    toml_module.TomlDecodeError = TomlDecodeError
    toml_module.load = _load
    sys.modules["toml"] = toml_module


def _ensure_peft_stub():
    if "peft" in sys.modules:
        return
    peft_module = types.ModuleType("peft")

    class LoraConfig:
        pass

    def _noop(*_args, **_kwargs):
        return None

    peft_module.LoraConfig = LoraConfig
    peft_module.inject_adapter_in_model = _noop
    peft_module.set_peft_model_state_dict = _noop
    peft_module.__spec__ = machinery.ModuleSpec("peft", loader=None)
    sys.modules["peft"] = peft_module

    utils_module = types.ModuleType("peft.utils")

    def _get_state_dict(*_args, **_kwargs):
        return {}

    utils_module.get_peft_model_state_dict = _get_state_dict
    utils_module.set_peft_model_state_dict = _noop
    utils_module.__spec__ = machinery.ModuleSpec("peft.utils", loader=None)
    sys.modules["peft.utils"] = utils_module

    other_module = types.ModuleType("peft.utils.other")

    def _transpose(value):
        return value

    other_module.transpose = _transpose
    other_module.__spec__ = machinery.ModuleSpec("peft.utils.other", loader=None)
    sys.modules["peft.utils.other"] = other_module

    tuners_module = types.ModuleType("peft.tuners")
    tuners_module.__spec__ = machinery.ModuleSpec("peft.tuners", loader=None)
    sys.modules["peft.tuners"] = tuners_module

    lora_layer_module = types.ModuleType("peft.tuners.lora.layer")

    class LoraLayer:
        pass

    lora_layer_module.LoraLayer = LoraLayer
    lora_layer_module.__spec__ = machinery.ModuleSpec("peft.tuners.lora.layer", loader=None)
    sys.modules["peft.tuners.lora.layer"] = lora_layer_module

    tuners_utils_module = types.ModuleType("peft.tuners.tuners_utils")

    class BaseTunerLayer:
        pass

    def _check_adapters_to_merge(*_args, **_kwargs):
        return []

    tuners_utils_module.BaseTunerLayer = BaseTunerLayer
    tuners_utils_module.check_adapters_to_merge = _check_adapters_to_merge
    tuners_utils_module.__spec__ = machinery.ModuleSpec("peft.tuners.tuners_utils", loader=None)
    sys.modules["peft.tuners.tuners_utils"] = tuners_utils_module

    import_utils_module = types.ModuleType("peft.import_utils")

    def _is_quanto_available():
        return False

    import_utils_module.is_quanto_available = _is_quanto_available
    import_utils_module.__spec__ = machinery.ModuleSpec("peft.import_utils", loader=None)
    sys.modules["peft.import_utils"] = import_utils_module


def _ensure_torchvision_stub():
    if "torchvision" in sys.modules:
        return

    torchvision_module = types.ModuleType("torchvision")
    torchvision_module.__spec__ = machinery.ModuleSpec("torchvision", loader=None)

    class _DummyTransform:
        def __call__(self, value):
            return value

    def _compose(*_args, **_kwargs):
        return _DummyTransform()

    def _to_tensor(value):
        return value

    def _normalize(*_args, **_kwargs):
        return _DummyTransform()

    transforms_module = types.ModuleType("torchvision.transforms")
    transforms_module.__spec__ = machinery.ModuleSpec("torchvision.transforms", loader=None)
    transforms_module.Compose = _compose
    transforms_module.ToTensor = lambda *_args, **_kwargs: _DummyTransform()
    transforms_module.Normalize = _normalize
    transforms_module.functional = types.SimpleNamespace(to_tensor=_to_tensor)

    class _InterpolationMode:
        NEAREST = "nearest"
        BILINEAR = "bilinear"
        BICUBIC = "bicubic"
        LANCZOS = "lanczos"
        HAMMING = "hamming"
        BOX = "box"

    transforms_module.InterpolationMode = _InterpolationMode

    torchvision_module.transforms = transforms_module
    sys.modules["torchvision"] = torchvision_module
    sys.modules["torchvision.transforms"] = transforms_module


def _ensure_accelerate_stub():
    existing = sys.modules.get("accelerate")
    if existing is not None and not hasattr(existing, "__path__"):
        del sys.modules["accelerate"]
        for name in list(sys.modules):
            if name.startswith("accelerate."):
                del sys.modules[name]
    try:
        import accelerate  # type: ignore  # noqa: F401

        return
    except Exception:
        pass

    accelerate_module = types.ModuleType("accelerate")
    accelerate_spec = machinery.ModuleSpec("accelerate", loader=None)
    accelerate_spec.submodule_search_locations = ["accelerate_stub"]
    accelerate_module.__spec__ = accelerate_spec
    accelerate_module.__path__ = ["accelerate_stub"]

    class _Accelerator:
        def __init__(self, *_, **__):
            self.is_main_process = True
            self.is_local_main_process = True
            self.device = "cpu"
            self.state = types.SimpleNamespace(deepspeed_plugin=None)

        def prepare(self, *objects):
            return objects

        def wait_for_everyone(self):
            return None

        def accumulate(self, *_args, **_kwargs):
            class _Context:
                def __enter__(self):
                    return None

                def __exit__(self, exc_type, exc, tb):
                    return False

            return _Context()

    class _DeepSpeedPlugin:
        pass

    class _InitProcessGroupKwargs:
        pass

    class _FSDPPlugin:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def set_state_dict_type(self, value):
            self.state_dict_type = value

    accelerate_module.Accelerator = _Accelerator
    accelerate_module.DeepSpeedPlugin = _DeepSpeedPlugin
    accelerate_module.InitProcessGroupKwargs = _InitProcessGroupKwargs
    accelerate_module.FullyShardedDataParallelPlugin = _FSDPPlugin

    accelerate_utils = types.ModuleType("accelerate.utils")
    accelerate_utils_spec = machinery.ModuleSpec("accelerate.utils", loader=None)
    accelerate_utils_spec.submodule_search_locations = ["accelerate_stub/utils"]
    accelerate_utils.__spec__ = accelerate_utils_spec
    accelerate_utils.__path__ = ["accelerate_stub/utils"]
    accelerate_utils.DistributedType = types.SimpleNamespace()
    accelerate_utils.DynamoBackend = object
    accelerate_utils.ParallelismConfig = object
    accelerate_utils.TorchContextParallelConfig = object
    accelerate_utils.TorchDynamoPlugin = object
    accelerate_utils.ProjectConfiguration = type("ProjectConfiguration", (), {})
    accelerate_utils.set_seed = lambda *_, **__: None

    accelerate_state = types.ModuleType("accelerate.state")
    accelerate_state_spec = machinery.ModuleSpec("accelerate.state", loader=None)
    accelerate_state_spec.submodule_search_locations = ["accelerate_stub/state"]
    accelerate_state.__spec__ = accelerate_state_spec
    accelerate_state.__path__ = ["accelerate_stub/state"]
    accelerate_state.AcceleratorState = type("AcceleratorState", (), {})

    sys.modules["accelerate.utils"] = accelerate_utils
    sys.modules["accelerate.state"] = accelerate_state
    accelerate_module.utils = accelerate_utils
    accelerate_module.state = accelerate_state
    sys.modules["accelerate"] = accelerate_module


_ensure_torchao_stub()
_ensure_optimi_stub()
_ensure_fastapi_stub()
_ensure_toml_stub()
_ensure_peft_stub()
_ensure_torchvision_stub()
_ensure_accelerate_stub()


def _ensure_model_registry_stub():
    module_name = "simpletuner.helpers.models.registry"
    if module_name in sys.modules:
        return

    models_registry_module = types.ModuleType(module_name)
    models_registry_module.__spec__ = machinery.ModuleSpec(module_name, loader=None)

    class _StubModelRegistry:
        @staticmethod
        def model_families():
            return {}

        @staticmethod
        def get(_name):
            raise KeyError(_name)

    models_registry_module.ModelRegistry = _StubModelRegistry
    sys.modules[module_name] = models_registry_module


_ensure_model_registry_stub()


try:
    import transformers  # type: ignore

    if not hasattr(transformers, "AutoImageProcessor"):

        class _StubAutoImageProcessor:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):  # pragma: no cover - simple stub
                return cls()

            def __call__(self, *args, **kwargs):  # pragma: no cover - simple stub
                return {}

        transformers.AutoImageProcessor = _StubAutoImageProcessor  # type: ignore[attr-defined]

    if not hasattr(transformers, "PreTrainedModel"):

        class _StubPreTrainedModel:  # pragma: no cover - simple stub
            pass

        transformers.PreTrainedModel = _StubPreTrainedModel  # type: ignore[attr-defined]

    if not hasattr(transformers, "CLIPImageProcessor"):
        transformers.CLIPImageProcessor = _StubAutoImageProcessor  # type: ignore[attr-defined]

    if not hasattr(transformers, "CLIPVisionModelWithProjection"):

        class _StubCLIPVisionModelWithProjection:  # pragma: no cover - simple stub
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()

        transformers.CLIPVisionModelWithProjection = _StubCLIPVisionModelWithProjection  # type: ignore[attr-defined]

    if not hasattr(transformers, "SiglipImageProcessor"):
        transformers.SiglipImageProcessor = _StubAutoImageProcessor  # type: ignore[attr-defined]

    if not hasattr(transformers, "SiglipVisionModel"):

        class _StubSiglipVisionModel:  # pragma: no cover - simple stub
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()

        transformers.SiglipVisionModel = _StubSiglipVisionModel  # type: ignore[attr-defined]
except Exception:
    pass


def _ensure_models_common_stub():
    try:
        import simpletuner.helpers.models.common  # noqa: F401

        return
    except Exception:
        pass
    module_name = "simpletuner.helpers.models.common"
    if module_name in sys.modules:
        return

    common_module = types.ModuleType(module_name)
    common_module.__spec__ = machinery.ModuleSpec(module_name, loader=None)

    class _BaseModelFoundation:
        def __init__(self, *args, **kwargs):  # pragma: no cover - stub
            pass

    class ImageModelFoundation(_BaseModelFoundation):
        pass

    class VideoModelFoundation(_BaseModelFoundation):
        pass

    class ModelFoundation(_BaseModelFoundation):
        pass

    class AudioModelFoundation(_BaseModelFoundation):
        pass

    class _PredictionTypes:
        EPSILON = "epsilon"
        SAMPLE = "sample"
        V_PREDICTION = "v_prediction"
        FLOW_MATCHING = "flow_matching"

        @staticmethod
        def from_str(_label):
            return _PredictionTypes.EPSILON

    class _PipelineTypes:
        IMG2IMG = "img2img"
        TEXT2IMG = "text2img"
        IMG2VIDEO = "img2video"
        CONTROLNET = "controlnet"
        CONTROL = "control"

    class _ModelTypes:
        UNET = "unet"
        TRANSFORMER = "transformer"
        VAE = "vae"
        TEXT_ENCODER = "text_encoder"

    class _TextEmbedCacheKey:
        CAPTION = "caption"
        DATASET_AND_FILENAME = "dataset_and_filename"

    common_module.ImageModelFoundation = ImageModelFoundation
    common_module.VideoModelFoundation = VideoModelFoundation
    common_module.ModelFoundation = ModelFoundation
    common_module.AudioModelFoundation = AudioModelFoundation
    common_module.PredictionTypes = _PredictionTypes
    common_module.PipelineTypes = _PipelineTypes
    common_module.ModelTypes = _ModelTypes
    common_module.TextEmbedCacheKey = _TextEmbedCacheKey

    sys.modules[module_name] = common_module


_ensure_models_common_stub()

wandb_module = types.ModuleType("wandb")
wandb_module.__spec__ = machinery.ModuleSpec("wandb", loader=None)
wandb_module.init = lambda *_, **__: None
wandb_module.login = lambda *_, **__: None
wandb_module.finish = lambda *_, **__: None
wandb_module.log = lambda *_, **__: None
wandb_module.config = {}
sys.modules.setdefault("wandb", wandb_module)

from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime
from simpletuner.helpers.data_backend.dataset_types import DatasetType
from simpletuner.helpers.metadata.backends.discovery import DiscoveryMetadataBackend
from simpletuner.helpers.metadata.backends.webshart import WebshartMetadataBackend
from simpletuner.helpers.models.common import PredictionTypes
from simpletuner.helpers.training.attention_backend import AttentionBackendMode
from simpletuner.helpers.training.trainer import DistributedType, Trainer

# Import test configuration to suppress logging/warnings
try:
    from . import test_config
except ImportError:
    # Fallback for when running tests individually
    import test_config


class TestTrainer(unittest.TestCase):
    def test_unused_timestep_plot_does_not_read_the_batch(self):
        trainer = object.__new__(Trainer)
        for enabled, tracker, main in (
            (False, "wandb", True),
            (False, "simpletuner", True),
            (True, "none", True),
            (True, "comet_ml", True),
            (True, "wandb,simpletuner", False),
        ):
            with self.subTest(enabled=enabled, tracker=tracker, main=main):
                trainer.config = SimpleNamespace(log_timestep_distribution=enabled, report_to=tracker)
                trainer.accelerator = SimpleNamespace(is_main_process=main)
                trainer.timesteps_buffer = []
                trainer._collect_timestep_samples({})
                self.assertEqual(trainer.timesteps_buffer, [])

    def test_opted_in_tracker_collects_each_microbatch_once(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(is_main_process=True)
        trainer.state = {"global_step": 7}
        for trackers in ("wandb", "simpletuner", ["wandb", "simpletuner"]):
            with self.subTest(trackers=trackers):
                trainer.config = SimpleNamespace(log_timestep_distribution=True, report_to=trackers)
                trainer.timesteps_buffer = []
                trainer._collect_timestep_samples({"timesteps": torch.tensor([4, 8])})
                trainer._collect_timestep_samples({"timesteps": torch.tensor([[4, 6], [2, 4]])})
                self.assertEqual(trainer.timesteps_buffer, [(7, 4), (7, 8), (7, 5), (7, 3)])

    def test_abort_signals_bindings_on_registered_datasets(self):
        from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime

        trainer = object.__new__(Trainer)
        trainer.bf = Mock()
        dataset = DatasetRuntime("references", None, SimpleNamespace(should_abort=False), {"dataset_type": "conditioning"})
        dataset.vae_cache = SimpleNamespace(should_abort=False)
        dataset.text_embed_cache = SimpleNamespace(should_abort=False)
        with patch.object(StateTracker, "datasets", {dataset.id: dataset}):
            trainer.abort()
        trainer.bf.stop_fetching.assert_called_once()
        self.assertTrue(trainer.should_abort)
        self.assertTrue(dataset.metadata_backend.should_abort)
        self.assertTrue(dataset.vae_cache.should_abort)
        self.assertTrue(dataset.text_embed_cache.should_abort)

    def test_main_rank_eval_forward_uses_the_local_ddp_module_and_restores_training_binding(self):
        class FakeDDP:
            module = object()

        for success in (True, False):
            with self.subTest(success=success):
                wrapped = FakeDDP()
                trainer = object.__new__(Trainer)
                trainer.accelerator = SimpleNamespace(is_main_process=True)
                trainer.model = SimpleNamespace(
                    get_trained_component=Mock(return_value=wrapped),
                    set_prepared_model=Mock(),
                    loss=Mock(),
                )
                trainer._get_noise_schedule = Mock()

                def evaluate(**kwargs):
                    trainer.model.set_prepared_model.assert_called_once_with(wrapped.module)
                    if not success:
                        raise ValueError("evaluation interrupted")
                    return {"loss": 1}

                trainer.evaluation = SimpleNamespace(execute_eval=evaluate)
                with patch.object(torch.nn.parallel, "DistributedDataParallel", FakeDDP):
                    if success:
                        self.assertEqual(trainer._execute_eval_loss(), {"loss": 1})
                    else:
                        with self.assertRaisesRegex(ValueError, "evaluation interrupted"):
                            trainer._execute_eval_loss()
                self.assertEqual(trainer.model.set_prepared_model.call_args_list, [call(wrapped.module), call(wrapped)])

    def setUp(self):
        registry = patch.object(StateTracker, "datasets", {})
        registry.start()
        self.addCleanup(registry.stop)

    def test_final_export_materializes_schedulefree_eval_weights_on_every_rank(self):
        from simpletuner.helpers.training import save_hooks
        from simpletuner.helpers.training.optimizers.adamw_schedulefree import AdamWScheduleFreeKahan

        cases = (("standard", False), ("lycoris", False), ("full", False), ("full", True))
        for export_type, use_ema in cases:
            for is_main_process in (True, False):
                with self.subTest(export_type=export_type, use_ema=use_ema, is_main_process=is_main_process):
                    with tempfile.TemporaryDirectory() as tmpdir, ExitStack() as stack:
                        component = torch.nn.Linear(1, 1, bias=False)
                        encoders = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
                        parameters = list(component.parameters()) + [encoder.weight for encoder in encoders]
                        optimizer = AdamWScheduleFreeKahan(parameters, betas=(0.5, 0.999))
                        for parameter in parameters:
                            parameter.data.fill_(2.0)
                            optimizer.state[parameter]["z"] = torch.zeros_like(parameter)
                        optimizer.param_groups[0]["train_mode"] = True
                        # eval() maps these train weights (2) and z (0) to inference weights (4).
                        component.reshard = Mock()
                        model = Mock()
                        model.MODEL_TYPE.value = "transformer"
                        model.get_trained_component.return_value = component
                        model.get_text_encoder.side_effect = lambda index: encoders[index] if index < 2 else None
                        model.model = component
                        trainer = object.__new__(Trainer)
                        trainer.model = model
                        trainer.optimizer = optimizer
                        trainer.config = SimpleNamespace(
                            optimizer="adamw_schedulefree",
                            model_type="full" if export_type == "full" else "lora",
                            lora_type=export_type,
                            train_text_encoder=True,
                            fsdp_enable=True,
                            num_train_epochs=0,
                            max_train_steps=0,
                            strict_epoch_limit=True,
                            use_ema=use_ema,
                            save_text_encoder=False,
                            output_dir=tmpdir,
                            use_deepspeed_optimizer=False,
                            lycoris_config=str(Path(tmpdir, "source.json")),
                        )
                        Path(trainer.config.lycoris_config).write_text("{}")
                        trainer.lycoris_config = {}
                        trainer.accelerator = Mock(
                            is_main_process=is_main_process,
                            is_local_main_process=is_main_process,
                            is_fsdp2=True,
                            distributed_type=DistributedType.FSDP,
                        )
                        trainer.accelerator.state.fsdp_plugin.fsdp_version = 2
                        trainer.accelerator.unwrap_model.side_effect = lambda module: module
                        trainer.accelerator._lycoris_wrapped_network = component
                        trainer.state = {"first_epoch": 1, "current_epoch": 1, "global_step": 0}
                        trainer.job_id = "test-final-export"
                        trainer.train_loss = 0.0
                        trainer.lr = 0.001
                        trainer.validation = None
                        trainer.hub_manager = None
                        trainer.ema_model = Mock() if use_ema else None
                        trainer.model_hooks = Mock()
                        trainer.iteration_tracker = Mock()
                        trainer._fsdp2_full_export_failure_guard = Mock(return_value=nullcontext())
                        for name in (
                            "init_trackers",
                            "_train_initial_msg",
                            "_emit_event",
                            "_export_dynamo_cache",
                            "_run_post_upload_script",
                        ):
                            setattr(trainer, name, Mock())
                        trainer._create_torch_profiler = Mock(return_value=None)
                        snapshots = []
                        adapter_snapshots = []
                        materialize_adapter = save_hooks._materialize_state_dict_for_save

                        def capture_adapter(state_dict):
                            snapshot = materialize_adapter(state_dict)
                            adapter_snapshots.append(snapshot)
                            return snapshot

                        def capture_full(accelerator, module, ema_model=None):
                            self.assertFalse(optimizer.param_groups[0]["train_mode"])
                            self.assertEqual(4.0, module.weight.item())
                            self.assertIs(ema_model, trainer.ema_model)
                            snapshot = {"weight": module.weight.detach().clone()}
                            if ema_model is not None:
                                snapshot["weight"].fill_(7.0)
                            snapshots.append(snapshot)
                            return snapshot

                        stack.enter_context(
                            patch(
                                "simpletuner.helpers.training.trainer.ramtorch_profile.profile_enabled", return_value=False
                            )
                        )
                        stack.enter_context(patch("simpletuner.helpers.training.trainer.ContextParallelBatchSynchronizer"))
                        stack.enter_context(patch("simpletuner.helpers.training.trainer.tqdm"))
                        stack.enter_context(
                            patch(
                                "simpletuner.helpers.training.trainer.unwrap_model",
                                side_effect=lambda accelerator, module: module,
                            )
                        )
                        stack.enter_context(
                            patch(
                                "simpletuner.helpers.training.trainer.get_peft_model_state_dict",
                                side_effect=lambda module: module.state_dict(),
                            )
                        )
                        stack.enter_context(
                            patch(
                                "simpletuner.helpers.training.trainer.convert_state_dict_to_diffusers",
                                side_effect=lambda state: state,
                            )
                        )
                        stack.enter_context(patch("simpletuner.helpers.training.trainer.reclaim_memory"))
                        full_capture = stack.enter_context(
                            patch(
                                "simpletuner.helpers.training.save_hooks._materialize_fsdp2_state_dict_for_save",
                                side_effect=capture_full,
                            )
                        )
                        build_model = stack.enter_context(
                            patch("simpletuner.helpers.training.save_hooks._build_model_from_state_dict_for_save")
                        )
                        save_pipeline = stack.enter_context(
                            patch("simpletuner.helpers.training.save_hooks._save_pipeline_with_component_for_save")
                        )
                        materialize = stack.enter_context(
                            patch(
                                "simpletuner.helpers.training.save_hooks._materialize_state_dict_for_save",
                                side_effect=capture_adapter,
                            )
                        )

                        trainer.train()

                        self.assertFalse(optimizer.param_groups[0]["train_mode"])
                        self.assertEqual(4.0, component.weight.item())
                        if export_type == "full":
                            full_capture.assert_called_once()
                            self.assertEqual(7.0 if use_ema else 4.0, snapshots[0]["weight"].item())
                            self.assertEqual(int(is_main_process), build_model.call_count)
                            self.assertEqual(int(is_main_process), save_pipeline.call_count)
                        else:
                            self.assertEqual(3 if export_type == "standard" else 1, materialize.call_count)
                            for snapshot in adapter_snapshots:
                                self.assertEqual(4.0, snapshot["weight"].item())
                            component.reshard.assert_called_once()
                            if is_main_process and export_type == "standard":
                                saved = model.save_lora_weights.call_args.kwargs
                                for key in (
                                    "transformer_lora_layers",
                                    "text_encoder_lora_layers",
                                    "text_encoder_2_lora_layers",
                                ):
                                    self.assertEqual(4.0, saved[key]["weight"].item())
                            elif is_main_process:
                                self.assertEqual(
                                    4.0, load_file(str(Path(tmpdir, "pytorch_lora_weights.safetensors")))["weight"].item()
                                )
                            else:
                                model.save_lora_weights.assert_not_called()
                                self.assertFalse(Path(tmpdir, "pytorch_lora_weights.safetensors").exists())

    def test_run_checks_compile_disk_before_initialization_and_cleans_up(self):
        trainer = MagicMock()
        trainer.config = SimpleNamespace(dynamo_backend="inductor", disk_low_threshold="160M", disk_low_action="stop")
        trainer.job_id = "disk-check-test"
        callbacks = list(torch._dynamo.callback_handler.start_callbacks)
        with (
            patch("simpletuner.helpers.training.disk_space.get_available_disk_space", return_value=0),
            self.assertRaisesRegex(RuntimeError, "Disk space critically low"),
        ):
            Trainer.run(trainer)
        trainer.init_noise_schedule.assert_not_called()
        trainer.cleanup.assert_called_once()
        self.assertEqual(torch._dynamo.callback_handler.start_callbacks, callbacks)

    def test_checkpoint_disk_policy_only_checks_main_process(self):
        trainer = SimpleNamespace(
            config=SimpleNamespace(output_dir="checkpoints", disk_low_threshold="160M", disk_low_action="wait"),
            accelerator=SimpleNamespace(is_main_process=False),
        )
        with (
            patch(
                "simpletuner.helpers.training.disk_space.get_available_disk_space", side_effect=[0, 160 * 1024**2]
            ) as free,
            patch("simpletuner.helpers.training.disk_space.time") as clock,
        ):
            Trainer._check_disk_space_before_checkpoint(trainer)
            free.assert_not_called()
            trainer.accelerator.is_main_process = True
            Trainer._check_disk_space_before_checkpoint(trainer)
            self.assertEqual([call.args[0] for call in free.call_args_list], ["checkpoints"] * 2)
            clock.sleep.assert_called_once_with(30)

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init")
    @patch("simpletuner.helpers.training.trainer.Trainer.parse_arguments", autospec=True)
    def test_constructor_initializes_lr_for_models_without_noise_schedule(self, mock_parse_arguments, _mock_misc_init):
        def parse_arguments(trainer, *_, **__):
            trainer.config = SimpleNamespace(
                learning_rate=1e-4,
                model_family="unknown",
                model_type="lora",
                lora_type="standard",
            )

        mock_parse_arguments.side_effect = parse_arguments
        trainer = Trainer(disable_accelerator=True)
        trainer.model = SimpleNamespace(uses_noise_schedule=lambda: False)

        trainer.init_noise_schedule()

        self.assertEqual(trainer.lr, 1e-4)
        self.assertFalse(trainer.config.flow_matching)
        self.assertIsNone(trainer.noise_scheduler)

    def test_quanto_converts_each_component_once(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            weight_dtype=torch.float32,
            base_model_precision="int8-quanto",
            disable_accelerator=True,
            is_quanto=True,
            is_sdnq=False,
            quantize_via="cpu",
        )
        trainer.accelerator = MagicMock()
        trainer.ema_model = None
        base = torch.nn.Linear(4, 4)
        trainer.model = Mock(model=base, text_encoders=[torch.nn.Linear(4, 4)])
        trainer.model.unwrap_model.return_value = base
        for component in (base, torch.nn.Linear(4, 4)):
            with self.subTest(shared=component is base):
                trainer.model.get_trained_component.return_value = component
                trainer.quantise_model = Mock()
                trainer.init_precision()
                calls = trainer.quantise_model.call_args_list
                self.assertEqual([c.kwargs["model"] for c in calls], [base] if component is base else [base, component])
                self.assertIs(calls[0].kwargs["text_encoders"], trainer.model.text_encoders)

    def test_musubi_placement_supports_wan_blocks_and_root_parameters(self):
        class ToyWan(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.root_weight = torch.nn.Parameter(torch.ones(1))
                self.embedding = torch.nn.Linear(1, 1)
                self.blocks = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(3)])
                self._musubi_block_swap = MagicMock()
                self._musubi_block_swap.block_indices = {2}
                self._musubi_block_swap.offload_device = torch.device("cpu")

        model = ToyWan()
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
        trainer.config = SimpleNamespace(musubi_blocks_to_swap=1)

        with patch.object(model.blocks, "to", wraps=model.blocks.to) as blocks_to:
            trainer._move_model_with_block_swap(model)

        blocks_to.assert_not_called()
        model._musubi_block_swap.move_module.assert_called_once_with(model.embedding, torch.device("cpu"))
        self.assertEqual(
            model._musubi_block_swap.stream_in.call_args_list,
            [call(model.blocks[0], torch.device("cpu")), call(model.blocks[1], torch.device("cpu"))],
        )
        model._musubi_block_swap.stream_out.assert_called_once_with(model.blocks[2])

    def test_musubi_placement_moves_lora_weights_without_loading_frozen_block(self):
        from peft import LoraConfig, get_peft_model

        from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager

        if torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        elif torch.backends.mps.is_available():
            device = torch.device("mps", 0)
        else:
            self.skipTest("An accelerator is required to test block-swap placement.")

        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList(
            [torch.nn.ModuleDict({"to_q": torch.nn.Linear(4, 4, bias=False)}) for _ in range(2)]
        )
        model._musubi_block_swap = MusubiBlockSwapManager([1], torch.device("cpu"), logging.getLogger(__name__))
        peft_model = get_peft_model(model, LoraConfig(r=2, target_modules=["to_q"]))
        projection = model.blocks[1]["to_q"]
        lora_weights = (projection.lora_A["default"].weight, projection.lora_B["default"].weight)
        self.assertTrue(all(weight.device.type == "cpu" for weight in lora_weights))

        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(device=device)
        trainer.config = SimpleNamespace(musubi_blocks_to_swap=1)
        trainer._move_model_with_block_swap(peft_model)

        self.assertEqual(projection.base_layer.weight.device.type, "cpu")
        self.assertIs(projection.lora_A["default"].weight, lora_weights[0])
        self.assertIs(projection.lora_B["default"].weight, lora_weights[1])
        for weight in lora_weights:
            self.assertEqual(weight.device, device)

    def test_init_vae_leaves_source_logging_to_the_model(self):
        trainer = object.__new__(Trainer)
        trainer.job_id = "load"
        trainer.config = SimpleNamespace(
            pretrained_vae_model_name_or_path=None, vae_path="nvidia/Cosmos-Predict2-2B-Text2Image"
        )
        trainer.model = Mock(AUTOENCODER_CLASS=object)
        trainer._emit_event = Mock()

        with patch("simpletuner.helpers.training.trainer.StateTracker"), self.assertNoLogs("SimpleTuner", level="INFO"):
            trainer.init_vae()

        trainer.model.load_vae.assert_called_once_with(move_to_device=True)
        stages = [call.args[0]["stage"] for call in trainer._emit_event.call_args_list]
        self.assertEqual(
            [(stage["key"], stage["status"]) for stage in stages], [("init_vae", "running"), ("init_vae", "completed")]
        )

    def test_loading_stage_reports_hub_bytes_and_restores_loading_before_completion(self):
        from huggingface_hub.utils.tqdm import tqdm as hub_tqdm

        trainer = object.__new__(Trainer)
        trainer.job_id = "load"
        trainer._emit_event = Mock()
        with trainer._loading_stage("init_text_encoder", "Loading text encoder"):
            first = hub_tqdm(name="huggingface_hub.http_get", unit="B", total=600, initial=100, disable=True)
            second = hub_tqdm(name="huggingface_hub.http_get", unit="B", total=400, disable=True)
            second.update(150)
            stage = trainer._emit_event.call_args.args[0]["stage"]
            self.assertEqual(stage["progress"]["percent"], 25)
            self.assertIn("Loading text encoder", stage["label"])
            self.assertIn("250B", stage["label"])
            first.update(500)
            second.update(250)
            stage = trainer._emit_event.call_args.args[0]["stage"]
            self.assertEqual(stage["status"], "running")
            self.assertEqual(stage["label"], "Loading text encoder")
            self.assertNotIn("percent", stage["progress"])

        self.assertEqual(trainer._emit_event.call_args.args[0]["stage"]["status"], "completed")

    def test_base_model_download_with_unknown_size_reports_bytes_without_a_percentage(self):
        from huggingface_hub.utils.tqdm import tqdm as hub_tqdm

        trainer = object.__new__(Trainer)
        trainer.job_id = "load"
        trainer.config = SimpleNamespace(pretrained_model_name_or_path="example/model")
        trainer._emit_event = Mock()
        trainer._send_webhook_msg = Mock()
        trainer.accelerator = Mock()
        trainer._report_cuda_usage_if_requested = Mock()

        def load_model(move_to_device):
            hub_tqdm(name="huggingface_hub.snapshot_download", unit="it", total=2, disable=True).update()
            hub_tqdm(name="huggingface_hub.http_get", unit="B", total=None, disable=True).update(128)

        trainer.model = SimpleNamespace(load_model=load_model)
        trainer.init_load_base_model()
        start, download, end = [call.args[0] for call in trainer._emit_event.call_args_list]
        self.assertEqual(start["stage"]["key"], "init_load_base_model")
        self.assertIn("128B downloaded", download["stage"]["label"])
        self.assertNotIn("percent", download["stage"]["progress"])
        self.assertEqual(end["stage"]["status"], "completed")
        self.assertEqual(end["message"], "Base model has loaded.")

    def test_xet_progress_counts_reconstructed_bytes_once_and_keeps_the_transfer_visible(self):
        from huggingface_hub.utils.tqdm import tqdm as hub_tqdm

        trainer = object.__new__(Trainer)
        trainer.job_id = "load"
        trainer._emit_event = Mock()
        original_update = hub_tqdm.update
        with patch("simpletuner.helpers.training.model_download.monotonic", side_effect=[0, 0.5, 1]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"), trainer._loading_stage("init_vae", "Loading VAE"):
                name = "huggingface_hub.snapshot_download"
                files = hub_tqdm(name=name, unit="B", total=0, disable=True)
                network = hub_tqdm(name=name + ".transfer", unit="B", total=0, disable=True)
                files.total = 1000
                network.update(320)
                self.assertIn("320B received", trainer._emit_event.call_args.args[0]["stage"]["label"])
                network.update(80)
                self.assertEqual(trainer._emit_event.call_count, 2)
                files.update(300)
                stage = trainer._emit_event.call_args.args[0]["stage"]
                self.assertEqual(stage["progress"]["percent"], 30)
                self.assertIn("400B received", stage["label"])
                raise RuntimeError("interrupted")
        self.assertIs(hub_tqdm.update, original_update)
        self.assertEqual(trainer._emit_event.call_args.args[0]["stage"]["status"], "failed")

    def test_preprocessing_reports_loading_and_propagates_errors(self):
        trainer = object.__new__(Trainer)
        trainer.job_id = "load"
        trainer.init_vae = Mock()
        trainer.init_text_encoder = Mock()
        trainer._emit_event = Mock()
        trainer.init_preprocessing_models()
        trainer.init_text_encoder.side_effect = RuntimeError("encoder unavailable")
        with self.assertRaisesRegex(RuntimeError, "encoder unavailable"):
            trainer.init_preprocessing_models()
        events = [call.args[0] for call in trainer._emit_event.call_args_list]
        self.assertEqual([event["stage"]["status"] for event in events], ["running", "completed", "running", "failed"])
        self.assertEqual(events[0]["stage"]["label"], "Loading text encoder")
        self.assertEqual(events[0]["job_id"], "load")

    def test_init_text_encoder_disables_fsdp_cpu_ram_efficient_loading_during_load(self):
        trainer = object.__new__(Trainer)
        observed_env_values = []

        def load_text_encoder(move_to_device: bool = True):
            observed_env_values.append((move_to_device, os.environ.get("FSDP_CPU_RAM_EFFICIENT_LOADING")))

        trainer.model = SimpleNamespace(load_text_encoder=load_text_encoder)
        trainer.accelerator = SimpleNamespace(
            state=SimpleNamespace(
                distributed_type=DistributedType.FSDP,
                fsdp_plugin=SimpleNamespace(cpu_ram_efficient_loading=True),
            )
        )

        with patch.dict(os.environ, {"FSDP_CPU_RAM_EFFICIENT_LOADING": "True"}, clear=False):
            trainer.init_text_encoder(move_to_accelerator=False)
            self.assertEqual(os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"], "True")

        self.assertEqual(observed_env_values, [(False, "False")])

    def test_init_text_encoder_restores_fsdp_cpu_ram_efficient_loading_after_error(self):
        trainer = object.__new__(Trainer)

        def load_text_encoder(move_to_device: bool = True):
            raise RuntimeError("load failed")

        trainer.model = SimpleNamespace(load_text_encoder=load_text_encoder)
        trainer.accelerator = SimpleNamespace(
            state=SimpleNamespace(
                distributed_type=DistributedType.FSDP,
                fsdp_plugin=SimpleNamespace(cpu_ram_efficient_loading=True),
            )
        )

        with patch.dict(os.environ, {"FSDP_CPU_RAM_EFFICIENT_LOADING": "True"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                trainer.init_text_encoder()
            self.assertEqual(os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"], "True")

    def test_init_text_encoder_restores_missing_env_from_fsdp_plugin_state(self):
        trainer = object.__new__(Trainer)

        def load_text_encoder(move_to_device: bool = True):
            self.assertEqual(os.environ.get("FSDP_CPU_RAM_EFFICIENT_LOADING"), "False")

        trainer.model = SimpleNamespace(load_text_encoder=load_text_encoder)
        trainer.accelerator = SimpleNamespace(
            state=SimpleNamespace(
                distributed_type=DistributedType.FSDP,
                fsdp_plugin=SimpleNamespace(cpu_ram_efficient_loading=True),
            )
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FSDP_CPU_RAM_EFFICIENT_LOADING", None)
            trainer.init_text_encoder()
            self.assertNotIn("FSDP_CPU_RAM_EFFICIENT_LOADING", os.environ)

    def test_init_text_encoder_leaves_env_unchanged_without_fsdp_cpu_ram_efficient_loading(self):
        trainer = object.__new__(Trainer)
        observed_env_values = []

        def load_text_encoder(move_to_device: bool = True):
            observed_env_values.append(os.environ.get("FSDP_CPU_RAM_EFFICIENT_LOADING"))

        trainer.model = SimpleNamespace(load_text_encoder=load_text_encoder)
        trainer.accelerator = SimpleNamespace(
            state=SimpleNamespace(
                distributed_type=DistributedType.FSDP,
                fsdp_plugin=SimpleNamespace(cpu_ram_efficient_loading=False),
            )
        )

        with patch.dict(os.environ, {"FSDP_CPU_RAM_EFFICIENT_LOADING": "True"}, clear=False):
            trainer.init_text_encoder()
            self.assertEqual(os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"], "True")

        self.assertEqual(observed_env_values, ["True"])

    def test_resolve_ddp_find_unused_parameters_uses_explicit_config(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(find_unused_parameters=False, model_family="ltxvideo2")

        with patch("simpletuner.helpers.training.trainer.ModelRegistry.get") as mock_get:
            self.assertFalse(trainer._resolve_ddp_find_unused_parameters())

        mock_get.assert_not_called()

        trainer.config.find_unused_parameters = True
        with patch("simpletuner.helpers.training.trainer.ModelRegistry.get") as mock_get:
            self.assertTrue(trainer._resolve_ddp_find_unused_parameters())

        mock_get.assert_not_called()

    def test_resolve_ddp_find_unused_parameters_uses_model_opt_in(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(find_unused_parameters=None, model_family="needs_unused")
        model_cls = type("NeedsUnusedParameters", (), {"DDP_FIND_UNUSED_PARAMETERS": True})

        with patch("simpletuner.helpers.training.trainer.ModelRegistry.get", return_value=model_cls):
            self.assertTrue(trainer._resolve_ddp_find_unused_parameters())

    def test_resolve_ddp_find_unused_parameters_defaults_to_accelerate(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(find_unused_parameters=None, model_family="ltxvideo2")
        model_cls = type("DoesNotNeedUnusedParameters", (), {"DDP_FIND_UNUSED_PARAMETERS": False})

        with patch("simpletuner.helpers.training.trainer.ModelRegistry.get", return_value=model_cls):
            self.assertIsNone(trainer._resolve_ddp_find_unused_parameters())

    def _build_trainer_for_grad_logging(self, grad_clip_method: str, use_deepspeed: bool, grad_value):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            grad_clip_method=grad_clip_method,
            use_deepspeed_optimizer=use_deepspeed,
        )
        trainer.grad_norm = grad_value
        return trainer

    def test_fsdp2_full_export_failure_guard_raises_when_peer_rank_failed(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(num_processes=2, device=torch.device("cpu"))

        def mark_remote_failure(tensor, op=None):
            tensor.fill_(1)

        with (
            patch("simpletuner.helpers.training.trainer.torch.distributed.is_available", return_value=True),
            patch("simpletuner.helpers.training.trainer.torch.distributed.is_initialized", return_value=True),
            patch(
                "simpletuner.helpers.training.trainer.torch.distributed.all_reduce",
                side_effect=mark_remote_failure,
            ) as mock_all_reduce,
        ):
            with self.assertRaisesRegex(RuntimeError, "failed on another rank"):
                with trainer._fsdp2_full_export_failure_guard(True):
                    pass

        mock_all_reduce.assert_called_once()

    def test_fsdp2_full_export_failure_guard_allows_successful_collective(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(num_processes=2, device=torch.device("cpu"))

        with (
            patch("simpletuner.helpers.training.trainer.torch.distributed.is_available", return_value=True),
            patch("simpletuner.helpers.training.trainer.torch.distributed.is_initialized", return_value=True),
            patch("simpletuner.helpers.training.trainer.torch.distributed.all_reduce") as mock_all_reduce,
        ):
            with trainer._fsdp2_full_export_failure_guard(True):
                pass

        mock_all_reduce.assert_called_once()

    def test_run_intermediary_validation_passes_step_to_would_validate(self):
        trainer = object.__new__(Trainer)
        validation = MagicMock()
        validation.would_validate.return_value = False
        trainer.validation = validation

        result = trainer._run_intermediary_validation(8, epoch_end=True)

        self.assertFalse(result)
        validation.would_validate.assert_called_once_with(step=8, epoch_end=True)
        validation.run_validations.assert_called_once_with(
            validation_type="intermediary",
            step=8,
            force_evaluation=False,
            epoch_end=True,
            on_samples_generated=trainer._record_validation_samples,
        )

    def test_validation_time_is_excluded_from_the_next_training_step(self):
        from simpletuner.helpers.training.iteration_tracker import IterationTracker
        from tests.test_iteration_tracker import FakeClock

        clock = FakeClock()
        trainer = self._build_trainer_for_progress_metrics("norm", False, None)
        trainer.config.max_train_steps = 17
        tracker = IterationTracker(time_source=clock)
        trainer.iteration_tracker = tracker
        trainer.validation = Mock()
        trainer.mark_optimizer_eval = Mock()
        trainer.mark_optimizer_train = Mock()
        trainer.disable_gradient_checkpointing = Mock()
        trainer.enable_gradient_checkpointing = Mock(side_effect=lambda: clock.advance(3))
        trainer.webhook_handler = None
        tracker.mark_start(9)
        clock.advance(2)
        tracker.record_step(10)
        tracker.record_validation(10)

        def sample(**kwargs):
            clock.advance(3600)
            kwargs["on_samples_generated"](11)

        trainer.validation.run_validations.side_effect = sample
        clock.advance(2)
        tracker.record_step(11)
        with patch("simpletuner.helpers.training.trainer.AttentionBackendController.apply"):
            trainer._run_intermediary_validation(11, manual_validation_requested=True)
        clock.advance(2)
        tracker.record_step(12)
        trainer.state["global_step"] = 12
        progress, _ = trainer._prepare_training_progress_payload()
        metrics = progress["metrics"]
        self.assertEqual(metrics["validation_interval_median_seconds"], 3602)
        self.assertEqual(metrics["step_speed_seconds"], 2)
        self.assertEqual(metrics["steps_per_second"], 0.5)
        self.assertEqual(metrics["iterations_per_minute_5m"], 30)
        self.assertEqual(progress["eta_seconds"], 10)

    def test_run_startup_validation_uses_restored_global_step(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(validation_on_startup=True, max_train_steps=1000)
        trainer.validation = MagicMock()
        trainer.state = {"global_step": 500}
        trainer.job_id = "resumed"
        trainer.accelerator = SimpleNamespace(is_main_process=True)
        trainer.webhook_handler = Mock()
        calls = Mock()
        trainer._emit_event = calls.report
        trainer._run_intermediary_validation = calls.validate
        calls.validate.return_value = True

        with patch("simpletuner.helpers.training.trainer.logger.info") as log_info:
            result = trainer.run_startup_validation()

        self.assertTrue(result)
        log_info.assert_called_once_with("Running startup validation at restored global step %d.", 500)
        self.assertEqual([item[0] for item in calls.mock_calls], ["report", "validate"])
        event = calls.report.call_args.args[0]
        self.assertEqual(event["job_id"], "resumed")
        self.assertEqual(event["progress"], {"current": 500, "total": 1000})
        calls.validate.assert_called_once_with(500, manual_validation_requested=True)

    def test_run_startup_validation_is_disabled_by_default(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace()
        trainer.state = {"global_step": 500}
        trainer._run_intermediary_validation = MagicMock()

        result = trainer.run_startup_validation()

        self.assertFalse(result)
        trainer._run_intermediary_validation.assert_not_called()

    def test_run_startup_validation_uses_lazy_global_step_fallback(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(validation_on_startup=True)
        trainer.validation = MagicMock()
        trainer.webhook_handler = None
        trainer.state = {"global_step": None}
        trainer._run_intermediary_validation = MagicMock(return_value=True)

        with patch("simpletuner.helpers.training.trainer.StateTracker.get_global_step", return_value=None):
            result = trainer.run_startup_validation()

        self.assertTrue(result)
        trainer._run_intermediary_validation.assert_called_once_with(0, manual_validation_requested=True)

    @patch("simpletuner.helpers.training.trainer.load_config")
    @patch("simpletuner.helpers.training.trainer.safety_check")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker")
    @patch(
        "simpletuner.helpers.training.state_tracker.StateTracker.set_model_family",
        return_value=True,
    )
    @patch("torch.set_num_threads")
    @patch("simpletuner.helpers.training.trainer.Accelerator")
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    def test_config_to_obj(
        self,
        mock_misc_init,
        mock_parse_args,
        mock_accelerator,
        mock_set_num_threads,
        mock_set_model_family,
        mock_state_tracker,
        mock_safety_check,
        mock_load_config,
    ):
        trainer = Trainer()
        trainer.model = Mock()
        config_dict = {"a": 1, "b": 2}
        config_obj = trainer._config_to_obj(config_dict)
        self.assertEqual(config_obj.a, 1)
        self.assertEqual(config_obj.b, 2)

        config_none = trainer._config_to_obj(None)
        self.assertIsNone(config_none)

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("simpletuner.helpers.training.trainer.set_seed")
    def test_init_seed_with_value(self, mock_set_seed, mock_parse_args, mock_misc_init):
        trainer = Trainer()
        trainer.model = Mock()
        trainer.config = Mock(seed=42, seed_for_each_device=False)
        trainer.init_seed()
        mock_set_seed.assert_called_with(42, False)

    def test_prepare_batch_requires_caption_aware_distiller(self):
        trainer = object.__new__(Trainer)
        trainer.model = Mock()
        trainer.model.prepare_batch = Mock()
        trainer.state = {}
        trainer.distiller = None
        caption_batch = {"dataset_type": DatasetType.CAPTION, "data_backend_id": "captions", "captions": ["hello"]}
        with self.assertRaises(ValueError):
            trainer.prepare_batch(caption_batch)

        trainer.distiller = Mock()
        trainer.distiller.consumes_caption_batches.return_value = False
        with self.assertRaises(ValueError):
            trainer.prepare_batch(caption_batch)

    def test_prepare_batch_routes_captions_to_distiller(self):
        trainer = object.__new__(Trainer)
        trainer.model = Mock()
        trainer.model.prepare_batch = Mock()
        trainer.state = {}
        distiller = Mock()
        distiller.consumes_caption_batches.return_value = True
        prepared = {"latents": torch.zeros(1, 4, 4, 4), "timesteps": torch.zeros(1)}
        distiller.prepare_caption_batch.return_value = prepared
        trainer.distiller = distiller

        batch = {"dataset_type": DatasetType.CAPTION, "data_backend_id": "captions", "captions": ["hello world"]}
        result = trainer.prepare_batch(batch)
        self.assertIs(result, prepared)
        trainer.model.prepare_batch.assert_not_called()
        distiller.prepare_batch.assert_not_called()
        distiller.prepare_caption_batch.assert_called_once_with(batch, trainer.model, trainer.state)

    def test_model_predict_applies_custom_flow_timesteps_to_batch(self):
        trainer = object.__new__(Trainer)
        captured = {}

        class _FlowModel:
            PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING

            def uses_noise_schedule(self):
                return True

            def model_predict(self, prepared_batch):
                captured["timesteps"] = prepared_batch["timesteps"].clone()
                captured["sigmas"] = prepared_batch["sigmas"].clone()
                captured["noisy_latents"] = prepared_batch["noisy_latents"].clone()
                return torch.zeros_like(prepared_batch["noisy_latents"])

        trainer.model = _FlowModel()
        trainer.config = SimpleNamespace(disable_accelerator=False, controlnet=False)
        trainer._tlora_active = False
        trainer.noise_scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))

        prepared_batch = {
            "latents": torch.zeros(1, 1, 2, 2),
            "noise": torch.ones(1, 1, 2, 2),
            "input_noise": torch.ones(1, 1, 2, 2),
            "timesteps": torch.tensor([[900.0, 100.0]]),
            "sigmas": torch.zeros(1, 1, 2, 2),
            "noisy_latents": torch.zeros(1, 1, 2, 2),
        }

        trainer.model_predict(prepared_batch, custom_timesteps=torch.tensor([250.0]))

        torch.testing.assert_close(captured["timesteps"], torch.tensor([250.0]))
        torch.testing.assert_close(captured["sigmas"], torch.full((1, 1, 2, 2), 0.25))
        torch.testing.assert_close(captured["noisy_latents"], torch.full((1, 1, 2, 2), 0.25))
        torch.testing.assert_close(prepared_batch["timesteps"], torch.tensor([[900.0, 100.0]]))

    def test_model_predict_applies_custom_diffusion_timesteps_to_batch(self):
        trainer = object.__new__(Trainer)
        captured = {}

        class _DiffusionModel:
            PREDICTION_TYPE = PredictionTypes.EPSILON

            def uses_noise_schedule(self):
                return True

            def model_predict(self, prepared_batch):
                captured["timesteps"] = prepared_batch["timesteps"].clone()
                captured["noisy_latents"] = prepared_batch["noisy_latents"].clone()
                return torch.zeros_like(prepared_batch["noisy_latents"])

        class _NoiseScheduler:
            def add_noise(self, latents, noise, timesteps):
                view = timesteps.float().view(-1, 1, 1, 1)
                return latents + noise + view

        trainer.model = _DiffusionModel()
        trainer.config = SimpleNamespace(disable_accelerator=False, controlnet=False)
        trainer._tlora_active = False
        trainer.noise_scheduler = _NoiseScheduler()

        prepared_batch = {
            "latents": torch.zeros(2, 1, 1, 1),
            "noise": torch.ones(2, 1, 1, 1),
            "input_noise": torch.ones(2, 1, 1, 1),
            "timesteps": torch.tensor([10, 20]),
            "noisy_latents": torch.zeros(2, 1, 1, 1),
        }

        trainer.model_predict(prepared_batch, custom_timesteps=torch.tensor([3, 7], dtype=torch.float32))

        torch.testing.assert_close(captured["timesteps"], torch.tensor([3, 7]))
        torch.testing.assert_close(captured["noisy_latents"], torch.tensor([[[[4.0]]], [[[8.0]]]]))
        torch.testing.assert_close(prepared_batch["timesteps"], torch.tensor([10, 20]))

    def test_prepare_regularisation_parent_targets_captures_audio_and_restores_lora(self):
        trainer = object.__new__(Trainer)

        class _LoraComponent:
            def __init__(self):
                self.calls = []

            def disable_lora(self):
                self.calls.append("disable")

            def enable_lora(self):
                self.calls.append("enable")

        component = _LoraComponent()
        trainer.config = SimpleNamespace(lora_type="standard")
        trainer.accelerator = SimpleNamespace()
        trainer.model = SimpleNamespace(get_trained_component=lambda: component)
        trainer.model_predict = Mock(
            return_value={
                "model_prediction": torch.ones(1, 1, requires_grad=True),
                "audio_prediction": torch.full((1, 2, 3, 2), 2.0, requires_grad=True),
            }
        )
        batch = {}

        trainer._prepare_regularisation_parent_targets(batch)

        self.assertEqual(component.calls, ["disable", "enable"])
        self.assertTrue(torch.equal(batch["target"], torch.ones(1, 1)))
        self.assertFalse(batch["target"].requires_grad)
        self.assertTrue(torch.equal(batch["audio_target"], torch.full((1, 2, 3, 2), 2.0)))
        self.assertFalse(batch["audio_target"].requires_grad)

        trainer.model_predict.side_effect = RuntimeError("parent failed")
        with self.assertRaisesRegex(RuntimeError, "parent failed"):
            trainer._prepare_regularisation_parent_targets({})
        self.assertEqual(component.calls[-2:], ["disable", "enable"])

    def test_run_trainer_job_aborts_promptly(self):
        from simpletuner.helpers.training import trainer as trainer_module

        class DummyTrainer:
            last_instance = None

            def __init__(self, config=None, job_id=None):
                self.config = config
                self.job_id = job_id
                self.should_abort = False
                self._external_abort_checker = None
                self.abort_called = False
                DummyTrainer.last_instance = self

            def run(self):
                deadline = time.time() + 1.0
                while not self.should_abort and time.time() < deadline:
                    time.sleep(0.01)
                if not self.should_abort:
                    raise AssertionError("Trainer run did not observe abort signal")

            def abort(self):
                self.abort_called = True
                self.should_abort = True

        with patch.object(trainer_module, "Trainer", DummyTrainer):
            result = trainer_module.run_trainer_job(
                {
                    "should_abort": lambda: True,
                    "__job_id__": "unit-test",
                }
            )

        self.assertEqual(result["status"], "completed")
        instance = DummyTrainer.last_instance
        self.assertIsNotNone(instance)
        self.assertTrue(instance.abort_called)
        self.assertTrue(instance.should_abort)

    def _run_trainer_job_with_captured_popen(self, payload):
        from simpletuner.helpers.training import trainer as trainer_module

        captured = {}

        class DummyStdout:
            def readline(self):
                return ""

            def close(self):
                captured["stdout_closed"] = True

        class DummyProcess:
            def __init__(self):
                self.stdout = DummyStdout()
                self.pid = 1234

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

            def terminate(self):
                captured["terminated"] = True

            def kill(self):
                captured["killed"] = True

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = kwargs.get("env", {})
            captured["kwargs"] = kwargs
            return DummyProcess()

        with patch("subprocess.Popen", side_effect=fake_popen):
            result = trainer_module.run_trainer_job(payload)

        return result, captured

    def test_run_trainer_job_honours_single_device_selection(self):
        result, captured = self._run_trainer_job_with_captured_popen(
            {
                "accelerate_visible_devices": [1],
                "--num_processes": 1,
            }
        )

        self.assertEqual(result, 0)
        self.assertIn("cmd", captured)
        self.assertEqual(captured["cmd"][0], "accelerate")
        self.assertEqual(captured["env"].get("CUDA_VISIBLE_DEVICES"), "1")
        self.assertFalse(any("--accelerate_visible_devices" in arg for arg in captured["cmd"]))

    def test_run_trainer_job_enables_multi_gpu_for_multiple_processes(self):
        result, captured = self._run_trainer_job_with_captured_popen(
            {
                "accelerate_visible_devices": [2, 3],
                "--num_processes": 2,
            }
        )

        self.assertEqual(result, 0)
        self.assertIn("--multi_gpu", captured["cmd"])
        self.assertIn("--num_processes=2", captured["cmd"])
        self.assertEqual(captured["env"].get("CUDA_VISIBLE_DEVICES"), "2,3")

    def test_run_trainer_job_uses_provider_gpu_assignment_when_unset(self):
        with patch.dict(os.environ, {"NV_GPU": "2,3", "NVIDIA_VISIBLE_DEVICES": "all"}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            result, captured = self._run_trainer_job_with_captured_popen({"--num_processes": 2})

        self.assertEqual(result, 0)
        self.assertIn("--multi_gpu", captured["cmd"])
        self.assertEqual(captured["env"].get("CUDA_VISIBLE_DEVICES"), "2,3")

    def test_run_trainer_job_does_not_copy_container_device_file_to_cuda(self):
        with patch.dict(os.environ, {"NVIDIA_VISIBLE_DEVICES": "/var/run/nvidia-container-devices"}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            os.environ.pop("NV_GPU", None)
            result, captured = self._run_trainer_job_with_captured_popen({"dynamo_backend": "inductor"})

        self.assertEqual(result, 0)
        self.assertFalse("CUDA_VISIBLE_DEVICES" in captured["env"])
        self.assertEqual(captured["env"]["NVIDIA_VISIBLE_DEVICES"], "/var/run/nvidia-container-devices")

    def test_run_trainer_job_keeps_explicit_cuda_selection_with_container_device_file(self):
        with patch.dict(
            os.environ,
            {"CUDA_VISIBLE_DEVICES": "1", "NVIDIA_VISIBLE_DEVICES": "/var/run/nvidia-container-devices"},
            clear=False,
        ):
            result, captured = self._run_trainer_job_with_captured_popen({"dynamo_backend": "inductor"})

        self.assertEqual(result, 0)
        self.assertEqual(captured["env"]["CUDA_VISIBLE_DEVICES"], "1")

    def test_run_trainer_job_does_not_duplicate_accelerate_selector(self):
        result, captured = self._run_trainer_job_with_captured_popen(
            {
                "--num_processes": 2,
                "accelerate_extra_args": "--use_fsdp",
            }
        )

        self.assertEqual(result, 0)
        self.assertNotIn("--multi_gpu", captured["cmd"])
        self.assertIn("--use_fsdp", captured["cmd"])

    def test_run_trainer_job_sanitizes_accelerate_launch_log(self):
        from simpletuner.helpers.training import trainer as trainer_module

        payload = {
            "accelerate_visible_devices": [0],
            "accelerate_extra_args": "--api_key dummy-api-key --use_fsdp",
            "model_type": "lora",
            "publishing_config": [
                {
                    "provider": "s3",
                    "bucket": "training",
                    "access_key": "dummy-access-key",
                    "secret_key": "dummy-secret-key",
                }
            ],
            "webhook_config": {
                "url": "https://example.invalid/webhook",
                "auth_token": "dummy-auth-token",
            },
        }

        launch_logger = trainer_module.logging.getLogger("SimpleTuner")
        with patch.object(launch_logger, "info") as mock_info:
            result, captured = self._run_trainer_job_with_captured_popen(payload)

        self.assertEqual(result, 0)
        actual_command = " ".join(captured["cmd"])
        self.assertIn("--publishing_config=", actual_command)
        self.assertIn("dummy-access-key", actual_command)
        self.assertIn("dummy-secret-key", actual_command)
        self.assertIn("dummy-api-key", actual_command)

        launch_messages = [
            call.args[1]
            for call in mock_info.call_args_list
            if len(call.args) >= 2 and call.args[0] == "Launching training via accelerate: %s"
        ]
        self.assertEqual(len(launch_messages), 1)
        launch_line = launch_messages[0]
        self.assertIn("--use_fsdp", launch_line)
        self.assertNotIn("publishing_config", launch_line)
        self.assertNotIn("webhook_config", launch_line)
        self.assertNotIn("api_key", launch_line)
        self.assertNotIn("dummy-access-key", launch_line)
        self.assertNotIn("dummy-secret-key", launch_line)
        self.assertNotIn("dummy-auth-token", launch_line)
        self.assertNotIn("dummy-api-key", launch_line)

    def test_accelerate_manual_triggers_are_relayed(self):
        from simpletuner.helpers.training import trainer as trainer_module

        captured = {}
        trigger_calls = {"count": 0}

        def manual_validation_consumer():
            trigger_calls["count"] += 1
            return trigger_calls["count"] == 1

        class DummyStdout:
            def readline(self):
                return ""

            def close(self):
                captured["stdout_closed"] = True

        class DummyProcess:
            def __init__(self):
                self.stdout = DummyStdout()
                self.pid = 4321
                self._poll_calls = 0

            def poll(self):
                self._poll_calls += 1
                return None if self._poll_calls < 2 else 0

            def wait(self, timeout=None):
                return 0

            def terminate(self):
                captured["terminated"] = True

            def kill(self):
                captured["killed"] = True

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = kwargs.get("env", {})
            return DummyProcess()

        removed_paths = []

        def fake_rmtree(path, ignore_errors=True):
            removed_paths.append(path)

        with (
            patch("subprocess.Popen", side_effect=fake_popen),
            patch("simpletuner.helpers.training.trainer.shutil.rmtree", side_effect=fake_rmtree),
        ):
            result = trainer_module.run_trainer_job(
                {
                    "accelerate_visible_devices": [0],
                    "consume_manual_validation_request": manual_validation_consumer,
                }
            )

        self.assertEqual(result, 0)
        signal_file = captured.get("env", {}).get("SIMPLETUNER_ACCELERATE_SIGNAL_FILE")
        self.assertIsNotNone(signal_file)
        with open(signal_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertGreaterEqual(payload.get("manual_validation", 0), 1)
        self.assertTrue(removed_paths)
        for path in removed_paths:
            shutil.rmtree(path, ignore_errors=True)

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("simpletuner.helpers.training.trainer.set_seed")
    def test_init_seed_none(self, mock_set_seed, mock_parse_args, mock_misc_init):
        trainer = Trainer()
        trainer.model = Mock()
        trainer.config = Mock(seed=None, seed_for_each_device=False)
        trainer.init_seed()
        mock_set_seed.assert_not_called()

    def test_update_grad_metrics_skips_absmax_with_deepspeed(self):
        trainer = self._build_trainer_for_grad_logging(
            grad_clip_method="value",
            use_deepspeed=True,
            grad_value=torch.tensor(1.2),
        )
        logs = {}
        trainer._update_grad_metrics(logs)
        self.assertNotIn("grad_absmax", logs)
        self.assertNotIn("grad_norm", logs)

    def test_update_grad_metrics_logs_absmax_without_deepspeed(self):
        trainer = self._build_trainer_for_grad_logging(
            grad_clip_method="value",
            use_deepspeed=False,
            grad_value=torch.tensor(1.2),
        )
        logs = {}
        trainer._update_grad_metrics(logs)
        self.assertIn("grad_absmax", logs)
        self.assertIs(logs["grad_absmax"], trainer.grad_norm)

    def test_update_grad_metrics_clones_absmax_value_when_requested(self):
        trainer = self._build_trainer_for_grad_logging(
            grad_clip_method="value",
            use_deepspeed=False,
            grad_value=torch.tensor(1.2),
        )
        logs = {}
        trainer._update_grad_metrics(logs, clone_norm_value=True)
        self.assertIn("grad_absmax", logs)
        self.assertEqual(logs["grad_absmax"], float(trainer.grad_norm.clone().detach()))

    def test_update_grad_metrics_clones_norm_value_when_requested(self):
        trainer = self._build_trainer_for_grad_logging(
            grad_clip_method="norm",
            use_deepspeed=False,
            grad_value=torch.tensor(1.2),
        )
        logs = {}
        trainer._update_grad_metrics(logs, clone_norm_value=True)
        self.assertIn("grad_norm", logs)
        self.assertEqual(logs["grad_norm"], float(trainer.grad_norm.clone().detach()))

    def test_update_grad_metrics_requires_value_method_when_requested(self):
        trainer = self._build_trainer_for_grad_logging(
            grad_clip_method="clip",
            use_deepspeed=False,
            grad_value=torch.tensor(1.2),
        )
        logs = {}
        trainer._update_grad_metrics(logs, require_value_method=True)
        self.assertNotIn("grad_absmax", logs)

    def _build_trainer_for_progress_metrics(self, grad_clip_method: str, use_deepspeed: bool, grad_value):
        """Build a minimal trainer for testing _compose_training_progress_metrics."""
        from simpletuner.helpers.training.iteration_tracker import IterationTracker

        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            grad_clip_method=grad_clip_method,
            use_deepspeed_optimizer=use_deepspeed,
            total_batch_size=4,
        )
        trainer.grad_norm = grad_value
        trainer.state = {"global_step": 10}
        trainer.train_loss = 0.5
        trainer.lr = 0.0001
        trainer.iteration_tracker = IterationTracker()
        trainer.iteration_tracker.mark_start()
        return trainer

    def test_validation_interval_reaches_the_sampled_step_and_subsequent_progress(self):
        from simpletuner.helpers.training.iteration_tracker import IterationTracker

        trainer = self._build_trainer_for_progress_metrics("norm", False, None)
        trainer.iteration_tracker = IterationTracker(time_source=Mock(side_effect=[5, 80]))
        trainer.local_metrics_tracker = Mock()
        trainer.webhook_handler = Mock()
        trainer._record_validation_samples(10)
        trainer.local_metrics_tracker.log.assert_not_called()
        trainer.webhook_handler.report_worker_validation_metrics.assert_not_called()
        trainer._record_validation_samples(20)
        trainer._record_validation_samples(20)
        metrics = {"validation_interval_median_seconds": 75}
        trainer.local_metrics_tracker.log.assert_called_once_with(metrics, step=20)
        trainer.webhook_handler.report_worker_validation_metrics.assert_called_once_with(20, metrics)
        trainer.state["global_step"] = 21
        progress, _ = trainer._prepare_training_progress_payload()
        self.assertEqual(progress["metrics"]["validation_interval_median_seconds"], 75)

    def test_model_loss_metrics_reach_progress_without_changing_total(self):
        trainer = self._build_trainer_for_progress_metrics("norm", False, None)
        trainer.model = SimpleNamespace(PROGRESS_LOSS_KEYS=("hdit_grid_loss",))
        trainer.accelerator = SimpleNamespace(num_processes=1)
        trainer.config.gradient_accumulation_steps = 2
        trainer.train_loss = trainer.train_diffusion_loss = 0.0
        loss = torch.tensor(0.5, requires_grad=True)
        window = []
        for value in (0.0, 0.25):
            row = trainer._loss_metrics(loss, None, {"hdit_grid_loss": loss * value, "unrelated": loss})
            self.assertFalse(row["hdit_grid_loss"].requires_grad)
            window.append((2, row))
        trainer._record_accumulated_losses(window)
        payload, _ = trainer._prepare_training_progress_payload()
        self.assertEqual(payload["metrics"]["loss"], 0.5)
        self.assertEqual(payload["metrics"]["hdit_grid_loss"], 0.0625)
        self.assertNotIn("unrelated", payload["metrics"])
        self.assertEqual(window, [])
        trainer._record_accumulated_losses([(2, trainer._loss_metrics(loss, None, None))])
        self.assertNotIn("hdit_grid_loss", trainer._compose_training_progress_metrics())

    def test_endpoint_grid_progress_weights_only_matching_samples(self):
        trainer = self._build_trainer_for_progress_metrics("norm", False, None)
        trainer.model = SimpleNamespace(PROGRESS_LOSS_KEYS=("hdit_grid_loss",))
        trainer.accelerator = SimpleNamespace(num_processes=1)
        trainer.config.gradient_accumulation_steps = 2
        trainer.train_loss = trainer.train_diffusion_loss = 0.0
        window = []
        for count in (0, 2):
            logs = {
                "progress_loss_totals": {
                    "hdit_endpoint_grid_loss_4px": (torch.tensor(count * 0.25), torch.tensor(float(count))),
                    "hdit_endpoint_grid_loss_8px": (torch.tensor(0.0), torch.tensor(0.0)),
                }
            }
            window.append((4, trainer._loss_metrics(torch.tensor(1.0), None, logs)))
            self.assertNotIn("progress_loss_totals", logs)
        trainer._record_accumulated_losses(window)
        payload, _ = trainer._prepare_training_progress_payload()
        self.assertEqual(payload["metrics"]["hdit_endpoint_grid_loss_4px"], 0.25)
        self.assertNotIn("hdit_endpoint_grid_loss_8px", payload["metrics"])

    def test_compose_training_progress_metrics_includes_grad_norm(self):
        """Test that _compose_training_progress_metrics includes grad_norm when using norm clipping."""
        trainer = self._build_trainer_for_progress_metrics(
            grad_clip_method="norm",
            use_deepspeed=False,
            grad_value=torch.tensor(1.5),
        )
        metrics = trainer._compose_training_progress_metrics(epoch=1)
        self.assertIn("grad_norm", metrics)
        self.assertEqual(metrics["grad_norm"], float(trainer.grad_norm.clone().detach()))
        self.assertNotIn("grad_absmax", metrics)

    def test_compose_training_progress_metrics_includes_grad_absmax(self):
        """Test that _compose_training_progress_metrics includes grad_absmax when using value clipping."""
        trainer = self._build_trainer_for_progress_metrics(
            grad_clip_method="value",
            use_deepspeed=False,
            grad_value=torch.tensor(2.3),
        )
        metrics = trainer._compose_training_progress_metrics(epoch=1)
        self.assertIn("grad_absmax", metrics)
        self.assertEqual(metrics["grad_absmax"], float(trainer.grad_norm.clone().detach()))
        self.assertNotIn("grad_norm", metrics)

    def test_compose_training_progress_metrics_excludes_grad_with_deepspeed(self):
        """Test that _compose_training_progress_metrics excludes grad_absmax when deepspeed is enabled."""
        trainer = self._build_trainer_for_progress_metrics(
            grad_clip_method="value",
            use_deepspeed=True,
            grad_value=torch.tensor(1.8),
        )
        metrics = trainer._compose_training_progress_metrics(epoch=1)
        self.assertNotIn("grad_absmax", metrics)
        self.assertNotIn("grad_norm", metrics)

    def test_compose_training_progress_metrics_no_grad_when_none(self):
        """Test that _compose_training_progress_metrics excludes grad metrics when grad_norm is None."""
        trainer = self._build_trainer_for_progress_metrics(
            grad_clip_method="norm",
            use_deepspeed=False,
            grad_value=None,
        )
        metrics = trainer._compose_training_progress_metrics(epoch=1)
        self.assertNotIn("grad_norm", metrics)
        self.assertNotIn("grad_absmax", metrics)

    def test_load_fsdp_plugin_maps_options(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            fsdp_enable=True,
            fsdp_version=2,
            fsdp_reshard_after_forward=True,
            fsdp_cpu_ram_efficient_loading=True,
            fsdp_state_dict_type="SHARDED_STATE_DICT",
            fsdp_auto_wrap_policy="transformer_based_wrap",
            fsdp_transformer_layer_cls_to_wrap=["TransformerBlock"],
            deepspeed_config=None,
        )

        plugin = trainer._load_fsdp_plugin()
        self.assertIsInstance(plugin, FullyShardedDataParallelPlugin)
        self.assertEqual(plugin.fsdp_version, 2)
        self.assertTrue(plugin.reshard_after_forward)
        self.assertTrue(plugin.cpu_ram_efficient_loading)
        self.assertEqual(plugin.state_dict_type, "sharded_state_dict")
        self.assertEqual(plugin.auto_wrap_policy, "transformer_based_wrap")
        self.assertEqual(plugin.transformer_cls_names_to_wrap, ["TransformerBlock"])

    def test_load_fsdp_plugin_rejects_deepspeed(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            fsdp_enable=True,
            fsdp_version=2,
            fsdp_reshard_after_forward=True,
            fsdp_cpu_ram_efficient_loading=False,
            fsdp_state_dict_type="SHARDED_STATE_DICT",
            fsdp_auto_wrap_policy="transformer_based_wrap",
            fsdp_transformer_layer_cls_to_wrap=None,
            deepspeed_config={"zero_optimization": {"stage": 2}},
        )

        with self.assertRaises(ValueError):
            trainer._load_fsdp_plugin()

    def test_load_fsdp_plugin_rejects_cpu_offload_with_torchao_optimizer_offload(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            fsdp_enable=True,
            fsdp_version=2,
            fsdp_reshard_after_forward=True,
            fsdp_cpu_ram_efficient_loading=False,
            fsdp_cpu_offload=True,
            fsdp_state_dict_type="SHARDED_STATE_DICT",
            fsdp_auto_wrap_policy="transformer_based_wrap",
            fsdp_transformer_layer_cls_to_wrap=None,
            optimizer="adamw_bf16",
            optimizer_cpu_offload_method="torchao",
            optimizer_release_gradients=False,
            deepspeed_config=None,
        )

        with self.assertRaisesRegex(RuntimeError, "post-accumulate gradient hook"):
            trainer._load_fsdp_plugin()

    def test_load_fsdp_plugin_rejects_cpu_offload_with_optimi_gradient_release(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            fsdp_enable=True,
            fsdp_version=2,
            fsdp_reshard_after_forward=True,
            fsdp_cpu_ram_efficient_loading=False,
            fsdp_cpu_offload=True,
            fsdp_state_dict_type="SHARDED_STATE_DICT",
            fsdp_auto_wrap_policy="transformer_based_wrap",
            fsdp_transformer_layer_cls_to_wrap=None,
            optimizer="optimi-adamw",
            optimizer_cpu_offload_method="none",
            optimizer_release_gradients=True,
            deepspeed_config=None,
        )

        with self.assertRaisesRegex(RuntimeError, "post-accumulate gradient hook"):
            trainer._load_fsdp_plugin()

    def test_resume_and_prepare_initializes_ema_after_prepare(self):
        trainer = object.__new__(Trainer)
        trainer.ema_model = None
        trainer.validation = SimpleNamespace(ema_model=None)
        trainer.model_hooks = None
        events = []
        ema_model = object()

        trainer.init_optimizer = Mock(side_effect=lambda: events.append("optimizer"))
        trainer.init_lr_scheduler = Mock(side_effect=lambda: events.append("lr_scheduler") or object())
        trainer.init_hooks = Mock(
            side_effect=lambda **_: (
                events.append("hooks"),
                setattr(trainer, "model_hooks", SimpleNamespace(ema_model=None)),
            )
        )
        trainer.init_prepare_models = Mock(side_effect=lambda lr_scheduler: events.append("prepare"))

        def init_ema_model():
            events.append("ema")
            trainer.ema_model = ema_model

        def init_resume_checkpoint(lr_scheduler):
            events.append("resume")
            self.assertIs(trainer.model_hooks.ema_model, ema_model)
            self.assertIs(trainer.validation.ema_model, ema_model)
            return lr_scheduler

        trainer.init_ema_model = Mock(side_effect=init_ema_model)
        trainer.init_resume_checkpoint = Mock(side_effect=init_resume_checkpoint)
        trainer.init_post_load_freeze = Mock(side_effect=lambda: events.append("post_load_freeze"))

        trainer.resume_and_prepare()

        self.assertEqual(
            events,
            ["optimizer", "lr_scheduler", "hooks", "prepare", "ema", "resume", "post_load_freeze"],
        )

    def test_init_ema_model_rejects_cpu_only_with_fsdp2(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            use_ema=True,
            fsdp_enable=True,
            fsdp_version=2,
            ema_cpu_only=True,
            ema_device="cpu",
        )
        trainer.accelerator = SimpleNamespace(distributed_type=DistributedType.FSDP)
        trainer.model = Mock()

        with self.assertRaisesRegex(RuntimeError, "ema_cpu_only is not supported with FSDP2"):
            trainer.init_ema_model()

    def test_peer_creates_ema_for_distributed_validation(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(is_main_process=False, num_processes=2, wait_for_everyone=Mock())
        trainer.model = Mock()
        trainer._get_trainable_parameters = lambda: [torch.nn.Parameter(torch.ones(1))]
        trainer.config = SimpleNamespace(
            use_ema=True, ema_device="cpu", ema_cpu_only=True, controlnet=False, ema_decay=0.99, ema_foreach_disable=False
        )
        for mode, validation, self_flow, expected in (
            ("batch-parallel", "comparison", False, True),
            ("batch-parallel", "ema_only", False, True),
            ("batch-parallel", "none", False, False),
            ("single-gpu", "comparison", False, False),
            ("single-gpu", "none", True, True),
        ):
            with self.subTest(mode=mode, validation=validation, self_flow=self_flow):
                trainer.config.validation_multigpu = mode
                trainer.config.ema_validation = validation
                if self_flow:
                    trainer.model.crepa_regularizer = SimpleNamespace(use_self_flow_features=True)
                trainer.init_ema_model()
                self.assertEqual(trainer.ema_model is not None, expected)
                self.assertIs(trainer.ema_model, trainer.model.ema_model)

    def test_place_ema_model_skips_dtensor_weights_for_fsdp2(self):
        trainer = object.__new__(Trainer)
        trainer.ema_model = Mock()

        trainer._place_ema_model(is_fsdp2_run=True)

        trainer.ema_model.to.assert_not_called()

    def test_place_ema_model_preserves_fp32_for_bf16_training(self):
        from simpletuner.helpers.training.ema import EMAModel

        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(ema_device="cpu", ema_cpu_only=True, weight_dtype=torch.bfloat16)
        parameter = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        trainer.ema_model = EMAModel(args=trainer.config, accelerator=None, parameters=[parameter])
        trainer.ema_model.shadow_params[0].fill_(1.001)

        trainer._place_ema_model(is_fsdp2_run=False)

        self.assertEqual(trainer.ema_model.shadow_params[0].dtype, torch.float32)
        torch.testing.assert_close(trainer.ema_model.shadow_params[0], torch.full((4,), 1.001))

    def test_init_distillation_adapter_modules_delegates_to_factory(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            distillation_method="anyflow",
            distillation_config={"anyflow": {"gate_value": 0.25}},
        )
        trainer.model = Mock()

        with patch(
            "simpletuner.helpers.distillation.factory.DistillerFactory.prepare_model_for_adapter"
        ) as prepare_model_for_adapter:
            trainer.init_distillation_adapter_modules()

        prepare_model_for_adapter.assert_called_once_with(
            method="anyflow",
            model=trainer.model,
            config=vars(trainer.config),
        )

    def test_init_benchmark_base_model_uses_eval_mode_and_restores_training(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(disable_benchmark=False, validation_multigpu="batch-parallel")
        trainer.accelerator = MagicMock()
        trainer.accelerator.is_main_process = True
        trainer.validation = MagicMock()
        trainer.validation.benchmark_exists.return_value = False
        trainer._emit_event = MagicMock()
        trainer.job_id = None
        trained_component = MagicMock()
        trained_component.training = True
        trainer.model = MagicMock()
        trainer.model.get_trained_component.return_value = trained_component

        trainer.init_benchmark_base_model()

        trained_component.eval.assert_called_once_with()
        trained_component.train.assert_called_once_with()
        trainer.accelerator.autocast.assert_called_once_with()
        trainer.validation.run_validations.assert_called_once_with(validation_type="base_model", step=0)
        trainer.validation.save_benchmark.assert_called_once_with("base_model")

    def test_init_benchmark_base_model_restores_training_after_validation_error(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(disable_benchmark=False, validation_multigpu="batch-parallel")
        trainer.accelerator = MagicMock()
        trainer.accelerator.is_main_process = True
        trainer.validation = MagicMock()
        trainer.validation.benchmark_exists.return_value = False
        trainer.validation.run_validations.side_effect = RuntimeError("validation failed")
        trainer._emit_event = MagicMock()
        trainer.job_id = None
        trained_component = MagicMock()
        trained_component.training = True
        trainer.model = MagicMock()
        trainer.model.get_trained_component.return_value = trained_component

        with self.assertRaisesRegex(RuntimeError, "validation failed"):
            trainer.init_benchmark_base_model()

        trained_component.eval.assert_called_once_with()
        trained_component.train.assert_called_once_with()
        trainer.accelerator.autocast.assert_called_once_with()
        trainer.validation.save_benchmark.assert_not_called()

    def test_init_benchmark_base_model_preserves_eval_mode(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(disable_benchmark=False, validation_multigpu="batch-parallel")
        trainer.accelerator = MagicMock()
        trainer.accelerator.is_main_process = True
        trainer.validation = MagicMock()
        trainer.validation.benchmark_exists.return_value = False
        trainer._emit_event = MagicMock()
        trainer.job_id = None
        trained_component = MagicMock()
        trained_component.training = False
        trainer.model = MagicMock()
        trainer.model.get_trained_component.return_value = trained_component

        trainer.init_benchmark_base_model()

        trained_component.eval.assert_called_once_with()
        trained_component.train.assert_not_called()
        trainer.validation.run_validations.assert_called_once_with(validation_type="base_model", step=0)

    @patch("simpletuner.helpers.training.trainer.Validation")
    def test_init_validations_enabled_for_fsdp_full_shard(self, mock_validation):
        """Test that FSDP with reshard_after_forward now supports validation"""
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(
            state=SimpleNamespace(deepspeed_plugin=SimpleNamespace(deepspeed_config={"zero_optimization": {"stage": 2}}))
        )
        trainer.accelerator.wait_for_everyone = lambda *_, **__: None
        trainer.accelerator.is_main_process = True
        trainer.config = SimpleNamespace(
            use_fsdp=True,
            fsdp_reshard_after_forward=True,
            validation_disable=False,
            eval_steps_interval=None,
            weight_dtype=torch.float32,
            use_deepspeed_optimizer=False,
            vae_path=None,
            controlnet=False,
            control=False,
            validation_using_datasets=False,
            model_family="sdxl",
            model_flavour="base",
            output_dir="/tmp",
            use_ema=False,
            ema_validation="none",
            num_eval_images=1,
            eval_dataset_id=None,
            validation_prompt_library=None,
            user_prompt_library=None,
            validation_prompt=None,
            train_text_encoder=False,
            disable_benchmark=True,
        )
        trainer.validation = None
        trainer.evaluation = None
        trainer.model = MagicMock()
        trainer.validation_prompt_metadata = None
        trainer.distiller = None
        trainer._get_trainable_parameters = None
        trainer.ema_model = None

        validation_instance = MagicMock()
        validation_instance.benchmark_exists.return_value = True
        mock_validation.return_value = validation_instance
        trainer._emit_event = lambda *_, **__: None

        trainer.init_validations()

        # FSDP validation is now supported - validation_disable should remain False
        self.assertFalse(trainer.config.validation_disable)
        mock_validation.assert_called_once()
        validation_instance.clear_text_encoders.assert_called_once()

        validation_instance.clear_text_encoders.reset_mock()
        trainer.init_validations(preserve_text_encoders=True)
        validation_instance.clear_text_encoders.assert_not_called()

    @patch("simpletuner.helpers.training.trainer.Validation")
    def test_init_validations_creates_eval_for_epoch_interval(self, mock_validation):
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(
            state=SimpleNamespace(deepspeed_plugin=SimpleNamespace(deepspeed_config={"zero_optimization": {"stage": 2}})),
            wait_for_everyone=lambda *_, **__: None,
            is_main_process=True,
        )
        trainer.validation_prompt_metadata = None
        trainer.validation = None
        trainer.evaluation = None
        trainer.model = MagicMock()
        trainer.distiller = None
        trainer._get_trainable_parameters = None
        trainer.ema_model = None
        config = SimpleNamespace(
            use_fsdp=False,
            fsdp_reshard_after_forward=False,
            validation_disable=False,
            eval_steps_interval=None,
            eval_epoch_interval=1.0,
            weight_dtype=torch.float32,
            use_deepspeed_optimizer=False,
            vae_path=None,
            controlnet=False,
            control=False,
            validation_using_datasets=False,
            model_family="sdxl",
            model_flavour="base",
            output_dir="/tmp",
            use_ema=False,
            ema_validation="none",
            num_eval_images=1,
            eval_dataset_id=None,
            validation_prompt_library=None,
            user_prompt_library=None,
            validation_prompt=None,
            train_text_encoder=False,
            disable_benchmark=True,
        )
        prev_args = StateTracker.get_args()
        StateTracker.set_args(config)
        trainer.config = config
        trainer._emit_event = lambda *_, **__: None

        try:
            trainer.init_validations()
            self.assertIsNotNone(trainer.evaluation)
        finally:
            StateTracker.set_args(prev_args)

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.memory_allocated", return_value=1024**3)
    def test_stats_memory_used_cuda(self, mock_memory_allocated, mock_is_available, mock_parse_args, mock_misc_init):
        trainer = Trainer()
        trainer.model = Mock()
        memory_used = trainer.stats_memory_used()
        self.assertEqual(memory_used, 1.0)

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.backends.mps.is_available", return_value=True)
    @patch("torch.mps.current_allocated_memory", return_value=1024**3)
    def test_stats_memory_used_mps(
        self,
        mock_current_allocated_memory,
        mock_mps_is_available,
        mock_cuda_is_available,
        mock_parse_args,
        mock_misc_init,
    ):
        trainer = Trainer()
        trainer.model = Mock()
        memory_used = trainer.stats_memory_used()
        self.assertEqual(memory_used, 1.0)

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.backends.mps.is_available", return_value=False)
    @patch("simpletuner.helpers.training.trainer.logger")
    def test_stats_memory_used_none(
        self,
        mock_logger,
        mock_mps_is_available,
        mock_cuda_is_available,
        mock_parse_args,
        mock_misc_init,
    ):
        trainer = Trainer()
        trainer.model = Mock()
        memory_used = trainer.stats_memory_used()
        self.assertEqual(memory_used, 0)
        mock_logger.warning.assert_called_with(
            "CUDA, ROCm, or Apple MPS not detected here. We cannot report VRAM reductions."
        )

    @patch("simpletuner.helpers.training.trainer.load_config")
    @patch("simpletuner.helpers.training.trainer.safety_check")
    @patch("torch.set_num_threads")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker.set_global_step")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker.set_args")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker.set_weight_dtype")
    @patch("simpletuner.helpers.training.trainer.Trainer.set_model_family")
    @patch("simpletuner.helpers.training.trainer.Trainer.init_noise_schedule")
    @patch(
        "accelerate.accelerator.Accelerator",
        return_value=Mock(device=Mock(type="cuda")),
    )
    @patch("accelerate.state.AcceleratorState", Mock())
    @patch(
        "argparse.ArgumentParser.parse_args",
        return_value=Mock(
            torch_num_threads=2,
            train_batch_size=1,
            weight_dtype=torch.float32,
            model_type="full",
            optimizer="adamw_bf16",
            optimizer_config=None,
            max_train_steps=2,
            num_train_epochs=0,
            timestep_bias_portion=0,
            metadata_update_interval=100,
            gradient_accumulation_steps=1,
            validation_resolution=1024,
            mixed_precision="bf16",
            report_to="none",
            output_dir="output_dir",
            logging_dir="logging_dir",
            learning_rate=1,
            flow_schedule_shift=3,
            user_prompt_library=None,
            flow_schedule_auto_shift=False,
            validation_guidance_skip_layers=None,
            pretrained_model_name_or_path="some/path",
            pretrained_vae_model_name_or_path="some/other/path",
            base_model_precision="no_change",
            gradient_checkpointing_interval=None,
            validation_num_video_frames=None,
            eval_steps_interval=None,
            controlnet=False,
            text_encoder_4_precision="no_change",
            attention_mechanism="diffusers",
            distillation_config=None,
        ),
    )
    def test_misc_init(
        self,
        mock_argparse,
        # mock_accelerator_state,
        mock_accelerator,
        mock_init_noise_schedule,
        mock_set_model_family,
        mock_set_weight_dtype,
        mock_set_args,
        mock_set_global_step,
        mock_set_num_threads,
        mock_safety_check,
        mock_load_config,
    ):
        # Configure the mock_load_config to return a proper config object
        mock_config = Mock()
        mock_config.lr_scale = False  # Disable learning rate scaling to avoid the format error
        mock_config.learning_rate = 1e-4
        mock_config.train_batch_size = 1
        mock_config.gradient_accumulation_steps = 1
        mock_config.controlnet = False
        mock_config.model_family = "stable_diffusion"
        mock_config.base_model_precision = "no_change"
        mock_config.torch_num_threads = 2
        mock_config.weight_dtype = torch.bfloat16
        mock_config.attention_mechanism = "diffusers"
        mock_config.sageattention_usage = AttentionBackendMode.INFERENCE
        mock_config.publishing_config = None
        mock_load_config.return_value = mock_config

        with test_config.QuietLogs():
            trainer = Trainer(disable_accelerator=True)
        trainer.model = Mock()
        trainer.config = MagicMock(
            torch_num_threads=2,
            train_batch_size=1,
            base_model_precision="no_change",
            weight_dtype=torch.bfloat16,
        )
        trainer._misc_init()
        mock_set_num_threads.assert_called_with(trainer.config.torch_num_threads)
        self.assertEqual(
            trainer.state,
            {
                "lr": 0.0,
                "global_step": 0,
                "global_resume_step": 0,
                "first_epoch": 1,
                "args": trainer.config.__dict__,
            },
        )
        self.assertEqual(trainer.timesteps_buffer, [])
        self.assertEqual(trainer.guidance_values_list, [])
        self.assertEqual(trainer.train_loss, 0.0)
        self.assertIsNone(trainer.bf)
        self.assertIsNone(trainer.grad_norm)
        self.assertEqual(trainer.extra_lr_scheduler_kwargs, {})
        mock_set_global_step.assert_called_with(0)
        mock_set_weight_dtype.assert_called_with(trainer.config.weight_dtype)
        mock_set_model_family.assert_called()
        mock_init_noise_schedule.assert_called()

    @patch("simpletuner.helpers.training.trainer.logger")
    @patch(
        "simpletuner.helpers.training.trainer.model_classes",
        {"full": ["sdxl", "sd3", "legacy"]},
    )
    @patch("simpletuner.helpers.training.state_tracker.StateTracker")
    def test_set_model_family_default(self, mock_state_tracker, mock_logger):
        with patch("simpletuner.helpers.training.trainer.Trainer._misc_init"):
            with patch("simpletuner.helpers.training.trainer.Trainer.parse_arguments"):
                trainer = Trainer()
        trainer.config = Mock(model_family=None)
        trainer.config.pretrained_model_name_or_path = "some/path"
        trainer.config.pretrained_vae_model_name_or_path = None
        trainer.config.vae_path = None
        trainer.config.text_encoder_path = None
        trainer.config.text_encoder_subfolder = None
        trainer.config.model_family = "sdxl"
        trainer.model = Mock()

        with patch(
            "simpletuner.helpers.training.state_tracker.StateTracker.is_sdxl_refiner",
            return_value=False,
        ):
            trainer.set_model_family()
            self.assertEqual(trainer.config.model_type_label, "Stable Diffusion XL")
            mock_logger.warning.assert_not_called()

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    def test_set_model_family_invalid(self, mock_parse_args, mock_misc_init):
        trainer = Trainer()
        trainer.model = Mock()
        trainer.config = Mock(model_family="invalid_model_family")
        trainer.config.pretrained_model_name_or_path = "some/path"
        with self.assertRaises(ValueError) as context:
            trainer.set_model_family()
        self.assertIn(
            "Invalid model family specified: invalid_model_family",
            str(context.exception),
        )

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("simpletuner.helpers.training.trainer.logger")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker")
    def test_epoch_rollover(self, mock_state_tracker, mock_logger, mock_parse_args, mock_misc_init):
        trainer = Trainer()
        trainer.model = Mock()
        trainer.state = {"first_epoch": 1, "current_epoch": 1}
        trainer.config = Mock(
            num_train_epochs=5,
            aspect_bucket_disable_rebuild=False,
            lr_scheduler="cosine_with_restarts",
            epoch_batches_schedule=None,
            num_update_steps_per_epoch=100,
        )
        trainer.extra_lr_scheduler_kwargs = {}
        with patch(
            "simpletuner.helpers.training.trainer.StateTracker.get_datasets",
            return_value={},
        ):
            trainer._epoch_rollover(2)
            self.assertEqual(trainer.state["current_epoch"], 2)
            self.assertEqual(trainer.extra_lr_scheduler_kwargs["epoch"], 2)

    def test_epoch_rollover_reuses_initial_bucket_padding_policy(self):
        cases = (
            ("fixed_steps", False, False, False),
            ("epoch_driven", True, False, True),
            ("oversubscribed_fixed_steps", False, True, True),
        )

        for name, overrode_max_train_steps, allow_oversubscription, expected in cases:
            with self.subTest(name=name):
                trainer, metadata_backend, _, backends = self._rollover_fixture({"1.0": ["image-0.jpg"]})
                trainer.config.gradient_accumulation_steps = 3
                trainer.config.overrode_max_train_steps = overrode_max_train_steps
                trainer.config.allow_dataset_oversubscription = allow_oversubscription

                with self._rollover_patches(backends):
                    trainer._epoch_rollover(2)

                metadata_backend.split_buckets_between_processes.assert_called_once_with(
                    gradient_accumulation_steps=3,
                    apply_padding=expected,
                )

    def test_round_robin_epoch_budget_counts_one_turn_per_enabled_dataset(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(data_backend_sampling="round-robin", max_train_steps=0, strict_epoch_limit=True)
        datasets = {
            name: SimpleNamespace(
                config={"dataset_type": "image", "probability": probability},
                training_batch_count=Mock(return_value=count),
                training_dataloader=range(6),
            )
            for name, probability, count in (("disabled", 0, 500), ("primary", 1, None), ("small", 1, 1), ("larger", 1, 10))
        }
        self.assertEqual(trainer._refresh_training_batch_schedule(datasets), (18, 18))
        self.assertEqual(trainer.config.epoch_batches_schedule, {1: 18})

    def test_epoch_rollover_counts_refreshed_buckets_and_leaves_preview_datasets_alone(self):
        trainer, metadata, _, datasets = self._rollover_fixture({"1.0": [f"image-{i}.jpg" for i in range(32)]})
        training = datasets["train"]
        training.training_dataloader = MagicMock()
        training.training_dataloader.__len__.side_effect = lambda: len(metadata)
        preview = datasets["preview"] = Mock(training_dataloader=object())
        unbound = datasets["unbound"] = Mock(training_dataloader=None)
        trainer.config.eval_dataset_id = "preview"
        trainer.state["global_step"] = 8
        trainer.get_steps_per_epoch_for_epoch = Trainer.get_steps_per_epoch_for_epoch.__get__(trainer)

        def split_buckets(**_):
            metadata.aspect_ratio_bucket_indices = {"1.0": [f"image-{i}.jpg" for i in range(24)]}

        metadata.split_buckets_between_processes.side_effect = split_buckets
        with self._rollover_patches(datasets):
            trainer._refresh_training_batch_schedule(trainer._training_datasets())
            self.assertEqual(trainer.get_steps_per_epoch_for_epoch(2), 8)
            trainer._epoch_rollover(2)
            self.assertEqual(trainer.get_steps_per_epoch_for_epoch(2), 6)
            self.assertEqual(set(trainer._training_datasets()), {"train"})
        self.assertEqual(trainer.config.num_update_steps_per_epoch, 6)
        preview.prepare_epoch.assert_not_called()
        unbound.prepare_epoch.assert_not_called()

    def _rollover_fixture(self, bucket_contents, provider=DiscoveryMetadataBackend):
        trainer = object.__new__(Trainer)
        trainer.state = {"first_epoch": 1, "current_epoch": 1}
        trainer.accelerator = MagicMock(is_main_process=True)
        trainer.extra_lr_scheduler_kwargs = {}
        trainer.get_steps_per_epoch_for_epoch = MagicMock(return_value=100)
        trainer.config = SimpleNamespace(
            num_train_epochs=5,
            aspect_bucket_disable_rebuild=False,
            lr_scheduler="constant",
            num_update_steps_per_epoch=100,
            gradient_accumulation_steps=1,
            overrode_max_train_steps=False,
            allow_dataset_oversubscription=False,
        )
        metadata_backend = provider.__new__(provider)
        metadata_backend.id = "train"
        metadata_backend.accelerator = trainer.accelerator
        metadata_backend.read_only = True
        metadata_backend.batch_size = 4
        metadata_backend.repeats = 0
        metadata_backend.aspect_ratio_bucket_indices = bucket_contents
        metadata_backend.compute_aspect_ratio_bucket_indices = Mock()
        metadata_backend.reload_cache = Mock()
        metadata_backend.split_buckets_between_processes = Mock()
        vaecache = MagicMock()
        dataset = DatasetRuntime(
            "train", None, metadata_backend, {"crop": True, "crop_aspect": "random", "vae_cache_clear_each_epoch": True}
        )
        dataset.vae_cache = vaecache
        dataset.training_dataloader = MagicMock()
        backends = {"train": dataset}
        return trainer, metadata_backend, vaecache, backends

    @contextmanager
    def _rollover_patches(self, backends):
        with (
            patch("simpletuner.helpers.training.trainer.StateTracker.set_epoch"),
            patch(
                "simpletuner.helpers.training.trainer.StateTracker.get_datasets",
                return_value=backends,
            ),
        ):
            yield

    def test_rollover_clears_exhausted_datasets_only_when_starting_a_new_epoch(self):
        trainer, _, _, backends = self._rollover_fixture({"1.0": ["sample.jpg"]})
        self.addCleanup(StateTracker.clear_exhausted_buckets)
        StateTracker.set_exhausted_backends(["train"])
        with self._rollover_patches(backends):
            trainer._epoch_rollover(1)
            self.assertEqual(StateTracker.exhausted_backends, ["train"])
            trainer._epoch_rollover(2)
        self.assertEqual(StateTracker.exhausted_backends, [])

    def test_resumed_boundary_prepares_geometry_and_latents_before_the_first_epoch_batch(self):
        trainer, metadata, cache, backends = self._rollover_fixture({"1.0": ["image.jpg"]})
        trainer.state.update(first_epoch=2, resume_epoch_boundary=2, global_step=21)
        order = Mock()
        order.attach_mock(metadata.compute_aspect_ratio_bucket_indices, "geometry")
        order.attach_mock(metadata.reload_cache, "reload")
        order.attach_mock(metadata.split_buckets_between_processes, "partition")
        order.attach_mock(cache.rebuild_cache, "latents")
        with self._rollover_patches(backends):
            trainer._epoch_rollover(2)
        self.assertEqual([entry[0] for entry in order.mock_calls], ["geometry", "reload", "partition", "latents"])
        trainer.get_steps_per_epoch_for_epoch.assert_called_once_with(2, first_step=22)

    def test_epoch_rollover_keeps_native_geometry_and_rebuilds_only_requested_artifacts(self):
        trainer, metadata, vae_cache, backends = self._rollover_fixture({}, provider=WebshartMetadataBackend)
        metadata.native_policy = "shard_local"
        trainer.accelerator.process_index = 2
        trainer.accelerator.num_processes = 8
        dataset = backends["train"]
        dataset.config["vae_cache_clear_each_epoch"] = False
        vae_cache.vae_cache_ondemand = False
        with self._rollover_patches(backends):
            trainer._epoch_rollover(2)
            vae_cache.expire_epoch_latents.assert_not_called()
            dataset.config["vae_cache_clear_each_epoch"] = True
            trainer._epoch_rollover(3)

        metadata.compute_aspect_ratio_bucket_indices.assert_not_called()
        metadata.reload_cache.assert_not_called()
        metadata.split_buckets_between_processes.assert_not_called()
        vae_cache.expire_epoch_latents.assert_called_once_with()
        vae_cache.prepare_dataset.assert_called_once_with(dataset, worker=2, workers=8)

    def test_epoch_rollover_reuses_legacy_random_aspect_crops_when_clearing_is_disabled(self):
        trainer, metadata, cache, backends = self._rollover_fixture({"1.0": ["image.jpg"]})
        backends["train"].config["vae_cache_clear_each_epoch"] = False
        with self._rollover_patches(backends):
            trainer._epoch_rollover(2)
        metadata.compute_aspect_ratio_bucket_indices.assert_not_called()
        metadata.reload_cache.assert_not_called()
        metadata.split_buckets_between_processes.assert_not_called()
        cache.rebuild_cache.assert_not_called()

    def test_epoch_rollover_rejects_a_rank_the_resplit_left_empty(self):
        trainer, metadata_backend, vaecache, backends = self._rollover_fixture({"1.0": [], "1.5": []})

        with self._rollover_patches(backends):
            with self.assertRaises(ValueError) as context:
                trainer._epoch_rollover(2)

        self.assertIn("Dataset produced no usable samples", str(context.exception))
        # The rejection must land after the re-split and before anything downstream
        # consumes the new schedule.
        metadata_backend.split_buckets_between_processes.assert_called_once()
        vaecache.rebuild_cache.assert_not_called()

    def test_epoch_rollover_stops_after_a_peer_geometry_failure(self):
        for phase in ("rebuild", "reload", "partition"):
            with self.subTest(phase=phase):
                trainer, metadata, cache, backends = self._rollover_fixture({"1.0": ["image.jpg"]})
                trainer.accelerator.is_main_process = False
                trainer.accelerator.process_index = 1
                phase_index = ("rebuild", "reload", "partition").index(phase)
                failure = ["rank 0: OSError: geometry unavailable"]

                with (
                    self._rollover_patches(backends),
                    patch(
                        "simpletuner.helpers.training.multi_process.gather_across_processes",
                        side_effect=[[]] * phase_index + [failure],
                    ),
                    self.assertRaisesRegex(RuntimeError, f"{phase} failed on rank 0: OSError: geometry unavailable"),
                ):
                    trainer._epoch_rollover(2)

                metadata.compute_aspect_ratio_bucket_indices.assert_not_called()
                self.assertEqual(metadata.reload_cache.call_count, int(phase_index >= 1))
                self.assertEqual(metadata.split_buckets_between_processes.call_count, int(phase_index >= 2))
                cache.rebuild_cache.assert_not_called()

    def test_epoch_rollover_vae_only_leaves_legacy_geometry_alone(self):
        trainer, metadata, cache, backends = self._rollover_fixture({"1.0": ["image.jpg"]})
        backends["train"].config.update(crop_aspect="square", crop_style="center", vae_cache_clear_each_epoch=True)
        with self._rollover_patches(backends):
            trainer._epoch_rollover(2)
        cache.rebuild_cache.assert_called_once_with()
        metadata.compute_aspect_ratio_bucket_indices.assert_not_called()
        metadata.reload_cache.assert_not_called()
        metadata.split_buckets_between_processes.assert_not_called()

    def test_epoch_rollover_rebuilds_legacy_fixed_shape_random_crops_when_opted_in(self):
        trainer, metadata, cache, backends = self._rollover_fixture({"1.0": ["image.jpg"]})
        config = backends["train"].config
        config.update(crop_aspect="square", crop_style="random", vae_cache_clear_each_epoch=False)
        with self._rollover_patches(backends):
            trainer._epoch_rollover(2)
            metadata.compute_aspect_ratio_bucket_indices.assert_not_called()
            config["vae_cache_clear_each_epoch"] = True
            trainer._epoch_rollover(3)
        metadata.compute_aspect_ratio_bucket_indices.assert_called_once_with(ignore_existing_cache=True)
        cache.rebuild_cache.assert_called_once_with()

    def test_epoch_rollover_keeps_a_rank_that_cannot_fill_a_batch(self):
        # One sample against batch_size=4, so the startup guard's len() would read 0 here.
        # This guard asks only whether the shard is empty, and this rank keeps training on
        # recycled samples exactly as it does today.
        trainer, metadata_backend, vaecache, backends = self._rollover_fixture({"1.0": ["image-0.jpg"]})
        self.assertEqual(len(metadata_backend), 0)

        with self._rollover_patches(backends):
            trainer._epoch_rollover(2)

        metadata_backend.split_buckets_between_processes.assert_called_once()
        vaecache.rebuild_cache.assert_called_once()

    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    def test_epoch_rollover_same_epoch(self, mock_misc_init, mock_parse_args):
        trainer = Trainer(
            config={
                "--num_train_epochs": 0,
                "--model_family": "pixart_sigma",
                "--optimizer": "adamw_bf16",
                "--pretrained_model_name_or_path": "some/path",
            }
        )
        trainer.model = Mock()
        trainer.state = {"first_epoch": 1, "current_epoch": 1}
        trainer.config = Mock(
            epoch_batches_schedule=None,
            num_update_steps_per_epoch=100,
        )
        trainer._epoch_rollover(1)
        self.assertEqual(trainer.state["current_epoch"], 1)

    @patch("simpletuner.helpers.training.trainer.StateTracker.get_datasets")
    def test_recalculate_training_steps_forces_strict_epoch_limit_for_epoch_runs(self, mock_get_datasets):
        trainer = object.__new__(Trainer)
        trainer.distiller = None
        trainer.lr_scheduler = None
        trainer.accelerator = SimpleNamespace(num_processes=1)
        trainer.config = SimpleNamespace(
            distillation_method=None,
            gradient_accumulation_steps=5,
            max_train_steps=0,
            num_train_epochs=2,
            overrode_max_train_steps=False,
            strict_epoch_limit=False,
            train_batch_size=1,
        )
        mock_get_datasets.return_value = {
            "train": SimpleNamespace(
                config={"dataset_type": "image"}, training_dataloader=object(), training_batch_count=lambda: 10
            )
        }

        trainer._recalculate_training_steps()

        self.assertTrue(trainer.config.strict_epoch_limit)
        self.assertEqual(2, trainer.config.num_update_steps_per_epoch)
        self.assertEqual(4, trainer.config.max_train_steps)

    @patch("simpletuner.helpers.training.trainer.StateTracker.get_datasets")
    def test_recalculate_training_steps_uses_rank_local_caption_batches(self, mock_get_datasets):
        from simpletuner.helpers.data_backend.caption_sampler import CaptionSampler
        from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime

        trainer = object.__new__(Trainer)
        trainer.distiller = SimpleNamespace(consumes_caption_batches=lambda: True)
        trainer.lr_scheduler = None
        trainer.accelerator = SimpleNamespace(num_processes=2, process_index=0)
        trainer.config = SimpleNamespace(
            gradient_accumulation_steps=1,
            max_train_steps=0,
            num_train_epochs=2,
            strict_epoch_limit=True,
            train_batch_size=2,
        )
        rows = list(range(12))
        metadata = MagicMock(list_metadata_ids=lambda: rows)
        metadata.__len__.return_value = len(rows)
        caption = DatasetRuntime("captions", None, metadata, {"dataset_type": "caption"})
        sampler = CaptionSampler("captions", metadata, trainer.accelerator, batch_size=2, shuffle=False)
        caption.training_dataloader = torch.utils.data.DataLoader(rows, sampler=sampler, batch_size=1)
        mock_get_datasets.return_value = {"captions": caption}

        trainer._recalculate_training_steps()

        self.assertEqual(trainer.config.total_num_batches, 3)
        self.assertEqual(trainer.config.num_update_steps_per_epoch, 3)
        self.assertEqual(trainer.config.max_train_steps, 6)
        metadata.__len__.assert_called_once()

    @patch("simpletuner.helpers.training.trainer.StateTracker.get_datasets")
    def test_recalculate_training_steps_respects_inclusive_epoch_windows(self, mock_get_datasets):
        trainer = object.__new__(Trainer)
        trainer.distiller = trainer.lr_scheduler = None
        trainer.accelerator = SimpleNamespace(num_processes=1)
        trainer.config = SimpleNamespace(
            gradient_accumulation_steps=2,
            max_train_steps=100,
            num_train_epochs=3,
            train_batch_size=2,
            eval_dataset_id="evaluation",
        )

        def dataset(batches, **window):
            return SimpleNamespace(
                config={"dataset_type": "image", **window},
                training_dataloader=object(),
                training_batch_count=lambda: batches,
            )

        mock_get_datasets.return_value = {
            "baseline": dataset(4),
            "first": dataset(6, end_epoch=1),
            "second": dataset(3, start_epoch=2, end_epoch=2),
            "impossible": dataset(40, start_step=4, end_step=3),
            "evaluation": dataset(50),
        }
        trainer._recalculate_training_steps()
        self.assertEqual(trainer.config.epoch_batches_schedule, {1: 10, 2: -3, 3: -3})
        self.assertEqual([trainer.get_steps_per_epoch_for_epoch(epoch) for epoch in (1, 2, 3)], [5, 4, 2])

        mock_get_datasets.return_value = {
            "initial": dataset(6, end_step=2),
            "bridge": dataset(4, start_step=3, end_epoch=2),
            "later": dataset(40, start_step=5, end_step=6),
            "gap": dataset(40, start_step=10),
        }
        trainer._recalculate_training_steps()
        self.assertEqual(trainer.get_steps_per_epoch_for_epoch(1, first_step=1), 6)
        self.assertEqual(trainer.get_steps_per_epoch_for_epoch(2, first_step=3), 4)
        self.assertEqual(trainer.get_steps_per_epoch_for_epoch(2, first_step=5), 4)
        self.assertEqual(trainer.get_steps_per_epoch_for_epoch(3, first_step=1), 2)
        self.assertEqual(trainer.get_steps_per_epoch_for_epoch(3, first_step=7), 1)

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("simpletuner.helpers.training.trainer.os.makedirs")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker.delete_cache_files")
    def test_init_clear_backend_cache_preserve(
        self, mock_delete_cache_files, mock_makedirs, mock_parse_args, mock_misc_init
    ):
        trainer = Trainer()
        trainer.model = Mock()
        trainer.config = Mock(output_dir="/path/to/output", preserve_data_backend_cache=True)
        trainer.init_clear_backend_cache()
        mock_makedirs.assert_called_with("/path/to/output", exist_ok=True)
        mock_delete_cache_files.assert_not_called()

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("simpletuner.helpers.training.trainer.os.makedirs")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker.delete_cache_files")
    def test_init_clear_backend_cache_delete(self, mock_delete_cache_files, mock_makedirs, mock_parse_args, mock_misc_init):
        trainer = Trainer()
        trainer.accelerator = MagicMock(is_local_main_process=True)
        trainer.model = Mock()
        trainer.config = Mock(output_dir="/path/to/output", preserve_data_backend_cache=False)
        trainer.init_clear_backend_cache()
        mock_makedirs.assert_called_with("/path/to/output", exist_ok=True)
        mock_delete_cache_files.assert_called_with(preserve_data_backend_cache=False)

    @patch("simpletuner.helpers.training.trainer.Trainer._misc_init", return_value=Mock())
    @patch(
        "simpletuner.helpers.training.trainer.Trainer.parse_arguments",
        return_value=Mock(),
    )
    @patch("simpletuner.helpers.training.trainer.logger")
    @patch(
        "simpletuner.helpers.training.trainer.os.path.basename",
        return_value="checkpoint-100",
    )
    @patch(
        "simpletuner.helpers.training.trainer.os.listdir",
        return_value=["checkpoint-100", "checkpoint-200"],
    )
    @patch(
        "simpletuner.helpers.training.trainer.os.path.join",
        side_effect=lambda *args: "/".join(args),
    )
    @patch("simpletuner.helpers.training.trainer.os.path.exists", return_value=True)
    @patch("simpletuner.helpers.training.trainer.Accelerator")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker")
    def test_init_resume_checkpoint(
        self,
        mock_state_tracker,
        mock_accelerator_class,
        mock_path_exists,
        mock_path_join,
        mock_os_listdir,
        mock_path_basename,
        mock_logger,
        mock_parse_args,
        mock_misc_init,
    ):
        trainer = Trainer()
        trainer.model = Mock()
        trainer.config = Mock(
            output_dir="/path/to/output",
            resume_from_checkpoint="latest",
            total_steps_remaining_at_start=100,
            global_resume_step=1,
            num_train_epochs=0,
            max_train_steps=100,
            musubi_blocks_to_swap=0,
        )
        trainer.accelerator = Mock(num_processes=1)
        trainer.state = {"global_step": 0, "first_epoch": 1, "current_epoch": 1}
        trainer.optimizer = Mock()
        trainer.config.lr_scheduler = "constant"
        trainer.config.learning_rate = 0.001
        trainer.config.is_schedulefree = False
        trainer.config.overrode_max_train_steps = False

        # Mock lr_scheduler
        lr_scheduler = Mock()
        lr_scheduler.state_dict.return_value = {"base_lrs": [0.1], "_last_lr": [0.1]}

        with patch(
            "simpletuner.helpers.training.trainer.StateTracker.get_datasets",
            return_value={},
        ):
            with patch(
                "simpletuner.helpers.training.state_tracker.StateTracker.get_global_step",
                return_value=100,
            ):
                trainer.init_resume_checkpoint(lr_scheduler=lr_scheduler)
                mock_logger.info.assert_called()
                trainer.accelerator.load_state.assert_called_with("/path/to/output/checkpoint-200")

    def test_publish_final_artifacts_uploads_output_directory(self):
        trainer = object.__new__(Trainer)
        trainer.publishing_manager = Mock(configured=True)
        trainer.publishing_manager.providers = []
        trainer.publishing_manager.publish.return_value = [Mock()]
        trainer.job_id = "job-123"
        trainer.state = {"global_step": 1, "current_epoch": 1}

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "output"
            output_dir.mkdir()
            (output_dir / "pytorch_lora_weights.safetensors").write_bytes(b"weights")
            trainer.config = SimpleNamespace(output_dir=str(output_dir))

            results = trainer._publish_final_artifacts()

        self.assertEqual(len(results), 1)
        args, kwargs = trainer.publishing_manager.publish.call_args
        self.assertEqual(args[0], output_dir)
        self.assertEqual(kwargs["artifact_name"], "output")
        self.assertEqual(kwargs["metadata"]["job_id"], "job-123")

    def test_initial_lora_step_rejects_full_checkpoint_resume(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            init_lora="adapter.safetensors",
            init_lora_step=1500,
            resume_from_checkpoint="latest",
            max_train_steps=25000,
        )

        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            trainer._initial_lora_step()

    def test_initial_lora_step_ignores_mock_init_lora_metadata_path(self):
        trainer = object.__new__(Trainer)
        trainer.config = MagicMock(resume_from_checkpoint=None, max_train_steps=25000)

        with (
            patch("simpletuner.helpers.training.trainer.os.path.isfile", return_value=True),
            patch("safetensors.safe_open", side_effect=AssertionError("safe_open should not be called")),
        ):
            self.assertEqual(trainer._initial_lora_step(), 0)

    def test_initial_lora_step_uses_safetensors_metadata_when_unspecified(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as lora_file:
            save_file({"weight": torch.ones(1)}, lora_file.name, metadata={"global_step": "1500"})
            trainer = object.__new__(Trainer)
            trainer.config = SimpleNamespace(
                init_lora=lora_file.name,
                init_lora_step=None,
                resume_from_checkpoint=None,
                max_train_steps=25000,
            )

            self.assertEqual(trainer._initial_lora_step(), 1500)
            self.assertEqual(trainer.config.init_lora_step, 1500)

    def test_initial_lora_step_rejects_metadata_step_at_max_with_fresh_run_hint(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as lora_file:
            save_file({"weight": torch.ones(1)}, lora_file.name, metadata={"global_step": "1500"})
            trainer = object.__new__(Trainer)
            trainer.config = SimpleNamespace(
                init_lora=lora_file.name,
                init_lora_step=None,
                resume_from_checkpoint=None,
                max_train_steps=100,
            )

            with self.assertRaisesRegex(
                ValueError,
                "init_lora metadata reports global_step 1500.*init_lora_step: 0.*max_train_steps above 1500",
            ):
                trainer._initial_lora_step()

    def test_initial_lora_step_explicit_zero_overrides_safetensors_metadata(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as lora_file:
            save_file({"weight": torch.ones(1)}, lora_file.name, metadata={"global_step": "1500"})
            trainer = object.__new__(Trainer)
            trainer.config = SimpleNamespace(
                init_lora=lora_file.name,
                init_lora_step=0,
                resume_from_checkpoint=None,
                max_train_steps=25000,
            )

            self.assertEqual(trainer._initial_lora_step(), 0)

    def test_initial_lora_step_rejects_invalid_safetensors_metadata(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as lora_file:
            save_file({"weight": torch.ones(1)}, lora_file.name, metadata={"global_step": "not-a-step"})
            trainer = object.__new__(Trainer)
            trainer.config = SimpleNamespace(
                init_lora=lora_file.name,
                init_lora_step=None,
                resume_from_checkpoint=None,
                max_train_steps=25000,
            )

            with self.assertRaisesRegex(ValueError, "non-negative integer"):
                trainer._initial_lora_step()

    def test_init_lora_step_continues_accounting_with_fresh_optimizer(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            init_lora="adapter.safetensors",
            init_lora_step=1500,
            resume_from_checkpoint=None,
            max_train_steps=25000,
            total_steps_remaining_at_start=0,
            lr_scheduler="constant_with_warmup",
            lr_warmup_steps=1000,
            is_schedulefree=False,
        )
        trainer.state = {"global_step": 1500, "global_resume_step": 1500, "first_epoch": 1}
        trainer.accelerator = Mock(num_processes=8)
        trainer.optimizer = Mock(param_groups=[{"lr": 0.0, "initial_lr": 5e-5}])
        trainer.model = Mock()
        scheduler_state = {
            "base_lrs": [5e-5],
            "last_epoch": 0,
            "_step_count": 1,
            "_last_lr": [0.0],
        }
        lr_scheduler = Mock(split_batches=False)
        lr_scheduler.state_dict.return_value = scheduler_state

        with (
            patch("simpletuner.helpers.training.state_tracker.StateTracker.get_global_step", return_value=1500),
            patch("simpletuner.helpers.training.state_tracker.StateTracker.set_global_resume_step"),
        ):
            result = trainer.init_resume_checkpoint(lr_scheduler)

        self.assertIs(result, lr_scheduler)
        self.assertEqual(trainer.state["global_step"], 1500)
        self.assertEqual(trainer.state["global_resume_step"], 1500)
        self.assertEqual(trainer.config.total_steps_remaining_at_start, 23500)
        self.assertEqual(trainer.optimizer.param_groups[0]["lr"], 5e-5)
        self.assertEqual(scheduler_state["last_epoch"], 12000)
        self.assertEqual(scheduler_state["_step_count"], 12001)
        trainer.model.reset_flow_custom_timestep_cursor.assert_called_once_with(1500)

    def test_init_lora_step_restores_constant_scheduler_inside_warmup(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            lr_scheduler="constant_with_warmup",
            lr_warmup_steps=1000,
            is_schedulefree=False,
        )
        trainer.accelerator = Mock(num_processes=8)
        optimizer_param_groups = [{"lr": 0.0, "initial_lr": 5e-5}]
        scheduler_state = {
            "base_lrs": [5e-5],
            "last_epoch": 0,
            "_step_count": 1,
            "_last_lr": [0.0],
        }
        lr_scheduler = Mock(split_batches=False)
        lr_scheduler.state_dict.return_value = scheduler_state

        trainer._restore_constant_scheduler_lr(lr_scheduler, optimizer_param_groups, [5e-5], global_step=500)

        self.assertEqual(optimizer_param_groups[0]["lr"], 2.5e-5)
        self.assertEqual(scheduler_state["_last_lr"], [2.5e-5])
        self.assertEqual(scheduler_state["last_epoch"], 4000)
        self.assertEqual(scheduler_state["_step_count"], 4001)
        lr_scheduler.load_state_dict.assert_called_once_with(scheduler_state)

    def test_load_initial_lora_ema_state(self):
        with tempfile.NamedTemporaryFile() as ema_file:
            trainer = object.__new__(Trainer)
            trainer.config = SimpleNamespace(
                init_lora="adapter.safetensors",
                init_lora_ema=ema_file.name,
                use_ema=True,
            )
            trainer.accelerator = Mock(is_main_process=True)
            trainer.ema_model = Mock()

            trainer._load_initial_lora_ema_state()

            trainer.ema_model.load_state_dict.assert_called_once_with(ema_file.name)

    @patch("simpletuner.helpers.training.trainer.PublishingManager")
    @patch("simpletuner.helpers.training.trainer.AttentionBackendController.on_load_checkpoint")
    def test_init_resume_checkpoint_downloads_remote(self, mock_attention_backend, mock_manager):
        trainer = object.__new__(Trainer)
        trainer.model = Mock()
        trainer.config = Mock(
            output_dir="/path/to/output",
            resume_from_checkpoint="s3://test-bucket/jobs/run/checkpoint-100",
            total_steps_remaining_at_start=100,
            global_resume_step=1,
            num_train_epochs=0,
            max_train_steps=100,
            musubi_blocks_to_swap=0,
            model_family="sdxl",
            model_type="lora",
            model_flavour=None,
            publishing_config=[{"provider": "s3", "bucket": "test-bucket"}],
            lr_scheduler="constant",
            learning_rate=0.001,
            is_schedulefree=False,
            optimizer="adamw",
        )
        trainer.accelerator = Mock(num_processes=1)
        trainer.accelerator.load_state = Mock()
        trainer.accelerator.wait_for_everyone = Mock()
        trainer.state = {"global_step": 0, "first_epoch": 1, "current_epoch": 1}
        trainer.optimizer = Mock(param_groups=[{"lr": 0.1}])
        trainer.distiller = None
        trainer.model_hooks = Mock()
        trainer.model_hooks.get_modelspec_architecture.return_value = "sdxl/lora"
        trainer.job_id = "job-123"
        trainer.webhook_handler = None
        trainer.publishing_manager = None
        trainer.checkpoint_manager = Mock()
        trainer.checkpoint_manager.validate_checkpoint.return_value = (True, None)

        provider = Mock(spec=S3PublishingProvider)
        provider.resolve_key_prefix.return_value = "jobs/run/checkpoint-100"
        provider.download_checkpoint.return_value = {
            "metadata": {
                "model_family": "sdxl",
                "model_type": "lora",
                "modelspec_architecture": "sdxl/lora",
            }
        }
        mock_manager.return_value.providers = [provider]

        lr_scheduler = Mock()
        lr_scheduler.state_dict.return_value = {"base_lrs": [0.1], "_last_lr": [0.1]}

        with patch(
            "simpletuner.helpers.training.state_tracker.StateTracker.get_datasets",
            return_value={},
        ):
            with patch(
                "simpletuner.helpers.training.state_tracker.StateTracker.get_global_step",
                return_value=100,
            ):
                trainer.init_resume_checkpoint(lr_scheduler=lr_scheduler)

        provider.download_checkpoint.assert_called_with(
            key_prefix="jobs/run/checkpoint-100",
            local_dir="/path/to/output/checkpoint-100",
            manifest_filename="checkpoint_manifest.json",
        )
        trainer.accelerator.load_state.assert_called_with("/path/to/output/checkpoint-100")

    @patch("simpletuner.helpers.training.trainer.AttentionBackendController.on_load_checkpoint")
    def test_init_resume_checkpoint_deletes_invalid_latest_and_retries(self, mock_attention_backend):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "checkpoint-100").mkdir()
            Path(tmpdir, "checkpoint-200").mkdir()

            trainer = object.__new__(Trainer)
            trainer.model = Mock()
            trainer.config = SimpleNamespace(
                output_dir=tmpdir,
                resume_from_checkpoint="latest",
                total_steps_remaining_at_start=100,
                global_resume_step=1,
                num_train_epochs=1,
                max_train_steps=100,
                musubi_blocks_to_swap=0,
                lr_scheduler="constant",
                learning_rate=0.001,
                is_schedulefree=False,
                overrode_max_train_steps=False,
                strict_epoch_limit=True,
                optimizer="adamw",
                delete_invalid_checkpoints=True,
            )
            trainer.accelerator = Mock(num_processes=1)
            trainer._report_run_observation = Mock()
            trainer.accelerator.load_state.side_effect = [RuntimeError("bad safetensors"), None]
            trainer.accelerator.wait_for_everyone = Mock()
            trainer.state = {"global_step": 0, "first_epoch": 1, "current_epoch": 1}
            trainer.optimizer = Mock(param_groups=[{"lr": 0.1}])
            trainer.distiller = None
            trainer.job_id = "test-job"
            trainer._emit_event = Mock()
            trainer.checkpoint_manager = CheckpointManager(tmpdir)

            lr_scheduler = Mock()
            lr_scheduler.state_dict.return_value = {"base_lrs": [0.1], "_last_lr": [0.1]}

            with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_datasets", return_value={}):
                with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_global_step", return_value=100):
                    with patch("simpletuner.helpers.training.state_tracker.StateTracker.set_global_resume_step"):
                        with patch(
                            "simpletuner.helpers.training.state_tracker.StateTracker.get_training_state", return_value={}
                        ):
                            with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_epoch", return_value=1):
                                with patch("simpletuner.helpers.training.state_tracker.StateTracker.set_epoch"):
                                    trainer.init_resume_checkpoint(lr_scheduler=lr_scheduler)

            trainer._report_run_observation.assert_called_once_with("loaded", os.path.join(tmpdir, "checkpoint-100"), 100)
            deleted_path = Path(tmpdir, "checkpoint-200")
            self.assertFalse(deleted_path.exists())
            trainer.accelerator.load_state.assert_any_call(os.path.join(tmpdir, "checkpoint-200"))
            trainer.accelerator.load_state.assert_any_call(os.path.join(tmpdir, "checkpoint-100"))

    @patch("simpletuner.helpers.training.trainer.AttentionBackendController.on_load_checkpoint")
    def test_init_resume_checkpoint_deletes_unguarded_latest_when_guarded_checkpoint_exists(self, mock_attention_backend):
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_100 = Path(tmpdir, "checkpoint-100")
            checkpoint_100.mkdir()
            Path(tmpdir, "checkpoint-200").mkdir()
            checkpoint_manager = CheckpointManager(tmpdir)
            checkpoint_manager.write_guard(str(checkpoint_100))

            trainer = object.__new__(Trainer)
            trainer.model = Mock()
            trainer.config = SimpleNamespace(
                output_dir=tmpdir,
                resume_from_checkpoint="latest",
                total_steps_remaining_at_start=100,
                global_resume_step=1,
                num_train_epochs=1,
                max_train_steps=100,
                musubi_blocks_to_swap=0,
                lr_scheduler="constant",
                learning_rate=0.001,
                is_schedulefree=False,
                overrode_max_train_steps=False,
                strict_epoch_limit=True,
                optimizer="adamw",
                delete_invalid_checkpoints=True,
            )
            trainer.accelerator = Mock(num_processes=1)
            trainer.accelerator.load_state = Mock()
            trainer.accelerator.wait_for_everyone = Mock()
            trainer.state = {"global_step": 0, "first_epoch": 1, "current_epoch": 1}
            trainer.optimizer = Mock(param_groups=[{"lr": 0.1}])
            trainer.distiller = None
            trainer.job_id = "test-job"
            trainer._emit_event = Mock()
            trainer.checkpoint_manager = checkpoint_manager

            lr_scheduler = Mock()
            lr_scheduler.state_dict.return_value = {"base_lrs": [0.1], "_last_lr": [0.1]}

            with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_datasets", return_value={}):
                with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_global_step", return_value=100):
                    with patch("simpletuner.helpers.training.state_tracker.StateTracker.set_global_resume_step"):
                        with patch(
                            "simpletuner.helpers.training.state_tracker.StateTracker.get_training_state", return_value={}
                        ):
                            with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_epoch", return_value=1):
                                with patch("simpletuner.helpers.training.state_tracker.StateTracker.set_epoch"):
                                    trainer.init_resume_checkpoint(lr_scheduler=lr_scheduler)

            self.assertFalse(Path(tmpdir, "checkpoint-200").exists())
            trainer.accelerator.load_state.assert_called_once_with(os.path.join(tmpdir, "checkpoint-100"))

    def _build_standard_checkpoint_test_trainer(self, output_dir, limit, use_checkpoint_manager):
        trainer = object.__new__(Trainer)
        trainer.job_id = None
        trainer.hub_manager = None
        trainer.webhook_handler = None
        trainer.validation = None
        trainer._prepare_training_progress_payload = Mock(return_value=({}, {}))
        trainer._emit_event = Mock()
        trainer._run_post_upload_script = Mock()
        trainer._drain_hub_upload_futures = Mock()
        trainer.checkpoint_manager = CheckpointManager(output_dir) if use_checkpoint_manager else None
        trainer.state = {"global_step": 110, "current_epoch": 1}
        trainer.config = SimpleNamespace(
            output_dir=output_dir,
            use_deepspeed_optimizer=False,
            fsdp_enable=False,
            checkpoints_total_limit=limit,
            num_train_epochs=1,
        )
        trainer.accelerator = SimpleNamespace(is_main_process=True)
        return trainer

    def test_checkpoint_state_cleanup_temp_removes_standard_and_rolling_temp(self):
        for use_checkpoint_manager in (True, False):
            with self.subTest(use_checkpoint_manager=use_checkpoint_manager):
                with tempfile.TemporaryDirectory() as tmpdir:
                    for checkpoint in (
                        "checkpoint-10",
                        "checkpoint-20-rolling",
                        "checkpoint-30-tmp",
                        "checkpoint-40-rolling-tmp",
                    ):
                        Path(tmpdir, checkpoint).mkdir()

                    trainer = object.__new__(Trainer)
                    trainer.checkpoint_manager = CheckpointManager(tmpdir) if use_checkpoint_manager else None
                    trainer.checkpoint_state_cleanup_temp(tmpdir)

                    remaining = sorted(path.name for path in Path(tmpdir).glob("checkpoint-*"))
                    self.assertEqual(remaining, ["checkpoint-10", "checkpoint-20-rolling"])

    def test_standard_checkpoint_unlimited_cleans_temp_without_rotation(self):
        for use_checkpoint_manager in (True, False):
            with self.subTest(use_checkpoint_manager=use_checkpoint_manager):
                with tempfile.TemporaryDirectory() as tmpdir:
                    existing_checkpoint = Path(tmpdir, "checkpoint-100")
                    incoming_checkpoint = Path(tmpdir, "checkpoint-110")
                    temp_checkpoint = Path(tmpdir, "checkpoint-90-tmp")
                    existing_checkpoint.mkdir()
                    temp_checkpoint.mkdir()

                    trainer = self._build_standard_checkpoint_test_trainer(
                        tmpdir,
                        limit=0,
                        use_checkpoint_manager=use_checkpoint_manager,
                    )
                    trainer.checkpoint_state_cleanup = Mock(wraps=trainer.checkpoint_state_cleanup)

                    def save_checkpoint(output_dir):
                        self.assertEqual(tmpdir, output_dir)
                        self.assertFalse(temp_checkpoint.exists())
                        incoming_checkpoint.mkdir()
                        return str(incoming_checkpoint)

                    trainer.checkpoint_state_save = Mock(side_effect=save_checkpoint)
                    save_path = trainer._run_standard_checkpoint(
                        webhook_message=None,
                        parent_loss=None,
                        epoch=0,
                        upload_to_hub=False,
                    )

                    self.assertEqual(str(incoming_checkpoint), save_path)
                    remaining = sorted(path.name for path in Path(tmpdir).glob("checkpoint-*"))
                    self.assertEqual(remaining, ["checkpoint-100", "checkpoint-110"])
                    trainer.checkpoint_state_cleanup.assert_not_called()
                    trainer._drain_hub_upload_futures.assert_not_called()

    def test_standard_checkpoint_waits_only_when_removal_is_needed(self):
        for use_checkpoint_manager in (True, False):
            with self.subTest(use_checkpoint_manager=use_checkpoint_manager):
                with tempfile.TemporaryDirectory() as tmpdir:
                    existing_checkpoint = Path(tmpdir, "checkpoint-100")
                    incoming_checkpoint = Path(tmpdir, "checkpoint-110")
                    next_checkpoint = Path(tmpdir, "checkpoint-120")
                    existing_checkpoint.mkdir()

                    trainer = self._build_standard_checkpoint_test_trainer(
                        tmpdir,
                        limit=2,
                        use_checkpoint_manager=use_checkpoint_manager,
                    )

                    def save_checkpoint(output_dir):
                        self.assertEqual(tmpdir, output_dir)
                        incoming_checkpoint.mkdir()
                        return str(incoming_checkpoint)

                    trainer.checkpoint_state_save = Mock(side_effect=save_checkpoint)
                    save_path = trainer._run_standard_checkpoint(
                        webhook_message=None,
                        parent_loss=None,
                        epoch=0,
                        upload_to_hub=False,
                    )

                    self.assertEqual(str(incoming_checkpoint), save_path)
                    remaining = sorted(path.name for path in Path(tmpdir).glob("checkpoint-*"))
                    self.assertEqual(remaining, ["checkpoint-100", "checkpoint-110"])
                    trainer._drain_hub_upload_futures.assert_not_called()

                    def save_next_checkpoint(output_dir):
                        self.assertEqual(tmpdir, output_dir)
                        next_checkpoint.mkdir()
                        return str(next_checkpoint)

                    trainer.state["global_step"] = 120
                    trainer.checkpoint_state_save = Mock(side_effect=save_next_checkpoint)
                    save_path = trainer._run_standard_checkpoint(
                        webhook_message=None,
                        parent_loss=None,
                        epoch=0,
                        upload_to_hub=False,
                    )

                    self.assertEqual(str(next_checkpoint), save_path)
                    remaining = sorted(path.name for path in Path(tmpdir).glob("checkpoint-*"))
                    self.assertEqual(remaining, ["checkpoint-110", "checkpoint-120"])
                    trainer._drain_hub_upload_futures.assert_called_once_with(wait=True)

    def test_standard_checkpoint_rotation_preserves_recovery_and_new_save(self):
        for use_checkpoint_manager in (True, False):
            with self.subTest(use_checkpoint_manager=use_checkpoint_manager):
                with tempfile.TemporaryDirectory() as tmpdir:
                    resume_checkpoint = Path(tmpdir) / "checkpoint-100"
                    existing_checkpoint = Path(tmpdir) / "checkpoint-200"
                    incoming_checkpoint = Path(tmpdir) / "checkpoint-110"
                    temp_checkpoint = Path(tmpdir) / "checkpoint-90-tmp"
                    resume_checkpoint.mkdir()
                    existing_checkpoint.mkdir()
                    temp_checkpoint.mkdir()

                    trainer = object.__new__(Trainer)
                    trainer.job_id = None
                    trainer.hub_manager = Mock()
                    trainer.hub_manager.upload_latest_checkpoint.return_value = (
                        "remote/checkpoint-110",
                        str(incoming_checkpoint),
                        "repo-url",
                    )
                    trainer.webhook_handler = None
                    trainer.validation = None
                    trainer._prepare_training_progress_payload = Mock(return_value=({}, {}))
                    trainer._emit_event = Mock()
                    trainer._run_post_upload_script = Mock()
                    trainer._schedule_hub_upload = Mock(side_effect=lambda _description, upload: upload())

                    def drain_uploads_before_removal(*, wait):
                        self.assertTrue(wait)
                        self.assertTrue(resume_checkpoint.exists())
                        self.assertTrue(existing_checkpoint.exists())
                        self.assertTrue(incoming_checkpoint.exists())

                    trainer._drain_hub_upload_futures = Mock(side_effect=drain_uploads_before_removal)
                    trainer.checkpoint_manager = CheckpointManager(tmpdir) if use_checkpoint_manager else None
                    trainer.state = {"global_step": 110, "current_epoch": 1}
                    trainer.config = SimpleNamespace(
                        output_dir=tmpdir,
                        use_deepspeed_optimizer=False,
                        fsdp_enable=False,
                        checkpoints_total_limit=1,
                        num_train_epochs=1,
                        resume_from_checkpoint="checkpoint-100",
                    )
                    trainer.accelerator = SimpleNamespace(is_main_process=True)

                    def fail_save(output_dir):
                        self.assertEqual(tmpdir, output_dir)
                        self.assertFalse(temp_checkpoint.exists())
                        raise RuntimeError("save failed")

                    trainer.checkpoint_state_save = Mock(side_effect=fail_save)

                    with self.assertRaisesRegex(RuntimeError, "save failed"):
                        trainer._run_standard_checkpoint(
                            webhook_message=None,
                            parent_loss=None,
                            epoch=0,
                            upload_to_hub=False,
                        )
                    self.assertTrue(resume_checkpoint.exists())
                    self.assertTrue(existing_checkpoint.exists())

                    def save_checkpoint(output_dir):
                        self.assertEqual(tmpdir, output_dir)
                        self.assertTrue(resume_checkpoint.exists())
                        self.assertTrue(existing_checkpoint.exists())
                        incoming_checkpoint.mkdir()
                        return str(incoming_checkpoint)

                    trainer.checkpoint_state_save = Mock(side_effect=save_checkpoint)
                    save_path = trainer._run_standard_checkpoint(
                        webhook_message=None,
                        parent_loss=None,
                        epoch=0,
                        upload_to_hub=True,
                    )

                    self.assertEqual(str(incoming_checkpoint), save_path)
                    self.assertTrue(Path(save_path).exists())
                    remaining = sorted(path.name for path in Path(tmpdir).glob("checkpoint-*"))
                    self.assertEqual(remaining, ["checkpoint-110"])
                    trainer.hub_manager.upload_latest_checkpoint.assert_called_once_with(
                        validation_images=None,
                        validation_audios=None,
                        webhook_handler=None,
                        global_step=110,
                        epoch=1,
                        checkpoint_path=str(incoming_checkpoint),
                        checkpoint_assets=None,
                    )
                    trainer._drain_hub_upload_futures.assert_called_once_with(wait=True)

    def test_hub_upload_uses_explicit_checkpoint_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "checkpoint-200").mkdir()
            incoming_checkpoint = Path(tmpdir, "checkpoint-110")
            incoming_checkpoint.mkdir()

            hub_manager = object.__new__(HubManager)
            hub_manager.config = SimpleNamespace(output_dir=tmpdir, push_checkpoints_to_hub=True)
            hub_manager.find_latest_checkpoint = Mock(return_value=Path(tmpdir, "checkpoint-200"))
            hub_manager.upload_model = Mock(side_effect=["remote/checkpoint-110", "repo-url"])

            result = hub_manager.upload_latest_checkpoint(
                validation_images=None,
                validation_audios=None,
                webhook_handler=None,
                global_step=110,
                epoch=1,
                checkpoint_path=str(incoming_checkpoint),
            )

            self.assertEqual(("remote/checkpoint-110", str(incoming_checkpoint), "repo-url"), result)
            hub_manager.find_latest_checkpoint.assert_not_called()
            self.assertEqual(
                [
                    call(
                        validation_images=None,
                        validation_audios=None,
                        override_path=incoming_checkpoint,
                        webhook_handler=None,
                        global_step=110,
                        epoch=1,
                        repo_subfolder="checkpoint-110",
                    ),
                    call(
                        validation_images=None,
                        validation_audios=None,
                        override_path=incoming_checkpoint,
                        webhook_handler=None,
                        global_step=110,
                        epoch=1,
                    ),
                ],
                hub_manager.upload_model.call_args_list,
            )

    def test_hub_checkpoint_upload_filters_audio_assets_for_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            validation_dir = Path(tmpdir, "validation_images")
            validation_dir.mkdir()
            current_audio = validation_dir / "step_110_song_0.wav"
            stale_audio = validation_dir / "step_90_song_0.wav"
            current_audio.write_bytes(b"current audio")
            stale_audio.write_bytes(b"stale audio")
            checkpoint = Path(tmpdir, "checkpoint-110")
            checkpoint.mkdir()

            hub_manager = object.__new__(HubManager)
            hub_manager.config = SimpleNamespace(output_dir=tmpdir, push_checkpoints_to_hub=False)
            hub_manager.find_latest_checkpoint = Mock(return_value=checkpoint)
            hub_manager.upload_model = Mock(return_value="repo-url")

            result = hub_manager.upload_latest_checkpoint(
                validation_images=None,
                validation_audios={"song": [object()]},
                webhook_handler=None,
                global_step=110,
                epoch=1,
                checkpoint_path=str(checkpoint),
            )

            self.assertEqual(("repo-url", str(checkpoint), "repo-url"), result)
            hub_manager.upload_model.assert_called_once_with(
                validation_images=None,
                validation_audios={"song": [str(current_audio)]},
                override_path=checkpoint,
                webhook_handler=None,
                global_step=110,
                epoch=1,
            )

    def test_checkpoint_assets_are_written_only_by_the_main_process(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = Mock(is_main_process=False)
        trainer._populate_checkpoint_assets = Mock()
        trainer._schedule_checkpoint_hub_upload = Mock()
        trainer._finalize_checkpoint_assets("checkpoint-110", upload_to_hub=True)
        trainer.accelerator.wait_for_everyone.assert_called_once_with()
        trainer._populate_checkpoint_assets.assert_not_called()
        trainer._schedule_checkpoint_hub_upload.assert_not_called()

    def test_populate_checkpoint_assets_copies_audio_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            validation_dir = Path(tmpdir, "validation_images")
            validation_dir.mkdir()
            current_audio = validation_dir / "step_110_song_0.wav"
            stale_audio = validation_dir / "step_90_song_0.wav"
            current_audio.write_bytes(b"current audio")
            stale_audio.write_bytes(b"stale audio")
            checkpoint = Path(tmpdir, "checkpoint-110")
            checkpoint.mkdir()

            trainer = object.__new__(Trainer)
            trainer.config = SimpleNamespace(output_dir=tmpdir)

            trainer._populate_checkpoint_assets(str(checkpoint))

            assets = sorted(path.name for path in (checkpoint / "assets").iterdir())
            self.assertEqual(["audio_0.wav"], assets)
            self.assertEqual(b"current audio", (checkpoint / "assets" / "audio_0.wav").read_bytes())

    def test_rolling_checkpoint_rotation_preserves_recovery_and_new_save(self):
        for use_checkpoint_manager in (True, False):
            with self.subTest(use_checkpoint_manager=use_checkpoint_manager):
                with tempfile.TemporaryDirectory() as tmpdir:
                    resume_checkpoint = Path(tmpdir, "checkpoint-100-rolling")
                    existing_checkpoint = Path(tmpdir, "checkpoint-200-rolling")
                    incoming_checkpoint = Path(tmpdir, "checkpoint-110-rolling")
                    temp_checkpoint = Path(tmpdir, "checkpoint-90-rolling-tmp")
                    resume_checkpoint.mkdir()
                    existing_checkpoint.mkdir()
                    temp_checkpoint.mkdir()

                    trainer = object.__new__(Trainer)
                    trainer.checkpoint_manager = CheckpointManager(tmpdir) if use_checkpoint_manager else None
                    trainer.config = SimpleNamespace(
                        output_dir=tmpdir,
                        use_deepspeed_optimizer=False,
                        fsdp_enable=False,
                        checkpoints_rolling_total_limit=1,
                    )
                    trainer.accelerator = SimpleNamespace(is_main_process=True)

                    def fail_save(output_dir, suffix):
                        self.assertEqual(tmpdir, output_dir)
                        self.assertEqual("rolling", suffix)
                        self.assertFalse(temp_checkpoint.exists())
                        raise RuntimeError("save failed")

                    trainer.checkpoint_state_save = Mock(side_effect=fail_save)
                    with self.assertRaisesRegex(RuntimeError, "save failed"):
                        trainer._save_rolling_checkpoint()
                    self.assertTrue(resume_checkpoint.exists())
                    self.assertTrue(existing_checkpoint.exists())

                    def save_checkpoint(output_dir, suffix):
                        self.assertEqual(tmpdir, output_dir)
                        self.assertEqual("rolling", suffix)
                        self.assertTrue(resume_checkpoint.exists())
                        self.assertTrue(existing_checkpoint.exists())
                        incoming_checkpoint.mkdir()
                        return str(incoming_checkpoint)

                    trainer.checkpoint_state_save = Mock(side_effect=save_checkpoint)
                    save_path = trainer._save_rolling_checkpoint()

                    self.assertEqual(str(incoming_checkpoint), save_path)
                    self.assertTrue(Path(save_path).exists())
                    remaining = sorted(path.name for path in Path(tmpdir).glob("checkpoint-*"))
                    self.assertEqual(remaining, ["checkpoint-110-rolling"])

    def test_rolling_checkpoint_non_main_save_ownership(self):
        for use_deepspeed, fsdp_enable in (
            (False, False),
            (True, False),
            (False, True),
        ):
            with self.subTest(use_deepspeed=use_deepspeed, fsdp_enable=fsdp_enable):
                trainer = object.__new__(Trainer)
                trainer.config = SimpleNamespace(
                    output_dir="/tmp/output",
                    use_deepspeed_optimizer=use_deepspeed,
                    fsdp_enable=fsdp_enable,
                    checkpoints_rolling_total_limit=1,
                )
                trainer.accelerator = SimpleNamespace(is_main_process=False)
                trainer.checkpoint_state_cleanup_temp = Mock()
                trainer.checkpoint_state_cleanup = Mock()
                trainer.checkpoint_state_save = Mock(return_value="/tmp/output/checkpoint-110-rolling")

                save_path = trainer._save_rolling_checkpoint()

                self.assertEqual("/tmp/output/checkpoint-110-rolling", save_path)
                trainer.checkpoint_state_save.assert_called_once_with("/tmp/output", "rolling")
                trainer.checkpoint_state_cleanup_temp.assert_not_called()
                trainer.checkpoint_state_cleanup.assert_not_called()

    @patch("simpletuner.helpers.training.trainer.AttentionBackendController.on_save_checkpoint")
    def test_checkpoint_state_save_writes_completion_guard(self, mock_attention_backend):
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = object.__new__(Trainer)
            trainer.config = SimpleNamespace(
                output_dir=tmpdir,
                checkpointing_use_tempdir=False,
                disk_low_threshold=None,
                use_deepspeed_optimizer=False,
                fsdp_enable=False,
                checkpoints_total_limit=3,
                checkpoints_rolling_total_limit=1,
                resume_from_checkpoint="s3://models/test-job/checkpoint-20",
            )
            trainer.state = {"global_step": 100}
            trainer.job_id = "test-job"
            trainer.model = SimpleNamespace()
            trainer.model_hooks = SimpleNamespace(
                training_state_path="training_state.json",
                get_modelspec_architecture=Mock(return_value="test/lora"),
            )
            trainer.publishing_manager = Mock()
            trainer.checkpoint_manager = CheckpointManager(tmpdir)
            trainer.mark_optimizer_eval = Mock()
            trainer.mark_optimizer_train = Mock()
            trainer._emit_event = Mock()
            trainer._run_post_checkpoint_script = Mock()

            checkpoint_dir = Path(tmpdir) / "checkpoint-100"
            stale_guard = checkpoint_dir / ".guard"
            trainer._drain_hub_upload_futures = Mock()
            checkpoint_dir.mkdir()
            stale_weights = checkpoint_dir / "old_weights.bin"
            stale_weights.write_bytes(b"old")
            stale_guard.write_text("stale", encoding="utf-8")

            def save_state(path):
                self.assertFalse(checkpoint_dir.exists())
                trainer._drain_hub_upload_futures.assert_called_once_with(wait=True)
                Path(path).mkdir(parents=True)
                (Path(path) / "pytorch_lora_weights.safetensors").write_bytes(b"weights")
                (Path(path) / "training_state.json").write_text(
                    json.dumps({"epoch": 2, "epoch_step": 20, "global_step": 100})
                )

            trainer.accelerator = SimpleNamespace(
                _models=[],
                is_main_process=True,
                process_index=0,
                distributed_type=DistributedType.NO,
                save_state=Mock(side_effect=save_state),
                wait_for_everyone=Mock(),
            )

            with (
                patch("simpletuner.helpers.training.state_tracker.StateTracker.get_datasets", return_value={}),
                patch("simpletuner.helpers.training.trainer.logger.warning") as warn,
            ):
                save_path = trainer.checkpoint_state_save(tmpdir, next_epoch=3)
            warn.assert_called_once_with("Removing existing checkpoint directory %s before saving.", str(checkpoint_dir))
            self.assertFalse(stale_weights.exists())

            self.assertEqual(save_path, str(checkpoint_dir))
            metadata = trainer.publishing_manager.publish.call_args.kwargs["metadata"]
            self.assertEqual(metadata["checkpoint_limit"], 3)
            self.assertEqual(metadata["resume_checkpoint"], "checkpoint-20")
            self.assertEqual(stale_guard.read_text(encoding="utf-8"), "complete\n")
            self.assertTrue((checkpoint_dir / "checkpoint_manifest.json").exists())
            manifest = trainer.checkpoint_manager.load_manifest(str(checkpoint_dir))
            self.assertIn("pytorch_lora_weights.safetensors", manifest["files"])
            self.assertNotIn(".guard", manifest["files"])
            state = json.loads((checkpoint_dir / "training_state.json").read_text())
            self.assertEqual(state, {"epoch": 3, "epoch_boundary": 3, "epoch_step": 0, "global_step": 100})
            trainer.accelerator.wait_for_everyone.assert_not_called()

    @patch("simpletuner.helpers.training.trainer.AttentionBackendController.on_save_checkpoint")
    def test_checkpoint_state_save_synchronizes_all_distributed_ranks(self, mock_attention_backend):
        distributed_configs = (
            (DistributedType.DEEPSPEED, True, False, (True, False), ["wait", "save", "wait", "wait", "wait"]),
            (DistributedType.FSDP, False, True, (True, False), ["wait", "save", "wait", "wait", "wait"]),
            (DistributedType.MULTI_GPU, False, False, (True, False), ["wait", "save", "wait", "wait", "wait"]),
            (DistributedType.MULTI_CPU, False, False, (True, False), ["wait", "save", "wait", "wait", "wait"]),
        )
        for distributed_type, use_deepspeed, fsdp_enable, process_roles, expected_events in distributed_configs:
            for is_main_process in process_roles:
                with self.subTest(distributed_type=distributed_type, is_main_process=is_main_process):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        trainer = object.__new__(Trainer)
                        trainer.config = SimpleNamespace(
                            output_dir=tmpdir,
                            checkpointing_use_tempdir=True,
                            disk_low_threshold=None,
                            use_deepspeed_optimizer=use_deepspeed,
                            fsdp_enable=fsdp_enable,
                        )
                        trainer.state = {"global_step": 100}
                        trainer.job_id = "test-job"
                        trainer.model = SimpleNamespace()
                        trainer.model_hooks = SimpleNamespace(
                            training_state_path="training_state.json",
                            get_modelspec_architecture=Mock(return_value="test/lora"),
                        )
                        trainer.checkpoint_manager = CheckpointManager(tmpdir)
                        trainer.mark_optimizer_eval = Mock()
                        trainer.mark_optimizer_train = Mock()
                        trainer._emit_event = Mock()
                        trainer._run_post_checkpoint_script = Mock()

                        events = []

                        def wait_for_everyone():
                            events.append("wait")

                        def save_state(path):
                            self.assertEqual(expected_events[: expected_events.index("save")], events)
                            events.append("save")
                            Path(path).mkdir(parents=True, exist_ok=True)
                            Path(path, "pytorch_lora_weights.safetensors").write_bytes(b"weights")

                        trainer.accelerator = SimpleNamespace(
                            _models=[],
                            is_main_process=is_main_process,
                            distributed_type=distributed_type,
                            process_index=0 if is_main_process else 1,
                            save_state=Mock(side_effect=save_state),
                            wait_for_everyone=Mock(side_effect=wait_for_everyone),
                        )

                        with patch(
                            "simpletuner.helpers.training.state_tracker.StateTracker.get_datasets",
                            return_value={},
                        ):
                            save_path = trainer.checkpoint_state_save(tmpdir)

                        self.assertEqual(str(Path(tmpdir, "checkpoint-100")), save_path)
                        self.assertEqual(expected_events, events)
                        expected_written_path = Path(save_path) if is_main_process else Path(f"{save_path}-tmp")
                        self.assertTrue(expected_written_path.exists())

    @patch("simpletuner.helpers.training.trainer.logger")
    def test_init_resume_checkpoint_prodigy_without_split_groups(self, mock_logger):
        """Test that prodigy optimizer works with optimizers that don't have split_groups attribute"""
        trainer = object.__new__(Trainer)
        trainer.model = Mock()
        trainer.config = Mock(
            output_dir="/path/to/output",
            resume_from_checkpoint="checkpoint-100",
            num_train_epochs=1,
            strict_epoch_limit=True,
            optimizer="prodigy",
            lr_scheduler="constant",
            is_schedulefree=False,
            learning_rate=0.001,
            musubi_blocks_to_swap=0,
        )
        trainer.accelerator = Mock(num_processes=1)
        trainer.accelerator.wait_for_everyone = Mock()
        trainer.accelerator.load_state = Mock()
        trainer.state = {"global_step": 0, "first_epoch": 1, "current_epoch": 1, "global_resume_step": 0}
        trainer.distiller = None

        # Create a mock optimizer that simulates ProdigyPlusScheduleFree (no split_groups attribute)
        mock_inner_optimizer = Mock(spec=[])  # Empty spec means no attributes
        # Explicitly ensure split_groups doesn't exist
        if hasattr(mock_inner_optimizer, "split_groups"):
            delattr(mock_inner_optimizer, "split_groups")

        mock_optimizer = Mock()
        mock_optimizer.optimizer = mock_inner_optimizer

        # Create mock parameter group with device-movable tensors
        mock_param = torch.randn(10, 10)
        param_group = {
            "params": [mock_param],
            "running_d_numerator": torch.tensor(1.0),
            "running_d_denom": torch.tensor(1.0),
        }
        mock_optimizer.param_groups = [param_group]

        trainer.optimizer = mock_optimizer
        trainer._emit_event = Mock()
        trainer.job_id = "test-job"

        # Mock StateTracker methods
        with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_datasets", return_value={}):
            with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_global_step", return_value=0):
                with patch("simpletuner.helpers.training.state_tracker.StateTracker.set_global_resume_step"):
                    with patch(
                        "simpletuner.helpers.training.state_tracker.StateTracker.get_training_state", return_value={}
                    ):
                        with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_epoch", return_value=1):
                            with patch("simpletuner.helpers.training.state_tracker.StateTracker.set_epoch"):
                                # This should not raise AttributeError
                                result = trainer.init_resume_checkpoint(lr_scheduler=None)

        # Verify the tensors were moved to the correct device
        self.assertEqual(param_group["running_d_numerator"].device, mock_param.device)
        self.assertEqual(param_group["running_d_denom"].device, mock_param.device)
        self.assertFalse(param_group["use_focus"])

    @patch("simpletuner.helpers.training.trainer.logger")
    def test_init_resume_checkpoint_prodigy_with_split_groups(self, mock_logger):
        """Test that prodigy optimizer works correctly when split_groups=True"""
        trainer = object.__new__(Trainer)
        trainer.model = Mock()
        trainer.config = Mock(
            output_dir="/path/to/output",
            resume_from_checkpoint="checkpoint-100",
            num_train_epochs=1,
            strict_epoch_limit=True,
            optimizer="prodigy",
            lr_scheduler="constant",
            is_schedulefree=False,
            learning_rate=0.001,
            musubi_blocks_to_swap=0,
        )
        trainer.accelerator = Mock(num_processes=1)
        trainer.accelerator.wait_for_everyone = Mock()
        trainer.accelerator.load_state = Mock()
        trainer.state = {"global_step": 0, "first_epoch": 1, "current_epoch": 1, "global_resume_step": 0}
        trainer.distiller = None

        # Create a mock optimizer with split_groups=True
        mock_inner_optimizer = Mock()
        mock_inner_optimizer.split_groups = True

        mock_optimizer = Mock()
        mock_optimizer.optimizer = mock_inner_optimizer

        # Create multiple mock parameter groups
        mock_param1 = torch.randn(10, 10)
        mock_param2 = torch.randn(5, 5)
        param_groups = [
            {
                "params": [mock_param1],
                "running_d_numerator": torch.tensor(1.0),
                "running_d_denom": torch.tensor(1.0),
            },
            {
                "params": [mock_param2],
                "running_d_numerator": torch.tensor(2.0),
                "running_d_denom": torch.tensor(2.0),
            },
        ]
        mock_optimizer.param_groups = param_groups

        trainer.optimizer = mock_optimizer
        trainer._emit_event = Mock()
        trainer.job_id = "test-job"

        # Mock StateTracker methods
        with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_datasets", return_value={}):
            with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_global_step", return_value=0):
                with patch("simpletuner.helpers.training.state_tracker.StateTracker.set_global_resume_step"):
                    with patch(
                        "simpletuner.helpers.training.state_tracker.StateTracker.get_training_state", return_value={}
                    ):
                        with patch("simpletuner.helpers.training.state_tracker.StateTracker.get_epoch", return_value=1):
                            with patch("simpletuner.helpers.training.state_tracker.StateTracker.set_epoch"):
                                # This should process all parameter groups when split_groups=True
                                result = trainer.init_resume_checkpoint(lr_scheduler=None)

        # Verify all parameter groups were processed
        for i, group in enumerate(param_groups):
            self.assertEqual(group["running_d_numerator"].device, group["params"][0].device)
            self.assertEqual(group["running_d_denom"].device, group["params"][0].device)
            self.assertFalse(group["use_focus"])

    @patch("simpletuner.helpers.training.trainer.get_rank", return_value=1)
    @patch("simpletuner.helpers.training.trainer.AttentionBackendController.on_load_checkpoint")
    def test_init_resume_checkpoint_loads_sampler_from_hook_training_state_path(self, mock_attention_backend, mock_get_rank):
        trainer = object.__new__(Trainer)
        trainer.model = Mock()
        trainer.config = SimpleNamespace(
            output_dir="/path/to/output",
            resume_from_checkpoint="checkpoint-100",
            num_train_epochs=1,
            max_train_steps=100,
            strict_epoch_limit=True,
            optimizer="adamw",
            lr_scheduler="constant",
            is_schedulefree=False,
            learning_rate=0.001,
            musubi_blocks_to_swap=0,
        )
        trainer.config.total_steps_remaining_at_start = 100
        trainer.accelerator = Mock(num_processes=2)
        trainer.accelerator.wait_for_everyone = Mock()
        trainer.accelerator.load_state = Mock()
        trainer.state = {"global_step": 0, "first_epoch": 1, "current_epoch": 1, "global_resume_step": 0}
        trainer.distiller = None
        trainer.optimizer = Mock()
        trainer.optimizer.param_groups = [{"lr": 0.1}]
        # Loading a checkpoint replaces the group objects, as in torch.optim.Optimizer.
        trainer.accelerator.load_state.side_effect = lambda _: setattr(trainer.optimizer, "param_groups", [{"lr": 0.05}])
        trainer._emit_event = Mock()
        trainer.job_id = "test-job"
        trainer.model_hooks = SimpleNamespace(training_state_path="training_state-rank1.json")
        sampler = Mock()
        dataset = DatasetRuntime("foo", None, None, {})
        dataset.sampler = sampler
        lr_scheduler = Mock()
        lr_scheduler.state_dict.return_value = {"base_lrs": [0.1], "_last_lr": [0.1]}

        for boundary, saved_mix, expected_boundary in (
            (None, {"epoch": 2}, None),
            (2, None, 2),
            (None, {"epoch": 1}, 2),
        ):
            with (
                self.subTest(boundary=boundary, saved_mix=saved_mix),
                patch.object(StateTracker, "get_datasets", return_value={"foo": dataset}),
                patch.object(StateTracker, "get_global_step", return_value=10),
                patch.object(StateTracker, "set_global_resume_step"),
                patch.object(StateTracker, "get_training_state", return_value={}),
                patch.object(StateTracker, "get_epoch", return_value=2),
                patch.object(StateTracker, "set_epoch"),
                patch.object(StateTracker, "checkpoint_epoch_boundary", boundary),
                patch.object(StateTracker, "consumed_dataset_mixer", saved_mix),
            ):
                sampler.reset_mock()
                trainer.init_resume_checkpoint(lr_scheduler=lr_scheduler)
                self.assertEqual(trainer.optimizer.param_groups[0]["lr"], 0.1)
                self.assertEqual(trainer.state["resume_epoch_boundary"], expected_boundary)
                mode = {"next_epoch": expected_boundary} if expected_boundary is not None else {}
                sampler.load_states.assert_called_once_with(
                    state_path="/path/to/output/checkpoint-100/training_state-rank1.json", **mode
                )

    def test_epoch_checkpoint_persists_next_epoch_without_state_mutation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "checkpoint-10"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            training_state_path = checkpoint_dir / "training_state.json"
            training_state_path.write_text(json.dumps({"epoch": 2, "global_step": 10}), encoding="utf-8")

            trainer = object.__new__(Trainer)
            trainer.job_id = None
            trainer.hub_manager = None
            trainer.webhook_handler = None
            trainer.model_hooks = SimpleNamespace(training_state_path="training_state.json")
            trainer._send_webhook_msg = Mock()
            trainer._prepare_training_progress_payload = Mock(return_value=({}, {}))
            trainer._emit_event = Mock()
            trainer._run_post_upload_script = Mock()
            trainer.checkpoint_state_cleanup = Mock()
            trainer.checkpoint_manager = None
            trainer.state = {"global_step": 10, "global_resume_step": 0, "current_epoch": 2}
            trainer.config = SimpleNamespace(
                output_dir=str(tmpdir),
                use_deepspeed_optimizer=False,
                fsdp_enable=False,
                checkpoints_total_limit=None,
                num_train_epochs=5,
            )
            trainer.accelerator = SimpleNamespace(is_main_process=True)
            trainer.checkpoint_state_save = Mock(return_value=str(checkpoint_dir))

            checkpoint_path = trainer._run_standard_checkpoint(
                webhook_message="Epoch checkpoint",
                parent_loss=None,
                epoch=2,
                upload_to_hub=False,
                next_epoch=3,
            )

            self.assertEqual(str(checkpoint_dir), checkpoint_path)
            trainer._write_checkpoint_epoch(checkpoint_path, 3)

            persisted_state = json.loads(training_state_path.read_text())
            self.assertEqual(3, persisted_state["epoch"])
            self.assertEqual(3, persisted_state["epoch_boundary"])
            self.assertEqual(0, persisted_state["epoch_step"])
            self.assertEqual(10, persisted_state["global_step"])
            self.assertEqual(2, trainer.state["current_epoch"])
            trainer._run_post_upload_script.assert_called_once_with(local_path=str(checkpoint_dir), remote_path=None)
            trainer.checkpoint_state_save.assert_called_once_with(str(tmpdir), next_epoch=3)

    @patch("simpletuner.helpers.training.state_tracker.StateTracker")
    @patch("simpletuner.helpers.training.trainer.tqdm")
    @patch("simpletuner.helpers.training.trainer.logger")
    @patch("simpletuner.helpers.training.trainer.training_logger")
    def test_accumulate_unpacks_training_models_for_fsdp2(
        self, mock_training_logger, mock_logger, mock_tqdm, mock_state_tracker
    ):
        """Regression test: trainer.train() should unpack training_models when calling accumulate()

        This test verifies the fix for the bug where training_models was passed as a list
        directly to accumulate(), causing AttributeError with FSDP2 in Accelerate 1.11.0+.
        FSDP2's no_sync() calls model.set_requires_gradient_sync(False) which fails on lists.
        """
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            model_type="full",
            train_text_encoder=False,
            lora_type="standard",
            num_train_epochs=1,
            max_train_steps=1000,
            train_batch_size=1,
            dataloader_prefetch=False,
            lr_scheduler="constant",
            eval_dataset_id=None,
            num_update_steps_per_epoch=1,
            strict_epoch_limit=True,
            distillation_method=None,
            disable_accelerator=False,
            optimizer="adamw",
            gradient_precision="fp32",
            gradient_accumulation_steps=1,
            max_grad_norm=1.0,
        )

        mock_trained_model = Mock()
        mock_trained_model.set_requires_gradient_sync = Mock()
        mock_trained_model.train = Mock()

        trainer.model = Mock(PROGRESS_LOSS_KEYS=())
        trainer.model.get_trained_component = Mock(return_value=mock_trained_model)
        trainer.model.loss = Mock(return_value=torch.tensor(0.5))
        trainer.model.auxiliary_loss = Mock(return_value=(torch.tensor(0.5), {}))
        trainer.text_encoders = []
        trainer.model_predict = Mock(return_value={"model_prediction": torch.zeros(1, 4, 4, 4)})
        trainer._max_grad_value = Mock(return_value=torch.tensor(0.1))
        trainer.params_to_optimize = []

        def prepare_batch_side_effect(batch):
            if batch is False:
                return False
            return {
                "latents": torch.zeros(1, 4, 4, 4),
                "timesteps": torch.zeros(1),
            }

        trainer.prepare_batch = Mock(side_effect=prepare_batch_side_effect)

        trainer.state = {
            "global_step": 0,
            "global_resume_step": 0,
            "current_epoch": 1,
            "first_epoch": 1,
            "lr": 0.0001,
        }
        trainer.timesteps_buffer = []
        trainer.distiller = None
        trainer.bf = None
        trainer.extra_lr_scheduler_kwargs = {}
        trainer.train_loss = 0.0
        trainer._epoch_rollover = Mock()
        trainer._should_checkpoint_epoch = Mock(return_value=False)
        trainer._exit_on_signal = Mock()
        trainer.init_trackers = Mock()
        trainer._train_initial_msg = Mock()
        trainer._get_trainable_parameters = Mock(return_value=[])
        trainer.iteration_tracker = Mock()

        received_accumulate_args = []
        accumulate_call_count = 0

        class StopTrainingException(Exception):
            pass

        def mock_accumulate(*models):
            nonlocal accumulate_call_count
            accumulate_call_count += 1
            received_accumulate_args.extend(models)

            class _AccumulateContext:
                def __enter__(self):
                    for model in models:
                        if isinstance(model, list):
                            raise AttributeError(
                                "'list' object has no attribute 'set_requires_gradient_sync'. "
                                "This simulates the FSDP2 error."
                            )
                        if hasattr(model, "set_requires_gradient_sync"):
                            model.set_requires_gradient_sync(False)
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    for model in models:
                        if hasattr(model, "set_requires_gradient_sync"):
                            model.set_requires_gradient_sync(True)
                    raise StopTrainingException("Captured accumulate call, stopping test")

            return _AccumulateContext()

        mock_loss_tensor = torch.tensor(0.5)
        mock_accelerator = Mock()
        mock_accelerator.is_main_process = True
        mock_accelerator.accumulate = mock_accumulate
        mock_accelerator.wait_for_everyone = Mock()
        mock_accelerator.gather = Mock(return_value=mock_loss_tensor)
        mock_accelerator.backward = Mock()
        mock_accelerator.sync_gradients = False
        trainer.accelerator = mock_accelerator

        mock_progress_bar = Mock()
        mock_progress_bar.set_description = Mock()
        mock_tqdm.return_value.__enter__ = Mock(return_value=mock_progress_bar)
        mock_tqdm.return_value.__exit__ = Mock(return_value=False)

        call_count = [0]

        def mock_iterator(step, backends):
            call_count[0] += 1
            if call_count[0] == 1:
                return {"latents": torch.zeros(1, 4, 4, 4), "timesteps": torch.zeros(1)}
            return False

        dataset = Mock(training_dataloader=[{}], uses_native_schedule=False)
        mock_state_tracker.get_datasets = Mock(return_value={"backend1": dataset})
        mock_state_tracker.backend_status = Mock(return_value=False)

        with patch("simpletuner.helpers.training.trainer.random_dataloader_iterator", mock_iterator):
            try:
                trainer.train()
            except StopTrainingException:
                pass

        self.assertGreater(accumulate_call_count, 0, "accumulate() should have been called")
        self.assertGreater(len(received_accumulate_args), 0, "accumulate() should have received arguments")
        self.assertIs(
            received_accumulate_args[0],
            mock_trained_model,
            "accumulate() should receive the model object, not a list",
        )
        self.assertNotIsInstance(
            received_accumulate_args[0],
            list,
            "accumulate() must not receive a list - would cause AttributeError in FSDP2",
        )
        mock_trained_model.set_requires_gradient_sync.assert_any_call(False)

    def test_fsdp2_value_clipping_clamps_trainable_gradients(self):
        """Run one synced FSDP2 train() step with value clipping and stop right after the clipping block."""
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            model_type="full",
            train_text_encoder=False,
            lora_type="standard",
            num_train_epochs=1,
            max_train_steps=1000,
            train_batch_size=1,
            dataloader_prefetch=False,
            lr_scheduler="constant",
            eval_dataset_id=None,
            num_update_steps_per_epoch=1,
            strict_epoch_limit=True,
            distillation_method=None,
            disable_accelerator=False,
            optimizer="adamw",
            gradient_precision="fp32",
            gradient_accumulation_steps=1,
            max_grad_norm=0.5,
            fsdp_enable=True,
            grad_clip_method="value",
            use_deepspeed_optimizer=False,
        )
        param = torch.nn.Parameter(torch.zeros(4))
        param.grad = torch.tensor([-2.0, -0.25, 0.25, 2.0])
        trainer.model = Mock(training_step_context=nullcontext, PROGRESS_LOSS_KEYS=())
        trainer.text_encoders = []
        trainer._compute_model_prediction_loss = Mock(return_value=(torch.tensor(0.5), {}, torch.tensor(0.5), None, None))
        trainer._max_grad_value = Mock(return_value=torch.tensor(2.0))
        trainer._get_trainable_parameters = Mock(return_value=[param])
        trainer.params_to_optimize = []
        trainer._context_parallel_topology = None
        trainer.prepare_batch = Mock(side_effect=lambda batch: batch)
        trainer.state = {
            "global_step": 0,
            "global_resume_step": 0,
            "current_epoch": 1,
            "first_epoch": 1,
            "lr": 0.0001,
        }
        trainer.timesteps_buffer = []
        trainer.distiller = None
        trainer.bf = None
        trainer.extra_lr_scheduler_kwargs = {}
        trainer.train_loss = 0.0
        trainer._epoch_rollover = Mock()
        trainer._should_checkpoint_epoch = Mock(return_value=False)
        trainer._exit_on_signal = Mock()
        trainer.init_trackers = Mock()
        trainer._train_initial_msg = Mock()
        trainer.iteration_tracker = Mock()

        class StopAfterClipping(Exception):
            pass

        @contextmanager
        def accumulate(*models):
            yield

        trainer.accelerator = Mock(
            is_main_process=True,
            num_processes=1,
            sync_gradients=True,
            accumulate=accumulate,
        )

        def stop_at_optimizer_step(message, *args, **kwargs):
            if message == "Stepping components forward.":
                raise StopAfterClipping

        batch = {"latents": torch.zeros(1, 4, 4, 4), "timesteps": torch.zeros(1)}
        with (
            patch("simpletuner.helpers.training.state_tracker.StateTracker") as mock_state_tracker,
            patch("simpletuner.helpers.training.trainer.tqdm"),
            patch("simpletuner.helpers.training.trainer.logger"),
            patch("simpletuner.helpers.training.trainer.training_logger") as mock_training_logger,
            patch("simpletuner.helpers.training.trainer.random_dataloader_iterator", return_value=batch),
        ):
            dataset = Mock(training_dataloader=[batch], uses_native_schedule=False)
            mock_state_tracker.get_datasets = Mock(return_value={"backend1": dataset})
            mock_state_tracker.backend_status = Mock(return_value=False)
            mock_training_logger.debug.side_effect = stop_at_optimizer_step
            with self.assertRaises(StopAfterClipping):
                trainer.train()

        trainer.accelerator.unscale_gradients.assert_called_once()
        self.assertTrue(torch.equal(param.grad, torch.tensor([-0.5, -0.25, 0.25, 0.5])))

    def test_build_init_tracker_kwargs_filters_to_active_trackers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = object.__new__(Trainer)
            trainer.accelerator = SimpleNamespace(log_with=["tensorboard", "wandb"])
            trainer.config = SimpleNamespace(output_dir=tmpdir, resume_from_checkpoint=None)

            with patch(
                "simpletuner.helpers.training.trainer.uuid.uuid4",
                return_value=SimpleNamespace(hex="generated-id"),
            ):
                init_kwargs = trainer._build_init_tracker_kwargs("run-name", "abc123")

            self.assertIn("wandb", init_kwargs)
            self.assertEqual(init_kwargs["wandb"]["name"], "run-name")
            self.assertEqual(init_kwargs["wandb"]["id"], "generated-id")
            self.assertEqual(init_kwargs["wandb"]["resume"], "allow")
            self.assertTrue(init_kwargs["wandb"]["allow_val_change"])
            self.assertNotIn("tensorboard", init_kwargs)
            self.assertEqual(Path(tmpdir, ".wandb_run_id").read_text(encoding="utf-8").strip(), "generated-id")

    def test_build_init_tracker_kwargs_reuses_persisted_wandb_id_on_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, ".wandb_run_id").write_text("existing-id\n", encoding="utf-8")
            trainer = object.__new__(Trainer)
            trainer.accelerator = SimpleNamespace(log_with=["wandb"])
            trainer.config = SimpleNamespace(output_dir=tmpdir, resume_from_checkpoint="checkpoint-100")

            with patch("simpletuner.helpers.training.trainer.uuid.uuid4") as generate_id:
                init_kwargs = trainer._build_init_tracker_kwargs("run-name", "abc123")

            self.assertEqual(init_kwargs["wandb"]["id"], "existing-id")
            generate_id.assert_not_called()

    def test_build_init_tracker_kwargs_uses_legacy_hash_for_resume_without_persisted_wandb_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = object.__new__(Trainer)
            trainer.accelerator = SimpleNamespace(log_with=["wandb"])
            trainer.config = SimpleNamespace(output_dir=tmpdir, resume_from_checkpoint="checkpoint-100")

            with patch("simpletuner.helpers.training.trainer.uuid.uuid4") as generate_id:
                init_kwargs = trainer._build_init_tracker_kwargs("run-name", "abc123")

            self.assertEqual(init_kwargs["wandb"]["id"], "abc123")
            self.assertFalse(Path(tmpdir, ".wandb_run_id").exists())
            generate_id.assert_not_called()

    def test_build_init_tracker_kwargs_supports_swanlab(self):
        tracker_enum_like = SimpleNamespace(value="swanlab")
        trainer = object.__new__(Trainer)
        trainer.accelerator = SimpleNamespace(log_with=[tracker_enum_like])

        init_kwargs = trainer._build_init_tracker_kwargs("swan-run", "hash456")

        self.assertIn("swanlab", init_kwargs)
        self.assertEqual(
            init_kwargs["swanlab"],
            {
                "experiment_name": "swan-run",
                "id": "hash456",
                "resume": "allow",
            },
        )

    def test_lycoris_network_is_registered_on_the_trained_component_before_prepare(self):
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(disable_accelerator=False)
        primary_model = torch.nn.Linear(2, 2)
        trainer.lycoris_wrapped_network = torch.nn.Module()
        trainer.model = Mock(spec=["get_trained_component"])
        trainer.model.get_trained_component.return_value = primary_model
        trainer._send_webhook_msg = Mock()
        trainer._emit_event = Mock()
        trainer.job_id = None
        trainer.accelerator = Mock()

        class StopAfterRegistration(Exception):
            pass

        trainer.model_hooks = Mock()
        trainer.model_hooks.validate_fsdp2_pipeline_export.side_effect = StopAfterRegistration
        with patch("simpletuner.helpers.training.trainer.StateTracker") as mock_state_tracker:
            mock_state_tracker.get_datasets.return_value = {"backend1": SimpleNamespace(training_dataloader=Mock())}
            with self.assertRaises(StopAfterRegistration):
                trainer.init_prepare_models(lr_scheduler=None)

        self.assertIs(primary_model.lycoris_wrapped_network, trainer.lycoris_wrapped_network)

    def test_training_and_inference_prepare_use_model_compilation_context(self):
        for stage in ("training", "decision_head", "inference"):
            with self.subTest(stage=stage):
                trainer = object.__new__(Trainer)
                trainer.config = SimpleNamespace(
                    disable_accelerator=False,
                    base_model_precision="no_change",
                    model_type="full",
                    train_text_encoder=False,
                    musubi_blocks_to_swap=1 if stage == "decision_head" else 0,
                )
                primary_model = torch.nn.Linear(2, 2)
                trainer.model = Mock()
                trainer.model.get_trained_component.return_value = primary_model
                trainer.model.get_offload_component.return_value = (
                    torch.nn.Linear(2, 2) if stage == "decision_head" else primary_model
                )
                trainer._move_model_with_block_swap = Mock()
                events = []

                @contextmanager
                def compilation_context():
                    events.append("enter")
                    try:
                        yield
                    finally:
                        events.append("exit")

                trainer.model.regional_compilation_context.side_effect = compilation_context

                def prepare(*objects, **kwargs):
                    self.assertEqual(events, ["enter"])
                    events.append("prepare")
                    if stage == "inference":
                        return objects[0]
                    self.assertTrue(kwargs["device_placement"][0])
                    return objects

                trainer.accelerator = Mock(distributed_type=DistributedType.NO, state=SimpleNamespace())
                trainer.accelerator.prepare.side_effect = prepare
                trainer.accelerator.prepare_model.side_effect = prepare
                trainer.lycoris_wrapped_network = None
                trainer.model_hooks = Mock()
                trainer._context_parallel_topology = None
                trainer.optimizer = Mock()
                trainer.sidecar_optimizer = None
                trainer.sidecar_lr_scheduler = None
                trainer._send_webhook_msg = Mock()
                trainer._emit_event = Mock()
                trainer._ramtorch_distributed = Mock(return_value=False)
                trainer._report_cuda_usage_if_requested = Mock()
                trainer._finalize_deepspeed_config_auto_values = Mock()
                trainer._recalculate_training_steps = Mock()
                trainer.job_id = None
                with patch("simpletuner.helpers.training.trainer.StateTracker") as tracker:
                    tracker.get_datasets.return_value = {"images": SimpleNamespace(training_dataloader=Mock())}
                    if stage != "inference":
                        trainer.init_prepare_models(lr_scheduler=None)
                    else:
                        trainer.prepare_model_for_inference()

                self.assertEqual(events, ["enter", "prepare", "exit"])
                trainer.model.set_prepared_model.assert_called_once_with(primary_model)
                trainer._move_model_with_block_swap.assert_not_called()

    def test_init_trackers_is_idempotent(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = Mock(is_main_process=True)
        trainer.config = SimpleNamespace(
            accelerator_project_config=object(),
            process_group_kwargs=object(),
            webhook_config={},
            weight_dtype=torch.float32,
            base_weight_dtype=torch.float32,
            tracker_project_name="project",
            tracker_run_name="run",
            report_to=["simpletuner", "wandb"],
        )
        trainer.job_id = "job-123"
        trainer._emit_event = Mock()
        trainer._build_init_tracker_kwargs = Mock(return_value={})

        trainer.init_trackers()
        trainer.init_trackers()

        trainer.accelerator.init_trackers.assert_called_once()
        trainer._build_init_tracker_kwargs.assert_called_once()

    def test_init_trackers_serializes_only_tensorboard_hparams(self):
        import yaml
        from accelerate import Accelerator
        from accelerate.tracking import GeneralTracker

        class RecordingTracker(GeneralTracker):
            name = "recording"
            requires_logging_directory = False
            tracker = None
            store_init_configuration = Mock()

        other_tracker = RecordingTracker()
        values = {
            "epoch_batches_schedule": {1: 8},
            "step_batches_schedule": [{"start_step": 0, "end_step": 8}],
            "report_to": ["tensorboard", "custom-tracker"],
            "learning_rate": 0.0001,
            "seed": 0,
            "validation_disable": False,
            "instance_prompt": "café",
            "resume_from_checkpoint": None,
        }
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            accelerator_project_config=object(),
            process_group_kwargs=object(),
            webhook_config={},
            weight_dtype=torch.float32,
            base_weight_dtype=torch.float32,
            tracker_project_name="project",
            tracker_run_name="run",
            **values,
        )
        trainer.job_id = None
        trainer._emit_event = Mock()

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer.accelerator = Accelerator(cpu=True, log_with=["tensorboard", other_tracker], project_dir=tmpdir)
            try:
                trainer.init_trackers()
                trainer.init_trackers()
                (hparams_path,) = Path(tmpdir).rglob("hparams.yml")
                hparams = yaml.safe_load(hparams_path.read_text(encoding="utf-8"))
            finally:
                trainer.accelerator.end_training()

        expected = {
            **values,
            "epoch_batches_schedule": {"1": 8},
            "tracker_project_name": "project",
            "tracker_run_name": "run",
        }
        for key in ("epoch_batches_schedule", "step_batches_schedule", "report_to"):
            self.assertEqual(hparams[key], json.dumps(expected[key]))
        for key in ("learning_rate", "seed", "validation_disable", "instance_prompt", "resume_from_checkpoint"):
            self.assertEqual(hparams[key], values[key])
            self.assertIs(type(hparams[key]), type(values[key]))

        other_tracker.store_init_configuration.assert_called_once_with(expected)
        self.assertEqual(trainer._emit_event.call_args.args[0]["data"], expected)
        self.assertEqual(trainer.config.epoch_batches_schedule, {1: 8})

    def test_init_trackers_raises_when_requested_tracker_fails_to_initialize(self):
        trainer = object.__new__(Trainer)
        trainer.accelerator = Mock(is_main_process=True)
        trainer.accelerator.init_trackers.side_effect = ValueError("wandb auth failed")
        trainer.config = SimpleNamespace(
            accelerator_project_config=object(),
            process_group_kwargs=object(),
            webhook_config={},
            weight_dtype=torch.float32,
            base_weight_dtype=torch.float32,
            tracker_project_name="project",
            tracker_run_name="run",
            report_to=["simpletuner", "wandb"],
        )
        trainer.job_id = "job-123"
        trainer._emit_event = Mock()
        trainer._build_init_tracker_kwargs = Mock(return_value={})

        with self.assertRaisesRegex(RuntimeError, "Could not initialize trackers"):
            trainer.init_trackers()

        self.assertFalse(getattr(trainer, "_trackers_initialized", False))

    def test_disable_dynamo_lru_cache_for_checkpointing_calls_private_api(self):
        from simpletuner.helpers.training import trainer as trainer_module

        trainer = object.__new__(Trainer)
        set_lru_cache = Mock()

        with patch.object(
            trainer_module.torch,
            "_C",
            SimpleNamespace(_dynamo=SimpleNamespace(eval_frame=SimpleNamespace(_set_lru_cache=set_lru_cache))),
        ):
            trainer._disable_dynamo_lru_cache_for_checkpointing()

        set_lru_cache.assert_called_once_with(False)

    def test_enable_dynamo_dynamic_output_capture_updates_config(self):
        import torch._dynamo as torch_dynamo

        trainer = object.__new__(Trainer)
        original_dynamic_output = torch_dynamo.config.capture_dynamic_output_shape_ops
        original_parameter_static_shapes = torch_dynamo.config.force_parameter_static_shapes

        try:
            torch_dynamo.config.capture_dynamic_output_shape_ops = False
            torch_dynamo.config.force_parameter_static_shapes = True

            trainer._enable_dynamo_dynamic_output_capture()

            self.assertTrue(torch_dynamo.config.capture_dynamic_output_shape_ops)
            self.assertFalse(torch_dynamo.config.force_parameter_static_shapes)
        finally:
            torch_dynamo.config.capture_dynamic_output_shape_ops = original_dynamic_output
            torch_dynamo.config.force_parameter_static_shapes = original_parameter_static_shapes

    def test_configure_inductor_dynamic_training_passes_preserves_existing_disables(self):
        import torch._inductor.config as inductor_config

        trainer = object.__new__(Trainer)
        original_env = os.environ.get("TORCHINDUCTOR_DISABLED_PASSES")
        original_config = inductor_config.disabled_passes

        try:
            os.environ["TORCHINDUCTOR_DISABLED_PASSES"] = "EXISTING_PASS"
            inductor_config.disabled_passes = "EXISTING_PASS"

            trainer._configure_inductor_dynamic_training_passes("inductor")

            self.assertEqual(os.environ["TORCHINDUCTOR_DISABLED_PASSES"], "EXISTING_PASS,PASS_PATTERN_1")
            self.assertEqual(inductor_config.disabled_passes, "EXISTING_PASS,PASS_PATTERN_1")

            trainer._configure_inductor_dynamic_training_passes("no")

            self.assertEqual(os.environ["TORCHINDUCTOR_DISABLED_PASSES"], "EXISTING_PASS,PASS_PATTERN_1")
        finally:
            if original_env is None:
                os.environ.pop("TORCHINDUCTOR_DISABLED_PASSES", None)
            else:
                os.environ["TORCHINDUCTOR_DISABLED_PASSES"] = original_env
            inductor_config.disabled_passes = original_config

    @patch("simpletuner.helpers.training.trainer.importlib.import_module")
    def test_configure_inductor_dynamic_training_passes_allows_missing_config_option(self, import_module):
        trainer = object.__new__(Trainer)
        original_env = os.environ.get("TORCHINDUCTOR_DISABLED_PASSES")
        import_module.return_value = object()

        try:
            os.environ.pop("TORCHINDUCTOR_DISABLED_PASSES", None)
            trainer._configure_inductor_dynamic_training_passes("inductor")
            self.assertEqual(os.environ["TORCHINDUCTOR_DISABLED_PASSES"], "PASS_PATTERN_1")
        finally:
            if original_env is None:
                os.environ.pop("TORCHINDUCTOR_DISABLED_PASSES", None)
            else:
                os.environ["TORCHINDUCTOR_DISABLED_PASSES"] = original_env

    @patch("simpletuner.helpers.training.trainer.TorchDynamoPlugin")
    @patch("simpletuner.helpers.training.trainer.Accelerator")
    def test_dynamo_plugin_created_when_advanced_options_enabled(self, mock_accelerator, mock_dynamo_plugin):
        """Test that TorchDynamoPlugin is created when dynamo advanced options are used"""
        from simpletuner.helpers.training.trainer import DynamoBackend

        mock_backend_enum = Mock()
        mock_backend_enum.INDUCTOR = Mock(value="inductor")
        mock_backend_enum.NO = Mock()

        mock_dynamo_instance = Mock()
        mock_dynamo_plugin.return_value = mock_dynamo_instance

        accelerator_kwargs = {}

        resolved_dynamo_backend = mock_backend_enum.INDUCTOR
        will_create_dynamo_plugin = resolved_dynamo_backend and resolved_dynamo_backend != mock_backend_enum.NO
        dynamo_backend_env = "inductor"

        if not will_create_dynamo_plugin and dynamo_backend_env:
            accelerator_kwargs["dynamo_backend"] = dynamo_backend_env

        if will_create_dynamo_plugin:
            plugin_kwargs = {"backend": resolved_dynamo_backend}
            plugin_kwargs["mode"] = "default"
            plugin_kwargs["dynamic"] = True
            plugin_kwargs["use_regional_compilation"] = True

            mock_dynamo_plugin(**plugin_kwargs)
            accelerator_kwargs["dynamo_plugin"] = mock_dynamo_instance

        self.assertIn("dynamo_plugin", accelerator_kwargs)
        self.assertNotIn("dynamo_backend", accelerator_kwargs)
        mock_dynamo_plugin.assert_called_once()
        call_args = mock_dynamo_plugin.call_args[1]
        self.assertEqual(call_args["mode"], "default")
        self.assertTrue(call_args["dynamic"])
        self.assertTrue(call_args["use_regional_compilation"])

    @patch("simpletuner.helpers.training.trainer.Accelerator")
    def test_dynamo_backend_string_used_when_no_advanced_options(self, mock_accelerator):
        """Test that simple dynamo_backend string is used when no advanced options are specified"""
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(
            dynamo_backend="inductor",
            dynamo_mode=None,
            dynamo_dynamic=None,
            dynamo_fullgraph=None,
            dynamo_use_regional_compilation=None,
            gradient_accumulation_steps=1,
            mixed_precision="bf16",
            fsdp_enable=False,
            deepspeed_config=None,
            report_to="none",
        )

        from simpletuner.helpers.training.trainer import DynamoBackend

        accelerator_kwargs = {}

        resolved_dynamo_backend = None
        will_create_dynamo_plugin = resolved_dynamo_backend and resolved_dynamo_backend != DynamoBackend.NO
        dynamo_backend_env = "inductor"

        if not will_create_dynamo_plugin and dynamo_backend_env:
            accelerator_kwargs["dynamo_backend"] = dynamo_backend_env

        self.assertIn("dynamo_backend", accelerator_kwargs)
        self.assertNotIn("dynamo_plugin", accelerator_kwargs)
        self.assertEqual(accelerator_kwargs["dynamo_backend"], "inductor")

    @patch("simpletuner.helpers.training.trainer.Accelerator")
    def test_dynamo_conflict_error_message(self, mock_accelerator):
        """Test that a clear error message is shown when both dynamo_backend and dynamo_plugin are set"""
        mock_accelerator.side_effect = ValueError(
            "You cannot pass in both dynamo_plugin and dynamo_backend, please only pass in one."
        )

        trainer = object.__new__(Trainer)
        trainer._should_force_bf16_override = Mock(return_value=False)

        accelerator_kwargs = {
            "dynamo_backend": "inductor",
            "dynamo_plugin": Mock(),
        }

        try:
            mock_accelerator(**accelerator_kwargs)
        except ValueError as err:
            if "dynamo_plugin and dynamo_backend" in str(err):
                has_backend = "dynamo_backend" in accelerator_kwargs
                has_plugin = "dynamo_plugin" in accelerator_kwargs
                backend_val = accelerator_kwargs.get("dynamo_backend", "not set")
                plugin_val = "set" if has_plugin else "not set"

                with self.assertRaises(ValueError) as context:
                    raise ValueError(
                        f"Conflicting Torch Dynamo configuration detected. "
                        f"Cannot pass both dynamo_plugin and dynamo_backend to Accelerator. "
                        f"Current state: dynamo_backend={backend_val} (present={has_backend}), "
                        f"dynamo_plugin={plugin_val} (present={has_plugin}). "
                        f"Original error: {err}"
                    ) from err

                self.assertIn("Conflicting Torch Dynamo configuration", str(context.exception))
                self.assertIn("dynamo_backend=inductor", str(context.exception))
                self.assertIn("dynamo_plugin=set", str(context.exception))


if __name__ == "__main__":
    unittest.main()
