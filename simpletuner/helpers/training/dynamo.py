import contextlib
import contextvars
import importlib
import logging
import os
import threading
from collections.abc import Callable, Iterator
from typing import Any

import torch

from simpletuner.helpers.models.qwen4 import QWEN4_FAMILIES

logger = logging.getLogger(__name__)

_REGIONAL_CHECKPOINT_PATCHES = contextvars.ContextVar("regional_checkpoint_dynamo_patches", default=None)

_PREFETCH_ENCODER_LOCK = contextvars.ContextVar("prefetch_encoder_lock", default=None)


def prefetch_encoding_context():
    return _PREFETCH_ENCODER_LOCK.get() or contextlib.nullcontext()


_PEFT_LORA_CUDAGRAPH_PATCHED = False
_PEFT_TE_LORA_CUDAGRAPH_PATCHED = False
_CHECKPOINT_CUDAGRAPH_ISSUE = "https://github.com/pytorch/pytorch/issues/154306"


@torch.compiler.disable
def _clone_outside_compile(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone()


def _coerce_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def dynamo_config_patches(config: Any) -> dict[str, Any]:
    patches: dict[str, Any] = {}
    if _coerce_flag(getattr(config, "dynamo_dynamic", None)):
        patches["capture_dynamic_output_shape_ops"] = True
        patches["force_parameter_static_shapes"] = False
    if (
        getattr(config, "model_family", None) in {"hdit_plus", *QWEN4_FAMILIES}
        and _coerce_flag(getattr(config, "dynamo_use_regional_compilation", False))
        and _effective_dynamo_backend(config) != "no"
    ):
        # HDiT shares a forward across DCA histories. Qwen4 shares one across attention
        # types, n-gram lookups and variable text and media sequence lengths.
        patches["cache_size_limit"] = max(torch._dynamo.config.cache_size_limit, 64)
    elif _normalise_text(getattr(config, "distillation_method", None)) in {"anyflow", "assistant-lora"}:
        # Shared teacher, training and validation forwards need separate grad/mask/adapter variants.
        patches["cache_size_limit"] = max(torch._dynamo.config.cache_size_limit, 32)
    return patches


def _patch_mps_codegen(stack: contextlib.ExitStack, config: Any) -> None:
    from torch._inductor.codegen.mps import MetalOverrides

    # Metal has no unambiguous abs overload for BF16 intermediates in fused kernels.
    original_abs = MetalOverrides.abs

    def metal_abs(value):
        if value.dtype == torch.bfloat16:
            return f"metal::abs(static_cast<float>({value}))"
        return original_abs(value)

    stack.callback(setattr, MetalOverrides, "abs", vars(MetalOverrides)["abs"])
    MetalOverrides.abs = staticmethod(metal_abs)

    if _normalise_text(getattr(config, "dynamo_wrapper", None)) == "python":
        return

    from torch._inductor.codegen.cpp_wrapper_mps import CppWrapperMps

    # PyTorch 2.15 emits Metal shader handles for AOT but omits them from JIT wrappers.
    if "_write_jit_entry_point_signature" not in vars(CppWrapperMps):
        write_signature = CppWrapperMps._write_jit_entry_point_signature

        def write_mps_signature(wrapper):
            wrapper.codegen_additional_funcs()
            write_signature(wrapper)

        CppWrapperMps._write_jit_entry_point_signature = write_mps_signature
        stack.callback(delattr, CppWrapperMps, "_write_jit_entry_point_signature")


@contextlib.contextmanager
def dynamo_config_context(config: Any) -> Iterator[None]:
    patches = dynamo_config_patches(config)
    backend = _effective_dynamo_backend(config)
    if backend == "inductor" and _coerce_flag(getattr(config, "dataloader_prefetch", False)):
        from torch._inductor.loop_body import InterpreterShim

        # FX temporarily patches nn.Module methods process-wide. Trace Inductor's cached graph
        # before the batch prefetch thread can call an eager encoder.
        InterpreterShim._dummy_gm()

    with contextlib.ExitStack() as stack:
        if backend == "inductor" and torch.__version__.split("+")[0] == "2.15.0" and torch.backends.mps.is_available():
            _patch_mps_codegen(stack, config)
        if (
            backend != "no"
            and getattr(config, "model_family", None) == "hdit_plus"
            and _coerce_flag(getattr(config, "dataloader_prefetch", False))
            and _PREFETCH_ENCODER_LOCK.get() is None
        ):
            # FX patches nn.Module process-wide, including during deferred backward compilation.
            lock = threading.RLock()
            token = _PREFETCH_ENCODER_LOCK.set(lock)
            stack.callback(_PREFETCH_ENCODER_LOCK.reset, token)

            def start_trace(*_args):
                lock.acquire()

            def end_trace(*_args):
                lock.release()

            torch._dynamo.on_compile_start(start_trace)
            torch._dynamo.on_compile_end(end_trace)
            stack.callback(torch._dynamo.callback_handler.remove_start_callback, start_trace)
            stack.callback(torch._dynamo.callback_handler.remove_end_callback, end_trace)
        if patches:
            stack.enter_context(torch._dynamo.config.patch(patches))
            if _coerce_flag(getattr(config, "dynamo_use_regional_compilation", False)) and backend != "no":
                token = _REGIONAL_CHECKPOINT_PATCHES.set(patches)
                stack.callback(_REGIONAL_CHECKPOINT_PATCHES.reset, token)
        if backend == "inductor" and getattr(config, "disk_low_threshold", None) not in (
            None,
            "",
            "None",
        ):
            from torch._inductor.runtime.runtime_utils import default_cache_dir

            from simpletuner.helpers.training.disk_space import check_disk_space_for_config

            def check_compile_disk_space(*_args: Any) -> None:
                cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
                if cache is None:
                    cache = default_cache_dir()
                check_disk_space_for_config(config, cache)
                triton_cache = os.environ.get("TRITON_CACHE_DIR")
                if triton_cache is not None:
                    check_disk_space_for_config(config, triton_cache)

            check_compile_disk_space()
            torch._dynamo.on_compile_start(check_compile_disk_space)
            stack.callback(torch._dynamo.callback_handler.remove_start_callback, check_compile_disk_space)
        yield


def regional_checkpoint_function(checkpoint: Callable) -> Callable:
    from simpletuner.helpers.training.sdnq_workarounds import capture_sdnq_allocator_context

    patches = _REGIONAL_CHECKPOINT_PATCHES.get()
    use_allocator = capture_sdnq_allocator_context()
    if not patches and use_allocator is None:
        return checkpoint

    def checkpoint_region(function, *args, **kwargs):
        if torch.compiler.is_compiling():
            return checkpoint(function, *args, **kwargs)

        def run_region(*inputs, **options):
            # Accelerator autograd threads can replay here without the forward context.
            with contextlib.ExitStack() as stack:
                if patches:
                    stack.enter_context(torch._dynamo.config.patch(patches))
                if use_allocator is not None:
                    stack.enter_context(use_allocator())
                return function(*inputs, **options)

        return checkpoint(run_region, *args, **kwargs)

    return checkpoint_region


def run_with_dynamo_config(config: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with dynamo_config_context(config):
        context = contextvars.copy_context()
        return context.run(fn, *args, **kwargs)


def _normalise_text(value: Any) -> str:
    if value is None:
        return ""
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, str):
        value = enum_value
    return str(value).strip().lower().replace("_", "-")


def _effective_dynamo_backend(config: Any) -> str:
    config_backend = _normalise_text(getattr(config, "dynamo_backend", None))
    training_backend = _normalise_text(os.environ.get("TRAINING_DYNAMO_BACKEND"))
    accelerate_backend = _normalise_text(os.environ.get("ACCELERATE_DYNAMO_BACKEND"))
    inactive = {"", "no", "none", "disabled"}
    for backend in (config_backend, training_backend, accelerate_backend):
        if backend not in inactive:
            return backend
    return "no"


def apply_checkpointing_cudagraph_compatibility(config: Any) -> bool:
    backend = _normalise_text(getattr(config, "dynamo_backend", None))
    mode = _normalise_text(getattr(config, "dynamo_mode", None))
    checkpointing = _coerce_flag(getattr(config, "gradient_checkpointing", False))
    if backend != "inductor" or mode not in {"cudagraphs", "reduce-overhead"} or not checkpointing:
        return False

    config.dynamo_mode = "default"
    os.environ["TRAINING_DYNAMO_MODE"] = "default"
    os.environ["ACCELERATE_DYNAMO_MODE"] = "default"
    logger.warning(
        "Activation checkpointing is incompatible with Inductor CUDA Graph mode '%s' due to PyTorch issue %s; "
        "using dynamo_mode='default' while preserving regional compilation.",
        mode,
        _CHECKPOINT_CUDAGRAPH_ISSUE,
    )
    return True


def configure_inductor_wrapper(config: Any) -> str:
    """Apply the selected Inductor runtime wrapper before any graphs compile."""
    configured_wrapper = getattr(config, "dynamo_wrapper", None)
    if not isinstance(configured_wrapper, str):
        configured_wrapper = None
    wrapper = _normalise_text(configured_wrapper) or "cpp"
    if wrapper in {"cpp", "c++"}:
        wrapper = "cpp"
        enabled = True
    elif wrapper == "python":
        enabled = False
    else:
        raise ValueError("--dynamo_wrapper must be either 'cpp' or 'python'.")

    if _effective_dynamo_backend(config) != "inductor":
        return wrapper

    os.environ["TORCHINDUCTOR_CPP_WRAPPER"] = "1" if enabled else "0"
    try:
        inductor_config = importlib.import_module("torch._inductor.config")
        inductor_config.cpp_wrapper = enabled
    except Exception as exc:
        logger.warning("Unable to configure the TorchInductor %s wrapper: %s", wrapper, exc)
    logger.info("TorchInductor wrapper: %s", wrapper)
    return wrapper


def _inductor_cudagraphs_enabled(config: Any = None) -> bool:
    if _effective_dynamo_backend(config) != "inductor":
        return False

    config_mode = _normalise_text(getattr(config, "dynamo_mode", None))
    training_mode = _normalise_text(os.environ.get("TRAINING_DYNAMO_MODE"))
    accelerate_mode = _normalise_text(os.environ.get("ACCELERATE_DYNAMO_MODE"))
    mode = config_mode or training_mode or accelerate_mode

    try:
        import torch._inductor.config as inductor_config
    except ImportError:
        return False
    return bool(getattr(inductor_config.triton, "cudagraphs", False)) or (
        mode in {"cudagraphs", "reduce-overhead"} and bool(getattr(inductor_config.triton, "cudagraph_trees", False))
    )


def patch_peft_lora_for_cudagraphs() -> bool:
    global _PEFT_LORA_CUDAGRAPH_PATCHED
    if _PEFT_LORA_CUDAGRAPH_PATCHED:
        return False

    import peft.tuners.lora.layer as peft_lora_layer

    peft_linear = peft_lora_layer.Linear
    if hasattr(peft_linear, "_simpletuner_original_forward"):
        _PEFT_LORA_CUDAGRAPH_PATCHED = True
        return False

    peft_linear._simpletuner_original_forward = peft_linear.forward
    variant_kwarg_keys = peft_lora_layer.VARIANT_KWARG_KEYS

    def _simpletuner_cudagraph_safe_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self._check_forward_args(x, *args, **kwargs)
        adapter_names = kwargs.pop("adapter_names", None)
        variant_kwargs = {key: kwargs.pop(key, None) for key in variant_kwarg_keys}

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif adapter_names is not None:
            result = self._mixed_batch_forward(x, *args, adapter_names=adapter_names, **variant_kwargs, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            torch_result_dtype = result.dtype

            lora_A_keys = self.lora_A.keys()
            result_cloned = False
            for active_adapter in self.active_adapters:
                if active_adapter not in lora_A_keys:
                    continue

                if not result_cloned:
                    result = _clone_outside_compile(result)
                    result_cloned = True

                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = self._cast_input_dtype(x, lora_A.weight.dtype)
                if active_adapter not in self.lora_variant:
                    result = result + lora_B(lora_A(dropout(x))) * scaling
                else:
                    result = self.lora_variant[active_adapter].forward(
                        self,
                        active_adapter=active_adapter,
                        x=x,
                        result=result,
                        **variant_kwargs,
                        **kwargs,
                    )

            result = result.to(torch_result_dtype)

        return result

    peft_linear.forward = _simpletuner_cudagraph_safe_forward
    _PEFT_LORA_CUDAGRAPH_PATCHED = True
    logger.info("Applied PEFT LoRA CUDAGraph clone workaround for compiled training.")
    return True


def patch_peft_te_lora_for_cudagraphs() -> bool:
    global _PEFT_TE_LORA_CUDAGRAPH_PATCHED
    if _PEFT_TE_LORA_CUDAGRAPH_PATCHED:
        return False

    try:
        import peft.tuners.lora.te as peft_te_lora
    except ImportError:
        return False

    te_linear = peft_te_lora.TeLinear
    if hasattr(te_linear, "_simpletuner_original_forward"):
        _PEFT_TE_LORA_CUDAGRAPH_PATCHED = True
        return False

    te_linear._simpletuner_original_forward = te_linear.forward

    def _simpletuner_cudagraph_safe_te_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self._check_forward_args(x, *args, **kwargs)
        adapter_names = kwargs.pop("adapter_names", None)

        if self.disable_adapters:
            result = self.base_layer(x, *args, **kwargs)
        elif adapter_names is not None:
            raise ValueError(f"{self.__class__.__name__} does not support mixed_batch_forward yet.")
        else:
            result = self.base_layer(x, *args, **kwargs)
            torch_result_dtype = result.dtype

            lora_A_keys = self.lora_A.keys()
            result_cloned = False
            for active_adapter in self.active_adapters:
                if active_adapter not in lora_A_keys:
                    continue

                if not result_cloned:
                    result = _clone_outside_compile(result)
                    result_cloned = True

                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = self._cast_input_dtype(x, lora_A.weight.dtype)
                result = result + lora_B(lora_A(dropout(x))) * scaling

            result = result.to(torch_result_dtype)

        return result

    te_linear.forward = _simpletuner_cudagraph_safe_te_forward
    _PEFT_TE_LORA_CUDAGRAPH_PATCHED = True
    logger.info("Applied PEFT TransformerEngine LoRA CUDAGraph clone workaround for compiled training.")
    return True


def install_cudagraph_workarounds(config: Any) -> bool:
    if not _inductor_cudagraphs_enabled(config):
        return False
    patched = patch_peft_lora_for_cudagraphs()
    patched |= patch_peft_te_lora_for_cudagraphs()
    return patched


def mark_cudagraph_step_begin(config: Any) -> None:
    cudagraphs_enabled = _inductor_cudagraphs_enabled(config)
    if cudagraphs_enabled:
        install_cudagraph_workarounds(config)
    if not getattr(config, "dynamo_backend", None) and not cudagraphs_enabled:
        return
    mark_step_begin = getattr(torch.compiler, "cudagraph_mark_step_begin", None)
    if mark_step_begin is not None:
        mark_step_begin()
