import logging
import os
import sys
from os import environ

from diffusers.utils import is_wandb_available
from torch.version import cuda as cuda_version

from simpletuner.helpers.models.qwen4 import QWEN4_FAMILIES
from simpletuner.helpers.training.attention_backend import AttentionBackendMode
from simpletuner.helpers.training.gradient_checkpointing_interval import supports_activation_prefetch
from simpletuner.helpers.training.multi_process import _get_rank as get_rank
from simpletuner.helpers.training.offloaded_gradient_checkpointer import normalize_activation_offload_pin_memory_max_buckets
from simpletuner.helpers.training.reporting import report_to_contains, report_to_is_disabled

logger = logging.getLogger(__name__)
from simpletuner.helpers.training.multi_process import should_log

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")
from simpletuner.helpers.training.error_handling import validate_deepspeed_compat_from_args


def safety_check(args, accelerator):
    if str(getattr(args, "validation_image_format", "")).lower() == "jxl":
        from simpletuner.helpers.training.validation_images import require_jxl_encoder

        require_jxl_encoder()

    if getattr(args, "distillation_method", None):
        from simpletuner.helpers.distillation.factory import DistillerFactory

        dropout_override = DistillerFactory.adapter_dropout_override(args.distillation_method)
        current_dropout = getattr(args, "lora_dropout", 0.0)
        if dropout_override is not None and current_dropout != dropout_override:
            force_enabled = os.environ.get("SIMPLETUNER_LORA_DROPOUT_FORCE_ENABLED", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            if force_enabled:
                logger.warning(
                    f"Keeping --lora_dropout={current_dropout} for {args.distillation_method} distillation because "
                    "SIMPLETUNER_LORA_DROPOUT_FORCE_ENABLED is set; the reference implementation trains with "
                    f"lora_dropout={dropout_override}."
                )
            else:
                logger.warning(
                    f"{args.distillation_method} distillation reference implementations train adapters with "
                    f"lora_dropout={dropout_override}; overriding --lora_dropout={current_dropout}. Set "
                    "SIMPLETUNER_LORA_DROPOUT_FORCE_ENABLED=1 to keep the configured value. Adapter dropout also "
                    "injects amplified noise into finite-difference distillation targets."
                )
                args.lora_dropout = dropout_override

    if accelerator is not None and accelerator.num_processes > 1:
        # mulit-gpu safety checks & warnings
        if args.model_type == "lora" and args.lora_type == "standard":
            # multi-gpu PEFT checks & warnings
            if args.base_model_precision in ["fp8-quanto"]:
                logger.error(
                    f"{args.base_model_precision} is incompatible with multi-GPU training on PEFT LoRA."
                    " Use LORA_TYPE (--lora_type) lycoris for quantised multi-GPU training of LoKr models in FP8."
                )
                args.base_model_precision = "int8-quanto"

    if report_to_contains(args.report_to, "wandb"):
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")
        import wandb
    if accelerator is not None and (
        hasattr(accelerator.state, "deepspeed_plugin") and accelerator.state.deepspeed_plugin is not None
    ):
        validate_deepspeed_compat_from_args(accelerator, args)
    if args.controlnet:
        if args.model_family not in [
            "sd1x",
            "sd2x",
            "sdxl",
            "flux",
            "pixart_sigma",
            "auraflow",
            "sd3",
            "hidream",
        ]:
            raise ValueError(
                f"ControlNet is not yet supported with {args.model_family} models. Please disable --controlnet, or switch model types."
            )

    if getattr(args, "ramtorch", False) and (getattr(args, "musubi_blocks_to_swap", 0) or 0) > 0:
        logger.error("RamTorch is incompatible with Musubi block swap. Disable --ramtorch or set --musubi_blocks_to_swap=0.")
        sys.exit(1)

    if "lora" in args.model_type and args.train_text_encoder:
        if args.lora_type.lower() == "lycoris":
            logger.error(
                "LyCORIS training is not meant to be combined with --train_text_encoder. It is powerful enough on its own!"
            )
            sys.exit(1)
    if args.user_prompt_library and not os.path.exists(args.user_prompt_library):
        raise FileNotFoundError(
            f"User prompt library not found at {args.user_prompt_library}. Please check the path and try again."
        )

    # optimizer memory limit check for SOAP w/ 24G
    if (
        accelerator is not None
        and accelerator.device.type == "cuda"
        and accelerator.is_main_process
        and cuda_version is not None
    ):
        import subprocess

        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ]
        ).split(
            b"\n"
        )[get_rank()]
        total_memory = int(output.decode().strip()) / 1024
        from math import ceil

        total_memory_gb = ceil(total_memory)
        if total_memory_gb < 32 and total_memory_gb > 16 and args.optimizer == "soap":
            logger.warning(
                f"Your GPU has {total_memory_gb}GB of memory. The SOAP optimiser may require more than this. Setting --accelerator_cache_clear_interval=10 may help to eliminate OOM."
            )
        elif total_memory_gb < 24 and args.optimizer == "soap":
            logger.error(
                f"Your GPU has {total_memory_gb}GB of memory. The SOAP optimiser requires a GPU with at least 24G of memory."
            )
            sys.exit(1)

    if (
        args.model_type != "lora"
        and not args.controlnet
        and args.base_model_precision != "no_change"
        and not args.i_know_what_i_am_doing
    ):
        logger.error(
            f"{args.model_type} tuning is not compatible with quantisation. Please set --base_model_precision to 'no_change' or train LyCORIS/LoRA."
        )
        sys.exit(1)

    if (
        args.model_type != "lora"
        and not args.controlnet
        and getattr(args, "quantization_config", None) not in (None, "", "None")
        and not args.i_know_what_i_am_doing
    ):
        logger.error(
            f"{args.model_type} tuning is not compatible with pipeline quantisation configs. Please clear --quantization_config or train LyCORIS/LoRA."
        )
        sys.exit(1)

    if args.flow_schedule_shift is not None and args.flow_schedule_shift > 0 and args.flow_schedule_auto_shift:
        args.flow_schedule_shift = 0

    if "sageattention" in args.attention_mechanism:
        usage = AttentionBackendMode.from_raw(getattr(args, "sageattention_usage", AttentionBackendMode.INFERENCE))
        args.sageattention_usage = usage
        if usage != AttentionBackendMode.INFERENCE:
            logger.error(
                f"SageAttention usage is set to '{usage.value}' instead of 'inference'. This is not an officially supported configuration, please be sure you understand the implications. It is recommended to set this value to 'inference' for safety."
            )
        if "nf4" in args.base_model_precision:
            logger.error(
                f"{args.base_model_precision} is not supported with SageAttention. Please select from int8 or fp8, or, disable quantisation to use SageAttention."
            )
            sys.exit(1)

    gradient_checkpointing_interval_supported_models = [
        "flux",
        "ace_step",
        "anima",
        "sana",
        "sd3",
        "chroma",
        "auraflow",
        "hunyuanvideo",
        "ernie",
        "cosmos3",
        "mageflow",
        "boogu_image",
        "cosmos",
        "flux2",
        "flux3_image",
        "hdit_plus",
        "hidream",
        "ideogram",
        "kandinsky5_image",
        "kandinsky5_video",
        "kandinsky6_video",
        "krea2",
        "longcat_image",
        "longcat_video",
        "ltxvideo",
        "ltxvideo2",
        "lumina2",
        "moss_image",
        "pixart",
        "minimaxh3",
        *QWEN4_FAMILIES,
        "qwen_image",
        "sanavideo",
        "stable_cascade",
        "wan_s2v",
        "infinitetalk",
        "wan",
        "z_image",
        "zlab_i1",
    ]
    gradient_checkpointing_segment_stride_supported_models = [
        "ace_step",
        "anima",
        "auraflow",
        "boogu_image",
        "chroma",
        "cosmos",
        "cosmos3",
        "ernie",
        "flux",
        "flux2",
        "flux3_image",
        "hdit_plus",
        "hidream",
        "hunyuanvideo",
        "ideogram",
        "kandinsky5_image",
        "kandinsky5_video",
        "kandinsky6_video",
        "krea2",
        "longcat_image",
        "longcat_video",
        "ltxvideo",
        "ltxvideo2",
        "lumina2",
        "mageflow",
        "moss_image",
        "minimaxh3",
        "pixart",
        *QWEN4_FAMILIES,
        "qwen_image",
        "sana",
        "sanavideo",
        "sd3",
        "stable_cascade",
        "wan_s2v",
        "infinitetalk",
        "wan",
        "z_image",
        "zlab_i1",
    ]
    attention_activation_offload_supported_models = [
        "chroma",
        "flux",
        "flux2",
        "hunyuanvideo",
        "kandinsky5-image",
        "kandinsky5-video",
        "kandinsky5_image",
        "kandinsky5_video",
        "kandinsky6_video",
        "krea2",
        "longcat_image",
        "longcat_video",
        "ltxvideo2",
        "mageflow",
        "minimaxh3",
        "moss_image",
        "sd3",
        "wan",
        "z_image",
    ]
    if getattr(args, "gradient_checkpointing_offload_attention", False):
        if args.model_family.lower() not in attention_activation_offload_supported_models:
            raise ValueError(
                "--gradient_checkpointing_offload_attention is only supported on model families with a clean "
                f"attention/FFN checkpointing boundary. Currently supported models: {attention_activation_offload_supported_models}"
            )
    elif getattr(args, "gradient_checkpointing_offload_prefetch", False) and not supports_activation_prefetch(args):
        logger.warning(
            "Disabling activation prefetch. Enable attention offload, Qwen4 CPU checkpointing or Qwen4 intermediate offload."
        )
        args.gradient_checkpointing_offload_prefetch = False
    args.gradient_checkpointing_offload_pin_memory_max_buckets = normalize_activation_offload_pin_memory_max_buckets(
        getattr(args, "gradient_checkpointing_offload_pin_memory_max_buckets", 12)
    )
    if args.gradient_checkpointing_interval == 1:
        args.gradient_checkpointing_interval = None
    if args.gradient_checkpointing_interval is not None:
        if args.model_family.lower() not in gradient_checkpointing_interval_supported_models:
            logger.warning(
                f"Gradient checkpointing interval is not supported with {args.model_family} models. Please disable --gradient_checkpointing_interval by setting it to None, or remove it from your configuration. Currently supported models: {gradient_checkpointing_interval_supported_models}"
            )
            args.gradient_checkpointing_interval = None
        if args.gradient_checkpointing_interval == 0:
            raise ValueError("Gradient checkpointing interval must be greater than 0. Please set it to a positive integer.")
    if getattr(args, "gradient_checkpointing_segment_stride", None) in ("", "None"):
        args.gradient_checkpointing_segment_stride = None
    if getattr(args, "gradient_checkpointing_segment_stride", None) is not None:
        try:
            args.gradient_checkpointing_segment_stride = int(args.gradient_checkpointing_segment_stride)
        except (TypeError, ValueError):
            raise ValueError("Gradient checkpointing segment stride must be a positive integer.")
        if args.model_family.lower() not in gradient_checkpointing_segment_stride_supported_models:
            logger.warning(
                f"Gradient checkpointing segment stride is not supported with {args.model_family} models. "
                f"Currently supported models: {gradient_checkpointing_segment_stride_supported_models}"
            )
            args.gradient_checkpointing_segment_stride = None
        elif args.gradient_checkpointing_segment_stride <= 0:
            raise ValueError("Gradient checkpointing segment stride must be greater than 0.")
        elif args.gradient_checkpointing_interval is None:
            logger.warning(
                "Gradient checkpointing segment stride requires --gradient_checkpointing_interval greater than 1; ignoring segment stride."
            )
            args.gradient_checkpointing_segment_stride = None
        elif args.gradient_checkpointing_segment_stride < args.gradient_checkpointing_interval:
            raise ValueError("Gradient checkpointing segment stride must be at least the checkpointing interval.")

    def _normalize_interval(raw_value, cast):
        if raw_value in (None, "", "None"):
            return None
        try:
            value = cast(raw_value)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    eval_step_interval = _normalize_interval(getattr(args, "eval_steps_interval", None), int)
    eval_epoch_interval = _normalize_interval(getattr(args, "eval_epoch_interval", None), float)
    if report_to_is_disabled(args.report_to) and (eval_step_interval or eval_epoch_interval):
        logger.warning("Evaluation scheduling is set, but no reporting is enabled. Evaluation will not be logged.")
