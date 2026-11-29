import argparse
import ast
import json
import logging
import os
import random
import re
import sys
import time
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from accelerate import InitProcessGroupKwargs
from accelerate.utils import ProjectConfiguration
from huggingface_hub.utils import validate_repo_id

from simpletuner.helpers.configuration.cli_utils import mapping_to_cli_args, normalize_lr_scheduler_value
from simpletuner.helpers.configuration.platform_validation import validate_mps_train_batch_size
from simpletuner.helpers.configuration.template_vars import render_modelspec_comment
from simpletuner.helpers.distillation.common import validate_distillation_text_encoder_training
from simpletuner.helpers.logging import get_logger
from simpletuner.helpers.training.attention_backend import (
    AttentionBackendMode,
    get_kohaku_fa_unavailable_reason,
    get_metal_flash_attention_unavailable_reason,
    is_sageattention_available,
    xformers_compute_capability_error,
)
from simpletuner.helpers.training.multi_process import should_log
from simpletuner.helpers.training.optimizer_param import is_optimizer_deprecated, is_optimizer_grad_fp32
from simpletuner.helpers.training.quantisation import MANUAL_QUANTIZATION_PRESETS, PIPELINE_QUANTIZATION_PRESETS
from simpletuner.helpers.training.reporting import REPORT_TO_CHOICES, normalize_report_to
from simpletuner.helpers.training.sdnq_compile import configure_sdnq_compile_mode
from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.training.timestep_distribution import parse_cubic_spline_weights
from simpletuner.simpletuner_sdk.server.services.field_registry.types import (
    ConfigField,
    FieldType,
    ParserType,
    ValidationRuleType,
)
from simpletuner.simpletuner_sdk.server.utils.paths import resolve_config_path

logger = get_logger("ArgsParser")

if torch.cuda.is_available():
    os.environ["NCCL_SOCKET_NTIMEO"] = "2000000"


def print_on_main_thread(message):
    if should_log():
        print(message)


def info_log(message):
    if should_log():
        logger.info(message)


def warning_log(message):
    if should_log():
        logger.warning(message)


def error_log(message):
    if should_log():
        logger.error(message)


def _configure_tf32(disable_tf32: bool) -> None:
    """Configure TF32/FP32 behavior for CUDA backends."""
    if not torch.cuda.is_available():
        return

    backend_root = getattr(torch, "backends", None)
    if backend_root is None:
        return

    cuda_backend = getattr(backend_root, "cuda", None)
    cudnn_backend = getattr(backend_root, "cudnn", None)
    matmul_backend = getattr(cuda_backend, "matmul", None)
    cudnn_conv_backend = getattr(cudnn_backend, "conv", None)
    cudnn_rnn_backend = getattr(cudnn_backend, "rnn", None)

    supports_precision_overrides = any(
        (
            hasattr(torch, "set_float32_matmul_precision"),
            hasattr(backend_root, "fp32_precision"),
            matmul_backend is not None and hasattr(matmul_backend, "fp32_precision"),
            cudnn_backend is not None and hasattr(cudnn_backend, "fp32_precision"),
        )
    )

    def _set_tf32(enabled: bool) -> None:
        if supports_precision_overrides:
            precision = "tf32" if enabled else "ieee"
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high" if enabled else "highest")
            if hasattr(backend_root, "fp32_precision"):
                backend_root.fp32_precision = precision
            if matmul_backend is not None and hasattr(matmul_backend, "fp32_precision"):
                matmul_backend.fp32_precision = precision
            if cudnn_backend is not None and hasattr(cudnn_backend, "fp32_precision"):
                cudnn_backend.fp32_precision = precision
            for cudnn_op_backend in (cudnn_conv_backend, cudnn_rnn_backend):
                if cudnn_op_backend is not None and hasattr(cudnn_op_backend, "fp32_precision"):
                    cudnn_op_backend.fp32_precision = precision
        else:
            if matmul_backend is not None and hasattr(matmul_backend, "allow_tf32"):
                matmul_backend.allow_tf32 = enabled
            if cudnn_backend is not None and hasattr(cudnn_backend, "allow_tf32"):
                cudnn_backend.allow_tf32 = enabled

    if disable_tf32:
        warning_log("--disable_tf32 is provided, not enabling. Training will potentially be much slower.")
        _set_tf32(False)
    else:
        _set_tf32(True)
        info_log("Enabled NVIDIA TF32 for faster training on Ampere GPUs. Use --disable_tf32 if this causes any problems.")


def _configure_rocm_environment() -> None:
    """Enable ROCm-specific acceleration toggles when running on HIP builds."""
    if not torch.cuda.is_available():
        return
    hip_version = getattr(getattr(torch, "version", None), "hip", None)
    if not hip_version:
        return

    os.environ.setdefault("PYTORCH_TUNABLEOP_ENABLED", "1")

    if "HIPBLASLT_ALLOW_TF32" in os.environ:
        return

    if not _has_mi300_gpu():
        return

    os.environ["HIPBLASLT_ALLOW_TF32"] = "1"


def _has_mi300_gpu() -> bool:
    """Return True when at least one visible device exposes an MI300 (gfx94x) architecture."""
    try:
        device_count = torch.cuda.device_count()
    except Exception:
        device_count = 0

    for index in range(device_count):
        try:
            props = torch.cuda.get_device_properties(index)
        except Exception:
            continue
        if _device_is_mi300(props):
            return True
    return False


def _device_is_mi300(props: Any) -> bool:
    mi300_tokens = ("mi300", "gfx940", "gfx941", "gfx942", "gfx943", "gfx944", "gfx94")
    candidates = (
        str(getattr(props, "gcnArchName", "") or "").lower(),
        str(getattr(props, "name", "") or "").lower(),
    )
    return any(token in candidate for token in mi300_tokens for candidate in candidates)


_ARG_PARSER_CACHE: Optional[argparse.ArgumentParser] = None

BOOL_TRUE_STRINGS = {"1", "true", "yes", "y", "on"}
BOOL_FALSE_STRINGS = {"0", "false", "no", "n", "off"}


def _parse_json_like_option(raw_value, option_name: str):
    """
    Normalize config options that accept rich JSON structures or file references.
    """
    if raw_value in (None, "", "None"):
        return None

    if isinstance(raw_value, (dict, list)):
        return raw_value

    if isinstance(raw_value, str):
        candidate = raw_value.strip()
        if not candidate:
            return None

        if candidate.startswith("{") or candidate.startswith("["):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError as json_error:
                try:
                    return ast.literal_eval(candidate)
                except (ValueError, SyntaxError) as ast_error:
                    raise ValueError(
                        f"Could not parse {option_name} as JSON."
                        f" json.loads error: {json_error}; ast.literal_eval error: {ast_error}"
                    ) from ast_error

        expanded_path = os.path.expanduser(candidate)
        if os.path.isfile(expanded_path):
            try:
                with open(expanded_path, "r", encoding="utf-8") as handle:
                    return json.load(handle)
            except json.JSONDecodeError as file_error:
                raise ValueError(f"Could not load {option_name} from {expanded_path}: {file_error}") from file_error

        return candidate

    return raw_value


def _process_modelspec_comment(value) -> str | None:
    """Process modelspec_comment: handle array, JSON string, env placeholders."""
    return render_modelspec_comment(value)


def _contains_ast_markers(candidate: str) -> bool:
    lowered = candidate.lower()
    return (
        "ast." in candidate
        or "<ast." in candidate
        or "ast object at" in lowered
        or (candidate.strip().startswith("<") and candidate.strip().endswith(">"))
    )


def _normalize_structured_config_option(raw_value, option_name: str):
    """
    Normalize structured CLI options such as webhook_config and publishing_config.

    Returns a list (preserving order) or raises ValueError with a descriptive message.
    """

    if raw_value is None:
        return None

    logger.debug("%s at start = %s (type: %s)", option_name, raw_value, type(raw_value))
    if isinstance(raw_value, (ast.AST, ast.Name, ast.Call, ast.Dict, ast.List, ast.Constant)) or (
        hasattr(raw_value, "__class__") and "ast" in str(type(raw_value))
    ):
        ast_repr = repr(raw_value)
        raise ValueError(
            f"{option_name} is an AST object ({ast_repr}) instead of a JSON string or file path. "
            f"Please check your configuration format."
        )

    if isinstance(raw_value, str):
        import os

        config_str = os.path.expanduser(str(raw_value))
        if config_str.strip() in ("", "None"):
            return None
        if config_str.startswith("{") or config_str.startswith("["):
            if _contains_ast_markers(config_str):
                raise ValueError(f"{option_name} contains AST object patterns instead of valid JSON. Received: {config_str}")

            try:
                parsed_config = json.loads(config_str)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Could not load {option_name} (invalid JSON): {exc}") from exc

            if isinstance(parsed_config, dict):
                return [parsed_config]
            if isinstance(parsed_config, list):
                return parsed_config
            raise ValueError(f"Invalid {option_name} type: {type(parsed_config)}")

        if os.path.isfile(config_str):
            try:
                with open(config_str, "r") as handle:
                    loaded_config = json.load(handle)
            except Exception as exc:
                raise ValueError(f"Could not load {option_name} from file: {exc}") from exc

            if isinstance(loaded_config, dict):
                return [loaded_config]
            if isinstance(loaded_config, list):
                return loaded_config
            raise ValueError(f"Invalid {option_name} type: {type(loaded_config)}")

        raise ValueError(f"Could not find {option_name} file: {config_str}")


def _normalize_lora_target_modules(raw_value, option_name: str):
    """Normalize PEFT LoRA target modules supplied as JSON or JSON file."""
    if raw_value is None:
        return None

    if isinstance(raw_value, (ast.AST, ast.Name, ast.Call, ast.Dict, ast.List, ast.Constant)) or (
        hasattr(raw_value, "__class__") and "ast" in str(type(raw_value))
    ):
        ast_repr = repr(raw_value)
        raise ValueError(
            f"{option_name} is an AST object ({ast_repr}) instead of a JSON string or file path. "
            f"Please check your configuration format."
        )

    def _normalize_list(value):
        if isinstance(value, dict):
            raise ValueError(f"{option_name} must be a JSON array of strings, got {type(value)}")
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{option_name} must be a JSON array of strings, got {type(value)}")
        normalized = []
        for entry in value:
            if entry in (None, "", "None"):
                continue
            if not isinstance(entry, str):
                raise ValueError(f"{option_name} entries must be strings, got {type(entry)}")
            candidate = entry.strip()
            if candidate:
                normalized.append(candidate)
        return normalized or None

    if isinstance(raw_value, str):
        config_str = os.path.expanduser(str(raw_value))
        if config_str in ("", "None"):
            return None
        if config_str.startswith("{") or config_str.startswith("["):
            if _contains_ast_markers(config_str):
                raise ValueError(f"{option_name} contains AST object patterns instead of valid JSON. Received: {config_str}")

            try:
                parsed_config = json.loads(config_str)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Could not load {option_name} (invalid JSON): {exc}") from exc

            return _normalize_list(parsed_config)

        if os.path.isfile(config_str):
            try:
                with open(config_str, "r", encoding="utf-8") as handle:
                    loaded_config = json.load(handle)
            except Exception as exc:
                raise ValueError(f"Could not load {option_name} from file: {exc}") from exc

            return _normalize_list(loaded_config)

        raise ValueError(f"Could not find {option_name} file: {config_str}")

    return _normalize_list(raw_value)

    if isinstance(raw_value, dict):
        return [raw_value]

    if isinstance(raw_value, list):
        return raw_value

    raise ValueError(f"{option_name} must be string, dict, or list, got {type(raw_value)}")


def _normalize_sana_complex_instruction(raw_value):
    """
    Normalize the Sana complex human instruction value so downstream code always receives a list of strings.
    """

    if raw_value in (None, "", "None"):
        return None

    if isinstance(raw_value, (list, tuple)):
        normalized = []
        for entry in raw_value:
            if entry in (None, "", "None"):
                continue
            entry_str = str(entry).strip()
            if entry_str:
                normalized.append(entry_str)
        return normalized or None

    if not isinstance(raw_value, str):
        raise ValueError(f"Unsupported type for sana_complex_human_instruction: {type(raw_value).__name__}")

    candidate = raw_value.strip()
    if not candidate or candidate == "None":
        return None

    expanded_path = os.path.expanduser(candidate)
    if os.path.isfile(expanded_path):
        with open(expanded_path, "r", encoding="utf-8") as handle:
            file_contents = handle.read()
        return _normalize_sana_complex_instruction(file_contents)

    if candidate.startswith("{") or candidate.startswith("["):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as json_error:
            logger.error(f"Could not parse sana_complex_human_instruction as JSON: {json_error}")
            raise
        return _normalize_sana_complex_instruction(parsed)

    instructions = [line.strip() for line in candidate.splitlines() if line.strip()]
    return instructions or [candidate]


def _parse_bool_flag(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    text_value = str(value).strip().lower()
    if text_value in BOOL_TRUE_STRINGS:
        return True
    if text_value in BOOL_FALSE_STRINGS:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def _parse_validation_prompt_library_flag(value):
    try:
        return _parse_bool_flag(value)
    except argparse.ArgumentTypeError:
        text_value = str(value).strip()
        if not text_value:
            return False
        return text_value


def _parse_report_to_arg(value):
    try:
        parsed = normalize_report_to(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if parsed is None:
        raise argparse.ArgumentTypeError("--report_to requires at least one tracker.")
    return parsed


def _extract_choice_values(field: ConfigField) -> List[Any]:
    if not field.choices or field.dynamic_choices:
        return []
    values: List[Any] = []
    for choice in field.choices:
        if isinstance(choice, Mapping):
            values.append(choice.get("value"))
        else:
            values.append(choice)
    return values


def _infer_numeric_type(field: ConfigField, choice_values: List[Any]):
    candidates: List[Any] = []
    default = field.default_value
    if default not in (None, "==SUPPRESS=="):
        candidates.append(default)
    candidates.extend(choice_values)
    for rule in field.validation_rules:
        value = getattr(rule, "value", None)
        if value is not None:
            candidates.append(value)
    for candidate in candidates:
        if isinstance(candidate, float):
            return float
        if isinstance(candidate, str):
            try:
                numeric_value = float(candidate)
            except ValueError:
                continue
            if "." in candidate or "e" in candidate.lower() or not numeric_value.is_integer():
                return float
    return int


def _determine_cli_type(field: ConfigField, choice_values: List[Any]):
    if field.parser_type is not None:
        parser_type_map = {
            ParserType.STRING: str,
            ParserType.INTEGER: int,
            ParserType.FLOAT: float,
            ParserType.BOOLEAN: _parse_bool_flag,
        }
        try:
            return parser_type_map[field.parser_type]
        except KeyError as exc:
            raise ValueError(f"Unsupported parser type override: {field.parser_type}") from exc
    if field.field_type == FieldType.NUMBER:
        return _infer_numeric_type(field, choice_values)
    return str


def _is_required(field: ConfigField) -> bool:
    return any(rule.rule_type == ValidationRuleType.REQUIRED for rule in field.validation_rules)


def _add_argument_from_field(parser: argparse.ArgumentParser, field: ConfigField) -> None:
    choice_values = _extract_choice_values(field)
    cli_choices = [value for value in choice_values if value is not None]
    help_text = field.help_text or getattr(field, "cmd_args_help", "") or field.tooltip
    kwargs: Dict[str, Any] = {}
    option_strings: List[str] = []
    if isinstance(field.arg_name, str):
        option_strings.append(field.arg_name)
    elif isinstance(field.arg_name, (list, tuple)):
        option_strings.extend(field.arg_name)
    else:
        option_strings.append(str(field.arg_name))

    if field.aliases:
        option_strings.extend(field.aliases)

    # Deduplicate while preserving order
    seen_opts = set()
    option_strings = [opt for opt in option_strings if not (opt in seen_opts or seen_opts.add(opt))]

    if help_text:
        kwargs["help"] = help_text
    if _is_required(field):
        kwargs["required"] = True
    if field.field_type == FieldType.CHECKBOX:
        default = field.default_value
        if default == "==SUPPRESS==":
            return
        if default is None:
            default_bool = None
        else:
            default_bool = _parse_bool_flag(default)
        kwargs.update(
            {
                "nargs": "?",
                "const": True,
                "type": (
                    _parse_validation_prompt_library_flag if field.name == "validation_prompt_library" else _parse_bool_flag
                ),
                "default": default_bool,
            }
        )
        parser.add_argument(*option_strings, **kwargs)
        return
    if field.field_type == FieldType.SELECT:
        cli_choices = [str(value) for value in cli_choices]

    if field.name == "report_to":
        kwargs["metavar"] = "{" + ",".join(REPORT_TO_CHOICES) + "}"
        default = field.default_value
        if default is not None:
            kwargs["default"] = str(default)
        kwargs["type"] = _parse_report_to_arg
        parser.add_argument(*option_strings, **kwargs)
        return

    if cli_choices and not field.dynamic_choices:
        kwargs["choices"] = cli_choices
    default = field.default_value
    if field.field_type == FieldType.SELECT and default is not None:
        default = str(default)
    if default is not None:
        kwargs["default"] = default
    kwargs["type"] = _determine_cli_type(field, cli_choices)
    parser.add_argument(*option_strings, **kwargs)


def _populate_parser_from_field_registry(parser: argparse.ArgumentParser) -> None:
    from simpletuner.simpletuner_sdk.server.services.field_registry.registry import field_registry

    seen: set[str] = set()
    for field in field_registry._fields.values():
        arg_name = field.arg_name
        if not arg_name or not arg_name.startswith("--") or arg_name == "--help":
            continue
        if field.default_value == "==SUPPRESS==":
            continue
        if arg_name in seen:
            continue
        seen.add(arg_name)
        _add_argument_from_field(parser, field)


def get_argument_parser():
    global _ARG_PARSER_CACHE
    if _ARG_PARSER_CACHE is not None:
        return _ARG_PARSER_CACHE

    parser = argparse.ArgumentParser(
        description="The following SimpleTuner command-line options are available:",
        exit_on_error=False,
    )
    _populate_parser_from_field_registry(parser)
    _ARG_PARSER_CACHE = parser
    return parser


def get_default_config():
    parser = get_argument_parser()
    default_config = {}
    for action in parser.__dict__["_actions"]:
        if action.dest:
            default_config[action.dest] = action.default

    return default_config


def parse_cmdline_args(input_args=None, exit_on_error: bool = False):
    parser = get_argument_parser()
    args = None
    from simpletuner.helpers.training.state_tracker import StateTracker

    parser_error = None

    def _normalize_model_family(value: str) -> str:
        normalized = (value or "").strip().lower()
        if not normalized:
            return normalized

        try:
            from simpletuner.helpers.models.registry import ModelRegistry

            families = list(ModelRegistry.model_families().keys())
        except Exception:
            return normalized

        if normalized in families:
            return normalized

        return normalized

    legacy_ignore_final_epochs_value = None
    legacy_ignore_final_epochs_ignored = False

    def _normalize_input_args(raw_args):
        nonlocal legacy_ignore_final_epochs_value, legacy_ignore_final_epochs_ignored
        if raw_args is None:
            return None

        strict_epoch_limit_provided = any(
            arg == "--strict_epoch_limit"
            or arg == "--strict-epoch-limit"
            or arg.startswith("--strict_epoch_limit=")
            or arg.startswith("--strict-epoch-limit=")
            for arg in raw_args
        )
        normalized_args = []
        skip_next = False

        for idx, arg in enumerate(raw_args):
            if skip_next:
                skip_next = False
                continue

            if arg.startswith(("--lr_scheduler=", "--lr-scheduler=")):
                prefix, value = arg.split("=", 1)
                normalized_value = normalize_lr_scheduler_value(value)
                normalized_args.append(f"{prefix}={normalized_value}")
                continue

            if arg in ("--lr_scheduler", "--lr-scheduler") and idx + 1 < len(raw_args):
                normalized_args.append(arg)
                normalized_args.append(normalize_lr_scheduler_value(raw_args[idx + 1]))
                skip_next = True
                continue

            if arg.startswith(("--model_family=", "--model-family=")):
                prefix, value = arg.split("=", 1)
                normalized_args.append(f"{prefix}={_normalize_model_family(value)}")
                continue

            if arg in ("--model_family", "--model-family") and idx + 1 < len(raw_args):
                normalized_args.append(arg)
                normalized_args.append(_normalize_model_family(raw_args[idx + 1]))
                skip_next = True
                continue

            if arg.startswith(("--ignore_final_epochs=", "--ignore-final-epochs=")):
                _, value = arg.split("=", 1)
                legacy_ignore_final_epochs_value = _parse_bool_flag(value)
                if strict_epoch_limit_provided:
                    legacy_ignore_final_epochs_ignored = True
                else:
                    normalized_args.append(f"--strict_epoch_limit={not legacy_ignore_final_epochs_value}")
                continue

            if arg in ("--ignore_final_epochs", "--ignore-final-epochs"):
                next_value = None
                if idx + 1 < len(raw_args) and not raw_args[idx + 1].startswith("-"):
                    next_value = raw_args[idx + 1]
                    skip_next = True
                legacy_ignore_final_epochs_value = _parse_bool_flag(next_value)
                if strict_epoch_limit_provided:
                    legacy_ignore_final_epochs_ignored = True
                else:
                    normalized_args.append(f"--strict_epoch_limit={not legacy_ignore_final_epochs_value}")
                continue

            normalized_args.append(arg)

        return normalized_args

    parser_error_traceback = None
    try:
        normalized_args = _normalize_input_args(input_args)
        args = parser.parse_args(normalized_args, namespace=argparse.Namespace(validation_num_inference_steps=None))
        if args.validation_num_inference_steps is None:
            if args.model_family == "minimaxh3" and args.model_flavour == "h3_image":
                args.validation_num_inference_steps = 6
            else:
                args.validation_num_inference_steps = parser.get_default("validation_num_inference_steps")
    except Exception:  # pragma: no cover - parser handles errors consistently
        parser_error = sys.exc_info()[1]
        import traceback

        parser_error_traceback = traceback.format_exc()
        logger.error(f"Could not parse input: {input_args}")
        logger.error(parser_error_traceback)
        webhook_handler = StateTracker.get_webhook_handler()
        if webhook_handler is not None:
            try:
                logger.info(f"Sending error message to webhook: {webhook_handler.webhook_url}")
                # Sanitize error message - don't expose raw args in webhook
                webhook_handler.send(
                    message="Command Line Argument Error: Failed to parse command line arguments. Please check the server logs for details.",
                    message_level="error",
                )
            except Exception as exc:
                logger.error(f"Failed to send webhook error message: {exc}")
            logger.error(f"Argument parsing failed for input: {input_args}")
        else:
            logger.error("No webhook handler available to send error message.")

    if args is None and exit_on_error:
        error_detail = parser_error_traceback or str(parser_error) if parser_error else "unknown parsing error"
        raise ValueError(f"Could not parse command line arguments:\n{error_detail}")

    if args is None:
        return None

    if legacy_ignore_final_epochs_value is not None:
        if legacy_ignore_final_epochs_ignored:
            warning_log(
                "The option --ignore_final_epochs has been replaced with --strict_epoch_limit. "
                "Ignoring --ignore_final_epochs because --strict_epoch_limit was also provided."
            )
        else:
            warning_log(
                "The option --ignore_final_epochs has been replaced with --strict_epoch_limit. "
                f"Using --strict_epoch_limit={not legacy_ignore_final_epochs_value}."
            )

    if hasattr(args, "lr_scheduler"):
        normalized_lr_scheduler = normalize_lr_scheduler_value(
            getattr(args, "lr_scheduler", None),
            getattr(args, "lr_warmup_steps", None),
        )
        if normalized_lr_scheduler != getattr(args, "lr_scheduler", None):
            args.lr_scheduler = normalized_lr_scheduler

    if args.controlnet_custom_config is not None and type(args.controlnet_custom_config) is str:
        if args.controlnet_custom_config.startswith("{"):
            try:
                args.controlnet_custom_config = ast.literal_eval(args.controlnet_custom_config)
            except Exception as e:
                logger.error(f"Could not load controlnet_custom_config: {e}")
                raise
    if args.webhook_config is not None:
        try:
            args.webhook_config = _normalize_structured_config_option(args.webhook_config, "webhook_config")
        except ValueError as exc:
            logger.error(str(exc))
            raise

    if getattr(args, "publishing_config", None) is not None:
        try:
            args.publishing_config = _normalize_structured_config_option(args.publishing_config, "publishing_config")
        except ValueError as exc:
            logger.error(str(exc))
            raise

    if getattr(args, "hf_dataset_token_names", None):
        from simpletuner.helpers.data_backend.hub_credentials import token_names

        args.hf_dataset_token_names = list(token_names(args.hf_dataset_token_names))

    if getattr(args, "model_card_base_model", None):
        validate_repo_id(args.model_card_base_model)

    if isinstance(getattr(args, "post_checkpoint_script", None), str):
        candidate = args.post_checkpoint_script.strip()
        args.post_checkpoint_script = candidate or None

    if isinstance(getattr(args, "post_upload_script", None), str):
        candidate = args.post_upload_script.strip()
        args.post_upload_script = candidate or None

    if hasattr(args, "modelspec_comment"):
        args.modelspec_comment = _process_modelspec_comment(args.modelspec_comment)

    validate_distillation_text_encoder_training(
        getattr(args, "distillation_method", None),
        bool(getattr(args, "train_text_encoder", False)),
    )

    if hasattr(args, "flow_timesteps_mode"):
        flow_timesteps_mode = str(getattr(args, "flow_timesteps_mode", "fixed-list") or "fixed-list").replace("_", "-")
        if flow_timesteps_mode not in {"fixed-list", "round-robin"}:
            raise ValueError("--flow_timesteps_mode must be either 'fixed-list' or 'round-robin'.")
        args.flow_timesteps_mode = flow_timesteps_mode

    if args.tread_config is not None and type(args.tread_config) is str:
        if args.tread_config.startswith("{"):
            try:
                args.tread_config = ast.literal_eval(args.tread_config)
            except Exception as e:
                logger.error(f"Could not load tread_config: {e}")
                raise

    if getattr(args, "diffusion_blocks_config", None) is not None:
        try:
            args.diffusion_blocks_config = _parse_json_like_option(args.diffusion_blocks_config, "diffusion_blocks_config")
        except ValueError as exc:
            logger.error(str(exc))
            raise
        if not isinstance(args.diffusion_blocks_config, dict):
            raise ValueError("diffusion_blocks_config must be a JSON object or a path to a JSON object.")

    if args.sla_config is not None and isinstance(args.sla_config, str):
        candidate = args.sla_config.strip()
        if candidate.startswith("{"):
            try:
                args.sla_config = ast.literal_eval(candidate)
            except Exception as e:
                logger.error(f"Could not load sla_config: {e}")
                raise

    if args.optimizer == "adam_bfloat16" and args.mixed_precision != "bf16":
        if not torch.backends.mps.is_available():
            raise ValueError("You cannot use --adam_bfloat16 without --mixed_precision=bf16.")

    if args.mixed_precision == "fp8" and not torch.cuda.is_available():
        raise ValueError("You cannot use --mixed_precision=fp8 without a CUDA device. Please use bf16 instead.")

    if hasattr(args, "quantization_config"):
        try:
            args.quantization_config = _parse_json_like_option(args.quantization_config, "quantization_config")
        except ValueError as exc:
            logger.error(str(exc))
            raise
        if isinstance(args.quantization_config, list):
            raise ValueError("quantization_config must be a JSON object, not a list.")
        if isinstance(args.quantization_config, str) and args.quantization_config not in (None, ""):
            raise ValueError(
                "quantization_config must be JSON or a file path to a JSON object. "
                f"Received a raw string instead: {args.quantization_config}"
            )

    sdnq_list_options = ("sdnq_modules_to_not_convert", "sdnq_modules_to_not_use_matmul")
    for option_name in sdnq_list_options:
        if hasattr(args, option_name):
            value = getattr(args, option_name)
            parsed = _parse_json_like_option(value, option_name)
            if parsed in (None, "", "None"):
                setattr(args, option_name, None)
            elif isinstance(parsed, str):
                setattr(args, option_name, [entry.strip() for entry in parsed.split(",") if entry.strip()])
            elif isinstance(parsed, list) and all(isinstance(entry, str) for entry in parsed):
                setattr(args, option_name, parsed)
            else:
                raise ValueError(f"{option_name} must be a JSON array of strings or a comma-separated string.")

    sdnq_dict_options = ("sdnq_modules_dtype_dict", "sdnq_modules_quant_config")
    for option_name in sdnq_dict_options:
        if hasattr(args, option_name):
            parsed = _parse_json_like_option(getattr(args, option_name), option_name)
            if parsed in (None, "", "None"):
                setattr(args, option_name, None)
            elif isinstance(parsed, dict):
                setattr(args, option_name, parsed)
            else:
                raise ValueError(f"{option_name} must be a JSON object or a path to a JSON object.")

    configure_sdnq_compile_mode(getattr(args, "sdnq_compile_mode", "auto"))

    manual_quant_precisions = set(MANUAL_QUANTIZATION_PRESETS)
    pipeline_quant_precisions = set(PIPELINE_QUANTIZATION_PRESETS)
    manual_only_precisions = manual_quant_precisions - pipeline_quant_precisions
    quantization_precisions = manual_quant_precisions | pipeline_quant_precisions
    if (
        getattr(args, "model_family", None) == "boogu_image"
        and str(getattr(args, "model_flavour", "")).endswith("-fp8")
        and getattr(args, "base_model_precision", "no_change") == "no_change"
    ):
        args.base_model_precision = "fp8-torchao"
        args.quantize_via = "accelerator"
    base_precision = getattr(args, "base_model_precision", "no_change")
    if args.adapter_model_precision == "fp32":
        if args.model_type != "lora":
            raise ValueError("adapter_model_precision=fp32 requires model_type=lora.")
        if args.optimizer == "adamw_bf16":
            raise ValueError(
                "adapter_model_precision=fp32 is incompatible with adamw_bf16. Use torch-adamw or optimi-adamw."
            )
    model_path = str(getattr(args, "pretrained_model_name_or_path", "") or "")
    is_gguf_checkpoint = model_path.endswith(".gguf")
    quantize_via_pipeline = getattr(args, "quantize_via", "accelerator") == "pipeline"

    if args.quantization_config is not None and args.model_type != "lora":
        raise ValueError("quantization_config is only supported for LoRA training.")

    if quantize_via_pipeline and base_precision in manual_only_precisions:
        raise ValueError(
            f"quantize_via=pipeline cannot be combined with base_model_precision '{base_precision}'. "
            "Use a Diffusers-compatible preset such as nf4-bnb or int4-torchao, or provide a pipeline quantization_config."
        )

    if quantize_via_pipeline:
        for idx in range(1, 5):
            te_precision = getattr(args, f"text_encoder_{idx}_precision", None)
            if te_precision in manual_only_precisions:
                raise ValueError(
                    f"quantize_via=pipeline cannot be combined with manual text encoder quantization ({te_precision}). "
                    "Provide a pipeline quantization_config entry for text encoders instead."
                )

    if quantize_via_pipeline and not (
        base_precision in pipeline_quant_precisions
        or base_precision == "no_change"
        or args.quantization_config is not None
        or is_gguf_checkpoint
    ):
        raise ValueError(
            "quantize_via=pipeline requires a pipeline-capable base_model_precision, a quantization_config, or a GGUF checkpoint."
        )

    if base_precision in pipeline_quant_precisions:
        for idx in range(1, 5):
            te_precision = getattr(args, f"text_encoder_{idx}_precision", None)
            if te_precision in manual_only_precisions:
                raise ValueError(
                    f"base_model_precision '{base_precision}' cannot be combined with manual text encoder quantization ({te_precision}). "
                    "Use pipeline presets for text encoders or disable manual quantization."
                )
    if (
        args.quantization_config is not None
        and base_precision not in pipeline_quant_precisions
        and base_precision != "no_change"
    ):
        raise ValueError(
            "quantization_config is intended for pipeline-backed quantization. "
            f"Set base_model_precision to a pipeline preset ({', '.join(sorted(pipeline_quant_precisions))}) or 'no_change'."
        )
    if args.quantization_config is not None:
        for idx in range(1, 5):
            te_precision = getattr(args, f"text_encoder_{idx}_precision", None)
            if te_precision in quantization_precisions:
                raise ValueError(
                    "quantization_config should include any text encoder quantization settings. "
                    f"Text encoder precision '{te_precision}' is not supported alongside quantization_config."
                )

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.seed is not None:
        if args.seed == 0:
            # the current time should be used if value is zero, providing a rolling seed.
            args.seed = int(time.time())
        elif args.seed == -1:
            # more random seed if value is -1, it will be very different on each startup.
            args.seed = int(random.randint(0, 2**30))

    if args.cache_dir is None or args.cache_dir == "":
        args.cache_dir = os.path.join(args.output_dir, "cache")

    is_deepfloyd = args.model_family == "deepfloyd"

    if args.maximum_image_size is not None and not args.target_downsample_size:
        raise ValueError("When providing --maximum_image_size, you must also provide a value for --target_downsample_size.")
    if (
        args.maximum_image_size is not None
        and args.resolution_type == "area"
        and args.maximum_image_size > 5
        and not os.environ.get("SIMPLETUNER_MAXIMUM_IMAGE_SIZE_OVERRIDE", False)
    ):
        raise ValueError(
            f"When using --resolution_type=area, --maximum_image_size must be less than 5 megapixels. You may have accidentally entered {args.maximum_image_size} pixels, instead of megapixels."
        )
    elif (
        args.maximum_image_size is not None
        and args.resolution_type == "pixel"
        and args.maximum_image_size < 512
        and not is_deepfloyd
    ):
        raise ValueError(
            f"When using --resolution_type=pixel, --maximum_image_size must be at least 512 pixels. You may have accidentally entered {args.maximum_image_size} megapixels, instead of pixels."
        )
    if (
        args.target_downsample_size is not None
        and args.resolution_type == "area"
        and args.target_downsample_size > 5
        and not os.environ.get("SIMPLETUNER_MAXIMUM_IMAGE_SIZE_OVERRIDE", False)
    ):
        raise ValueError(
            f"When using --resolution_type=area, --target_downsample_size must be less than 5 megapixels. You may have accidentally entered {args.target_downsample_size} pixels, instead of megapixels."
        )
    elif (
        args.target_downsample_size is not None
        and args.resolution_type == "pixel"
        and args.target_downsample_size < 512
        and not is_deepfloyd
    ):
        raise ValueError(
            f"When using --resolution_type=pixel, --target_downsample_size must be at least 512 pixels. You may have accidentally entered {args.target_downsample_size} megapixels, instead of pixels."
        )

    model_is_bf16 = (
        base_precision == "no_change" and (args.mixed_precision == "bf16" or torch.backends.mps.is_available())
    ) or (base_precision != "no_change" and args.base_model_default_dtype == "bf16")
    model_is_quantized = base_precision != "no_change" or args.quantization_config is not None or is_gguf_checkpoint
    if model_is_quantized and args.mixed_precision == "fp8" and base_precision != "fp8-torchao":
        raise ValueError(
            "You cannot use --mixed_precision=fp8 with a quantized base model. Please use bf16 or remove base_model_precision option from your configuration."
        )
    # check optimiser validity
    chosen_optimizer = args.optimizer
    is_optimizer_deprecated(chosen_optimizer)
    from simpletuner.helpers.training.optimizer_param import optimizer_parameters

    optimizer_cls, optimizer_details = optimizer_parameters(chosen_optimizer, args)
    using_bf16_optimizer = optimizer_details.get("default_settings", {}).get("precision") in ["any", "bf16"]
    if using_bf16_optimizer and not model_is_bf16:
        raise ValueError(f"Model is not using bf16 precision, but the optimizer {chosen_optimizer} requires it.")
    if is_optimizer_grad_fp32(args.optimizer):
        warning_log("Using an optimizer that requires fp32 gradients. Training will potentially run more slowly.")
        if args.gradient_precision != "fp32":
            args.gradient_precision = "fp32"
    else:
        if args.gradient_precision == "fp32":
            args.gradient_precision = "unmodified"

    if torch.backends.mps.is_available():
        if args.model_family.lower() not in ["sd3", "flux", "legacy"] and not args.unet_attention_slice:
            warning_log("MPS may benefit from the use of --unet_attention_slice for memory savings at the cost of speed.")
        validate_mps_train_batch_size(args.train_batch_size)

        if args.quantize_via == "accelerator":
            args.quantize_via = "cpu"

    if args.max_train_steps is not None and args.max_train_steps > 0 and args.num_train_epochs > 0:
        raise ValueError("When using --max_train_steps (MAX_NUM_STEPS), you must set --num_train_epochs (NUM_EPOCHS) to 0.")

    if (
        args.pretrained_vae_model_name_or_path is not None
        # currently these are the only models we have using the SDXL VAE.
        and args.model_family not in ["sdxl", "pixart_sigma", "kolors"]
        and "sdxl" in args.pretrained_vae_model_name_or_path
        and not is_deepfloyd
    ):
        warning_log(
            f"The VAE model {args.pretrained_vae_model_name_or_path} is not compatible. Please use a compatible VAE to eliminate this warning. The baked-in VAE will be used, instead."
        )
        args.pretrained_vae_model_name_or_path = None
    if args.pretrained_vae_model_name_or_path == "" or args.pretrained_vae_model_name_or_path == "''":
        args.pretrained_vae_model_name_or_path = None

    if not is_deepfloyd:
        info_log(f"VAE Model: {args.pretrained_vae_model_name_or_path or args.pretrained_model_name_or_path}")
        info_log(f"Default VAE Cache location: {args.cache_dir_vae}")
        info_log(f"Text Cache location: {args.cache_dir_text}")

    else:
        deepfloyd_pixel_alignment = 8
        if args.aspect_bucket_alignment != deepfloyd_pixel_alignment:
            warning_log(
                f"Overriding aspect bucket alignment pixel interval to {deepfloyd_pixel_alignment}px instead of {args.aspect_bucket_alignment}px."
            )
            args.aspect_bucket_alignment = deepfloyd_pixel_alignment

    if is_deepfloyd and (args.model_flavour or "").startswith("ii-") and args.resolution < 256:
        warning_log("DeepFloyd Stage II requires a resolution of at least 256. Setting to 256.")
        args.resolution = 256
        args.aspect_bucket_alignment = 64
        args.resolution_type = "pixel"

    validation_resolution_is_float = False
    if "." in str(args.validation_resolution):
        try:
            # this makes handling for int() conversion easier later.
            args.validation_resolution = float(args.validation_resolution)
            validation_resolution_is_float = True
        except ValueError:
            pass
    validation_resolution_is_digit = False
    try:
        int(args.validation_resolution)
        validation_resolution_is_digit = True
    except ValueError:
        pass

    if (
        (validation_resolution_is_digit or validation_resolution_is_float)
        and int(args.validation_resolution) < 128
        and not is_deepfloyd
    ):
        # Convert from megapixels to pixels:
        log_msg = f"It seems that --validation_resolution was given in megapixels ({args.validation_resolution}). Converting to pixel measurement:"
        if int(args.validation_resolution) == 1:
            args.validation_resolution = 1024
        else:
            args.validation_resolution = int(int(args.validation_resolution) * 1e3)
            # Make it divisible by 8:
            args.validation_resolution = int(int(args.validation_resolution) / 8) * 8
        info_log(f"{log_msg} {int(args.validation_resolution)}px")
    if args.timestep_bias_portion < 0.0 or args.timestep_bias_portion > 1.0:
        raise ValueError("Timestep bias portion must be between 0.0 and 1.0.")

    cubic_schedule_weights = parse_cubic_spline_weights(getattr(args, "flow_cubic_schedule_weights", None))
    if cubic_schedule_weights is not None:
        conflicting_schedules = []
        if args.flow_use_uniform_schedule:
            conflicting_schedules.append("--flow_use_uniform_schedule")
        if args.flow_use_beta_schedule:
            conflicting_schedules.append("--flow_use_beta_schedule")
        if args.flux_fast_schedule:
            conflicting_schedules.append("--flux_fast_schedule")
        if getattr(args, "flow_custom_timesteps", None) not in (None, "", "None"):
            conflicting_schedules.append("--flow_custom_timesteps")
        if conflicting_schedules:
            raise ValueError(
                "--flow_cubic_schedule_weights cannot be combined with " + ", ".join(conflicting_schedules) + "."
            )
        args.flow_cubic_schedule_weights = list(cubic_schedule_weights)

    if args.metadata_update_interval < 60:
        raise ValueError("Metadata update interval must be at least 60 seconds.")

    args.vae_path = (
        args.pretrained_model_name_or_path
        if args.pretrained_vae_model_name_or_path is None
        else args.pretrained_vae_model_name_or_path
    )

    if args.use_ema and args.ema_cpu_only:
        args.ema_device = "cpu"

    if (args.optimizer_beta1 is not None and args.optimizer_beta2 is None) or (
        args.optimizer_beta1 is None and args.optimizer_beta2 is not None
    ):
        raise ValueError("Both --optimizer_beta1 and --optimizer_beta2 should be provided.")

    if args.gradient_checkpointing:
        # enable torch compile w/ activation checkpointing :[ slows us down.
        torch._dynamo.config.optimize_ddp = False

    args.logging_dir = os.path.join(args.output_dir, args.logging_dir)
    args.accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=args.logging_dir)
    # Create the custom configuration
    process_group_timeout_raw = os.environ.get("SIMPLETUNER_PROCESS_GROUP_TIMEOUT_SECONDS", "5400")
    try:
        process_group_timeout = int(process_group_timeout_raw)
    except ValueError as exc:
        raise ValueError(
            "SIMPLETUNER_PROCESS_GROUP_TIMEOUT_SECONDS must be a positive integer; "
            f"received {process_group_timeout_raw!r}."
        ) from exc
    if process_group_timeout < 1:
        raise ValueError("SIMPLETUNER_PROCESS_GROUP_TIMEOUT_SECONDS must be a positive integer.")
    args.process_group_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=process_group_timeout))

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    _configure_tf32(disable_tf32=args.disable_tf32)
    _configure_rocm_environment()

    args.is_quantized = bool(model_is_quantized and "lora" in str(args.model_type))
    args.weight_dtype = (
        torch.bfloat16
        if (args.mixed_precision == "bf16" or (args.base_model_default_dtype == "bf16" and args.is_quantized))
        else torch.float16 if args.mixed_precision == "fp16" else torch.float32
    )
    args.disable_accelerator = os.environ.get("SIMPLETUNER_DISABLE_ACCELERATOR", False)

    if "lycoris" == args.lora_type.lower():
        from lycoris import create_lycoris

        if args.lycoris_config is None:
            raise ValueError(
                "--lora_type=lycoris requires you to add a JSON " + "configuration file location with --lycoris_config"
            )
        # Use resolve_config_path for safe path resolution
        resolved_lycoris_path = None
        try:
            resolved_candidate = resolve_config_path(
                args.lycoris_config,
                config_dir=StateTracker.get_config_path(),
                check_cwd_first=True,
            )
            if resolved_candidate is not None:
                resolved_lycoris_path = resolved_candidate
        except Exception as e:
            logger.warning(f"Error resolving lycoris config path: {e}")

        if resolved_lycoris_path is None:
            # If resolution failed, check if it's a valid path within allowed directories
            expanded_candidate = os.path.expanduser(args.lycoris_config)
            if os.path.isabs(expanded_candidate):
                # For absolute paths, ensure they're within config directory only (security fix)
                try:
                    abs_path = Path(expanded_candidate).resolve(strict=True)
                    config_dir = Path(StateTracker.get_config_path()).resolve()

                    # Only allow paths within config directory for security
                    if abs_path.is_relative_to(config_dir):
                        resolved_lycoris_path = abs_path
                    else:
                        raise ValueError(
                            f"Lycoris config path '{args.lycoris_config}' is outside allowed directory. "
                            f"Must be within: {config_dir}"
                        )
                except (ValueError, FileNotFoundError, RuntimeError) as e:
                    raise ValueError(
                        f"Lycoris config path '{args.lycoris_config}' is invalid or outside allowed directory. "
                        f"Must be within: {StateTracker.get_config_path()}. Error: {e}"
                    )
            else:
                # For relative paths, try to resolve within config directory
                config_dir = Path(StateTracker.get_config_path())
                candidate = config_dir / expanded_candidate
                if candidate.exists() and candidate.is_file():
                    resolved_lycoris_path = candidate.resolve()
                else:
                    raise ValueError(f"Could not find lycoris config at '{args.lycoris_config}'. " f"Looked in: {candidate}")

        if resolved_lycoris_path is not None:
            args.lycoris_config = str(resolved_lycoris_path)

        # is it readable?
        lycoris_path_to_check = os.path.expanduser(str(args.lycoris_config))
        if not os.path.isfile(lycoris_path_to_check) or not os.access(lycoris_path_to_check, os.R_OK):
            raise ValueError(f"Could not find the JSON configuration file at '{args.lycoris_config}'")
        import json

        args.lycoris_config = lycoris_path_to_check
        with open(lycoris_path_to_check, "r") as f:
            lycoris_config = json.load(f)
        assert lycoris_config is not None, "lycoris_config could not be parsed as JSON"
        assert "algo" in lycoris_config, "lycoris_config JSON must contain algo key"
        assert "multiplier" in lycoris_config, "lycoris_config JSON must contain multiplier key"
        if "full_matrix" not in lycoris_config or lycoris_config.get("full_matrix") is not True:
            assert (
                "linear_dim" in lycoris_config
            ), "lycoris_config JSON must contain linear_dim key if full_matrix is not set."
        assert "linear_alpha" in lycoris_config, "lycoris_config JSON must contain linear_alpha key"

    elif "standard" == args.lora_type.lower():
        if hasattr(args, "lora_init_type") and args.lora_init_type is not None:
            if torch.backends.mps.is_available() and args.lora_init_type == "loftq":
                error_log("Apple MPS cannot make use of LoftQ initialisation. Overriding to 'default'.")
            elif args.is_quantized and args.lora_init_type == "loftq":
                error_log("LoftQ initialisation is not supported with quantised models. Overriding to 'default'.")
            else:
                args.lora_initialisation_style = args.lora_init_type if args.lora_init_type != "default" else True
        if args.use_dora:
            if "quanto" in args.base_model_precision:
                error_log("Quanto does not yet support DoRA training in PEFT. Disabling DoRA. 😴")
                args.use_dora = False
            else:
                warning_log("DoRA support is experimental and not very thoroughly tested.")
                args.lora_initialisation_style = "default"

    if getattr(args, "peft_lora_target_modules", None) is not None:
        try:
            args.peft_lora_target_modules = _normalize_lora_target_modules(
                args.peft_lora_target_modules,
                "peft_lora_target_modules",
            )
        except ValueError as exc:
            logger.error(str(exc))
            raise

    if args.distillation_config is not None:
        try:
            args.distillation_config = _parse_json_like_option(args.distillation_config, "distillation_config")
        except ValueError as parse_error:
            logger.error(str(parse_error))
            raise

    if hasattr(args, "deepspeed_config"):
        try:
            args.deepspeed_config = _parse_json_like_option(args.deepspeed_config, "deepspeed_config")
        except ValueError as parse_error:
            logger.error(str(parse_error))
            raise

    if getattr(args, "fsdp_enable", False):
        if args.deepspeed_config not in (None, "", "None", False):
            raise ValueError("Cannot enable FSDP when a DeepSpeed configuration is also provided.")

        try:
            args.fsdp_version = int(args.fsdp_version)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid --fsdp_version value: {args.fsdp_version}")

        if args.fsdp_version not in (1, 2):
            raise ValueError("--fsdp_version must be either 1 or 2.")
        if args.fsdp_version == 1:
            warning_log("FSDP v1 is deprecated. Please prefer --fsdp_version=2 for DTensor-based FSDP.")

        state_dict_type = str(args.fsdp_state_dict_type or "").strip().upper()
        if state_dict_type == "":
            state_dict_type = "SHARDED_STATE_DICT"
        valid_state_dict_types = {"SHARDED_STATE_DICT", "FULL_STATE_DICT"}
        if state_dict_type not in valid_state_dict_types:
            raise ValueError(
                f"Invalid --fsdp_state_dict_type '{args.fsdp_state_dict_type}'. "
                f"Expected one of {sorted(valid_state_dict_types)}."
            )
        args.fsdp_state_dict_type = state_dict_type

        auto_wrap_policy = str(args.fsdp_auto_wrap_policy or "").strip().upper()
        auto_wrap_mapping = {
            "TRANSFORMER_BASED_WRAP": "transformer_based_wrap",
            "SIZE_BASED_WRAP": "size_based_wrap",
            "NO_WRAP": "no_wrap",
            "NONE": None,
        }
        if auto_wrap_policy in auto_wrap_mapping:
            args.fsdp_auto_wrap_policy = auto_wrap_mapping[auto_wrap_policy]
        elif auto_wrap_policy:
            # Allow custom callables configured via dotted path without transformation.
            args.fsdp_auto_wrap_policy = args.fsdp_auto_wrap_policy
        else:
            args.fsdp_auto_wrap_policy = "transformer_based_wrap"

        transformer_cls = args.fsdp_transformer_layer_cls_to_wrap
        if transformer_cls in (None, "", "None"):
            args.fsdp_transformer_layer_cls_to_wrap = None
        else:
            if isinstance(transformer_cls, (list, tuple)):
                values = [str(entry).strip() for entry in transformer_cls]
            else:
                values = [entry.strip() for entry in str(transformer_cls).split(",")]
            filtered_values = [entry for entry in values if entry]
            args.fsdp_transformer_layer_cls_to_wrap = filtered_values or None
            info_log(f"FSDP transformer layer classes to wrap: {args.fsdp_transformer_layer_cls_to_wrap}")

        fsdp_quantized_precision_fields = ["base_model_precision"] + [f"text_encoder_{idx}_precision" for idx in range(1, 5)]
        fsdp_quanto_fields = [
            field for field in fsdp_quantized_precision_fields if "quanto" in str(getattr(args, field, "") or "").lower()
        ]
        if args.fsdp_version == 2 and fsdp_quanto_fields:
            field_list = ", ".join(fsdp_quanto_fields)
            raise ValueError(
                "FSDP v2 uses DTensor-sharded parameters, but Quanto kernels do not register DTensor sharding "
                f"strategies. Disable Quanto precision for FSDP v2 runs ({field_list}), or use non-FSDP LoRA training."
            )
        if args.fsdp_version == 2 and getattr(args, "fsdp_cpu_offload", False):
            optimizer_name = str(getattr(args, "optimizer", "") or "").lower()
            uses_optimi_gradient_release = bool(getattr(args, "optimizer_release_gradients", False)) and (
                "optimi" in optimizer_name
            )
            uses_torchao_cpu_offload_optimizer = (
                str(getattr(args, "optimizer_cpu_offload_method", "") or "").lower() == "torchao"
            )
            if uses_optimi_gradient_release or uses_torchao_cpu_offload_optimizer:
                raise ValueError(
                    "FSDP v2 CPU parameter offload is not compatible with post-accumulate gradient hook based "
                    "optimizer paths. Disable --fsdp_cpu_offload, --optimizer_release_gradients, or "
                    "--optimizer_cpu_offload_method=torchao."
                )
    else:
        # When FSDP is disabled, normalise auxiliary options so downstream logic can rely on None/False.
        args.fsdp_transformer_layer_cls_to_wrap = None

    if not args.data_backend_config:
        from simpletuner.helpers.training.state_tracker import StateTracker

        args.data_backend_config = os.path.join(StateTracker.get_config_path(), "multidatabackend.json")
        warning_log(f"No data backend config provided. Using default config at {args.data_backend_config}.")

    if args.validation_num_video_frames is not None and args.validation_num_video_frames < 1:
        raise ValueError("validation_num_video_frames must be at least 1.")

    for option_name in ("validate_after_step", "validate_after_epoch"):
        value = getattr(args, option_name, None)
        if value is None:
            continue
        if value < 0:
            raise ValueError(f"--{option_name} must be greater than or equal to 0.")

    # Check if we have a valid gradient accumulation steps.
    if args.gradient_accumulation_steps < 1:
        raise ValueError(
            f"Invalid gradient_accumulation_steps parameter: {args.gradient_accumulation_steps}, should be >= 1"
        )

    ramtorch_enabled = bool(getattr(args, "ramtorch", False))
    ramtorch_targets = getattr(args, "ramtorch_target_modules", None)
    if ramtorch_targets in (None, "", "None"):
        args.ramtorch_target_modules = None
    elif isinstance(ramtorch_targets, (list, tuple)):
        normalized_targets = [str(entry).strip() for entry in ramtorch_targets if str(entry).strip()]
        args.ramtorch_target_modules = normalized_targets or None
    else:
        normalized_targets = [entry.strip() for entry in str(ramtorch_targets).split(",") if entry.strip()]
        args.ramtorch_target_modules = normalized_targets or None

    if ramtorch_enabled:
        if torch.backends.mps.is_available() and not torch.cuda.is_available():
            raise ValueError("--ramtorch is not supported on Apple hardware (MPS).")
        if not torch.cuda.is_available():
            raise ValueError("--ramtorch requires a CUDA or ROCm device.")
        if not getattr(args, "set_grads_to_none", False):
            info_log("Enabling --set_grads_to_none because RamTorch is active.")
            args.set_grads_to_none = True

    if args.validation_guidance_skip_layers is not None:
        if args.model_family not in ["sd3", "wan", "wan_s2v", "zlab_i1", "moss_image"]:
            raise ValueError("Currently, skip-layer guidance is not supported for {}".format(args.model_family))
        try:
            import json

            args.validation_guidance_skip_layers = json.loads(args.validation_guidance_skip_layers)
        except Exception as e:
            logger.error(f"Could not load validation_guidance_skip_layers: {e}")
            raise

    if args.model_family == "sana":
        try:
            args.sana_complex_human_instruction = _normalize_sana_complex_instruction(args.sana_complex_human_instruction)
        except Exception as exc:
            logger.error(f"Could not load complex human instruction ({args.sana_complex_human_instruction}): {exc}")
            raise
    elif args.sana_complex_human_instruction == "None":
        args.sana_complex_human_instruction = None

    if getattr(args, "model_family", None) != "ideogram" and getattr(args, "ideogram_auto_json", None) == "None":
        args.ideogram_auto_json = None
    if getattr(args, "model_family", None) != "ideogram" and getattr(args, "ideogram_validation", None) == "None":
        args.ideogram_validation = None

    if isinstance(getattr(args, "validation_adapter_path", None), str):
        candidate = args.validation_adapter_path.strip()
        args.validation_adapter_path = candidate or None

    if getattr(args, "validation_adapter_config", None):
        args.validation_adapter_config = _parse_json_like_option(
            args.validation_adapter_config,
            "--validation_adapter_config",
        )

    if args.validation_adapter_path and args.validation_adapter_config:
        raise ValueError("Provide either --validation_adapter_path or --validation_adapter_config, not both.")

    if isinstance(getattr(args, "validation_adapter_name", None), str):
        candidate = args.validation_adapter_name.strip()
        args.validation_adapter_name = candidate or None

    strength_value = getattr(args, "validation_adapter_strength", None)
    if strength_value is None or strength_value in ("", "None"):
        args.validation_adapter_strength = 1.0
    else:
        try:
            strength = float(strength_value)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid --validation_adapter_strength value: {strength_value}") from None
        if strength == 0:
            raise ValueError("--validation_adapter_strength must not be 0.")
        args.validation_adapter_strength = strength

    mode_value = getattr(args, "validation_adapter_mode", None)
    if mode_value in (None, "", "None"):
        args.validation_adapter_mode = "adapter_only"
    else:
        normalized_mode = str(mode_value).strip().lower()
        valid_modes = {"adapter_only", "comparison", "none"}
        if normalized_mode not in valid_modes:
            raise ValueError(
                f"Invalid --validation_adapter_mode '{mode_value}'. Expected one of: {', '.join(sorted(valid_modes))}."
            )
        args.validation_adapter_mode = normalized_mode
    method_value = getattr(args, "validation_method", None)
    normalized_method = str(method_value or "simpletuner-local").strip().lower().replace("_", "-")
    if normalized_method == "":
        normalized_method = "simpletuner-local"
    valid_validation_methods = {"simpletuner-local", "external-script"}
    if normalized_method not in valid_validation_methods:
        raise ValueError(
            f"Invalid --validation_method '{method_value}'. Expected one of: {', '.join(sorted(valid_validation_methods))}."
        )
    args.validation_method = normalized_method
    if normalized_method == "external-script":
        script_value = getattr(args, "validation_external_script", None)
        if script_value in (None, "", "None"):
            raise ValueError("--validation_external_script is required when --validation_method=external-script.")
        args.validation_external_script = str(script_value).strip()

    attention_mech = getattr(args, "attention_mechanism", "kohaku-fa-auto")
    normalized_attention_mech = str(attention_mech or "kohaku-fa-auto").strip().lower().replace("_", "-")
    non_cuda_supported_mechanisms = {
        "diffusers",
        "kohaku-fa-auto",
        "native",
        "native-math",
        "native-efficient",
        "native-flash",
        "native-npu",
        "native-xla",
        "metal-flash-attention",
    }
    if normalized_attention_mech not in non_cuda_supported_mechanisms and not torch.cuda.is_available():
        warning_log(
            "For non-CUDA systems, only the following attention mechanisms are officially supported: "
            f"{', '.join(sorted(non_cuda_supported_mechanisms))}."
        )

    if hasattr(args, "sageattention_usage"):
        args.sageattention_usage = AttentionBackendMode.from_raw(args.sageattention_usage)

    if normalized_attention_mech == "kohaku-fa":
        reason = get_kohaku_fa_unavailable_reason()
        if reason:
            raise ValueError(reason)

    if attention_mech == "xformers":
        xformers_error = xformers_compute_capability_error()
        if xformers_error:
            raise ValueError(xformers_error)

    if attention_mech.startswith("sage") and not is_sageattention_available():
        raise ValueError(
            f"SageAttention is not installed but --attention_mechanism={attention_mech} was requested. "
            "Install it with: pip install sageattention"
        )

    if normalized_attention_mech == "metal-flash-attention":
        metal_unavailable_reason = get_metal_flash_attention_unavailable_reason()
    else:
        metal_unavailable_reason = None
    if metal_unavailable_reason:
        raise ValueError(
            "Metal Flash Attention was requested, but the UMFA PyTorch custom-op backend is not installed "
            f"or is not usable: {metal_unavailable_reason}"
        )

    # Disk low space detection validation
    disk_threshold = getattr(args, "disk_low_threshold", None)
    if disk_threshold not in (None, "", "None"):
        from simpletuner.helpers.training.disk_space import DiskLowAction, parse_size_threshold

        try:
            parse_size_threshold(disk_threshold)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

        disk_action = getattr(args, "disk_low_action", None)
        if disk_action not in (None, "", "None"):
            args.disk_low_action = DiskLowAction.from_raw(disk_action)
        else:
            args.disk_low_action = DiskLowAction.STOP

        if args.disk_low_action == DiskLowAction.SCRIPT:
            script_value = getattr(args, "disk_low_script", None)
            if script_value in (None, "", "None"):
                raise ValueError("--disk_low_script is required when --disk_low_action=script.")
            script_path = os.path.expanduser(str(script_value).strip())
            if not os.path.isfile(script_path):
                raise ValueError(f"Disk cleanup script not found: {script_path}")
            args.disk_low_script = script_path

    deprecated_options = {
        # how to deprecate options:
        # "flux_beta_schedule_alpha": "flow_beta_schedule_alpha",
    }

    for deprecated_option, replacement_option in deprecated_options.items():
        if (
            getattr(args, replacement_option) is not None
            and getattr(args, deprecated_option) is not None
            and type(getattr(args, deprecated_option)) is not object
        ):
            warning_log(f"The option --{deprecated_option} has been replaced with --{replacement_option}.")
            setattr(args, replacement_option, getattr(args, deprecated_option))
        elif getattr(args, deprecated_option) is not None:
            raise ValueError(
                f"The option {deprecated_option} has been deprecated without a replacement option. Please remove it from your configuration."
            )

    return args
