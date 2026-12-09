import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training import quantised_precision_levels

from ..types import ConfigField, FieldDependency, FieldType, ImportanceLevel, ParserType, ValidationRule, ValidationRuleType

if TYPE_CHECKING:
    from ..registry import FieldRegistry


logger = logging.getLogger(__name__)


def register_model_fields(registry: "FieldRegistry") -> None:
    """Add model configuration fields."""
    logger.debug("_add_model_config_fields called")
    # Model Family
    model_family_list = list(ModelRegistry.model_families().keys())

    def _family_label(key: str) -> str:
        model_cls = ModelRegistry.model_families().get(key)
        if model_cls is None:
            return key.replace("_", " ").title()
        return getattr(model_cls, "NAME", key.replace("_", " ").title())

    def _quant_label(value: str) -> str:
        if value == "no_change":
            return "No Change"
        if value == "int8dq-torchao":
            return "INT8 dynamic activations (TorchAO)"
        if value == "int8dq-int4-torchao":
            return "INT8 dynamic activations + INT4 weights (TorchAO)"
        if value == "fp8-native":
            return "FP8 native scaled matmul"
        if value == "fp8-torchao":
            return "FP8 dynamic activations (TorchAO)"
        if value == "fp8wo-torchao":
            return "FP8 weight-only (TorchAO)"
        if value == "fp8-int4-torchao":
            return "FP8 dynamic activations + INT4 weights (TorchAO)"
        if value == "fp8-sdnq":
            return "FP8 native matmul (SDNQ)"
        if "-" in value:
            prefix, suffix = value.split("-", 1)
            prefix_label = prefix.upper()
            suffix_key = suffix.replace("_", " ")
            if suffix == "quanto":
                return f"{prefix_label} (Quanto)"
            if suffix == "bnb":
                return f"{prefix_label} (BitsAndBytes)"
            if suffix == "torchao":
                return f"{prefix_label} (TorchAO)"
            return f"{prefix_label} ({suffix_key.title()})"
        return value.replace("_", " ").title()

    quant_choice_defs = [{"value": opt, "label": _quant_label(opt)} for opt in quantised_precision_levels]
    registry._add_field(
        ConfigField(
            name="model_family",
            arg_name="--model_family",
            ui_label="Model Family",
            field_type=FieldType.SELECT,
            tab="model",
            section="model_config",
            subsection="architecture",
            choices=[{"value": f, "label": _family_label(f)} for f in ModelRegistry.model_families().keys()],
            validation_rules=[
                ValidationRule(ValidationRuleType.REQUIRED, message="Model family is required"),
                ValidationRule(ValidationRuleType.CHOICES, value=ModelRegistry.model_families().keys()),
            ],
            help_text="The overall architecture to train: SD 1.5, SDXL, Flux, Cosmos, HunyuanVideo, etc. Each family has different capabilities, requirements, and compatible tools.",
            tooltip="Different model families have different capabilities and requirements",
            importance=ImportanceLevel.ESSENTIAL,
            order=2,
            documentation="OPTIONS.md#--model_family",
        )
    )

    # Model Flavour
    registry._add_field(
        ConfigField(
            name="model_flavour",
            arg_name="--model_flavour",
            ui_label="Model Flavour",
            field_type=FieldType.SELECT,
            tab="model",
            section="model_config",
            subsection="architecture",
            default_value=None,
            choices=[],  # Dynamic based on model_family
            dependencies=[FieldDependency(field="model_family", operator="not_equals", value="")],
            help_text="Specific variant of the selected model family. ACE-Step flavours are `base`, `v15-turbo`, `v15-base`, and `v15-sft`; the v1.5 flavours support training and built-in validation audio generation, and require --trust_remote_code for the upstream repository.",
            tooltip="Some models have multiple variants with different sizes or capabilities",
            importance=ImportanceLevel.IMPORTANT,
            order=3,
            dynamic_choices=True,
        )
    )

    registry._add_field(
        ConfigField(
            name="hdit_coarse_loops",
            arg_name="--hdit_coarse_loops",
            ui_label="Coarse transformer passes",
            field_type=FieldType.NUMBER,
            tab="model",
            section="model_config",
            subsection="architecture",
            model_specific=["hdit_plus"],
            default_value=None,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Use at least one pass.")],
            help_text="Repeat the shared HDiT+ bottleneck within each denoising step. Defaults to the checkpoint setting.",
            documentation="OPTIONS.md#--hdit_coarse_loops",
        )
    )

    registry._add_field(
        ConfigField(
            name="hdit_expert_routing",
            arg_name="--hdit_expert_routing",
            ui_label="Expert routing",
            field_type=FieldType.SELECT,
            tab="model",
            section="model_config",
            model_specific=["hdit_plus"],
            choices=[{"value": "learned", "label": "Learned router"}, {"value": "fixed", "label": "Fixed sigma bands"}],
            default_value=None,
            help_text="Select the checkpoint's learned gate or train each data replica inside one fixed sigma band.",
            documentation="OPTIONS.md#--hdit_expert_routing",
        )
    )

    registry._add_field(
        ConfigField(
            name="hdit_cosmap_probability",
            arg_name="--hdit_cosmap_probability",
            ui_label="CosMap timestep probability",
            field_type=FieldType.NUMBER,
            tab="model",
            section="model_config",
            model_specific=["hdit_plus"],
            default_value=0.0,
            step=0.01,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="Probability must be at least zero."),
                ValidationRule(ValidationRuleType.MAX, value=1, message="Probability must be at most one."),
            ],
            help_text="Chance per training example of using a CosMap timestep in the default logit-normal schedule.",
            documentation="OPTIONS.md#--hdit_cosmap_probability",
        )
    )

    # ControlNet toggle
    registry._add_field(
        ConfigField(
            name="controlnet",
            arg_name="--controlnet",
            ui_label="Enable ControlNet Training",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="architecture",
            default_value=False,
            help_text="Train ControlNet (full or LoRA) branches alongside the primary network.",
            tooltip="When enabled, ControlNet datasets and conditioning tools become available in the Dataset Builder.",
            importance=ImportanceLevel.IMPORTANT,
            order=4,
        )
    )

    # Pretrained Model Path
    registry._add_field(
        ConfigField(
            name="pretrained_model_name_or_path",
            arg_name="--pretrained_model_name_or_path",
            ui_label="Base Model Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            placeholder="Leave blank to use the default for the selected flavour",
            help_text="Optional override of the model checkpoint. Leave blank to use the default path for the selected model flavour.",
            tooltip="Provide a custom Hugging Face model ID or local directory. If omitted, the selected model flavour determines the path.",
            importance=ImportanceLevel.IMPORTANT,
            order=4,
            documentation="OPTIONS.md#--pretrained_model_name_or_path",
        )
    )

    # Output Directory
    registry._add_field(
        ConfigField(
            name="output_dir",
            arg_name="--output_dir",
            ui_label="Output Directory",
            field_type=FieldType.TEXT,
            tab="basic",
            section="essential_settings",
            subsection="paths",
            default_value="simpletuner-results",
            validation_rules=[ValidationRule(ValidationRuleType.REQUIRED, message="Output directory is required")],
            help_text="Directory where model checkpoints and logs will be saved",
            tooltip="All training outputs including checkpoints, logs, and samples will be saved here",
            importance=ImportanceLevel.ESSENTIAL,
            order=5,
        )
    )

    registry._add_field(
        ConfigField(
            name="configs_dir",
            arg_name="configs_dir",
            ui_label="Config Directory",
            field_type=FieldType.TEXT,
            tab="basic",
            section="essential_settings",
            subsection="paths",
            default_value="",
            help_text="Root folder SimpleTuner uses to store and load configuration files",
            tooltip="Overrides the default ~/.simpletuner/configs directory when managing saved configs.",
            importance=ImportanceLevel.IMPORTANT,
            webui_only=True,  # WebUI-specific field, not passed to trainer
            order=6,
        )
    )

    # Logging Directory
    registry._add_field(
        ConfigField(
            name="logging_dir",
            arg_name="--logging_dir",
            ui_label="Logging Directory",
            field_type=FieldType.TEXT,
            tab="basic",
            section="essential_settings",
            subsection="paths",
            default_value="./logs",
            help_text="Directory for TensorBoard and other logs",
            tooltip="Training metrics and TensorBoard logs will be saved here",
            importance=ImportanceLevel.IMPORTANT,
            order=7,
            documentation="OPTIONS.md#--logging_dir",
        )
    )

    registry._add_field(
        ConfigField(
            name="model_type",
            arg_name="--model_type",
            ui_label="Model Type",
            field_type=FieldType.SELECT,
            tab="model",
            section="model_config",
            subsection="architecture",
            default_value="full",
            choices=[
                {"value": "full", "label": "Full Model Training"},
                {"value": "lora", "label": "LoRA (Low-Rank Adaptation)"},
            ],
            validation_rules=[
                ValidationRule(ValidationRuleType.REQUIRED, message="Model type is required"),
                ValidationRule(ValidationRuleType.CHOICES, value=["full", "lora"]),
            ],
            help_text="Choose between full model training or LoRA adapter training",
            tooltip="Full training updates all model weights. LoRA only trains small adapter matrices, using less memory and producing smaller files.",
            importance=ImportanceLevel.ESSENTIAL,
            order=1,
            documentation="OPTIONS.md#--model_type",
        )
    )

    # Training Seed
    registry._add_field(
        ConfigField(
            name="seed",
            arg_name="--seed",
            ui_label="Training Seed",
            field_type=FieldType.NUMBER,
            tab="basic",
            section="project",
            subsection="advanced",
            default_value=None,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="Seed must be non-negative"),
                ValidationRule(ValidationRuleType.MAX, value=2147483647, message="Seed must fit in 32-bit integer"),
            ],
            help_text="Seed used for deterministic training behaviour",
            tooltip="Use the same seed to reproduce runs precisely. Leave blank to randomise per launch.",
            importance=ImportanceLevel.ADVANCED,
            order=9,
        )
    )

    # Resolution
    registry._add_field(
        ConfigField(
            name="resolution",
            arg_name="--resolution",
            ui_label="Training Resolution",
            field_type=FieldType.NUMBER,
            tab="basic",
            section="training_config",
            default_value=1024,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=128, message="Resolution too low"),
                ValidationRule(ValidationRuleType.MAX, value=2048, message="Resolution too high for most GPUs"),
                ValidationRule(ValidationRuleType.DIVISIBLE_BY, value=8, message="Resolution must be divisible by 8"),
            ],
            help_text="Default image resolution (width × height) applied when a dataset entry does not specify its own.",
            tooltip="Higher resolutions require more VRAM. SD 1.5: 512, SDXL: 1024, Flux: 1024+",
            importance=ImportanceLevel.ESSENTIAL,
            order=10,
            dependencies=[
                FieldDependency(field="model_family", operator="equals", value="sd15", action="set_value", target_value=512),
                FieldDependency(
                    field="model_family",
                    operator="in",
                    values=["sdxl", "flux", "sd3"],
                    action="set_value",
                    target_value=1024,
                ),
            ],
            documentation="OPTIONS.md#--resolution",
        )
    )

    # Resume from Checkpoint
    registry._add_field(
        ConfigField(
            name="resume_from_checkpoint",
            arg_name="--resume_from_checkpoint",
            ui_label="Resume From Checkpoint",
            field_type=FieldType.SELECT,
            tab="basic",
            section="training_config",
            default_value="latest",
            choices=[
                {"value": "latest", "label": "Latest checkpoint (automatic)"},
                {"value": "", "label": "None (start from scratch)"},
            ],
            help_text="Select checkpoint to resume training from",
            tooltip="Checkpoints will be dynamically loaded based on output directory. Use 'latest' to auto-resume from the most recent checkpoint.",
            importance=ImportanceLevel.ADVANCED,
            allow_empty=True,
            order=11,
            dynamic_choices=True,  # Mark this field as having dynamic choices
            documentation="OPTIONS.md#--resume_from_checkpoint",
        )
    )

    # Prediction Type
    registry._add_field(
        ConfigField(
            name="prediction_type",
            arg_name="--prediction_type",
            ui_label="Prediction Type",
            field_type=FieldType.SELECT,
            tab="model",
            section="architecture",
            subsection="advanced",
            default_value=None,
            choices=[
                {"value": None, "label": "Auto-detect"},
                {"value": "epsilon", "label": "Epsilon"},
                {"value": "v_prediction", "label": "V-Prediction"},
                {"value": "sample", "label": "Sample"},
                {"value": "flow_matching", "label": "Flow Matching"},
                {"value": "flow_map", "label": "Flow Map"},
            ],
            help_text="The parameterization type for the diffusion model",
            tooltip="Usually auto-detected from the model. Flow matching is used by Flux, SD3, and similar models.",
            importance=ImportanceLevel.ADVANCED,
            allow_empty=True,
            order=10,
            dependencies=[FieldDependency(field="i_know_what_i_am_doing", operator="equals", value=True)],
        )
    )

    # VAE Path
    registry._add_field(
        ConfigField(
            name="pretrained_vae_model_name_or_path",
            arg_name="--pretrained_vae_model_name_or_path",
            ui_label="Custom VAE Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="vae_config",
            placeholder="madebyollin/sdxl-vae-fp16-fix",
            help_text="Optional: Override the default VAE with a custom one",
            tooltip="Can be a HuggingFace model ID or local path to a custom VAE",
            importance=ImportanceLevel.ADVANCED,
            order=11,
        )
    )

    # VAE Dtype
    registry._add_field(
        ConfigField(
            name="vae_dtype",
            arg_name="--vae_dtype",
            ui_label="VAE Precision",
            field_type=FieldType.SELECT,
            tab="model",
            section="vae_config",
            default_value="bf16",
            choices=[
                {"value": "default", "label": "Model Default"},
                {"value": "fp32", "label": "FP32"},
                {"value": "fp16", "label": "FP16"},
                {"value": "bf16", "label": "BF16"},
            ],
            help_text="Precision for VAE encoding/decoding. Lower precision saves memory.",
            tooltip="FP16/BF16 can reduce memory usage but may slightly affect image quality",
            importance=ImportanceLevel.ADVANCED,
            order=12,
        )
    )

    # VAE Cache On-Demand
    registry._add_field(
        ConfigField(
            name="vae_cache_ondemand",
            arg_name="--vae_cache_ondemand",
            ui_label="Use On-demand VAE Caching",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="vae_config",
            default_value=False,
            help_text="Process VAE latents during training instead of precomputing them",
            tooltip="Saves upfront time but slows each training step and increases memory pressure",
            importance=ImportanceLevel.ADVANCED,
            order=13,
        )
    )

    # VAE Cache Disable
    registry._add_field(
        ConfigField(
            name="vae_cache_disable",
            arg_name="--vae_cache_disable",
            ui_label="Disable VAE Cache Writing",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="vae_config",
            default_value=False,
            help_text="Implicitly enables on-demand caching and disables writing embeddings to disk.",
            tooltip="Useful for large datasets where writing embeddings to disk is impractical.",
            importance=ImportanceLevel.ADVANCED,
            order=14,
        )
    )

    # Accelerator Cache Clear Interval
    registry._add_field(
        ConfigField(
            name="accelerator_cache_clear_interval",
            arg_name="--accelerator_cache_clear_interval",
            ui_label="Accelerator Cache Clear Interval",
            field_type=FieldType.NUMBER,
            tab="model",
            section="memory_optimization",
            subsection="memory_optimization",
            default_value=None,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Interval must be at least 0")],
            help_text="Clear the cache from VRAM every X steps to prevent memory leaks (0 or blank disables)",
            tooltip="Higher values may cause memory leaks but train faster. Set 0/leave blank to disable periodic cache clears.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=14,
        )
    )

    # Aspect Bucket Rounding
    registry._add_field(
        ConfigField(
            name="aspect_bucket_rounding",
            arg_name="--aspect_bucket_rounding",
            ui_label="Aspect Bucket Rounding Precision",
            field_type=FieldType.NUMBER,
            tab="basic",
            section="image_processing",
            subsection="advanced",
            default_value=2,
            choices=[{"value": i, "label": str(i)} for i in range(1, 10)],
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=1, message="Rounding must be at least 1"),
                ValidationRule(ValidationRuleType.MAX, value=9, message="Rounding must be at most 9"),
            ],
            help_text="Number of decimal places to round aspect ratios to for bucket creation",
            tooltip="Higher precision creates more buckets but may reduce bucket efficiency. Lower values group more images together.",
            importance=ImportanceLevel.ADVANCED,
            order=15,
        )
    )

    registry._add_field(
        ConfigField(
            name="adapter_model_precision",
            arg_name="--adapter_model_precision",
            ui_label="Adapter Model Precision",
            field_type=FieldType.SELECT,
            tab="model",
            section="quantization",
            default_value="no_change",
            choices=[
                {"value": "no_change", "label": "No change"},
                {"value": "fp32", "label": "FP32"},
            ],
            help_text="Storage precision for trainable LoRA and LyCORIS parameters.",
            tooltip="FP32 preserves small adapter updates while frozen base weights retain their configured precision. Requires an optimizer that supports FP32 parameters, such as torch-adamw or optimi-adamw.",
            importance=ImportanceLevel.ADVANCED,
            order=14,
            dependencies=[FieldDependency(field="model_type", operator="equals", value="lora", action="enable")],
            documentation="OPTIONS.md#--adapter_model_precision",
        )
    )

    # Base Model Precision
    registry._add_field(
        ConfigField(
            name="base_model_precision",
            arg_name="--base_model_precision",
            ui_label="Base Model Precision",
            field_type=FieldType.SELECT,
            tab="model",
            section="quantization",
            default_value="no_change",
            choices=quant_choice_defs,
            help_text="Precision for loading the base model. Lower precision saves memory.",
            tooltip="Quantization reduces memory usage but may impact quality. INT8/INT4 are commonly used.",
            importance=ImportanceLevel.ADVANCED,
            order=14,
            dependencies=[FieldDependency(field="model_type", operator="equals", value="lora", action="enable")],
            documentation="OPTIONS.md#--base_model_precision",
        )
    )

    for idx in range(1, 5):
        ui_label = "Text Encoder Precision" if idx == 1 else f"Text Encoder {idx} Precision"
        registry._add_field(
            ConfigField(
                name=f"text_encoder_{idx}_precision",
                arg_name=f"--text_encoder_{idx}_precision",
                ui_label=ui_label,
                field_type=FieldType.SELECT,
                tab="model",
                section="quantization",
                default_value="no_change",
                choices=quant_choice_defs,
                help_text="Precision for text encoders. Lower precision saves memory.",
                tooltip="Text encoder quantization has minimal impact on quality",
                importance=ImportanceLevel.ADVANCED,
                order=15 + idx - 1,
            )
        )

    # Gradient Checkpointing Interval
    registry._add_field(
        ConfigField(
            name="gradient_checkpointing_interval",
            arg_name="--gradient_checkpointing_interval",
            ui_label="Gradient Checkpointing Interval",
            field_type=FieldType.NUMBER,
            tab="model",
            section="memory_optimization",
            default_value=None,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Interval must be at least 1")],
            dependencies=[FieldDependency(field="gradient_checkpointing", operator="equals", value=True, action="enable")],
            help_text="Adjust checkpoint spacing or chunk size for supported transformer blocks (leave blank for per-block checkpointing)",
            tooltip="Flux, Flux.2, Flux.3 Image Klein, Krea 2, LTXVideo2, MageFlow, Z-Image, and Wan whole-block paths use contiguous chunks of N blocks. Larger chunks retain fewer boundary activations but still recompute their blocks. Other families may checkpoint every N-th block.",
            importance=ImportanceLevel.ADVANCED,
            order=16,
            documentation="OPTIONS.md#--gradient_checkpointing_interval",
        )
    )

    # Gradient Checkpointing Segment Stride
    registry._add_field(
        ConfigField(
            name="gradient_checkpointing_segment_stride",
            arg_name="--gradient_checkpointing_segment_stride",
            ui_label="Gradient Checkpointing Segment Stride",
            field_type=FieldType.NUMBER,
            tab="model",
            section="memory_optimization",
            default_value=None,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Stride must be at least 1")],
            dependencies=[FieldDependency(field="gradient_checkpointing", operator="equals", value=True, action="enable")],
            help_text="Start a checkpointed segment every N blocks on supported segmented paths",
            tooltip="Use with interval as segment width. interval=2 and stride=4 checkpoints two blocks, runs the next two blocks normally, and repeats on supported whole-block paths.",
            importance=ImportanceLevel.ADVANCED,
            order=17,
            documentation="OPTIONS.md#--gradient_checkpointing_segment_stride",
        )
    )

    # Offload During Startup
    registry._add_field(
        ConfigField(
            name="offload_during_startup",
            arg_name="--offload_during_startup",
            ui_label="Offload During Startup",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            help_text="Offload text encoders to CPU during VAE caching",
            tooltip="Useful for large models that OOM during startup. May significantly increase startup time.",
            importance=ImportanceLevel.ADVANCED,
            order=18,
            documentation="OPTIONS.md#--offload_during_startup",
        )
    )

    # Delete Model After Load
    registry._add_field(
        ConfigField(
            name="delete_model_after_load",
            arg_name="--delete_model_after_load",
            ui_label="Delete Model After Load",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="model_config",
            default_value=False,
            help_text="Delete model files from HuggingFace cache after loading into memory",
            tooltip="Reduces disk usage by removing cached model files after they're loaded. Useful for storage-constrained setups. VAE is preserved if validation is enabled.",
            importance=ImportanceLevel.ADVANCED,
            order=18,
            documentation="OPTIONS.md#--delete_model_after_load",
        )
    )

    registry._add_field(
        ConfigField(
            name="trust_remote_code",
            arg_name="--trust_remote_code",
            ui_label="Trust Remote Code",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=False,
            help_text="Allow model and tokenizer loaders to execute custom code from the model repository when required",
            tooltip="Required for ACE-Step v1.5 upstream checkpoints because they ship custom Transformers classes. Enable this only for model repositories you trust.",
            importance=ImportanceLevel.ADVANCED,
            order=19,
            documentation="OPTIONS.md#--trust_remote_code",
        )
    )

    # Quantize Via
    registry._add_field(
        ConfigField(
            name="quantize_via",
            arg_name="--quantize_via",
            ui_label="Quantization Device",
            field_type=FieldType.SELECT,
            tab="model",
            section="quantization",
            default_value="accelerator",
            choices=[
                {"value": "cpu", "label": "CPU (Slower but safer)"},
                {"value": "accelerator", "label": "GPU/Accelerator (Faster)"},
                {"value": "pipeline", "label": "Diffusers Pipeline"},
            ],
            dependencies=[
                FieldDependency(field="model_type", operator="equals", value="lora", action="enable"),
            ],
            help_text="Where to perform model quantization",
            tooltip="CPU is safer for 24GB cards with large models. GPU is faster but may OOM. Pipeline delegates quantization to Diffusers when supported.",
            importance=ImportanceLevel.ADVANCED,
            order=18,
            documentation="OPTIONS.md#--quantize_via",
        )
    )

    registry._add_field(
        ConfigField(
            name="quantization_config",
            arg_name="--quantization_config",
            ui_label="Quantization Config",
            field_type=FieldType.TEXTAREA,
            tab="model",
            section="quantization",
            default_value=None,
            dependencies=[FieldDependency(field="model_type", operator="equals", value="lora", action="enable")],
            help_text="JSON payload or file path describing a Diffusers quantization_config (BitsAndBytes, TorchAo, GGUF).",
            tooltip="Use with --quantize_via=pipeline to pass backend-specific kwargs such as TorchAo Int4 configs or BnB options. Accepts inline JSON or a file path.",
            importance=ImportanceLevel.ADVANCED,
            order=19,
            documentation="OPTIONS.md#--quantization_config",
        )
    )

    sdnq_dependency = [
        FieldDependency(
            field="base_model_precision",
            operator="in",
            values=[opt for opt in quantised_precision_levels if "sdnq" in opt],
            action="show",
        )
    ]
    registry._add_field(
        ConfigField(
            name="sdnq_weights_dtype",
            arg_name="--sdnq_weights_dtype",
            ui_label="SDNQ Weight Dtype",
            field_type=FieldType.TEXT,
            tab="model",
            section="quantization",
            default_value=None,
            dependencies=sdnq_dependency,
            help_text="Override the SDNQ storage dtype, such as int8, uint4, float8_e4m3fn, or float8_e5m2.",
            tooltip="Leave blank to use the selected base_model_precision preset.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=20,
            documentation="OPTIONS.md#--sdnq_weights_dtype",
        )
    )
    registry._add_field(
        ConfigField(
            name="sdnq_quantized_matmul_dtype",
            arg_name="--sdnq_quantized_matmul_dtype",
            ui_label="SDNQ Matmul Dtype",
            field_type=FieldType.SELECT,
            tab="model",
            section="quantization",
            default_value="auto",
            choices=[
                {"value": "auto", "label": "Auto"},
                {"value": "int8", "label": "INT8"},
                {"value": "float8_e4m3fn", "label": "FP8 E4M3"},
                {"value": "fp8", "label": "FP8"},
                {"value": "float16", "label": "FP16"},
                {"value": "fp16", "label": "FP16 alias"},
            ],
            dependencies=sdnq_dependency,
            help_text="Matmul dtype used by SDNQ quantized matmul. FP8 is the H100/H200 native path.",
            tooltip="Auto uses INT8 except for fp8-sdnq, which uses FP8 matmul.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=21,
            documentation="OPTIONS.md#--sdnq_quantized_matmul_dtype",
        )
    )
    registry._add_field(
        ConfigField(
            name="sdnq_group_size",
            arg_name="--sdnq_group_size",
            ui_label="SDNQ Group Size",
            field_type=FieldType.NUMBER,
            tab="model",
            section="quantization",
            default_value=None,
            dependencies=sdnq_dependency,
            help_text="Override SDNQ quantization group size. Use -1 for whole-tensor/static matmul; leave blank for preset defaults.",
            tooltip="fp8-sdnq defaults to -1. Older presets default to 32.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=22,
            parser_type=ParserType.INTEGER,
            documentation="OPTIONS.md#--sdnq_group_size",
        )
    )
    registry._add_field(
        ConfigField(
            name="sdnq_use_quantized_matmul",
            arg_name="--sdnq_use_quantized_matmul",
            ui_label="SDNQ Quantized Matmul",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="quantization",
            default_value=None,
            dependencies=sdnq_dependency,
            help_text="Enable SDNQ quantized matmul. Leave blank to use native FP8 matmul only when SDNQ compile mode and FP8 matmul support are both available; other presets follow SDNQ compile availability.",
            tooltip="SDNQ currently requires its torch.compile/Triton path for quantized matmul.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=23,
            documentation="OPTIONS.md#--sdnq_use_quantized_matmul",
        )
    )
    registry._add_field(
        ConfigField(
            name="sdnq_compile_mode",
            arg_name="--sdnq_compile_mode",
            ui_label="SDNQ Compile Mode",
            field_type=FieldType.SELECT,
            tab="model",
            section="quantization",
            default_value="auto",
            choices=[
                {"value": "auto", "label": "Auto"},
                {"value": "compile", "label": "Compile"},
                {"value": "eager", "label": "Eager"},
            ],
            dependencies=sdnq_dependency,
            help_text="Controls SDNQ_USE_TORCH_COMPILE before SDNQ is imported.",
            tooltip="Controls SDNQ's internal torch.compile use. Eager mode disables SDNQ quantized matmul unless the library changes that requirement.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=24,
            documentation="OPTIONS.md#--sdnq_compile_mode",
        )
    )
    for field_name, arg_name, label, help_text, order in [
        (
            "sdnq_use_static_quantization",
            "--sdnq_use_static_quantization",
            "SDNQ Static Quantization",
            "Use static SDNQ weight quantization. Leave blank for the SDNQ preset default.",
            25,
        ),
        (
            "sdnq_use_stochastic_rounding",
            "--sdnq_use_stochastic_rounding",
            "SDNQ Stochastic Rounding",
            "Use stochastic rounding during SDNQ quantization. Leave blank for the SDNQ preset default.",
            26,
        ),
        (
            "sdnq_dequantize_fp32",
            "--sdnq_dequantize_fp32",
            "SDNQ FP32 Dequant Scale",
            "Use FP32 dequantization scale math. Leave blank for the SDNQ preset default.",
            27,
        ),
        (
            "sdnq_use_svd",
            "--sdnq_use_svd",
            "SDNQ SVD",
            "Override SDNQ SVD usage for low-bit quantization. Leave blank for automatic low-bit behavior.",
            28,
        ),
        (
            "sdnq_use_hadamard",
            "--sdnq_use_hadamard",
            "SDNQ Hadamard",
            "Enable SDNQ Hadamard rotation before quantization.",
            31,
        ),
    ]:
        registry._add_field(
            ConfigField(
                name=field_name,
                arg_name=arg_name,
                ui_label=label,
                field_type=FieldType.CHECKBOX,
                tab="model",
                section="quantization",
                default_value=None,
                dependencies=sdnq_dependency,
                help_text=help_text,
                importance=ImportanceLevel.EXPERIMENTAL,
                order=order,
                documentation=f"OPTIONS.md#--{field_name}",
            )
        )
    for field_name, arg_name, label, help_text, order in [
        (
            "sdnq_svd_rank",
            "--sdnq_svd_rank",
            "SDNQ SVD Rank",
            "Override the SVD rank used by SDNQ low-bit quantization.",
            29,
        ),
        (
            "sdnq_svd_steps",
            "--sdnq_svd_steps",
            "SDNQ SVD Steps",
            "Override the SVD iteration count used by SDNQ low-bit quantization.",
            30,
        ),
        (
            "sdnq_hadamard_group_size",
            "--sdnq_hadamard_group_size",
            "SDNQ Hadamard Group Size",
            "Override SDNQ Hadamard group size.",
            32,
        ),
    ]:
        registry._add_field(
            ConfigField(
                name=field_name,
                arg_name=arg_name,
                ui_label=label,
                field_type=FieldType.NUMBER,
                tab="model",
                section="quantization",
                default_value=None,
                validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message=f"{label} must be at least 1")],
                dependencies=sdnq_dependency,
                help_text=help_text,
                importance=ImportanceLevel.EXPERIMENTAL,
                order=order,
                parser_type=ParserType.INTEGER,
                documentation=f"OPTIONS.md#--{field_name}",
            )
        )
    for field_name, arg_name, label, help_text, order in [
        (
            "sdnq_modules_to_not_convert",
            "--sdnq_modules_to_not_convert",
            "SDNQ Modules To Not Convert",
            "JSON array, file path, or comma-separated module patterns that SDNQ should not quantize.",
            33,
        ),
        (
            "sdnq_modules_to_not_use_matmul",
            "--sdnq_modules_to_not_use_matmul",
            "SDNQ Modules Without Quantized Matmul",
            "JSON array, file path, or comma-separated module patterns that should use SDNQ storage without quantized matmul.",
            34,
        ),
    ]:
        registry._add_field(
            ConfigField(
                name=field_name,
                arg_name=arg_name,
                ui_label=label,
                field_type=FieldType.TEXT,
                tab="model",
                section="quantization",
                default_value=None,
                dependencies=sdnq_dependency,
                help_text=help_text,
                importance=ImportanceLevel.EXPERIMENTAL,
                order=order,
                parser_type=ParserType.STRING,
                documentation=f"OPTIONS.md#--{field_name}",
            )
        )
    for field_name, arg_name, label, help_text, order in [
        (
            "sdnq_modules_dtype_dict",
            "--sdnq_modules_dtype_dict",
            "SDNQ Module Dtype Overrides",
            "JSON object mapping SDNQ dtype/minimum-bit rules to module patterns.",
            35,
        ),
        (
            "sdnq_modules_quant_config",
            "--sdnq_modules_quant_config",
            "SDNQ Module Quant Config",
            "JSON object mapping module patterns to SDNQ quantization argument overrides.",
            36,
        ),
    ]:
        registry._add_field(
            ConfigField(
                name=field_name,
                arg_name=arg_name,
                ui_label=label,
                field_type=FieldType.TEXTAREA,
                tab="model",
                section="quantization",
                default_value=None,
                dependencies=sdnq_dependency,
                help_text=help_text,
                importance=ImportanceLevel.EXPERIMENTAL,
                order=order,
                parser_type=ParserType.STRING,
                documentation=f"OPTIONS.md#--{field_name}",
            )
        )

    registry._add_field(
        ConfigField(
            name="rescale_betas_zero_snr",
            arg_name="--rescale_betas_zero_snr",
            ui_label="Rescale Betas Zero SNR",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="architecture",
            subsection="advanced",
            default_value=False,
            model_specific=["sd15", "sd20", "sdxl", "deepfloyd"],
            help_text="Required for V-prediction models (SD 2.x, NoobAI, Terminus XL, etc.). Modifies the noise schedule so the model can produce true blacks and whites, based on the 2023 ByteDance 'Common Diffusion Noise Schedules are Flawed' paper.",
            tooltip="Enable for V-prediction DDPM models to fix noise schedule issues that cause washed-out darks and blown-out highlights.",
            importance=ImportanceLevel.IMPORTANT,
            order=21,
        )
    )

    # Control
    registry._add_field(
        ConfigField(
            name="control",
            arg_name="--control",
            ui_label="Enable Control Training",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="architecture",
            subsection="advanced",
            default_value=False,
            disabled=True,
            help_text="Enable channel-wise control style training",
            tooltip="When enabled, requires conditioning input images alongside training data for control-style training. Currently disabled for all architectures.",
            importance=ImportanceLevel.ADVANCED,
            order=20,
        )
    )

    # ControlNet Custom Config
    registry._add_field(
        ConfigField(
            name="controlnet_custom_config",
            arg_name="--controlnet_custom_config",
            ui_label="ControlNet Custom Config",
            field_type=FieldType.TEXT,
            tab="model",
            section="architecture",
            subsection="advanced",
            default_value=None,
            placeholder='{"num_layers": 12, "num_single_layers": 6}',
            help_text="Custom configuration for ControlNet models",
            tooltip="JSON config with keys like num_layers for specific ControlNet models (e.g., HiDream).",
            importance=ImportanceLevel.IMPORTANT,
            order=21,
        )
    )

    # ControlNet Model Path
    registry._add_field(
        ConfigField(
            name="controlnet_model_name_or_path",
            arg_name="--controlnet_model_name_or_path",
            ui_label="ControlNet Model Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=None,
            placeholder="path/to/controlnet",
            help_text="Path to ControlNet model weights to preload",
            tooltip="HuggingFace model ID or local path for ControlNet weights when using ControlNet training.",
            importance=ImportanceLevel.ADVANCED,
            order=22,
        )
    )

    # TREAD Config
    registry._add_field(
        ConfigField(
            name="tread_config",
            arg_name="--tread_config",
            ui_label="TREAD Configuration",
            field_type=FieldType.TEXT_JSON,
            tab="model",
            section="architecture",
            subsection="advanced",
            default_value=None,
            placeholder='{"enable": true, "rank": 64}',
            dependencies=[
                FieldDependency(
                    field="model_family",
                    operator="in",
                    values=[
                        "auraflow",
                        "cosmos2image",
                        "ernie",
                        "flux",
                        "flux2",
                        "hidream",
                        "kandinsky5-image",
                        "kandinsky5-video",
                        "kandinsky6_video",
                        "pixart",
                        "qwen_image",
                        "sana",
                        "sd3",
                        "wan",
                        "wan_s2v",
                    ],
                )
            ],
            help_text="Configuration for TREAD training method",
            tooltip="JSON config for TREAD method that can speed up training. Works with supported model architectures.",
            importance=ImportanceLevel.EXPERIMENTAL,
            model_specific=[
                "auraflow",
                "cosmos2image",
                "ernie",
                "flux",
                "flux2",
                "hidream",
                "kandinsky5-image",
                "kandinsky5-video",
                "kandinsky6_video",
                "pixart",
                "qwen_image",
                "sana",
                "sd3",
                "wan",
                "wan_s2v",
            ],
            order=23,
        )
    )

    registry._add_field(
        ConfigField(
            name="diffusion_blocks_config",
            arg_name="--diffusion_blocks_config",
            ui_label="DiffusionBlocks Configuration",
            field_type=FieldType.TEXT_JSON,
            tab="model",
            section="architecture",
            subsection="advanced",
            default_value=None,
            placeholder='{"layers_per_block": 4, "overlap": 0.05}',
            help_text="Configuration for DiffusionBlocks training",
            tooltip=(
                "JSON configuration for DiffusionBlocks. Each training batch executes only the transformer layer "
                "group assigned to its sampled noise range."
            ),
            importance=ImportanceLevel.EXPERIMENTAL,
            order=24,
        )
    )

    # Pretrained Transformer Model Path
    registry._add_field(
        ConfigField(
            name="pretrained_transformer_model_name_or_path",
            arg_name="--pretrained_transformer_model_name_or_path",
            ui_label="Transformer Model Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=None,
            placeholder="path/to/transformer",
            help_text="Path to pretrained transformer model",
            tooltip="HuggingFace model ID or local path for the transformer component.",
            importance=ImportanceLevel.ADVANCED,
            order=23,
        )
    )

    # Pretrained Transformer Subfolder
    registry._add_field(
        ConfigField(
            name="pretrained_transformer_subfolder",
            arg_name="--pretrained_transformer_subfolder",
            ui_label="Transformer Subfolder",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value="transformer",
            placeholder="transformer",
            help_text="Subfolder containing transformer model weights",
            tooltip="Subfolder within the model directory that contains transformer weights. Use 'none' for flat directory.",
            importance=ImportanceLevel.ADVANCED,
            order=24,
        )
    )

    # Pretrained UNet Model Path
    registry._add_field(
        ConfigField(
            name="pretrained_unet_model_name_or_path",
            arg_name="--pretrained_unet_model_name_or_path",
            ui_label="UNet Model Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=None,
            placeholder="path/to/unet",
            help_text="Path to pretrained UNet model",
            tooltip="HuggingFace model ID or local path for the UNet component (used by some models).",
            importance=ImportanceLevel.ADVANCED,
            order=25,
        )
    )

    # Pretrained UNet Subfolder
    registry._add_field(
        ConfigField(
            name="pretrained_unet_subfolder",
            arg_name="--pretrained_unet_subfolder",
            ui_label="UNet Subfolder",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value="unet",
            placeholder="unet",
            help_text="Subfolder containing UNet model weights",
            tooltip="Subfolder within the model directory that contains UNet weights. Use 'none' for flat directory.",
            importance=ImportanceLevel.ADVANCED,
            order=26,
        )
    )

    # Pretrained VAE Model Path
    registry._add_field(
        ConfigField(
            name="pretrained_vae_model_name_or_path",
            arg_name="--pretrained_vae_model_name_or_path",
            ui_label="VAE Model Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value="madebyollin/sdxl-vae-fp16-fix",
            placeholder="path/to/vae",
            help_text="Path to pretrained VAE model",
            tooltip="HuggingFace model ID or local path for the VAE component. Default is a high-quality SDXL VAE.",
            importance=ImportanceLevel.ADVANCED,
            order=27,
        )
    )

    # Pretrained T5 Model Path
    registry._add_field(
        ConfigField(
            name="pretrained_t5_model_name_or_path",
            arg_name="--pretrained_t5_model_name_or_path",
            ui_label="T5 Model Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=None,
            placeholder="path/to/t5",
            help_text="Path to pretrained T5 model",
            tooltip="HuggingFace model ID or local path for the T5 text encoder component (used by SD3/FLUX).",
            importance=ImportanceLevel.ADVANCED,
            order=28,
            documentation="OPTIONS.md#--pretrained_t5_model_name_or_path",
        )
    )

    # Pretrained Gemma Model Path
    registry._add_field(
        ConfigField(
            name="pretrained_gemma_model_name_or_path",
            arg_name="--pretrained_gemma_model_name_or_path",
            ui_label="Gemma Model Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=None,
            placeholder="path/to/gemma",
            help_text="Path to pretrained Gemma model",
            tooltip="HuggingFace model ID or local path for the Gemma text encoder component (used by LTX-2/Sana/Lumina2).",
            importance=ImportanceLevel.ADVANCED,
            order=29,
            documentation="OPTIONS.md#--pretrained_gemma_model_name_or_path",
        )
    )

    # Qwen Text Encoder Model Path
    registry._add_field(
        ConfigField(
            name="qwen_text_encoder_model_name_or_path",
            arg_name="--qwen_text_encoder_model_name_or_path",
            ui_label="Qwen Model Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=None,
            placeholder="path/to/qwen",
            help_text="Path to pretrained Qwen text encoder model",
            tooltip="HuggingFace model ID or local path for the Qwen text encoder component.",
            importance=ImportanceLevel.ADVANCED,
            order=30,
            documentation="OPTIONS.md#--qwen_text_encoder_model_name_or_path",
        )
    )

    # Revision
    registry._add_field(
        ConfigField(
            name="revision",
            arg_name="--revision",
            ui_label="Model Revision",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=None,
            placeholder="main",
            help_text="Git branch/tag/commit for model version",
            tooltip="Specific version of the model to load from HuggingFace. Useful for reproducible training.",
            importance=ImportanceLevel.ADVANCED,
            order=31,
        )
    )

    # Variant
    registry._add_field(
        ConfigField(
            name="variant",
            arg_name="--variant",
            ui_label="Model Variant",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_config",
            subsection="advanced_paths",
            default_value=None,
            placeholder="fp16",
            help_text="Model variant (e.g., fp16, bf16)",
            tooltip="Specific variant of the model to load, such as precision variants.",
            importance=ImportanceLevel.ADVANCED,
            order=32,
        )
    )

    # Base Model Default Dtype
    registry._add_field(
        ConfigField(
            name="base_model_default_dtype",
            arg_name="--base_model_default_dtype",
            ui_label="Base Model Default Precision",
            field_type=FieldType.SELECT,
            tab="model",
            section="quantization",
            default_value="bf16",
            choices=[
                {"value": "bf16", "label": "BF16"},
                {"value": "fp32", "label": "FP32"},
            ],
            dependencies=[FieldDependency(field="model_type", value="lora")],
            help_text="Default precision for quantized base model weights",
            tooltip="Precision for non-quantized weights in quantized models. BF16 recommended for stability.",
            importance=ImportanceLevel.ADVANCED,
            order=33,
        )
    )

    # UNet Attention Slice
    registry._add_field(
        ConfigField(
            name="unet_attention_slice",
            arg_name="--unet_attention_slice",
            ui_label="UNet Attention Slicing",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            dependencies=[
                FieldDependency(field="model_family", operator="in", values=["sd15", "sd20", "sdxl", "deepfloyd"])
            ],
            help_text="Enable attention slicing for UNet-based models",
            tooltip="Experimental feature for memory savings. May impact training quality. Only available for UNet-based architectures.",
            importance=ImportanceLevel.EXPERIMENTAL,
            model_specific=["sd15", "sd20", "sdxl", "deepfloyd"],
            order=34,
        )
    )

    # Grounding: max entities per image
    registry._add_field(
        ConfigField(
            name="max_grounding_entities",
            arg_name="--max_grounding_entities",
            ui_label="Max Grounding Entities",
            field_type=FieldType.NUMBER,
            tab="model",
            section="architecture",
            subsection="advanced",
            default_value=0,
            help_text="Maximum number of grounding entities per image for GLIGEN-style spatial annotations. Set to 0 to disable grounding.",
            tooltip="When > 0, enables the grounding pipeline. Each entity is padded to this count per sample. Typical values: 4-16.",
            importance=ImportanceLevel.ADVANCED,
            order=35,
            documentation="OPTIONS.md#--max_grounding_entities",
        )
    )

    # Grounding: pretrained feature extractor model
    registry._add_field(
        ConfigField(
            name="pretrained_grounding_model_name_or_path",
            arg_name="--pretrained_grounding_model_name_or_path",
            ui_label="Grounding Feature Model",
            field_type=FieldType.TEXT,
            tab="model",
            section="architecture",
            subsection="advanced",
            default_value=None,
            placeholder="florence-community/Florence-2-large",
            help_text="Optional Florence-2 (or compatible) model for per-entity image feature extraction. When unset, only text embeddings and bbox coordinates are used for GLIGEN grounding.",
            tooltip="Provide a HuggingFace model ID (e.g., 'florence-community/Florence-2-large') for visual entity features from cropped bbox regions.",
            importance=ImportanceLevel.ADVANCED,
            order=36,
            documentation="OPTIONS.md#--pretrained_grounding_model_name_or_path",
        )
    )
