import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from simpletuner.helpers.models.qwen4 import QWEN4_FAMILIES
from simpletuner.helpers.training.optimizer_param import available_optimizer_keys as _available_optimizer_keys

from ..types import ConfigField, FieldDependency, FieldType, ImportanceLevel, ParserType, ValidationRule, ValidationRuleType

if TYPE_CHECKING:
    from ..registry import FieldRegistry


logger = logging.getLogger(__name__)


def qwen4_offload_field(field: ConfigField) -> ConfigField:
    """Qwen4 labels checkpoint inputs and saved intermediates independently of attention offload."""
    if field.name == "gradient_checkpointing_offload_prefetch":
        description = "Fetch saved inputs during backward with Unsloth checkpointing or Qwen4 intermediate offload."
        return replace(
            field,
            dependencies=[],
            order=5,
            help_text=description,
            tooltip=f"{description} The trainer times both modes and keeps prefetch if it improves step time.",
        )
    if field.name == "gradient_checkpointing_offload_pin_memory_max_buckets":
        return replace(field, dependencies=[], order=5)
    return field


def register_training_fields(registry: "FieldRegistry") -> None:
    """Add training parameter fields."""
    # Number of Training Epochs
    registry._add_field(
        ConfigField(
            name="num_train_epochs",
            arg_name="--num_train_epochs",
            ui_label="Number of Epochs",
            field_type=FieldType.NUMBER,
            tab="training",
            section="training_schedule",
            default_value=1,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="Epochs must be non-negative"),
                ValidationRule(ValidationRuleType.MAX, value=1000, message="Consider if you really need >1000 epochs"),
            ],
            help_text="Number of times to iterate through the entire dataset",
            tooltip="One epoch = one full pass through all training data. More epochs can improve quality but may cause overfitting.",
            importance=ImportanceLevel.ESSENTIAL,
            order=1,
            documentation="OPTIONS.md#--num_train_epochs",
        )
    )

    # Max Training Steps
    registry._add_field(
        ConfigField(
            name="max_train_steps",
            arg_name="--max_train_steps",
            ui_label="Max Training Steps",
            field_type=FieldType.NUMBER,
            tab="training",
            section="training_schedule",
            default_value=None,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Steps must be non-negative")],
            help_text="Maximum number of training steps (0 = use epochs instead)",
            tooltip="If set to a positive value, training will stop after this many steps regardless of epochs",
            importance=ImportanceLevel.IMPORTANT,
            order=2,
            documentation="OPTIONS.md#--max_train_steps",
        )
    )

    # Batch Size
    registry._add_field(
        ConfigField(
            name="train_batch_size",
            arg_name="--train_batch_size",
            ui_label="Training Batch Size",
            field_type=FieldType.NUMBER,
            tab="basic",
            section="training_data",
            default_value=4,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=1, message="Batch size must be at least 1"),
                ValidationRule(ValidationRuleType.MAX, value=128, message="Batch size >128 is unusual"),
            ],
            help_text="Number of samples processed per forward/backward pass (per device).",
            tooltip="Higher batch sizes can improve training stability but require more VRAM. Start with 1-4 for most GPUs.",
            importance=ImportanceLevel.ESSENTIAL,
            order=3,
            documentation="OPTIONS.md#--train_batch_size",
        )
    )

    # Learning Rate
    registry._add_field(
        ConfigField(
            name="learning_rate",
            arg_name="--learning_rate",
            ui_label="Learning Rate",
            field_type=FieldType.NUMBER,
            tab="training",
            section="learning_rate",
            default_value=4e-7,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="Learning rate must be positive"),
                ValidationRule(ValidationRuleType.MAX, value=1, message="Learning rate >1 is extremely high"),
            ],
            help_text="Base learning rate for training",
            tooltip="Controls how much model weights change per step. Lower = more stable but slower. Typical range: 1e-6 to 1e-4",
            importance=ImportanceLevel.ESSENTIAL,
            order=1,
            documentation="OPTIONS.md#--learning_rate",
        )
    )

    # Optimizer
    optimizer_choices = _available_optimizer_keys()
    if not optimizer_choices:
        raise RuntimeError("No optimizers available for the current environment.")
    registry._add_field(
        ConfigField(
            name="optimizer",
            arg_name="--optimizer",
            ui_label="Optimizer",
            field_type=FieldType.SELECT,
            tab="training",
            section="optimizer_config",
            default_value="adamw_bf16",
            choices=[{"value": opt, "label": opt} for opt in optimizer_choices],
            dynamic_choices=True,
            validation_rules=[
                ValidationRule(ValidationRuleType.REQUIRED, message="Optimizer is required"),
                ValidationRule(ValidationRuleType.CHOICES, value=optimizer_choices),
            ],
            help_text="The algorithm that adjusts model weights based on training errors. AdamW variants are reliable defaults. 8-bit versions use less memory with minimal quality loss. Prodigy/Adafactor can auto-tune learning rate.",
            tooltip="AdamW variants are most common. 8-bit versions save memory. Prodigy auto-adjusts learning rate.",
            importance=ImportanceLevel.ESSENTIAL,
            order=5,
            documentation="OPTIONS.md#--optimizer",
        )
    )

    # LR Scheduler
    lr_scheduler_choices = [
        "linear",
        "sine",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
    ]
    registry._add_field(
        ConfigField(
            name="lr_scheduler",
            arg_name="--lr_scheduler",
            ui_label="Learning Rate Scheduler",
            field_type=FieldType.SELECT,
            tab="training",
            section="learning_rate",
            default_value="constant_with_warmup",
            choices=[{"value": s, "label": s.replace("_", " ").title()} for s in lr_scheduler_choices],
            validation_rules=[ValidationRule(ValidationRuleType.CHOICES, value=lr_scheduler_choices)],
            help_text="How learning rate changes during training",
            tooltip="Sine and cosine gradually reduce LR. Constant keeps it fixed. Warmup helps stability at start.",
            importance=ImportanceLevel.IMPORTANT,
            order=2,
            documentation="OPTIONS.md#--lr_scheduler",
        )
    )

    # Gradient Accumulation Steps
    registry._add_field(
        ConfigField(
            name="gradient_accumulation_steps",
            arg_name="--gradient_accumulation_steps",
            ui_label="Gradient Accumulation Steps",
            field_type=FieldType.NUMBER,
            tab="model",
            section="memory_optimization",
            default_value=1,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Must be at least 1")],
            help_text="Number of steps to accumulate gradients before updating",
            tooltip="Simulates larger batch sizes without using more VRAM. Effective batch = batch_size * accumulation_steps",
            importance=ImportanceLevel.IMPORTANT,
            order=4,
            documentation="OPTIONS.md#--gradient_accumulation_steps",
        )
    )

    # LR Warmup Steps
    registry._add_field(
        ConfigField(
            name="lr_warmup_steps",
            arg_name="--lr_warmup_steps",
            ui_label="Learning Rate Warmup Steps",
            field_type=FieldType.NUMBER,
            tab="training",
            section="learning_rate",
            default_value=0,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Must be non-negative")],
            help_text="Number of steps to gradually increase LR from 0",
            tooltip="Helps training stability at start. Typically 5-10% of total steps",
            importance=ImportanceLevel.ADVANCED,
            order=3,
        )
    )

    # Max Checkpoints
    registry._add_field(
        ConfigField(
            name="checkpoints_total_limit",
            arg_name="--checkpoints_total_limit",
            ui_label="Maximum Checkpoints to Keep",
            field_type=FieldType.NUMBER,
            tab="training",
            section="checkpointing",
            default_value=5,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="Must be non-negative (0 = unlimited)")
            ],
            help_text="Maximum number of checkpoints to keep on disk",
            tooltip="Older checkpoints are deleted when limit is exceeded. Set to 0 for unlimited",
            importance=ImportanceLevel.ADVANCED,
            order=2,
        )
    )

    # Gradient Checkpointing
    registry._add_field(
        ConfigField(
            name="gradient_checkpointing",
            arg_name="--gradient_checkpointing",
            ui_label="Enable Gradient Checkpointing",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=True,
            help_text="Trade compute for memory by recomputing activations",
            tooltip="Reduces VRAM usage significantly but increases training time by ~20%",
            importance=ImportanceLevel.ADVANCED,
            order=1,
            documentation="OPTIONS.md#--gradient_checkpointing",
        )
    )

    # Gradient Checkpointing Backend
    registry._add_field(
        ConfigField(
            name="gradient_checkpointing_backend",
            arg_name="--gradient_checkpointing_backend",
            ui_label="Gradient Checkpointing Backend",
            field_type=FieldType.SELECT,
            tab="model",
            section="memory_optimization",
            default_value="torch",
            choices=[
                {"value": "torch", "label": "PyTorch layer (recompute)"},
                {"value": "torch-ffn", "label": "PyTorch FFN-only (recompute)"},
                {"value": "unsloth", "label": "Unsloth layer (CPU offload)"},
                {"value": "unsloth-ffn", "label": "Unsloth FFN-only (CPU offload)"},
            ],
            dependencies=[FieldDependency(field="gradient_checkpointing", operator="equals", value=True, action="show")],
            validation_rules=[
                ValidationRule(ValidationRuleType.CHOICES, value=["torch", "torch-ffn", "unsloth", "unsloth-ffn"]),
            ],
            help_text="Unsloth offloads saved activations to CPU (requires CUDA). FFN-only checkpoints the feed-forward network.",
            tooltip="FFN-only variants checkpoint the feed-forward side on supported models for a cheaper memory trade.",
            importance=ImportanceLevel.ADVANCED,
            order=2,
            documentation="OPTIONS.md#--gradient_checkpointing_backend",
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
            help_text="Leave blank to checkpoint every block. Set 2 to group blocks in pairs on supported models.",
            tooltip="For segmented models such as Qwen4, an interval of 2 checkpoints blocks in pairs. With FFN-only checkpointing or Musubi block swap, Qwen4 checkpoints every second block. Add a stride to choose which blocks to skip.",
            importance=ImportanceLevel.ADVANCED,
            order=3,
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
            help_text="With interval 2 and stride 4, checkpoint two blocks, run two normally, then repeat.",
            tooltip="Use with interval as segment width. interval=2 and stride=4 checkpoints two blocks, runs the next two blocks normally, and repeats on supported whole-block paths.",
            importance=ImportanceLevel.ADVANCED,
            order=4,
            documentation="OPTIONS.md#--gradient_checkpointing_segment_stride",
        )
    )

    registry._add_field(
        ConfigField(
            name="gradient_checkpointing_offload_attention",
            arg_name="--gradient_checkpointing_offload_attention",
            ui_label="Offload Attention Activations",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            help_text="Move attention-side saved activations to CPU instead of keeping them in VRAM",
            tooltip="Works on supported attention/FFN split blocks. Best paired with FFN-only checkpointing when attention transfer is cheaper than recompute.",
            importance=ImportanceLevel.ADVANCED,
            order=5,
            documentation="OPTIONS.md#--gradient_checkpointing_offload_attention",
        )
    )

    registry._add_field(
        ConfigField(
            name="gradient_checkpointing_offload_pin_memory_max_buckets",
            arg_name="--gradient_checkpointing_offload_pin_memory_max_buckets",
            ui_label="Offload Pinned Memory Buckets",
            field_type=FieldType.NUMBER,
            tab="model",
            section="memory_optimization",
            default_value=12,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Bucket count must be non-negative")],
            dependencies=[
                FieldDependency(
                    field="gradient_checkpointing_offload_attention", operator="equals", value=True, action="show"
                )
            ],
            help_text="Maximum number of distinct pinned CPU tensor buckets for activation offload",
            tooltip="Set 0 to disable pinned-memory pooling. Once the cap is reached, unseen tensor shapes use normal CPU memory.",
            importance=ImportanceLevel.ADVANCED,
            order=6,
            documentation="OPTIONS.md#--gradient_checkpointing_offload_pin_memory_max_buckets",
        )
    )

    registry._add_field(
        ConfigField(
            name="gradient_checkpointing_offload_prefetch",
            arg_name="--gradient_checkpointing_offload_prefetch",
            ui_label="Prefetch Offloaded Activations",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            dependencies=[
                FieldDependency(
                    field="gradient_checkpointing_offload_attention", operator="equals", value=True, action="show"
                )
            ],
            help_text="Learn activation restore order and prefetch CPU-offloaded tensors back to GPU",
            tooltip="Experimental. Can overlap H2D restore with backward compute after the runtime has observed a stable unpack order.",
            importance=ImportanceLevel.ADVANCED,
            order=7,
            documentation="OPTIONS.md#--gradient_checkpointing_offload_prefetch",
        )
    )

    for order, (name, label, maximum, help_text) in enumerate(
        (
            (
                "qwen4_keep_indexed_layers",
                "Indexed Attention Layers to Keep",
                10,
                "Skip recomputation for the last N indexed attention layers. Requires per-layer checkpointing.",
            ),
            (
                "qwen4_offload_intermediate_layers",
                "Offload Intermediates Through Layer",
                40,
                "Move saved MoE rows and GDN states to CPU through layer N. Use regional Inductor compilation "
                "with gaps between checkpoints or with checkpointing off.",
            ),
            (
                "qwen4_gdn_budget_layers",
                "Gated DeltaNet Layers to Budget",
                28,
                "Apply the activation budget to the first N GDN layers after the n-gram lookup. "
                "Enable regional Inductor compilation and turn off gradient checkpointing.",
            ),
        ),
        start=6,
    ):
        registry._add_field(
            ConfigField(
                name=name,
                arg_name=f"--{name}",
                ui_label=label,
                field_type=FieldType.NUMBER,
                parser_type=ParserType.INTEGER,
                tab="model",
                section="memory_optimization",
                model_specific=list(QWEN4_FAMILIES),
                default_value=0,
                validation_rules=[
                    ValidationRule(ValidationRuleType.MIN, value=0, message="Use 0 to disable this setting."),
                    ValidationRule(ValidationRuleType.MAX, value=maximum, message=f"Select at most {maximum} layers."),
                ],
                help_text=help_text,
                importance=ImportanceLevel.ADVANCED,
                order=order,
                documentation=f"OPTIONS.md#--{name}",
            )
        )
    registry._add_field(
        ConfigField(
            name="qwen4_gdn_memory_budget",
            arg_name="--qwen4_gdn_memory_budget",
            ui_label="Gated DeltaNet Activation Budget",
            field_type=FieldType.NUMBER,
            parser_type=ParserType.FLOAT,
            tab="model",
            section="memory_optimization",
            model_specific=list(QWEN4_FAMILIES),
            default_value=0.60,
            step=0.01,
            dependencies=[FieldDependency(field="qwen4_gdn_budget_layers", operator="greater_than", value=0)],
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="The activation budget must be at least 0."),
                ValidationRule(ValidationRuleType.MAX, value=1, message="The activation budget cannot exceed 1."),
            ],
            help_text="A lower ratio saves fewer intermediate tensors and recomputes more during backward.",
            importance=ImportanceLevel.ADVANCED,
            order=9,
            documentation="OPTIONS.md#--qwen4_gdn_memory_budget",
        )
    )

    # RamTorch Offloading
    registry._add_field(
        ConfigField(
            name="ramtorch",
            arg_name="--ramtorch",
            ui_label="Enable RamTorch",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            platform_specific=["cuda", "rocm"],
            help_text="Replace nn.Linear layers with RamTorch CPU-backed implementations.",
            tooltip="Uses RamTorch to stream Linear weights from CPU with CUDA/ROCm streams. Not available on Apple/MPS.",
            importance=ImportanceLevel.ADVANCED,
            order=5,
            dependencies=[
                FieldDependency(field="musubi_blocks_to_swap", operator="equals", value=0, action="enable"),
            ],
            documentation="OPTIONS.md#--ramtorch",
        )
    )

    registry._add_field(
        ConfigField(
            name="ramtorch_target_modules",
            arg_name="--ramtorch_target_modules",
            ui_label="RamTorch Target Modules",
            field_type=FieldType.TEXT,
            tab="model",
            section="memory_optimization",
            default_value=None,
            help_text="Comma-separated glob list of module names to offload with RamTorch (Linear only).",
            tooltip="Match fully-qualified module names or class names (supports * wildcards). Leave empty to offload all Linear layers.",
            importance=ImportanceLevel.ADVANCED,
            order=6,
            dependencies=[FieldDependency(field="ramtorch", operator="equals", value=True, action="show")],
            documentation="OPTIONS.md#--ramtorch_target_modules",
        )
    )

    registry._add_field(
        ConfigField(
            name="ramtorch_text_encoder",
            arg_name="--ramtorch_text_encoder",
            ui_label="RamTorch Text Encoders",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            help_text="Apply RamTorch to all text encoder Linear layers.",
            tooltip="Replaces text encoder Linear layers with RamTorch variants. Requires --ramtorch.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=7,
            dependencies=[FieldDependency(field="ramtorch", operator="equals", value=True, action="show")],
            documentation="OPTIONS.md#--ramtorch_text_encoder",
        )
    )

    registry._add_field(
        ConfigField(
            name="ramtorch_vae",
            arg_name="--ramtorch_vae",
            ui_label="RamTorch VAE Mid Block",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            help_text="Experimental: Apply RamTorch to VAE mid-block Linear layers.",
            tooltip="Only targets the VAE mid block; convolutions remain untouched. Expected to be low impact.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=8,
            dependencies=[FieldDependency(field="ramtorch", operator="equals", value=True, action="show")],
            documentation="OPTIONS.md#--ramtorch_vae",
        )
    )

    registry._add_field(
        ConfigField(
            name="ramtorch_controlnet",
            arg_name="--ramtorch_controlnet",
            ui_label="RamTorch ControlNet",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            help_text="Apply RamTorch to ControlNet Linear layers when training ControlNet.",
            tooltip="Only used when a ControlNet is being trained. Requires --ramtorch.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=9,
            dependencies=[FieldDependency(field="ramtorch", operator="equals", value=True, action="show")],
            documentation="OPTIONS.md#--ramtorch_controlnet",
        )
    )

    registry._add_field(
        ConfigField(
            name="ramtorch_transformer_percent",
            arg_name="--ramtorch_transformer_percent",
            ui_label="RamTorch Transformer Percent",
            field_type=FieldType.NUMBER,
            tab="model",
            section="memory_optimization",
            default_value=100,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="Percent must be >= 0"),
                ValidationRule(ValidationRuleType.MAX, value=100, message="Percent must be <= 100"),
            ],
            help_text="Percentage (0-100) of transformer Linear layers to offload with RamTorch.",
            tooltip="Offload only a portion of the transformer's Linear layers. 100 = all layers (default), 50 = half the layers.",
            importance=ImportanceLevel.ADVANCED,
            order=10,
            dependencies=[FieldDependency(field="ramtorch", operator="equals", value=True, action="show")],
            documentation="OPTIONS.md#--ramtorch_transformer_percent",
        )
    )

    registry._add_field(
        ConfigField(
            name="ramtorch_text_encoder_percent",
            arg_name="--ramtorch_text_encoder_percent",
            ui_label="RamTorch Text Encoder Percent",
            field_type=FieldType.NUMBER,
            tab="model",
            section="memory_optimization",
            default_value=100,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="Percent must be >= 0"),
                ValidationRule(ValidationRuleType.MAX, value=100, message="Percent must be <= 100"),
            ],
            help_text="Percentage (0-100) of text encoder Linear layers to offload with RamTorch.",
            tooltip="Offload only a portion of the text encoder's Linear layers. 100 = all layers (default), 50 = half the layers.",
            importance=ImportanceLevel.ADVANCED,
            order=11,
            dependencies=[FieldDependency(field="ramtorch_text_encoder", operator="equals", value=True, action="show")],
            documentation="OPTIONS.md#--ramtorch_text_encoder_percent",
        )
    )

    registry._add_field(
        ConfigField(
            name="ramtorch_disable_sync_hooks",
            arg_name="--ramtorch_disable_sync_hooks",
            ui_label="Disable RamTorch Sync Hooks",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            help_text="Disable CUDA synchronization hooks added after RamTorch layers.",
            tooltip="Sync hooks fix race conditions in RamTorch but add overhead. Only disable if you experience issues.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=12,
            dependencies=[FieldDependency(field="ramtorch", operator="equals", value=True, action="show")],
            documentation="OPTIONS.md#--ramtorch_disable_sync_hooks",
        )
    )

    registry._add_field(
        ConfigField(
            name="ramtorch_disable_extensions",
            arg_name="--ramtorch_disable_extensions",
            ui_label="Disable RamTorch Extensions",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=True,
            help_text="Only apply RamTorch to Linear layers, skip Embedding/RMSNorm/LayerNorm/Conv.",
            tooltip="Use this to disable SimpleTuner's RamTorch extensions for Embedding, RMSNorm, LayerNorm, and Conv layers.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=13,
            dependencies=[FieldDependency(field="ramtorch", operator="equals", value=True, action="show")],
            documentation="OPTIONS.md#--ramtorch_disable_extensions",
        )
    )

    registry._add_field(
        ConfigField(
            name="offload_during_save",
            arg_name="--offload_during_save",
            ui_label="Offload During Save",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="memory_optimization",
            default_value=False,
            help_text="Temporarily move models to CPU when checkpoints are written to avoid VRAM pressure.",
            tooltip="Helps avoid CUDA OOMs during fp8 checkpoint saves; the model is restored immediately afterwards.",
            importance=ImportanceLevel.ADVANCED,
            order=10,
            documentation="OPTIONS.md#--offload_during_save",
        )
    )

    registry._add_field(
        ConfigField(
            name="musubi_blocks_to_swap",
            arg_name="--musubi_blocks_to_swap",
            ui_label="Musubi Blocks To Swap",
            field_type=FieldType.NUMBER,
            tab="model",
            section="memory_optimization",
            default_value=0,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0, message="Blocks to swap must be non-negative"),
            ],
            help_text=("Offload the last N transformer blocks to CPU and stream weights per block during forward."),
            tooltip=(
                "Musubi-style block weight offload; reduces VRAM at a performance cost. "
                "Leave at 0 to disable. Incompatible with RamTorch."
            ),
            importance=ImportanceLevel.ADVANCED,
            model_specific=[
                "longcat_video",
                "wan",
                "wan_s2v",
                "infinitetalk",
                "ltxvideo",
                "ltxvideo2",
                "kandinsky5-video",
                "kandinsky6_video",
                *QWEN4_FAMILIES,
                "qwen_image",
                "flux",
                "flux2",
                "cosmos2image",
                "hunyuanvideo",
            ],
            order=11,
            dependencies=[FieldDependency(field="ramtorch", operator="equals", value=False, action="enable")],
            documentation="OPTIONS.md#--musubi_blocks_to_swap",
        )
    )

    registry._add_field(
        ConfigField(
            name="musubi_block_swap_device",
            arg_name="--musubi_block_swap_device",
            ui_label="Musubi Block Swap Device",
            field_type=FieldType.TEXT,
            tab="model",
            section="memory_optimization",
            default_value="cpu",
            help_text="Device where swapped transformer blocks are kept when musubi block swap is enabled.",
            tooltip="Use CPU by default. Provide a device string like cpu or cuda:0.",
            importance=ImportanceLevel.ADVANCED,
            model_specific=[
                "longcat_video",
                "wan",
                "wan_s2v",
                "infinitetalk",
                "ltxvideo",
                "ltxvideo2",
                "kandinsky5-video",
                "kandinsky6_video",
                *QWEN4_FAMILIES,
                "qwen_image",
                "flux",
                "flux2",
                "cosmos2image",
                "hunyuanvideo",
            ],
            order=12,
            dependencies=[
                FieldDependency(field="musubi_blocks_to_swap", operator="greater_than", value=0, action="show"),
                FieldDependency(field="ramtorch", operator="equals", value=False, action="enable"),
            ],
            documentation="OPTIONS.md#--musubi_block_swap_device",
        )
    )

    # Train Text Encoder
    registry._add_field(
        ConfigField(
            name="train_text_encoder",
            arg_name="--train_text_encoder",
            ui_label="Train Text Encoder",
            field_type=FieldType.CHECKBOX,
            tab="training",
            section="text_encoder",
            default_value=False,
            help_text="Train the text encoder alongside the diffusion model. Generally only recommended for SD 1.x and SD 2.x; newer architectures (SDXL, Flux) typically don't benefit and it significantly increases VRAM usage.",
            tooltip="Can improve concept learning for older models but uses more VRAM. Not recommended for LoRA or modern architectures.",
            importance=ImportanceLevel.ADVANCED,
            order=1,
        )
    )

    # Text Encoder LR
    registry._add_field(
        ConfigField(
            name="text_encoder_lr",
            arg_name="--text_encoder_lr",
            ui_label="Text Encoder Learning Rate",
            field_type=FieldType.NUMBER,
            tab="training",
            section="text_encoder",
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Must be positive")],
            help_text="Separate learning rate for text encoder",
            tooltip="Usually lower than main LR. If not set, uses main learning rate",
            importance=ImportanceLevel.ADVANCED,
            order=4,
            dependencies=[FieldDependency(field="train_text_encoder", operator="equals", value=True, action="show")],
        )
    )

    # LR Number of Cycles
    registry._add_field(
        ConfigField(
            name="lr_num_cycles",
            arg_name="--lr_num_cycles",
            ui_label="LR Scheduler Cycles",
            field_type=FieldType.NUMBER,
            tab="training",
            section="learning_rate",
            default_value=1,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Must have at least 1 cycle")],
            dependencies=[
                FieldDependency(field="lr_scheduler", operator="equals", value="cosine_with_restarts", action="show")
            ],
            help_text="Number of cosine annealing cycles",
            tooltip="Only used with cosine_with_restarts scheduler. More cycles = more LR resets.",
            importance=ImportanceLevel.ADVANCED,
            order=5,
        )
    )

    # LR Power
    registry._add_field(
        ConfigField(
            name="lr_power",
            arg_name="--lr_power",
            ui_label="LR Polynomial Power",
            field_type=FieldType.NUMBER,
            tab="training",
            section="learning_rate",
            default_value=0.8,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0.1, message="Power should be positive")],
            dependencies=[FieldDependency(field="lr_scheduler", operator="equals", value="polynomial", action="show")],
            help_text="Power for polynomial decay scheduler",
            tooltip="1.0 = linear decay, 2.0 = quadratic decay. Higher = stays high longer then drops faster.",
            importance=ImportanceLevel.ADVANCED,
            order=6,
        )
    )

    # Use Soft Min SNR
    registry._add_field(
        ConfigField(
            name="use_soft_min_snr",
            arg_name="--use_soft_min_snr",
            ui_label="Use Soft Min-SNR",
            field_type=FieldType.CHECKBOX,
            tab="training",
            section="loss_functions",
            subsection="advanced",
            default_value=False,
            dependencies=[FieldDependency(field="snr_gamma", operator="greater_than", value=0, action="show")],
            help_text="Use soft clamping instead of hard clamping for Min-SNR",
            tooltip="Smoother transition at the clamping boundary. May improve training stability.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=8,
            documentation="OPTIONS.md#--use_soft_min_snr",
        )
    )

    # Use EMA Toggle
    registry._add_field(
        ConfigField(
            name="use_ema",
            arg_name="--use_ema",
            ui_label="Enable EMA",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="ema_config",
            default_value=False,
            checkbox_label="Use EMA",
            help_text="Maintain an exponential moving average copy of the model during training.",
            tooltip="Improves convergence stability at the cost of extra memory and compute.",
            importance=ImportanceLevel.ADVANCED,
            order=0,
            documentation="OPTIONS.md#--use_ema",
        )
    )

    # EMA Device
    registry._add_field(
        ConfigField(
            name="ema_device",
            arg_name="--ema_device",
            ui_label="EMA Device",
            field_type=FieldType.SELECT,
            tab="model",
            section="ema_config",
            default_value="cpu",
            choices=[
                {"value": "accelerator", "label": "Training Accelerator"},
                {"value": "cpu", "label": "CPU"},
            ],
            dependencies=[FieldDependency(field="use_ema", operator="equals", value=True, action="show")],
            help_text="Where to keep the EMA weights in-between updates.",
            tooltip="'Accelerator' keeps EMA on the training device for fastest updates. 'CPU' allows moving weights off-device.",
            importance=ImportanceLevel.ADVANCED,
            order=1,
            documentation="OPTIONS.md#--ema_device",
        )
    )

    # EMA CPU Only
    registry._add_field(
        ConfigField(
            name="ema_cpu_only",
            arg_name="--ema_cpu_only",
            ui_label="EMA on CPU Only",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="ema_config",
            default_value=False,
            dependencies=[FieldDependency(field="use_ema", operator="equals", value=True, action="show")],
            checkbox_label="Keep EMA on CPU only",
            help_text="Keep EMA weights exclusively on CPU even when ema_device would normally move them.",
            tooltip="Combine with ema_device=cpu to avoid shuttling weights; trades speed for lower VRAM use.",
            importance=ImportanceLevel.ADVANCED,
            order=2,
            documentation="OPTIONS.md#--ema_cpu_only",
        )
    )

    # EMA Update Interval
    registry._add_field(
        ConfigField(
            name="ema_update_interval",
            arg_name="--ema_update_interval",
            ui_label="EMA Update Interval",
            field_type=FieldType.NUMBER,
            tab="model",
            section="ema_config",
            default_value=1,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Must update at least every step")],
            dependencies=[FieldDependency(field="use_ema", operator="equals", value=True, action="show")],
            help_text="Update EMA weights every N optimizer steps",
            tooltip="Higher values = faster training but less smooth EMA. Default: 10",
            importance=ImportanceLevel.ADVANCED,
            order=3,
            documentation="OPTIONS.md#--ema_update_interval",
        )
    )

    # EMA Foreach Disable
    registry._add_field(
        ConfigField(
            name="ema_foreach_disable",
            arg_name="--ema_foreach_disable",
            ui_label="Disable EMA Foreach Ops",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="ema_config",
            default_value=False,
            dependencies=[FieldDependency(field="use_ema", operator="equals", value=True, action="show")],
            checkbox_label="Disable torch.foreach",
            help_text="Fallback to standard tensor ops instead of torch.foreach updates.",
            tooltip="Enable if your hardware or backend has issues with torch.foreach kernels.",
            importance=ImportanceLevel.ADVANCED,
            order=4,
            documentation="OPTIONS.md#--ema_foreach_disable",
        )
    )

    # EMA Decay
    registry._add_field(
        ConfigField(
            name="ema_decay",
            arg_name="--ema_decay",
            ui_label="EMA Decay",
            field_type=FieldType.NUMBER,
            tab="model",
            section="ema_config",
            default_value=0.995,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0.0, message="Must be positive"),
                ValidationRule(ValidationRuleType.MAX, value=0.9999, message="Must be less than 1"),
            ],
            dependencies=[FieldDependency(field="use_ema", operator="equals", value=True, action="show")],
            help_text="Smoothing factor for EMA updates (closer to 0.9999 = slower drift).",
            tooltip="Try 0.999 for responsive EMA, 0.9999 for extra smoothness.",
            importance=ImportanceLevel.ADVANCED,
            order=5,
            documentation="OPTIONS.md#--ema_decay",
        )
    )

    registry._add_field(
        ConfigField(
            name="ema_warmup_steps",
            arg_name="--ema_warmup_steps",
            ui_label="EMA Copy-Through Steps",
            field_type=FieldType.NUMBER,
            tab="model",
            section="ema_config",
            default_value=0,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Must be non-negative")],
            dependencies=[FieldDependency(field="use_ema", operator="equals", value=True, action="show")],
            help_text="Copy current weights into EMA before this optimizer step, then use the configured decay.",
            tooltip="Matches recipes that defer EMA smoothing while preserving current weights during warmup.",
            importance=ImportanceLevel.ADVANCED,
            order=6,
            documentation="OPTIONS.md#--ema_warmup_steps",
        )
    )
