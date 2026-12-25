"""Fine-tune Cloudflare's Clef-2 joint schema head or its Qwen4 backbone adapters."""

import json
from pathlib import Path

import torch
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from simpletuner.helpers.models.common import PipelineTypes, PredictionTypes
from simpletuner.helpers.models.qwen4.memory import offload_ngram_tables
from simpletuner.helpers.models.qwen4.model import Qwen4Base
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training.context_parallel import normalize_context_parallel_size

REPO = "Cloudflare/clef-2"
REVISION = "0fe0dd34811ce7402715d7f37ea48ae3147394df"


def _trainable_head_class(joint_schema_head):
    """Add SimpleTuner checkpoint support to the release class without changing its parameter names."""

    class ClefHead(joint_schema_head, ModelMixin, ConfigMixin):
        @register_to_config
        def __init__(self, *, head_config):
            super().__init__(**head_config)
            self.gradient_checkpointing = False

        def enable_gradient_checkpointing(self):
            self.gradient_checkpointing = True

        def disable_gradient_checkpointing(self):
            self.gradient_checkpointing = False

        def forward(self, *inputs):
            if self.gradient_checkpointing and self.training:
                return checkpoint(super().forward, *inputs, use_reentrant=False)
            return super().forward(*inputs)

    return ClefHead


class ClefPipeline:
    """Export only the two head files consumed by Cloudflare's load_release_model."""

    def __init__(self, head):
        self.head = head

    def save_pretrained(self, save_directory, *, safe_serialization=True):
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_file(self.head.state_dict(), directory / "joint_head.safetensors")
        (directory / "joint_head_config.json").write_text(json.dumps(self.head.config.head_config, indent=2) + "\n")


def decision_loss(records, targets, logits):
    """Average labelled questions per record, then weight records equally."""
    losses, accuracies = [], []
    for record, labels, scores in zip(records, targets, logits, strict=True):
        field_losses, correct = [], []
        for question, options in zip(record.questions, scores, strict=True):
            if question.question_id not in labels:
                continue
            index = question.option_ids.index(labels[question.question_id])
            field_losses.append(-options.float().log_softmax(-1)[index])
            correct.append(options.detach().argmax(-1) == index)
        losses.append(torch.stack(field_losses).mean())
        accuracies.append(torch.stack(correct).float().mean())
    return torch.stack(losses).mean(), {"decision/accuracy": torch.stack(accuracies).mean()}


class Clef2(Qwen4Base):
    NAME = "Clef-2"
    MODEL_DESCRIPTION = (
        "Train a joint decision head or Qwen4 adapters on typed questions about text, JSON, images and video."
    )
    RELEASE = REPO
    REVISION = REVISION
    PREDICTION_TYPE = PredictionTypes.DECISION
    PROGRESS_LOSS_KEYS = ("decision/accuracy",)
    DEFAULT_MODEL_FLAVOUR = "base"
    HUGGINGFACE_PATHS = {DEFAULT_MODEL_FLAVOUR: REPO}
    DEFAULT_PIPELINE_TYPE = PipelineTypes.DECISION
    PIPELINE_CLASSES = {PipelineTypes.DECISION: ClefPipeline}

    def check_user_config(self):
        super().check_user_config()
        if self.config.model_type == "lora":
            self._check_adapter_config()
        elif self.config.model_type == "full":
            if (normalize_context_parallel_size(getattr(self.config, "context_parallel_size", None)) or 1) > 1:
                raise ValueError("Clef-2 context parallelism requires Qwen4 backbone adapters.")
            if (
                getattr(self.config, "qwen4_keep_indexed_layers", 0)
                or getattr(self.config, "qwen4_gdn_budget_layers", 0)
                or getattr(self.config, "qwen4_offload_intermediate_layers", 0)
                or (getattr(self.config, "gradient_checkpointing_interval", None) or 1) > 1
                or getattr(self.config, "gradient_checkpointing_segment_stride", None)
                or getattr(self.config, "gradient_checkpointing_backend", None) not in (None, "torch")
            ):
                raise ValueError(
                    "Clef-2 head training checkpoints the entire head. Decoder activation settings require backbone adapters."
                )
        else:
            raise ValueError("Select Full to train the Clef-2 decision head or LoRA to adapt the Qwen4 backbone.")

    def _load_backbone(self, path, **kwargs):
        backbone, info = super()._load_backbone(path, output_loading_info=True, **kwargs)
        if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")):
            raise RuntimeError(f"Incomplete Clef-2 backbone: {info}")
        return backbone

    def load_model(self, move_to_device=True):
        path = self.resolve_source()

        def release_function(name):
            return get_class_from_dynamic_module(f"joint_schema_model.{name}", str(path), local_files_only=True)

        self.encode_record = release_function("encode_record")
        self.collate_records = release_function("collate_records")
        head_class = _trainable_head_class(release_function("JointSchemaHead"))
        head_config = json.loads((path / "joint_head_config.json").read_text())
        head = head_class(head_config=head_config)
        head.load_state_dict(load_file(path / "joint_head.safetensors"), strict=True)
        head.to(device=self.accelerator.device, dtype=self.config.weight_dtype)

        self._load_training_backbone(path)
        if head_config["hidden_size"] != self.model.config.text_config.hidden_size:
            raise ValueError("Clef-2 decision head and backbone hidden sizes must match.")
        # Only the component that owns the trainable weights goes through Accelerate.
        if self.config.model_type == "lora":
            self.head = head.eval().requires_grad_(False)
        else:
            self.backbone = self.model.eval().requires_grad_(False)
            self.model = head.train()
            self.MODEL_CLASS = head_class
            self.MODEL_SUBFOLDER = "head"
            self.REGIONAL_COMPILE_REPEATED_BLOCKS = False
            if not self.config.musubi_blocks_to_swap and not self._ramtorch_enabled():
                if self.accelerator.device.type != "cpu":
                    offload_ngram_tables(self.backbone.model.language_model.layers)
                self.backbone.to(self.accelerator.device)

    def get_offload_component(self):
        if self.config.model_type == "full":
            return self.backbone
        return super().get_offload_component()

    def unload(self):
        self.backbone = self.head = None
        self.encode_record = self.collate_records = None
        super().unload()

    def _encode_record(self, record, max_length):
        return self.encode_record(self.tokenizer, record, max_length=max_length, processor=self.processor)

    def prepare_batch(self, batch, state):
        return dict(super().prepare_batch(batch, state), targets=batch["targets"])

    def model_predict(self, prepared_batch, custom_timesteps=None):
        ids, mask = prepared_batch["input_ids"], prepared_batch["attention_mask"]
        if self.config.model_type == "lora":
            backbone, head = self.model, self.head
            weights = self.get_trained_component().get_output_embeddings().weight
        else:
            backbone, head = self.backbone, self.model
            weights = backbone.get_output_embeddings().weight
        with torch.set_grad_enabled(self.config.model_type == "lora" and torch.is_grad_enabled()):
            hidden = backbone(input_ids=ids, attention_mask=mask, hidden_states_only=True, **prepared_batch["media"])
        logits = head(hidden.to(self.config.weight_dtype), ids, mask, prepared_batch["records"], weights)
        return {"logits": logits}

    def loss_with_logs(self, prepared_batch, model_output, apply_conditioning_mask=True):
        return decision_loss(prepared_batch["records"], prepared_batch["targets"], model_output["logits"])

    def get_pipeline(self, pipeline_type=PipelineTypes.DECISION, load_base_model=True):
        if self.config.model_type != "full":
            raise ValueError("Save Clef-2 backbone adapters using the Qwen4 adapter exporter.")
        return ClefPipeline(self.get_trained_component())


ModelRegistry.register("clef2", Clef2)
