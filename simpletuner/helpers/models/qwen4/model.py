"""Shared Qwen4 MoE backbone and autoregressive training."""

import json
import logging
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from safetensors.torch import load_file, save_file
from torch.nn.utils.rnn import pad_sequence
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.utils import is_triton_available

from simpletuner.helpers.acceleration import AccelerationBackend, AccelerationPreset
from simpletuner.helpers.models.common import ModelFoundation, ModelTypes, PipelineTypes, PredictionTypes
from simpletuner.helpers.models.qwen4.activations import Qwen4Activations
from simpletuner.helpers.models.qwen4.lokr import lokr_preset
from simpletuner.helpers.models.qwen4.memory import offload_ngram_tables, quantize_experts
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager
from simpletuner.helpers.training.context_parallel import (
    normalize_context_parallel_size,
    normalize_context_parallel_strategy,
)
from simpletuner.helpers.training.nextlat import nextlat_enabled_from_config
from simpletuner.helpers.training.quantisation import QWEN4_INT8_PRESETS, get_pipeline_quantization_builder

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


DEFAULT_CONTEXT_LENGTH = 16384


def next_token_loss(hidden, weight, labels, evaluator=None):
    targets = labels[:, 1:]
    rows, tokens = torch.where(targets.ne(-100))
    states = hidden[rows, tokens].to(weight.dtype)
    labels = targets[rows, tokens]
    if evaluator is not None:
        return evaluator.evaluate(states, weight, labels)
    if states.shape[0] == 0:
        # A CP shard can contain only prompt tokens. Keep its backward collectives in the graph.
        return torch.nn.functional.linear(states, weight).sum()
    if (
        states.is_cuda
        and torch.version.cuda is not None
        and states.dtype == torch.bfloat16
        and states.requires_grad
        and not weight.requires_grad
        and is_triton_available()
    ):
        from .frozen_head import FrozenHeadLoss

        return FrozenHeadLoss.apply(states, weight, labels)

    return torch.nn.functional.linear_cross_entropy(
        states,
        weight,
        labels,
        options=torch.nn.LinearCrossEntropyOptions(batch_chunk_size=128),
    )


def load_processor(path):
    processor = get_class_from_dynamic_module("processing_qwen4.Qwen4VLProcessor", str(path), local_files_only=True)
    # Use the processor's bundled tokenizer directly. AutoTokenizer scans even
    # the optional XGrammar import in its SGLang generation hook.
    package = processor.__module__.rpartition(".")[0]
    tokenizer = import_module(".tokenization_qwen4", package).Qwen4Tokenizer
    tokenizer = tokenizer.from_pretrained(path, local_files_only=True)
    processor = processor.from_pretrained(path, tokenizer=tokenizer, local_files_only=True)
    encoder = import_module(".encoding_qwen4", package).Qwen4ChatEncoder(tokenizer)
    return processor, encoder


def encode_record(record, encoder, processor, max_length):
    tokenizer = processor.tokenizer
    placed = set()
    if "text" in record:
        ids = tokenizer.tokenize_segment(record["text"], allow_special=False) + [tokenizer.eos_token_id]
        labels = ids
    else:
        messages = record["messages"].copy()
        placed = {part["type"] for m in messages if isinstance(m.get("content"), list) for part in m["content"]}
        visuals = [{"type": kind} for kind in ("image", "video") if kind not in placed for _ in record.get(kind + "s", [])]
        if visuals:
            index = int(messages[0]["role"] == "system")
            content = messages[index]["content"]
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            messages[index] = dict(messages[index], content=visuals + parts)
        reasoning = "high" if any("reasoning_content" in message for message in messages) else "off"
        ids, labels = encoder.render_tokens_and_labels(messages, tools=record.get("tools"), reasoning_effort=reasoning)
    inputs = processor(
        input_ids=ids,
        images=record.get("images") or None,
        videos=record.get("videos") or None,
        return_tensors="pt",
        **record.get("media_kwargs", {}),
    )
    tokens = inputs["input_ids"][0]
    if max_length is not None and len(tokens) > max_length:
        raise ValueError(
            f"Record needs {len(tokens)} tokens after media expansion. Increase tokenizer_max_length ({max_length}) or shorten the record."
        )
    target = torch.full_like(tokens, -100)
    if "completion_turns" in record or (len(tokens) != len(labels) and placed.intersection({"image", "video"})):
        # Vision expansion can move each assistant turn by a different offset.
        # Only the template can emit this control token.
        (marker,) = tokenizer.tokenize_segment("<|im_start|>", allow_special=True)
        starts = [i for i, token in enumerate(ids) if token == marker] + [len(ids)]
        expanded = tokens.eq(marker).nonzero().flatten().tolist()
        first = len(expanded) - record.get("completion_turns", len(expanded))
        for start, end, dest in zip(starts[first:-1], starts[first + 1 :], expanded[first:], strict=True):
            if any(label != -100 for label in labels[start:end]):
                target[dest : dest + end - start] = torch.tensor(labels[start:end])
    else:
        target[-len(labels) :] = torch.tensor(labels)
    supervised = target.ne(-100)
    if not supervised[1:].any() or not torch.equal(tokens[supervised], target[supervised]):
        raise ValueError("Qwen4 needs at least one correctly aligned next-token target.")
    inputs["labels"] = target.unsqueeze(0)
    return inputs


def collate_records(rows, pad_id, device):
    padding = {"input_ids": pad_id, "attention_mask": 0, "labels": -100, "mm_token_type_ids": 0}
    batch = {}
    for key in (*padding, "pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
        values = [row[key] for row in rows if key in row]
        if key in padding:
            batch[key] = pad_sequence([item[0] for item in values], batch_first=True, padding_value=padding[key])
        elif values:
            batch[key] = torch.cat(values)
    return {key: value.to(device) for key, value in batch.items()}


class Qwen4Base(ModelFoundation):
    MODEL_TYPE = ModelTypes.TRANSFORMER
    MODEL_SUBFOLDER = "transformer"
    TEXT_ENCODER_CONFIGURATION = {}
    AUTOENCODER_CLASS = None
    ENABLED_IN_WIZARD = False
    SUPPORTS_CONTROLNET = False
    MODEL_LICENSE = "apache-2.0"
    REGIONAL_COMPILE_REPEATED_BLOCKS = True
    SUPPORTED_BASE_PRECISIONS = QWEN4_INT8_PRESETS | {"no_change"}
    DEFAULT_LORA_TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"]
    DEFAULT_LYCORIS_TARGET = ["Attention"]
    DEFAULT_LORA_EXCLUDE_TARGETS = r"model\.visual\..*"
    SUPPORTS_LORA = True
    lycoris_preset = staticmethod(lokr_preset)

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self.model = self.vae = self.tokenizers = self.text_encoders = None

    def check_user_config(self):
        if getattr(self.config, "scheduled_sampling_max_step_offset", 0) or getattr(
            self.config, "scheduled_sampling_reflexflow", False
        ):
            raise ValueError(f"{self.NAME} does not support scheduled sampling or ReflexFlow.")
        if self.xm_config.enabled or nextlat_enabled_from_config(self.config):
            raise ValueError(f"{self.NAME} does not support XM or NextLat.")
        if self.config.trust_remote_code is not True:
            raise ValueError(
                f"{self.NAME} requires --trust_remote_code for the model and tokenizer. Only enable it for trusted sources."
            )
        if self.config.train_text_encoder or self.config.controlnet or self.config.distillation_method:
            raise ValueError(f"{self.NAME} requires supervised training without a separate text encoder or ControlNet.")
        if self.config.fsdp_enable:
            raise ValueError(f"{self.NAME} does not support FSDP.")
        if getattr(self.config, "quantize_activations", False):
            raise ValueError(f"{self.NAME} supports weight-only quantization.")
        if self.config.quantization_config is not None:
            raise ValueError(f"{self.NAME} does not support a custom quantization_config.")
        supported = self.SUPPORTED_BASE_PRECISIONS if self.config.model_type == "lora" else {"no_change"}
        if self.config.base_model_precision not in supported:
            raise ValueError(f"{self.NAME} supports these base_model_precision values: {', '.join(sorted(supported))}.")
        if self.config.tokenizer_max_length is not None and not 2 <= self.config.tokenizer_max_length <= 1048576:
            raise ValueError(f"{self.NAME} requires tokenizer_max_length between 2 and 1048576.")
        if self.config.pretrained_model_name_or_path == self.RELEASE and not self.config.revision:
            self.config.revision = self.REVISION

    def resolve_source(self):
        self.check_user_config()
        source = self.config.pretrained_model_name_or_path
        return Path(source) if Path(source).is_dir() else Path(snapshot_download(source, revision=self.config.revision))

    def prepare_batch(self, batch, state):
        encoded = [
            self._encode_record(record, self.config.tokenizer_max_length or DEFAULT_CONTEXT_LENGTH)
            for record in batch["records"]
        ]
        inputs = self.collate_records(encoded, self.tokenizer.pad_token_id, self.accelerator.device)
        return dict(
            inputs,
            data_backend_id=batch["data_backend_id"],
            is_regularisation_data=batch.get("is_regularisation_data", False),
        )

    def unload(self):
        self.processor = self.tokenizer = self.encoder = None
        super().unload()

    def _encode_prompts(self, prompts, is_negative_prompt=False):
        raise NotImplementedError(f"{self.NAME} tokenizes complete records.")

    def convert_text_embed_for_pipeline(self, text_embedding):
        raise NotImplementedError(f"{self.NAME} does not use cached text embeddings.")

    convert_negative_text_embed_for_pipeline = convert_text_embed_for_pipeline

    @classmethod
    def max_swappable_blocks(cls, config=None):
        # The 35B-A3B decoder has 40 layers. Musubi keeps one resident.
        return 39

    @classmethod
    def get_acceleration_presets(cls):
        return [
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="decoder",
                name="Decoder projections (CUDA/ROCm)",
                description="Stream language decoder projections and look up n-gram embeddings on CPU.",
                tab="basic",
                tradeoff_vram="Packed experts remain on the accelerator.",
                tradeoff_speed="Transfers projection weights during forward and backward.",
                tradeoff_notes="Use Musubi instead to offload entire decoder blocks.",
                requires_cuda=True,
                config={"ramtorch": True, "ramtorch_target_modules": "model.language_model.layers.*"},
            )
        ]

    def _check_adapter_config(self):
        Qwen4Activations.from_config(self.config)
        if self.config.model_type != "lora" or self.config.lora_type.lower() not in ("standard", "lycoris"):
            raise ValueError(f"Select standard LoRA or LyCORIS LoKr for {self.NAME}.")
        if self.config.lora_type.lower() == "lycoris":
            if not getattr(self.config, "lycoris_config", None):
                raise ValueError("Qwen4 LoKr requires a LyCORIS configuration file.")
            self.lycoris_preset(json.loads(Path(self.config.lycoris_config).read_text()))
        if (normalize_context_parallel_size(getattr(self.config, "context_parallel_size", None)) or 1) > 1:
            strategy = normalize_context_parallel_strategy(getattr(self.config, "context_parallel_comm_strategy", None))
            if strategy != "allgather":
                raise ValueError("Qwen4 context parallelism requires context_parallel_comm_strategy=allgather.")

    def before_accelerator_prepare(self):
        # Each rank loads the same frozen table. DDP would allocate another 38 GiB to broadcast it.
        model = self.get_trained_component(unwrap_model=False)
        tables = {
            name
            for name, param in model.named_parameters()
            if name.endswith(".ple.ple_embedding.ngram_embedding.weight") and not param.requires_grad
        }
        if tables:
            model._ddp_params_and_buffers_to_ignore = set(getattr(model, "_ddp_params_and_buffers_to_ignore", ())) | tables

    def _load_backbone(self, path, **kwargs):
        from .training import Qwen4TrainingModel

        self.processor, self.encoder = load_processor(path)
        self.tokenizer = self.processor.tokenizer
        return Qwen4TrainingModel.from_pretrained(
            path,
            dtype=self.config.weight_dtype,
            attn_implementation="sdpa",
            use_kernels=False,
            local_files_only=True,
            **kwargs,
        )

    def _load_training_backbone(self, path):
        offload = self.config.musubi_blocks_to_swap or self._ramtorch_enabled()
        kwargs = {}
        if self.config.quantize_via == "pipeline" and self.config.base_model_precision != "no_change":
            if self.config.base_model_precision == "int8-sdnq":
                from simpletuner.helpers.training.quantisation import sdnq_training_options

                options = sdnq_training_options(self.config, self.config.base_model_precision)
                from sdnq import SDNQConfig

                kwargs["quantization_config"] = SDNQConfig(is_training=True, **options)
            else:
                builder = get_pipeline_quantization_builder(self.config.base_model_precision)
                kwargs["quantization_config"] = builder(
                    self.config.weight_dtype, {"modules_to_not_convert": ["lm_head", "model.visual"]}, "transformers"
                )
            kwargs["device_map"] = {"": "cpu" if offload else self.accelerator.device}
        self.model = self._load_backbone(path, **kwargs)
        self.MODEL_CLASS = type(self.model)

        if self.config.model_type == "lora":
            self.model.activations = Qwen4Activations.from_config(self.config)
            self.apply_gradient_checkpointing_settings()
        if offload:
            offload_ngram_tables(self.model.model.language_model.layers)
        if "quantization_config" in kwargs:
            self.post_quantization_setup()
        if self.config.musubi_blocks_to_swap:
            self.model._musubi_block_swap = MusubiBlockSwapManager.build(
                depth=len(self.model.model.language_model.layers),
                blocks_to_swap=self.config.musubi_blocks_to_swap,
                swap_device=self.config.musubi_block_swap_device,
                logger=logging.getLogger(__name__),
            )
        if self._ramtorch_enabled() and not self._ramtorch_base_deferred_until_after_quantization():
            self.apply_ramtorch_to_transformer()

    def post_quantization_setup(self):
        if self.config.base_model_precision != "no_change":
            self.model.model.language_model.set_experts_implementation("grouped_mm")
            quantize_experts(self.model.model.language_model.layers, self.config)

    def apply_ramtorch_to_transformer(self):
        percent = self._ramtorch_transformer_percent()
        if percent == 0:
            return 0
        return self._apply_ramtorch_layers(
            self.model.model.language_model.layers,
            "model.language_model.layers",
            percent=percent,
            prefetch_root=self.model.model.language_model,
        )

    @contextmanager
    def training_step_context(self):
        if self.accelerator.device.type != "cuda" or torch.version.cuda is None:
            yield
            return
        # Rounding partial BF16 sums in the residual gates can change expert selection
        # when CP changes the GEMM shape. Use the same reductions during checkpoint replay.
        matmul = torch.backends.cuda.matmul
        previous = (matmul.allow_bf16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction_split_k)
        matmul.allow_bf16_reduced_precision_reduction = (False, False)
        try:
            yield
        finally:
            matmul.allow_bf16_reduced_precision_reduction = previous

    def save_lora_weights(self, save_directory, transformer_lora_layers, **kwargs):
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        source = self.config.pretrained_model_name_or_path
        self.lora_config.base_model_name_or_path = None if Path(source).is_dir() else source
        self.lora_config.revision = self.config.revision
        self.lora_config.save_pretrained(directory)
        weights = {"base_model.model." + key: value for key, value in transformer_lora_layers.items()}
        save_file(weights, directory / "adapter_model.safetensors", metadata={"format": "pt"})

    def load_lora_weights(self, models, input_dir):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        model = self.accelerator.unwrap_model(models.pop())
        state = {
            k.removeprefix("base_model.model."): v
            for k, v in load_file(Path(input_dir) / "adapter_model.safetensors").items()
        }
        if state.keys() != get_peft_model_state_dict(model).keys():
            raise ValueError("Qwen4 checkpoint adapter targets do not match this run.")
        set_peft_model_state_dict(model, state)


class Qwen4(Qwen4Base):
    NAME = "Qwen4"
    MODEL_DESCRIPTION = "Tune Qwen4 on text and conversations with optional images and videos."
    RELEASE = REPO
    REVISION = REVISION
    PREDICTION_TYPE = PredictionTypes.AUTOREGRESSIVE_NEXT_TOKEN
    DEFAULT_MODEL_FLAVOUR = "35b-a3b"
    HUGGINGFACE_PATHS = {DEFAULT_MODEL_FLAVOUR: REPO}
    DEFAULT_PIPELINE_TYPE = PipelineTypes.LANGUAGE
    PIPELINE_CLASSES = {PipelineTypes.LANGUAGE: PeftModel}
    collate_records = staticmethod(collate_records)

    def check_user_config(self):
        super().check_user_config()
        self._check_adapter_config()

    def load_model(self, move_to_device=True):
        self._load_training_backbone(self.resolve_source())

    def _encode_record(self, record, max_length):
        return encode_record(record, self.encoder, self.processor, max_length)

    @staticmethod
    def _model_inputs(prepared_batch):
        return {
            key: value for key, value in prepared_batch.items() if key not in ("data_backend_id", "is_regularisation_data")
        }

    def model_predict(self, prepared_batch, custom_timesteps=None):
        return {"loss": self.model(**self._model_inputs(prepared_batch))}

    def evaluate_tokens(self, batch, evaluator):
        count = batch["labels"][:, 1:].ne(-100).sum().item()
        if evaluator is None:
            return self.model_predict(batch)["loss"].item() * count, count, None
        loss_sum, correct = self.model(**self._model_inputs(batch), evaluator=evaluator)
        return loss_sum.item(), count, correct.item()

    def supports_validation_preview(self):
        return True

    def generate_validation_text(self, prompt, streamer, max_new_tokens):
        ids = self.encoder.render_tokens(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, reasoning_effort="off"
        )
        input_ids = torch.tensor([ids], device=self.accelerator.device)
        self.get_trained_component().generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )

    def loss_with_logs(self, prepared_batch, model_output, apply_conditioning_mask=True):
        loss = model_output["loss"]
        return loss, {"language/cross_entropy": loss.detach()}


ModelRegistry.register("qwen4", Qwen4)
