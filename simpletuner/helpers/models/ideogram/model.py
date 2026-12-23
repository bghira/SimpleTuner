from __future__ import annotations

import logging
import types
from typing import Optional

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from simpletuner.helpers.assistant_lora import load_assistant_adapter
from simpletuner.helpers.models.common import ImageModelFoundation, ModelTypes, PipelineTypes, PredictionTypes
from simpletuner.helpers.models.ideogram.autoencoder import AutoEncoder
from simpletuner.helpers.models.ideogram.constants import (
    DEFAULT_IDEOGRAM_FLAVOUR,
    IDEOGRAM_46_REPOS,
    IDEOGRAM_REPOS,
    IMAGE_POSITION_OFFSET,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR,
)
from simpletuner.helpers.models.ideogram.pipeline import (
    Ideogram4Config,
    Ideogram4Pipeline,
    Ideogram4PipelineConfig,
    _build_transformer,
    _load_autoencoder,
    _load_indexed_or_single_state_dict,
    _load_indexed_or_single_state_dict_subset,
    _load_qwen3_vl,
    _tokenize_prompt,
)
from simpletuner.helpers.models.ideogram.prompt_enhancer import Ideogram4PromptEnhancerHead, IdeogramPromptUpsampler
from simpletuner.helpers.models.ideogram.prompting import Ideogram4JSONSchemaConverter
from simpletuner.helpers.models.ideogram.quantized_loading import dequantize_fp8_state_dict, is_fp8_state_dict
from simpletuner.helpers.models.ideogram.reference import (
    insert_reference_tokens,
    normalize_v46_latents,
    pack_reference_batch,
    patchify_latents,
)
from simpletuner.helpers.models.ideogram.scheduler import get_schedule_for_resolution
from simpletuner.helpers.models.ideogram.text_projection import Ideogram4TextProjection, Ideogram4TextProjectionConfig
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training.flow_match import fix_flow_match_euler_schedule_bounds

logger = logging.getLogger(__name__)
_FLAVOURS_BY_REPO = {repo: flavour for flavour, repo in IDEOGRAM_REPOS.items()}


def _resolve_flavour(config) -> str:
    flavour = getattr(config, "model_flavour", None)
    if flavour not in (None, "", "None"):
        return flavour
    for key in ("pretrained_transformer_model_name_or_path", "pretrained_model_name_or_path"):
        flavour = _FLAVOURS_BY_REPO.get(getattr(config, key, None))
        if flavour is not None:
            return flavour
    return DEFAULT_IDEOGRAM_FLAVOUR


class Ideogram4(ImageModelFoundation):
    FITS_JSON_CAPTIONS = True
    NAME = "Ideogram 4"
    PROMPT_UPSAMPLING_CONFIG_KEY = "ideogram_prompt_upsample"
    MODEL_DESCRIPTION = "Ideogram 4 conditional transformer"
    ENABLED_IN_WIZARD = True
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    MODEL_CLASS = types.SimpleNamespace
    AUTOENCODER_CLASS = AutoEncoder
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: Ideogram4Pipeline}
    TEXT_ENCODER_CONFIGURATION = {"text_encoder": {"name": "Qwen3-VL-8B-Instruct"}}
    LATENT_CHANNEL_COUNT = 32
    DEFAULT_MODEL_FLAVOUR = DEFAULT_IDEOGRAM_FLAVOUR
    HUGGINGFACE_PATHS = IDEOGRAM_REPOS
    MODEL_LICENSE = "other"
    MODEL_LICENSE_NAME = "ideogram-4-non-commercial"
    MODEL_LICENSE_LINK = "https://huggingface.co/ideogram-ai/ideogram-4-fp8/blob/main/LICENSE.md"
    VALIDATION_USES_NEGATIVE_PROMPT = True
    VALIDATION_USE_AUTOCAST = False
    SUPPORTS_LORA = True
    ASSISTANT_LORA_FLAVOURS = tuple(IDEOGRAM_46_REPOS)
    ASSISTANT_LORA_PATH = "ostris/ideogram_4_training_adapter"
    ASSISTANT_LORA_WEIGHT_NAME = "ideogram46_training_adapter_v1.safetensors"
    DEFAULT_LORA_TARGET = ["qkv", "o", "w1", "w2", "w3"]
    DEFAULT_PROMPT_ENHANCER_HEAD = "diffusers/qwen3-vl-8b-instruct-lm-head"
    TEXT_PROJECTION_COMPONENTS = {
        "4.6": "SimpleTuner/ideogram4.6-component-text-projection-bf16",
        "4.6-fp8": "SimpleTuner/ideogram4.6-component-text-projection-fp8",
        "4.6-nf4": "SimpleTuner/ideogram4.6-component-text-projection-nf4",
        "fp8": "bghira/ideogram4-component-text-projection-fp8",
        "nf4": "bghira/ideogram4-component-text-projection-nf4",
    }
    TEXT_PROJECTION_MODULE_NAMES = ("llm_cond_norm", "llm_cond_proj")
    PATCH_SIZE = 2
    AE_SCALE_FACTOR = 8

    @classmethod
    def max_swappable_blocks(cls, config=None) -> Optional[int]:
        return 33

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self._validate_xm_support()

    def raw_model_prediction_to_model_prediction(self, raw_prediction: torch.Tensor) -> torch.Tensor:
        return raw_prediction * -1

    def setup_model_flavour(self):
        self.config.model_flavour = _resolve_flavour(self.config)
        if self.config.pretrained_model_name_or_path in ("", "None"):
            self.config.pretrained_model_name_or_path = None
        super().setup_model_flavour()
        if self._is_v46():
            self.PIPELINE_CLASSES = {
                **self.PIPELINE_CLASSES,
                PipelineTypes.IMG2IMG: Ideogram4Pipeline,
            }
            self.MODEL_LICENSE_NAME = "ideogram-4-6-non-commercial"
            self.MODEL_LICENSE_LINK = (
                f"https://huggingface.co/{IDEOGRAM_46_REPOS['4.6']}/blob/main/"
                "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"
            )

    def _is_v46(self) -> bool:
        return _resolve_flavour(self.config) in IDEOGRAM_46_REPOS

    def supports_conditioning_dataset(self) -> bool:
        return _resolve_flavour(self.config) in IDEOGRAM_46_REPOS

    def requires_conditioning_latents(self) -> bool:
        return _resolve_flavour(self.config) in IDEOGRAM_46_REPOS or super().requires_conditioning_latents()

    def requires_validation_edit_captions(self) -> bool:
        return _resolve_flavour(self.config) in IDEOGRAM_46_REPOS

    def uses_validation_negative_prompt(self) -> bool:
        return not self._is_v46()

    def validation_preserves_reference_images(self) -> bool:
        return self._is_v46()

    def _base_repo_id(self) -> str:
        return (
            getattr(self.config, "pretrained_model_name_or_path", None)
            or self.HUGGINGFACE_PATHS[_resolve_flavour(self.config)]
        )

    def _repo_id(self) -> str:
        return getattr(self.config, "pretrained_transformer_model_name_or_path", None) or self._base_repo_id()

    def load_model(self, move_to_device: bool = True):
        repo_id = self._repo_id()
        pipe_config = Ideogram4PipelineConfig(weights_repo=repo_id, is_v46=self._is_v46())
        state_dict = _load_indexed_or_single_state_dict(repo_id, pipe_config.conditional_index_filename)
        base_precision = getattr(self.config, "base_model_precision", None) or "no_change"
        quantization_requested = base_precision != "no_change"
        if is_fp8_state_dict(state_dict) and (
            getattr(self.config, "ideogram_fp8_base_upcast", False) or quantization_requested
        ):
            # Quantizers operate on nn.Linear parameters; Fp8Linear stores its weight as a
            # buffer, so a requested base_model_precision would otherwise silently no-op.
            state_dict = dequantize_fp8_state_dict(state_dict, self.config.weight_dtype)
        self.model = _build_transformer(
            pipe_config.transformer_config(),
            state_dict,
            self.accelerator.device,
            self.config.weight_dtype,
        )
        if move_to_device:
            self.model.to(self.accelerator.device)
        self.apply_gradient_checkpointing_settings()
        self.apply_model_specific_freeze()
        self.unconditional_transformer = None
        if getattr(self.config, "ideogram_load_unconditional_transformer", False):
            self.load_unconditional_transformer()
        return self.model

    def load_unconditional_transformer(self):
        """Load Ideogram 4's frozen image-only unconditional transformer for asymmetric CFG."""
        repo_id = self._repo_id()
        pipe_config = Ideogram4PipelineConfig(weights_repo=repo_id)
        state_dict = _load_indexed_or_single_state_dict(repo_id, pipe_config.unconditional_index_filename)
        base_precision = getattr(self.config, "base_model_precision", None) or "no_change"
        quantization_requested = base_precision != "no_change"
        if is_fp8_state_dict(state_dict) and (
            getattr(self.config, "ideogram_fp8_base_upcast", False) or quantization_requested
        ):
            state_dict = dequantize_fp8_state_dict(state_dict, self.config.weight_dtype)
        use_ramtorch = bool(getattr(self.config, "ideogram_uncond_ramtorch", False))
        device = torch.device("cpu") if use_ramtorch else self.accelerator.device
        transformer = _build_transformer(
            Ideogram4Config(),
            state_dict,
            device,
            self.config.weight_dtype,
        )
        transformer.requires_grad_(False)
        transformer.eval()
        if use_ramtorch:
            self._apply_ramtorch_layers(
                transformer,
                "ideogram_unconditional_transformer",
                percent=self._ramtorch_transformer_percent(),
                full_ramtorch=True,
                force=True,
            )
        self.unconditional_transformer = transformer
        return transformer

    def load_vae(self, move_to_device: bool = True):
        repo_id = self._base_repo_id()
        pipe_config = Ideogram4PipelineConfig(weights_repo=repo_id)
        autoencoder_weights = hf_hub_download(repo_id=repo_id, filename=pipe_config.autoencoder_filename)
        device = self.accelerator.device if move_to_device else torch.device("cpu")
        self.vae = _load_autoencoder(autoencoder_weights, device, self.config.weight_dtype)
        return self.vae

    def load_text_encoder(self, move_to_device: bool = True):
        repo_id = self._base_repo_id()
        pipe_config = Ideogram4PipelineConfig(weights_repo=repo_id)
        qwen_repo_id = self._get_optional_config_model_path("qwen_text_encoder_model_name_or_path")
        tokenizer, text_encoder = _load_qwen3_vl(
            qwen_repo_id or repo_id,
            self.accelerator.device,
            self.config.weight_dtype,
            tokenizer_subfolder=None if qwen_repo_id else pipe_config.tokenizer_subfolder,
            text_encoder_subfolder=None if qwen_repo_id else pipe_config.text_encoder_subfolder,
        )
        self.tokenizers = [tokenizer]
        self.text_encoders = [text_encoder]
        return text_encoder

    def load_prompt_enhancer_head(self, move_to_device: bool = True):
        repo_id = getattr(self.config, "ideogram_prompt_enhancer_head_id", None) or self.DEFAULT_PROMPT_ENHANCER_HEAD
        self.prompt_enhancer_head = Ideogram4PromptEnhancerHead.from_pretrained(repo_id)
        self.prompt_enhancer_head.to(dtype=self.config.weight_dtype)
        if move_to_device:
            self.prompt_enhancer_head.to(self.accelerator.device)
        self.prompt_enhancer_head.eval()
        return self.prompt_enhancer_head

    def get_pipeline(self, pipeline_type: str = PipelineTypes.TEXT2IMG, load_base_model: bool = True):
        if pipeline_type != PipelineTypes.TEXT2IMG and not (self._is_v46() and pipeline_type == PipelineTypes.IMG2IMG):
            raise ValueError(f"{self.NAME} only supports text-to-image validation.")
        if not getattr(self.config, "ideogram_validation", False):
            raise ValueError("Ideogram validation is disabled unless --ideogram_validation is supplied.")
        if self.pipelines.get(pipeline_type) is not None:
            return self.pipelines[pipeline_type]

        if getattr(self, "model", None) is None:
            self.load_model(move_to_device=True)
        if getattr(self, "vae", None) is None:
            self.load_vae()
        if getattr(self, "text_encoders", None) is None:
            self.load_text_encoder(move_to_device=True)

        repo_id = self._base_repo_id()
        transformer = self.unwrap_model(self.model, keep_fp32_wrapper=False)
        pipeline = Ideogram4Pipeline(
            conditional_transformer=transformer,
            unconditional_transformer=getattr(self, "unconditional_transformer", None),
            text_encoder=self.text_encoders[0],
            text_tokenizer=self.tokenizers[0],
            autoencoder=self.vae,
            config=Ideogram4PipelineConfig(weights_repo=repo_id, is_v46=self._is_v46()),
            device=self.accelerator.device,
            dtype=self.config.weight_dtype,
            prompt_enhancer_head=getattr(self, "prompt_enhancer_head", None),
        )
        self.pipelines[pipeline_type] = pipeline
        self.pipeline = pipeline
        return pipeline

    def get_json_schema_converter(self):
        return Ideogram4JSONSchemaConverter() if getattr(self.config, "ideogram_auto_json", True) else None

    @staticmethod
    def _has_reference_prompt_context(context: dict) -> bool:
        return bool(context.get("image_paths")) or context.get("conditioning_pixel_values") is not None

    def requires_text_embed_image_context(self) -> bool:
        return self._is_v46()

    def requires_text_embed_conditioning_pixels(self) -> bool:
        return False

    def uses_image_context_dropout_caption_cache(self) -> bool:
        return self._is_v46()

    def should_precompute_dropout_caption(self) -> bool:
        return not self._is_v46()

    def text_embed_cache_namespace(self) -> str | None:
        namespace = super().text_embed_cache_namespace()
        if self._is_v46():
            base = f"ideogram-4.6:{namespace or 'raw'}"
            if not self._should_project_text_cache():
                return base
            kind, repo_id, revision = self._text_projection_source()
            return f"{base}:projected:{kind}:{repo_id}:{revision or 'main'}"
        return namespace

    def text_embed_cache_context_key(self, metadata: dict, *, prompt=None) -> str | None:
        if self._is_v46() and self._has_reference_prompt_context(metadata):
            return "reference"
        return None

    def convert_prompts_to_json(self, text_batch, *, is_negative_prompt=False, prompt_contexts=None):
        if self._is_v46() and prompt_contexts is not None:
            # Edit instructions have a different schema from text-to-image captions.
            converter = self.get_json_schema_converter()
            if converter is None or (is_negative_prompt and not converter.CONVERT_NEGATIVE_PROMPTS):
                return text_batch
            return [
                (
                    prompt
                    if self._has_reference_prompt_context(context or {})
                    else converter.convert(
                        prompt,
                        height=(context or {}).get("height"),
                        width=(context or {}).get("width"),
                    )
                )
                for prompt, context in zip(text_batch, prompt_contexts, strict=True)
            ]
        return super().convert_prompts_to_json(
            text_batch,
            is_negative_prompt=is_negative_prompt,
            prompt_contexts=prompt_contexts,
        )

    def update_pipeline_call_kwargs(self, pipeline_kwargs):
        reference_images = pipeline_kwargs.get("image") if self._is_v46() else None
        if reference_images is None:
            pipeline_kwargs = super().update_pipeline_call_kwargs(pipeline_kwargs)
        if "prompt" in pipeline_kwargs and pipeline_kwargs["prompt"] is not None:
            pipeline_kwargs["prompts"] = pipeline_kwargs.pop("prompt")
        elif pipeline_kwargs.get("prompt") is None:
            pipeline_kwargs.pop("prompt", None)
        pipeline_kwargs.pop("negative_prompt", None)
        if "num_inference_steps" in pipeline_kwargs:
            pipeline_kwargs["num_steps"] = pipeline_kwargs.pop("num_inference_steps")
        if "generator" in pipeline_kwargs:
            generator = pipeline_kwargs.pop("generator")
            seed = getattr(generator, "initial_seed", lambda: None)()
            if seed is not None:
                pipeline_kwargs["seed"] = int(seed)
        pipeline_kwargs.pop("num_images_per_prompt", None)
        if self._is_v46():
            pipeline_kwargs.pop("image", None)
            if reference_images is not None:
                images = list(reference_images) if isinstance(reference_images, (list, tuple)) else [reference_images]
                pipeline_kwargs["reference_images"] = [images]
            pipeline_kwargs.pop("guidance_scale", None)
        pipeline_kwargs.setdefault("raise_on_caption_issues", False)
        return pipeline_kwargs

    def create_prompt_upsampler(self):
        if getattr(self, "prompt_enhancer_head", None) is None:
            self.load_prompt_enhancer_head()
        return IdeogramPromptUpsampler(
            self.text_encoders[0], self.tokenizers[0], self.prompt_enhancer_head, self.accelerator.device
        )

    def get_prompt_upsampler_model_id(self):
        return getattr(self.config, "ideogram_prompt_enhancer_head_id", None) or self.DEFAULT_PROMPT_ENHANCER_HEAD

    def unload_text_encoder(self):
        self.prompt_enhancer_head = None
        super().unload_text_encoder()

    def _encode_prompts(self, prompts: list, is_negative_prompt: bool = False):
        if getattr(self, "text_encoders", None) is None:
            self.load_text_encoder(move_to_device=True)

        tokenizer = self.tokenizers[0]
        if not getattr(self, "_logged_text_encoder_devices", False):
            text_encoder = self.text_encoders[0]
            text_encoder_device = getattr(text_encoder, "device", None)
            if text_encoder_device is None and hasattr(text_encoder, "parameters"):
                try:
                    text_encoder_device = next(text_encoder.parameters()).device
                except StopIteration:
                    text_encoder_device = "unknown"
            if text_encoder_device is None:
                text_encoder_device = "unknown"
            logger.info(
                "Ideogram text encoder device: %s; prompt upsample: %s",
                text_encoder_device,
                bool(getattr(self.config, "ideogram_prompt_upsample", False)),
            )
            head = getattr(self, "prompt_enhancer_head", None)
            if head is not None:
                head_device = getattr(head, "device", None)
                if head_device is None and hasattr(head, "parameters"):
                    try:
                        head_device = next(head.parameters()).device
                    except StopIteration:
                        head_device = "unknown"
                if head_device is None:
                    head_device = "unknown"
                logger.info("Ideogram prompt enhancer head device: %s", head_device)
            self._logged_text_encoder_devices = True
        pipe_config = Ideogram4PipelineConfig(weights_repo=self._repo_id(), is_v46=self._is_v46())
        encoder_shell = Ideogram4Pipeline(
            conditional_transformer=None,
            unconditional_transformer=getattr(self, "unconditional_transformer", None),
            text_encoder=self.text_encoders[0],
            text_tokenizer=tokenizer,
            autoencoder=None,
            config=pipe_config,
            device=self.accelerator.device,
            dtype=self.config.weight_dtype,
            prompt_enhancer_head=getattr(self, "prompt_enhancer_head", None),
        )
        contexts = self._current_prompt_contexts or [{} for _ in prompts]
        tokenized = [
            _tokenize_prompt(
                tokenizer,
                pipe_config,
                prompt,
                has_reference=self._has_reference_prompt_context(context or {}),
            )[0]
            for prompt, context in zip(prompts, contexts, strict=True)
        ]

        max_text_tokens = max(int(tokens.shape[0]) for tokens in tokenized)

        batch_size = len(tokenized)
        token_ids = torch.zeros(batch_size, max_text_tokens, dtype=torch.long, device=self.accelerator.device)
        text_position_ids = torch.zeros(batch_size, max_text_tokens, 3, dtype=torch.long, device=self.accelerator.device)
        attention_mask = torch.zeros(batch_size, max_text_tokens, dtype=torch.bool, device=self.accelerator.device)
        for batch_idx, tokens in enumerate(tokenized):
            tokens = tokens.to(self.accelerator.device)
            num_text = int(tokens.shape[0])
            token_ids[batch_idx, :num_text] = tokens
            text_pos = torch.arange(num_text, device=self.accelerator.device)
            text_position_ids[batch_idx, :num_text] = torch.stack([text_pos, text_pos, text_pos], dim=1)
            attention_mask[batch_idx, :num_text] = True

        indicator = torch.full_like(token_ids, LLM_TOKEN_INDICATOR)
        prompt_embeds = encoder_shell._encode_text(token_ids, text_position_ids, indicator)
        prompt_embeds = prompt_embeds * attention_mask.to(prompt_embeds.dtype).unsqueeze(-1)
        return {"prompt_embeds": prompt_embeds, "attention_mask": attention_mask}

    def _format_text_embedding(self, text_embedding: dict):
        return text_embedding

    def _text_projection_transformer(self, transformer=None):
        transformer = transformer if transformer is not None else getattr(self, "model", None)
        if transformer is None:
            return None
        if (
            getattr(self, "model", None) is not None
            and hasattr(self, "accelerator")
            and hasattr(self, "config")
            and hasattr(self.config, "controlnet")
        ):
            return self.unwrap_model(model=transformer)
        if hasattr(transformer, "module"):
            return transformer.module
        return transformer

    def freeze_text_projection_layers(self, transformer=None) -> list[str]:
        transformer = self._text_projection_transformer(transformer)
        if transformer is None:
            return []

        frozen = []
        for module_name in self.TEXT_PROJECTION_MODULE_NAMES:
            module = getattr(transformer, module_name, None)
            if module is None:
                continue
            module.requires_grad_(False)
            module.eval()
            frozen.append(module_name)
        return frozen

    def apply_model_specific_freeze(self):
        self.freeze_text_projection_layers()

    def freeze_components(self):
        super().freeze_components()
        self.apply_model_specific_freeze()

    def add_lora_adapter(self):
        if self._uses_training_assistant():
            self.assistant_lora_loaded = load_assistant_adapter(
                transformer=self.unwrap_model(model=self.model),
                pipeline_cls=Ideogram4Pipeline,
                lora_path=self.config.assistant_lora_path,
                adapter_name=self.assistant_adapter_name,
                weight_name=getattr(self.config, "assistant_lora_weight_name", None),
                low_cpu_mem_usage=getattr(self.config, "low_cpu_mem_usage", False),
            )
        result = super().add_lora_adapter()
        self.apply_model_specific_freeze()
        return result

    def _uses_training_assistant(self) -> bool:
        return (
            getattr(self.config, "model_type", None) == "lora"
            and str(getattr(self.config, "lora_type", "standard")).lower() == "standard"
            and self.supports_assistant_lora(self.config)
        )

    def _text_projection_component_id(self) -> str | None:
        override = getattr(self.config, "pretrained_text_projection_model_name_or_path", None) or getattr(
            self.config, "ideogram_text_projection_component", None
        )
        if override not in (None, "", "None"):
            return str(override)

        flavour = _resolve_flavour(self.config)
        if flavour in IDEOGRAM_46_REPOS:
            # Custom transformers and non-main revisions can have their own projection weights.
            if getattr(self.config, "revision", None) not in (None, "", "main"):
                return None
            flavour = _FLAVOURS_BY_REPO.get(self._repo_id())
            if flavour is None:
                return None
        return self.TEXT_PROJECTION_COMPONENTS[flavour]

    def _text_projection_source(self) -> tuple[str, str, str | None]:
        component_id = self._text_projection_component_id()
        revision = getattr(self.config, "revision", None)
        if component_id is None:
            return "checkpoint", self._repo_id(), revision
        return "component", component_id, revision

    def _should_project_text_cache(self) -> bool:
        if getattr(self.config, "text_embed_full_cache", False):
            return False
        if getattr(self.config, "train_text_encoder", False):
            return False
        model_type = str(getattr(self.config, "model_type", "full")).lower()
        if "lora" not in model_type:
            return True
        if str(getattr(self.config, "lora_type", "standard")).lower() != "standard":
            return False
        targets = self.get_lora_target_layers()
        return not any("llm_cond_norm" in target or "llm_cond_proj" in target for target in targets)

    def _load_text_projection_from_checkpoint(
        self,
        *,
        repo_id: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Ideogram4TextProjection:
        pipe_config = Ideogram4PipelineConfig(weights_repo=repo_id, is_v46=True)
        state_dict = _load_indexed_or_single_state_dict_subset(
            repo_id,
            pipe_config.conditional_index_filename,
            self.TEXT_PROJECTION_MODULE_NAMES,
            revision=getattr(self.config, "revision", None),
        )
        required = {"llm_cond_norm.weight", "llm_cond_proj.weight", "llm_cond_proj.bias"}
        missing = sorted(required - state_dict.keys())
        if missing:
            raise ValueError(f"Ideogram 4.6 text projection weights are missing from {repo_id}: {missing}")
        config = Ideogram4TextProjectionConfig(
            llm_features_dim=int(state_dict["llm_cond_norm.weight"].shape[0]),
            emb_dim=int(state_dict["llm_cond_proj.bias"].shape[0]),
            source_repo=repo_id,
            source_revision=getattr(self.config, "revision", None),
        )
        projector = Ideogram4TextProjection(config)
        projector.load_component_state_dict(state_dict, device=device, dtype=dtype)
        projector.eval()
        return projector

    def _get_text_projection_component(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Ideogram4TextProjection:
        kind, repo_id, revision = self._text_projection_source()
        cache_key = (kind, repo_id, revision, str(device), dtype)
        if getattr(self, "_text_projection_component_cache_key", None) == cache_key:
            return self._text_projection_component

        if kind == "checkpoint":
            logger.info("Loading Ideogram 4.6 text projection weights from checkpoint: %s", repo_id)
            projector = self._load_text_projection_from_checkpoint(repo_id=repo_id, device=device, dtype=dtype)
        else:
            logger.info("Loading Ideogram text projection component for text embed cache: %s", repo_id)
            projector = Ideogram4TextProjection.from_pretrained(
                repo_id,
                device=device,
                dtype=dtype,
                revision=revision,
            )
        self._text_projection_component = projector
        self._text_projection_component_cache_key = cache_key
        return self._text_projection_component

    @torch.no_grad()
    def pack_text_embeddings_for_cache(self, embeddings):
        if not self._should_project_text_cache():
            return embeddings
        if not isinstance(embeddings, dict):
            embeddings = self._format_text_embedding(embeddings)

        prompt_embeds = embeddings.get("prompt_embeds")
        if not torch.is_tensor(prompt_embeds):
            return embeddings

        default_projection_config = Ideogram4TextProjectionConfig()
        if prompt_embeds.shape[-1] == default_projection_config.emb_dim:
            return embeddings

        attention_mask = embeddings.get("attention_mask")
        if attention_mask is None:
            attention_mask = embeddings.get("attention_masks")

        projector = self._get_text_projection_component(
            device=prompt_embeds.device,
            dtype=getattr(self.config, "weight_dtype", torch.bfloat16),
        )
        if prompt_embeds.shape[-1] == projector.config.emb_dim:
            return embeddings
        if prompt_embeds.shape[-1] != projector.config.llm_features_dim:
            raise ValueError(
                "Ideogram text embed cache projection expected raw Qwen features with last dimension "
                f"{projector.config.llm_features_dim} or projected features with last dimension "
                f"{projector.config.emb_dim}, got {prompt_embeds.shape[-1]}."
            )

        projected = projector(prompt_embeds, attention_mask=attention_mask)
        packed = dict(embeddings)
        packed["prompt_embeds"] = projected
        return packed

    def convert_text_embed_for_pipeline(self, text_embedding: dict) -> dict:
        prompt_embeds = text_embedding["prompt_embeds"]
        attention_mask = text_embedding.get("attention_mask")
        if attention_mask is None:
            attention_mask = text_embedding.get("attention_masks")
        if prompt_embeds.dim() == 2:
            prompt_embeds = prompt_embeds.unsqueeze(0)
        if attention_mask is not None and attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)
        return {
            "prompt_embeds": prompt_embeds,
            "prompt_attention_mask": attention_mask,
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding: dict) -> dict:
        prompt_embeds = text_embedding["prompt_embeds"]
        attention_mask = text_embedding.get("attention_mask")
        if attention_mask is None:
            attention_mask = text_embedding.get("attention_masks")
        if prompt_embeds.dim() == 2:
            prompt_embeds = prompt_embeds.unsqueeze(0)
        if attention_mask is not None and attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)
        return {
            "negative_prompt_embeds": prompt_embeds,
            "negative_prompt_attention_mask": attention_mask,
        }

    def collate_prompt_embeds(self, text_encoder_output: list[dict]) -> dict:
        if not text_encoder_output:
            return {}

        embeds = []
        masks = []
        max_len = 0
        for item in text_encoder_output:
            prompt_embeds = item["prompt_embeds"]
            attention_mask = item.get("attention_mask")
            if attention_mask is None:
                attention_mask = item.get("attention_masks")
            if prompt_embeds.dim() == 3:
                prompt_embeds = prompt_embeds.squeeze(0)
            prompt_embeds = prompt_embeds.to("cpu")
            if attention_mask is None:
                attention_mask = torch.ones(prompt_embeds.shape[0], dtype=torch.bool, device="cpu")
            elif attention_mask.dim() == 2:
                attention_mask = attention_mask.squeeze(0)
            attention_mask = attention_mask.to(device="cpu", dtype=torch.bool)
            length = int(attention_mask.sum().item())
            prompt_embeds = prompt_embeds[:length]
            attention_mask = attention_mask[:length]
            embeds.append(prompt_embeds)
            masks.append(attention_mask)
            max_len = max(max_len, length)

        padded_embeds = []
        padded_masks = []
        for prompt_embeds, attention_mask in zip(embeds, masks):
            pad_len = max_len - prompt_embeds.shape[0]
            if pad_len > 0:
                prompt_embeds = torch.nn.functional.pad(prompt_embeds, (0, 0, 0, pad_len))
                attention_mask = torch.nn.functional.pad(attention_mask, (0, pad_len), value=False)
            padded_embeds.append(prompt_embeds.unsqueeze(0))
            padded_masks.append(attention_mask.unsqueeze(0))

        return {
            "prompt_embeds": torch.cat(padded_embeds, dim=0),
            "attention_masks": torch.cat(padded_masks, dim=0),
        }

    @torch.no_grad()
    def encode_with_vae(self, vae, samples):
        encoded = vae.encoder(samples.to(device=self.accelerator.device, dtype=self.config.weight_dtype))
        mean, _logvar = encoded.chunk(2, dim=1)
        return mean

    def _patchify_vae_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return patchify_latents(latents, self.PATCH_SIZE)

    def _normalize_packed_vae_latents(self, latents: torch.Tensor) -> torch.Tensor:
        if self._is_v46():
            return normalize_v46_latents(latents).to(latents.dtype)
        vae = self.get_vae()
        if vae is None:
            raise ValueError("Cannot normalize Ideogram latents without a loaded VAE.")
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device=latents.device, dtype=latents.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.bn.eps).to(device=latents.device, dtype=latents.dtype)
        return (latents - mean) / std

    def post_vae_encode_transform_sample(self, sample):
        if hasattr(sample, "latent_dist"):
            sample = sample.latent_dist.mode()
        elif hasattr(sample, "sample") and not torch.is_tensor(sample):
            sample = sample.sample
        packed = self._patchify_vae_latents(sample)
        return self._normalize_packed_vae_latents(packed)

    def _pack_latents(self, latents: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = latents.shape
        expected_channels = self.LATENT_CHANNEL_COUNT * self.PATCH_SIZE * self.PATCH_SIZE
        if channels != expected_channels:
            raise ValueError(f"Ideogram expects packed 128-channel latents, got {channels} channels.")
        return latents.permute(0, 2, 3, 1).contiguous().view(batch_size, height * width, channels)

    def _unpack_latents(self, packed: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch_size, _tokens, channels = packed.shape
        return packed.view(batch_size, height, width, channels).permute(0, 3, 1, 2).contiguous()

    def _image_position_ids(self, batch_size: int, grid_h: int, grid_w: int) -> torch.Tensor:
        h_idx = torch.arange(grid_h, device=self.accelerator.device).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w, device=self.accelerator.device).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET
        return image_pos.unsqueeze(0).expand(batch_size, -1, -1)

    def _prepare_model_predict_timesteps(self, raw_timesteps, batch_size: int) -> torch.Tensor:
        if not torch.is_tensor(raw_timesteps):
            timesteps = torch.tensor(raw_timesteps, device=self.accelerator.device, dtype=torch.float32)
        else:
            timesteps = raw_timesteps.to(device=self.accelerator.device, dtype=torch.float32)
        if timesteps.ndim == 0:
            timesteps = timesteps.expand(batch_size)
        return 1.0 - timesteps / 1000.0

    def _prepare_flowmap_model_predict_batch(self, prepared_batch: dict, batch_size: int) -> dict:
        r_timesteps = prepared_batch.get(self.FLOWMAP_R_TIMESTEP_BATCH_KEY)
        if r_timesteps is None:
            return prepared_batch
        flowmap_batch = dict(prepared_batch)
        flowmap_batch[self.FLOWMAP_R_TIMESTEP_BATCH_KEY] = self._prepare_model_predict_timesteps(
            r_timesteps,
            batch_size=batch_size,
        )
        return flowmap_batch

    def _use_unconditional_transformer(self, prepared_batch: dict) -> bool:
        return (
            bool(prepared_batch.get("is_unconditional_pass"))
            and getattr(self, "unconditional_transformer", None) is not None
        )

    def flow_matching_guidance_mask(self, text_conditioning_mask: torch.Tensor) -> torch.Tensor:
        if getattr(self, "unconditional_transformer", None) is not None:
            return torch.ones_like(text_conditioning_mask)
        return super().flow_matching_guidance_mask(text_conditioning_mask)

    def _unconditional_model_predict(
        self,
        prepared_batch: dict,
        packed_latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        latent_height: int,
        latent_width: int,
    ) -> dict:
        hidden_states_buffer = self._new_hidden_state_buffer()
        # Mirrors the pipeline's asymmetric-CFG branch: image tokens only (no text
        # padding), zeroed llm conditioning, and no flowmap kwargs (the unconditional
        # transformer is never adapter-trained).
        batch_size, image_tokens, _channels = packed_latents.shape
        position_ids = self._image_position_ids(batch_size, latent_height, latent_width)
        segment_ids = torch.ones(batch_size, image_tokens, dtype=torch.long, device=self.accelerator.device)
        indicator = torch.full(
            (batch_size, image_tokens), OUTPUT_IMAGE_INDICATOR, dtype=torch.long, device=self.accelerator.device
        )
        llm_features = torch.zeros(
            batch_size,
            image_tokens,
            prompt_embeds.shape[-1],
            dtype=prompt_embeds.dtype,
            device=self.accelerator.device,
        )
        timesteps = self._prepare_model_predict_timesteps(prepared_batch["timesteps"], batch_size=batch_size)
        capture_kwargs = {"hidden_states_buffer": hidden_states_buffer} if hidden_states_buffer is not None else {}
        model_output = self.unconditional_transformer(
            llm_features=llm_features,
            x=packed_latents,
            t=timesteps,
            position_ids=position_ids,
            segment_ids=segment_ids,
            indicator=indicator,
            **capture_kwargs,
        )
        model_prediction = self._unpack_latents(model_output, latent_height, latent_width)
        output = {"model_prediction": self.raw_model_prediction_to_model_prediction(model_prediction)}
        if hidden_states_buffer is not None:
            output["hidden_states_buffer"] = hidden_states_buffer
        return output

    def model_predict(self, prepared_batch):
        self._validate_xm_support()
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch)
            model_output = self._model_predict_single(prepared_batch)
            model_output["xm_candidate_count"] = self.xm_config.candidate_count
            return model_output
        return self._model_predict_single(prepared_batch)

    def _repeat_xm_candidate_value(self, value, candidate_count: int):
        if torch.is_tensor(value):
            if value.ndim == 0:
                return value
            return self._repeat_xm_candidate_tensor(value, candidate_count)
        if isinstance(value, list):
            return [self._repeat_xm_candidate_value(item, candidate_count) for item in value]
        if isinstance(value, tuple):
            return tuple(self._repeat_xm_candidate_value(item, candidate_count) for item in value)
        return value

    def prepare_batch_conditions(self, batch: dict, state: dict) -> dict:
        if self._is_v46() and batch.get("conditioning_latents"):
            references = [[] for _ in range(batch["latents"].shape[0])]
            for latents, indices in zip(
                batch["conditioning_latents"],
                batch["conditioning_latents_sample_indices"],
                strict=True,
            ):
                for latent, index in zip(latents, indices, strict=True):
                    references[index].append(latent)
            batch["ideogram_reference_batch"] = pack_reference_batch(
                references, patch=self.PATCH_SIZE, device=self.accelerator.device
            )
        return super().prepare_batch_conditions(batch, state)

    def _prepare_xm_noise_candidates(self, prepared_batch: dict) -> dict:
        xm_config = self.xm_config
        candidate_count = xm_config.candidate_count
        latents = prepared_batch.get("latents")
        timesteps = prepared_batch.get("timesteps")
        sigmas = prepared_batch.get("sigmas")
        if not torch.is_tensor(latents) or not torch.is_tensor(timesteps) or not torch.is_tensor(sigmas):
            raise ValueError("Ideogram XM noise-candidate training requires latents, timesteps, and sigmas tensors.")
        if prepared_batch.get("target") is not None:
            raise ValueError("Ideogram XM noise-candidate training cannot be used with an explicit prepared target.")

        expanded_batch = dict(prepared_batch)
        batch_size = latents.shape[0]
        for key, value in list(expanded_batch.items()):
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size:
                expanded_batch[key] = self._repeat_xm_candidate_tensor(value, candidate_count)
            elif isinstance(value, (list, tuple)):
                expanded_batch[key] = self._repeat_xm_candidate_value(value, candidate_count)

        expanded_latents = expanded_batch["latents"]
        candidate_noise = torch.randn_like(expanded_latents)
        sigma_source = expanded_batch.get("mixflow_interpolation_sigmas")
        if sigma_source is None:
            sigma_source = expanded_batch["sigmas"]
        if not torch.is_tensor(sigma_source):
            raise ValueError("Ideogram XM noise-candidate training requires tensor sigmas for interpolation.")
        interpolation_grid = self._expand_sigma_values(sigma_source, expanded_latents)
        expanded_batch["noise"] = candidate_noise
        expanded_batch["input_noise"] = candidate_noise
        expanded_batch["noisy_latents"] = (
            1.0 - interpolation_grid
        ) * expanded_latents + interpolation_grid * candidate_noise
        expanded_batch["flow_target"] = self.get_flow_matching_target(
            expanded_batch,
            latents=expanded_latents,
            noise=candidate_noise,
            prefer_explicit_target=False,
        ).to(device=expanded_latents.device, dtype=expanded_latents.dtype)
        expanded_batch["xm_candidate_count"] = candidate_count
        expanded_batch["xm_original_batch_size"] = batch_size

        prepared_batch.clear()
        prepared_batch.update(expanded_batch)
        return prepared_batch

    def _model_predict_single(self, prepared_batch):
        hidden_states_buffer = self._new_hidden_state_buffer()
        noisy_latents = prepared_batch["noisy_latents"].to(device=self.accelerator.device, dtype=self.config.weight_dtype)
        batch_size, _channels, latent_height, latent_width = noisy_latents.shape
        packed_latents = self._pack_latents(noisy_latents)
        image_tokens = packed_latents.shape[1]

        prompt_embeds = prepared_batch.get("prompt_embeds")
        if prompt_embeds is None:
            prompt_embeds = prepared_batch["encoder_hidden_states"]
        prompt_embeds = prompt_embeds.to(device=self.accelerator.device, dtype=torch.float32)
        if self._use_unconditional_transformer(prepared_batch):
            return self._unconditional_model_predict(
                prepared_batch,
                packed_latents,
                prompt_embeds,
                latent_height,
                latent_width,
            )
        attention_mask = prepared_batch.get("encoder_attention_mask")
        if attention_mask is None:
            attention_mask = prepared_batch.get("attention_mask")
        if attention_mask is None:
            attention_mask = prepared_batch.get("attention_masks")
        if attention_mask is None:
            attention_mask = torch.ones(prompt_embeds.shape[:2], dtype=torch.bool, device=self.accelerator.device)
        else:
            attention_mask = attention_mask.to(device=self.accelerator.device, dtype=torch.bool)
        text_tokens = prompt_embeds.shape[1]

        text_position = torch.arange(text_tokens, device=self.accelerator.device)
        text_position_ids = (
            torch.stack([text_position, text_position, text_position], dim=1).unsqueeze(0).expand(batch_size, -1, -1)
        )
        image_position_ids = self._image_position_ids(batch_size, latent_height, latent_width)
        position_ids = torch.cat([text_position_ids, image_position_ids], dim=1)
        segment_ids = torch.cat(
            [
                attention_mask.to(torch.long),
                torch.ones(batch_size, image_tokens, dtype=torch.long, device=self.accelerator.device),
            ],
            dim=1,
        )
        indicator = torch.cat(
            [
                torch.full((batch_size, text_tokens), LLM_TOKEN_INDICATOR, dtype=torch.long, device=self.accelerator.device),
                torch.full(
                    (batch_size, image_tokens), OUTPUT_IMAGE_INDICATOR, dtype=torch.long, device=self.accelerator.device
                ),
            ],
            dim=1,
        )
        if self._is_v46():
            indicator[:, :text_tokens].masked_fill_(~attention_mask, SEQUENCE_PADDING_INDICATOR)
            segment_ids[:, :text_tokens].masked_fill_(~attention_mask, SEQUENCE_PADDING_INDICATOR)
        reference_batch = prepared_batch.get("ideogram_reference_batch")
        conditioning_tokens = text_tokens
        inputs = {
            "position_ids": position_ids,
            "segment_ids": segment_ids,
            "indicator": indicator,
        }
        if reference_batch is not None:
            inputs, ref_tokens = insert_reference_tokens(inputs, text_tokens, reference_batch)
            conditioning_tokens += ref_tokens
        llm_features = torch.cat(
            [
                prompt_embeds,
                torch.zeros(
                    batch_size,
                    conditioning_tokens - text_tokens + image_tokens,
                    prompt_embeds.shape[-1],
                    dtype=prompt_embeds.dtype,
                    device=self.accelerator.device,
                ),
            ],
            dim=1,
        )
        text_z_padding = torch.zeros(
            batch_size,
            conditioning_tokens,
            packed_latents.shape[-1],
            dtype=packed_latents.dtype,
            device=self.accelerator.device,
        )
        model_input = torch.cat([text_z_padding, packed_latents], dim=1)
        timesteps = self._prepare_model_predict_timesteps(prepared_batch["timesteps"], batch_size=batch_size)
        transformer_kwargs = self._get_flowmap_r_timestep_forward_kwargs(
            self._prepare_flowmap_model_predict_batch(prepared_batch, batch_size=batch_size)
        )

        capture_kwargs = {"hidden_states_buffer": hidden_states_buffer} if hidden_states_buffer is not None else {}
        model_output = self.model(
            llm_features=llm_features,
            x=model_input,
            t=timesteps,
            **inputs,
            **capture_kwargs,
            **transformer_kwargs,
        )
        packed_prediction = model_output[:, conditioning_tokens:]
        model_prediction = self._unpack_latents(packed_prediction, latent_height, latent_width)
        output = {"model_prediction": self.raw_model_prediction_to_model_prediction(model_prediction)}
        if hidden_states_buffer is not None:
            output["hidden_states_buffer"] = hidden_states_buffer
        return output

    def loss_with_logs(self, prepared_batch: dict, model_output, apply_conditioning_mask: bool = True):
        candidate_count = model_output.get("xm_candidate_count") if isinstance(model_output, dict) else None
        if not candidate_count:
            return super().loss_with_logs(
                prepared_batch,
                model_output,
                apply_conditioning_mask=apply_conditioning_mask,
            )
        return self._xm_noise_loss_with_logs(
            prepared_batch,
            model_output,
            candidate_count=int(candidate_count),
            apply_conditioning_mask=apply_conditioning_mask,
        )

    def _xm_diffusion_loss_tensor(
        self, prepared_batch: dict, model_output: dict, apply_conditioning_mask: bool
    ) -> torch.Tensor:
        target = self.get_prediction_target(prepared_batch)
        if target is None:
            raise ValueError("Target is None. Cannot compute Ideogram XM loss.")
        model_pred = model_output["model_prediction"]
        loss_type = getattr(self.config, "loss_type", "l2")
        if loss_type in ["huber", "smooth_l1"]:
            timesteps = prepared_batch["timesteps"]
            if getattr(self.config, "huber_schedule", "constant") != "constant":
                losses = []
                for idx in range(model_pred.shape[0]):
                    huber_c = self.compute_scheduled_huber_c(timesteps[idx : idx + 1]).item()
                    losses.append(
                        self.conditional_loss(
                            model_pred[idx : idx + 1].float(),
                            target[idx : idx + 1].float(),
                            reduction="none",
                            loss_type=loss_type,
                            huber_c=huber_c,
                        )
                    )
                loss = torch.cat(losses, dim=0)
            else:
                loss = self.conditional_loss(
                    model_pred.float(),
                    target.float(),
                    reduction="none",
                    loss_type=loss_type,
                    huber_c=getattr(self.config, "huber_c", 0.1),
                )
        elif loss_type == "l2":
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
        else:
            raise ValueError(f"Ideogram XM noise-candidate training does not support loss_type={loss_type!r}.")

        loss_mask_type = prepared_batch.get("loss_mask_type")
        if not loss_mask_type:
            legacy_type = prepared_batch.get("conditioning_type")
            if legacy_type in ("mask", "segmentation"):
                loss_mask_type = legacy_type
        if loss_mask_type == "mask" and apply_conditioning_mask:
            mask_image = (
                prepared_batch["conditioning_pixel_values"].to(dtype=loss.dtype, device=loss.device)[:, 0].unsqueeze(1)
            )
            mask_image = torch.nn.functional.interpolate(mask_image, size=loss.shape[2:], mode="area")
            mask_image = mask_image / 2 + 0.5
            loss = loss * mask_image
        elif loss_mask_type == "segmentation" and apply_conditioning_mask:
            raise ValueError("Ideogram XM noise-candidate training does not support stochastic segmentation masked loss.")
        return loss

    def sample_flow_sigmas(self, batch: dict, state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if self._mixflow_enabled():
            return super().sample_flow_sigmas(batch=batch, state=state)
        bsz = batch["latents"].shape[0]
        device = self.accelerator.device
        latents = batch["latents"]
        image_height = int(latents.shape[-2] * self.AE_SCALE_FACTOR * self.PATCH_SIZE)
        image_width = int(latents.shape[-1] * self.AE_SCALE_FACTOR * self.PATCH_SIZE)
        mu = float(getattr(self.config, "ideogram_schedule_mu", 0.0) or 0.0)
        std = float(getattr(self.config, "ideogram_schedule_std", 1.5) or 1.5)
        schedule = get_schedule_for_resolution((image_height, image_width), known_mean=mu, std=std)
        if self._uses_flow_cubic_schedule():
            schedule_u = self._sample_flow_cubic_values(bsz, device)
        else:
            schedule_u = torch.rand((bsz,), device=device, dtype=torch.float32)
        model_t = schedule(schedule_u).to(device=device, dtype=torch.float32)
        sigmas = (1.0 - model_t).clamp(0.0, 1.0)
        timesteps = sigmas * 1000.0
        return sigmas, timesteps

    def requires_special_scheduler_setup(self) -> bool:
        return True

    def setup_training_noise_schedule(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        self.noise_schedule = fix_flow_match_euler_schedule_bounds(
            FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                shift=getattr(self.config, "flow_schedule_shift", 1.0) or 1.0,
            )
        )
        self.config.prediction_type = "flow_matching"
        return self.config, self.noise_schedule

    def check_user_config(self):
        super().check_user_config()
        self.config.prediction_type = "flow_matching"
        self._validate_xm_support()
        if self._is_v46():
            if getattr(self.config, "ideogram_load_unconditional_transformer", False):
                raise ValueError("Ideogram 4.6 is CFG-free and does not release an unconditional transformer.")
            if getattr(self.config, "ideogram_prompt_upsample", False):
                raise ValueError("The Ideogram 4.0 prompt upsampler does not support Ideogram 4.6.")
            if self.config.model_flavour == "4.6-nf4" and getattr(self.config, "base_model_precision", None) not in (
                None,
                "no_change",
            ):
                raise ValueError("Use base_model_precision=no_change with the native Ideogram 4.6 NF4 checkpoint.")
        if self._uses_training_assistant():
            if getattr(self.config, "assistant_lora_path", None) in (None, "", "None"):
                self.config.assistant_lora_path = self.ASSISTANT_LORA_PATH
            if getattr(self.config, "assistant_lora_weight_name", None) in (None, "", "None"):
                self.config.assistant_lora_weight_name = (
                    self.ASSISTANT_LORA_WEIGHT_NAME if self.config.assistant_lora_path == self.ASSISTANT_LORA_PATH else None
                )
        if getattr(self.config, "ideogram_uncond_ramtorch", False) and not getattr(
            self.config, "ideogram_load_unconditional_transformer", False
        ):
            raise ValueError("--ideogram_uncond_ramtorch requires --ideogram_load_unconditional_transformer.")

    def log_model_devices(self):
        super().log_model_devices()
        head = getattr(self, "prompt_enhancer_head", None)
        if head is not None:
            try:
                device = next(head.parameters()).device
            except StopIteration:
                device = "unknown"
            logger.debug(f"Prompt enhancer head device: {device}")


ModelRegistry.register("ideogram", Ideogram4)
