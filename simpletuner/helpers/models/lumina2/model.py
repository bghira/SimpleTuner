import logging
import os

import torch
from diffusers import AutoencoderKL
from diffusers import Lumina2Pipeline as DiffusersLumina2Pipeline
from transformers import Gemma2Model, PreTrainedTokenizerFast

from simpletuner.helpers.acceleration import (
    AccelerationBackend,
    AccelerationPreset,
    get_bitsandbytes_presets,
    get_deepspeed_presets,
    get_quanto_presets,
    get_sdnq_presets,
    get_torchao_presets,
)
from simpletuner.helpers.models.common import ImageModelFoundation, ModelTypes, PipelineTypes, PredictionTypes
from simpletuner.helpers.models.json_caption import prepare_text_inputs
from simpletuner.helpers.models.lumina2.transformer import Lumina2Transformer2DModel
from simpletuner.helpers.training.multi_process import _get_rank

logger = logging.getLogger(__name__)
from simpletuner.helpers.training.multi_process import should_log

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


class Lumina2Pipeline(DiffusersLumina2Pipeline):
    def _get_gemma_prompt_embeds(self, prompt, device=None, max_sequence_length=256):
        def prepare(item):
            # Both training and Diffusers add the system prompt before calling this method.
            if not item.lstrip().startswith("{") and " <Prompt Start> " in item:
                system, separator, item = item.partition(" <Prompt Start> ")
                return prepare_text_inputs(
                    self.tokenizer, item, max_sequence_length, render=lambda text: system + separator + text
                )
            return prepare_text_inputs(self.tokenizer, item, max_sequence_length)

        prompts = [prompt] if isinstance(prompt, str) else prompt
        return super()._get_gemma_prompt_embeds(
            prompt=[prepare(item) for item in prompts], device=device, max_sequence_length=max_sequence_length
        )


class Lumina2(ImageModelFoundation):
    FITS_JSON_CAPTIONS = True
    NAME = "Lumina-T2I"
    MODEL_DESCRIPTION = "Next-gen diffusion with Gemma2 text encoder"
    ENABLED_IN_WIZARD = True
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    COMFYUI_LORA_PRESERVE_COMPONENT_PREFIXES = {"transformer"}
    AUTO_LORA_FORMAT_DETECTION = True
    AUTOENCODER_CLASS = AutoencoderKL
    LATENT_CHANNEL_COUNT = 16
    # The safe diffusers default value for LoRA training targets.
    DEFAULT_LORA_TARGET = ["to_k", "to_q", "to_v", "to_out.0", "to_qkv"]
    # Only training the Attention blocks by default.
    DEFAULT_LYCORIS_TARGET = ["Attention"]

    MODEL_CLASS = Lumina2Transformer2DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: Lumina2Pipeline,
        # PipelineTypes.IMG2IMG: None,  # Not implemented yet
    }

    # The default model flavor to use when none is specified.
    DEFAULT_MODEL_FLAVOUR = "2.0"
    HUGGINGFACE_PATHS = {
        "2.0": "Alpha-VLLM/Lumina-Image-2.0",
        "neta-lumina": "terminusresearch/neta-lumina-v1",
    }
    MODEL_LICENSE = "apache-2.0"

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self._validate_xm_support()

    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "Gemma2",
            "tokenizer": PreTrainedTokenizerFast,
            "tokenizer_subfolder": "tokenizer",
            "model": Gemma2Model,
            "subfolder": "text_encoder",
        },
    }

    # Lumina2 system prompt for image generation
    SYSTEM_PROMPT = "You are an assistant designed to generate superior images with the superior degree of image-text alignment based on textual prompts or user prompts."

    def fuse_qkv_projections(self):
        if not self.config.fuse_qkv_projections or self._qkv_projections_fused:
            return

        if self.model is not None:
            logger.debug("Fusing QKV projections in the model..")
            self.unwrap_model(model=self.model).fuse_qkv_projections(
                preferred_backend=getattr(self.config, "attention_mechanism", None)
            )
            self._qkv_projections_fused = True
        else:
            logger.warning("Model does not support QKV projection fusing. Skipping.")

    def unfuse_qkv_projections(self):
        if not self.config.fuse_qkv_projections or not self._qkv_projections_fused:
            return
        self._qkv_projections_fused = False

        if self.model is not None:
            logger.debug("Temporarily unfusing QKV projections in the model..")
            self.unwrap_model(model=self.model).unfuse_qkv_projections()

    def _format_text_embedding(self, text_embedding: torch.Tensor):
        """
        Format the stored text embedding for Lumina2.

        Args:
            text_embedding: Tuple of (prompt_embeds, prompt_attention_mask)

        Returns:
            dict: Formatted embeddings
        """
        prompt_embeds, prompt_attention_mask = text_embedding

        return {
            "prompt_embeds": prompt_embeds,
            "prompt_attention_mask": prompt_attention_mask,
        }

    def convert_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        """Convert text embeddings for pipeline usage"""
        # Only unsqueeze if it's missing the batch dimension
        prompt_embeds = text_embedding["prompt_embeds"]
        if prompt_embeds.dim() == 2:  # Shape: [seq_len, hidden_dim]
            prompt_embeds = prompt_embeds.unsqueeze(0)  # Shape: [1, seq_len, hidden_dim]

        attention_mask = text_embedding.get("prompt_attention_mask", None)
        if attention_mask is not None and attention_mask.dim() == 1:  # Shape: [seq_len]
            attention_mask = attention_mask.unsqueeze(0)  # Shape: [1, seq_len]

        return {
            "prompt_embeds": prompt_embeds,
            "prompt_attention_mask": attention_mask.to(torch.int32),
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        """Convert negative text embeddings for pipeline usage"""
        if self.config.validation_guidance is None or self.config.validation_guidance <= 1.0:
            # CFG is disabled, no negative prompts.
            return {}

        # Only unsqueeze if it's missing the batch dimension
        prompt_embeds = text_embedding["prompt_embeds"]
        if prompt_embeds.dim() == 2:
            prompt_embeds = prompt_embeds.unsqueeze(0)

        attention_mask = text_embedding.get("prompt_attention_mask", None)
        if attention_mask is not None and attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)

        return {
            "negative_prompt_embeds": prompt_embeds,
            "negative_prompt_attention_mask": attention_mask.to(torch.int32),
        }

    def _encode_prompts(self, prompts: list, is_negative_prompt: bool = False):
        """
        Encode prompts using Gemma2 text encoder.

        Args:
            prompts: List of prompts to encode
            is_negative_prompt: Whether these are negative prompts

        Returns:
            Tuple of (prompt_embeds, prompt_attention_mask)
        """
        # Add system prompt to prompts
        if not is_negative_prompt and self.SYSTEM_PROMPT:
            prompts = [self.SYSTEM_PROMPT + " <Prompt Start> " + p for p in prompts]

        # Use the pipeline's encode method
        pipeline = self.pipelines.get(PipelineTypes.TEXT2IMG)
        if pipeline is None:
            pipeline = self.get_pipeline(PipelineTypes.TEXT2IMG, load_base_model=False)
        prompt_embeds, prompt_attention_mask = pipeline._get_gemma_prompt_embeds(
            prompt=prompts,
            device=self.accelerator.device,
            max_sequence_length=int(self.config.tokenizer_max_length),
        )

        return prompt_embeds, prompt_attention_mask

    def model_predict(self, prepared_batch):
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch, family_name="Lumina2")
            model_output = self._model_predict_single(prepared_batch)
            model_output["xm_candidate_count"] = self.xm_config.candidate_count
            return model_output
        return self._model_predict_single(prepared_batch)

    def _model_predict_single(self, prepared_batch):
        """
        Perform model prediction for Lumina2.

        Key differences from Flux:
        - Uses reverse flow (multiply by -1)
        - Different timestep normalization (1 - t/num_train_timesteps)
        - No guidance embedding in transformer
        - Lumina2 expects unpacked latents (4D tensor)
        """
        hidden_states_buffer = self._new_hidden_state_buffer()

        # Lumina2 expects unpacked latents, not packed ones
        noisy_latents = prepared_batch["noisy_latents"].to(
            dtype=self.config.base_weight_dtype,
            device=self.accelerator.device,
        )

        # Lumina2 uses reverse timestep normalization (1 - t/T)
        timesteps = self._prepare_model_predict_timesteps(
            prepared_batch["timesteps"],
            batch_size=prepared_batch["noisy_latents"].shape[0],
            sequence_length=self._latent_sequence_length(prepared_batch["noisy_latents"]),
        )

        # Get attention mask
        encoder_attention_mask = prepared_batch.get("encoder_attention_mask")
        if encoder_attention_mask is not None and encoder_attention_mask.dim() == 3:
            # Squeeze out extra dimension if present [B, 1, S] -> [B, S]
            encoder_attention_mask = encoder_attention_mask.squeeze(1)

        logger.debug(
            "DTypes:"
            f"\n-> Timesteps shape: {timesteps.shape}, dtype: {timesteps.dtype}"
            f"\n-> Noisy Latents shape: {noisy_latents.shape}, dtype: {noisy_latents.dtype}"
            f"\n-> Encoder hidden states shape: {prepared_batch['prompt_embeds'].shape}"
            f"\n-> Attention mask shape: {encoder_attention_mask.shape if encoder_attention_mask is not None else None}"
        )

        # Lumina2 transformer kwargs
        lumina_transformer_kwargs = {
            "hidden_states": noisy_latents,
            "timestep": timesteps,
            "encoder_hidden_states": prepared_batch["prompt_embeds"].to(
                device=self.accelerator.device,
                dtype=self.config.base_weight_dtype,
            ),
            "encoder_attention_mask": encoder_attention_mask.to(torch.int32),
            "return_dict": False,
            "hidden_states_buffer": hidden_states_buffer,
        }
        self._apply_flowmap_r_timestep_kwargs(lumina_transformer_kwargs, prepared_batch)

        # Get model prediction
        model_pred = self.model(**lumina_transformer_kwargs)[0]

        # IMPORTANT: Lumina2 uses reverse flow, so we multiply by -1
        # This is the key difference mentioned in the prompt
        model_pred = -model_pred

        return {
            "model_prediction": model_pred,
            "crepa_hidden_states": self._select_crepa_hidden_states(prepared_batch, hidden_states_buffer),
            "hidden_states_buffer": hidden_states_buffer,
        }

    def supports_crepa_self_flow(self) -> bool:
        return True

    def _prepare_crepa_self_flow_batch(self, batch: dict, state: dict) -> dict:
        transformer = self.unwrap_model(self.model) if getattr(self, "model", None) is not None else None
        if transformer is None or not hasattr(transformer, "config"):
            raise ValueError("Lumina2 Self-Flow requires a loaded transformer config to determine patch size.")
        patch_size = int(max(getattr(transformer.config, "patch_size", 2), 1))
        return self._prepare_image_crepa_self_flow_batch(batch, state, patch_size=patch_size)

    def _prepare_model_predict_timesteps(
        self, raw_timesteps, batch_size: int, sequence_length: int | None = None
    ) -> torch.Tensor:
        if not torch.is_tensor(raw_timesteps):
            raw_timesteps = torch.tensor(raw_timesteps, device=self.accelerator.device, dtype=torch.float32)
        else:
            raw_timesteps = raw_timesteps.to(device=self.accelerator.device, dtype=torch.float32)

        if raw_timesteps.ndim == 0:
            timesteps = raw_timesteps.expand(batch_size)
        elif raw_timesteps.ndim == 1:
            if raw_timesteps.shape[0] == 1:
                timesteps = raw_timesteps.expand(batch_size)
            elif raw_timesteps.shape[0] == batch_size:
                timesteps = raw_timesteps
            else:
                raise ValueError(
                    f"Lumina2 expected 1 timestep or {batch_size} per-batch timesteps, got {raw_timesteps.shape[0]}."
                )
        elif raw_timesteps.ndim == 2:
            if sequence_length is None:
                raise ValueError("Lumina2 tokenwise timesteps require an explicit sequence_length.")
            if raw_timesteps.shape[1] != sequence_length:
                raise ValueError(
                    f"Lumina2 expected tokenwise timesteps with sequence length {sequence_length}, got {raw_timesteps.shape[1]}."
                )
            if raw_timesteps.shape[0] == 1:
                timesteps = raw_timesteps.expand(batch_size, -1)
            elif raw_timesteps.shape[0] == batch_size:
                timesteps = raw_timesteps
            else:
                raise ValueError(
                    f"Lumina2 expected tokenwise timesteps for batch size {batch_size}, got {raw_timesteps.shape[0]}."
                )
        else:
            raise ValueError(
                f"Lumina2 expected a scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(raw_timesteps.shape)}."
            )

        return 1.0 - timesteps / self.noise_schedule.config.num_train_timesteps

    def _latent_sequence_length(self, latent_tensor: torch.Tensor) -> int:
        patch_size_raw = getattr(getattr(self.unwrap_model(self.model), "config", None), "patch_size", 2)
        if not isinstance(patch_size_raw, (int, float)):
            patch_size_raw = 2
        patch_size = int(max(patch_size_raw, 1))
        return max((latent_tensor.shape[-2] // patch_size) * (latent_tensor.shape[-1] // patch_size), 1)

    def _select_crepa_hidden_states(self, prepared_batch: dict, hidden_states_buffer):
        crepa = getattr(self, "crepa_regularizer", None)
        capture_layer = prepared_batch.get(
            "crepa_capture_block_index",
            getattr(crepa, "block_index", None),
        )
        if hidden_states_buffer is None or capture_layer is None:
            return None
        return hidden_states_buffer.get(f"layer_{int(capture_layer)}")

    def check_user_config(self):
        """Check and validate user configuration for Lumina2"""
        if self.config.aspect_bucket_alignment != 64:
            logger.warning(
                f"{self.NAME} requires an alignment value of 64px. Overriding the value of --aspect_bucket_alignment."
            )
            self.config.aspect_bucket_alignment = 64

        if self.config.prediction_type is not None:
            logger.warning(
                f"{self.NAME} uses flow matching and does not support prediction type {self.config.prediction_type}."
            )

        # Lumina2 supports up to 256 tokens by default
        if self.config.tokenizer_max_length is None:
            self.config.tokenizer_max_length = 256
        elif self.config.tokenizer_max_length > 512:
            logger.warning(f"{self.NAME} has a maximum token length of 512. Setting to 512.")
            self.config.tokenizer_max_length = 512

        # Lumina2 default inference steps
        if self.config.validation_num_inference_steps > 30:
            logger.warning(
                f"{self.NAME} typically uses around 30 inference steps. Consider reducing --validation_num_inference_steps."
            )

    def get_lora_target_layers(self):
        """Get LoRA target layers for Lumina2"""
        manual_targets = self._get_peft_lora_target_modules()
        if manual_targets:
            return manual_targets
        if getattr(self.config, "slider_lora_target", False) and self.config.lora_type.lower() == "standard":
            return getattr(self, "SLIDER_LORA_TARGET", None) or self.DEFAULT_SLIDER_LORA_TARGET
        if self.config.lora_type.lower() == "standard":
            # Lumina2 uses standard attention layer targeting
            return self.DEFAULT_LORA_TARGET
        elif self.config.lora_type.lower() == "lycoris":
            return self.DEFAULT_LYCORIS_TARGET
        else:
            raise NotImplementedError(f"Unknown LoRA target type {self.config.lora_type}.")

    def custom_model_card_schedule_info(self):
        """Custom model card info for Lumina2"""
        output_args = []

        # Add training configuration info
        if hasattr(self.config, "flow_matching_loss"):
            output_args.append(f"flow_matching_loss={self.config.flow_matching_loss}")

        if self.config.model_type == "lora":
            output_args.append(f"lora_rank={self.config.lora_rank}")

        output_str = f" (parameters={output_args})" if output_args else ""

        return output_str

    @classmethod
    def get_acceleration_presets(cls) -> list[AccelerationPreset]:
        # Common settings for memory optimization presets
        _base_memory_config = {
            "base_model_precision": "no_change",
            "gradient_checkpointing": True,
        }

        return [
            # Basic tab - RamTorch presets
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="basic",
                name="RamTorch - Basic",
                description="Streams half of transformer block weights from CPU RAM.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~30%",
                tradeoff_speed="Increases training time by ~20%",
                tradeoff_notes="Requires 64GB+ system RAM. CUDA/ROCm only.",
                requires_cuda=True,
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "transformer_blocks.*",
                },
            ),
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="aggressive",
                name="RamTorch - Aggressive",
                description="Streams all transformer block weights from CPU RAM.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~60%",
                tradeoff_speed="Increases training time by ~50%",
                tradeoff_notes="Requires 64GB+ system RAM. CUDA/ROCm only.",
                requires_cuda=True,
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "*",
                },
            ),
            # DeepSpeed presets (multi-GPU only)
            *get_deepspeed_presets(_base_memory_config),
            # SDNQ presets (works on AMD, Apple, NVIDIA)
            *get_sdnq_presets(_base_memory_config),
            # TorchAO presets (NVIDIA only)
            *get_torchao_presets(_base_memory_config),
            # Quanto presets (works on AMD, Apple, NVIDIA)
            *get_quanto_presets(_base_memory_config),
            # BitsAndBytes presets (NVIDIA only)
            *get_bitsandbytes_presets(_base_memory_config),
        ]


from simpletuner.helpers.models.registry import ModelRegistry

ModelRegistry.register("lumina2", Lumina2)
