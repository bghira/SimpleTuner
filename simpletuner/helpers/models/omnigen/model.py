import logging
from typing import Optional

import torch
from diffusers import AutoencoderKL, OmniGenPipeline
from diffusers.pipelines.omnigen.processor_omnigen import OmniGenMultiModalProcessor
from transformers import AutoTokenizer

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
from simpletuner.helpers.models.omnigen.collator import OmniGenTrainingCollator
from simpletuner.helpers.models.omnigen.transformer import OmniGenTransformer2DModel

logger = logging.getLogger(__name__)


class OmniGen(ImageModelFoundation):
    NAME = "OmniGen"
    MODEL_DESCRIPTION = "Unified multimodal generation model"
    ENABLED_IN_WIZARD = True
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    AUTOENCODER_CLASS = AutoencoderKL
    LATENT_CHANNEL_COUNT = 4  # Default, user should override if different
    MODEL_CLASS = OmniGenTransformer2DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: OmniGenPipeline,
    }
    DEFAULT_MODEL_FLAVOUR = "v1"
    HUGGINGFACE_PATHS = {
        "v1": "Shitao/OmniGen-v1-diffusers",
    }

    @classmethod
    def max_swappable_blocks(cls, config=None) -> Optional[int]:
        # OmniGen 3B is based on Phi-3 with 24 transformer layers
        return 23

    @classmethod
    def get_acceleration_presets(cls) -> list[AccelerationPreset]:
        # Common settings for memory optimization presets
        _base_memory_config = {
            "base_model_precision": "no_change",
            "gradient_checkpointing": True,
        }

        return [
            # RamTorch presets (Basic tab) - 3 levels for 3B model
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="basic",
                name="RamTorch - Basic",
                description="Offloads half of transformer layers to CPU RAM.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~30%",
                tradeoff_speed="Increases training time by ~20%",
                tradeoff_notes="Requires 24GB+ system RAM.",
                requires_min_system_ram_gb=24,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "layers.12.*,layers.13.*,layers.14.*,layers.15.*,layers.16.*,layers.17.*,layers.18.*,layers.19.*,layers.20.*,layers.21.*,layers.22.*,layers.23.*",
                },
            ),
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="balanced",
                name="RamTorch - Balanced",
                description="Offloads most transformer layers, keeping first 6 on GPU.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~45%",
                tradeoff_speed="Increases training time by ~35%",
                tradeoff_notes="Requires 32GB+ system RAM.",
                requires_min_system_ram_gb=32,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "layers.6.*,layers.7.*,layers.8.*,layers.9.*,layers.10.*,layers.11.*,layers.12.*,layers.13.*,layers.14.*,layers.15.*,layers.16.*,layers.17.*,layers.18.*,layers.19.*,layers.20.*,layers.21.*,layers.22.*,layers.23.*",
                },
            ),
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="aggressive",
                name="RamTorch - Aggressive",
                description="Offloads all transformer layers to CPU RAM.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~60%",
                tradeoff_speed="Increases training time by ~50%",
                tradeoff_notes="Requires 48GB+ system RAM.",
                requires_min_system_ram_gb=48,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "layers.*",
                },
            ),
            # Block Swap presets (Basic tab) - 3 levels for 3B model
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="conservative",
                name="Block Swap - Conservative",
                description="Swaps 8 of 24 blocks between GPU and CPU.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~25%",
                tradeoff_speed="Increases training time by ~15%",
                tradeoff_notes="Requires 24GB+ system RAM.",
                requires_min_system_ram_gb=24,
                config={**_base_memory_config, "musubi_blocks_to_swap": 8},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="balanced",
                name="Block Swap - Balanced",
                description="Swaps 12 of 24 blocks between GPU and CPU.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~40%",
                tradeoff_speed="Increases training time by ~25%",
                tradeoff_notes="Requires 32GB+ system RAM.",
                requires_min_system_ram_gb=32,
                config={**_base_memory_config, "musubi_blocks_to_swap": 12},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="aggressive",
                name="Block Swap - Aggressive",
                description="Swaps 18 of 24 blocks between GPU and CPU.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~55%",
                tradeoff_speed="Increases training time by ~40%",
                tradeoff_notes="Requires 48GB+ system RAM.",
                requires_min_system_ram_gb=48,
                config={**_base_memory_config, "musubi_blocks_to_swap": 18},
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

    TEXT_ENCODER_CONFIGURATION = {}

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self.processor = None
        self._validate_xm_support()

    def supports_crepa_self_flow(self) -> bool:
        return True

    def flow_matching_target_direction(self) -> float:
        return -1.0

    def uses_text_embeddings_cache(self) -> bool:
        return False

    def get_transforms(self, dataset_type: str = "image"):
        from torchvision import transforms

        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
            ]
        )

    def _encode_prompts(self, prompts, is_negative_prompt=False):
        # OmniGen uses token IDs directly; the text encoder caching is skipped during factory init.
        raise NotImplementedError("OmniGen does not use encode_prompts during training.")

    def convert_negative_text_embed_for_pipeline(self, text_embedding):
        # OmniGen does not use negative text embeddings
        return {}

    def convert_text_embed_for_pipeline(self, text_embedding):
        # OmniGen does not use text embeddings
        return {}

    def _load_preprocessor(self):
        if self.processor is not None:
            return

        # Load the model and tokenizer
        self.tokenizers = [
            AutoTokenizer.from_pretrained(
                self.config.pretrained_model_name_or_path,
                subfolder="tokenizer",
                revision=self.config.revision,
            )
        ]
        self.processor = OmniGenMultiModalProcessor(self.tokenizers[0], max_image_size=1024)
        self.processor.collator = OmniGenTrainingCollator(
            # keep_raw_resolution=self.config.keep_raw_resolution,
        )

    def prepare_batch_conditions(self, batch: dict, state: dict) -> dict:
        """OmniGen-specific flow matching preparation"""
        if self.PREDICTION_TYPE is PredictionTypes.FLOW_MATCHING:
            if self._mixflow_enabled():
                return batch
            _, t = self.sample_flow_sigmas(batch=batch, state=state)

            # OmniGen uses timesteps from 0 to 1, NOT scaled by 1000
            batch["timesteps"] = t  # Keep as 0-1 range

            # OmniGen doesn't use sigmas in the traditional sense
            # They directly use t for interpolation
            batch["sigmas"] = t  # For compatibility with base class

            # Expand t to match latent dimensions
            t_view = t.view(-1, 1, 1, 1)

            # Create noisy samples using OmniGen's formulation
            # xt = t * x1 + (1-t) * x0
            # where x1 = clean latents, x0 = noise
            batch["noisy_latents"] = t_view * batch["latents"].float() + (1.0 - t_view) * batch["noise"].float()

            # Store t for potential debugging
            batch["t"] = t

        return batch

    def sample_flow_sigmas(self, batch: dict, state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if self._mixflow_enabled():
            return super().sample_flow_sigmas(batch=batch, state=state)
        bsz = batch["latents"].shape[0]
        device = batch["latents"].device
        if self._uses_flow_cubic_schedule():
            t = self._sample_flow_cubic_values(bsz, device)
        else:
            u = torch.normal(mean=0.0, std=1.0, size=(bsz,), device=device)
            t = torch.sigmoid(u)
        return t, t

    # The native batch stores the clean fraction in both sigmas and model time.
    SCHEDULED_SAMPLING_DATA_FRACTION = True

    def flow_matching_timesteps_from_sigmas(
        self,
        sigmas: torch.Tensor,
        *,
        reference_timesteps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del reference_timesteps
        return (1.0 - sigmas).clamp(0.0, 1.0)

    def _prepare_crepa_self_flow_batch(self, batch: dict, state: dict) -> dict:
        latents = batch["latents"]
        input_noise = batch["noise"].to(device=latents.device, dtype=latents.dtype)
        base_t = batch["timesteps"].to(device=latents.device, dtype=latents.dtype)
        _, alt_t = self.sample_flow_sigmas(batch=batch, state=state)
        alt_t = alt_t.to(device=latents.device, dtype=latents.dtype)

        patch_size = int(max(getattr(self.unwrap_model(model=self.model).config, "patch_size", 2), 1))
        _, _, height, width = latents.shape
        token_height = max(height // patch_size, 1)
        token_width = max(width // patch_size, 1)
        mask_ratio = float(getattr(self.config, "crepa_self_flow_mask_ratio", 0.1) or 0.0)
        token_mask = (
            torch.rand(latents.shape[0], token_height, token_width, device=latents.device, dtype=latents.dtype) < mask_ratio
        )

        base_t_view = base_t.view(-1, 1, 1)
        alt_t_view = alt_t.view(-1, 1, 1)
        student_token_t = torch.where(token_mask, alt_t_view, base_t_view)
        student_t_grid = student_token_t.repeat_interleave(patch_size, dim=1).repeat_interleave(patch_size, dim=2)
        student_t_grid = student_t_grid[:, None, :height, :width]

        teacher_t = torch.minimum(base_t, alt_t)
        teacher_t_grid = teacher_t.view(-1, 1, 1, 1)

        batch["sigmas"] = student_t_grid.to(dtype=latents.dtype)
        batch["timesteps"] = student_token_t.flatten(1)
        batch["noisy_latents"] = student_t_grid * latents.float() + (1.0 - student_t_grid) * input_noise.float()
        batch["crepa_teacher_sigmas"] = teacher_t_grid.to(dtype=latents.dtype)
        batch["crepa_teacher_timesteps"] = teacher_t.to(dtype=latents.dtype)
        batch["crepa_teacher_noisy_latents"] = (
            teacher_t_grid * latents.float() + (1.0 - teacher_t_grid) * input_noise.float()
        )
        batch["crepa_self_flow_mask"] = token_mask
        return batch

    def _prepare_model_predict_timesteps(
        self,
        raw_timesteps,
        *,
        batch_size: int,
        sequence_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not torch.is_tensor(raw_timesteps):
            raw_timesteps = torch.tensor(raw_timesteps, device=device, dtype=dtype)
        else:
            raw_timesteps = raw_timesteps.to(device=device, dtype=dtype)

        if raw_timesteps.max() > 1.0:
            raw_timesteps = raw_timesteps / 1000.0

        if raw_timesteps.ndim == 0:
            return raw_timesteps.expand(batch_size)
        if raw_timesteps.ndim == 1:
            if raw_timesteps.shape[0] == 1:
                return raw_timesteps.expand(batch_size)
            if raw_timesteps.shape[0] == batch_size:
                return raw_timesteps
            raise ValueError(
                f"OmniGen expected 1 timestep or {batch_size} per-batch timesteps, got {raw_timesteps.shape[0]}."
            )
        if raw_timesteps.ndim == 2:
            if raw_timesteps.shape[1] != sequence_length:
                raise ValueError(
                    f"OmniGen expected tokenwise timesteps with sequence length {sequence_length}, got {raw_timesteps.shape[1]}."
                )
            if raw_timesteps.shape[0] == 1:
                return raw_timesteps.expand(batch_size, -1)
            if raw_timesteps.shape[0] == batch_size:
                return raw_timesteps
            raise ValueError(
                f"OmniGen expected tokenwise timesteps for batch size {batch_size}, got {raw_timesteps.shape[0]}."
            )
        raise ValueError(
            f"OmniGen expected a scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(raw_timesteps.shape)}."
        )

    def loss(self, prepared_batch, model_output, apply_conditioning_mask=True):
        """OmniGen-specific loss calculation"""
        # Get the model prediction
        model_pred = model_output["model_prediction"]

        # Calculate target as in OmniGen
        target = self.get_flow_matching_target(prepared_batch)
        # print(f"Model pred: min={model_pred.min().item():.4f}, max={model_pred.max().item():.4f}, mean={model_pred.mean().item():.4f}, std={model_pred.std().item():.4f}")
        # print(f"Target: min={target.min().item():.4f}, max={target.max().item():.4f}, mean={target.mean().item():.4f}, std={target.std().item():.4f}")
        # print(f"Loss contribution: {((model_pred - target)**2).mean().item():.4f}")
        # Calculate MSE loss
        loss = torch.nn.functional.mse_loss(model_pred.float(), target.float(), reduction="none")

        # Average over all dimensions
        loss = loss.mean()

        return loss

    def _prepare_xm_noise_candidates(self, prepared_batch: dict, *, family_name: str | None = None) -> dict:
        self._validate_xm_support()
        candidate_count = self.xm_config.candidate_count
        latents = prepared_batch.get("latents")
        timesteps = prepared_batch.get("timesteps")
        if not torch.is_tensor(latents) or not torch.is_tensor(timesteps):
            raise ValueError("OmniGen XM noise-candidate training requires latents and timesteps tensors.")
        if "noisy_latents" not in prepared_batch:
            raise ValueError("OmniGen XM noise-candidate training requires prepared noisy_latents.")
        if prepared_batch.get("target") is not None:
            raise ValueError("OmniGen XM noise-candidate training cannot be used with an explicit prepared target.")

        batch_size = latents.shape[0]
        expanded_batch = {}
        for key, value in prepared_batch.items():
            if key == "prompts" and isinstance(value, list) and len(value) == batch_size:
                expanded_batch[key] = value * candidate_count
            else:
                expanded_batch[key] = self._repeat_xm_candidate_value(value, candidate_count, batch_size)
        expanded_latents = expanded_batch["latents"]
        candidate_noise = torch.randn_like(expanded_latents)
        expanded_t = expanded_batch["timesteps"].to(device=expanded_latents.device, dtype=expanded_latents.dtype)
        t_view = expanded_t.view(-1, *([1] * (expanded_latents.ndim - 1)))
        expanded_batch["noise"] = candidate_noise
        expanded_batch["input_noise"] = candidate_noise
        expanded_batch["sigmas"] = expanded_t
        expanded_batch["t"] = expanded_t
        expanded_batch["noisy_latents"] = t_view * expanded_latents.float() + (1.0 - t_view) * candidate_noise.float()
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

    def _xm_diffusion_loss_tensor(
        self, prepared_batch: dict, model_output: dict, apply_conditioning_mask: bool, *, family_name: str | None = None
    ) -> torch.Tensor:
        del apply_conditioning_mask, family_name
        target = self.get_flow_matching_target(prepared_batch)
        return torch.nn.functional.mse_loss(model_output["model_prediction"].float(), target.float(), reduction="none")

    def model_predict(self, prepared_batch):
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch)
            model_output = self._model_predict_single(prepared_batch)
            model_output["xm_candidate_count"] = self.xm_config.candidate_count
            return model_output
        return self._model_predict_single(prepared_batch)

    def _model_predict_single(self, prepared_batch):
        self._load_preprocessor()
        hidden_states_buffer = self._new_hidden_state_buffer()
        batch_latents = prepared_batch["noisy_latents"]  # shape [B, 4, H, W]

        # Build list of input text and image features
        all_features = []
        for prompt, latents in zip(prepared_batch["prompts"], batch_latents):
            prompt_dict = self.processor.process_multi_modal_prompt(prompt, input_images=None)
            features = (prompt_dict, latents)  # Pass latents directly
            all_features.append(features)

        # Run the custom collator to collect latent features into a batch with padding and masks
        processed_data = self.processor.collator(all_features)

        output_latents = processed_data["output_latents"].to(self.accelerator.device)
        sequence_length = (output_latents.shape[-2] // self.model.config.patch_size) * (
            output_latents.shape[-1] // self.model.config.patch_size
        )
        timesteps = self._prepare_model_predict_timesteps(
            prepared_batch["timesteps"],
            batch_size=output_latents.shape[0],
            sequence_length=sequence_length,
            device=self.accelerator.device,
            dtype=torch.float32,
        )

        model_out = self.model(
            hidden_states=output_latents,
            timestep=timesteps,
            input_ids=processed_data["input_ids"].to(self.accelerator.device),
            attention_mask=processed_data["attention_mask"].to(self.accelerator.device),
            position_ids=processed_data["position_ids"].to(self.accelerator.device),
            input_img_latents=processed_data["input_img_latents"] or [],
            input_image_sizes=processed_data["input_image_sizes"] or {},
            return_dict=False,
            hidden_states_buffer=hidden_states_buffer,
            **self._get_flowmap_r_timestep_forward_kwargs(prepared_batch),
        )[0]

        crepa_hidden = None
        crepa = getattr(self, "crepa_regularizer", None)
        capture_layer = prepared_batch.get(
            "crepa_capture_block_index",
            getattr(crepa, "block_index", None),
        )
        if crepa and crepa.enabled and hidden_states_buffer is not None and capture_layer is not None:
            crepa_hidden = hidden_states_buffer.get(f"layer_{int(capture_layer)}")

        return {
            "model_prediction": model_out,
            "crepa_hidden_states": crepa_hidden,
            "hidden_states_buffer": hidden_states_buffer,
        }


from simpletuner.helpers.models.registry import ModelRegistry

ModelRegistry.register("omnigen", OmniGen)
