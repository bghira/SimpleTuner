import logging
import math
import os
from typing import Optional

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from transformers import T5EncoderModel, T5TokenizerFast

from simpletuner.helpers.acceleration import (
    AccelerationBackend,
    AccelerationPreset,
    get_bitsandbytes_presets,
    get_deepspeed_presets,
    get_quanto_presets,
    get_sdnq_presets,
    get_torchao_presets,
)
from simpletuner.helpers.models.common import ModelTypes, PipelineTypes, PredictionTypes, VideoModelFoundation
from simpletuner.helpers.models.cosmos.pipeline import Cosmos2TextToImagePipeline
from simpletuner.helpers.models.cosmos.transformer import CosmosTransformer3DModel
from simpletuner.helpers.models.json_caption import prepare_text_inputs
from simpletuner.helpers.models.tae.types import VideoTAESpec
from simpletuner.helpers.musubi_block_swap import apply_musubi_pretrained_defaults
from simpletuner.helpers.scheduled_sampling.reflexflow import apply_reflexflow
from simpletuner.helpers.training.crepa import CrepaMode

logger = logging.getLogger(__name__)
from simpletuner.helpers.training.multi_process import should_log

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


class Cosmos2Image(VideoModelFoundation):
    SUPPORTS_MUON_CLIP = True
    FITS_JSON_CAPTIONS = True
    NAME = "Cosmos (T2I)"
    MODEL_DESCRIPTION = "NVIDIA's text-to-image transformer model"
    ENABLED_IN_WIZARD = True
    PREDICTION_TYPE = PredictionTypes.SAMPLE
    MODEL_TYPE = ModelTypes.TRANSFORMER
    AUTOENCODER_CLASS = AutoencoderKLWan
    LATENT_CHANNEL_COUNT = 16
    DEFAULT_NOISE_SCHEDULER = "rectified_flow_ab2"
    VALIDATION_PREVIEW_SPEC = VideoTAESpec(filename="taehv.pth", description="Hunyuan VAE compatible")
    # The safe diffusers default value for LoRA training targets.
    DEFAULT_LORA_TARGET = ["to_k", "to_q", "to_v", "to_out.0"]
    # Only training the Attention blocks by default.
    DEFAULT_LYCORIS_TARGET = ["Attention"]

    MODEL_CLASS = CosmosTransformer3DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: Cosmos2TextToImagePipeline,
        # PipelineTypes.IMG2IMG: None,
        # PipelineTypes.CONTROLNET: None,
    }

    # The default model flavor to use when none is specified.
    DEFAULT_MODEL_FLAVOUR = "2b"
    HUGGINGFACE_PATHS = {
        "2b": "nvidia/Cosmos-Predict2-2B-Text2Image",
        "14b": "nvidia/Cosmos-Predict2-14B-Text2Image",
    }
    MODEL_LICENSE = "other"

    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "T5 11B",
            "tokenizer": T5TokenizerFast,
            "subfolder": "text_encoder",
            "tokenizer_subfolder": "tokenizer",
            "model": T5EncoderModel,
        },
    }
    sigma_max = 80.0
    sigma_min = 0.002
    sigma_data = 1.0
    final_sigmas_type = "sigma_min"
    sigma_schedule_order = 7.0

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self._validate_xm_support()

    @property
    def crepa_mode(self) -> CrepaMode:
        return CrepaMode.IMAGE

    def supports_crepa_self_flow(self) -> bool:
        return True

    def _select_crepa_hidden_states(self, prepared_batch: dict, hidden_states_buffer):
        if hidden_states_buffer is None:
            return None
        crepa = getattr(self, "crepa_regularizer", None)
        capture_layer = prepared_batch.get(
            "crepa_capture_block_index",
            getattr(crepa, "block_index", None),
        )
        if capture_layer is None:
            return None
        return hidden_states_buffer.get(f"layer_{int(capture_layer)}")

    def _prepare_crepa_self_flow_batch(self, batch: dict, state: dict) -> dict:
        latents = batch["latents"]
        input_noise = batch["input_noise"]
        base_sigmas = batch["sigmas"].to(device=latents.device, dtype=latents.dtype).view(-1)
        alt_sigmas = self.prepare_edm_sigmas(latents.shape[0], latents.device)["sigmas"].to(
            device=latents.device, dtype=latents.dtype
        )

        _, _, num_frames, height, width = latents.shape
        p_t, p_h, p_w = self._crepa_self_flow_patch_size()
        token_frames = max(num_frames // p_t, 1)
        token_height = max(height // p_h, 1)
        token_width = max(width // p_w, 1)

        mask_ratio = float(getattr(self.config, "crepa_self_flow_mask_ratio", 0.1) or 0.0)
        token_mask = (
            torch.rand(
                latents.shape[0],
                token_frames,
                token_height,
                token_width,
                device=latents.device,
                dtype=latents.dtype,
            )
            < mask_ratio
        )

        base_sigma_view = base_sigmas.view(-1, 1, 1, 1)
        alt_sigma_view = alt_sigmas.view(-1, 1, 1, 1)
        student_token_sigmas = torch.where(token_mask, alt_sigma_view, base_sigma_view)
        student_sigma_grid = self._expand_crepa_self_flow_patch_values(student_token_sigmas, (p_t, p_h, p_w), latents.shape)

        teacher_sigmas = torch.minimum(base_sigmas, alt_sigmas).view(-1, 1, 1, 1, 1)

        batch["sigmas"] = student_sigma_grid
        batch["timesteps"] = student_token_sigmas.flatten(1)
        batch["noisy_latents"] = latents + student_sigma_grid * input_noise
        batch["crepa_teacher_sigmas"] = teacher_sigmas
        batch["crepa_teacher_timesteps"] = teacher_sigmas.view(-1)
        batch["crepa_teacher_noisy_latents"] = latents + teacher_sigmas * input_noise
        batch["crepa_self_flow_mask"] = token_mask
        return batch

    def _latent_sequence_length(self, latent_tensor: torch.Tensor) -> int:
        transformer = self.unwrap_model(self.model) if getattr(self, "model", None) is not None else None
        config = getattr(transformer, "config", None)
        patch_size = getattr(config, "patch_size", (1, 2, 2))
        if isinstance(patch_size, int):
            p_t = p_h = p_w = max(int(patch_size), 1)
        else:
            p_t, p_h, p_w = (max(int(value), 1) for value in patch_size)
        return max(
            (latent_tensor.shape[2] // p_t) * (latent_tensor.shape[3] // p_h) * (latent_tensor.shape[4] // p_w),
            1,
        )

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

        if raw_timesteps.ndim == 0:
            sigmas = raw_timesteps.expand(batch_size)
        elif raw_timesteps.ndim == 1:
            if raw_timesteps.shape[0] == 1:
                sigmas = raw_timesteps.expand(batch_size)
            elif raw_timesteps.shape[0] == batch_size:
                sigmas = raw_timesteps
            else:
                raise ValueError(f"Cosmos expected 1 sigma or {batch_size} per-batch sigmas, got {raw_timesteps.shape[0]}.")
        elif raw_timesteps.ndim == 2:
            if raw_timesteps.shape[1] != sequence_length:
                raise ValueError(
                    f"Cosmos expected tokenwise sigmas with sequence length {sequence_length}, got {raw_timesteps.shape[1]}."
                )
            if raw_timesteps.shape[0] == 1:
                sigmas = raw_timesteps.expand(batch_size, -1)
            elif raw_timesteps.shape[0] == batch_size:
                sigmas = raw_timesteps
            else:
                raise ValueError(
                    f"Cosmos expected tokenwise sigmas for batch size {batch_size}, got {raw_timesteps.shape[0]}."
                )
        else:
            raise ValueError(
                f"Cosmos expected a scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(raw_timesteps.shape)}."
            )

        return sigmas / (sigmas + 1.0)

    def _cosmos2_sigma_grid(self, sigmas: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        if sigmas.shape[0] != latents.shape[0]:
            raise ValueError(
                f"{self.NAME} XM sigma batch size {sigmas.shape[0]} does not match latent batch size {latents.shape[0]}."
            )
        sigma_grid = sigmas.to(device=latents.device, dtype=latents.dtype)
        while sigma_grid.ndim < latents.ndim:
            sigma_grid = sigma_grid.unsqueeze(-1)
        try:
            torch.broadcast_shapes(tuple(sigma_grid.shape), tuple(latents.shape))
        except RuntimeError as exc:
            raise ValueError(
                f"{self.NAME} XM noise-candidate training requires sigmas broadcastable to latents; "
                f"got sigmas {tuple(sigmas.shape)} and latents {tuple(latents.shape)}."
            ) from exc
        return sigma_grid

    def _prepare_xm_noise_candidates(self, prepared_batch: dict, *, family_name: str | None = None) -> dict:
        label = family_name or self.NAME
        self._validate_xm_support()
        candidate_count = int(self.xm_config.candidate_count)
        latents = prepared_batch.get("latents")
        timesteps = prepared_batch.get("timesteps")
        sigmas = prepared_batch.get("sigmas")
        if not torch.is_tensor(latents) or not torch.is_tensor(timesteps):
            raise ValueError(f"{label} XM noise-candidate training requires latents and timesteps tensors.")
        if not torch.is_tensor(sigmas):
            raise ValueError(f"{label} XM noise-candidate training requires tensor sigmas.")
        if "noisy_latents" not in prepared_batch:
            raise ValueError(f"{label} XM noise-candidate training requires prepared noisy_latents.")
        if prepared_batch.get("target") is not None:
            raise ValueError(f"{label} XM noise-candidate training cannot be used with an explicit prepared target.")

        batch_size = latents.shape[0]
        expanded_batch = {
            key: self._repeat_xm_candidate_value(value, candidate_count, batch_size) for key, value in prepared_batch.items()
        }
        expanded_latents = expanded_batch["latents"]
        candidate_noise = torch.randn_like(expanded_latents)
        expanded_batch["noise"] = candidate_noise
        expanded_batch["input_noise"] = candidate_noise
        expanded_batch["noisy_latents"] = (
            expanded_latents
            + self._cosmos2_sigma_grid(
                expanded_batch["sigmas"],
                expanded_latents,
            )
            * candidate_noise
        )
        expanded_batch["xm_candidate_count"] = candidate_count
        expanded_batch["xm_original_batch_size"] = batch_size
        prepared_batch.clear()
        prepared_batch.update(expanded_batch)
        return prepared_batch

    @classmethod
    def max_swappable_blocks(cls, config=None) -> Optional[int]:
        # Cosmos2 has 28 transformer blocks
        # Leave at least 1 block on GPU
        return 27

    @classmethod
    def get_acceleration_presets(cls) -> list[AccelerationPreset]:
        # Common settings for memory optimization presets
        _base_memory_config = {
            "base_model_precision": "no_change",
            "gradient_checkpointing": True,
        }

        return [
            # RamTorch presets - 3 levels (Light, Balanced, Aggressive)
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="light",
                name="RamTorch - Light",
                description="Streams 7 of 28 transformer blocks (~25%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~22%",
                tradeoff_speed="Increases training time by ~15%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "transformer_blocks.0.*,transformer_blocks.1.*,transformer_blocks.2.*,transformer_blocks.3.*,transformer_blocks.4.*,transformer_blocks.5.*,transformer_blocks.6.*",
                },
            ),
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="balanced",
                name="RamTorch - Balanced",
                description="Streams 14 of 28 transformer blocks (~50%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~45%",
                tradeoff_speed="Increases training time by ~30%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "transformer_blocks.0.*,transformer_blocks.1.*,transformer_blocks.2.*,transformer_blocks.3.*,transformer_blocks.4.*,transformer_blocks.5.*,transformer_blocks.6.*,transformer_blocks.7.*,transformer_blocks.8.*,transformer_blocks.9.*,transformer_blocks.10.*,transformer_blocks.11.*,transformer_blocks.12.*,transformer_blocks.13.*",
                },
            ),
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="aggressive",
                name="RamTorch - Aggressive",
                description="Streams all transformer blocks (28 of 28).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~85%",
                tradeoff_speed="Increases training time by ~75%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "transformer_blocks.*",
                },
            ),
            # Block Swap presets - 3 levels (Light, Balanced, Aggressive)
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="light",
                name="Block Swap - Light",
                description="Swaps 7 of 28 blocks (~25%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~22%",
                tradeoff_speed="Increases training time by ~15%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 7},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="balanced",
                name="Block Swap - Balanced",
                description="Swaps 14 of 28 blocks (~50%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~45%",
                tradeoff_speed="Increases training time by ~35%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 14},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="aggressive",
                name="Block Swap - Aggressive",
                description="Swaps 23 of 28 blocks (~82%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~75%",
                tradeoff_speed="Increases training time by ~65%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 23},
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

    def _format_text_embedding(self, text_embedding: torch.Tensor):
        """
        Format the T5 text embedding for storage.

        Args:
            text_embedding (torch.Tensor): The embed to adjust.

        Returns:
            dict: Formatted embedding data.
        """
        return {
            "prompt_embeds": text_embedding,
        }

    def convert_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        """Convert stored embeddings for pipeline use."""
        # Only unsqueeze if it's missing the batch dimension
        prompt_embeds = text_embedding["prompt_embeds"]

        # Add batch dimension if missing
        if prompt_embeds.dim() == 2:  # Shape: [seq, dim]
            prompt_embeds = prompt_embeds.unsqueeze(0)  # Shape: [1, seq, dim]

        return {
            "prompt_embeds": prompt_embeds,
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        """Convert negative embeddings for pipeline use."""
        # Only unsqueeze if it's missing the batch dimension
        prompt_embeds = text_embedding["prompt_embeds"]

        # Add batch dimension if missing
        if prompt_embeds.dim() == 2:  # Shape: [seq, dim]
            prompt_embeds = prompt_embeds.unsqueeze(0)  # Shape: [1, seq, dim]

        return {
            "negative_prompt_embeds": prompt_embeds,
        }

    def _encode_prompts(self, prompts: list, is_negative_prompt: bool = False):
        """
        Encode a prompt using T5 encoder.

        Args:
            prompts: The list of prompts to encode.
            is_negative_prompt: Whether encoding negative prompts.

        Returns:
            Text encoder output (raw)
        """
        max_sequence_length = self.config.tokenizer_max_length or 512
        device = self.accelerator.device

        # Ensure prompts is a list
        prompts = [prompts] if isinstance(prompts, str) else prompts

        # Tokenize
        prompts = prepare_text_inputs(self.tokenizers[0], prompts, max_sequence_length)
        text_inputs = self.tokenizers[0](
            prompts,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
            return_attention_mask=True,
        )

        text_input_ids = text_inputs.input_ids.to(device)
        attention_mask = text_inputs.attention_mask.bool().to(device)

        # Encode
        with torch.no_grad():
            prompt_embeds = self.text_encoders[0](text_input_ids, attention_mask=attention_mask).last_hidden_state

        # Apply attention mask to zero out padding tokens
        lengths = attention_mask.sum(dim=1).cpu()
        for i, length in enumerate(lengths):
            prompt_embeds[i, length:] = 0

        return prompt_embeds

    def pre_vae_encode_transform_sample(self, sample):
        """
        We have to boost the thing from image to video w/ single frame.
        """
        if sample.ndim == 4:
            # Single frame, add a dummy dimension for num_frames
            sample = sample.unsqueeze(2)
        elif sample.ndim != 5:
            raise ValueError(f"Cosmos T2I expects input with 4 or 5 dimensions, got {sample.ndim}.")

        return sample

    def prepare_batch(self, batch: dict, state: dict) -> dict:
        """
        1. Move tensors to the accelerator device / dtype.
        2. Draw σ from the log-uniform EDM schedule.
        3. Add additive Gaussian noise  xₜ = x₀ + σ ε.
        4. Store `sigmas` (broadcast shape B×1×1×1×1) and `noisy_latents`.
        Everything else (prompt embeds, masks, etc.) follows the base
        implementation.
        """
        if not batch:
            return batch

        # ---------- move prompt embeds & latents to device --------------
        target_kwargs = {
            "device": self.accelerator.device,
            "dtype": self.config.weight_dtype,
        }

        if batch.get("prompt_embeds") is not None:
            batch["encoder_hidden_states"] = batch["prompt_embeds"].to(**target_kwargs)

        latents = batch["latent_batch"].to(**target_kwargs)  # clean x0
        batch["latents"] = latents

        # ---------- plain Gaussian noise ε ------------------------------
        noise = torch.randn_like(latents)
        batch["noise"] = noise
        batch["input_noise"] = noise  # no extra perturbation

        # ---------- draw σ and form x_t ---------------------------------
        bsz = latents.size(0)
        sigmas_info = self.prepare_edm_sigmas(bsz, self.accelerator.device)
        if isinstance(sigmas_info, dict):
            sigmas = sigmas_info.get("sigmas")
        else:
            sigmas = sigmas_info
        if sigmas is None:
            raise RuntimeError("prepare_edm_sigmas must return a tensor or a dict containing 'sigmas'.")
        sigmas = sigmas.to(self.accelerator.device, dtype=latents.dtype)

        crepa = getattr(self, "crepa_regularizer", None)
        if crepa and crepa.enabled and getattr(crepa, "use_self_flow_features", False):
            batch["sigmas"] = sigmas
            batch["timesteps"] = sigmas
            batch = self._prepare_crepa_self_flow_batch(batch=batch, state=state)
        else:
            sigmas_exp = sigmas.view(-1, 1, 1, 1, 1)  # B×1×1×1×1
            batch["sigmas"] = sigmas_exp
            batch["timesteps"] = sigmas
            batch["noisy_latents"] = latents + sigmas_exp * noise  # x_t

        # ---------- any ControlNet / mask specific tweaks ---------------
        batch = self.prepare_batch_conditions(batch=batch, state=state)
        return batch

    def model_predict(self, prepared_batch):
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch, family_name=self.NAME)
            model_output = self._model_predict_single(prepared_batch)
            model_output["xm_candidate_count"] = self.xm_config.candidate_count
            return model_output
        return self._model_predict_single(prepared_batch)

    def _model_predict_single(self, prepared_batch):
        xt = prepared_batch["noisy_latents"]
        sigmas = prepared_batch["sigmas"].view(-1, 1, 1, 1, 1)  # B×1×1×1×1
        B, _, _, H, W = xt.shape
        device = self.accelerator.device
        dtype = self.config.weight_dtype

        hidden_states_buffer = self._new_hidden_state_buffer()
        inv = 1.0 / (sigmas + 1.0)  # == c_in == c_skip
        cout = -sigmas * inv

        latent_in = xt * inv
        timestep = self._prepare_model_predict_timesteps(
            prepared_batch["timesteps"],
            batch_size=B,
            sequence_length=self._latent_sequence_length(xt),
            device=device,
            dtype=torch.float32,
        )

        pad_mask = torch.zeros(B, 1, H, W, device=device, dtype=latent_in.dtype)
        r_pred = self.model(
            hidden_states=latent_in.to(dtype),
            timestep=timestep,
            encoder_hidden_states=prepared_batch["encoder_hidden_states"].to(dtype),
            padding_mask=pad_mask,
            return_dict=False,
            hidden_states_buffer=hidden_states_buffer,
            **self._get_flowmap_r_timestep_forward_kwargs(prepared_batch),
        )[
            0
        ]  # transformer output

        x0_pred = inv * xt + cout * r_pred.float()  # behaviour identical to NVIDIA loop
        return {
            "model_prediction": x0_pred,
            "crepa_hidden_states": self._select_crepa_hidden_states(prepared_batch, hidden_states_buffer),
            "hidden_states_buffer": hidden_states_buffer,
        }

    def loss(self, prepared_batch, model_output, apply_conditioning_mask=True):
        x0 = prepared_batch["latents"].float()
        x0_pred = model_output["model_prediction"].float()
        sigmas = prepared_batch["sigmas"]

        w = (sigmas**2 + self.sigma_data**2) / (sigmas * self.sigma_data) ** 2
        while w.ndim < x0.ndim:
            w = w.unsqueeze(-1)

        loss = F.mse_loss(x0_pred, x0, reduction="none") * w

        mask = None
        if apply_conditioning_mask:
            ctype = prepared_batch.get("loss_mask_type")
            if ctype == "mask":
                m = prepared_batch["conditioning_pixel_values"][:, :1]
                m = torch.nn.functional.interpolate(m, size=loss.shape[2:], mode="area")
                mask = m / 2 + 0.5
            elif ctype == "segmentation":
                m = prepared_batch["conditioning_pixel_values"]
                m = torch.sum(m, dim=1, keepdim=True) / 3
                m = torch.nn.functional.interpolate(m, size=loss.shape[2:], mode="area")
                mask = ((m / 2 + 0.5) > 0).to(loss.dtype)

        loss = apply_reflexflow(self, prepared_batch, x0_pred, loss, mask=mask)
        if mask is not None:
            loss = loss * mask
        return loss.mean()

    def _xm_diffusion_loss_tensor(
        self,
        prepared_batch: dict,
        model_output: dict,
        apply_conditioning_mask: bool,
        *,
        family_name: str | None = None,
    ) -> torch.Tensor:
        x0 = prepared_batch["latents"].float()
        x0_pred = model_output["model_prediction"].float()
        sigmas = prepared_batch["sigmas"]

        w = (sigmas**2 + self.sigma_data**2) / (sigmas * self.sigma_data) ** 2
        while w.ndim < x0.ndim:
            w = w.unsqueeze(-1)

        loss = F.mse_loss(x0_pred, x0, reduction="none") * w

        if apply_conditioning_mask:
            ctype = prepared_batch.get("loss_mask_type")
            if ctype == "mask":
                m = prepared_batch["conditioning_pixel_values"][:, :1]
                m = torch.nn.functional.interpolate(m, size=loss.shape[2:], mode="area")
                loss *= m / 2 + 0.5
            elif ctype == "segmentation":
                m = prepared_batch["conditioning_pixel_values"]
                m = torch.sum(m, dim=1, keepdim=True) / 3
                m = torch.nn.functional.interpolate(m, size=loss.shape[2:], mode="area")
                loss *= ((m / 2 + 0.5) > 0).to(loss.dtype)

        return loss

    def prepare_edm_sigmas(self, bsz: int, device: torch.device):
        u = torch.rand(bsz, device=device, dtype=torch.float32)
        eps = torch.finfo(u.dtype).eps
        u = u.clamp_(eps, 1.0 - eps)
        log_sigma = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
        sigmas = torch.exp(log_sigma)
        sigmas = sigmas.clamp_(self.sigma_min, self.sigma_max)
        return {"sigmas": sigmas.to(device)}

    def check_user_config(self):
        """
        Checks self.config values against important issues.
        """
        if self.config.base_model_precision == "fp8-quanto":
            raise ValueError(
                f"{self.NAME} does not support fp8-quanto. Please use fp8-torchao or int8 precision level instead."
            )

        if self.config.aspect_bucket_alignment != 16:
            logger.warning(
                f"{self.NAME} requires an alignment value of 16px. Overriding the value of --aspect_bucket_alignment."
            )
            self.config.aspect_bucket_alignment = 16

        # T5 tokenizer settings
        if self.config.tokenizer_max_length is None:
            self.config.tokenizer_max_length = 512
            logger.info(f"Setting tokenizer max length to {self.config.tokenizer_max_length}")

        # Validation settings
        if self.config.validation_num_inference_steps < 30:
            logger.warning(
                f"{self.NAME} expects around 35 or more inference steps. "
                f"Consider increasing --validation_num_inference_steps to 35."
            )

        # Disable custom VAEs
        self.config.pretrained_vae_model_name_or_path = None

        # Ensure proper scheduler settings
        if hasattr(self.config, "flow_schedule_shift") and self.config.flow_schedule_shift is None:
            self.config.flow_schedule_shift = 1.0  # Cosmos default

    def custom_model_card_schedule_info(self):
        """
        Provide custom schedule information for model card.
        """
        output_args = []

        output_args.append(f"sigma_max={self.sigma_max}")
        output_args.append(f"sigma_min={self.sigma_min}")
        output_args.append(f"sigma_data={self.sigma_data}")

        if self.config.flow_schedule_auto_shift:
            output_args.append("flow_schedule_auto_shift")
        if self.config.flow_schedule_shift is not None:
            output_args.append(f"shift={self.config.flow_schedule_shift}")
        if self.config.flow_use_beta_schedule:
            output_args.append(f"flow_beta_schedule_alpha={self.config.flow_beta_schedule_alpha}")
            output_args.append(f"flow_beta_schedule_beta={self.config.flow_beta_schedule_beta}")

        output_str = f" (parameters={output_args})" if output_args else " (default parameters)"

        return output_str

    def get_latent_shapes(self, resolution: tuple) -> tuple:
        """
        Calculate latent shapes for given resolution.

        Args:
            resolution: (height, width) tuple

        Returns:
            (latent_height, latent_width) tuple
        """
        height, width = resolution
        latent_height = height // self.vae_scale_factor_spatial
        latent_width = width // self.vae_scale_factor_spatial

        return (latent_height, latent_width)

    def pretrained_load_args(self, pretrained_load_args: dict) -> dict:
        args = super().pretrained_load_args(pretrained_load_args)
        return apply_musubi_pretrained_defaults(self.config, args)

    def tread_init(self):
        """
        Initialize the TREAD model training method.
        """
        from simpletuner.helpers.training.tread import TREADRouter

        if (
            getattr(self.config, "tread_config", None) is None
            or getattr(self.config, "tread_config", None) is {}
            or getattr(self.config, "tread_config", {}).get("routes", None) is None
        ):
            logger.error("TREAD training requires you to configure the routes in the TREAD config")
            import sys

            sys.exit(1)

        self.unwrap_model(model=self.model).set_router(
            TREADRouter(
                seed=getattr(self.config, "seed", None) or 42,
                device=self.accelerator.device,
            ),
            self.config.tread_config["routes"],
        )


from simpletuner.helpers.models.registry import ModelRegistry

ModelRegistry.register("cosmos2image", Cosmos2Image)
