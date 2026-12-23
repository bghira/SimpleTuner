import logging
import os
import random
import threading
from functools import partial
from typing import Any, Dict, Optional

import torch
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from diffusers import WanImageToVideoPipeline as DiffusersWanImageToVideoPipeline
from torchvision import transforms
from transformers import CLIPImageProcessor, CLIPVisionModel, T5TokenizerFast, UMT5EncoderModel

from simpletuner.helpers.acceleration import (
    AccelerationBackend,
    AccelerationPreset,
    get_bitsandbytes_presets,
    get_deepspeed_presets,
    get_quanto_presets,
    get_sdnq_presets,
    get_torchao_presets,
)
from simpletuner.helpers.models.anyflow2 import WAN_BLOCK_TARGETS
from simpletuner.helpers.models.common import (
    ModelTypes,
    PipelineConditioningImageEmbedder,
    PipelineTypes,
    PredictionTypes,
    ValidationPipelineCall,
    VideoModelFoundation,
)
from simpletuner.helpers.models.flowmap import blend_flowmap_embeddings
from simpletuner.helpers.models.foundation_mixins import VideoToTensor
from simpletuner.helpers.models.tae.types import VideoTAESpec
from simpletuner.helpers.models.wan.pipeline import WanPipeline
from simpletuner.helpers.models.wan.transformer import WanTransformer3DModel
from simpletuner.helpers.musubi_block_swap import apply_musubi_pretrained_defaults
from simpletuner.helpers.training.flow_match import fix_flow_match_euler_schedule_bounds

logger = logging.getLogger(__name__)
from torch.nn import functional as F

from simpletuner.helpers.training.multi_process import should_log
from simpletuner.helpers.training.tread import TREADRouter
from simpletuner.helpers.training.wrappers import unwrap_model as accelerator_unwrap_model

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


def time_text_monkeypatch(
    self,
    timestep: torch.Tensor,
    encoder_hidden_states,
    encoder_hidden_states_image=None,
    timestep_sign=None,
    r_timestep=None,
):
    temb, timestep_seq_len = self._embed_timestep(timestep, encoder_hidden_states, self.time_embedder)

    if r_timestep is not None:
        delta_timestep = self._prepare_flowmap_delta_timestep(timestep, r_timestep)
        delta_emb, _ = self._embed_timestep(delta_timestep, encoder_hidden_states, self.delta_embedder)
        temb = blend_flowmap_embeddings(temb, delta_emb, self.flowmap_delta_emb_gate)

    if timestep_sign is not None:
        time_sign_embed = getattr(self, "time_sign_embed", None)
        if time_sign_embed is None:
            raise ValueError(
                "timestep_sign was provided but the model was loaded without `enable_time_sign_embed=True`. "
                "Enable TwinFlow (or load a TwinFlow-compatible checkpoint) to use signed-timestep conditioning."
            )
        sign_idx = (timestep_sign.view(-1) < 0).long().to(device=temb.device)
        sign_embedding = time_sign_embed(sign_idx).to(dtype=temb.dtype, device=temb.device)
        if timestep_seq_len is not None:
            sign_embedding = sign_embedding.unflatten(0, (-1, timestep_seq_len))
        temb = temb + sign_embedding

    timestep_proj = self.time_proj(self.act_fn(temb))

    encoder_hidden_states = self.text_embedder(encoder_hidden_states)
    if encoder_hidden_states_image is not None:
        encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)

    return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image


@torch.no_grad()
def add_first_frame_conditioning(
    latent_model_input: torch.Tensor,
    first_frame: torch.Tensor,
    vae: AutoencoderKLWan,
):
    """
    Adds first-frame conditioning for Wan 2.1-style I2V models by concatenating
    the encoded conditioning latents and mask alongside the noisy latents.
    """
    device = latent_model_input.device
    dtype = latent_model_input.dtype
    vae_scale_factor_temporal = 2 ** sum(getattr(vae, "temperal_downsample", []))

    _, _, num_latent_frames, latent_height, latent_width = latent_model_input.shape
    num_frames = (num_latent_frames - 1) * 4 + 1

    if first_frame.ndim == 3:
        first_frame = first_frame.unsqueeze(0)
    if first_frame.shape[0] != latent_model_input.shape[0]:
        first_frame = first_frame.expand(latent_model_input.shape[0], -1, -1, -1)

    vae_scale_factor = vae.config.scale_factor_spatial
    first_frame = torch.nn.functional.interpolate(
        first_frame,
        size=(
            latent_model_input.shape[3] * vae_scale_factor,
            latent_model_input.shape[4] * vae_scale_factor,
        ),
        mode="bilinear",
        align_corners=False,
    )
    first_frame = first_frame.unsqueeze(2)

    zero_frame = torch.zeros_like(first_frame)
    video_condition = torch.cat(
        [first_frame, *[zero_frame for _ in range(num_frames - 1)]],
        dim=2,
    )

    latent_condition = vae.encode(video_condition.to(device=device, dtype=dtype)).latent_dist.sample()
    latent_condition = latent_condition.to(device=device, dtype=dtype)

    latents_mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(device=device, dtype=dtype)
    latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(
        device=device, dtype=dtype
    )
    latent_condition = (latent_condition - latents_mean) * latents_std

    mask_lat_size = torch.ones(
        latent_model_input.shape[0],
        1,
        num_frames,
        latent_height,
        latent_width,
        device=device,
        dtype=dtype,
    )
    mask_lat_size[:, :, list(range(1, num_frames))] = 0
    first_frame_mask = mask_lat_size[:, :, 0:1]
    first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=2, repeats=vae_scale_factor_temporal)
    mask_lat_size = torch.concat([first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2)
    mask_lat_size = mask_lat_size.view(
        latent_model_input.shape[0],
        -1,
        vae_scale_factor_temporal,
        latent_height,
        latent_width,
    )
    mask_lat_size = mask_lat_size.transpose(1, 2)

    first_frame_condition = torch.concat([mask_lat_size, latent_condition], dim=1)
    conditioned_latent = torch.cat([latent_model_input, first_frame_condition], dim=1)

    return conditioned_latent


def _vae_temporal_scale_factor(vae: AutoencoderKLWan | None) -> int:
    vae_config = getattr(vae, "config", None)
    temporal_downsample = getattr(vae_config, "temperal_downsample", None)
    if temporal_downsample is None:
        temporal_downsample = getattr(vae, "temperal_downsample", None)
    return 2 ** sum(temporal_downsample) if temporal_downsample is not None else 4


@torch.no_grad()
def add_first_frame_latent_conditioning(
    latent_model_input: torch.Tensor,
    clean_latents: torch.Tensor,
    vae: AutoencoderKLWan | None = None,
    *,
    vae_scale_factor_temporal: int | None = None,
):
    """
    Adds Wan 2.1 I2V conditioning from already-cached clean latents when the
    batch does not carry explicit first-frame pixels.
    """
    device = latent_model_input.device
    dtype = latent_model_input.dtype
    if vae_scale_factor_temporal is None:
        vae_scale_factor_temporal = _vae_temporal_scale_factor(vae)

    batch, _, num_latent_frames, latent_height, latent_width = latent_model_input.shape
    num_frames = (num_latent_frames - 1) * vae_scale_factor_temporal + 1

    clean_latents = clean_latents.to(device=device, dtype=dtype)
    if clean_latents.shape[0] != batch:
        clean_latents = clean_latents.expand(batch, -1, -1, -1, -1)

    mask_lat_size = torch.ones(
        batch,
        1,
        num_frames,
        latent_height,
        latent_width,
        device=device,
        dtype=dtype,
    )
    mask_lat_size[:, :, 1:] = 0
    first_frame_mask = mask_lat_size[:, :, 0:1]
    first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=2, repeats=vae_scale_factor_temporal)
    mask_lat_size = torch.concat([first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2)
    mask_lat_size = mask_lat_size.view(batch, -1, vae_scale_factor_temporal, latent_height, latent_width)
    mask_lat_size = mask_lat_size.transpose(1, 2)

    latent_condition = torch.zeros_like(clean_latents)
    latent_condition[:, :, :1] = clean_latents[:, :, :1]
    first_frame_condition = torch.concat([mask_lat_size, latent_condition], dim=1)
    return torch.cat([latent_model_input, first_frame_condition], dim=1)


@torch.no_grad()
def add_first_frame_conditioning_v22(
    latent_model_input: torch.Tensor,
    first_frame: torch.Tensor,
    vae: AutoencoderKLWan,
    last_frame: Optional[torch.Tensor] = None,
):
    """
    Adds first (and optional last) frame conditioning for Wan 2.2-style models that
    overwrite latent time steps rather than concatenating additional channels.
    """
    device = latent_model_input.device
    dtype = latent_model_input.dtype
    bs, _, T, H, W = latent_model_input.shape
    scale = vae.config.scale_factor_spatial
    target_h = H * scale
    target_w = W * scale

    if first_frame.ndim == 3:
        first_frame = first_frame.unsqueeze(0)
    if first_frame.shape[0] != bs:
        first_frame = first_frame.expand(bs, -1, -1, -1)

    first_frame_up = torch.nn.functional.interpolate(
        first_frame,
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    ).unsqueeze(2)
    encoded = vae.encode(first_frame_up.to(device=device, dtype=vae.dtype)).latent_dist.sample().to(dtype)

    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(device=device, dtype=dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(device=device, dtype=dtype)
    encoded = (encoded - mean) * std

    latent = latent_model_input.clone()
    latent[:, :, : encoded.shape[2]] = encoded

    mask = torch.ones(bs, 1, T, H, W, device=device, dtype=dtype)
    mask[:, :, : encoded.shape[2]] = 0.0

    if last_frame is not None:
        if last_frame.ndim == 3:
            last_frame = last_frame.unsqueeze(0)
        if last_frame.shape[0] != bs:
            last_frame = last_frame.expand(bs, -1, -1, -1)
        last_frame_up = torch.nn.functional.interpolate(
            last_frame,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).unsqueeze(2)
        last_encoded = vae.encode(last_frame_up.to(device=device, dtype=vae.dtype)).latent_dist.sample().to(dtype)
        last_encoded = (last_encoded - mean) * std
        latent[:, :, -last_encoded.shape[2] :] = last_encoded
        mask[:, :, -last_encoded.shape[2] :] = 0.0

    return latent, mask


class WanImageToVideoPipeline(DiffusersWanImageToVideoPipeline):
    _get_t5_prompt_embeds = WanPipeline._get_t5_prompt_embeds


class Wan(VideoModelFoundation):
    SUPPORTS_MUON_CLIP = True
    FITS_JSON_CAPTIONS = True
    NAME = "Wan"
    MODEL_DESCRIPTION = "Video generation model (text-to-video)"
    ENABLED_IN_WIZARD = True
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    ATTENTION_KWARG_NAME = "attention_kwargs"
    AUTOENCODER_CLASS = AutoencoderKLWan
    LATENT_CHANNEL_COUNT = 16
    _vae_scale_factor_temporal = 4
    _TAE_SPEC_21 = VideoTAESpec(filename="taew2_1.pth", description="Wan 2.1 / 2.2 14B VAE")
    _TAE_SPEC_22 = VideoTAESpec(filename="taew2_2.pth", description="Wan 2.2 5B VAE", patch_size=2, latent_channels=48)
    DEFAULT_NOISE_SCHEDULER = "unipc"
    # The safe diffusers default value for LoRA training targets.
    DEFAULT_LORA_TARGET = ["to_k", "to_q", "to_v", "to_out.0"]
    SLIDER_LORA_TARGET = ["to_k", "to_q", "to_v", "to_out.0"]
    # Only training the Attention blocks by default.
    DEFAULT_LYCORIS_TARGET = ["Attention"]
    XM_SEQUENCE_LIST_KEYS = frozenset({"conditioning_pixel_values_multi"})

    MODEL_CLASS = WanTransformer3DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: WanPipeline,
        PipelineTypes.IMG2VIDEO: WanImageToVideoPipeline,
        # PipelineTypes.IMG2IMG: None,
        # PipelineTypes.CONTROLNET: None,
    }

    # The default model flavor to use when none is specified.
    DEFAULT_MODEL_FLAVOUR = "t2v-480p-1.3b-2.1"
    WAN22_T2V_A14B_PATH = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    ANIMEGEN_T2V_HIGH_PATH = "https://huggingface.co/aidealab/AnimeGen-T2V/resolve/main/high_noise.safetensors"
    ANIMEGEN_T2V_LOW_PATH = "https://huggingface.co/aidealab/AnimeGen-T2V/resolve/main/low_noise.safetensors"
    SUPPORTS_MULTISTAGE_VALIDATION = True
    HUGGINGFACE_PATHS = {
        "t2v-480p-1.3b-2.1": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "t2v-480p-14b-2.1": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "i2v-14b-2.1": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        "i2v-14b-2.1-720p": "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
        "i2v-14b-2.2-high": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        "i2v-14b-2.2-low": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        "animegen-t2v-high": WAN22_T2V_A14B_PATH,
        "animegen-t2v-low": WAN22_T2V_A14B_PATH,
        "flf2v-14b-2.1": "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers",
        "vace-1.3b-2.1": "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        "vace-14b-2.1": "Wan-AI/Wan2.1-VACE-14B-diffusers",
        "ti2v-5b-2.2": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        # "i2v-480p-14b-2.1": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        # "i2v-720p-14b-2.1": "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
    }
    MODEL_LICENSE = "apache-2.0"

    def _configured_anyflow(self) -> bool:
        return str(getattr(self.config, "distillation_method", "") or "").strip().lower() == "anyflow"

    def _anyflow_distillation_config(self) -> dict:
        configured = getattr(self.config, "distillation_config", None)
        configured = configured if isinstance(configured, dict) else {}
        anyflow_config = configured.get("anyflow", configured)
        return anyflow_config if isinstance(anyflow_config, dict) else {}

    def get_lora_target_layers(self):
        manual_targets = self._get_peft_lora_target_modules()
        if manual_targets:
            return manual_targets
        if getattr(self.config, "distillation_method", None) == "anyflow2":
            return [*WAN_BLOCK_TARGETS, "proj_out.basis_proj"]
        if not self._configured_anyflow() or str(getattr(self.config, "lora_type", "standard")).lower() != "standard":
            return super().get_lora_target_layers()

        # Match NVIDIA AnyFlow's Wan adapter scope. The explicit attn1 prefix is
        # important: Wan's generic suffix targets also match cross-attention.
        targets = [
            "attn1.to_q",
            "attn1.to_k",
            "attn1.to_v",
            "attn1.to_out.0",
            "ffn.net.0.proj",
            "ffn.net.2",
        ]
        anyflow_config = self._anyflow_distillation_config()
        if bool(anyflow_config.get("train_time_embedder", True)):
            targets.extend(
                [
                    "condition_embedder.time_embedder.linear_1",
                    "condition_embedder.time_embedder.linear_2",
                ]
            )
        if bool(anyflow_config.get("train_delta_embedder", True)):
            targets.extend(
                [
                    "condition_embedder.delta_embedder.linear_1",
                    "condition_embedder.delta_embedder.linear_2",
                ]
            )
        return targets

    WAN_STAGE_OVERRIDES: Dict[str, Dict[str, object]] = {
        "i2v-14b-2.2-high": {
            "trained_stage": "high",
            "stage_subfolder": "transformer_2",
            "other_stage_subfolder": "transformer",
            "flow_shift": 5.0,
            "sample_steps": 40,
            "boundary_ratio": 0.90,
            "guidance": {"high": 3.5, "low": 3.5},
        },
        "i2v-14b-2.2-low": {
            "trained_stage": "low",
            "stage_subfolder": "transformer",
            "other_stage_subfolder": "transformer_2",
            "flow_shift": 5.0,
            "sample_steps": 40,
            "boundary_ratio": 0.90,
            "guidance": {"high": 3.5, "low": 3.5},
        },
        "flf2v-14b-2.2-high": {
            "trained_stage": "high",
            "stage_subfolder": "transformer_2",
            "other_stage_subfolder": "transformer",
            "flow_shift": 5.0,
            "sample_steps": 40,
            "boundary_ratio": 0.90,
            "guidance": {"high": 3.5, "low": 3.5},
        },
        "flf2v-14b-2.2-low": {
            "trained_stage": "low",
            "stage_subfolder": "transformer",
            "other_stage_subfolder": "transformer_2",
            "flow_shift": 5.0,
            "sample_steps": 40,
            "boundary_ratio": 0.90,
            "guidance": {"high": 3.5, "low": 3.5},
        },
        "animegen-t2v-high": {
            "trained_stage": "high",
            "stage_subfolder": None,
            "other_stage_subfolder": None,
            "stage_model_path": ANIMEGEN_T2V_HIGH_PATH,
            "other_stage_model_path": ANIMEGEN_T2V_LOW_PATH,
            "flow_shift": 3.0,
            "sample_steps": 8,
            "boundary_ratio": 0.875,
            "guidance": {"high": 1.0, "low": 1.0},
        },
        "animegen-t2v-low": {
            "trained_stage": "low",
            "stage_subfolder": None,
            "other_stage_subfolder": None,
            "stage_model_path": ANIMEGEN_T2V_LOW_PATH,
            "other_stage_model_path": ANIMEGEN_T2V_HIGH_PATH,
            "flow_shift": 3.0,
            "sample_steps": 8,
            "boundary_ratio": 0.875,
            "guidance": {"high": 1.0, "low": 1.0},
        },
    }

    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "UMT5",
            "tokenizer": T5TokenizerFast,
            "subfolder": "text_encoder",
            "tokenizer_subfolder": "tokenizer",
            "model": UMT5EncoderModel,
        },
    }

    def requires_special_scheduler_setup(self) -> bool:
        return True

    def _load_scheduler_for_pipeline(self, pipeline_type: str):
        return fix_flow_match_euler_schedule_bounds(
            FlowMatchEulerDiscreteScheduler.from_pretrained(
                self._model_config_path(),
                subfolder="scheduler",
                revision=self.config.revision,
                shift=self.config.flow_schedule_shift,
            )
        )

    def supports_crepa_self_flow(self) -> bool:
        return bool(getattr(self, "_wan_expand_timesteps", False))

    def _prepare_crepa_self_flow_batch(self, batch: dict, state: dict) -> dict:
        return self._prepare_video_crepa_self_flow_batch(batch=batch, state=state)

    @classmethod
    def adjust_video_frames(cls, num_frames: int) -> int:
        """Adjust frame count to satisfy frames % 8 == 1 constraint."""
        if num_frames % 8 == 1:
            return num_frames
        # Round down to nearest valid count
        adjusted = ((num_frames - 1) // 8) * 8 + 1
        return max(adjusted, 1)

    @classmethod
    def max_swappable_blocks(cls, config=None) -> Optional[int]:
        # WAN has 40 transformer blocks
        # Leave at least 1 block on GPU
        return 39

    @classmethod
    def get_acceleration_presets(cls) -> list[AccelerationPreset]:
        # Common settings for memory optimization presets
        _base_memory_config = {
            "base_model_precision": "no_change",
            "gradient_checkpointing": True,
        }

        return [
            # Basic tab - RamTorch options
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="basic",
                name="RamTorch - Basic",
                description="Streams first 20 of 40 transformer block weights from CPU RAM.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~30%",
                tradeoff_speed="Increases training time by ~20%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "blocks.0.*,blocks.1.*,blocks.2.*,blocks.3.*,blocks.4.*,blocks.5.*,blocks.6.*,blocks.7.*,blocks.8.*,blocks.9.*,blocks.10.*,blocks.11.*,blocks.12.*,blocks.13.*,blocks.14.*,blocks.15.*,blocks.16.*,blocks.17.*,blocks.18.*,blocks.19.*",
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
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "blocks.*",
                },
            ),
            # Basic tab - Block swap options
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="light",
                name="Block Swap - Light",
                description="Swaps 10 of 40 blocks (~25%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~20%",
                tradeoff_speed="Increases training time by ~15%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 10},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="balanced",
                name="Block Swap - Balanced",
                description="Swaps 20 of 40 blocks (~50%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~45%",
                tradeoff_speed="Increases training time by ~30%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 20},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="aggressive",
                name="Block Swap - Aggressive",
                description="Swaps 30 of 40 blocks (~75%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~65%",
                tradeoff_speed="Increases training time by ~55%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 30},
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

    I2V_FLAVOURS = frozenset(
        {
            "i2v-14b-2.1",
            "i2v-14b-2.1-720p",
            "i2v-14b-2.2-high",
            "i2v-14b-2.2-low",
        }
    )
    I2V_CLIP_CONDITIONED_FLAVOURS = frozenset(
        {
            "i2v-14b-2.1",
            "i2v-14b-2.1-720p",
        }
    )
    FLF2V_FLAVOURS = frozenset(
        {
            "flf2v-14b-2.1",
            "flf2v-14b-2.2-high",
            "flf2v-14b-2.2-low",
        }
    )
    TI2V_FLAVOURS = frozenset(
        {
            "ti2v-5b-2.2",
        }
    )
    EXPAND_TIMESTEP_FLAVOURS = frozenset(
        {
            "ti2v-5b-2.2",
        }
    )
    STRICT_I2V_FLAVOURS = tuple(sorted((I2V_FLAVOURS | FLF2V_FLAVOURS)))

    def get_validation_preview_spec(self):
        flavour = getattr(self.config, "model_flavour", self.DEFAULT_MODEL_FLAVOUR) or ""
        if "5b" in str(flavour).lower():
            return self._TAE_SPEC_22
        return self._TAE_SPEC_21

    @classmethod
    def supports_chunked_feed_forward(cls) -> bool:
        return True

    def enable_chunked_feed_forward(self, *, chunk_size: Optional[int] = None, chunk_dim: Optional[int] = None) -> None:
        transformer = self.unwrap_model(self.model)
        if transformer is None or not hasattr(transformer, "set_chunk_feed_forward"):
            raise RuntimeError("Wan transformer is not available for feed-forward chunking.")

        if chunk_size is None:
            transformer.set_chunk_feed_forward(None, chunk_dim)
            logger.info("Wan feed-forward chunking enabled (auto mode).")
            return

        chunk_value = int(chunk_size)
        if chunk_value <= 0:
            transformer.set_chunk_feed_forward(None, chunk_dim)
            logger.info("Wan feed-forward chunking enabled (auto mode).")
            return

        normalized_dim = chunk_dim if chunk_dim is not None else 0
        transformer.set_chunk_feed_forward(chunk_value, normalized_dim)
        logger.info("Wan feed-forward chunking enabled (chunk_size=%s, chunk_dim=%s).", chunk_value, normalized_dim)

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self._wan_cached_stage_modules: Dict[str, WanTransformer3DModel] = {}
        self._conditioning_image_embedder = None
        self._wan_logged_missing_img_encoder = False
        self._wan_vae_patch_lock = threading.Lock()
        self._wan_warned_missing_i2v_conditioning = False
        if not hasattr(self.config, "wan_force_2_1_time_embedding"):
            self.config.wan_force_2_1_time_embedding = False
        self._validate_xm_support()

    def _wan_xm_batch_major_lists(self, values: dict, batch_size: int) -> dict:
        return {
            key: list(value)
            for key, value in values.items()
            if isinstance(value, list) and key not in self.XM_SEQUENCE_LIST_KEYS and len(value) == batch_size
        }

    def _prepare_xm_noise_candidates(self, prepared_batch: dict) -> dict:
        latents = prepared_batch.get("latents")
        batch_size = latents.shape[0] if torch.is_tensor(latents) and latents.ndim > 0 else None
        batch_major_lists = self._wan_xm_batch_major_lists(prepared_batch, batch_size) if batch_size is not None else {}

        result = super()._prepare_xm_noise_candidates(prepared_batch)

        candidate_count = int(prepared_batch.get("xm_candidate_count", self.xm_config.candidate_count))
        for key, value in batch_major_lists.items():
            prepared_batch[key] = value * candidate_count
        return result

    def requires_conditioning_image_embeds(self) -> bool:
        if not self._is_i2v_like_flavour():
            return False

        if not self._wan_transformers_require_image_conditioning():
            return False

        pipeline = self.pipelines.get(PipelineTypes.IMG2VIDEO)
        if pipeline is not None:
            if getattr(pipeline, "image_encoder", None) is None:
                if not self._wan_logged_missing_img_encoder:
                    logger.info(
                        "Wan flavour %s IMG2VIDEO pipeline missing image encoder; loading conditioning components separately.",
                        getattr(self.config, "model_flavour", "<unknown>"),
                    )
                    self._wan_logged_missing_img_encoder = True
            elif self._wan_logged_missing_img_encoder:
                self._wan_logged_missing_img_encoder = False

        return True

    def _current_flavour(self) -> str:
        flavour = getattr(self.config, "model_flavour", None)
        return str(flavour or "")

    def _flavour_in(self, collection) -> bool:
        return self._current_flavour() in collection

    def requires_conditioning_validation_inputs(self) -> bool:
        return self._flavour_in(self.I2V_FLAVOURS | self.FLF2V_FLAVOURS | self.TI2V_FLAVOURS)

    def requires_validation_i2v_samples(self) -> bool:
        return self._flavour_in(self.I2V_FLAVOURS)

    def prepare_batch_conditions(self, batch: dict, state: dict) -> dict:
        original_pixels = batch.get("conditioning_pixel_values")
        if isinstance(original_pixels, list) and len(original_pixels) > 0:
            batch["_wan_conditioning_pixel_values_list"] = original_pixels
        else:
            batch["_wan_conditioning_pixel_values_list"] = None

        batch = super().prepare_batch_conditions(batch, state)

        pixel_list = batch.pop("_wan_conditioning_pixel_values_list", None)
        if pixel_list:
            batch["conditioning_pixel_values_multi"] = [
                tensor.to(device=self.accelerator.device) if hasattr(tensor, "to") else tensor for tensor in pixel_list
            ]
        else:
            batch["conditioning_pixel_values_multi"] = None
        return batch

    def _is_i2v_like_flavour(self) -> bool:
        return self._flavour_in(self.I2V_FLAVOURS | self.FLF2V_FLAVOURS | self.TI2V_FLAVOURS)

    def _uses_last_frame_conditioning(self) -> bool:
        return self._flavour_in(self.FLF2V_FLAVOURS)

    def _module_requires_image_conditioning(self, module: Optional[torch.nn.Module]) -> bool:
        if module is None:
            return False
        config = getattr(module, "config", None)
        if config is None:
            try:
                unwrapped = accelerator_unwrap_model(self.accelerator, module)
            except Exception:  # pragma: no cover - defensive guard
                unwrapped = module
            config = getattr(unwrapped, "config", None)
        if config is None:
            return False
        image_dim = getattr(config, "image_dim", None)
        return image_dim is not None and image_dim != 0

    def _wan_transformers_require_image_conditioning(self) -> bool:
        if getattr(self.config, "wan_disable_conditioning_image_embeds", False):
            return False

        if getattr(self.config, "wan_force_conditioning_image_embeds", False):
            return True

        model = getattr(self, "model", None)
        if model is not None and self._module_requires_image_conditioning(model):
            return True

        for cached in self._wan_cached_stage_modules.values():
            if self._module_requires_image_conditioning(cached):
                return True

        pipeline = self.pipelines.get(PipelineTypes.IMG2VIDEO)
        if pipeline is not None:
            if self._module_requires_image_conditioning(getattr(pipeline, "transformer", None)):
                return True
            if self._module_requires_image_conditioning(getattr(pipeline, "transformer_2", None)):
                return True

        flavour = self._current_flavour()
        return flavour in self.I2V_CLIP_CONDITIONED_FLAVOURS

    def _extract_conditioning_frames(self, prepared_batch):
        multi = prepared_batch.get("conditioning_pixel_values_multi")
        first_frame = None
        last_frame = None
        if multi:
            first_frame = multi[0]
            if self._uses_last_frame_conditioning() and len(multi) > 1:
                last_frame = multi[-1]
        else:
            candidate = prepared_batch.get("conditioning_pixel_values")
            if torch.is_tensor(candidate):
                first_frame = candidate
        return first_frame, last_frame

    def _mask_to_force_keep(self, mask: torch.Tensor) -> Optional[torch.Tensor]:
        transformer = self.unwrap_model(self.model) if getattr(self, "model", None) is not None else None
        if transformer is None or not hasattr(transformer, "config"):
            return None
        patch_size = getattr(transformer.config, "patch_size", (1, 2, 2))
        t_step = max(int(patch_size[0]), 1)
        h_step = max(int(patch_size[1]), 1)
        w_step = max(int(patch_size[2]), 1)
        mask_tokens = mask[:, :, ::t_step, ::h_step, ::w_step]
        mask_tokens = mask_tokens.squeeze(1)
        force_keep = mask_tokens < 0.5
        return force_keep.flatten(1)

    def _wan_prepare_vae_encode_inputs(self, vae, samples: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if not torch.is_tensor(samples) or samples.ndim != 5:
            return samples, False

        vae_config = getattr(vae, "config", None)
        if vae_config is None:
            return samples, False

        patch_size = getattr(vae_config, "patch_size", None)
        if not isinstance(patch_size, int) or patch_size <= 1:
            return samples, False

        in_channels = getattr(vae_config, "in_channels", None)
        if not isinstance(in_channels, int):
            return samples, False

        batch, channels, frames, height, width = samples.shape
        if channels == in_channels:
            return samples, False

        expected_channels = channels * (patch_size**2)
        if expected_channels != in_channels:
            return samples, False

        if height % patch_size != 0 or width % patch_size != 0:
            logger.warning(
                "Unable to patchify VAE inputs: shape (%s, %s) not divisible by patch size %s.",
                height,
                width,
                patch_size,
            )
            return samples, False

        reshaped = samples.contiguous().view(
            batch,
            channels,
            frames,
            height // patch_size,
            patch_size,
            width // patch_size,
            patch_size,
        )
        patched = reshaped.permute(0, 1, 4, 6, 2, 3, 5).contiguous()
        patched = patched.view(batch, expected_channels, frames, height // patch_size, width // patch_size)
        return patched, True

    @torch.no_grad()
    def _wan_encode_without_internal_patchify(self, vae, samples: torch.Tensor, original_patch_size):
        config = getattr(vae, "config", None)
        if config is None or original_patch_size is None:
            return vae.encode(samples)
        try:
            config.patch_size = None
            return vae.encode(samples)
        finally:
            config.patch_size = original_patch_size

    @torch.no_grad()
    def encode_with_vae(self, vae, samples):
        patched_samples, disable_internal_patch = self._wan_prepare_vae_encode_inputs(vae, samples)
        if disable_internal_patch:
            original_patch_size = getattr(getattr(vae, "config", None), "patch_size", None)
            lock = getattr(self, "_wan_vae_patch_lock", None)
            if lock is not None:
                with lock:
                    return self._wan_encode_without_internal_patchify(vae, patched_samples, original_patch_size)
            return self._wan_encode_without_internal_patchify(vae, patched_samples, original_patch_size)
        return super().encode_with_vae(vae, patched_samples)

    @torch.no_grad()
    def _apply_i2v_conditioning_to_kwargs(self, prepared_batch, transformer_kwargs):
        is_i2v_batch = bool(prepared_batch.get("is_i2v_data", False))
        if not (self._is_i2v_like_flavour() or is_i2v_batch):
            return
        first_frame, last_frame = self._extract_conditioning_frames(prepared_batch)
        expand_timesteps = self._wan_expand_timesteps
        latent_tensor = transformer_kwargs.get("hidden_states")
        if latent_tensor is None:
            return

        if first_frame is None:
            if expand_timesteps and not is_i2v_batch:
                return
            clean_latents = prepared_batch.get("latents")
            if not torch.is_tensor(clean_latents):
                if is_i2v_batch and not self._wan_warned_missing_i2v_conditioning and should_log():
                    logger.warning(
                        "Wan I2V conditioning data was requested but no conditioning frames were provided. "
                        "Ensure your dataset supplies conditioning images when training I2V flavours."
                    )
                    self._wan_warned_missing_i2v_conditioning = True
                return
            if not expand_timesteps:
                transformer_kwargs["hidden_states"] = add_first_frame_latent_conditioning(
                    latent_tensor, clean_latents, vae_scale_factor_temporal=self._vae_scale_factor_temporal
                )
                return

            conditioned_latent = latent_tensor.clone()
            conditioned_latent[:, :, :1] = clean_latents[:, :, :1].to(latent_tensor)
            mask = torch.ones_like(latent_tensor[:, :1], dtype=torch.bool)
            mask[:, :, :1] = False
        else:
            self._wan_warned_missing_i2v_conditioning = False
            vae = self.get_vae()
            if vae is None:
                return
            latent_device = latent_tensor.device
            vae_param = next(vae.parameters(), None)
            if vae_param is not None and vae_param.device != latent_device:
                vae.to(latent_device)

            first_frame = first_frame.to(device=latent_device, dtype=vae.dtype).detach()
            if last_frame is not None:
                last_frame = last_frame.to(device=latent_device, dtype=vae.dtype).detach()

            if not expand_timesteps:
                transformer_kwargs["hidden_states"] = add_first_frame_conditioning(latent_tensor, first_frame, vae)
                return

            conditioned_latent, mask = add_first_frame_conditioning_v22(
                latent_tensor, first_frame, vae, last_frame=last_frame
            )

        transformer_kwargs["hidden_states"] = conditioned_latent
        force_keep = self._mask_to_force_keep(mask)
        if force_keep is not None:
            timesteps = transformer_kwargs["timestep"]
            if timesteps.ndim == 1:
                timesteps = timesteps[:, None]
            transformer_kwargs["timestep"] = timesteps.masked_fill(force_keep.to(timesteps.device), 0)
            timestep_sign = transformer_kwargs.get("timestep_sign")
            if timestep_sign is not None and timestep_sign.ndim == 1:
                transformer_kwargs["timestep_sign"] = timestep_sign[:, None].expand_as(force_keep).contiguous()
            existing = transformer_kwargs.get("force_keep_mask")
            transformer_kwargs["force_keep_mask"] = force_keep if existing is None else (existing | force_keep)

    def _get_conditioning_image_embedder(self):
        pipeline = self.pipelines.get(PipelineTypes.IMG2VIDEO)
        if pipeline is None:
            try:
                pipeline = self.get_pipeline(PipelineTypes.IMG2VIDEO)
            except Exception:
                pipeline = None

        if pipeline is None:
            return None

        image_encoder = getattr(pipeline, "image_encoder", None)
        image_processor = getattr(pipeline, "image_processor", None)
        if image_encoder is None or image_processor is None:
            return None

        device = getattr(self.accelerator, "device", torch.device("cpu"))
        weight_dtype = getattr(self.config, "weight_dtype", None)
        return PipelineConditioningImageEmbedder(
            pipeline=pipeline,
            image_encoder=image_encoder,
            image_processor=image_processor,
            device=device,
            weight_dtype=weight_dtype,
        )

    def setup_model_flavour(self):
        super().setup_model_flavour()
        flavour = getattr(self.config, "model_flavour", None) or ""
        self._wan_expand_timesteps = flavour in self.EXPAND_TIMESTEP_FLAVOURS
        setattr(self.config, "wan_expand_timesteps", self._wan_expand_timesteps)
        stage_info = self._wan_stage_info()
        if stage_info is None:
            return

        stage_model_path = stage_info.get("stage_model_path")
        if getattr(self.config, "pretrained_transformer_model_name_or_path", None) is None:
            self.config.pretrained_transformer_model_name_or_path = (
                stage_model_path if stage_model_path is not None else self.config.pretrained_model_name_or_path
            )
        self.config.pretrained_transformer_subfolder = stage_info["stage_subfolder"]

        self.config.wan_trained_stage = stage_info["trained_stage"]
        self.config.wan_stage_main_subfolder = stage_info["stage_subfolder"]
        self.config.wan_stage_other_subfolder = stage_info["other_stage_subfolder"]
        self.config.wan_boundary_ratio = stage_info["boundary_ratio"]

        self.config.flow_schedule_shift = stage_info["flow_shift"]
        if getattr(self.config, "distillation_method", None) != "anyflow2":
            self.config.validation_num_inference_steps = stage_info["sample_steps"]
            self.config.validation_guidance = stage_info["guidance"][stage_info["trained_stage"]]

        if not hasattr(self.config, "wan_validation_load_other_stage"):
            self.config.wan_validation_load_other_stage = False

    def _wan_stage_info(self) -> Optional[Dict[str, object]]:
        flavour = getattr(self.config, "model_flavour", None)
        return self.WAN_STAGE_OVERRIDES.get(flavour)

    def _apply_time_embedding_override(self, transformer: Optional[WanTransformer3DModel]) -> None:
        if transformer is None:
            return
        target = self.unwrap_model(transformer)
        setter = getattr(target, "set_time_embedding_v2_1", None)
        if callable(setter):
            setter(bool(getattr(self.config, "wan_force_2_1_time_embedding", False)))

    def _patch_condition_embedder(self, transformer: Optional[WanTransformer3DModel]) -> None:
        if transformer is None:
            return
        target = self.unwrap_model(transformer)
        embedder = getattr(target, "condition_embedder", None)
        if embedder is None:
            return
        if getattr(embedder, "_simpletuner_time_text_patch", False):
            return
        embedder.forward = partial(time_text_monkeypatch, embedder)
        embedder._simpletuner_time_text_patch = True

    def post_model_load_setup(self):
        super().post_model_load_setup()
        self._apply_time_embedding_override(getattr(self, "model", None))
        self._patch_condition_embedder(getattr(self, "model", None))

    def post_vae_load_setup(self):
        super().post_vae_load_setup()
        self._vae_scale_factor_temporal = _vae_temporal_scale_factor(self.vae)

    def _should_load_other_stage(self) -> bool:
        stage_info = self._wan_stage_info()
        if stage_info is None:
            return False
        return bool(getattr(self.config, "wan_validation_load_other_stage", False))

    def supports_multistage_validation(self) -> bool:
        return self._should_load_other_stage()

    def validation_adapter_stage_aliases(self) -> Dict[str, set[str]]:
        return {
            "high": {"high"},
            "low": {"low"},
        }

    def validation_adapter_load_kwargs(self, target_stage: str) -> Dict[str, object]:
        if target_stage == "low":
            return {"load_into_transformer_2": True}
        return {"load_into_transformer_2": False}

    def validation_adapter_component(self, target_stage: str) -> Optional[str]:
        if target_stage == "low":
            return "transformer_2"
        if target_stage == "high":
            return "transformer"
        return None

    def run_multistage_validation(
        self,
        pipeline_kwargs: Dict[str, Any],
        pipeline_call: ValidationPipelineCall,
    ) -> Any:
        return pipeline_call(self.pipeline, pipeline_kwargs, target_stage=("high", "low"))

    def _get_or_load_wan_stage_module(
        self,
        subfolder: Optional[str],
        model_path: Optional[str] = None,
    ) -> WanTransformer3DModel:
        model_path = model_path or self.config.pretrained_model_name_or_path
        cache_key = f"{model_path}:{subfolder}"
        if cache_key in self._wan_cached_stage_modules:
            return self._wan_cached_stage_modules[cache_key]

        if isinstance(model_path, str) and model_path.lower().endswith(".safetensors"):
            logger.info("Loading Wan stage weights for validation from single-file checkpoint '%s'.", model_path)
            stage = self.MODEL_CLASS.from_single_file(
                model_path,
                torch_dtype=self.config.weight_dtype,
                use_safetensors=True,
            )
        else:
            logger.info("Loading Wan stage weights for validation from subfolder '%s'.", subfolder)
            stage = self.MODEL_CLASS.from_pretrained(
                model_path,
                subfolder=subfolder,
                torch_dtype=self.config.weight_dtype,
                use_safetensors=True,
            )
        stage.requires_grad_(False)
        stage.to(self.accelerator.device, dtype=self.config.weight_dtype)
        stage.eval()
        self._apply_time_embedding_override(stage)
        self._patch_condition_embedder(stage)
        self._wan_cached_stage_modules[cache_key] = stage
        return stage

    def unload_model(self):
        super().unload_model()
        self._wan_cached_stage_modules.clear()

    def unload_validation_models(self) -> None:
        super().unload_validation_models()
        self._wan_cached_stage_modules.clear()

    def set_prepared_model(self, model, base_model: bool = False):
        super().set_prepared_model(model, base_model)
        if not base_model:
            self._apply_time_embedding_override(self.model)
            self._patch_condition_embedder(self.model)

    def get_pipeline(self, pipeline_type: str = PipelineTypes.TEXT2IMG, load_base_model: bool = True):
        pipeline = super().get_pipeline(pipeline_type, load_base_model)
        if hasattr(pipeline, "config"):
            pipeline.config.expand_timesteps = bool(self._wan_expand_timesteps)
        stage_info = self._wan_stage_info()
        if stage_info is not None:
            load_other = not load_base_model and self._should_load_other_stage()
            trained_stage = stage_info["trained_stage"]
            other_subfolder = stage_info["other_stage_subfolder"]
            other_model_path = stage_info.get("other_stage_model_path")

            if trained_stage == "low":
                if load_other:
                    pipeline.transformer_2 = pipeline.transformer
                    pipeline.transformer = self._get_or_load_wan_stage_module(other_subfolder, other_model_path)
                else:
                    pipeline.transformer_2 = None
            else:
                if load_other:
                    pipeline.transformer_2 = self._get_or_load_wan_stage_module(other_subfolder, other_model_path)
                else:
                    pipeline.transformer_2 = None

            if load_other:
                pipeline.config.boundary_ratio = stage_info["boundary_ratio"]
            else:
                pipeline.config.boundary_ratio = None

        transformer_primary = getattr(pipeline, "transformer", None)
        self._apply_time_embedding_override(transformer_primary)
        self._patch_condition_embedder(transformer_primary)
        if getattr(pipeline, "transformer_2", None) is not None:
            self._apply_time_embedding_override(pipeline.transformer_2)
            self._patch_condition_embedder(pipeline.transformer_2)

        if hasattr(pipeline, "config"):
            pipeline.config.expand_timesteps = bool(self._wan_expand_timesteps)

        return pipeline

    class _ConditioningImageEmbedder:
        def __init__(self, image_encoder: CLIPVisionModel, image_processor: CLIPImageProcessor, device, dtype):
            self.image_encoder = image_encoder
            self.image_processor = image_processor
            self.device = device
            self.dtype = dtype
            self.image_encoder.eval()
            self.image_encoder.to(device=self.device, dtype=self.dtype)
            for param in self.image_encoder.parameters():
                param.requires_grad_(False)

        @torch.no_grad()
        def encode(self, images):
            processed = self.image_processor(images=images, return_tensors="pt")
            pixel_values = processed["pixel_values"].to(device=self.device, dtype=self.dtype)
            outputs = self.image_encoder(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.hidden_states[-2]
            return [hidden[i] for i in range(hidden.shape[0])]

    def _load_conditioning_clip_components(self, pipeline):
        image_encoder = getattr(pipeline, "image_encoder", None)
        image_processor = getattr(pipeline, "image_processor", None)

        if image_encoder is not None and image_processor is not None:
            return image_encoder, image_processor

        repo_id = getattr(self.config, "image_encoder_pretrained_model_name_or_path", None)
        processor_repo_id = getattr(self.config, "image_processor_pretrained_model_name_or_path", None)

        if repo_id is None:
            repo_id = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
            if processor_repo_id is None:
                processor_repo_id = repo_id
        if processor_repo_id is None:
            processor_repo_id = repo_id

        def build_candidates(user_value, defaults):
            candidates = []
            if isinstance(user_value, (list, tuple, set)):
                candidates.extend([v for v in user_value if v])
            elif user_value:
                candidates.append(user_value)
            candidates.extend(defaults)
            seen = set()
            ordered = []
            for entry in candidates:
                if entry in seen:
                    continue
                seen.add(entry)
                ordered.append(entry)
            return ordered

        encoder_subfolders = build_candidates(
            getattr(self.config, "image_encoder_subfolder", None),
            ["image_encoder", "vision_encoder", None],
        )
        processor_subfolders = build_candidates(
            getattr(self.config, "image_processor_subfolder", None),
            ["image_processor", "feature_extractor", None],
        )

        encoder_errors = []
        for subfolder in encoder_subfolders:
            try:
                kwargs = {"use_safetensors": True}
                if subfolder is not None:
                    kwargs["subfolder"] = subfolder
                image_encoder = CLIPVisionModel.from_pretrained(repo_id, **kwargs)
                break
            except Exception as exc:  # pragma: no cover - defensive
                encoder_errors.append(f"{repo_id}/{subfolder or '.'}: {exc}")

        if image_encoder is None:
            raise ValueError(
                "Unable to load a CLIP vision encoder for conditioning image embeddings. "
                "Set `image_encoder_pretrained_model_name_or_path` (and optionally `image_encoder_subfolder`) to a "
                "compatible repository. Attempts failed with: " + "; ".join(encoder_errors)
            )

        processor_errors = []
        for subfolder in processor_subfolders:
            try:
                kwargs = {}
                if subfolder is not None:
                    kwargs["subfolder"] = subfolder
                image_processor = CLIPImageProcessor.from_pretrained(processor_repo_id, **kwargs)
                break
            except Exception as exc:  # pragma: no cover - defensive
                processor_errors.append(f"{processor_repo_id}/{subfolder or '.'}: {exc}")

        if image_processor is None:
            raise ValueError(
                "Unable to load a CLIP image processor for conditioning image embeddings. "
                "Set `image_processor_pretrained_model_name_or_path` (and optionally `image_processor_subfolder`). "
                "Attempts failed with: " + "; ".join(processor_errors)
            )

        if pipeline is not None:
            pipeline.image_encoder = image_encoder
            pipeline.image_processor = image_processor

        return image_encoder, image_processor

    def get_conditioning_image_embedder(self):
        if self._conditioning_image_embedder is not None:
            return self._conditioning_image_embedder

        pipeline = self.get_pipeline(PipelineTypes.IMG2VIDEO)
        image_encoder, image_processor = self._load_conditioning_clip_components(pipeline)

        device = getattr(self.accelerator, "device", torch.device("cpu"))
        dtype = getattr(self.config, "weight_dtype", torch.float32)
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, torch.float32)

        self._conditioning_image_embedder = self._ConditioningImageEmbedder(
            image_encoder=image_encoder,
            image_processor=image_processor,
            device=device,
            dtype=dtype,
        )
        return self._conditioning_image_embedder

    def tread_init(self):
        """
        Initialize the TREAD model training method for Wan.
        """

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

        logger.info("TREAD training is enabled for Wan")

    def update_pipeline_call_kwargs(self, pipeline_kwargs):
        """
        When we're running the pipeline, we'll update the kwargs specifically for this model here.
        """
        # Wan video should max out around 81 frames for efficiency.
        pipeline_kwargs["num_frames"] = min(81, self.config.validation_num_video_frames or 81)
        pipeline_kwargs["output_type"] = "pil"

        input_image = pipeline_kwargs.get("image")
        if isinstance(input_image, list):
            if len(input_image) > 0:
                pipeline_kwargs["image"] = input_image[0]
            if self._uses_last_frame_conditioning() and len(input_image) > 1:
                pipeline_kwargs["last_image"] = input_image[-1]
        elif self._uses_last_frame_conditioning() and input_image is not None and "last_image" not in pipeline_kwargs:
            pipeline_kwargs["last_image"] = input_image

        stage_info = self._wan_stage_info()
        if stage_info is not None and getattr(self.config, "distillation_method", None) == "anyflow2":
            if self._should_load_other_stage():
                trained = stage_info["trained_stage"]
                guidance = {**stage_info["guidance"], trained: pipeline_kwargs.get("guidance_scale", 1.0)}
                pipeline_kwargs.update(guidance_scale=guidance["high"], guidance_scale_2=guidance["low"])
            else:
                pipeline_kwargs.pop("guidance_scale_2", None)
        elif stage_info is not None:
            trained_stage = stage_info["trained_stage"]
            pipeline_kwargs["num_inference_steps"] = stage_info["sample_steps"]
            pipeline_kwargs["guidance_scale"] = stage_info["guidance"][trained_stage]
            if self._should_load_other_stage():
                other_stage = "low" if trained_stage == "high" else "high"
                pipeline_kwargs["guidance_scale_2"] = stage_info["guidance"][other_stage]
            else:
                pipeline_kwargs.pop("guidance_scale_2", None)
        else:
            pipeline_kwargs.pop("guidance_scale_2", None)

        return pipeline_kwargs

    def _format_text_embedding(self, text_embedding: torch.Tensor):
        """
        Models can optionally format the stored text embedding, eg. in a dict, or
        filter certain outputs from appearing in the file cache.

        self.config:
            text_embedding (torch.Tensor): The embed to adjust.

        Returns:
            torch.Tensor: The adjusted embed. By default, this method does nothing.
        """
        prompt_embeds, masks = text_embedding

        return {
            "prompt_embeds": prompt_embeds,
            "attention_masks": masks,
        }

    def convert_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        # Only unsqueeze if it's missing the batch dimension
        prompt_embeds = text_embedding["prompt_embeds"]

        # Add batch dimension if missing
        if prompt_embeds.dim() == 2:  # Shape: [seq, dim]
            prompt_embeds = prompt_embeds.unsqueeze(0)  # Shape: [1, seq, dim]

        return {
            "prompt_embeds": prompt_embeds,
            # "attention_mask": (
            #     text_embedding["attention_masks"].unsqueeze(0)
            #     if self.config.flux_attention_masked_training
            #     else None
            # ),
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        # Only unsqueeze if it's missing the batch dimension
        prompt_embeds = text_embedding["prompt_embeds"]

        # Add batch dimension if missing
        if prompt_embeds.dim() == 2:  # Shape: [seq, dim]
            prompt_embeds = prompt_embeds.unsqueeze(0)  # Shape: [1, seq, dim]

        return {
            "negative_prompt_embeds": prompt_embeds,
            # "negative_mask": (
            #     text_embedding["attention_masks"].unsqueeze(0)
            #     if self.config.flux_attention_masked_training
            #     else None
            # ),
        }

    def _encode_prompts(self, prompts: list, is_negative_prompt: bool = False):
        """
        Encode a prompt.

        Args:
            prompts: The list of prompts to encode.

        Returns:
            Text encoder output (raw)
        """
        pipeline = self.pipelines.get(PipelineTypes.TEXT2IMG)
        if pipeline is None:
            pipeline = self.get_pipeline(PipelineTypes.TEXT2IMG, load_base_model=False)
        prompt_embeds, masks = pipeline.encode_prompt(
            prompt=prompts,
            device=self.accelerator.device,
        )
        if self.config.t5_padding == "zero":
            # we can zero the padding tokens if we're just going to mask them later anyway.
            prompt_embeds = prompt_embeds * masks.to(device=prompt_embeds.device).unsqueeze(-1).expand(prompt_embeds.shape)

        return prompt_embeds, masks

    def model_predict(self, prepared_batch):
        """
        Modify the existing model_predict to support TREAD with masked training.
        """
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch)

        hidden_states_buffer = self._new_hidden_state_buffer()
        crepa = getattr(self, "crepa_regularizer", None)
        capture_block_index = prepared_batch.get(
            "crepa_capture_block_index",
            crepa.block_index if crepa is not None else None,
        )
        wan_transformer_kwargs = {
            "hidden_states": prepared_batch["noisy_latents"].to(self.config.weight_dtype),
            "encoder_hidden_states": prepared_batch["encoder_hidden_states"].to(self.config.weight_dtype),
            "timestep": prepared_batch["timesteps"],
            "timestep_sign": (
                prepared_batch.get("twinflow_time_sign") if getattr(self.config, "twinflow_enabled", False) else None
            ),
            "return_dict": False,
        }
        wan_transformer_kwargs = self.update_model_predict_kwargs(prepared_batch, wan_transformer_kwargs)

        if "anyflow2_intervals" in prepared_batch:
            wan_transformer_kwargs["anyflow2_intervals"] = prepared_batch["anyflow2_intervals"]
        if "skip_layers" in prepared_batch:
            wan_transformer_kwargs["skip_layers"] = prepared_batch["skip_layers"]
        capture_hidden = bool(crepa and crepa.wants_hidden_states() and capture_block_index is not None)
        if capture_hidden:
            wan_transformer_kwargs["output_hidden_states"] = True
            wan_transformer_kwargs["hidden_state_layer"] = capture_block_index
        if hidden_states_buffer is not None:
            wan_transformer_kwargs["hidden_states_buffer"] = hidden_states_buffer

        if prepared_batch.get("conditioning_image_embeds") is not None:
            wan_transformer_kwargs["encoder_hidden_states_image"] = prepared_batch["conditioning_image_embeds"].to(
                self.config.weight_dtype
            )

        grounding_kwargs = self._build_grounding_position_net_kwargs(prepared_batch.get("grounding_batch"))
        if grounding_kwargs is not None:
            wan_transformer_kwargs["grounding_kwargs"] = grounding_kwargs

        self._apply_i2v_conditioning_to_kwargs(prepared_batch, wan_transformer_kwargs)
        self._apply_flowmap_r_timestep_kwargs(wan_transformer_kwargs, prepared_batch)

        # For masking with TREAD, avoid dropping any tokens that are in the mask
        if (
            getattr(self.config, "tread_config", None) is not None
            and self.config.tread_config is not None
            and "conditioning_pixel_values" in prepared_batch
            and prepared_batch["conditioning_pixel_values"] is not None
            and prepared_batch.get("loss_mask_type") in ("mask", "segmentation")
        ):
            with torch.no_grad():
                # For video: B, C, T, H, W
                b, c, t, h, w = prepared_batch["latents"].shape
                # Wan uses patch_size (1, 2, 2), so token dimensions are:
                t_tokens = t // 1  # temporal patches
                h_tokens = h // 2  # height patches
                w_tokens = w // 2  # width patches

                mask_vid = prepared_batch["conditioning_pixel_values"]  # (B,C,T,H,W) for video
                # fuse channels → single channel, map to [0,1]
                mask_vid = (mask_vid.mean(1, keepdim=True) + 1) / 2
                # downsample to match token dimensions
                mask_tok = F.interpolate(
                    mask_vid,
                    size=(t_tokens, h_tokens, w_tokens),
                    mode="trilinear",
                    align_corners=False,
                )  # (B,1,t_tok,h_tok,w_tok)
                # Flatten in the same order as patch_embedding
                # After conv3d: (B, D, T', H', W')
                # After flatten(2): (B, D, T'*H'*W') with order T->H->W
                # After transpose(1,2): (B, T'*H'*W', D)
                # So we flatten the mask with the same T->H->W order
                force_keep = mask_tok.squeeze(1).flatten(1) > 0.5  # (B, S_vid)
                existing_force_keep = wan_transformer_kwargs.get("force_keep_mask")
                wan_transformer_kwargs["force_keep_mask"] = (
                    force_keep if existing_force_keep is None else (existing_force_keep | force_keep)
                )

        model_output = self.model(**wan_transformer_kwargs)
        if capture_hidden:
            if isinstance(model_output, tuple) and len(model_output) >= 2:
                model_pred, crepa_hidden = model_output[0], model_output[1]
            else:
                model_pred = model_output[0] if isinstance(model_output, tuple) else model_output
                crepa_hidden = None
            if crepa_hidden is None and not getattr(crepa, "use_backbone_features", False):
                raise ValueError(
                    f"CREPA requested hidden states from layer {capture_block_index} "
                    "but none were returned. Check that crepa_block_index is within the model's block count."
                )
        else:
            model_pred = model_output[0] if isinstance(model_output, tuple) else model_output
            crepa_hidden = None

        result = {
            "model_prediction": model_pred,
            "crepa_hidden_states": crepa_hidden,
            "hidden_states_buffer": hidden_states_buffer,
        }
        if prepared_batch.get("xm_candidate_count"):
            result["xm_candidate_count"] = prepared_batch["xm_candidate_count"]
        return result

    def update_model_predict_kwargs(self, prepared_batch: dict, transformer_kwargs: dict) -> dict:
        return transformer_kwargs

    def check_user_config(self):
        """
        Checks self.config values against important issues.
        """
        stage_info = self._wan_stage_info()
        if stage_info is not None:
            trained_stage = stage_info["trained_stage"]
            if getattr(self.config, "distillation_method", None) != "anyflow2":
                self.config.validation_guidance = stage_info["guidance"][trained_stage]
            if hasattr(self.config, "validation_guidance_skip_layers"):
                self.config.validation_guidance_skip_layers = None
            if hasattr(self.config, "validation_guidance_skip_layers_start"):
                self.config.validation_guidance_skip_layers_start = None
            if hasattr(self.config, "validation_guidance_skip_layers_stop"):
                self.config.validation_guidance_skip_layers_stop = None
            if hasattr(self.config, "validation_guidance_skip_scale"):
                self.config.validation_guidance_skip_scale = None

        if self.config.base_model_precision == "fp8-quanto":
            raise ValueError(
                f"{self.NAME} does not support fp8-quanto. Please use fp8-torchao or int8 precision level instead."
            )
        required_aspect_bucket_alignment = 64 if "5b" in str(self.config.model_flavour).lower() else 32
        if self.config.aspect_bucket_alignment != required_aspect_bucket_alignment:
            logger.warning(
                f"{self.NAME} requires an alignment value of {required_aspect_bucket_alignment}px. "
                "Overriding the value of --aspect_bucket_alignment."
            )
            self.config.aspect_bucket_alignment = required_aspect_bucket_alignment

        if self.config.prediction_type is not None:
            logger.warning(f"{self.NAME} does not support prediction type {self.config.prediction_type}.")

        if self.config.tokenizer_max_length is not None:
            logger.warning(f"-!- {self.NAME} supports a max length of 512 tokens, --tokenizer_max_length is ignored -!-")
        self.config.tokenizer_max_length = 512
        if stage_info is None and self.config.validation_num_inference_steps > 50:
            logger.warning(
                f"{self.NAME} {self.config.model_flavour} may be wasting compute with more than 50 steps. Consider reducing the value to save time."
            )
        if stage_info is None and self.config.validation_num_inference_steps < 40:
            logger.warning(
                f"{self.NAME} {self.config.model_flavour} expects around 40 or more inference steps. Consider increasing --validation_num_inference_steps to 40."
            )
        if not self.config.validation_disable_unconditional:
            logger.info("Disabling unconditional validation to save on time.")
            self.config.validation_disable_unconditional = True

        if self.config.framerate is None:
            self.config.framerate = 15

        self.config.vae_enable_tiling = True
        self.config.vae_enable_slicing = True

    def pretrained_load_args(self, pretrained_load_args: dict) -> dict:
        args = super().pretrained_load_args(pretrained_load_args)
        return apply_musubi_pretrained_defaults(self.config, args)

    def custom_model_card_schedule_info(self):
        output_args = []
        if self.config.flow_schedule_auto_shift:
            output_args.append("flow_schedule_auto_shift")
        if self.config.flow_schedule_shift is not None:
            output_args.append(f"shift={self.config.flow_schedule_shift}")
        if self.config.flow_use_beta_schedule:
            output_args.append(f"flow_beta_schedule_alpha={self.config.flow_beta_schedule_alpha}")
            output_args.append(f"flow_beta_schedule_beta={self.config.flow_beta_schedule_beta}")
        if self.config.t5_padding != "unmodified":
            output_args.append(f"t5_padding={self.config.t5_padding}")
        output_str = f" (extra parameters={output_args})" if output_args else " (no special parameters set)"

        return output_str

    def get_transforms(self, dataset_type: str = "image"):
        return transforms.Compose(
            [
                VideoToTensor() if dataset_type == "video" else transforms.ToTensor(),
                # Normalize [0,1] input to [-1,1] range using (input - 0.5) / 0.5
                transforms.Normalize([0.5], [0.5]),
            ]
        )


from simpletuner.helpers.models.registry import ModelRegistry

ModelRegistry.register("wan", Wan)


# Monkeypatch to fix the device meta issue when the text encoder is moved to meta
def _patch_wan_pipeline_execution_device():
    """
    Monkeypatch the WanPipeline to fix the _execution_device property when text encoder is on meta device.
    This prevents a "device meta is invalid" error after model CPU offload moves the text encoder to meta.
    """
    from diffusers import WanPipeline

    # Store the original property
    original_execution_device = WanPipeline._execution_device

    def _fixed_execution_device(self):
        """
        Fixed _execution_device property that returns the transformer device instead of meta.
        This fixes the issue when text encoder is moved to meta but transformer is on GPU.
        Uses .device property (not raw parameter device) so ramtorch-aware patches apply.
        """
        # If we have a transformer and it's not on meta, use its device
        if hasattr(self, "transformer") and self.transformer is not None:
            transformer_device = self.transformer.device
            if transformer_device.type != "meta":
                return transformer_device

        # Fall back to the original implementation
        return original_execution_device.fget(self)

    # Apply the monkeypatch
    WanPipeline._execution_device = property(_fixed_execution_device)


# Apply the monkeypatch when the module is imported
_patch_wan_pipeline_execution_device()
