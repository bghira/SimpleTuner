import json
import logging
import os
import random
import threading
from dataclasses import fields, is_dataclass, replace
from typing import Any, Dict, Optional, Sequence

import safetensors.torch
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from safetensors import safe_open
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, GemmaTokenizerFast, PreTrainedTokenizerFast

from simpletuner.helpers.data_backend.dataset_types import selected_dataset_ids
from simpletuner.helpers.models.common import (
    ModelTypes,
    PipelineTypes,
    PredictionTypes,
    ValidationPipelineCall,
    VideoModelFoundation,
)
from simpletuner.helpers.models.ltxvideo2 import (
    pack_ltx2_audio_latents,
    pack_ltx2_latents,
    unpack_ltx2_audio_latents,
    unpack_ltx2_latents,
)
from simpletuner.helpers.models.ltxvideo2.audio_autoencoder import AutoencoderKLLTX2Audio
from simpletuner.helpers.models.ltxvideo2.autoencoder import AutoencoderKLLTX2Video
from simpletuner.helpers.models.ltxvideo2.checkpoint_loader import (
    _get_ltx2_video_vae_config,
    convert_ltx2_audio_vae,
    convert_ltx2_connectors,
    convert_ltx2_transformer,
    convert_ltx2_video_vae,
    convert_ltx2_vocoder,
    is_ltx2_diffusion_video_vae_state_dict,
    load_ltx2_metadata_config,
    load_ltx2_state_dict_from_checkpoint,
)
from simpletuner.helpers.models.ltxvideo2.connectors import LTX2TextConnectors
from simpletuner.helpers.models.ltxvideo2.na_diffusion_decoder import AutoencoderKLLTX2VideoDiffusionDecoder
from simpletuner.helpers.models.ltxvideo2.pipeline_ltx2 import LTX2Pipeline
from simpletuner.helpers.models.ltxvideo2.pipeline_ltx2_image2video import LTX2ImageToVideoPipeline
from simpletuner.helpers.models.ltxvideo2.transformer import LTX2VideoTransformer3DModel
from simpletuner.helpers.models.ltxvideo2.upsampler import (
    load_ltx2_latent_upsampler,
    resolve_ltx2_upsampler_path,
    upsample_ltx2_video_latents,
)
from simpletuner.helpers.models.ltxvideo2.vocoder import LTX2Vocoder, LTX2VocoderWithBWE
from simpletuner.helpers.musubi_block_swap import apply_musubi_pretrained_defaults
from simpletuner.helpers.scheduled_sampling.reflexflow import apply_reflexflow
from simpletuner.helpers.training.flow_match import fix_flow_match_euler_schedule_bounds
from simpletuner.helpers.training.multi_process import _get_rank, should_log
from simpletuner.helpers.training.state_tracker import StateTracker

logger = logging.getLogger(__name__)
if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")

LTX2_COMBINED_FILENAME = "ltx-2-19b-dev.safetensors"
LTX2_FLAVOUR_FILENAMES = {
    "dev": "ltx-2-19b-dev.safetensors",
    "dev-fp4": "ltx-2-19b-dev-fp4.safetensors",
    "dev-fp8": "ltx-2-19b-dev-fp8.safetensors",
    "2.0": "ltx-2-19b-dev.safetensors",
    "2": "ltx-2-19b-dev.safetensors",
    "2.3-dev": "ltx-2.3-22b-dev.safetensors",
    "2.3-distilled": "ltx-2.3-22b-distilled.safetensors",
}
LTX25_SPLIT_FILENAMES = {
    "transformer_dev": "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
    "transformer_distilled": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
}
LTX2_TRANSFORMER_PREFIX = "model.diffusion_model."
LTX2_VIDEO_VAE_PREFIX = "vae."
LTX2_AUDIO_VAE_PREFIX = "audio_vae."
LTX2_VOCODER_PREFIX = "vocoder."
LTX25_TRANSFORMER_CONNECTOR_PREFIXES = (
    "audio_embeddings_connector.",
    "video_embeddings_connector.",
)
LTX25_TEXT_PROJECTION_PREFIX = "text_embedding_projection."


def _align_ltx2_connector_attention_mask(attention_mask: torch.Tensor, sequence_length: int) -> torch.Tensor:
    mask_length = attention_mask.shape[-1]
    if mask_length == sequence_length:
        return attention_mask
    if mask_length < sequence_length:
        raise ValueError(
            f"LTX-2 connector attention mask length {mask_length} is shorter than connector sequence length "
            f"{sequence_length}."
        )
    return attention_mask[..., -sequence_length:]


def _pad_ltx2_audio_sequence_for_cp(
    audio_hidden_states: torch.Tensor,
    audio_num_frames: int,
    cp_size: int,
    strategy: str,
) -> tuple[torch.Tensor, int]:
    if cp_size <= 1 or strategy != "alltoall":
        return audio_hidden_states, audio_num_frames
    remainder = audio_hidden_states.shape[1] % cp_size
    if remainder == 0:
        return audio_hidden_states, audio_num_frames

    pad_tokens = cp_size - remainder
    padding = audio_hidden_states.new_zeros(
        audio_hidden_states.shape[0],
        pad_tokens,
        audio_hidden_states.shape[2],
    )
    return torch.cat([audio_hidden_states, padding], dim=1), audio_num_frames + pad_tokens


class LTXVideo2(VideoModelFoundation):
    FITS_JSON_CAPTIONS = True
    NAME = "LTXVideo2"
    MODEL_DESCRIPTION = "Audio-video generation model with flow matching"
    ENABLED_IN_WIZARD = True
    DEFAULT_AUDIO_CHANNELS = 2
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    ATTENTION_KWARG_NAME = "attention_kwargs"
    AUTOENCODER_CLASS = AutoencoderKLLTX2Video
    LATENT_CHANNEL_COUNT = 128
    DEFAULT_NOISE_SCHEDULER = "flow_matching"
    # LTX-2 uses dynamic shifting with exponential time shift - don't override with static shift.
    USES_DYNAMIC_SHIFT = True
    # The safe diffusers default value for LoRA training targets.
    DEFAULT_LORA_TARGET = ["to_k", "to_q", "to_v", "to_out.0"]
    # Only training the Attention blocks by default.
    DEFAULT_LYCORIS_TARGET = ["Attention"]
    DEFAULT_LORA_EXCLUDE_TARGETS = ".*connector.*|.*embedding.*"
    SUPPORTS_FAKE_VIDEO_STREAM = True
    AUDIO_LORA_TARGET = [
        "audio_attn1.to_k",
        "audio_attn1.to_q",
        "audio_attn1.to_v",
        "audio_attn1.to_out.0",
        "audio_attn2.to_k",
        "audio_attn2.to_q",
        "audio_attn2.to_v",
        "audio_attn2.to_out.0",
        "audio_ff.net.0.proj",
        "audio_ff.net.2",
        "audio_proj_in",
        "audio_proj_out",
        "audio_caption_projection.linear_1",
        "audio_caption_projection.linear_2",
    ]
    AUDIO_ADDITIONAL_LORA_TARGET = [
        "audio_proj_in",
        "audio_proj_out",
        "audio_caption_projection.linear_1",
        "audio_caption_projection.linear_2",
        "audio_ff.net.0.proj",
        "audio_ff.net.2",
    ]
    SUPPORTS_MULTISTAGE_VALIDATION = True
    LTX2_VALIDATION_PIPELINE_MODES = {"trained-stage", "spatial-upscale"}
    LTX2_STAGE2_SIGMAS = [0.909375, 0.725, 0.421875]
    DEFAULT_SPATIAL_UPSAMPLER_MODEL = "Lightricks/LTX-2.3"
    DEFAULT_SPATIAL_UPSAMPLER_FILENAME = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"

    @classmethod
    def adjust_video_frames(cls, num_frames: int) -> int:
        """Adjust frame count to satisfy frames % 8 == 1 constraint."""
        if num_frames % 8 == 1:
            return num_frames
        # Round down to nearest valid count: (frames - 1) // 8 * 8 + 1
        adjusted = ((num_frames - 1) // 8) * 8 + 1
        return max(adjusted, 1)

    MODEL_CLASS = LTX2VideoTransformer3DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: LTX2Pipeline,
        PipelineTypes.IMG2VIDEO: LTX2ImageToVideoPipeline,
    }

    DEFAULT_MODEL_FLAVOUR = "dev"
    HUGGINGFACE_PATHS = {
        "dev": "Lightricks/LTX-2",
        "dev-fp4": "Lightricks/LTX-2",
        "dev-fp8": "Lightricks/LTX-2",
        "2.3-dev": "dg845/LTX-2.3-Diffusers",
        "2.3-distilled": "dg845/LTX-2.3-Distilled-Diffusers",
        "2.5-dev": "Lightricks/LTX-2.5",
        "2.5-distilled": "Lightricks/LTX-2.5",
    }
    MODEL_LICENSE = "apache-2.0"

    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "Gemma3",
            "tokenizer": GemmaTokenizerFast,
            # "subfolder": None,
            # "tokenizer_subfolder": None,
            "use_fast": True,
            "model": Gemma3ForConditionalGeneration,
            # "path": "google/gemma-3-12b-it-qat-q4_0-unquantized",
        },
    }

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self._configure_ltx2_text_encoder()
        self._configure_gemma_path()
        self.audio_vae = None
        self.connectors = None
        self.vocoder = None
        self._audio_vae_lock = threading.Lock()
        self._connector_lock = threading.Lock()
        self._vocoder_lock = threading.Lock()
        self._warned_missing_audio = False
        self._warned_missing_video = False
        self._combined_checkpoint_path = None
        self._diffusers_layout_detected = None
        self._ltx25_split_layout_detected = None
        self._ltx25_split_file_paths: dict[tuple[str, str, str], str] = {}
        self._ltx25_snapshot_revisions: dict[tuple[str, str], str] = {}

    def _get_additional_lora_targets(self) -> list[str]:
        """
        Return audio LoRA targets when audio data is present.

        When training with audio data, we need to include the audio-specific
        projection layers in the LoRA targets to enable learning audio features.
        """
        if self._data_has_audio:
            return list(self.AUDIO_ADDITIONAL_LORA_TARGET)
        return []

    def supports_crepa_self_flow(self) -> bool:
        return True

    def _prepare_crepa_self_flow_batch(self, batch: dict, state: dict) -> dict:
        latents = batch["latents"]
        input_noise = batch["input_noise"]
        base_sigmas = batch["sigmas"].to(device=latents.device, dtype=latents.dtype)
        base_timesteps = batch["timesteps"].to(device=latents.device, dtype=latents.dtype)
        alt_sigmas, alt_timesteps = self.sample_flow_sigmas(batch=batch, state=state)
        alt_sigmas = alt_sigmas.to(device=latents.device, dtype=latents.dtype)
        alt_timesteps = alt_timesteps.to(device=latents.device, dtype=latents.dtype)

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
        student_sigma_grid = student_sigma_grid.to(dtype=latents.dtype)

        base_timestep_view = base_timesteps.view(-1, 1, 1, 1)
        alt_timestep_view = alt_timesteps.view(-1, 1, 1, 1)
        student_token_timesteps = torch.where(token_mask, alt_timestep_view, base_timestep_view)

        teacher_sigmas_1d = torch.minimum(base_sigmas, alt_sigmas)
        teacher_sigmas = teacher_sigmas_1d.view(-1, 1, 1, 1, 1)
        teacher_timesteps = torch.minimum(base_timesteps, alt_timesteps)

        batch["sigmas"] = student_sigma_grid
        batch["timesteps"] = student_token_timesteps.flatten(1)
        batch["noisy_latents"] = (1 - student_sigma_grid) * latents + student_sigma_grid * input_noise
        batch["crepa_teacher_sigmas"] = teacher_sigmas.to(dtype=latents.dtype)
        batch["crepa_teacher_timesteps"] = teacher_timesteps.to(dtype=latents.dtype)
        batch["crepa_teacher_noisy_latents"] = (1 - teacher_sigmas) * latents + teacher_sigmas * input_noise
        audio_latents = batch.get("audio_latent_batch")
        if torch.is_tensor(audio_latents):
            audio_latents = audio_latents.to(device=latents.device, dtype=torch.float32)
            audio_token_length = max(int(audio_latents.shape[2]), 1)
            audio_token_mask = (
                torch.rand(
                    latents.shape[0],
                    audio_token_length,
                    device=latents.device,
                    dtype=latents.dtype,
                )
                < mask_ratio
            )
            base_audio_sigma = base_sigmas.view(-1, 1)
            alt_audio_sigma = alt_sigmas.view(-1, 1)
            student_audio_sigmas = torch.where(audio_token_mask, alt_audio_sigma, base_audio_sigma)
            base_audio_timestep = base_timesteps.view(-1, 1)
            alt_audio_timestep = alt_timesteps.view(-1, 1)
            student_audio_timesteps = torch.where(audio_token_mask, alt_audio_timestep, base_audio_timestep)
            batch["audio_sigmas"] = student_audio_sigmas[:, None, :, None].to(dtype=torch.float32)
            batch["audio_timesteps"] = student_audio_timesteps.to(dtype=torch.float32)
            batch["crepa_self_flow_audio_mask"] = audio_token_mask
        else:
            batch["audio_sigmas"] = base_sigmas.to(dtype=torch.float32)
            batch["audio_timesteps"] = base_timesteps.to(dtype=torch.float32)
        batch["crepa_teacher_audio_sigmas"] = teacher_sigmas_1d.to(dtype=torch.float32)
        batch["crepa_teacher_audio_timesteps"] = teacher_timesteps.to(dtype=torch.float32)
        batch["crepa_self_flow_mask"] = token_mask
        return batch

    def get_lora_target_layers(self):
        manual_targets = self._get_peft_lora_target_modules()
        if manual_targets:
            return manual_targets

        lora_type = getattr(self.config, "lora_type", "standard")
        if str(lora_type).lower() != "standard":
            return super().get_lora_target_layers()

        targets = super().get_lora_target_layers()
        if self._data_has_audio:
            return targets

        if not hasattr(self, "model"):
            return targets

        filtered_targets = []
        for module_name, _module in self.model.named_modules():
            if "video_to_audio_attn" in module_name:
                continue
            if any(module_name == target or module_name.endswith(f".{target}") for target in targets):
                filtered_targets.append(module_name)

        return filtered_targets or targets

    def _configure_gemma_path(self) -> None:
        gemma_path = getattr(self.config, "pretrained_gemma_model_name_or_path", None)
        if not gemma_path:
            return
        text_encoder_config = dict(self.TEXT_ENCODER_CONFIGURATION.get("text_encoder", {}))
        if not text_encoder_config:
            return
        text_encoder_config["path"] = gemma_path
        self.TEXT_ENCODER_CONFIGURATION = {"text_encoder": text_encoder_config}

    def _configure_ltx2_text_encoder(self) -> None:
        if self._resolve_ltx2_version() != "2.5":
            self.TEXT_ENCODER_CONFIGURATION = dict(self.TEXT_ENCODER_CONFIGURATION)
            return
        from transformers import Gemma4ForConditionalGeneration

        self.TEXT_ENCODER_CONFIGURATION = {
            "text_encoder": {
                "name": "Gemma4",
                "tokenizer": AutoTokenizer,
                "use_fast": True,
                "model": Gemma4ForConditionalGeneration,
            },
        }

    def load_text_tokenizer(self):
        if not self._uses_ltx25_split_pack():
            return super().load_text_tokenizer()
        tokenizer = self._load_ltx25_text_tokenizer_from_file()
        self.tokenizers = [tokenizer]
        self.tokenizer_1 = tokenizer

    def load_text_encoder(self, move_to_device: bool = True):
        if not self._uses_ltx25_split_pack():
            return super().load_text_encoder(move_to_device=move_to_device)
        self.load_text_tokenizer()
        text_encoder = self._load_ltx25_text_encoder_from_file()
        if self._ramtorch_text_encoders_requested():
            self._apply_ramtorch_layers(text_encoder, "text_encoder_1")
        elif move_to_device:
            text_encoder.to(self.accelerator.device, dtype=self.config.weight_dtype)
        text_encoder.eval()
        text_encoder.requires_grad_(False)
        self.text_encoders = [text_encoder]
        self.text_encoder = text_encoder
        self.text_encoder_1 = text_encoder

    def _resolve_text_encoder_path(self, text_encoder_config: dict) -> str:
        text_encoder_path = super()._resolve_text_encoder_path(text_encoder_config)
        if self._resolve_ltx2_version() == "2.5" and text_encoder_path == "Lightricks/LTX-2":
            flavour = getattr(self.config, "model_flavour", None) or "2.5-dev"
            flavour_key = str(flavour).strip().lower()
            text_encoder_path = self.HUGGINGFACE_PATHS.get(flavour_key, "Lightricks/LTX-2.5")
        return text_encoder_path

    def _detect_diffusers_layout(self, model_path: Optional[str]) -> bool:
        if not model_path:
            return False
        if isinstance(model_path, str) and model_path.endswith((".safetensors", ".sft")):
            return False
        if os.path.isfile(model_path):
            return False
        if os.path.isdir(model_path):
            markers = (
                "model_index.json",
                "transformer",
                "vae",
                "audio_vae",
                "vocoder",
                "connectors",
            )
            return any(os.path.exists(os.path.join(model_path, marker)) for marker in markers)
        repo_markers = (
            "model_index.json",
            "transformer/config.json",
            "vae/config.json",
            "audio_vae/config.json",
            "vocoder/config.json",
            "connectors/config.json",
        )
        for marker in repo_markers:
            try:
                local_path = hf_hub_download(
                    repo_id=model_path,
                    filename=marker,
                    revision=self.config.revision,
                )
            except EntryNotFoundError:
                continue
            except Exception as exc:
                logger.warning("Unable to detect diffusers layout for %s: %s", model_path, exc)
                return False
            if local_path and os.path.isfile(local_path):
                return True
        return False

    def _default_ltx25_transformer_filename(self) -> str:
        flavour = getattr(self.config, "model_flavour", None) or self.DEFAULT_MODEL_FLAVOUR
        flavour_key = str(flavour).strip().lower() if flavour is not None else ""
        if "distilled" in flavour_key:
            return LTX25_SPLIT_FILENAMES["transformer_distilled"]
        return LTX25_SPLIT_FILENAMES["transformer_dev"]

    def _detect_ltx25_split_layout(self, model_path: Optional[str]) -> bool:
        if self._resolve_ltx2_version() != "2.5" or not model_path:
            return False
        if isinstance(model_path, str) and model_path.endswith((".safetensors", ".sft")):
            return False
        if os.path.isfile(model_path):
            return False
        if self._diffusers_layout_detected is None:
            self._diffusers_layout_detected = self._detect_diffusers_layout(model_path)
        if self._diffusers_layout_detected:
            return False
        if os.path.isdir(model_path):
            return any(
                os.path.isfile(os.path.join(model_path, filename))
                for filename in (
                    self._default_ltx25_transformer_filename(),
                    LTX25_SPLIT_FILENAMES["text_encoder"],
                    LTX25_SPLIT_FILENAMES["video_vae"],
                    LTX25_SPLIT_FILENAMES["audio_vae"],
                )
            )
        return True

    def _uses_ltx25_split_pack(self) -> bool:
        if self._ltx25_split_layout_detected is None:
            self._ltx25_split_layout_detected = self._detect_ltx25_split_layout(self.config.pretrained_model_name_or_path)
        return self._ltx25_split_layout_detected

    @staticmethod
    def _ltx25_revision_key(revision) -> str:
        if revision in (None, "", "None"):
            return ""
        return str(revision)

    @staticmethod
    def _extract_hf_snapshot_revision(path: str) -> str | None:
        parts = os.path.normpath(path).split(os.sep)
        try:
            snapshot_index = parts.index("snapshots")
        except ValueError:
            return None
        if snapshot_index + 1 >= len(parts):
            return None
        return parts[snapshot_index + 1] or None

    def _resolve_ltx25_split_file(
        self,
        *,
        filename: str,
        override_attr: str | None = None,
    ) -> str:
        base_path = None
        if override_attr is not None:
            base_path = getattr(self.config, override_attr, None)
        if base_path in (None, "", "None"):
            base_path = self.config.pretrained_model_name_or_path
        if base_path in (None, "", "None"):
            raise ValueError("pretrained_model_name_or_path is required for LTX-2.5 split-pack loading.")

        base_path = str(base_path)
        if os.path.isfile(base_path):
            return base_path
        if os.path.isdir(base_path):
            candidate = os.path.join(base_path, filename)
            if os.path.isfile(candidate):
                return candidate
            raise ValueError(f"LTX-2.5 split-pack file {filename} was not found under {base_path}.")

        revision = getattr(self.config, "revision", None)
        revision_key = self._ltx25_revision_key(revision)
        file_cache_key = (base_path, revision_key, filename)
        cached_path = self._ltx25_split_file_paths.get(file_cache_key)
        if cached_path is not None:
            return cached_path

        snapshot_key = (base_path, revision_key)
        download_revision = self._ltx25_snapshot_revisions.get(snapshot_key) or revision
        resolved_path = hf_hub_download(
            repo_id=base_path,
            filename=filename,
            revision=download_revision,
        )
        snapshot_revision = self._extract_hf_snapshot_revision(resolved_path)
        if snapshot_revision is not None:
            self._ltx25_snapshot_revisions.setdefault(snapshot_key, snapshot_revision)
        self._ltx25_split_file_paths[file_cache_key] = resolved_path
        return resolved_path

    def _resolve_ltx25_transformer_path(self) -> str:
        return self._resolve_ltx25_split_file(
            filename=self._default_ltx25_transformer_filename(),
            override_attr="pretrained_transformer_model_name_or_path",
        )

    def _resolve_ltx25_text_encoder_path(self) -> str:
        return self._resolve_ltx25_split_file(
            filename=LTX25_SPLIT_FILENAMES["text_encoder"],
            override_attr="pretrained_gemma_model_name_or_path",
        )

    def _resolve_ltx25_video_vae_path(self) -> str:
        return self._resolve_ltx25_split_file(
            filename=LTX25_SPLIT_FILENAMES["video_vae"],
            override_attr="pretrained_vae_model_name_or_path",
        )

    def _resolve_ltx25_audio_vae_path(self) -> str:
        return self._resolve_ltx25_split_file(filename=LTX25_SPLIT_FILENAMES["audio_vae"])

    @staticmethod
    def _load_safetensors_keys(checkpoint_path: str, predicate) -> dict[str, torch.Tensor]:
        state_dict: dict[str, torch.Tensor] = {}
        with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                mapped_key = predicate(key)
                if mapped_key is not None:
                    state_dict[mapped_key] = handle.get_tensor(key)
        return state_dict

    @staticmethod
    def _decode_ltx25_text_asset(handle, key: str) -> str:
        try:
            tensor = handle.get_tensor(key)
        except Exception as exc:
            raise ValueError(f"LTX-2.5 text encoder checkpoint is missing embedded asset {key}.") from exc
        return tensor.cpu().numpy().tobytes().decode("utf-8")

    def _load_ltx25_transformer_state_dict(self) -> dict[str, torch.Tensor]:
        checkpoint_path = self._resolve_ltx25_transformer_path()
        logger.info("Loading LTX-2.5 transformer from split checkpoint %s", checkpoint_path)

        def predicate(key: str) -> str | None:
            if not key.startswith(LTX2_TRANSFORMER_PREFIX):
                return None
            mapped_key = key.removeprefix(LTX2_TRANSFORMER_PREFIX)
            if mapped_key.startswith(LTX25_TRANSFORMER_CONNECTOR_PREFIXES):
                return None
            return mapped_key

        return self._load_safetensors_keys(checkpoint_path, predicate)

    def _load_ltx25_connector_state_dict(self) -> dict[str, torch.Tensor]:
        transformer_path = self._resolve_ltx25_transformer_path()
        text_encoder_path = self._resolve_ltx25_text_encoder_path()
        logger.info(
            "Loading LTX-2.5 text connectors from split checkpoints %s and %s",
            transformer_path,
            text_encoder_path,
        )

        def transformer_predicate(key: str) -> str | None:
            if not key.startswith(LTX2_TRANSFORMER_PREFIX):
                return None
            mapped_key = key.removeprefix(LTX2_TRANSFORMER_PREFIX)
            if mapped_key.startswith(LTX25_TRANSFORMER_CONNECTOR_PREFIXES):
                return mapped_key
            return None

        state_dict = self._load_safetensors_keys(transformer_path, transformer_predicate)

        def text_encoder_predicate(key: str) -> str | None:
            if key.startswith(LTX25_TEXT_PROJECTION_PREFIX):
                return key
            return None

        state_dict.update(self._load_safetensors_keys(text_encoder_path, text_encoder_predicate))
        return state_dict

    def _load_ltx25_text_tokenizer_from_file(self) -> PreTrainedTokenizerFast:
        text_encoder_path = self._resolve_ltx25_text_encoder_path()
        logger.info("Loading LTX-2.5 tokenizer from embedded assets in %s", text_encoder_path)
        with safe_open(text_encoder_path, framework="pt", device="cpu") as handle:
            tokenizer_json = self._decode_ltx25_text_asset(handle, "tokenizer_json")
            tokenizer_config = json.loads(self._decode_ltx25_text_asset(handle, "hf_asset__tokenizer_config.json"))
            chat_template = self._decode_ltx25_text_asset(handle, "hf_asset__chat_template.jinja")

        from tokenizers import Tokenizer

        tokenizer_kwargs = {
            key: tokenizer_config[key]
            for key in (
                "bos_token",
                "eos_token",
                "unk_token",
                "pad_token",
                "mask_token",
                "padding_side",
                "extra_special_tokens",
            )
            if key in tokenizer_config
        }
        tokenizer_kwargs["model_max_length"] = int(getattr(self.config, "tokenizer_max_length", None) or 1024)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer.from_str(tokenizer_json),
            **tokenizer_kwargs,
        )
        tokenizer.chat_template = chat_template
        return tokenizer

    def _load_ltx25_text_encoder_from_file(self) -> torch.nn.Module:
        text_encoder_path = self._resolve_ltx25_text_encoder_path()
        logger.info("Loading LTX-2.5 Gemma4 text encoder from split checkpoint %s", text_encoder_path)
        with safe_open(text_encoder_path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            gemma_config = metadata.get("gemma_config")
            if gemma_config is None:
                raise ValueError("LTX-2.5 text encoder checkpoint is missing gemma_config metadata.")
            config_dict = json.loads(gemma_config)

        from transformers import Gemma4Config, Gemma4TextModel

        text_config = Gemma4Config.from_dict(config_dict).text_config
        with init_empty_weights():
            text_encoder = Gemma4TextModel(text_config)

        def predicate(key: str) -> str | None:
            if key.startswith("model."):
                return key.removeprefix("model.")
            return None

        state_dict = self._load_safetensors_keys(text_encoder_path, predicate)
        text_encoder.load_state_dict(state_dict, strict=True, assign=True)
        del state_dict
        text_encoder.config._name_or_path = text_encoder_path
        return text_encoder

    def setup_model_flavour(self):
        flavour = getattr(self.config, "model_flavour", None)
        if flavour is not None:
            flavour_value = str(flavour).strip().lower()
            if flavour_value in {"2.0", "2"}:
                self.config.model_flavour = "dev"
            elif flavour_value == "2.5":
                self.config.model_flavour = "2.5-dev"
        super().setup_model_flavour()

    @classmethod
    def max_swappable_blocks(cls, config=None) -> Optional[int]:
        # LTX-2 transformer blocks default to 48; leave at least 1 on GPU.
        return 47

    def supports_audio_inputs(self) -> bool:
        return True

    def supports_conditioning_dataset(self) -> bool:
        """
        LTX-2 can optionally use reference video conditioning (IC-LoRA).
        """
        return True

    def requires_conditioning_latents(self) -> bool:
        """
        IC-LoRA conditioning uses VAE latents when a conditioning dataset is present.
        """
        return True

    def uses_audio_latents(self) -> bool:
        return True

    def get_vae_for_dataset_type(self, dataset_type: str):
        if dataset_type == "audio":
            self._load_audio_vae(move_to_device=True)
            return self.audio_vae
        return self.get_vae()

    def _resolve_audio_vae_dtype(self):
        if hasattr(self.config, "vae_dtype"):
            if self.config.vae_dtype == "bf16":
                return torch.bfloat16
            if self.config.vae_dtype == "fp16":
                return torch.float16
            if self.config.vae_dtype == "fp32":
                return torch.float32
        return self.config.weight_dtype

    def _resolve_video_vae_dtype(self):
        if hasattr(self.config, "vae_dtype"):
            if self.config.vae_dtype == "bf16":
                return torch.bfloat16
            if self.config.vae_dtype == "fp16":
                return torch.float16
            if self.config.vae_dtype == "fp32":
                return torch.float32
        return self.config.weight_dtype

    def _resolve_ltx2_version(self) -> str:
        flavour = getattr(self.config, "model_flavour", None) or self.DEFAULT_MODEL_FLAVOUR
        if flavour is None:
            return self.DEFAULT_MODEL_FLAVOUR
        flavour_value = str(flavour).strip().lower()
        if flavour_value in {"2", "2.0", "dev", "dev-fp4", "dev-fp8"}:
            return "2.0"
        if flavour_value in {"2.3-dev", "2.3-distilled"}:
            return "2.3"
        if flavour_value in {"2.5", "2.5-dev", "2.5-distilled"}:
            return "2.5"
        if flavour_value == "test":
            return "test"
        raise ValueError(f"Unsupported LTX-2 model flavour '{flavour}'.")

    def _resolve_ltx2_combined_filename(self) -> str:
        filename = getattr(self.config, "ltx2_checkpoint_filename", None) or getattr(
            self.config, "ltx2_combined_filename", None
        )
        if filename:
            return filename
        flavour = getattr(self.config, "model_flavour", None) or self.DEFAULT_MODEL_FLAVOUR
        flavour_key = str(flavour).strip().lower() if flavour is not None else ""
        if flavour_key in {"2.5", "2.5-dev", "2.5-distilled"}:
            raise ValueError(
                "LTX-2.5 checkpoint filename is not known. Pass a checkpoint file directly or set "
                "ltx2_checkpoint_filename."
            )
        return LTX2_FLAVOUR_FILENAMES.get(flavour_key, LTX2_COMBINED_FILENAME)

    def _uses_combined_checkpoint(self) -> bool:
        if self._uses_ltx25_split_pack():
            return False
        model_path = self.config.pretrained_model_name_or_path
        if self._diffusers_layout_detected is None:
            self._diffusers_layout_detected = self._detect_diffusers_layout(model_path)
        if self._diffusers_layout_detected:
            return False
        if isinstance(model_path, str) and model_path.endswith((".safetensors", ".sft")):
            return True
        if model_path and os.path.isfile(model_path):
            return True
        if model_path and os.path.isdir(model_path):
            combined_file = os.path.join(model_path, self._resolve_ltx2_combined_filename())
            return os.path.isfile(combined_file)
        return True

    def _resolve_ltx2_checkpoint_path(self) -> str:
        if self._combined_checkpoint_path and os.path.exists(self._combined_checkpoint_path):
            return self._combined_checkpoint_path
        model_path = self.config.pretrained_model_name_or_path
        if not model_path:
            raise ValueError("pretrained_model_name_or_path is required for LTX-2 combined checkpoints.")
        if os.path.isfile(model_path):
            self._combined_checkpoint_path = model_path
            return model_path
        if os.path.isdir(model_path):
            candidate = os.path.join(model_path, self._resolve_ltx2_combined_filename())
            if os.path.isfile(candidate):
                self._combined_checkpoint_path = candidate
                return candidate
            raise ValueError(f"Combined LTX-2 checkpoint not found in directory {model_path}.")
        filename = self._resolve_ltx2_combined_filename()
        logger.info("Downloading LTX-2 checkpoint %s from %s", filename, model_path)
        self._combined_checkpoint_path = hf_hub_download(repo_id=model_path, filename=filename)
        return self._combined_checkpoint_path

    def _model_config_path(self):
        model_path = getattr(self.config, "pretrained_model_name_or_path", None)
        if isinstance(model_path, str) and model_path.endswith((".safetensors", ".sft", ".gguf")):
            flavour = getattr(self.config, "model_flavour", None) or self.DEFAULT_MODEL_FLAVOUR
            flavour_key = str(flavour).strip().lower()
            return self.HUGGINGFACE_PATHS.get(flavour_key, self.HUGGINGFACE_PATHS.get("dev"))
        return super()._model_config_path()

    def _build_transformer_config_overrides(self) -> dict:
        overrides = apply_musubi_pretrained_defaults(self.config, {})
        if getattr(self.config, "twinflow_enabled", False):
            overrides["enable_time_sign_embed"] = True
        return overrides

    def _build_ltx2_scheduler(self) -> FlowMatchEulerDiscreteScheduler:
        shift = getattr(self.config, "flow_schedule_shift", None)
        if shift is None:
            shift = 1.0
        flavour_value = str(getattr(self.config, "model_flavour", "") or "").strip().lower()
        is_distilled = "distilled" in flavour_value
        return fix_flow_match_euler_schedule_bounds(
            FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                shift=float(shift),
                use_dynamic_shifting=not is_distilled,
                base_shift=0.95,
                max_shift=2.05,
                base_image_seq_len=1024,
                max_image_seq_len=4096,
                shift_terminal=None if is_distilled else 0.1,
            )
        )

    def _load_audio_vae(self, move_to_device: bool = True):
        if self.audio_vae is not None:
            return
        with self._audio_vae_lock:
            if self.audio_vae is not None:
                return
            if self._uses_combined_checkpoint():
                ckpt_path = self._resolve_ltx2_checkpoint_path()
                logger.info("Loading LTX-2 audio VAE from combined checkpoint %s", ckpt_path)
                state_dict = load_ltx2_state_dict_from_checkpoint(ckpt_path, LTX2_AUDIO_VAE_PREFIX)
                metadata_config = load_ltx2_metadata_config(ckpt_path)
                audio_vae = convert_ltx2_audio_vae(
                    state_dict,
                    version=self._resolve_ltx2_version(),
                    metadata_config=metadata_config,
                )
                del state_dict
            elif self._uses_ltx25_split_pack():
                audio_vae_path = self._resolve_ltx25_audio_vae_path()
                logger.info("Loading LTX-2.5 audio VAE from split checkpoint %s", audio_vae_path)
                state_dict = load_ltx2_state_dict_from_checkpoint(audio_vae_path, LTX2_AUDIO_VAE_PREFIX)
                metadata_config = load_ltx2_metadata_config(audio_vae_path)
                audio_vae = convert_ltx2_audio_vae(
                    state_dict,
                    version=self._resolve_ltx2_version(),
                    metadata_config=metadata_config,
                )
                del state_dict
            else:
                audio_vae_path = getattr(self.config, "pretrained_audio_vae_model_name_or_path", None)
                if audio_vae_path is None:
                    audio_vae_path = self.config.pretrained_model_name_or_path
                if audio_vae_path is None:
                    raise ValueError("Unable to resolve audio VAE path for LTX-2.")
                logger.info("Loading LTX-2 audio VAE from %s", audio_vae_path)
                try:
                    audio_vae = AutoencoderKLLTX2Audio.from_pretrained(
                        audio_vae_path,
                        subfolder="audio_vae",
                        torch_dtype=self._resolve_audio_vae_dtype(),
                        revision=self.config.revision,
                        variant=self.config.variant,
                        use_safetensors=True,
                    )
                except ValueError as exc:
                    message = str(exc)
                    if "latents_mean expected shape" not in message and "latents_std expected shape" not in message:
                        raise
                    logger.warning(
                        "LTX-2 audio VAE stats mismatch detected in %s; retrying with ignore_mismatched_sizes.",
                        audio_vae_path,
                    )
                    audio_vae = AutoencoderKLLTX2Audio.from_pretrained(
                        audio_vae_path,
                        subfolder="audio_vae",
                        torch_dtype=self._resolve_audio_vae_dtype(),
                        revision=self.config.revision,
                        variant=self.config.variant,
                        use_safetensors=True,
                        low_cpu_mem_usage=False,
                        ignore_mismatched_sizes=True,
                    )
            audio_vae.requires_grad_(False)
            if move_to_device:
                audio_vae.to(self.accelerator.device, dtype=self._resolve_audio_vae_dtype())
            self.audio_vae = audio_vae

    def _load_connectors(self, move_to_device: bool = True):
        if self.connectors is not None:
            return
        with self._connector_lock:
            if self.connectors is not None:
                return
            if self._uses_combined_checkpoint():
                ckpt_path = self._resolve_ltx2_checkpoint_path()
                logger.info("Loading LTX-2 text connectors from combined checkpoint %s", ckpt_path)
                state_dict = load_ltx2_state_dict_from_checkpoint(ckpt_path, LTX2_TRANSFORMER_PREFIX)
                connectors = convert_ltx2_connectors(state_dict, version=self._resolve_ltx2_version())
                del state_dict
            elif self._uses_ltx25_split_pack():
                state_dict = self._load_ltx25_connector_state_dict()
                connectors = convert_ltx2_connectors(state_dict, version=self._resolve_ltx2_version())
                del state_dict
            else:
                model_path = self._model_config_path()
                logger.info("Loading LTX-2 text connectors from %s", model_path)
                connectors = LTX2TextConnectors.from_pretrained(
                    model_path,
                    subfolder="connectors",
                    torch_dtype=self.config.weight_dtype,
                    revision=self.config.revision,
                    variant=self.config.variant,
                    use_safetensors=True,
                )
            if move_to_device:
                connectors.to(self.accelerator.device, dtype=self.config.weight_dtype)
            self.connectors = connectors
            if self.model is not None and getattr(self.model, "connectors", None) is None:
                self.model.connectors = connectors

    def _load_vocoder(self, move_to_device: bool = True):
        if self.vocoder is not None:
            return
        with self._vocoder_lock:
            if self.vocoder is not None:
                return
            if self._uses_combined_checkpoint():
                ckpt_path = self._resolve_ltx2_checkpoint_path()
                logger.info("Loading LTX-2 vocoder from combined checkpoint %s", ckpt_path)
                state_dict = load_ltx2_state_dict_from_checkpoint(ckpt_path, LTX2_VOCODER_PREFIX)
                vocoder = convert_ltx2_vocoder(state_dict, version=self._resolve_ltx2_version())
                del state_dict
            elif self._uses_ltx25_split_pack():
                audio_vae_path = self._resolve_ltx25_audio_vae_path()
                logger.info("Loading LTX-2.5 vocoder from split checkpoint %s", audio_vae_path)
                state_dict = load_ltx2_state_dict_from_checkpoint(audio_vae_path, LTX2_VOCODER_PREFIX)
                vocoder = convert_ltx2_vocoder(state_dict, version=self._resolve_ltx2_version())
                del state_dict
            else:
                model_path = self._model_config_path()
                logger.info("Loading LTX-2 vocoder from %s", model_path)
                vocoder_cls = LTX2VocoderWithBWE if self._resolve_ltx2_version() in {"2.3", "2.5"} else LTX2Vocoder
                vocoder = vocoder_cls.from_pretrained(
                    model_path,
                    subfolder="vocoder",
                    torch_dtype=self.config.weight_dtype,
                    revision=self.config.revision,
                    variant=self.config.variant,
                    use_safetensors=True,
                )
            if move_to_device:
                vocoder.to(self.accelerator.device, dtype=self.config.weight_dtype)
            self.vocoder = vocoder

    def post_model_load_setup(self):
        super().post_model_load_setup()
        self._validate_xm_support()
        self._load_connectors(move_to_device=True)

    def before_accelerator_prepare(self):
        super().before_accelerator_prepare()
        if self.model is not None and getattr(self.model, "connectors", None) is self.connectors:
            self.model.connectors = None

    def _load_video_vae_from_combined(self):
        if self.vae is not None:
            return
        ckpt_path = self._resolve_ltx2_checkpoint_path()
        logger.info("Loading LTX-2 video VAE from combined checkpoint %s", ckpt_path)
        state_dict = load_ltx2_state_dict_from_checkpoint(ckpt_path, LTX2_VIDEO_VAE_PREFIX)
        self.vae = convert_ltx2_video_vae(state_dict, version=self._resolve_ltx2_version())
        del state_dict

    def _load_video_vae_from_ltx25_split_pack(self):
        if self.vae is not None:
            return
        vae_path = self._resolve_ltx25_video_vae_path()
        logger.info("Loading LTX-2.5 video VAE from split checkpoint %s", vae_path)
        state_dict = safetensors.torch.load_file(vae_path, device="cpu")
        self.vae = convert_ltx2_video_vae(state_dict, version=self._resolve_ltx2_version())
        del state_dict
        self.config.vae_kwargs = {
            "pretrained_model_name_or_path": vae_path,
            "revision": self.config.revision,
            "force_upcast": False,
            "variant": self.config.variant,
        }

    def _resolve_diffusers_component_file(self, base_path: str, component_subfolder: str, filename: str) -> str:
        if os.path.isdir(base_path):
            candidates = (
                os.path.join(base_path, component_subfolder, filename),
                os.path.join(base_path, filename),
            )
            for candidate in candidates:
                if os.path.isfile(candidate):
                    return candidate
            raise ValueError(f"Could not find {component_subfolder}/{filename} under {base_path}.")

        return hf_hub_download(
            repo_id=base_path,
            filename=f"{component_subfolder}/{filename}",
            revision=self.config.revision,
        )

    def _resolve_diffusers_component_weight_file(self, base_path: str, component_subfolder: str) -> str:
        variant = getattr(self.config, "variant", None)
        filenames = []
        if variant:
            filenames.append(f"diffusion_pytorch_model.{variant}.safetensors")
        filenames.append("diffusion_pytorch_model.safetensors")

        last_error = None
        for filename in filenames:
            try:
                return self._resolve_diffusers_component_file(base_path, component_subfolder, filename)
            except (EntryNotFoundError, ValueError) as exc:
                last_error = exc

        raise ValueError(f"Could not resolve {component_subfolder} weights for {base_path}.") from last_error

    def _load_video_vae_from_diffusers_repo(self):
        if self.vae is not None:
            return

        vae_path = (
            getattr(self.config, "pretrained_vae_model_name_or_path", None) or self.config.pretrained_model_name_or_path
        )
        if vae_path is None:
            raise ValueError("Unable to resolve video VAE path for LTX-2.")

        version = self._resolve_ltx2_version()
        logger.info("Loading LTX-2 video VAE from Diffusers source %s with corrected %s config", vae_path, version)
        weight_path = self._resolve_diffusers_component_weight_file(vae_path, "vae")
        state_dict = safetensors.torch.load_file(weight_path, device="cpu")
        diffusers_config = _get_ltx2_video_vae_config(version)
        if is_ltx2_diffusion_video_vae_state_dict(state_dict):
            if version != "2.5":
                raise ValueError("LTX-2 diffusion video VAE decoder weights require the LTX-2.5 VAE config.")
            with init_empty_weights():
                vae = AutoencoderKLLTX2VideoDiffusionDecoder(**diffusers_config)
        else:
            with init_empty_weights():
                vae = self.AUTOENCODER_CLASS.from_config(
                    {key: value for key, value in diffusers_config.items() if not key.startswith("diffusion_decoder_")}
                )
        vae.load_state_dict(state_dict, strict=True, assign=True)
        vae.register_to_config(_name_or_path=vae_path)
        self.vae = vae
        self.config.vae_kwargs = {
            "pretrained_model_name_or_path": vae_path,
            "subfolder": "vae",
            "revision": self.config.revision,
            "force_upcast": False,
            "variant": self.config.variant,
        }

    def _configure_video_vae_settings(self, move_to_device: bool = True):
        if self.vae is None:
            raise ValueError("Video VAE must be loaded before applying configuration.")

        if self.config.vae_enable_tiling:
            if hasattr(self.vae, "enable_tiling"):
                logger.info("Enabling VAE tiling.")
                self.vae.enable_tiling()
            else:
                logger.warning("VAE tiling is enabled, but not yet supported by LTX-2.")
        if self.config.vae_enable_slicing:
            if hasattr(self.vae, "enable_slicing"):
                logger.info("Enabling VAE slicing.")
                self.vae.enable_slicing()
            else:
                logger.warning("VAE slicing is enabled, but not yet supported by LTX-2.")
        if getattr(self.config, "crepa_drop_vae_encoder", False):
            logger.info("CREPA decode-only mode enabled; dropping VAE encoder/quant_conv to save memory.")
            if hasattr(self.vae, "encoder"):
                self.vae.encoder = None
            if hasattr(self.vae, "quant_conv"):
                self.vae.quant_conv = None
        if self._ramtorch_vae_requested():
            mid_block = getattr(self.vae, "mid_block", None)
            if mid_block is None:
                logger.debug("RamTorch VAE requested but no VAE mid_block was found; skipping RamTorch conversion.")
            else:
                self._apply_ramtorch_layers(mid_block, "vae.mid_block")
        if move_to_device and self.vae.device != self.accelerator.device:
            vae_dtype = self._resolve_video_vae_dtype()
            logger.info(
                "Moving %s to accelerator, converting from %s to %s",
                self.AUTOENCODER_CLASS.__name__,
                self.vae.dtype,
                vae_dtype,
            )
            self.vae.to(self.accelerator.device, dtype=vae_dtype)
        self.AUTOENCODER_SCALING_FACTOR = getattr(self.vae.config, "scaling_factor", 1.0)

    def load_vae(self, move_to_device: bool = True):
        if self._uses_combined_checkpoint():
            self._load_video_vae_from_combined()
            self._configure_video_vae_settings(move_to_device=move_to_device)
            self.post_vae_load_setup()
        elif self._uses_ltx25_split_pack():
            self._load_video_vae_from_ltx25_split_pack()
            self._configure_video_vae_settings(move_to_device=move_to_device)
            self.post_vae_load_setup()
        elif self._resolve_ltx2_version() in {"2.3", "2.5"}:
            self._load_video_vae_from_diffusers_repo()
            self._configure_video_vae_settings(move_to_device=move_to_device)
            self.post_vae_load_setup()
        else:
            super().load_vae(move_to_device=move_to_device)
        enable_patch_conv = getattr(self.config, "vae_enable_patch_conv", False)
        enable_temporal_roll = getattr(self.config, "vae_enable_temporal_roll", False)
        if enable_patch_conv or enable_temporal_roll:
            if hasattr(self.vae, "enable_temporal_chunking"):
                logger.info(
                    "Enabling LTX-2 VAE temporal chunking%s.",
                    " (temporal roll)" if enable_temporal_roll else "",
                )
                self.vae.enable_temporal_chunking()
            else:
                logger.warning("VAE temporal chunking is enabled, but not yet supported by LTX-2.")
        else:
            if hasattr(self.vae, "disable_temporal_chunking"):
                self.vae.disable_temporal_chunking()
        self._load_audio_vae(move_to_device=move_to_device)

    def setup_training_noise_schedule(self):
        self.noise_schedule = self._build_ltx2_scheduler()
        return self.config, self.noise_schedule

    def load_model(self, move_to_device: bool = True):
        if self._uses_ltx25_split_pack():
            if (
                getattr(self.config, "quantization_config", None) not in (None, "", "None")
                or getattr(self.config, "quantize_via", None) == "pipeline"
            ):
                raise ValueError(
                    "Pipeline quantization is not supported for LTX-2.5 split checkpoints. "
                    "Use unquantized split weights or a Diffusers-compatible repository."
                )

            state_dict = self._load_ltx25_transformer_state_dict()
            overrides = self._build_transformer_config_overrides()
            self.model = convert_ltx2_transformer(
                state_dict,
                version=self._resolve_ltx2_version(),
                config_overrides=overrides,
            )
            del state_dict

            unwrapped = self.unwrap_model(model=self.model)
            if self._module_has_meta_tensors(unwrapped):
                raise RuntimeError("LTX-2 transformer parameters remain on the meta device after loading.")

            if (
                self._ramtorch_enabled()
                and not self._ramtorch_base_deferred_until_after_quantization()
                and self.model is not None
            ):
                self._apply_ramtorch_layers(self.model, self.MODEL_TYPE.value, percent=self._ramtorch_transformer_percent())
            if move_to_device and self.model is not None:
                self.model.to(self.accelerator.device, dtype=self.config.weight_dtype)

            self.configure_chunked_feed_forward()

            if self.config.gradient_checkpointing_interval is not None and self.config.gradient_checkpointing_interval > 1:
                if self.model is not None and hasattr(self.model, "set_gradient_checkpointing_interval"):
                    logger.info("Setting gradient checkpointing interval..")
                    self.unwrap_model(model=self.model).set_gradient_checkpointing_interval(
                        int(self.config.gradient_checkpointing_interval)
                    )
            gradient_checkpointing_segment_stride = getattr(self.config, "gradient_checkpointing_segment_stride", None)
            if gradient_checkpointing_segment_stride is not None:
                if self.model is not None and hasattr(self.model, "set_gradient_checkpointing_segment_stride"):
                    logger.info("Setting gradient checkpointing segment stride..")
                    self.unwrap_model(model=self.model).set_gradient_checkpointing_segment_stride(
                        int(gradient_checkpointing_segment_stride)
                    )
            self.fuse_qkv_projections()
            self.post_model_load_setup()
            return

        if not self._uses_combined_checkpoint():
            return super().load_model(move_to_device=move_to_device)

        if (
            getattr(self.config, "quantization_config", None) not in (None, "", "None")
            or getattr(self.config, "quantize_via", None) == "pipeline"
        ):
            raise ValueError(
                "Pipeline quantization is not supported for LTX-2 combined checkpoints. "
                "Convert the checkpoint to diffusers format or disable pipeline quantization."
            )

        ckpt_path = self._resolve_ltx2_checkpoint_path()
        logger.info("Loading LTX-2 transformer from combined checkpoint %s", ckpt_path)
        state_dict = load_ltx2_state_dict_from_checkpoint(ckpt_path, LTX2_TRANSFORMER_PREFIX)
        overrides = self._build_transformer_config_overrides()
        self.model = convert_ltx2_transformer(state_dict, version=self._resolve_ltx2_version(), config_overrides=overrides)

        unwrapped = self.unwrap_model(model=self.model)
        if self._module_has_meta_tensors(unwrapped):
            raise RuntimeError("LTX-2 transformer parameters remain on the meta device after loading.")

        if (
            self._ramtorch_enabled()
            and not self._ramtorch_base_deferred_until_after_quantization()
            and self.model is not None
        ):
            self._apply_ramtorch_layers(self.model, self.MODEL_TYPE.value, percent=self._ramtorch_transformer_percent())
        if move_to_device and self.model is not None:
            self.model.to(self.accelerator.device, dtype=self.config.weight_dtype)

        if self.connectors is None:
            connectors = convert_ltx2_connectors(state_dict, version=self._resolve_ltx2_version())
            if move_to_device:
                connectors.to(self.accelerator.device, dtype=self.config.weight_dtype)
            self.connectors = connectors
            if self.model is not None and getattr(self.model, "connectors", None) is None:
                self.model.connectors = connectors

        del state_dict

        self.configure_chunked_feed_forward()

        if self.config.gradient_checkpointing_interval is not None and self.config.gradient_checkpointing_interval > 1:
            if self.model is not None and hasattr(self.model, "set_gradient_checkpointing_interval"):
                logger.info("Setting gradient checkpointing interval..")
                self.unwrap_model(model=self.model).set_gradient_checkpointing_interval(
                    int(self.config.gradient_checkpointing_interval)
                )
        gradient_checkpointing_segment_stride = getattr(self.config, "gradient_checkpointing_segment_stride", None)
        if gradient_checkpointing_segment_stride is not None:
            if self.model is not None and hasattr(self.model, "set_gradient_checkpointing_segment_stride"):
                logger.info("Setting gradient checkpointing segment stride..")
                self.unwrap_model(model=self.model).set_gradient_checkpointing_segment_stride(
                    int(gradient_checkpointing_segment_stride)
                )
        self.fuse_qkv_projections()
        self.post_model_load_setup()

    def get_pipeline(self, pipeline_type: str = PipelineTypes.TEXT2IMG, load_base_model: bool = True):
        active_pipelines = getattr(self, "pipelines", {})
        if pipeline_type in active_pipelines:
            pipeline_instance = active_pipelines[pipeline_type]
            if self.model is not None:
                pipeline_model = getattr(pipeline_instance, self.MODEL_TYPE.value, None)
                model_for_pipeline = pipeline_model or self.model
                try:
                    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                    if not isinstance(model_for_pipeline, FSDP):
                        model_for_pipeline = self.unwrap_model(model=self.model)
                except Exception:
                    model_for_pipeline = self.unwrap_model(model=self.model)
                setattr(pipeline_instance, self.MODEL_TYPE.value, model_for_pipeline)
            return pipeline_instance

        if pipeline_type not in self.PIPELINE_CLASSES:
            raise NotImplementedError(f"Pipeline type {pipeline_type} not defined in {self.__class__.__name__}.")

        if load_base_model:
            if self.model is None:
                self.load_model(move_to_device=True)
            if self.vae is None:
                self.load_vae(move_to_device=True)
            if self.text_encoders is None:
                self.load_text_encoder(move_to_device=True)
            self._load_connectors(move_to_device=True)
            self._load_audio_vae(move_to_device=True)
            self._load_vocoder(move_to_device=True)

        text_encoder = self.text_encoders[0] if self.text_encoders else None
        tokenizer = self.tokenizers[0] if self.tokenizers else None
        transformer = self.model
        if transformer is not None:
            try:
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                if not isinstance(transformer, FSDP):
                    transformer = self.unwrap_model(model=self.model)
            except Exception:
                transformer = self.unwrap_model(model=self.model)

        pipeline_class = self.PIPELINE_CLASSES[pipeline_type]
        pipeline_instance = pipeline_class(
            scheduler=self._build_ltx2_scheduler(),
            vae=self.get_vae(),
            audio_vae=self.audio_vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            connectors=self.connectors,
            transformer=transformer,
            vocoder=self.vocoder,
        )
        self.pipelines[pipeline_type] = pipeline_instance
        return pipeline_instance

    def load_validation_models(self, pipeline=None, pipeline_type=None) -> None:
        self._load_audio_vae(move_to_device=True)
        self._load_vocoder(move_to_device=True)
        if pipeline is None:
            return
        if getattr(pipeline, "audio_vae", None) is None:
            pipeline.audio_vae = self.audio_vae
        if getattr(pipeline, "vocoder", None) is None:
            pipeline.vocoder = self.vocoder
        audio_vae = getattr(pipeline, "audio_vae", None)
        if audio_vae is None:
            return
        if hasattr(pipeline, "audio_vae_mel_compression_ratio"):
            pipeline.audio_vae_mel_compression_ratio = audio_vae.mel_compression_ratio
        if hasattr(pipeline, "audio_vae_temporal_compression_ratio"):
            pipeline.audio_vae_temporal_compression_ratio = audio_vae.temporal_compression_ratio
        if hasattr(pipeline, "audio_vae_sample_rate"):
            pipeline.audio_vae_sample_rate = audio_vae.config.sample_rate
        if hasattr(pipeline, "audio_hop_length"):
            pipeline.audio_hop_length = audio_vae.config.mel_hop_length

    def _ltx2_validation_mode(self) -> str:
        mode = getattr(self.config, "ltx2_validation_pipeline_mode", "trained-stage") or "trained-stage"
        mode = str(mode).strip().lower()
        if mode not in self.LTX2_VALIDATION_PIPELINE_MODES:
            raise ValueError(
                "ltx2_validation_pipeline_mode must be one of: " f"{', '.join(sorted(self.LTX2_VALIDATION_PIPELINE_MODES))}"
            )
        return mode

    def supports_multistage_validation(self) -> bool:
        return (
            self._ltx2_validation_mode() == "spatial-upscale"
            and not getattr(self.config, "validation_audio_only", False)
            and not getattr(self.config, "validation_using_datasets", False)
        )

    def validation_adapter_stage_aliases(self) -> Dict[str, set[str]]:
        return {
            "stage1": {"stage1", "stage_1", "1", "one"},
            "stage2": {"stage2", "stage_2", "2", "two"},
        }

    def _ltx2_validation_upsampler_path(self) -> str:
        model_or_path = (
            getattr(self.config, "ltx2_validation_spatial_upsampler_model", None) or self.DEFAULT_SPATIAL_UPSAMPLER_MODEL
        )
        filename = (
            getattr(self.config, "ltx2_validation_spatial_upsampler_filename", None)
            or self.DEFAULT_SPATIAL_UPSAMPLER_FILENAME
        )
        return resolve_ltx2_upsampler_path(model_or_path, filename, revision=getattr(self.config, "revision", None))

    def _ltx2_spatial_upsampler(self):
        if getattr(self, "_ltx2_validation_spatial_upsampler", None) is None:
            upsampler_path = self._ltx2_validation_upsampler_path()
            logger.info("Loading LTX-2 validation spatial upsampler from %s", upsampler_path)
            self._ltx2_validation_spatial_upsampler = load_ltx2_latent_upsampler(
                upsampler_path,
                device=self.accelerator.device,
                dtype=self.config.weight_dtype,
            )
        return self._ltx2_validation_spatial_upsampler

    def unload_validation_models(self) -> None:
        super().unload_validation_models()
        if hasattr(self, "_ltx2_validation_spatial_upsampler"):
            del self._ltx2_validation_spatial_upsampler

    def _ltx2_stage1_resolution(self, pipeline_kwargs: Dict[str, Any]) -> tuple[int, int]:
        width = int(pipeline_kwargs.get("width", 768))
        height = int(pipeline_kwargs.get("height", 512))
        if width % 64 != 0 or height % 64 != 0:
            raise ValueError(
                "LTX-2 spatial-upscale validation requires target width and height divisible by 64. "
                f"Received {width}x{height}."
            )
        stage1_width = width // 2
        stage1_height = height // 2
        return stage1_width, stage1_height

    def _ltx2_unpack_video_latents(self, pipeline, latents: torch.Tensor, width: int, height: int, num_frames: int):
        latent_num_frames = (int(num_frames) - 1) // pipeline.vae_temporal_compression_ratio + 1
        latent_height = int(height) // pipeline.vae_spatial_compression_ratio
        latent_width = int(width) // pipeline.vae_spatial_compression_ratio
        return pipeline._unpack_latents(
            latents,
            latent_num_frames,
            latent_height,
            latent_width,
            pipeline.transformer_spatial_patch_size,
            pipeline.transformer_temporal_patch_size,
        )

    def _ltx2_pack_video_latents(self, pipeline, latents: torch.Tensor) -> torch.Tensor:
        return pipeline._pack_latents(
            latents,
            pipeline.transformer_spatial_patch_size,
            pipeline.transformer_temporal_patch_size,
        )

    def run_multistage_validation(
        self,
        pipeline_kwargs: Dict[str, Any],
        pipeline_call: ValidationPipelineCall,
    ) -> Any:
        if "image" in pipeline_kwargs:
            raise ValueError(
                "LTX-2 spatial-upscale validation does not support image-conditioned validation yet. "
                "Disable ltx2_validation_pipeline_mode=spatial-upscale for dataset-driven validation."
            )
        stage1_width, stage1_height = self._ltx2_stage1_resolution(pipeline_kwargs)
        num_frames = int(pipeline_kwargs.get("num_frames", self.config.validation_num_video_frames or 125))
        stage2_width = int(pipeline_kwargs.get("width", stage1_width * 2))
        stage2_height = int(pipeline_kwargs.get("height", stage1_height * 2))

        stage1_kwargs = dict(pipeline_kwargs)
        stage1_kwargs.update(
            {
                "width": stage1_width,
                "height": stage1_height,
                "num_frames": num_frames,
                "output_type": "latent",
            }
        )
        logger.info(
            "Running LTX-2 validation stage 1 at %sx%s before spatial upscaling.",
            stage1_width,
            stage1_height,
        )
        stage1_result = pipeline_call(self.pipeline, stage1_kwargs, target_stage="stage1")
        video_latents = getattr(stage1_result, "frames", None)
        if video_latents is None:
            raise ValueError("LTX-2 spatial-upscale validation stage 1 did not return video latents.")

        stage2 = self.get_pipeline(PipelineTypes.TEXT2IMG, load_base_model=False)
        unpacked_latents = self._ltx2_unpack_video_latents(
            self.pipeline,
            video_latents,
            width=stage1_width,
            height=stage1_height,
            num_frames=num_frames,
        )
        upsampler = self._ltx2_spatial_upsampler()
        with torch.no_grad():
            upscaled_latents = upsample_ltx2_video_latents(
                unpacked_latents.to(device=self.accelerator.device, dtype=self.config.weight_dtype),
                vae=self.get_vae(),
                upsampler=upsampler,
            )
        stage2_video_latents = self._ltx2_pack_video_latents(stage2, upscaled_latents)
        stage2_sigmas = list(self.LTX2_STAGE2_SIGMAS)

        stage2_kwargs = dict(pipeline_kwargs)
        stage2_kwargs.pop("image", None)
        stage2_kwargs.update(
            {
                "width": stage2_width,
                "height": stage2_height,
                "num_frames": num_frames,
                "latents": stage2_video_latents,
                "audio_latents": getattr(stage1_result, "audio", None),
                "sigmas": stage2_sigmas,
                "num_inference_steps": len(stage2_sigmas),
                "latent_noise_scale": stage2_sigmas[0],
                "audio_latent_noise_scale": stage2_sigmas[0],
                "output_type": pipeline_kwargs.get("output_type", "pil"),
            }
        )
        logger.info(
            "Running LTX-2 validation stage 2 at %sx%s with spatially upscaled latents.",
            stage2_width,
            stage2_height,
        )
        return pipeline_call(stage2, stage2_kwargs, target_stage="stage2")

    def encode_cache_batch(self, vae, samples, metadata_entries: Optional[list] = None):
        if isinstance(vae, AutoencoderKLLTX2Audio):
            sample_rates = self._resolve_audio_sample_rates(metadata_entries, samples.shape[0])
            output = vae.encode_waveform(samples, sample_rates=sample_rates, return_dict=True)
            if hasattr(output, "latent_dist"):
                return output.latent_dist.mode()
            if hasattr(output, "sample"):
                return output.sample()
            return output
        return super().encode_cache_batch(vae, samples, metadata_entries=metadata_entries)

    def _resolve_audio_sample_rates(self, metadata_entries: Optional[list], batch_size: int) -> Sequence[int]:
        target_rate = getattr(self.audio_vae, "sample_rate", None)
        if target_rate is None:
            target_rate = getattr(getattr(self.audio_vae, "config", None), "sample_rate", 16000)
        resolved: list[int] = []
        for idx in range(batch_size):
            rate = None
            if metadata_entries and idx < len(metadata_entries):
                entry = metadata_entries[idx]
                metadata = entry.get("metadata") if isinstance(entry, dict) else None
                if isinstance(metadata, dict):
                    rate = metadata.get("sample_rate") or metadata.get("sampling_rate")
            if rate is None:
                rate = target_rate
            resolved.append(int(rate))
        return resolved

    def check_user_config(self):
        if self.config.aspect_bucket_alignment != 64:
            logger.warning(
                f"{self.NAME} requires an alignment value of 64px. Overriding the value of --aspect_bucket_alignment."
            )
            self.config.aspect_bucket_alignment = 64

        if self.config.prediction_type is not None:
            logger.warning(f"{self.NAME} does not support prediction type {self.config.prediction_type}.")

        if self.config.tokenizer_max_length is not None and self.config.tokenizer_max_length != 1024:
            logger.warning(f"-!- {self.NAME} supports a max length of 1024 tokens, --tokenizer_max_length is ignored -!-")
        self.config.tokenizer_max_length = 1024

        if self.config.framerate is None:
            self.config.framerate = 25
        validation_audio_only = bool(getattr(self.config, "validation_audio_only", False))
        validation_frames = getattr(self.config, "validation_num_video_frames", None)
        if not validation_audio_only and validation_frames is not None and validation_frames % 8 != 1:
            raise ValueError(
                f"{self.NAME} requires validation_num_video_frames to satisfy frames % 8 == 1 (e.g., 49, 57, 65, 73, 81). "
                f"Received {validation_frames}. Training videos are automatically adjusted, but validation frame "
                f"count must be configured correctly."
            )

    def update_pipeline_call_kwargs(self, pipeline_kwargs):
        pipeline_kwargs["num_frames"] = min(125, self.config.validation_num_video_frames or 125)
        pipeline_kwargs["frame_rate"] = self.config.framerate or 25
        audio_guidance = getattr(self.config, "ltx2_validation_audio_guidance", None)
        if audio_guidance is not None:
            pipeline_kwargs["audio_guidance_scale"] = float(audio_guidance)
        video_conditioning = self._ltx2_validation_video_conditioning()
        if video_conditioning:
            pipeline_kwargs["video_conditioning"] = video_conditioning
        if getattr(self.config, "validation_audio_only", False):
            pipeline_kwargs["audio_only"] = True
        conditioning = pipeline_kwargs.pop("_s2v_conditioning", None)
        if conditioning is not None:
            audio_path = conditioning.get("audio_path")
            if audio_path is not None:
                dataset = conditioning.get("audio_dataset")
                audio_latents = self._load_audio_latents_for_validation(audio_path, dataset=dataset)
                if audio_latents is not None:
                    pipeline_kwargs["audio_latents"] = audio_latents
        return pipeline_kwargs

    def _ltx2_validation_video_conditioning(self) -> Optional[list[tuple[str, float]]]:
        conditioning = getattr(self.config, "validation_ltx2_video_conditioning", None)
        if conditioning in (None, "", [], ()):
            return None
        if isinstance(conditioning, str):
            conditioning = json.loads(conditioning)
        if isinstance(conditioning, dict):
            conditioning = [conditioning]
        if not isinstance(conditioning, (list, tuple)):
            raise ValueError(
                "validation_ltx2_video_conditioning must be a JSON list of paths, [path, strength] pairs, "
                "or objects with path/video_path and optional strength."
            )

        resolved = []
        for entry in conditioning:
            strength = 1.0
            if isinstance(entry, str):
                path = entry
            elif isinstance(entry, dict):
                path = entry.get("path", entry.get("video_path"))
                strength = float(entry.get("strength", 1.0))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                path, strength = entry
                strength = float(strength)
            else:
                raise ValueError(
                    "Each validation_ltx2_video_conditioning entry must be a path, [path, strength] pair, "
                    "or object with path/video_path and optional strength."
                )
            if not path:
                raise ValueError("validation_ltx2_video_conditioning entry is missing path/video_path.")
            resolved.append((os.path.expanduser(str(path)), strength))
        return resolved

    def validation_audio_sample_rate(self) -> Optional[int]:
        vocoder = self.vocoder
        if vocoder is None:
            pipeline = self.pipelines.get(PipelineTypes.TEXT2IMG) or self.pipelines.get(PipelineTypes.IMG2VIDEO)
            vocoder = getattr(pipeline, "vocoder", None) if pipeline is not None else None
        if vocoder is None:
            return None
        return getattr(getattr(vocoder, "config", None), "output_sampling_rate", None)

    def requires_s2v_validation_inputs(self) -> bool:
        if not getattr(self.config, "validation_using_datasets", False):
            return False
        eval_ids = selected_dataset_ids(getattr(self.config, "eval_dataset_id", None))
        return any(
            dataset.audio_datasets
            for dataset_id, dataset in StateTracker.get_datasets("video", "eval").items()
            if not eval_ids or dataset_id in eval_ids
        )

    def _load_audio_latents_for_validation(self, audio_path: str, *, dataset=None) -> Optional[torch.Tensor]:
        if dataset is None:
            dataset = self._resolve_audio_dataset(audio_path)
        if dataset is None:
            raise ValueError(
                f"Unable to resolve audio backend for validation audio '{audio_path}'. "
                "Ensure the audio dataset is linked via s2v_datasets."
            )
        latents = dataset.vae_cache.retrieve_from_cache(audio_path)
        if isinstance(latents, dict):
            latents = latents.get("latents")
        if not torch.is_tensor(latents):
            raise ValueError(f"Expected audio latents to be a Tensor, got {type(latents)}.")
        return latents.to(device=self.accelerator.device, dtype=self.config.weight_dtype)

    def _resolve_audio_dataset(self, audio_path: str):
        path_abs = os.path.abspath(audio_path)
        for dataset in StateTracker.get_datasets("audio").values():
            root = dataset.config.get("instance_data_dir")
            if not root:
                continue
            try:
                root_abs = os.path.abspath(root)
                if os.path.commonpath([root_abs, path_abs]) == root_abs:
                    return dataset
            except ValueError:
                continue
        return None

    def _format_text_embedding(self, text_embedding: torch.Tensor):
        prompt_embeds, prompt_attention_mask, _, _ = text_embedding
        return {
            "prompt_embeds": prompt_embeds,
            "attention_masks": prompt_attention_mask,
        }

    def convert_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        prompt_embeds = text_embedding["prompt_embeds"]
        attention_masks = text_embedding["attention_masks"]

        if prompt_embeds.dim() == 2:
            prompt_embeds = prompt_embeds.unsqueeze(0)
        if attention_masks.dim() == 1:
            attention_masks = attention_masks.unsqueeze(0)

        return {
            "prompt_embeds": prompt_embeds,
            "prompt_attention_mask": attention_masks,
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        prompt_embeds = text_embedding["prompt_embeds"]
        attention_masks = text_embedding["attention_masks"]

        if prompt_embeds.dim() == 2:
            prompt_embeds = prompt_embeds.unsqueeze(0)
        if attention_masks.dim() == 1:
            attention_masks = attention_masks.unsqueeze(0)

        return {
            "negative_prompt_embeds": prompt_embeds,
            "negative_prompt_attention_mask": attention_masks,
        }

    def _encode_prompts(self, prompts: list, is_negative_prompt: bool = False):
        pipeline = self.pipelines.get(PipelineTypes.TEXT2IMG)
        if pipeline is None:
            pipeline = self.get_pipeline(PipelineTypes.TEXT2IMG, load_base_model=False)
        (
            prompt_embeds,
            prompt_attention_mask,
            negative_prompt_embeds,
            negative_prompt_attention_mask,
        ) = pipeline.encode_prompt(
            prompt=prompts,
            device=self.accelerator.device,
            max_sequence_length=self.config.tokenizer_max_length or 1024,
        )
        return (
            prompt_embeds,
            prompt_attention_mask,
            negative_prompt_embeds,
            negative_prompt_attention_mask,
        )

    def _extract_sigmas_1d(self, sigmas: torch.Tensor) -> torch.Tensor:
        if sigmas.dim() == 1:
            return sigmas
        return sigmas.view(sigmas.shape[0], -1)[:, 0]

    def _build_empty_audio_latents(self, batch: dict, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        self._load_audio_vae(move_to_device=True)
        if self.audio_vae is None:
            raise ValueError("Audio VAE is required to construct placeholder audio latents.")
        latent_channels = getattr(self.audio_vae.config, "latent_channels", None) or 8
        mel_bins = getattr(self.audio_vae.config, "mel_bins", None) or 64
        mel_compression = getattr(self.audio_vae, "mel_compression_ratio", 4)
        temporal_compression = getattr(self.audio_vae, "temporal_compression_ratio", 4)
        latent_mel_bins = mel_bins // mel_compression

        video_latents = batch.get("latents")
        if video_latents is None:
            raise ValueError("Cannot infer audio latent length without video latents.")
        latent_frames = int(video_latents.shape[2])
        temporal_ratio = getattr(self.get_vae(), "temporal_compression_ratio", 8)
        video_frames = int((latent_frames - 1) * temporal_ratio + 1)
        frame_rate = self.config.framerate or 25
        duration_s = video_frames / frame_rate
        sampling_rate = getattr(self.audio_vae.config, "sample_rate", 16000)
        hop_length = getattr(self.audio_vae.config, "mel_hop_length", 160)
        latents_per_second = float(sampling_rate) / float(hop_length) / float(temporal_compression)
        latent_length = max(1, round(duration_s * latents_per_second))
        shape = (video_latents.shape[0], latent_channels, latent_length, latent_mel_bins)
        return torch.zeros(shape, device=device, dtype=dtype)

    def _build_empty_video_latents(
        self,
        batch: dict,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Build zero video latents for audio-only training.
        Shape is derived from audio latent duration and configured resolution.
        """
        audio_latents = batch.get("audio_latent_batch")
        if audio_latents is None:
            raise ValueError("Cannot infer video latent shape without audio latents in audio-only mode.")

        self._load_audio_vae(move_to_device=True)
        if self.audio_vae is None:
            raise ValueError("Audio VAE is required to calculate video duration from audio latents.")

        # Calculate duration from audio latent length
        audio_latent_length = int(audio_latents.shape[2])
        sampling_rate = getattr(self.audio_vae.config, "sample_rate", 16000)
        hop_length = getattr(self.audio_vae.config, "mel_hop_length", 160)
        audio_temporal_compression = getattr(self.audio_vae, "temporal_compression_ratio", 4)
        latents_per_second = float(sampling_rate) / float(hop_length) / float(audio_temporal_compression)
        duration_s = audio_latent_length / latents_per_second

        # Calculate video frames from duration
        frame_rate = self.config.framerate or 25
        video_frames = max(1, int(duration_s * frame_rate))
        # Ensure frames satisfy LTX-2 constraint: frames % 8 == 1
        video_frames = self.adjust_video_frames(video_frames)

        # Calculate video latent shape. The LTX audio-only transformer skips the
        # video branch, so one placeholder token per latent frame is sufficient.
        video_temporal_ratio = getattr(self.get_vae(), "temporal_compression_ratio", 8)
        latent_frames = (video_frames - 1) // video_temporal_ratio + 1

        batch_size = audio_latents.shape[0]
        shape = (batch_size, self.LATENT_CHANNEL_COUNT, latent_frames, 1, 1)
        return torch.zeros(shape, device=device, dtype=dtype)

    def _calculate_expected_audio_latent_length(self, batch: dict) -> int:
        """
        Calculate the expected audio latent length based on video duration.
        This matches the upstream LTX-2 logic for duration matching.
        """
        self._load_audio_vae(move_to_device=True)
        if self.audio_vae is None:
            raise ValueError("Audio VAE is required to calculate expected audio latent length.")

        video_latents = batch.get("latents")
        if video_latents is None:
            raise ValueError("Cannot infer expected audio latent length without video latents.")

        # Calculate video duration from latent frames
        latent_frames = int(video_latents.shape[2])
        temporal_ratio = getattr(self.get_vae(), "temporal_compression_ratio", 8)
        video_frames = int((latent_frames - 1) * temporal_ratio + 1)
        frame_rate = self.config.framerate or 25
        duration_s = video_frames / frame_rate

        # Calculate expected audio latent length
        sampling_rate = getattr(self.audio_vae.config, "sample_rate", 16000)
        hop_length = getattr(self.audio_vae.config, "mel_hop_length", 160)
        temporal_compression = getattr(self.audio_vae, "temporal_compression_ratio", 4)
        latents_per_second = float(sampling_rate) / float(hop_length) / float(temporal_compression)
        expected_latent_length = max(1, round(duration_s * latents_per_second))

        return expected_latent_length

    def _adjust_audio_latent_duration(
        self, audio_latents: torch.Tensor, expected_length: int, actual_length: int
    ) -> torch.Tensor:
        """
        Adjust audio latent duration to match expected length by trimming or padding.
        Follows upstream LTX-2 approach for duration matching.
        """
        if actual_length > expected_length:
            # Trim to expected length
            logger.debug(f"Trimming audio latents from {actual_length} to {expected_length} frames to match video duration.")
            audio_latents = audio_latents[:, :, :expected_length, :]
        elif actual_length < expected_length:
            # Pad with zeros to expected length
            padding_length = expected_length - actual_length
            logger.warning(
                f"Padding audio latents from {actual_length} to {expected_length} frames "
                f"(+{padding_length} frames) to match video duration. "
                "This may indicate a mismatch between cached audio and video durations."
            )
            padding = torch.zeros(
                audio_latents.shape[0],
                audio_latents.shape[1],
                padding_length,
                audio_latents.shape[3],
                device=audio_latents.device,
                dtype=audio_latents.dtype,
            )
            audio_latents = torch.cat([audio_latents, padding], dim=2)

        return audio_latents

    def prepare_batch(self, batch: dict, state: dict) -> dict:
        """
        Override to handle audio-only mode before base class processing.

        For audio-only training, latent_batch is None because audio latents are in
        audio_latent_batch. We need to build empty video latents before the base class
        attempts to process them.
        """
        is_audio_only = batch.get("is_audio_only", False)
        audio_latents = batch.get("audio_latent_batch")

        if is_audio_only and batch.get("latent_batch") is None and audio_latents is not None:
            # Build empty video latents from audio latent dimensions
            target_device = self.accelerator.device
            target_dtype = self.config.weight_dtype
            video_latents = self._build_empty_video_latents(batch, target_device, target_dtype)
            batch["latent_batch"] = video_latents

        return super().prepare_batch(batch=batch, state=state)

    def prepare_batch_conditions(self, batch: dict, state: dict) -> dict:
        batch = super().prepare_batch_conditions(batch=batch, state=state)

        conditioning_latents = batch.get("conditioning_latents")
        conditioning_type = batch.get("conditioning_type")
        if isinstance(conditioning_latents, list):
            raise ValueError(
                "LTX-2 IC-LoRA requires a single conditioning latent tensor. "
                "Use reference_strict conditioning so reference videos align to one shape."
            )
        if conditioning_latents is not None and conditioning_type not in (None, "reference_strict", "reference_loose"):
            raise ValueError(
                f"Unsupported conditioning_type '{conditioning_type}' for LTX-2 IC-LoRA. "
                "Use reference_strict or reference_loose."
            )

        audio_latents = batch.get("audio_latent_batch")
        audio_mask = batch.get("audio_latent_mask")
        video_mask = batch.get("video_latent_mask")
        target_device = self.accelerator.device
        target_dtype = self.config.weight_dtype

        # Check for audio-only mode: audio latents present but video latents are zeros/masked
        is_audio_only = batch.get("is_audio_only", False)
        if is_audio_only and audio_latents is not None:
            # Audio-only mode: build empty video latents from audio duration
            if batch.get("latents") is None:
                video_latents = self._build_empty_video_latents(batch, target_device, target_dtype)
                batch["latents"] = video_latents
                batch["noisy_latents"] = video_latents.clone()
                batch["noise"] = torch.zeros_like(video_latents)
                batch["input_noise"] = torch.zeros_like(video_latents)
            if video_mask is None:
                video_mask = torch.zeros(audio_latents.shape[0], device=target_device, dtype=torch.float32)
                batch["video_latent_mask"] = video_mask
            if not self._warned_missing_video and _get_rank() == 0:
                logger.info(
                    "LTX-2 audio-only mode: using zero video latents and masking video loss. "
                    "Only audio generation will be trained."
                )
                self._warned_missing_video = True

        if audio_latents is None:
            audio_latents = self._build_empty_audio_latents(batch, target_device, torch.float32)
            if audio_mask is None:
                audio_mask = torch.zeros(audio_latents.shape[0], device=target_device, dtype=torch.float32)
            if not self._warned_missing_audio and _get_rank() == 0:
                logger.warning(
                    "LTX-2 received no audio latents for this batch; using zeros and masking audio loss. "
                    "Provide s2v_datasets with cached audio latents to train audio generation."
                )
                self._warned_missing_audio = True
        else:
            if isinstance(audio_latents, dict):
                audio_latents = audio_latents.get("latents")
            if not torch.is_tensor(audio_latents):
                raise ValueError(f"Expected audio latents to be a Tensor, got {type(audio_latents)}.")
            audio_latents = audio_latents.to(device=target_device, dtype=torch.float32)

            # Validate and adjust audio latent duration to match video
            expected_latent_length = self._calculate_expected_audio_latent_length(batch)
            actual_latent_length = audio_latents.shape[2]

            if actual_latent_length != expected_latent_length:
                audio_latents = self._adjust_audio_latent_duration(
                    audio_latents, expected_latent_length, actual_latent_length
                )

        if audio_mask is None:
            audio_mask = torch.ones(audio_latents.shape[0], device=target_device, dtype=torch.float32)
        else:
            audio_mask = audio_mask.to(device=target_device, dtype=torch.float32)

        if audio_latents.ndim != 4:
            raise ValueError(f"Expected audio latents to have shape [B, C, L, M], got {audio_latents.shape}.")

        audio_noise = torch.randn_like(audio_latents)
        audio_input_noise = audio_noise
        if self.config.input_perturbation != 0 and (
            not getattr(self.config, "input_perturbation_steps", None)
            or state.get("global_step", 0) < self.config.input_perturbation_steps
        ):
            input_perturbation = self.config.input_perturbation
            if getattr(self.config, "input_perturbation_steps", None):
                input_perturbation *= 1.0 - (state.get("global_step", 0) / self.config.input_perturbation_steps)
            audio_input_noise = audio_noise + input_perturbation * torch.randn_like(audio_latents)

        if self.PREDICTION_TYPE is PredictionTypes.FLOW_MATCHING:
            audio_sigmas = batch.get("audio_sigmas")
            if audio_sigmas is None:
                sigmas_1d = self._extract_sigmas_1d(batch["sigmas"]).to(dtype=torch.float32)
                audio_sigmas = sigmas_1d.view(sigmas_1d.shape[0], *([1] * (audio_latents.ndim - 1)))
            else:
                audio_sigmas = audio_sigmas.to(device=target_device, dtype=torch.float32)
                if audio_sigmas.ndim == 1:
                    audio_sigmas = audio_sigmas.view(audio_sigmas.shape[0], *([1] * (audio_latents.ndim - 1)))
            batch["audio_sigmas"] = audio_sigmas
            audio_interpolation_sigmas = audio_sigmas
            if self._mixflow_enabled():
                interpolation_sigmas = batch["mixflow_interpolation_sigmas"]
                audio_interpolation_sigmas = self._expand_sigma_values(interpolation_sigmas, audio_latents)
                batch["audio_mixflow_interpolation_sigmas"] = interpolation_sigmas
            audio_noisy = (1 - audio_interpolation_sigmas) * audio_latents + audio_interpolation_sigmas * audio_input_noise

            teacher_audio_sigmas = batch.get("crepa_teacher_audio_sigmas")
            if teacher_audio_sigmas is not None:
                teacher_audio_sigmas = teacher_audio_sigmas.to(device=target_device, dtype=torch.float32)
                if teacher_audio_sigmas.ndim == 1:
                    teacher_audio_sigmas = teacher_audio_sigmas.view(
                        teacher_audio_sigmas.shape[0], *([1] * (audio_latents.ndim - 1))
                    )
                batch["crepa_teacher_audio_sigmas"] = teacher_audio_sigmas
                batch["crepa_teacher_audio_noisy_latents"] = (
                    1 - teacher_audio_sigmas
                ) * audio_latents + teacher_audio_sigmas * audio_input_noise
        else:
            audio_noisy = self.noise_schedule.add_noise(
                audio_latents.float(),
                audio_input_noise.float(),
                batch["timesteps"],
            )

        batch["audio_latents"] = audio_latents
        batch["audio_latent_mask"] = audio_mask
        batch["audio_noise"] = audio_noise
        audio_timesteps = batch.get("audio_timesteps")
        if audio_timesteps is None:
            audio_timesteps = batch["timesteps"]
            if audio_timesteps.ndim != 1:
                audio_timesteps = audio_timesteps.view(audio_timesteps.shape[0], -1)[:, 0]
        batch["audio_timesteps"] = audio_timesteps.to(device=target_device, dtype=torch.float32)
        batch["audio_noisy_latents"] = audio_noisy.to(device=target_device, dtype=target_dtype)

        return batch

    def _prepare_force_keep_mask(self, latents: torch.Tensor, mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """
        Validate and reshape the optional force_keep_mask to match token count for TREAD routing.
        """
        if mask is None:
            return None

        patch_size = getattr(self.unwrap_model(self.model).config, "patch_size", 1)
        patch_size_t = getattr(self.unwrap_model(self.model).config, "patch_size_t", 1)
        if not isinstance(patch_size, int) or not isinstance(patch_size_t, int):
            raise ValueError(f"Unexpected patch_size values: {patch_size}, {patch_size_t}")

        tokens_expected = (
            (latents.shape[2] // patch_size_t) * (latents.shape[3] // patch_size) * (latents.shape[4] // patch_size)
        )

        if mask.dim() > 2:
            mask = mask.view(mask.shape[0], -1)

        if mask.numel() == mask.shape[0] * tokens_expected and mask.shape[1] != tokens_expected:
            mask = mask.view(mask.shape[0], tokens_expected)

        if mask.shape[1] != tokens_expected:
            raise ValueError(
                f"force_keep_mask length {mask.shape[1]} does not match expected token count {tokens_expected} "
                f"for patch_size {patch_size}/{patch_size_t}."
            )

        return mask.to(device=latents.device, dtype=torch.bool)

    def _normalize_audio_visual_timesteps(
        self,
        raw_timesteps,
        *,
        batch_size: int,
        sequence_length: int,
        device: torch.device,
        dtype: torch.dtype,
        name: str,
    ) -> torch.Tensor:
        if not torch.is_tensor(raw_timesteps):
            raw_timesteps = torch.tensor(raw_timesteps, device=device, dtype=dtype)
        else:
            raw_timesteps = raw_timesteps.to(device=device, dtype=dtype)

        if raw_timesteps.ndim == 0:
            return raw_timesteps.expand(batch_size)
        if raw_timesteps.ndim == 1:
            if raw_timesteps.shape[0] == 1:
                return raw_timesteps.expand(batch_size)
            if raw_timesteps.shape[0] == batch_size:
                return raw_timesteps
            raise ValueError(
                f"LTX-2 expected 1 {name} timestep or {batch_size} per-batch {name} timesteps, got {raw_timesteps.shape[0]}."
            )
        if raw_timesteps.ndim == 2:
            if raw_timesteps.shape[1] != sequence_length:
                raise ValueError(
                    f"LTX-2 expected tokenwise {name} timesteps with sequence length {sequence_length}, got {raw_timesteps.shape[1]}."
                )
            if raw_timesteps.shape[0] == 1:
                return raw_timesteps.expand(batch_size, -1)
            if raw_timesteps.shape[0] == batch_size:
                return raw_timesteps
            raise ValueError(
                f"LTX-2 expected tokenwise {name} timesteps for batch size {batch_size}, got {raw_timesteps.shape[0]}."
            )
        raise ValueError(
            f"LTX-2 expected a scalar, 1D batch tensor, or 2D tokenwise {name} tensor, got shape {tuple(raw_timesteps.shape)}."
        )

    @staticmethod
    def _ltx2_temporal_condition_mask(
        *,
        batch_size: int,
        sequence_length: int,
        post_patch_height: int,
        post_patch_width: int,
        num_frames: int,
        from_end: bool,
        device: torch.device,
    ) -> torch.Tensor:
        tokens_per_frame = post_patch_height * post_patch_width
        num_tokens = num_frames * tokens_per_frame
        if num_tokens > sequence_length:
            raise ValueError(
                f"LTX-2 temporal conditioning requested {num_tokens} tokens, but target has {sequence_length} tokens."
            )
        mask = torch.zeros(batch_size, sequence_length, device=device, dtype=torch.float32)
        if num_tokens == 0:
            return mask
        if from_end:
            mask[:, -num_tokens:] = 1.0
        else:
            mask[:, :num_tokens] = 1.0
        return mask

    @staticmethod
    def _ltx2_spatial_condition_mask(
        *,
        batch_size: int,
        sequence_length: int,
        post_patch_frames: int,
        post_patch_height: int,
        post_patch_width: int,
        region: Sequence[int | float],
        device: torch.device,
    ) -> torch.Tensor:
        if len(region) != 4:
            raise ValueError(f"LTX-2 spatial_crop conditioning requires [y1, x1, y2, x2], got {region}.")
        y1, x1, y2, x2 = (int(v) for v in region)
        y1 = max(0, min(y1, post_patch_height))
        y2 = max(0, min(y2, post_patch_height))
        x1 = max(0, min(x1, post_patch_width))
        x2 = max(0, min(x2, post_patch_width))
        if y2 < y1 or x2 < x1:
            raise ValueError(f"LTX-2 spatial_crop region must be ordered [y1, x1, y2, x2], got {region}.")
        spatial = torch.zeros(post_patch_height, post_patch_width, device=device, dtype=torch.float32)
        spatial[y1:y2, x1:x2] = 1.0
        mask = spatial.flatten().repeat(post_patch_frames).unsqueeze(0).expand(batch_size, -1)
        if mask.shape[1] != sequence_length:
            raise ValueError(f"LTX-2 spatial conditioning produced {mask.shape[1]} tokens, expected {sequence_length}.")
        return mask

    @staticmethod
    def _ltx2_mask_condition_mask(
        mask: torch.Tensor,
        *,
        batch_size: int,
        post_patch_frames: int,
        post_patch_height: int,
        post_patch_width: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = mask.to(device=device, dtype=torch.float32)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.ndim == 4:
            if mask.shape[1] != 1:
                mask = mask[:, :1]
            mask = mask / 2 + 0.5 if mask.min() < 0 else mask
            mask = F.interpolate(mask, size=(post_patch_height, post_patch_width), mode="area")
            mask = mask.unsqueeze(2).expand(-1, -1, post_patch_frames, -1, -1)
        elif mask.ndim == 5:
            if mask.shape[1] != 1:
                mask = mask[:, :1]
            mask = mask / 2 + 0.5 if mask.min() < 0 else mask
            mask = F.interpolate(mask, size=(post_patch_frames, post_patch_height, post_patch_width), mode="nearest")
        else:
            raise ValueError(
                f"LTX-2 mask conditioning expects mask tensor [B,H,W], [B,C,H,W], or [B,C,F,H,W], got {tuple(mask.shape)}."
            )
        if mask.shape[0] == 1 and batch_size != 1:
            mask = mask.expand(batch_size, -1, -1, -1, -1)
        if mask.shape[0] != batch_size:
            raise ValueError(f"LTX-2 mask conditioning batch {mask.shape[0]} does not match target batch {batch_size}.")
        return (mask[:, 0] > 0.5).flatten(1).to(torch.float32)

    def _ltx2_intrinsic_condition_specs(self) -> list[dict]:
        config_values = vars(self.config)
        specs = config_values.get("ltx2_intrinsic_conditioning", None)
        if specs is None:
            specs = []
        elif isinstance(specs, str):
            specs = json.loads(specs)
        elif isinstance(specs, dict):
            specs = [specs]
        else:
            specs = list(specs)

        aliases = (
            ("first_frame", "ltx2_first_frame_conditioning_probability", {}),
            ("prefix", "ltx2_prefix_conditioning_probability", {"temporal_boundary": "ltx2_prefix_conditioning_frames"}),
            ("suffix", "ltx2_suffix_conditioning_probability", {"temporal_boundary": "ltx2_suffix_conditioning_frames"}),
            ("mask", "ltx2_mask_conditioning_probability", {}),
        )
        for cond_type, probability_attr, extra_attrs in aliases:
            probability = float(config_values.get(probability_attr, 0.0) or 0.0)
            if probability <= 0:
                continue
            spec = {"type": cond_type, "probability": probability}
            for key, attr in extra_attrs.items():
                value = config_values.get(attr, None)
                if value is not None:
                    spec[key] = value
            specs.append(spec)
        return specs

    def _apply_ltx2_intrinsic_conditioning(
        self,
        *,
        packed_noisy: torch.Tensor,
        packed_clean: torch.Tensor,
        target_timesteps: torch.Tensor,
        prepared_batch: dict,
        num_frames: int,
        height: int,
        width: int,
        patch_size: int,
        patch_size_t: int,
        specs: Optional[list[dict]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        specs = self._ltx2_intrinsic_condition_specs() if specs is None else specs
        if not specs:
            return packed_noisy, target_timesteps, None

        batch_size, sequence_length, _ = packed_noisy.shape
        post_patch_frames = num_frames // patch_size_t
        post_patch_height = height // patch_size
        post_patch_width = width // patch_size
        loss_mask = torch.ones(batch_size, sequence_length, device=packed_noisy.device, dtype=torch.bool)

        for spec in specs:
            cond_type = spec.get("type")
            probability = float(spec.get("probability", 1.0))
            if probability <= 0:
                continue
            apply_per_sample = torch.rand(batch_size, device=packed_noisy.device) < probability
            if not apply_per_sample.any():
                continue

            if cond_type == "first_frame":
                mask = self._ltx2_temporal_condition_mask(
                    batch_size=batch_size,
                    sequence_length=sequence_length,
                    post_patch_height=post_patch_height,
                    post_patch_width=post_patch_width,
                    num_frames=1,
                    from_end=False,
                    device=packed_noisy.device,
                )
            elif cond_type == "prefix":
                boundary = int(spec.get("temporal_boundary", spec.get("num_frames", 1)))
                mask = self._ltx2_temporal_condition_mask(
                    batch_size=batch_size,
                    sequence_length=sequence_length,
                    post_patch_height=post_patch_height,
                    post_patch_width=post_patch_width,
                    num_frames=boundary,
                    from_end=False,
                    device=packed_noisy.device,
                )
            elif cond_type == "suffix":
                boundary = int(spec.get("temporal_boundary", spec.get("num_frames", 1)))
                mask = self._ltx2_temporal_condition_mask(
                    batch_size=batch_size,
                    sequence_length=sequence_length,
                    post_patch_height=post_patch_height,
                    post_patch_width=post_patch_width,
                    num_frames=boundary,
                    from_end=True,
                    device=packed_noisy.device,
                )
            elif cond_type == "spatial_crop":
                mask = self._ltx2_spatial_condition_mask(
                    batch_size=batch_size,
                    sequence_length=sequence_length,
                    post_patch_frames=post_patch_frames,
                    post_patch_height=post_patch_height,
                    post_patch_width=post_patch_width,
                    region=spec.get("spatial_region", spec.get("region", (0, 0, 0, 0))),
                    device=packed_noisy.device,
                )
            elif cond_type == "mask":
                mask_key = spec.get("mask_key", "conditioning_pixel_values")
                raw_mask = prepared_batch.get(mask_key)
                if raw_mask is None:
                    raise ValueError(f"LTX-2 mask conditioning requested but prepared_batch['{mask_key}'] is missing.")
                mask = self._ltx2_mask_condition_mask(
                    raw_mask,
                    batch_size=batch_size,
                    post_patch_frames=post_patch_frames,
                    post_patch_height=post_patch_height,
                    post_patch_width=post_patch_width,
                    device=packed_noisy.device,
                )
            else:
                raise ValueError(f"Unsupported LTX-2 intrinsic conditioning type: {cond_type}.")

            mask = mask * apply_per_sample.view(-1, 1).to(mask.dtype)
            packed_noisy = mask.unsqueeze(-1) * packed_clean + (1.0 - mask.unsqueeze(-1)) * packed_noisy
            target_timesteps = (1.0 - mask) * target_timesteps
            loss_mask = loss_mask & (mask == 0)

        return packed_noisy, target_timesteps, loss_mask

    @staticmethod
    def _infer_ltx2_reference_spatial_scale(
        *,
        ref_height: int,
        ref_width: int,
        target_height: int,
        target_width: int,
    ) -> int:
        if ref_height == target_height and ref_width == target_width:
            return 1
        if ref_height <= 0 or ref_width <= 0 or target_height % ref_height != 0 or target_width % ref_width != 0:
            raise ValueError(
                f"LTX-2 reference dimensions {ref_height}x{ref_width} must evenly divide target {target_height}x{target_width}."
            )
        scale_h = target_height // ref_height
        scale_w = target_width // ref_width
        if scale_h != scale_w:
            raise ValueError(f"LTX-2 reference scale must be uniform, got height scale {scale_h} and width scale {scale_w}.")
        if scale_h < 1:
            raise ValueError(f"LTX-2 reference scale must be >= 1, got {scale_h}.")
        return scale_h

    def _scale_ltx2_reference_coords(
        self,
        *,
        ref_coords: torch.Tensor,
        target_coords: torch.Tensor,
        ref_height: int,
        ref_width: int,
        target_height: int,
        target_width: int,
    ) -> torch.Tensor:
        spatial_scale = getattr(self.config, "ltx2_reference_spatial_scale_factor", None)
        if spatial_scale is None:
            spatial_scale = self._infer_ltx2_reference_spatial_scale(
                ref_height=ref_height,
                ref_width=ref_width,
                target_height=target_height,
                target_width=target_width,
            )
        spatial_scale = int(spatial_scale)
        temporal_scale = int(getattr(self.config, "ltx2_reference_temporal_scale_factor", 1) or 1)
        if spatial_scale == 1 and temporal_scale == 1:
            return ref_coords
        ref_coords = ref_coords.clone()
        if temporal_scale != 1:
            target_first_patch_end = target_coords[:, 0, 0:1, 1:2]
            ref_coords[:, 0, ...] = torch.clamp(
                ref_coords[:, 0, ...] - (temporal_scale - 1) * target_first_patch_end,
                min=0,
            )
        if spatial_scale != 1:
            ref_coords[:, 1, ...] *= spatial_scale
            ref_coords[:, 2, ...] *= spatial_scale
        return ref_coords

    def _ltx2_transformer_module(self):
        transformer = self.model
        if hasattr(self, "accelerator"):
            transformer = self.unwrap_model(model=self.model)
        modules = getattr(transformer, "_modules", None)
        while isinstance(modules, dict) and "module" in modules:
            transformer = modules["module"]
            modules = getattr(transformer, "_modules", None)
        return transformer

    def _repeat_xm_candidate_value(self, value, candidate_count: int, batch_size: int):
        if torch.is_tensor(value):
            if value.ndim == 0 or value.shape[0] != batch_size:
                return value
            return self._repeat_xm_candidate_tensor(value, candidate_count)
        if isinstance(value, dict):
            return {key: self._repeat_xm_candidate_value(item, candidate_count, batch_size) for key, item in value.items()}
        if is_dataclass(value) and not isinstance(value, type):
            replacements = {
                field.name: self._repeat_xm_candidate_value(getattr(value, field.name), candidate_count, batch_size)
                for field in fields(value)
            }
            return replace(value, **replacements)
        if isinstance(value, list):
            if len(value) == batch_size:
                return list(value) * candidate_count
            return [self._repeat_xm_candidate_value(item, candidate_count, batch_size) for item in value]
        if isinstance(value, tuple):
            if len(value) == batch_size:
                return tuple(list(value) * candidate_count)
            return tuple(self._repeat_xm_candidate_value(item, candidate_count, batch_size) for item in value)
        return value

    def _prepare_xm_noise_candidates(self, prepared_batch: dict) -> dict:
        xm_config = self.xm_config
        candidate_count = xm_config.candidate_count
        latents = prepared_batch.get("latents")
        audio_latents = prepared_batch.get("audio_latents")
        timesteps = prepared_batch.get("timesteps")
        sigmas = prepared_batch.get("sigmas")
        if (
            not torch.is_tensor(latents)
            or not torch.is_tensor(audio_latents)
            or not torch.is_tensor(timesteps)
            or not torch.is_tensor(sigmas)
        ):
            raise ValueError(
                "LTXVideo2 XM noise-candidate training requires latents, audio_latents, timesteps, and sigmas tensors."
            )
        if "noisy_latents" not in prepared_batch or "audio_noisy_latents" not in prepared_batch:
            raise ValueError("LTXVideo2 XM noise-candidate training requires prepared video and audio noisy latents.")
        if prepared_batch.get("target") is not None:
            raise ValueError("LTXVideo2 XM noise-candidate training cannot be used with an explicit prepared target.")
        if prepared_batch.get("is_audio_only", False):
            raise ValueError("LTXVideo2 XM noise-candidate training does not support audio-only batches.")

        batch_size = latents.shape[0]
        expanded_batch = {
            key: self._repeat_xm_candidate_value(value, candidate_count, batch_size) for key, value in prepared_batch.items()
        }
        expanded_latents = expanded_batch["latents"]
        candidate_noise = torch.randn_like(expanded_latents)
        sigma_source = expanded_batch.get("mixflow_interpolation_sigmas")
        if sigma_source is None:
            sigma_source = expanded_batch["sigmas"]
        if not torch.is_tensor(sigma_source):
            raise ValueError("LTXVideo2 XM noise-candidate training requires tensor sigmas for video interpolation.")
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

        expanded_audio_latents = expanded_batch["audio_latents"]
        candidate_audio_noise = torch.randn_like(expanded_audio_latents)
        audio_sigma_source = expanded_batch.get("audio_mixflow_interpolation_sigmas")
        if audio_sigma_source is None:
            audio_sigma_source = expanded_batch.get("audio_sigmas")
        if audio_sigma_source is None:
            audio_sigma_source = expanded_batch["sigmas"]
        if not torch.is_tensor(audio_sigma_source):
            raise ValueError("LTXVideo2 XM noise-candidate training requires tensor sigmas for audio interpolation.")
        audio_interpolation_grid = self._expand_sigma_values(audio_sigma_source, expanded_audio_latents)
        expanded_batch["audio_noise"] = candidate_audio_noise
        expanded_batch["audio_noisy_latents"] = (
            1.0 - audio_interpolation_grid
        ) * expanded_audio_latents + audio_interpolation_grid * candidate_audio_noise
        expanded_batch["xm_candidate_count"] = candidate_count
        expanded_batch["xm_original_batch_size"] = batch_size

        prepared_batch.clear()
        prepared_batch.update(expanded_batch)
        return prepared_batch

    def model_predict(self, prepared_batch):
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch)

        noisy_latents = prepared_batch["noisy_latents"]
        if noisy_latents.shape[1] != self.LATENT_CHANNEL_COUNT:
            raise ValueError(
                "LTX-2 requires 128-channel video latents. Ensure the VAE cache matches the LTX-2 video autoencoder."
            )
        audio_noisy = prepared_batch.get("audio_noisy_latents")
        if audio_noisy is None:
            raise ValueError("LTX-2 requires audio latents for training.")
        conditioning_latents = prepared_batch.get("conditioning_latents")
        conditioning_type = prepared_batch.get("conditioning_type")
        video_mask = prepared_batch.get("video_latent_mask")
        is_audio_only = bool(prepared_batch.get("is_audio_only", False))
        if video_mask is not None and torch.all(video_mask == 0):
            is_audio_only = True

        if is_audio_only:
            if conditioning_latents is not None:
                raise ValueError("Audio-only mode does not support IC-LoRA conditioning latents.")
            if prepared_batch.get("force_keep_mask") is not None:
                raise ValueError("Audio-only mode does not support force_keep_mask.")
            tread_config = getattr(self.config, "tread_config", None) or {}
            if isinstance(tread_config, dict) and tread_config.get("routes"):
                raise ValueError("Audio-only mode does not support TREAD routing.")
            crepa = getattr(self, "crepa_regularizer", None)
            if crepa is not None and crepa.wants_hidden_states():
                raise ValueError("Audio-only mode does not support CREPA hidden-state capture.")
        if conditioning_latents is not None:
            if isinstance(conditioning_latents, list):
                raise ValueError(
                    "LTX-2 IC-LoRA expects a single conditioning latent tensor. "
                    "Use reference_strict conditioning so all reference videos align to one shape."
                )
            if conditioning_type not in (None, "reference_strict", "reference_loose"):
                raise ValueError(
                    f"Unsupported conditioning_type '{conditioning_type}' for LTX-2 IC-LoRA. "
                    "Use reference_strict or reference_loose."
                )

        self._load_connectors(move_to_device=True)
        if self.connectors is None:
            raise ValueError("LTX-2 text connectors failed to load.")

        num_frames = noisy_latents.shape[2]
        height = noisy_latents.shape[3]
        width = noisy_latents.shape[4]
        transformer = self._ltx2_transformer_module()
        patch_size = getattr(transformer.config, "patch_size", 1)
        patch_size_t = getattr(transformer.config, "patch_size_t", 1)

        packed_target_noisy = pack_ltx2_latents(noisy_latents, patch_size, patch_size_t).to(self.config.weight_dtype)
        target_timesteps = self._normalize_audio_visual_timesteps(
            prepared_batch["timesteps"],
            batch_size=packed_target_noisy.shape[0],
            sequence_length=packed_target_noisy.shape[1],
            device=packed_target_noisy.device,
            dtype=packed_target_noisy.dtype,
            name="video",
        )
        if target_timesteps.ndim == 1:
            target_timesteps = target_timesteps[:, None].expand(target_timesteps.shape[0], packed_target_noisy.shape[1])
        intrinsic_specs = self._ltx2_intrinsic_condition_specs()
        video_loss_mask = None
        if intrinsic_specs:
            if "latents" not in prepared_batch:
                raise ValueError("LTX-2 intrinsic conditioning requires clean target latents in prepared_batch['latents'].")
            packed_target_clean = pack_ltx2_latents(
                prepared_batch["latents"].to(device=noisy_latents.device, dtype=noisy_latents.dtype),
                patch_size,
                patch_size_t,
            ).to(self.config.weight_dtype)
            packed_target_noisy, target_timesteps, video_loss_mask = self._apply_ltx2_intrinsic_conditioning(
                packed_noisy=packed_target_noisy,
                packed_clean=packed_target_clean,
                target_timesteps=target_timesteps,
                prepared_batch=prepared_batch,
                num_frames=num_frames,
                height=height,
                width=width,
                patch_size=patch_size,
                patch_size_t=patch_size_t,
                specs=intrinsic_specs,
            )
        prepared_batch["video_loss_mask"] = video_loss_mask
        packed_noisy = packed_target_noisy
        combined_timesteps = target_timesteps
        combined_video_coords = None
        ref_seq_len = 0
        if conditioning_latents is not None:
            if conditioning_latents.ndim != 5:
                raise ValueError(
                    f"LTX-2 IC-LoRA conditioning latents must be 5D [B, C, F, H, W], got {conditioning_latents.shape}."
                )
            if conditioning_latents.shape[1] != noisy_latents.shape[1]:
                raise ValueError(
                    "LTX-2 IC-LoRA conditioning latents must match target latent channels. "
                    f"Got {conditioning_latents.shape[1]} vs {noisy_latents.shape[1]}."
                )
            conditioning_latents = conditioning_latents.to(device=noisy_latents.device, dtype=noisy_latents.dtype)
            ref_frames = conditioning_latents.shape[2]
            ref_height = conditioning_latents.shape[3]
            ref_width = conditioning_latents.shape[4]
            packed_ref = pack_ltx2_latents(conditioning_latents, patch_size, patch_size_t).to(self.config.weight_dtype)
            ref_seq_len = packed_ref.shape[1]
            packed_noisy = torch.cat([packed_ref, packed_target_noisy], dim=1)

            ref_timesteps = torch.zeros(
                target_timesteps.shape[0],
                ref_seq_len,
                device=target_timesteps.device,
                dtype=target_timesteps.dtype,
            )
            combined_timesteps = torch.cat([ref_timesteps, target_timesteps], dim=1)

            if getattr(transformer, "rope", None) is not None:
                fps = self.config.framerate or 25
                ref_coords = transformer.rope.prepare_video_coords(
                    packed_noisy.shape[0],
                    ref_frames,
                    ref_height,
                    ref_width,
                    packed_noisy.device,
                    fps=fps,
                )
                target_coords = transformer.rope.prepare_video_coords(
                    packed_noisy.shape[0],
                    num_frames,
                    height,
                    width,
                    packed_noisy.device,
                    fps=fps,
                )
                ref_coords = self._scale_ltx2_reference_coords(
                    ref_coords=ref_coords,
                    target_coords=target_coords,
                    ref_height=ref_height,
                    ref_width=ref_width,
                    target_height=height,
                    target_width=width,
                )
                combined_video_coords = torch.cat([ref_coords, target_coords], dim=2)

        audio_latents = prepared_batch["audio_latents"]
        audio_num_frames = audio_latents.shape[2]
        audio_mel_bins = audio_latents.shape[3]
        packed_audio_noisy = pack_ltx2_audio_latents(audio_noisy).to(self.config.weight_dtype)
        transformer_audio_num_frames = audio_num_frames
        cp_size = int(getattr(self.config, "context_parallel_size", 1) or 1)
        cp_strategy = str(getattr(self.config, "context_parallel_comm_strategy", "allgather") or "allgather").lower()
        packed_audio_noisy, transformer_audio_num_frames = _pad_ltx2_audio_sequence_for_cp(
            packed_audio_noisy,
            transformer_audio_num_frames,
            cp_size,
            cp_strategy,
        )

        encoder_hidden_states = prepared_batch["encoder_hidden_states"]
        encoder_attention_mask = prepared_batch.get("encoder_attention_mask")
        if encoder_attention_mask is None:
            encoder_attention_mask = torch.ones(
                encoder_hidden_states.shape[:2],
                device=encoder_hidden_states.device,
                dtype=torch.float32,
            )
        additive_attention_mask = (1 - encoder_attention_mask.to(encoder_hidden_states.dtype)) * -1000000.0
        connector_video_embeds, connector_audio_embeds, connector_attention_mask = self.connectors(
            encoder_hidden_states,
            additive_attention_mask,
            additive_mask=True,
        )
        connector_video_attention_mask = _align_ltx2_connector_attention_mask(
            connector_attention_mask, connector_video_embeds.shape[1]
        )
        connector_audio_attention_mask = _align_ltx2_connector_attention_mask(
            connector_attention_mask, connector_audio_embeds.shape[1]
        )

        force_keep_mask = None
        raw_force_keep = prepared_batch.get("force_keep_mask")
        if raw_force_keep is not None and getattr(self.config, "tread_config", None):
            force_keep_mask = self._prepare_force_keep_mask(noisy_latents, raw_force_keep)
            if ref_seq_len:
                ref_keep = torch.ones(
                    force_keep_mask.shape[0],
                    ref_seq_len,
                    device=force_keep_mask.device,
                    dtype=force_keep_mask.dtype,
                )
                force_keep_mask = torch.cat([ref_keep, force_keep_mask], dim=1)

        hidden_states_buffer = self._new_hidden_state_buffer()
        capture_hidden = bool(getattr(self, "crepa_regularizer", None) and self.crepa_regularizer.wants_hidden_states())
        if capture_hidden and ref_seq_len:
            raise ValueError("CREPA hidden-state capture is not supported with IC-LoRA reference tokens enabled.")
        audio_timestep = prepared_batch.get("audio_timesteps")
        if audio_timestep is None:
            audio_timestep = prepared_batch["timesteps"]
            if (
                torch.is_tensor(audio_timestep)
                and audio_timestep.ndim == 2
                and audio_timestep.shape[1] != packed_audio_noisy.shape[1]
            ):
                audio_timestep = audio_timestep[:, 0]
        audio_timestep = self._normalize_audio_visual_timesteps(
            audio_timestep,
            batch_size=packed_audio_noisy.shape[0],
            sequence_length=packed_audio_noisy.shape[1],
            device=packed_audio_noisy.device,
            dtype=packed_audio_noisy.dtype,
            name="audio",
        )

        transformer_kwargs = {
            "hidden_states": packed_noisy,
            "audio_hidden_states": packed_audio_noisy,
            "encoder_hidden_states": connector_video_embeds,
            "audio_encoder_hidden_states": connector_audio_embeds,
            "timestep": combined_timesteps,
            "audio_timestep": audio_timestep,
            "timestep_sign": (
                prepared_batch.get("twinflow_time_sign") if getattr(self.config, "twinflow_enabled", False) else None
            ),
            "encoder_attention_mask": connector_video_attention_mask,
            "audio_encoder_attention_mask": connector_audio_attention_mask,
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "fps": self.config.framerate or 25,
            "audio_num_frames": transformer_audio_num_frames,
            "return_dict": False,
        }
        if combined_video_coords is not None:
            transformer_kwargs["video_coords"] = combined_video_coords
        if force_keep_mask is not None:
            transformer_kwargs["force_keep_mask"] = force_keep_mask
        if capture_hidden:
            transformer_kwargs["output_hidden_states"] = True
            transformer_kwargs["hidden_state_layer"] = prepared_batch.get(
                "crepa_capture_block_index",
                self.crepa_regularizer.block_index,
            )
        if hidden_states_buffer is not None:
            transformer_kwargs["hidden_states_buffer"] = hidden_states_buffer
        if is_audio_only:
            transformer_kwargs["audio_only"] = True

        if os.environ.get("SIMPLETUNER_CP_DEBUG_SHAPES") == "1" and should_log():
            debug_shapes = {key: tuple(value.shape) for key, value in transformer_kwargs.items() if torch.is_tensor(value)}
            logger.info("LTX-2 transformer kwargs tensor shapes: %s", debug_shapes)

        grounding_kwargs = self._build_grounding_position_net_kwargs(prepared_batch.get("grounding_batch"))
        if grounding_kwargs is not None:
            transformer_kwargs["grounding_kwargs"] = grounding_kwargs
        self._apply_flowmap_r_timestep_kwargs(transformer_kwargs, prepared_batch)

        model_output = self.model(**transformer_kwargs)
        if capture_hidden:
            if isinstance(model_output, tuple):
                video_pred = model_output[0]
                audio_pred = model_output[1] if len(model_output) > 1 else None
                crepa_hidden = model_output[2] if len(model_output) > 2 else None
            else:
                video_pred, audio_pred = model_output.sample, model_output.audio_sample
                crepa_hidden = getattr(model_output, "crepa_hidden_states", None)
            if crepa_hidden is None and not getattr(self.crepa_regularizer, "use_backbone_features", False):
                raise ValueError(
                    f"CREPA requested hidden states from layer {self.crepa_regularizer.block_index} "
                    "but none were returned. Check that crepa_block_index is within the model's block count."
                )
        else:
            crepa_hidden = None
            if isinstance(model_output, tuple):
                video_pred, audio_pred = model_output
            else:
                video_pred, audio_pred = model_output.sample, model_output.audio_sample

        if ref_seq_len:
            video_pred = video_pred[:, ref_seq_len:, :]
        if transformer_audio_num_frames != audio_num_frames:
            audio_pred = audio_pred[:, :audio_num_frames, :]

        video_pred = unpack_ltx2_latents(
            video_pred,
            num_frames=num_frames,
            patch_size=patch_size,
            patch_size_t=patch_size_t,
            height=height,
            width=width,
        )

        audio_pred = unpack_ltx2_audio_latents(
            audio_pred,
            latent_length=audio_num_frames,
            num_mel_bins=audio_mel_bins,
            patch_size=None,
            patch_size_t=None,
        )

        result = {
            "model_prediction": video_pred,
            "audio_prediction": audio_pred,
            "crepa_hidden_states": crepa_hidden,
            "hidden_states_buffer": hidden_states_buffer,
        }
        if prepared_batch.get("xm_candidate_count"):
            result["xm_candidate_count"] = prepared_batch["xm_candidate_count"]
        return result

    def tread_init(self):
        """
        Initialize the TREAD model training method for LTX-2 checkpoints.
        """
        from simpletuner.helpers.training.tread import TREADRouter

        if (
            getattr(self.config, "tread_config", None) is None
            or getattr(self.config, "tread_config", None) == {}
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

        logger.info("TREAD training is enabled for LTX-2")

    def pretrained_load_args(self, pretrained_load_args: dict) -> dict:
        args = super().pretrained_load_args(pretrained_load_args)
        return apply_musubi_pretrained_defaults(self.config, args)

    def loss(self, prepared_batch: dict, model_output, apply_conditioning_mask: bool = True):
        candidate_count = model_output.get("xm_candidate_count") if isinstance(model_output, dict) else None
        if candidate_count:
            loss, _ = self._xm_noise_loss_with_logs(
                prepared_batch=prepared_batch,
                model_output=model_output,
                candidate_count=int(candidate_count),
                apply_conditioning_mask=apply_conditioning_mask,
            )
            return loss
        total_loss, _, _, _ = self._compute_av_loss(
            prepared_batch=prepared_batch,
            model_output=model_output,
            apply_conditioning_mask=apply_conditioning_mask,
        )
        return total_loss

    def loss_with_logs(self, prepared_batch: dict, model_output, apply_conditioning_mask: bool = True):
        candidate_count = model_output.get("xm_candidate_count") if isinstance(model_output, dict) else None
        if candidate_count:
            return self._xm_noise_loss_with_logs(
                prepared_batch=prepared_batch,
                model_output=model_output,
                candidate_count=int(candidate_count),
                apply_conditioning_mask=apply_conditioning_mask,
            )
        total_loss, video_loss, audio_loss, audio_weight = self._compute_av_loss(
            prepared_batch=prepared_batch,
            model_output=model_output,
            apply_conditioning_mask=apply_conditioning_mask,
        )
        # Check if audio-only mode (video masked)
        video_mask = prepared_batch.get("video_latent_mask")
        is_audio_only = video_mask is not None and torch.all(video_mask == 0)

        logs = {}
        if not is_audio_only:
            logs["video_loss"] = video_loss.detach().item()
        if audio_loss is not None:
            logs["audio_loss"] = audio_loss.detach().item()
            if audio_weight != 1.0:
                logs["audio_loss_weighted"] = (audio_loss * audio_weight).detach().item()
        return total_loss, logs

    def _xm_noise_loss_with_logs(
        self,
        prepared_batch: dict,
        model_output: dict,
        *,
        candidate_count: int,
        apply_conditioning_mask: bool,
    ):
        sample_losses = self._xm_av_sample_loss_tensor(
            prepared_batch,
            model_output,
            apply_conditioning_mask=apply_conditioning_mask,
        )
        selected_loss, winner_indices, candidate_losses = self._select_xm_winning_sample_losses(
            sample_losses,
            prepared_batch,
            model_output,
            candidate_count=candidate_count,
            family_name="LTXVideo2",
        )
        return selected_loss, self._xm_candidate_logs(
            selected_loss,
            candidate_losses,
            winner_indices,
            candidate_count,
        )

    def _xm_av_sample_loss_tensor(
        self,
        prepared_batch: dict,
        model_output: dict,
        *,
        apply_conditioning_mask: bool,
    ) -> torch.Tensor:
        video_loss = self._xm_video_sample_loss_tensor(
            prepared_batch,
            model_output,
            apply_conditioning_mask=apply_conditioning_mask,
        )
        audio_pred = model_output.get("audio_prediction")
        if audio_pred is None:
            return video_loss
        audio_noise = prepared_batch.get("audio_noise")
        audio_latents = prepared_batch.get("audio_latents")
        if audio_noise is None or audio_latents is None:
            raise ValueError("LTXVideo2 XM audio loss requires audio_noise and audio_latents.")
        weight = float(getattr(self.config, "audio_loss_weight", 1.0) or 1.0)
        if weight == 0.0:
            return video_loss
        audio_target = audio_noise - audio_latents
        audio_loss = (audio_pred.float() - audio_target.float()) ** 2
        audio_mask = prepared_batch.get("audio_latent_mask")
        if audio_mask is not None:
            if torch.all(audio_mask == 0):
                return video_loss
            mask = audio_mask.view(audio_mask.shape[0], *([1] * (audio_loss.ndim - 1))).to(
                device=audio_loss.device,
                dtype=audio_loss.dtype,
            )
            audio_loss = audio_loss * mask
            sample_audio_loss = audio_loss.mean(dim=tuple(range(1, audio_loss.ndim))).div(
                mask.mean(dim=tuple(range(1, mask.ndim))).clamp(min=1e-8)
            )
        else:
            sample_audio_loss = audio_loss.mean(dim=tuple(range(1, audio_loss.ndim)))
        return video_loss + sample_audio_loss * weight

    def _xm_video_sample_loss_tensor(
        self,
        prepared_batch: dict,
        model_output: dict,
        *,
        apply_conditioning_mask: bool,
    ) -> torch.Tensor:
        video_mask = prepared_batch.get("video_latent_mask")
        is_audio_only = video_mask is not None and torch.all(video_mask == 0)
        if is_audio_only:
            return torch.zeros(
                model_output["model_prediction"].shape[0],
                device=model_output["model_prediction"].device,
                dtype=torch.float32,
            )

        target = self.get_prediction_target(prepared_batch)
        if target is None:
            raise ValueError("Target is None. Cannot compute LTXVideo2 XM video loss.")
        model_pred = model_output["model_prediction"]
        loss_type = getattr(self.config, "loss_type", "l2")
        loss = self._xm_loss_tensor(model_pred, target, prepared_batch)

        if prepared_batch.get("video_loss_mask") is not None:
            transformer = self._ltx2_transformer_module()
            patch_size = getattr(transformer.config, "patch_size", 1)
            patch_size_t = getattr(transformer.config, "patch_size_t", 1)
            pred_tokens = pack_ltx2_latents(model_pred, patch_size, patch_size_t)
            target_tokens = pack_ltx2_latents(target, patch_size, patch_size_t).to(device=pred_tokens.device)
            loss = self.conditional_loss(
                pred_tokens.float(),
                target_tokens.float(),
                reduction="none",
                loss_type=loss_type,
                huber_c=getattr(self.config, "huber_c", 0.1),
            )
            mask = prepared_batch["video_loss_mask"].to(device=loss.device, dtype=loss.dtype)
            if mask.shape != loss.shape[:2]:
                raise ValueError(
                    f"LTX-2 video_loss_mask shape {mask.shape} does not match token loss shape {loss.shape[:2]}."
                )
            mask = mask.unsqueeze(-1)
            return (loss * mask).mean(dim=[-2, -1]).div(mask.mean(dim=[-2, -1]).clamp(min=1e-8))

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
            if random.random() < self.config.masked_loss_probability:
                mask_image = prepared_batch["conditioning_pixel_values"].to(dtype=loss.dtype, device=loss.device)
                mask_image = torch.sum(mask_image, dim=1, keepdim=True) / 3
                mask_image = torch.nn.functional.interpolate(mask_image, size=loss.shape[2:], mode="area")
                mask_image = mask_image / 2 + 0.5
                mask_image = (mask_image > 0).to(dtype=loss.dtype, device=loss.device)
                loss = loss * mask_image
        elif loss_mask_type not in (None, "mask", "segmentation"):
            raise ValueError(f"LTXVideo2 XM noise-candidate training does not support loss_mask_type={loss_mask_type!r}.")

        return loss.mean(dim=tuple(range(1, loss.ndim)))

    def _xm_loss_tensor(self, model_pred: torch.Tensor, target: torch.Tensor, prepared_batch: dict) -> torch.Tensor:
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
                return torch.cat(losses, dim=0)
            return self.conditional_loss(
                model_pred.float(),
                target.float(),
                reduction="none",
                loss_type=loss_type,
                huber_c=getattr(self.config, "huber_c", 0.1),
            )
        if loss_type == "l2":
            return F.mse_loss(model_pred.float(), target.float(), reduction="none")
        raise ValueError(f"LTXVideo2 XM noise-candidate training does not support loss_type={loss_type!r}.")

    def _compute_ltx2_masked_video_loss(self, prepared_batch: dict, model_output) -> torch.Tensor:
        target = self.get_prediction_target(prepared_batch)
        if target is None:
            raise ValueError("Target is None. Cannot compute LTX-2 video loss.")
        model_pred = model_output["model_prediction"]
        transformer = self._ltx2_transformer_module()
        patch_size = getattr(transformer.config, "patch_size", 1)
        patch_size_t = getattr(transformer.config, "patch_size_t", 1)
        pred_tokens = pack_ltx2_latents(model_pred, patch_size, patch_size_t)
        target_tokens = pack_ltx2_latents(target, patch_size, patch_size_t).to(device=pred_tokens.device)
        loss_type = getattr(self.config, "loss_type", "l2")
        loss = self.conditional_loss(
            pred_tokens.float(),
            target_tokens.float(),
            reduction="none",
            loss_type=loss_type,
            huber_c=getattr(self.config, "huber_c", 0.1),
        )

        mask = prepared_batch["video_loss_mask"].to(device=loss.device, dtype=loss.dtype)
        if mask.shape != loss.shape[:2]:
            raise ValueError(f"LTX-2 video_loss_mask shape {mask.shape} does not match token loss shape {loss.shape[:2]}.")
        mask = mask.unsqueeze(-1)
        loss = apply_reflexflow(
            self,
            prepared_batch,
            model_pred,
            loss,
            mask=mask,
            pack=lambda tensor: pack_ltx2_latents(tensor, patch_size, patch_size_t),
        )
        return (loss * mask).mean(dim=[-2, -1]).div(mask.mean(dim=[-2, -1]).clamp(min=1e-8)).mean()

    def _compute_av_loss(self, prepared_batch: dict, model_output, apply_conditioning_mask: bool = True):
        # Check for video masking (audio-only mode)
        video_mask = prepared_batch.get("video_latent_mask")
        is_audio_only = video_mask is not None and torch.all(video_mask == 0)

        if is_audio_only:
            # Audio-only mode: skip video loss entirely
            video_loss = torch.tensor(0.0, device=self.accelerator.device, dtype=torch.float32)
        elif prepared_batch.get("video_loss_mask") is not None:
            video_loss = self._compute_ltx2_masked_video_loss(prepared_batch, model_output)
        else:
            video_loss = super().loss(prepared_batch, model_output, apply_conditioning_mask=apply_conditioning_mask)

        audio_pred = model_output.get("audio_prediction")
        if audio_pred is None:
            return video_loss, video_loss, None, 0.0
        audio_target = prepared_batch.get("audio_noise") - prepared_batch.get("audio_latents")
        if audio_target is None:
            return video_loss, video_loss, None, 0.0
        weight = float(getattr(self.config, "audio_loss_weight", 1.0) or 1.0)
        if weight == 0.0:
            return video_loss, video_loss, None, weight

        audio_mask = prepared_batch.get("audio_latent_mask")
        if audio_mask is not None:
            if torch.all(audio_mask == 0):
                return video_loss, video_loss, None, weight
            mask = audio_mask.view(audio_mask.shape[0], *([1] * (audio_pred.ndim - 1)))
            audio_pred = torch.where(mask > 0, audio_pred, torch.zeros_like(audio_pred))
            audio_target = torch.where(mask > 0, audio_target, torch.zeros_like(audio_target))
        audio_loss = (audio_pred.float() - audio_target.float()) ** 2
        audio_loss = apply_reflexflow(self, prepared_batch, audio_pred, audio_loss, audio=True)
        if audio_mask is not None:
            audio_loss = audio_loss.masked_fill(mask <= 0, 0)
        audio_loss = audio_loss.mean()

        return video_loss + audio_loss * weight, video_loss, audio_loss, weight


from simpletuner.helpers.models.registry import ModelRegistry

ModelRegistry.register("ltxvideo2", LTXVideo2)
