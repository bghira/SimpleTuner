# NOTE: This file originates from the ACE-Step project (Apache-2.0).
#       Modifications for SimpleTuner are © 2024 SimpleTuner contributors
#       and distributed under the AGPL-3.0-or-later.

"""
ACEStep audio model integration for SimpleTuner.
"""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
import torchaudio
from huggingface_hub import snapshot_download
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer, UMT5EncoderModel

from simpletuner.helpers.acceleration import (
    AccelerationBackend,
    AccelerationPreset,
    get_bitsandbytes_presets,
    get_deepspeed_presets,
    get_quanto_presets,
    get_sdnq_presets,
    get_torchao_presets,
)
from simpletuner.helpers.configuration.registry import (
    ConfigRegistry,
    ConfigRule,
    RuleType,
    ValidationResult,
    make_default_rule,
)
from simpletuner.helpers.models.ace_step.language_segmentation import LangSegment, language_filters
from simpletuner.helpers.models.ace_step.lyrics_utils.lyric_tokenizer import VoiceBpeTokenizer
from simpletuner.helpers.models.ace_step.music_dcae.music_dcae_pipeline import MusicDCAE
from simpletuner.helpers.models.ace_step.pipeline import SUPPORT_LANGUAGES, ACEStepPipeline, structure_pattern
from simpletuner.helpers.models.ace_step.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from simpletuner.helpers.models.ace_step.transformer import ACEStepTransformer2DModel
from simpletuner.helpers.models.common import (
    AudioModelFoundation,
    ModelTypes,
    PipelineTypes,
    PredictionTypes,
    get_model_config_path,
)
from simpletuner.helpers.models.json_caption import prepare_text_inputs
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.scheduled_sampling.reflexflow import apply_reflexflow
from simpletuner.helpers.training.state_tracker import StateTracker

from .constants import V15_DEFAULT_DIT_INSTRUCTION as ACE_STEP_V15_DEFAULT_DIT_INSTRUCTION
from .constants import V15_SFT_GEN_PROMPT as ACE_STEP_V15_SFT_GEN_PROMPT

logger = logging.getLogger(__name__)


class ACEStep(AudioModelFoundation):
    FITS_JSON_CAPTIONS = True
    NAME = "ACE-Step"
    MODEL_DESCRIPTION = "Audio generation foundation model (ACE-Step v1 3.5B)"
    ENABLED_IN_WIZARD = True
    MODEL_LICENSE = "apache-2.0"
    MODEL_TYPE = ModelTypes.TRANSFORMER
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_CLASS = ACEStepTransformer2DModel
    MODEL_SUBFOLDER = "ace_step_transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2AUDIO: ACEStepPipeline,
        # Provide TEXT2IMG alias to satisfy callers expecting image pipelines in hooks.
        PipelineTypes.TEXT2IMG: ACEStepPipeline,
    }
    DEFAULT_PIPELINE_TYPE = PipelineTypes.TEXT2AUDIO
    AUTOENCODER_CLASS = MusicDCAE
    LATENT_CHANNEL_COUNT = 8
    DEFAULT_MODEL_FLAVOUR = "base"
    HUGGINGFACE_PATHS = {
        "base": "ACE-Step/ACE-Step-v1-3.5B",
        "v15-turbo": "ACE-Step/Ace-Step1.5",
        "v15-base": "ACE-Step/Ace-Step1.5",
        "v15-sft": "ACE-Step/Ace-Step1.5",
    }
    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "UMT5 Encoder",
            "tokenizer": AutoTokenizer,
            "tokenizer_subfolder": "umt5-base",
            "model": UMT5EncoderModel,
            "subfolder": "umt5-base",
        }
    }
    SPEAKER_EMBED_DIM = 512
    SSL_ENCODER_NAMES = ["mert", "m-hubert"]
    SSL_LATENT_DIMS = [1024, 768]
    DEFAULT_LORA_TARGET = [
        "linear_q",
        "linear_k",
        "linear_v",
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
    ]
    DEFAULT_V15_LORA_TARGET = ["q_proj", "k_proj", "v_proj", "o_proj"]
    V15_VARIANT_SUBFOLDERS = {
        "v15-turbo": "acestep-v15-turbo",
        "v15-base": "acestep-v15-base",
        "v15-sft": "acestep-v15-sft",
    }
    V15_STANDALONE_VARIANT_REPOS = {
        "acestep-v15-base": "ACE-Step/acestep-v15-base",
        "acestep-v15-sft": "ACE-Step/acestep-v15-sft",
    }
    V15_SHARED_VAE_SUBFOLDER = "vae"
    V15_SHARED_TEXT_ENCODER_SUBFOLDER = "Qwen3-Embedding-0.6B"
    V15_SILENCE_LATENT_FILENAME = "silence_latent.pt"
    V15_DEFAULT_DIT_INSTRUCTION = ACE_STEP_V15_DEFAULT_DIT_INSTRUCTION
    V15_SFT_GEN_PROMPT = ACE_STEP_V15_SFT_GEN_PROMPT
    SUPPORTS_LYRICS_EMBEDDER_TRAINING = True

    def _select_crepa_hidden_states(self, prepared_batch: dict, hidden_states_buffer):
        if hidden_states_buffer is None:
            return None
        crepa = getattr(self, "crepa_regularizer", None)
        block_idx = prepared_batch.get(
            "crepa_capture_block_index",
            getattr(crepa, "block_index", None),
        )
        if block_idx is None:
            return None
        return hidden_states_buffer.get(f"layer_{int(block_idx)}")

    @classmethod
    def max_swappable_blocks(cls, config=None) -> Optional[int]:
        # ACE-Step has 28 transformer layers
        return 27

    @classmethod
    def get_acceleration_presets(cls) -> list[AccelerationPreset]:
        # Common settings for memory optimization presets
        _base_memory_config = {
            "base_model_precision": "no_change",
            "gradient_checkpointing": True,
        }

        return [
            # RamTorch presets (Basic tab) - 3 levels for 3.5B model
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
                    "ramtorch_target_modules": "transformer_blocks.14.*,transformer_blocks.15.*,transformer_blocks.16.*,transformer_blocks.17.*,transformer_blocks.18.*,transformer_blocks.19.*,transformer_blocks.20.*,transformer_blocks.21.*,transformer_blocks.22.*,transformer_blocks.23.*,transformer_blocks.24.*,transformer_blocks.25.*,transformer_blocks.26.*,transformer_blocks.27.*",
                },
            ),
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="balanced",
                name="RamTorch - Balanced",
                description="Offloads most transformer layers, keeping first 7 on GPU.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~45%",
                tradeoff_speed="Increases training time by ~35%",
                tradeoff_notes="Requires 32GB+ system RAM.",
                requires_min_system_ram_gb=32,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "transformer_blocks.7.*,transformer_blocks.8.*,transformer_blocks.9.*,transformer_blocks.10.*,transformer_blocks.11.*,transformer_blocks.12.*,transformer_blocks.13.*,transformer_blocks.14.*,transformer_blocks.15.*,transformer_blocks.16.*,transformer_blocks.17.*,transformer_blocks.18.*,transformer_blocks.19.*,transformer_blocks.20.*,transformer_blocks.21.*,transformer_blocks.22.*,transformer_blocks.23.*,transformer_blocks.24.*,transformer_blocks.25.*,transformer_blocks.26.*,transformer_blocks.27.*",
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
                    "ramtorch_target_modules": "transformer_blocks.*",
                },
            ),
            # Block Swap presets (Basic tab) - 3 levels for 3.5B model
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="conservative",
                name="Block Swap - Conservative",
                description="Swaps 9 of 28 blocks between GPU and CPU.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~25%",
                tradeoff_speed="Increases training time by ~15%",
                tradeoff_notes="Requires 24GB+ system RAM.",
                requires_min_system_ram_gb=24,
                config={**_base_memory_config, "musubi_blocks_to_swap": 9},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="balanced",
                name="Block Swap - Balanced",
                description="Swaps 14 of 28 blocks between GPU and CPU.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~40%",
                tradeoff_speed="Increases training time by ~25%",
                tradeoff_notes="Requires 32GB+ system RAM.",
                requires_min_system_ram_gb=32,
                config={**_base_memory_config, "musubi_blocks_to_swap": 14},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="aggressive",
                name="Block Swap - Aggressive",
                description="Swaps 21 of 28 blocks between GPU and CPU.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~55%",
                tradeoff_speed="Increases training time by ~40%",
                tradeoff_notes="Requires 48GB+ system RAM.",
                requires_min_system_ram_gb=48,
                config={**_base_memory_config, "musubi_blocks_to_swap": 21},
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

    def __init__(self, config: dict, accelerator):
        super().__init__(config, accelerator)
        self.text_tokenizer_max_length = int(getattr(self.config, "tokenizer_max_length", None) or 256)
        self._text_encoder_source = self._get_optional_config_model_path(
            "qwen_text_encoder_model_name_or_path"
        ) or self._get_optional_config_model_path("pretrained_model_name_or_path")
        self.mert_model = None
        self.hubert_model = None
        self.resampler_mert = None
        self.resampler_mhubert = None
        self._ssl_models_ready = False
        self._ssl_device = accelerator.device if accelerator else torch.device("cpu")
        self.controlnet = None
        self.lyric_tokenizer = VoiceBpeTokenizer()
        self.lang_segment = LangSegment()
        self.lang_segment.setfilters(language_filters.default)
        self.tokenizers = []
        self.text_encoders = []
        self._checkpoint_base: Optional[str] = None
        self._v15_layout: Optional[Dict[str, str]] = None
        self._v15_layout_probe_base: Optional[str] = None
        self._v15_lyric_embedding_layer: Optional[torch.nn.Module] = None
        self.silence_latent: Optional[torch.Tensor] = None
        self.v15_condition_model_dtype = getattr(self.config, "weight_dtype", torch.float32)

    def get_lora_target_layers(self):
        manual_targets = self._get_peft_lora_target_modules()
        if manual_targets:
            return manual_targets
        if self._is_v15_layout_active():
            return list(self.DEFAULT_V15_LORA_TARGET)
        if getattr(self.config, "slider_lora_target", False) and self.config.lora_type.lower() == "standard":
            return getattr(self, "SLIDER_LORA_TARGET", None) or self.DEFAULT_SLIDER_LORA_TARGET
        if getattr(self.config, "controlnet", False):
            return self.DEFAULT_CONTROLNET_LORA_TARGET

        target_option = getattr(self.config, "acestep_lora_target", "attn_qkv+linear_qkv")

        if target_option == "attn_qkv":
            return ["to_q", "to_k", "to_v", "to_out.0"]
        elif target_option == "attn_qkv+linear_qkv":
            return [
                "linear_q",
                "linear_k",
                "linear_v",
                "to_q",
                "to_k",
                "to_v",
                "to_out.0",
            ]
        elif target_option == "attn_qkv+linear_qkv+speech_embedder":
            return [
                "speaker_embedder",
                "linear_q",
                "linear_k",
                "linear_v",
                "to_q",
                "to_k",
                "to_v",
                "to_out.0",
            ]

        return self.DEFAULT_LORA_TARGET

    def _normalize_model_flavour(self) -> str:
        return str(getattr(self.config, "model_flavour", "") or "").strip().lower()

    def _preferred_v15_variant_subdir(self) -> Optional[str]:
        configured_subfolder = getattr(self.config, "pretrained_transformer_subfolder", None)
        if isinstance(configured_subfolder, str):
            candidate = configured_subfolder.strip()
            if candidate.lower().startswith("acestep-v15-"):
                return candidate

        flavour = self._normalize_model_flavour()
        if flavour in self.V15_VARIANT_SUBFOLDERS:
            return self.V15_VARIANT_SUBFOLDERS[flavour]

        candidate_paths = [
            getattr(self.config, "pretrained_transformer_model_name_or_path", None),
            getattr(self.config, "pretrained_model_name_or_path", None),
        ]
        for candidate in candidate_paths:
            if not isinstance(candidate, str):
                continue
            candidate_name = Path(candidate).name.strip()
            if candidate_name.lower().startswith("acestep-v15-"):
                return candidate_name

        if self._looks_like_v15_source():
            return self.V15_VARIANT_SUBFOLDERS["v15-turbo"]
        return None

    def _looks_like_v15_source(self, base_path: Optional[str] = None) -> bool:
        candidates = [
            base_path,
            getattr(self.config, "pretrained_model_name_or_path", None),
            getattr(self.config, "pretrained_transformer_model_name_or_path", None),
            getattr(self.config, "pretrained_transformer_subfolder", None),
            getattr(self.config, "model_flavour", None),
        ]
        for candidate in candidates:
            if not isinstance(candidate, str):
                continue
            lowered = candidate.strip().lower()
            if lowered.startswith("acestep-v15-") or "ace-step1.5" in lowered or lowered in self.V15_VARIANT_SUBFOLDERS:
                return True
        return False

    def _resolve_v15_layout(self, base_path: Optional[str] = None) -> Optional[Dict[str, str]]:
        cached_layout = getattr(self, "_v15_layout", None)
        cached_probe_base = getattr(self, "_v15_layout_probe_base", None)
        if cached_layout is not None and (base_path is None or cached_probe_base == str(base_path)):
            return cached_layout

        if base_path is None:
            return None
        if cached_probe_base == str(base_path):
            return None

        base_dir = Path(base_path)
        variant_subdir = self._preferred_v15_variant_subdir()
        shared_root = base_dir
        variant_dir: Optional[Path] = None

        if base_dir.name.lower().startswith("acestep-v15-"):
            variant_dir = base_dir
            shared_root = base_dir.parent
        elif variant_subdir is not None and (base_dir / variant_subdir).is_dir():
            variant_dir = base_dir / variant_subdir

        configured_transformer = self._get_optional_config_model_path("pretrained_transformer_model_name_or_path")
        if variant_subdir is not None and configured_transformer:
            variant_dir = Path(configured_transformer)
            if not variant_dir.is_dir():
                variant_dir = Path(snapshot_download(repo_id=configured_transformer))
        elif variant_dir is None and variant_subdir is not None:
            official_source = self.config.pretrained_model_name_or_path == self.HUGGINGFACE_PATHS["v15-turbo"]
            variant_repo = self.V15_STANDALONE_VARIANT_REPOS.get(variant_subdir) if official_source else None
            if variant_repo is None:
                raise FileNotFoundError(f"ACE-Step v1.5 checkpoint is missing the requested variant {variant_subdir}.")
            variant_dir = Path(snapshot_download(repo_id=variant_repo))

        self._v15_layout_probe_base = str(base_path)
        qwen_text_encoder_path = self._get_optional_config_model_path("qwen_text_encoder_model_name_or_path")
        tokenizer_dir = shared_root / self.V15_SHARED_TEXT_ENCODER_SUBFOLDER
        vae_dir = shared_root / self.V15_SHARED_VAE_SUBFOLDER
        if variant_dir is None or not vae_dir.is_dir():
            self._v15_layout = None
            return None
        if not qwen_text_encoder_path and not tokenizer_dir.is_dir():
            self._v15_layout = None
            return None

        silence_candidates = [
            shared_root / self.V15_SILENCE_LATENT_FILENAME,
            variant_dir / self.V15_SILENCE_LATENT_FILENAME,
        ]
        silence_path = next((candidate for candidate in silence_candidates if candidate.is_file()), None)
        if silence_path is None:
            for child in shared_root.iterdir():
                if not child.is_dir() or not child.name.lower().startswith("acestep-v15-"):
                    continue
                candidate = child / self.V15_SILENCE_LATENT_FILENAME
                if candidate.is_file():
                    silence_path = candidate
                    break
        if silence_path is None:
            self._v15_layout = None
            return None

        self._v15_layout = {
            "root_path": str(shared_root),
            "variant_path": str(variant_dir),
            "tokenizer_path": qwen_text_encoder_path or str(tokenizer_dir),
            "vae_path": str(vae_dir),
            "silence_latent_path": str(silence_path),
        }
        return self._v15_layout

    def _is_v15_layout_active(self) -> bool:
        return getattr(self, "_v15_layout", None) is not None

    def _get_config_bool(self, name: str, default: bool = False) -> bool:
        config_vars = vars(self.config) if hasattr(self.config, "__dict__") else {}
        if name in config_vars:
            value = config_vars[name]
        else:
            value = getattr(self.config, name, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        if value is None:
            return default
        if isinstance(value, (int, float)):
            return bool(value)
        return default

    def _trust_remote_code_enabled(self) -> bool:
        return self._get_config_bool("trust_remote_code", default=False)

    def _load_v15_hf_component(self, loader_cls, *, component_name: str, pretrained_model_name_or_path: str, **kwargs):
        trust_remote_code = self._trust_remote_code_enabled()
        force_cpu_init_without_meta = bool(kwargs.pop("force_cpu_init_without_meta", False))
        original_get_init_context = None
        if force_cpu_init_without_meta:
            from transformers.modeling_utils import PreTrainedModel

            original_get_init_context = vars(PreTrainedModel)["get_init_context"]
            original_named_non_persistent_buffers = PreTrainedModel.named_non_persistent_buffers

            def get_cpu_init_context(cls, *args, **kwargs):
                contexts = original_get_init_context.__func__(cls, *args, **kwargs)
                return [
                    context for context in contexts if not (isinstance(context, torch.device) and context.type == "meta")
                ]

            def named_meta_buffers(model, recurse=True, remove_duplicate=True):
                for name, buffer in original_named_non_persistent_buffers(model, recurse, remove_duplicate):
                    if buffer.is_meta:
                        yield name, buffer

            # Transformers replaces nonpersistent buffers during loading, including ones already initialized on CPU.
            PreTrainedModel.get_init_context = classmethod(get_cpu_init_context)
            PreTrainedModel.named_non_persistent_buffers = named_meta_buffers
        try:
            return loader_cls.from_pretrained(
                pretrained_model_name_or_path=pretrained_model_name_or_path,
                trust_remote_code=trust_remote_code,
                **kwargs,
            )
        except ValueError as exc:
            if not trust_remote_code and "trust_remote_code=True" in str(exc):
                raise ValueError(
                    f"Loading the ACE-Step v1.5 {component_name} requires executing custom code from the model "
                    "repository. For safety, this is disabled by default. If you trust this model source, set "
                    "`trust_remote_code=true` in the SimpleTuner configuration and retry."
                ) from exc
            raise
        finally:
            if original_get_init_context is not None:
                PreTrainedModel.get_init_context = original_get_init_context
                PreTrainedModel.named_non_persistent_buffers = original_named_non_persistent_buffers

    def _uses_v15_text_cache(self):
        return self._is_v15_layout_active() or self._looks_like_v15_source()

    def text_embed_cache_namespace(self):
        if not self._uses_v15_text_cache():
            return super().text_embed_cache_namespace()
        return f"ace-step-v15-qwen:{self._text_encoder_source}:{self.text_tokenizer_max_length}"

    @staticmethod
    def _v15_prompt_metadata(metadata):
        metadata = metadata or {}
        if isinstance(metadata.get("metadata"), dict):
            metadata = metadata["metadata"]
        return {
            "bpm": metadata.get("bpm"),
            "timesignature": metadata.get("timesignature"),
            "keyscale": metadata.get("keyscale"),
            "duration": metadata.get("duration_seconds") or metadata.get("audio_duration") or metadata.get("duration"),
        }

    def text_embed_cache_metadata_for_preparation(self, *, read_metadata, image_path, prompt, **kwargs):
        if self._uses_v15_text_cache() and prompt:
            return self._v15_prompt_metadata(read_metadata(image_path))
        return {}

    def text_embed_cache_metadata_for_sample(self, *, example, prompt, **kwargs):
        if self._uses_v15_text_cache() and prompt:
            return self._v15_prompt_metadata(example)
        return {}

    def text_embed_cache_context_key(self, metadata, *, prompt=None):
        if self._uses_v15_text_cache() and prompt:
            return self._build_v15_text_prompt("", metadata)
        return None

    def _build_v15_text_prompt(self, prompt: str, prompt_context: Optional[dict]) -> str:
        metadata = self._v15_prompt_metadata(prompt_context)
        metas_str = (
            f"- bpm: {metadata['bpm'] or 'N/A'}\n"
            f"- timesignature: {metadata['timesignature'] or 'N/A'}\n"
            f"- keyscale: {metadata['keyscale'] or 'N/A'}\n"
            f"- duration: {metadata['duration'] or 'N/A'} seconds\n"
        )
        return self.V15_SFT_GEN_PROMPT.format(self.V15_DEFAULT_DIT_INSTRUCTION, prompt or "", metas_str)

    def _get_v15_text_embedding_layer(self):
        if self._v15_lyric_embedding_layer is not None:
            return self._v15_lyric_embedding_layer
        text_encoder = self.text_encoders[0]
        embedding_layer = getattr(text_encoder, "embed_tokens", None)
        if embedding_layer is None and hasattr(text_encoder, "model"):
            embedding_layer = getattr(text_encoder.model, "embed_tokens", None)
        if embedding_layer is None and hasattr(text_encoder, "get_input_embeddings"):
            embedding_layer = text_encoder.get_input_embeddings()
        if embedding_layer is None:
            raise AttributeError("ACE-Step v1.5 text encoder does not expose an input embedding layer.")
        return embedding_layer

    def _ensure_v15_condition_model_dtype(self):
        model = getattr(self, "model", None)
        if not self._is_v15_layout_active() or model is None:
            return
        component = self.unwrap_model(model=model)
        try:
            first_param = next(component.parameters())
        except StopIteration:
            return
        if first_param.dtype != self.v15_condition_model_dtype:
            component.to(device=self.accelerator.device, dtype=self.v15_condition_model_dtype)

    def _get_v15_silence_latent_slice(self, length: int, device, dtype) -> torch.Tensor:
        if self.silence_latent is None:
            raise ValueError("ACE-Step v1.5 requires silence_latent.pt to be loaded before preparing batches.")
        silence_latent = self.silence_latent.to(device=device, dtype=dtype)
        available = silence_latent.shape[1]
        if available >= length:
            return silence_latent[:, :length, :]
        repeats = (length + available - 1) // available
        return silence_latent.repeat(1, repeats, 1)[:, :length, :]

    def _build_v15_context_latents(self, latent_length: int, batch_size: int, device, dtype) -> torch.Tensor:
        src_latents = self._get_v15_silence_latent_slice(latent_length, device=device, dtype=dtype).expand(
            batch_size, -1, -1
        )
        chunk_masks = torch.ones(batch_size, latent_length, 64, device=device, dtype=dtype)
        return torch.cat([src_latents, chunk_masks], dim=-1)

    def _embed_v15_lyrics_batch(self, lyrics_list: List[Optional[str]]) -> tuple[torch.Tensor, torch.Tensor]:
        if not lyrics_list:
            lyrics_list = [""]
        embedding_layer = self._get_v15_text_embedding_layer()
        tokenized = self.tokenizer_1(
            [lyrics or "" for lyrics in lyrics_list],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokenized.input_ids.to(self.accelerator.device)
        attention_mask = tokenized.attention_mask.to(self.accelerator.device)
        lyric_hidden_states = embedding_layer(input_ids).to(dtype=self.config.weight_dtype)
        return lyric_hidden_states, attention_mask

    def _normalize_v15_lyrics_inputs(self, lyrics, batch_size: int) -> List[str]:
        if not lyrics:
            return [""] * batch_size
        if isinstance(lyrics, str):
            return [lyrics] * batch_size

        lyric_list = [(entry or "") for entry in lyrics]
        if len(lyric_list) == 1:
            return lyric_list * batch_size
        if len(lyric_list) != batch_size:
            raise ValueError(f"Expected `lyrics` to have length {batch_size}, but got {len(lyric_list)}.")
        return lyric_list

    def _run_v15_encoder(
        self,
        text_hidden_states: torch.Tensor,
        text_attention_mask: Optional[torch.Tensor],
        lyric_hidden_states: torch.Tensor,
        lyric_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_model = self.unwrap_model(model=self.model)
        refer_audio_hidden = torch.zeros(
            text_hidden_states.shape[0],
            1,
            64,
            device=text_hidden_states.device,
            dtype=text_hidden_states.dtype,
        )
        refer_audio_order_mask = torch.arange(
            text_hidden_states.shape[0], device=text_hidden_states.device, dtype=torch.long
        )
        full_model.encoder.eval()
        model_config = getattr(full_model, "config", None)
        original_attn_implementation = getattr(model_config, "_attn_implementation", None)
        with torch.no_grad():
            try:
                if model_config is not None:
                    model_config._attn_implementation = "eager"
                return full_model.encoder(
                    text_hidden_states=text_hidden_states,
                    text_attention_mask=text_attention_mask,
                    lyric_hidden_states=lyric_hidden_states,
                    lyric_attention_mask=lyric_attention_mask,
                    refer_audio_acoustic_hidden_states_packed=refer_audio_hidden,
                    refer_audio_order_mask=refer_audio_order_mask,
                )
            finally:
                if model_config is not None:
                    model_config._attn_implementation = original_attn_implementation

    def _configure_v15_flash_attention(self) -> None:
        if not torch.cuda.is_available() or not hasattr(self.model, "config"):
            return

        attn_implementation = "kernels-community/flash-attn2"
        try:
            import transformers.modeling_flash_attention_utils as flash_utils
            from huggingface_hub import constants as hf_hub_constants
            from transformers.integrations import hub_kernels
            from transformers.integrations.flash_attention import flash_attention_forward
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

            original_disable_telemetry = hf_hub_constants.HF_HUB_DISABLE_TELEMETRY
            try:
                # huggingface_hub 1.26 can emit an illegal trailing-semicolon
                # User-Agent when telemetry is disabled and `kernels` downloads
                # hub kernels. Keep the environment unchanged and only patch the
                # cached constant for this direct kernel load.
                hf_hub_constants.HF_HUB_DISABLE_TELEMETRY = False
                kernel = hub_kernels.get_kernel_hub(
                    attn_implementation,
                    version=1,
                    trust_remote_code=True,
                )
            finally:
                hf_hub_constants.HF_HUB_DISABLE_TELEMETRY = original_disable_telemetry
            flash_utils._loaded_implementation = attn_implementation
            flash_utils._flash_fn = getattr(kernel, "flash_attn_func", None)
            flash_utils._flash_varlen_fn = getattr(kernel, "flash_attn_varlen_func", None)
            flash_utils._flash_with_kvcache_fn = getattr(kernel, "flash_attn_with_kvcache", None)
            flash_utils._pad_fn = flash_utils._pad_input
            flash_utils._unpad_fn = flash_utils._unpad_input
            flash_utils._process_flash_kwargs_fn = flash_utils._lazy_define_process_function(flash_utils._flash_varlen_fn)
            ALL_ATTENTION_FUNCTIONS.register(attn_implementation, flash_attention_forward)
            ALL_MASK_ATTENTION_FUNCTIONS.register(
                attn_implementation,
                ALL_MASK_ATTENTION_FUNCTIONS["flash_attention_2"],
            )
            self.model.config._attn_implementation_internal = attn_implementation
        except Exception as exc:
            logger.warning(
                "Could not register ACE-Step v1.5 FlashAttention 2 fallback kernel; falling back to eager attention: %s",
                exc,
            )
            self.model.config._attn_implementation = "eager"

    def _v15_flash_attention_mask(self, mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if mask is None:
            return None
        full_model = self.unwrap_model(model=self.model)
        attn_implementation = getattr(getattr(full_model, "config", None), "_attn_implementation", None)
        if attn_implementation != "eager" and torch.is_tensor(mask):
            return None
        return mask

    def _sample_v15_timesteps(self, batch_size: int, device, dtype) -> torch.Tensor:
        full_model = self.unwrap_model(model=self.model)
        model_config = getattr(full_model, "config", None)
        timestep_mu = getattr(model_config, "timestep_mu", -0.4)
        timestep_sigma = getattr(model_config, "timestep_sigma", 1.0)

        def draw():
            return torch.sigmoid(
                torch.randn((batch_size,), device=device, dtype=dtype) * float(timestep_sigma) + float(timestep_mu)
            )

        return torch.maximum(draw(), draw())

    def _infer_v15_latent_lengths(
        self,
        audio_batch: torch.Tensor,
        metadata_entries: List[Dict],
        latent_seq_len: int,
    ) -> Optional[torch.Tensor]:
        if not metadata_entries:
            return None
        if audio_batch.shape[-1] <= 0 or latent_seq_len <= 0:
            return None
        downsample_ratio = float(audio_batch.shape[-1]) / float(latent_seq_len)
        lengths = []
        has_value = False
        for entry in metadata_entries:
            sample_count = entry.get("num_samples") if isinstance(entry, dict) else None
            if sample_count is None:
                lengths.append(latent_seq_len)
                continue
            has_value = True
            latent_length = int(round(float(sample_count) / downsample_ratio))
            lengths.append(max(1, min(latent_seq_len, latent_length)))
        if not has_value:
            return None
        return torch.tensor(lengths, dtype=torch.long)

    def setup_training_noise_schedule(self):
        """
        ACE-Step ships its own flow-matching scheduler; avoid diffusers hub lookups.
        """
        shift = getattr(self.config, "flow_schedule_shift", None)
        if shift is None:
            shift = 3.0

        self.noise_schedule = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=shift,
        )
        return self.config, self.noise_schedule

    def _find_cached_snapshot(self, repo_id: str) -> Optional[str]:
        """
        Try to locate an existing Hugging Face snapshot on disk for the given repo.
        """
        try:
            repo_cache = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_id.replace('/', '--')}"
            ref_main = repo_cache / "refs" / "main"
            if ref_main.exists():
                snapshot_hash = ref_main.read_text().strip()
                snap_dir = repo_cache / "snapshots" / snapshot_hash
                if snap_dir.exists():
                    return str(snap_dir)
        except Exception:
            return None
        return None

    def _resolve_checkpoint_base(self) -> str:
        if self._checkpoint_base and os.path.exists(self._checkpoint_base):
            return self._checkpoint_base
        base = get_model_config_path(self.config.model_family, self.config.pretrained_model_name_or_path)
        cached = self._find_cached_snapshot(base)
        if cached:
            self._checkpoint_base = cached
            return self._checkpoint_base
        if os.path.exists(base):
            self._checkpoint_base = base
            return self._checkpoint_base
        logger.info("Downloading ACE-Step assets for %s", base)
        allow_patterns = [
            "music_dcae_f8c8/*",
            "music_vocoder/*",
            "ace_step_transformer/*",
            "umt5-base/*",
        ]
        v15_variant_subdir = self._preferred_v15_variant_subdir()
        if self._looks_like_v15_source(base) or v15_variant_subdir is not None:
            allow_patterns = [
                f"{self.V15_SHARED_VAE_SUBFOLDER}/*",
                f"{self.V15_SHARED_TEXT_ENCODER_SUBFOLDER}/*",
            ]
            allow_patterns.extend(
                [
                    self.V15_SILENCE_LATENT_FILENAME,
                    f"acestep-v15-*/{self.V15_SILENCE_LATENT_FILENAME}",
                ]
            )
            if v15_variant_subdir is not None:
                allow_patterns.append(f"{v15_variant_subdir}/*")
        self._checkpoint_base = snapshot_download(
            repo_id=base,
            allow_patterns=allow_patterns,
        )
        return self._checkpoint_base

    def load_text_tokenizer(self):
        base_path = self._resolve_checkpoint_base()
        v15_layout = self._resolve_v15_layout(base_path)
        if v15_layout is not None:
            logger.info("Loading ACE-Step v1.5 tokenizer from %s", v15_layout["tokenizer_path"])
            tokenizer = self._load_v15_hf_component(
                AutoTokenizer,
                component_name="tokenizer",
                pretrained_model_name_or_path=v15_layout["tokenizer_path"],
                use_fast=True,
            )
            self.tokenizers = [tokenizer]
            self.tokenizer_1 = tokenizer
            return
        logger.info("Loading ACE-Step tokenizer from %s (subfolder=umt5-base)", base_path)
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=base_path,
            subfolder="umt5-base",
            use_fast=True,
        )
        self.tokenizers = [tokenizer]
        self.tokenizer_1 = tokenizer

    def load_text_encoder(self, move_to_device: bool = True):
        if not self.tokenizers:
            self.load_text_tokenizer()
        base_path = self._resolve_checkpoint_base()
        v15_layout = self._resolve_v15_layout(base_path)
        if v15_layout is not None:
            self._v15_lyric_embedding_layer = None
            logger.info("Loading ACE-Step v1.5 text encoder from %s", v15_layout["tokenizer_path"])
            text_encoder = self._load_v15_hf_component(
                AutoModel,
                component_name="text encoder",
                pretrained_model_name_or_path=v15_layout["tokenizer_path"],
                torch_dtype=self.config.weight_dtype,
            )
            if move_to_device and not self._ramtorch_text_encoders_requested():
                text_encoder.to(self.accelerator.device, dtype=self.config.weight_dtype)
            if self._ramtorch_text_encoders_requested():
                self._apply_ramtorch_layers(text_encoder, "text_encoder_1", percent=self._ramtorch_text_encoder_percent())
            text_encoder.eval()
            text_encoder.requires_grad_(False)
            self.text_encoders = [text_encoder]
            self.text_encoder_1 = text_encoder
            return
        logger.info("Loading ACE-Step text encoder from %s (subfolder=umt5-base)", base_path)
        text_encoder = UMT5EncoderModel.from_pretrained(
            pretrained_model_name_or_path=base_path,
            subfolder="umt5-base",
            torch_dtype=self.config.weight_dtype,
        )
        if move_to_device and not self._ramtorch_text_encoders_requested():
            text_encoder.to(self.accelerator.device, dtype=self.config.weight_dtype)

        if self._ramtorch_text_encoders_requested():
            self._apply_ramtorch_layers(text_encoder, "text_encoder_1", percent=self._ramtorch_text_encoder_percent())

        self.text_encoders = [text_encoder]
        self.text_encoder_1 = text_encoder

    def unload_text_encoder(self):
        if self._is_v15_layout_active() and self.text_encoders:
            # Batch preparation still embeds lyrics after cached caption encoding is finished.
            embedding_layer = self._get_v15_text_embedding_layer()
            self._v15_lyric_embedding_layer = deepcopy(embedding_layer.to("cpu")).requires_grad_(False)
        super().unload_text_encoder()
        if self._v15_lyric_embedding_layer is not None:
            self._v15_lyric_embedding_layer.to(self.accelerator.device)

    def unload(self):
        super().unload()
        self._v15_lyric_embedding_layer = None
        self.tokenizer_1 = None

    def load_vae(self, move_to_device: bool = True):
        """
        Load the ACE-Step DCAE/Vocoder bundle from the model checkpoint directory.
        The upstream weights live under `music_dcae_f8c8` and `music_vocoder` subfolders.
        """
        # Always resolve to the cached snapshot location; the repo root lacks a top-level config.json.
        base_path = self._resolve_checkpoint_base()
        v15_layout = self._resolve_v15_layout(base_path)
        if v15_layout is not None:
            from diffusers.models import AutoencoderOobleck

            logger.info("Loading ACE-Step v1.5 AutoencoderOobleck from %s", v15_layout["vae_path"])
            self.vae = AutoencoderOobleck.from_pretrained(
                pretrained_model_name_or_path=v15_layout["vae_path"],
                torch_dtype=self.config.weight_dtype,
            )
            if move_to_device:
                self.vae.to(self.accelerator.device, dtype=self.config.weight_dtype)
            silence_latent = torch.load(v15_layout["silence_latent_path"], map_location="cpu", weights_only=True)
            if silence_latent.ndim == 3 and silence_latent.shape[1] == 64:
                silence_latent = silence_latent.transpose(1, 2)
            self.silence_latent = silence_latent.to(dtype=self.config.weight_dtype)
            self.config.vae_path = v15_layout["vae_path"]
            return
        self.config.vae_path = base_path
        self.config.pretrained_model_name_or_path = base_path
        logger.info("Loading ACE-Step MusicDCAE from %s (subfolders music_dcae_f8c8/music_vocoder)", base_path)
        self.vae = MusicDCAE(
            dcae_checkpoint_path=base_path,
            vocoder_checkpoint_path=base_path,
        )

    def scale_vae_latents_for_cache(self, latents, vae):
        # ACE-Step autoencoder outputs are already scaled; avoid double scaling.
        return latents

    def load_model(self, move_to_device: bool = True):
        """
        Override to ensure the transformer weights are loaded from the ACE-Step snapshot,
        not the repo root (which lacks a top-level config.json).
        """
        base_path = self._resolve_checkpoint_base()
        v15_layout = self._resolve_v15_layout(base_path)
        if v15_layout is not None:
            logger.info("Loading ACE-Step v1.5 condition model from %s", v15_layout["variant_path"])
            self.config.pretrained_transformer_model_name_or_path = v15_layout["variant_path"]
            self.config.pretrained_transformer_subfolder = None
            self.config.pretrained_model_name_or_path = v15_layout["root_path"]
            self.model = self._load_v15_hf_component(
                AutoModel,
                component_name="condition model",
                pretrained_model_name_or_path=v15_layout["variant_path"],
                torch_dtype=self.v15_condition_model_dtype,
                low_cpu_mem_usage=False,
                allow_all_kernels=True,
                force_cpu_init_without_meta=True,
            )
            if move_to_device:
                self.model.to(self.accelerator.device, dtype=self.v15_condition_model_dtype)
            self._configure_v15_flash_attention()
            for module_name in ("encoder", "tokenizer", "detokenizer"):
                module = getattr(self.model, module_name, None)
                if module is None:
                    continue
                if hasattr(module, "requires_grad_"):
                    module.requires_grad_(False)
                if hasattr(module, "eval"):
                    module.eval()
            return self.model

        # If the user hasn't specified a specific transformer model path, or if they have specified the
        # upstream repo ID, we should default to the resolved snapshot path.
        current_transformer_path = getattr(self.config, "pretrained_transformer_model_name_or_path", None)
        if not current_transformer_path or not os.path.exists(current_transformer_path):
            self.config.pretrained_transformer_model_name_or_path = base_path

        # Force the common loader to use the resolved snapshot path.
        self.config.pretrained_model_name_or_path = base_path
        # Ensure we look inside the transformer subfolder
        self.config.pretrained_transformer_subfolder = self.MODEL_SUBFOLDER
        logger.info(
            "Loading ACE-Step transformer from %s (subfolder=%s)",
            self.config.pretrained_transformer_model_name_or_path,
            self.MODEL_SUBFOLDER,
        )
        return super().load_model(move_to_device=move_to_device)

    def encode_dropout_caption(self, positive_prompt_embeds: dict = None):
        """
        Encode a null caption for dropout using the ACE-Step text encoder/tokenizer.
        """
        encoded_text = self._encode_prompts([""], is_negative_prompt=False)
        return self._format_text_embedding(encoded_text)

    def get_pipeline(
        self,
        pipeline_type: str = PipelineTypes.TEXT2AUDIO,
        load_base_model: bool = True,
        cache_pipeline: bool = True,
    ):
        """
        Return the ACE-Step inference pipeline wired to the already-loaded components when available.
        """
        checkpoint_dir = getattr(self.config, "pretrained_model_name_or_path", None) or self._resolve_checkpoint_base()
        pipeline = ACEStepPipeline(checkpoint_dir=checkpoint_dir)
        if self._is_v15_layout_active():
            pipeline.is_v15_pipeline = True
            pipeline.v15_model = getattr(self, "model", None)
            pipeline.silence_latent = getattr(self, "silence_latent", None)
            pipeline.sample_rate = 48000
        # Wire in already loaded components to avoid reloading.
        pipeline.transformer = getattr(self, "model", None)
        pipeline.ace_step_transformer = getattr(self, "model", None)
        pipeline.music_dcae = getattr(self, "vae", None)
        pipeline.text_encoder_model = getattr(self, "text_encoder_1", None)
        pipeline.text_tokenizer = getattr(self, "tokenizer_1", None)
        pipeline.text_encoder = getattr(self, "text_encoder_1", None)
        pipeline.text_encoder_2 = getattr(self, "text_encoder_2", None)
        pipeline.text_encoder_3 = getattr(self, "text_encoder_3", None)
        pipeline.text_encoder_4 = getattr(self, "text_encoder_4", None)
        pipeline.lyric_tokenizer = getattr(self, "lyric_tokenizer", None)
        pipeline.lang_segment = getattr(self, "lang_segment", None)
        # Mark pipeline as loaded so it doesn't try to reload weights from disk
        pipeline.loaded = True
        return pipeline

    def validation_audio_sample_rate(self) -> Optional[int]:
        if self._is_v15_layout_active():
            return 48000
        return 44100

    def get_lyrics_embedder_modules(self, unwrap: bool = True) -> list[tuple[str, torch.nn.Module]]:
        """
        Return the ACE-Step lyrics embedder components (embedding, encoder, projection).
        """
        component = self.model
        if component is None:
            return []
        if unwrap:
            component = self.unwrap_model(component)
        modules: list[tuple[str, torch.nn.Module]] = []
        for name in ("lyric_embs", "lyric_encoder", "lyric_proj"):
            module = getattr(component, name, None)
            if module is not None:
                modules.append((name, module))
        return modules

    @classmethod
    def caption_field_preferences(cls, dataset_type: Optional[str] = None) -> list[str]:
        if dataset_type and str(dataset_type).lower() == "audio":
            return ["prompt", "lyrics", "tags"]
        return []

    @classmethod
    def register_config_requirements(cls):
        rules = [
            make_default_rule(
                field_name="tokenizer_max_length",
                default_value=256,
                message="ACE-Step defaults to 256 token UMT5 context.",
            ),
            make_default_rule(
                field_name="ace_step_ssl_loss_weight",
                default_value=0.1,
                message="Projection-alignment losses default to weight 0.1 for ACE-Step (matches upstream ssl_coeff).",
            ),
            make_default_rule(
                field_name="max_grad_norm",
                default_value=1.0,
                message="ACE-Step defaults to grad-norm clipping at 1.0 to tame early training spikes.",
            ),
            ConfigRule(
                field_name="dataset_type",
                rule_type=RuleType.CUSTOM,
                value=None,
                message="ACE-Step expects audio datasets. Configure `dataset_type: audio` for training backends.",
                error_level="warning",
            ),
        ]
        ConfigRegistry.register_rules("ace_step", rules)
        ConfigRegistry.register_validator(
            "ace_step",
            cls._validate_audio_dataset_usage,
            "Validates ACE-Step specific dataset requirements.",
        )

    @staticmethod
    def _validate_audio_dataset_usage(config: dict) -> List[ValidationResult]:
        dataset_type = (config or {}).get("dataset_type")
        if dataset_type and str(dataset_type).lower() != "audio":
            return [
                ValidationResult(
                    passed=False,
                    field="dataset_type",
                    message="ACE-Step requires audio datasets. Update your data backend configuration.",
                    level="warning",
                    suggestion="Set dataset_type: audio for every training backend when using ACE-Step.",
                )
            ]
        return []

    def _encode_prompts(self, prompts: list, is_negative_prompt: bool = False) -> Dict[str, torch.Tensor]:
        """
        Encode prompts with the UMT5 encoder used by ACE-Step.
        """
        if not isinstance(prompts, (list, tuple)):
            prompts = [prompts]
        tokenizer = self.tokenizers[0]
        if self._is_v15_layout_active():
            prompt_contexts = self._current_prompt_contexts or [{} for _ in prompts]
            prompts = [
                (
                    prepare_text_inputs(
                        tokenizer,
                        prompt,
                        self.text_tokenizer_max_length,
                        render=lambda text, context=context: self._build_v15_text_prompt(text, context),
                    )
                    if prompt
                    else ""
                )
                for prompt, context in zip(prompts, prompt_contexts, strict=True)
            ]
        else:
            prompts = prepare_text_inputs(tokenizer, prompts, self.text_tokenizer_max_length)
        text_encoder = self.text_encoders[0]
        tokenizer_kwargs = {
            "padding": True if not self._is_v15_layout_active() else "max_length",
            "truncation": True,
            "return_tensors": "pt",
            "max_length": self.text_tokenizer_max_length,
        }
        text_inputs = tokenizer(prompts, **tokenizer_kwargs)
        text_inputs = {k: v.to(self.accelerator.device) for k, v in text_inputs.items()}
        text_encoder_device = getattr(text_encoder, "device", None)
        if text_encoder_device is None:
            try:
                text_encoder_device = next(text_encoder.parameters()).device
            except (AttributeError, StopIteration, TypeError):
                text_encoder_device = None
        if text_encoder_device is not None and text_encoder_device != self.accelerator.device:
            text_encoder.to(self.accelerator.device, dtype=self.config.weight_dtype)
        text_encoder.eval()
        with torch.no_grad():
            if self._is_v15_layout_active():
                # The condition encoder consumes Qwen's padding states and the mask separately.
                encoder_outputs = text_encoder(input_ids=text_inputs["input_ids"])
            else:
                encoder_outputs = text_encoder(**text_inputs)
        prompt_embeds = encoder_outputs.last_hidden_state.to(dtype=self.config.weight_dtype)
        attention_mask = text_inputs.get("attention_mask")
        return {
            "prompt_embeds": prompt_embeds,
            "attention_masks": attention_mask,
        }

    def convert_text_embed_for_pipeline(self, text_embedding: Dict[str, torch.Tensor]) -> dict:
        return {
            "encoder_text_hidden_states": text_embedding["prompt_embeds"],
            "text_attention_mask": text_embedding.get("attention_masks"),
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding: Dict[str, torch.Tensor]) -> dict:
        return {
            "negative_encoder_text_hidden_states": text_embedding["prompt_embeds"].unsqueeze(0),
            "negative_text_attention_mask": text_embedding.get("attention_masks"),
        }

    def collate_prompt_embeds(self, text_encoder_output: list[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """
        Collate UMT5 embeddings so that:
        - prompt_embeds: (batch, seq, dim)
        - attention_masks: (batch, seq)
        """
        if not text_encoder_output:
            return {}

        def _norm_emb(t: torch.Tensor) -> torch.Tensor:
            # Expect [1, seq, dim] or [seq, dim]
            if t.dim() == 3 and t.shape[0] == 1:
                return t.squeeze(0)
            return t

        def _norm_mask(t: torch.Tensor) -> torch.Tensor:
            # Expect [1, seq] or [seq]
            if t.dim() == 2 and t.shape[0] == 1:
                return t.squeeze(0)
            return t

        embeds = [_norm_emb(e["prompt_embeds"]) for e in text_encoder_output]
        masks = [_norm_mask(e["attention_masks"]) for e in text_encoder_output if "attention_masks" in e]

        prompt_embeds = torch.stack(embeds, dim=0)
        attention_masks = torch.stack(masks, dim=0) if masks else None

        out: Dict[str, torch.Tensor] = {"prompt_embeds": prompt_embeds}
        if attention_masks is not None:
            out["attention_masks"] = attention_masks
        return out

    def _speaker_embedding_dim(self) -> int:
        component = getattr(self, "model", None)
        config = getattr(component, "config", None)
        if config is not None and getattr(config, "speaker_embedding_dim", None) is not None:
            return int(config.speaker_embedding_dim)
        return self.SPEAKER_EMBED_DIM

    def _build_audio_attention_mask(
        self,
        latents: torch.Tensor,
        latent_metadata: Optional[List[Dict]],
    ) -> torch.Tensor:
        """
        Create a per-token mask so the denoiser can ignore padded latent regions.
        """
        batch_size = latents.shape[0]
        seq_len = latents.shape[1] if self._is_v15_layout_active() and latents.ndim >= 2 else latents.shape[-1]
        mask = torch.ones(
            batch_size,
            seq_len,
            device=self.accelerator.device,
            dtype=self.config.weight_dtype,
        )
        if not latent_metadata:
            return mask

        def _infer_latent_length(meta: Dict, fallback: int) -> Optional[int]:
            # Prefer cached latent_lengths
            latent_lengths = meta.get("latent_lengths") or meta.get("latent_length")
            if latent_lengths is not None:
                return latent_lengths
            # Try deriving from raw sample lengths if present
            num_samples = meta.get("num_samples")
            if num_samples is None:
                return None
            try:
                sr = meta.get("sample_rate") or meta.get("sampling_rate") or meta.get("target_sampling_rate") or 48000
                stride = getattr(self.vae, "time_dimention_multiple", 8)
                return int(round((num_samples / sr) * 44100 / 512 / stride))
            except Exception:
                return None

        for idx, metadata in enumerate(latent_metadata):
            latent_lengths = None
            if isinstance(metadata, dict):
                latent_lengths = _infer_latent_length(metadata, seq_len)
            elif hasattr(metadata, "get"):
                try:
                    latent_lengths = _infer_latent_length(metadata, seq_len)
                except Exception:
                    latent_lengths = None
            if latent_lengths is None:
                continue
            if torch.is_tensor(latent_lengths):
                if latent_lengths.ndim == 0:
                    length_value = int(latent_lengths.item())
                elif latent_lengths.ndim == 1:
                    capped_idx = min(idx, latent_lengths.shape[0] - 1)
                    length_value = int(latent_lengths[capped_idx].item())
                else:
                    length_value = int(latent_lengths.flatten()[0].item())
            else:
                try:
                    length_value = int(latent_lengths)
                except (TypeError, ValueError):
                    continue
            length_value = max(0, min(seq_len, length_value))
            if length_value < seq_len:
                mask[idx, length_value:] = 0
        return mask

    def encode_cache_batch(self, vae, samples, metadata_entries: Optional[list] = None):
        """
        Use sample metadata (lyrics, lengths, etc.) while encoding audio with the VAE so
        cache entries can ship all ACE-Step specific conditioning data.
        """
        resolved_metadata = self._resolve_cache_metadata_entries(metadata_entries)
        if self._resolve_v15_layout(self._resolve_checkpoint_base()) is not None:
            with torch.no_grad():
                latents = vae.encode(samples).latent_dist.sample().transpose(1, 2).to(dtype=self.config.weight_dtype)
            payload: Any = {"latents": latents}
            latent_lengths = self._infer_v15_latent_lengths(samples, resolved_metadata, latents.shape[1])
            if latent_lengths is not None:
                payload["latent_lengths"] = latent_lengths
        else:
            payload = super().encode_cache_batch(vae, samples, metadata_entries)
        ssl_payload = None
        if not self._is_v15_layout_active():
            ssl_payload = self._compute_ssl_embeddings_for_cache(samples, resolved_metadata)
        lyrics_payload = self._extract_lyrics_from_metadata(resolved_metadata)
        if ssl_payload is None and lyrics_payload is None:
            return payload
        if not isinstance(payload, dict):
            payload = {"latents": payload}
        if ssl_payload is not None:
            payload["ssl_hidden_states"] = ssl_payload
        if lyrics_payload is not None:
            payload["lyrics"] = lyrics_payload
        return payload

    def _resolve_cache_metadata_entries(self, metadata_entries: Optional[list]) -> List[Dict]:
        if not metadata_entries:
            return []
        resolved = []
        for entry in metadata_entries:
            metadata = {}
            if isinstance(entry, dict):
                metadata = entry.get("metadata") or {}
                if not metadata:
                    filepath = entry.get("filepath")
                    backend_id = entry.get("data_backend_id")
                    if filepath is not None and backend_id is not None:
                        metadata = StateTracker.get_metadata_by_filepath(filepath, backend_id) or {}
            resolved.append(metadata or {})
        return resolved

    def _extract_lyrics_from_metadata(self, metadata_entries: List[Dict]):
        if not metadata_entries:
            return None
        lyrics = []
        has_lyrics = False
        for entry in metadata_entries:
            lyric_value = None
            if isinstance(entry, dict):
                lyric_value = entry.get("lyrics")
            lyrics.append(lyric_value)
            if lyric_value:
                has_lyrics = True
        if not has_lyrics:
            return None
        return lyrics

    def _ensure_ssl_models(self):
        if self._ssl_models_ready:
            return
        try:
            self.mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True).eval()
            self.mert_model.requires_grad_(False).to(self._ssl_device)
        except Exception as exc:
            logger.warning("Failed to load MERT SSL encoder: %s", exc)
            self.mert_model = None
        try:
            self.hubert_model = AutoModel.from_pretrained("utter-project/mHuBERT-147").eval()
            self.hubert_model.requires_grad_(False).to(self._ssl_device)
        except Exception as exc:
            logger.warning("Failed to load mHuBERT SSL encoder: %s", exc)
            self.hubert_model = None
        if self.mert_model is not None:
            self.resampler_mert = torchaudio.transforms.Resample(orig_freq=48000, new_freq=24000).to(self._ssl_device)
        if self.hubert_model is not None:
            self.resampler_mhubert = torchaudio.transforms.Resample(orig_freq=48000, new_freq=16000).to(self._ssl_device)
        self._ssl_models_ready = True

    def _infer_mert_ssl(self, target_wavs: torch.Tensor, wav_lengths: torch.Tensor):
        if self.mert_model is None or self.resampler_mert is None:
            return None
        target_wavs = target_wavs.to(device=self._ssl_device, dtype=torch.float32)
        wav_lengths = wav_lengths.to(device=self._ssl_device, dtype=torch.long)
        mert_input = self.resampler_mert(target_wavs.mean(dim=1))
        bsz = target_wavs.shape[0]
        actual_lengths_24k = wav_lengths // 2

        means = torch.stack([mert_input[i, : actual_lengths_24k[i]].mean() for i in range(bsz)])
        vars = torch.stack([mert_input[i, : actual_lengths_24k[i]].var() for i in range(bsz)])
        mert_input = (mert_input - means.view(-1, 1)) / torch.sqrt(vars.view(-1, 1) + 1e-7)

        chunk_size = 24000 * 5
        num_chunks_per_audio = (actual_lengths_24k + chunk_size - 1) // chunk_size

        all_chunks = []
        chunk_actual_lengths = []
        for i in range(bsz):
            audio = mert_input[i]
            actual_length = actual_lengths_24k[i]
            for start in range(0, actual_length, chunk_size):
                end = min(start + chunk_size, actual_length)
                chunk = audio[start:end]
                if len(chunk) < chunk_size:
                    chunk = F.pad(chunk, (0, chunk_size - len(chunk)))
                all_chunks.append(chunk)
                chunk_actual_lengths.append(end - start)

        if not all_chunks:
            return None

        all_chunks = torch.stack(all_chunks, dim=0).to(self._ssl_device)
        with torch.no_grad():
            hidden_states = self.mert_model(all_chunks).last_hidden_state

        chunk_features = [(length + 319) // 320 for length in chunk_actual_lengths]
        chunk_hidden_states = [hidden_states[i, : chunk_features[i], :] for i in range(len(all_chunks))]

        mert_ssl_hidden_states = []
        chunk_idx = 0
        for i in range(bsz):
            audio_chunks = chunk_hidden_states[chunk_idx : chunk_idx + num_chunks_per_audio[i]]
            if not audio_chunks:
                mert_ssl_hidden_states.append(torch.zeros(1, self.mert_model.config.hidden_size))
            else:
                mert_ssl_hidden_states.append(torch.cat(audio_chunks, dim=0))
            chunk_idx += num_chunks_per_audio[i]
        return mert_ssl_hidden_states

    def _infer_mhubert_ssl(self, target_wavs: torch.Tensor, wav_lengths: torch.Tensor):
        if self.hubert_model is None or self.resampler_mhubert is None:
            return None
        target_wavs = target_wavs.to(device=self._ssl_device, dtype=torch.float32)
        wav_lengths = wav_lengths.to(device=self._ssl_device, dtype=torch.long)
        mhubert_input = self.resampler_mhubert(target_wavs.mean(dim=1))
        bsz = target_wavs.shape[0]
        actual_lengths_16k = wav_lengths // 3

        means = torch.stack([mhubert_input[i, : actual_lengths_16k[i]].mean() for i in range(bsz)])
        vars = torch.stack([mhubert_input[i, : actual_lengths_16k[i]].var() for i in range(bsz)])
        mhubert_input = (mhubert_input - means.view(-1, 1)) / torch.sqrt(vars.view(-1, 1) + 1e-7)

        chunk_size = 16000 * 30
        num_chunks_per_audio = (actual_lengths_16k + chunk_size - 1) // chunk_size
        all_chunks = []
        chunk_actual_lengths = []
        for i in range(bsz):
            audio = mhubert_input[i]
            actual_length = actual_lengths_16k[i]
            for start in range(0, actual_length, chunk_size):
                end = min(start + chunk_size, actual_length)
                chunk = audio[start:end]
                if len(chunk) < chunk_size:
                    chunk = F.pad(chunk, (0, chunk_size - len(chunk)))
                all_chunks.append(chunk)
                chunk_actual_lengths.append(end - start)

        if not all_chunks:
            return None

        all_chunks = torch.stack(all_chunks, dim=0).to(self._ssl_device)
        with torch.no_grad():
            hidden_states = self.hubert_model(all_chunks).last_hidden_state

        chunk_features = [(length + 319) // 320 for length in chunk_actual_lengths]
        chunk_hidden_states = [hidden_states[i, : chunk_features[i], :] for i in range(len(all_chunks))]

        mhubert_ssl_hidden_states = []
        chunk_idx = 0
        for i in range(bsz):
            audio_chunks = chunk_hidden_states[chunk_idx : chunk_idx + num_chunks_per_audio[i]]
            if not audio_chunks:
                mhubert_ssl_hidden_states.append(torch.zeros(1, self.hubert_model.config.hidden_size))
            else:
                mhubert_ssl_hidden_states.append(torch.cat(audio_chunks, dim=0))
            chunk_idx += num_chunks_per_audio[i]
        return mhubert_ssl_hidden_states

    def _compute_ssl_embeddings_for_cache(self, waveforms: torch.Tensor, metadata_entries: List[Dict]):
        if waveforms is None or len(metadata_entries) == 0:
            return None
        if waveforms.ndim != 3:
            return None
        self._ensure_ssl_models()
        if self.mert_model is None and self.hubert_model is None:
            return None
        wav_tensor = waveforms.detach().to(device=self._ssl_device, dtype=torch.float32)
        default_length = wav_tensor.shape[-1]
        lengths = []
        for meta in metadata_entries:
            if isinstance(meta, dict):
                length = meta.get("num_samples")
            else:
                length = None
            lengths.append(int(length or default_length))
        wav_lengths = torch.tensor(lengths, dtype=torch.long)
        outputs = [[] for _ in range(wav_tensor.shape[0])]
        if self.mert_model is not None:
            mert_states = self._infer_mert_ssl(wav_tensor, wav_lengths)
            if mert_states:
                for idx, state in enumerate(mert_states):
                    outputs[idx].append(state.cpu())
        if self.hubert_model is not None:
            mhubert_states = self._infer_mhubert_ssl(wav_tensor, wav_lengths)
            if mhubert_states:
                for idx, state in enumerate(mhubert_states):
                    outputs[idx].append(state.cpu())
        if not any(entry for entry in outputs):
            return None
        return outputs

    def _gather_cached_ssl(self, latent_metadata: Optional[List[Dict]]):
        if not latent_metadata:
            return None
        samples = []
        for metadata in latent_metadata:
            if isinstance(metadata, dict):
                samples.append(metadata.get("ssl_hidden_states"))
            else:
                samples.append(None)
        if not any(samples):
            return None
        per_encoder = [[] for _ in range(len(self.SSL_ENCODER_NAMES))]
        for sample_ssl in samples:
            for idx in range(len(self.SSL_ENCODER_NAMES)):
                tensor = None
                if sample_ssl and idx < len(sample_ssl):
                    tensor = sample_ssl[idx]
                if tensor is None:
                    tensor = torch.zeros(1, self.SSL_LATENT_DIMS[idx], dtype=self.config.weight_dtype)
                else:
                    tensor = tensor.clone()
                per_encoder[idx].append(tensor)
        return per_encoder

    def _tokenize_lyrics_batch(self, lyrics_list: List[Optional[str]]) -> tuple[torch.Tensor, torch.Tensor]:
        token_tensors = []
        mask_tensors = []
        for lyrics in lyrics_list:
            token_ids = self._tokenize_single_lyrics(lyrics) if lyrics else []
            if not token_ids:
                token_ids = [0]
                mask_tensor = torch.zeros(1, dtype=torch.long)
            else:
                mask_tensor = torch.ones(len(token_ids), dtype=torch.long)
            token_tensors.append(torch.tensor(token_ids, dtype=torch.long))
            mask_tensors.append(mask_tensor)
        padded_ids = pad_sequence(token_tensors, batch_first=True, padding_value=0)
        padded_mask = pad_sequence(mask_tensors, batch_first=True, padding_value=0)
        return padded_ids, padded_mask

    def _tokenize_single_lyrics(self, lyrics: Optional[str]) -> List[int]:
        if not lyrics:
            return []
        lines = lyrics.split("\n")
        lyric_token_idx = [261]
        for line in lines:
            line = line.strip()
            if not line:
                lyric_token_idx += [2]
                continue
            lang = self._detect_lyrics_language(line)
            if lang not in SUPPORT_LANGUAGES:
                lang = "en"
            if "zh" in lang:
                lang = "zh"
            if "spa" in lang:
                lang = "es"
            try:
                if structure_pattern.match(line):
                    token_idx = self.lyric_tokenizer.encode(line, "en")
                else:
                    token_idx = self.lyric_tokenizer.encode(line, lang)
                lyric_token_idx = lyric_token_idx + token_idx + [2]
            except Exception as exc:
                logger.debug("Lyric tokenization failed for line '%s': %s", line, exc)
        return lyric_token_idx

    def _detect_lyrics_language(self, text: str) -> str:
        language = "en"
        try:
            _ = self.lang_segment.getTexts(text)
            lang_counts = self.lang_segment.getCounts()
            if lang_counts:
                language = lang_counts[0][0]
                if len(lang_counts) > 1 and language == "en":
                    language = lang_counts[1][0]
        except Exception:
            language = "en"
        if language not in SUPPORT_LANGUAGES:
            language = "en"
        if "zh" in language:
            language = "zh"
        if "spa" in language:
            language = "es"
        return language

    def _prepare_conditioning_features(self, batch: dict):
        """
        Ensure speaker/lyric condition tensors exist for every sample.
        """
        latent_batch = batch.get("latent_batch")
        if latent_batch is None:
            raise ValueError("ACEStep requires VAE latents to prepare conditioning features.")
        batch_size = latent_batch.shape[0]

        speaker_embeds = batch.get("speaker_embeds")
        if speaker_embeds is None:
            speaker_embeds = torch.zeros(
                batch_size,
                self._speaker_embedding_dim(),
                dtype=self.config.weight_dtype,
            )
        batch["speaker_embeds"] = speaker_embeds

        lyric_token_ids = batch.get("lyric_token_ids")
        if lyric_token_ids is None:
            lyric_token_ids = torch.zeros(batch_size, 1, dtype=torch.long)
        elif not torch.is_tensor(lyric_token_ids):
            lyric_token_ids = torch.tensor(lyric_token_ids, dtype=torch.long)
        batch["lyric_token_ids"] = lyric_token_ids

        lyric_mask = batch.get("lyric_mask")
        if lyric_mask is None:
            lyric_mask = torch.zeros_like(lyric_token_ids)
        elif not torch.is_tensor(lyric_mask):
            lyric_mask = torch.tensor(lyric_mask, dtype=torch.long)
        batch["lyric_mask"] = lyric_mask

    def get_trained_component(self, base_model: bool = False, unwrap_model: bool = True):
        if not self._is_v15_layout_active():
            return super().get_trained_component(base_model=base_model, unwrap_model=unwrap_model)
        component = self.model
        if unwrap_model:
            return self.unwrap_model(model=component)
        return component

    def add_lora_adapter(self):
        if not self._is_v15_layout_active():
            return super().add_lora_adapter()

        from peft import LoraConfig, get_peft_model

        from simpletuner.helpers.training.adapter import load_lora_weights
        from simpletuner.helpers.utils import ramtorch as ramtorch_utils

        target_modules = self.get_lora_target_layers()
        save_modules = self.get_lora_save_layers()
        addkeys, misskeys = [], []

        lora_config_cls = LoraConfig
        lora_config_kwargs = {}
        if getattr(self.config, "peft_lora_mode", None) is not None:
            if self.config.peft_lora_mode.lower() == "singlora":
                from peft_singlora import SingLoRAConfig, setup_singlora

                lora_config_cls = SingLoRAConfig
                lora_config_kwargs = {
                    "ramp_up_steps": self.config.singlora_ramp_up_steps or 100,
                }
                logger.info("Enabling SingLoRA for ACE-Step v1.5 decoder LoRA training.")
                setup_singlora()

        self.lora_config = lora_config_cls(
            r=self.config.lora_rank,
            lora_alpha=(self.config.lora_alpha if self.config.lora_alpha is not None else self.config.lora_rank),
            lora_dropout=self.config.lora_dropout,
            init_lora_weights=self.config.lora_initialisation_style,
            target_modules=target_modules,
            modules_to_save=save_modules,
            exclude_modules=self.DEFAULT_LORA_EXCLUDE_TARGETS,
            use_dora=getattr(self.config, "use_dora", False),
            **lora_config_kwargs,
        )

        if self._ramtorch_enabled():
            ramtorch_utils.register_lora_custom_module(self.lora_config)

        self.model = get_peft_model(self.model, self.lora_config)

        if getattr(self.config, "init_lora", None):
            addkeys, misskeys = load_lora_weights(
                {self.MODEL_TYPE.value: self.model},
                self.config.init_lora,
                use_dora=getattr(self.config, "use_dora", False),
            )

        return addkeys, misskeys

    def prepare_batch(self, batch: dict, state: dict) -> dict:
        """
        Mirror the upstream ACE-Step training preprocess: build masks from cached latent lengths,
        sample logit-normal timesteps, derive sigmas from the FlowMatch scheduler, add noise,
        and apply simple CFG-style conditioning dropout.
        """
        if not batch:
            return batch

        latent_batch = batch.get("latent_batch")
        if latent_batch is None:
            raise ValueError("ACEStep training batch is missing VAE latents.")
        if batch.get("prompt_embeds") is None:
            raise ValueError(
                "ACE-Step requires cached UMT5 embeddings, but none were provided. Rebuild the text embed cache."
            )

        if self._is_v15_layout_active():
            latent_metadata = batch.get("latent_metadata")
            batch["latent_attention_mask"] = self._build_audio_attention_mask(latent_batch, latent_metadata)

            lyrics = batch.get("lyrics")
            if not lyrics:
                lyrics = self._extract_lyrics_from_metadata(latent_metadata)
                if lyrics:
                    batch["lyrics"] = lyrics

            if batch.get("encoder_attention_mask") is None:
                pe = batch["prompt_embeds"]
                mask_shape = pe.shape[:2] if pe.dim() >= 2 else (pe.shape[0], 1)
                batch["encoder_attention_mask"] = torch.ones(mask_shape, dtype=torch.long)

            device = self.accelerator.device
            dtype = self.v15_condition_model_dtype
            latents = latent_batch.to(device=device, dtype=dtype)
            batch_size = latents.shape[0]
            attention_mask = batch["latent_attention_mask"].to(device=device, dtype=dtype)
            text_hidden_states = batch["prompt_embeds"].to(device=device, dtype=dtype)
            text_attention_mask = batch["encoder_attention_mask"].to(device=device, dtype=torch.long)

            self._ensure_v15_condition_model_dtype()
            normalized_lyrics = self._normalize_v15_lyrics_inputs(lyrics, batch_size=batch_size)
            lyric_hidden_states, lyric_attention_mask = self._embed_v15_lyrics_batch(normalized_lyrics)
            encoder_hidden_states, encoder_attention_mask = self._run_v15_encoder(
                text_hidden_states=text_hidden_states,
                text_attention_mask=text_attention_mask,
                lyric_hidden_states=lyric_hidden_states,
                lyric_attention_mask=lyric_attention_mask,
            )
            encoder_hidden_states = encoder_hidden_states.to(device=device, dtype=dtype)
            encoder_attention_mask = encoder_attention_mask.to(device=device, dtype=torch.long)

            noise = torch.randn_like(latents, device=device, dtype=dtype)
            mixflow_batch = None
            if self._mixflow_enabled():
                mixflow_batch = {"latents": latents, "noise": noise, "input_noise": noise}
                mixflow_batch["sigmas"], mixflow_batch["timesteps"] = self.sample_flow_sigmas(
                    batch=mixflow_batch,
                    state=state,
                )
                self._prepare_flow_noisy_latents(mixflow_batch)
                timesteps = mixflow_batch["timesteps"].to(device=device, dtype=dtype)
                noisy_latents = mixflow_batch["noisy_latents"]
            else:
                timesteps = self._sample_v15_timesteps(latents.shape[0], device=device, dtype=dtype)
                timestep_view = timesteps.view(latents.shape[0], *([1] * (latents.ndim - 1)))
                noisy_latents = timestep_view * noise + (1.0 - timestep_view) * latents
            if not torch.isfinite(noisy_latents).all():
                raise ValueError(
                    f"Non-finite noisy_latents detected (min={noisy_latents.min().item()}, max={noisy_latents.max().item()})"
                )

            is_training = not state.get("is_validation", False) if isinstance(state, dict) else True
            if is_training:
                full_model = self.unwrap_model(model=self.model)
                null_condition_emb = getattr(full_model, "null_condition_emb", None)
                if null_condition_emb is not None:
                    keep_mask = (torch.rand(size=(latents.shape[0],), device=device, dtype=dtype) >= 0.15).view(-1, 1, 1)
                    null_condition_emb = null_condition_emb.to(device=device, dtype=dtype).expand_as(encoder_hidden_states)
                    encoder_hidden_states = torch.where(keep_mask > 0, encoder_hidden_states, null_condition_emb)

            context_latents = self._build_v15_context_latents(latents.shape[1], latents.shape[0], device, dtype)

            prepared = {
                "data_backend_id": batch.get("data_backend_id"),
                "latents": latents,
                "noise": noise,
                "noisy_latents": noisy_latents,
                "sigmas": timesteps,
                "timesteps": timesteps,
                "attention_mask": attention_mask,
                "encoder_hidden_states": encoder_hidden_states,
                "encoder_attention_mask": encoder_attention_mask,
                "context_latents": context_latents,
                "flow_target": noise - latents,
            }
            if mixflow_batch is not None:
                prepared["sigmas"] = mixflow_batch["sigmas"]
                prepared["mixflow_interpolation_sigmas"] = mixflow_batch["mixflow_interpolation_sigmas"]
            return prepared

        latent_metadata = batch.get("latent_metadata")
        batch["latent_attention_mask"] = self._build_audio_attention_mask(latent_batch, latent_metadata)
        lyrics = batch.get("lyrics")
        if not lyrics:
            lyrics = self._extract_lyrics_from_metadata(latent_metadata)
            if lyrics:
                batch["lyrics"] = lyrics
        if lyrics:
            lyric_token_ids, lyric_mask = self._tokenize_lyrics_batch(lyrics)
            batch["lyric_token_ids"] = lyric_token_ids
            batch["lyric_mask"] = lyric_mask
        # Ensure text attention mask is present and 2D
        if batch.get("encoder_attention_mask") is None and batch.get("prompt_embeds") is not None:
            pe = batch["prompt_embeds"]
            mask_shape = pe.shape[:2] if pe.dim() >= 2 else (pe.shape[0], 1)
            batch["encoder_attention_mask"] = torch.ones(mask_shape, dtype=torch.float32)
        self._prepare_conditioning_features(batch)

        # Move cached tensors to device
        device = self.accelerator.device
        dtype = getattr(self.config, "weight_dtype", torch.float32)
        latents = latent_batch.to(device=device, dtype=dtype)
        attention_mask = batch["latent_attention_mask"].to(device=device, dtype=dtype)
        encoder_hidden_states = batch["prompt_embeds"].to(device=device, dtype=dtype)
        text_attention_mask = batch.get("encoder_attention_mask")
        if text_attention_mask is not None:
            text_attention_mask = batch["encoder_attention_mask"].to(device=device, dtype=dtype)
        speaker_embeds = batch["speaker_embeds"].to(device=device, dtype=dtype)
        lyric_token_ids = batch["lyric_token_ids"].to(device=device, dtype=torch.long)
        lyric_mask = batch["lyric_mask"].to(device=device, dtype=torch.long)

        bsz = latents.shape[0]
        noise = torch.randn_like(latents, device=device, dtype=dtype)
        if self._mixflow_enabled():
            flow_batch = {"latents": latents, "noise": noise, "input_noise": noise}
            flow_batch["sigmas"], flow_batch["timesteps"] = self.sample_flow_sigmas(batch=flow_batch, state=state)
            self._prepare_flow_noisy_latents(flow_batch)
            sigmas_expanded = flow_batch["sigmas"]
            timesteps = flow_batch["timesteps"]
            noisy_latents = flow_batch["noisy_latents"]
        else:
            sampling_batch = dict(batch)
            sampling_batch["latents"] = latents
            sigmas, timesteps = self.sample_flow_sigmas(batch=sampling_batch, state=state)
            view_shape = [bsz] + [1] * (latents.ndim - 1)
            sigmas_expanded = sigmas.view(*view_shape).to(dtype=dtype)
            noisy_latents = sigmas_expanded * noise + (1.0 - sigmas_expanded) * latents
        if not torch.isfinite(noisy_latents).all():
            raise ValueError(
                f"Non-finite noisy_latents detected (min={noisy_latents.min().item()}, max={noisy_latents.max().item()})"
            )

        # Apply classifier-free guidance style dropout during training.
        is_training = not state.get("is_validation", False) if isinstance(state, dict) else True
        if is_training:
            text_keep_mask = (torch.rand(size=(bsz,), device=device) >= 0.15).float().view(bsz, 1, 1)
            encoder_hidden_states = encoder_hidden_states * text_keep_mask

            speaker_keep_mask = (torch.rand(size=(bsz,), device=device) >= 0.50).float().view(bsz, 1)
            speaker_embeds = speaker_embeds * speaker_keep_mask

            lyric_keep_mask = (torch.rand(size=(bsz,), device=device) >= 0.15).float().view(bsz, 1)
            lyric_token_ids = (lyric_token_ids * lyric_keep_mask).to(dtype=torch.long)
            lyric_mask = (lyric_mask * lyric_keep_mask).to(dtype=torch.long)

        prepared = {
            "data_backend_id": batch.get("data_backend_id"),
            "latents": latents,
            "noisy_latents": noisy_latents,
            "sigmas": sigmas_expanded,
            "timesteps": timesteps.to(device=device, dtype=dtype),
            "attention_mask": attention_mask,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_attention_mask": text_attention_mask,
            "speaker_embeds": speaker_embeds,
            "lyric_token_ids": lyric_token_ids,
            "lyric_mask": lyric_mask,
        }
        if self._mixflow_enabled():
            prepared["mixflow_interpolation_sigmas"] = flow_batch["mixflow_interpolation_sigmas"]

        ssl_hidden_states = self._gather_cached_ssl(latent_metadata)
        if ssl_hidden_states is not None:
            prepared["ssl_hidden_states"] = [
                [tensor.to(device, dtype=dtype) for tensor in encoder_states] for encoder_states in ssl_hidden_states
            ]

        return prepared

    def sample_flow_sigmas(self, batch: dict, state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        ACE-Step mirrors the upstream trainer: sample timesteps via a logit-normal,
        then look up sigmas from FlowMatchEulerDiscreteScheduler.
        """
        if self._mixflow_enabled():
            return super().sample_flow_sigmas(batch=batch, state=state)
        bsz = batch["latents"].shape[0]
        timesteps_tensor = self.noise_schedule.timesteps.to(self.accelerator.device)
        sigmas_tensor = self.noise_schedule.sigmas.to(self.accelerator.device)

        mean = getattr(self.config, "logit_mean", 0.0)
        std = getattr(self.config, "logit_std", 1.0)
        if self._uses_flow_cubic_schedule():
            u = self._sample_flow_cubic_values(bsz, self.accelerator.device)
        else:
            u = torch.normal(mean=mean, std=std, size=(bsz,), device=self.accelerator.device).sigmoid()
        indices = (u * (timesteps_tensor.shape[0] - 1)).long().clamp(0, timesteps_tensor.shape[0] - 1)
        timesteps = timesteps_tensor[indices]
        sigmas = sigmas_tensor[indices]
        # Flow sigmas are expected to be 1D; expand happens later via expand_sigmas.
        return sigmas, timesteps

    def scheduled_sampling_prediction(self, prediction, noisy, sigma):
        if self._is_v15_layout_active():
            return prediction
        # The legacy decoder exposes a preconditioned x0 prediction.
        return (noisy - prediction) / sigma.clamp_min(1e-8)

    def flow_matching_timesteps_from_sigmas(
        self,
        sigmas: torch.Tensor,
        *,
        reference_timesteps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._is_v15_layout_active():
            return sigmas
        return super().flow_matching_timesteps_from_sigmas(sigmas, reference_timesteps=reference_timesteps)

    def model_predict(self, prepared_batch: dict) -> Dict[str, object]:
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch)
            model_output = self._model_predict_single(prepared_batch)
            model_output["xm_candidate_count"] = self.xm_config.candidate_count
            return model_output
        return self._model_predict_single(prepared_batch)

    def _repeat_xm_candidate_value(self, value, candidate_count: int, batch_size: int):
        if torch.is_tensor(value):
            if value.ndim == 0 or value.shape[0] != batch_size:
                return value
            return self._repeat_xm_candidate_tensor(value, candidate_count)
        if isinstance(value, list):
            if len(value) == batch_size:
                return list(value) * candidate_count
            return [self._repeat_xm_candidate_value(item, candidate_count, batch_size) for item in value]
        if isinstance(value, tuple):
            if len(value) == batch_size:
                return tuple(list(value) * candidate_count)
            return tuple(self._repeat_xm_candidate_value(item, candidate_count, batch_size) for item in value)
        return value

    def _repeat_xm_ssl_hidden_states(self, value, candidate_count: int, batch_size: int):
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("ACE-Step XM expected ssl_hidden_states to be an encoder-major list.")
        expanded = []
        for encoder_states in value:
            if not isinstance(encoder_states, list):
                expanded.append(self._repeat_xm_candidate_value(encoder_states, candidate_count, batch_size))
                continue
            if len(encoder_states) != batch_size:
                raise ValueError(
                    "ACE-Step XM expected each ssl_hidden_states encoder entry to contain one tensor per sample."
                )
            expanded.append(list(encoder_states) * candidate_count)
        return expanded

    def _prepare_xm_noise_candidates(self, prepared_batch: dict) -> dict:
        xm_config = self.xm_config
        candidate_count = int(xm_config.candidate_count)
        latents = prepared_batch.get("latents")
        timesteps = prepared_batch.get("timesteps")
        if not torch.is_tensor(latents) or not torch.is_tensor(timesteps):
            raise ValueError("ACE-Step XM noise-candidate training requires latents and timesteps tensors.")
        if "noisy_latents" not in prepared_batch:
            raise ValueError("ACE-Step XM noise-candidate training requires prepared noisy_latents.")
        if prepared_batch.get("target") is not None:
            raise ValueError("ACE-Step XM noise-candidate training cannot be used with an explicit prepared target.")

        batch_size = latents.shape[0]
        expanded_batch = {}
        for key, value in prepared_batch.items():
            if key == "ssl_hidden_states":
                expanded_batch[key] = self._repeat_xm_ssl_hidden_states(value, candidate_count, batch_size)
            else:
                expanded_batch[key] = self._repeat_xm_candidate_value(value, candidate_count, batch_size)

        expanded_latents = expanded_batch["latents"]
        candidate_noise = torch.randn_like(expanded_latents)
        sigma_source = expanded_batch.get("mixflow_interpolation_sigmas")
        if sigma_source is None:
            sigma_source = expanded_batch.get("sigmas")
        if torch.is_tensor(sigma_source):
            interpolation_grid = self._expand_sigma_values(sigma_source, expanded_latents)
            expanded_batch["noisy_latents"] = (
                1.0 - interpolation_grid
            ) * expanded_latents + interpolation_grid * candidate_noise
        elif self._is_v15_layout_active():
            timestep_grid = (
                expanded_batch["timesteps"]
                .reshape(expanded_latents.shape[0], -1)[:, 0]
                .view(expanded_latents.shape[0], *([1] * (expanded_latents.ndim - 1)))
            )
            timestep_grid = timestep_grid.to(device=expanded_latents.device, dtype=expanded_latents.dtype)
            expanded_batch["noisy_latents"] = timestep_grid * candidate_noise + (1.0 - timestep_grid) * expanded_latents
        else:
            raise ValueError("ACE-Step XM noise-candidate training requires sigmas for non-v1.5 flow interpolation.")

        expanded_batch["noise"] = candidate_noise
        expanded_batch["input_noise"] = candidate_noise
        expanded_batch["flow_target"] = candidate_noise - expanded_latents
        expanded_batch["xm_candidate_count"] = candidate_count
        expanded_batch["xm_original_batch_size"] = batch_size

        prepared_batch.clear()
        prepared_batch.update(expanded_batch)
        return prepared_batch

    def _model_predict_single(self, prepared_batch: dict) -> Dict[str, object]:
        transformer = self.get_trained_component(unwrap_model=False)
        if transformer is None:
            raise ValueError("ACE-Step transformer has not been loaded before model_predict was invoked.")

        if self._is_v15_layout_active():
            self._ensure_v15_condition_model_dtype()
            full_model = self.unwrap_model(model=self.model)
            decoder = getattr(full_model, "decoder", None)
            if decoder is None and hasattr(full_model, "base_model"):
                base_model = getattr(full_model.base_model, "model", full_model.base_model)
                decoder = getattr(base_model, "decoder", None)
            if decoder is None:
                raise ValueError("ACE-Step v1.5 condition model does not expose a decoder module.")
            call_kwargs = {
                "hidden_states": prepared_batch["noisy_latents"],
                "timestep": prepared_batch["timesteps"],
                "attention_mask": self._v15_flash_attention_mask(prepared_batch["attention_mask"]),
                "encoder_hidden_states": prepared_batch["encoder_hidden_states"],
                "encoder_attention_mask": self._v15_flash_attention_mask(prepared_batch.get("encoder_attention_mask")),
                "context_latents": prepared_batch["context_latents"],
                "timestep_r": prepared_batch["timesteps"],
            }
            call_kwargs.update(
                self._get_flowmap_r_timestep_forward_kwargs(
                    prepared_batch,
                    target=getattr(decoder, "forward", decoder),
                    kwarg_name="timestep_r",
                )
            )
            output = decoder(**call_kwargs)
            flow_pred = output[0] if isinstance(output, (tuple, list)) else getattr(output, "sample", None)
            if flow_pred is None and hasattr(output, "__getitem__"):
                flow_pred = output[0]
            if flow_pred is None:
                raise ValueError("ACE-Step v1.5 decoder did not return a flow prediction tensor.")
            if not torch.isfinite(flow_pred).all():

                def _tensor_summary(name: str, tensor: Optional[torch.Tensor]) -> str:
                    if not torch.is_tensor(tensor):
                        return f"{name}=None"
                    finite = torch.isfinite(tensor)
                    if not finite.any():
                        return f"{name}=shape{tuple(tensor.shape)} dtype={tensor.dtype} all_nonfinite"
                    sample = tensor.detach()[finite].float()
                    return (
                        f"{name}=shape{tuple(tensor.shape)} dtype={tensor.dtype} "
                        f"min={sample.min().item()} max={sample.max().item()} mean={sample.mean().item()}"
                    )

                raise ValueError(
                    "Non-finite model_prediction detected: "
                    + "; ".join(
                        [
                            _tensor_summary("noisy_latents", prepared_batch.get("noisy_latents")),
                            _tensor_summary("timesteps", prepared_batch.get("timesteps")),
                            _tensor_summary("attention_mask", prepared_batch.get("attention_mask")),
                            _tensor_summary("encoder_hidden_states", prepared_batch.get("encoder_hidden_states")),
                            _tensor_summary("encoder_attention_mask", prepared_batch.get("encoder_attention_mask")),
                            _tensor_summary("context_latents", prepared_batch.get("context_latents")),
                            _tensor_summary("flow_pred", flow_pred),
                        ]
                    )
                )
            return {
                "model_prediction": flow_pred,
                "proj_losses": None,
                "hidden_states_buffer": None,
            }

        hidden_states_buffer = self._new_hidden_state_buffer()
        noise_latents = prepared_batch["noisy_latents"]
        attention_mask = prepared_batch["attention_mask"]
        text_hidden_states = prepared_batch["encoder_hidden_states"]
        text_attention_mask = prepared_batch.get("encoder_attention_mask")
        speaker_embeds = prepared_batch["speaker_embeds"]
        lyric_token_ids = prepared_batch["lyric_token_ids"]
        lyric_mask = prepared_batch["lyric_mask"]
        timesteps = prepared_batch["timesteps"].to(device=noise_latents.device, dtype=noise_latents.dtype)
        sigmas = prepared_batch["sigmas"]
        ssl_hidden_states = prepared_batch.get("ssl_hidden_states")

        call_kwargs = {
            "hidden_states": noise_latents,
            "attention_mask": attention_mask,
            "encoder_text_hidden_states": text_hidden_states,
            "text_attention_mask": text_attention_mask,
            "speaker_embeds": speaker_embeds,
            "lyric_token_idx": lyric_token_ids,
            "lyric_mask": lyric_mask,
            "timestep": timesteps,
            "timestep_sign": (
                prepared_batch.get("twinflow_time_sign") if getattr(self.config, "twinflow_enabled", False) else None
            ),
            "ssl_hidden_states": ssl_hidden_states,
            "return_dict": True,
            "hidden_states_buffer": hidden_states_buffer,
        }
        self._apply_flowmap_r_timestep_kwargs(
            call_kwargs,
            prepared_batch,
            target=getattr(transformer, "forward", transformer),
        )
        output = transformer(**call_kwargs)

        # Precondition velocity to data prediction: x0_hat = noisy - sigma * v_theta(noisy, sigma)
        data_pred = (-sigmas) * output.sample + noise_latents
        if not torch.isfinite(data_pred).all():
            raise ValueError(
                f"Non-finite model_prediction detected (min={data_pred.min().item()}, max={data_pred.max().item()})"
            )

        return {
            "model_prediction": data_pred,
            "proj_losses": output.proj_losses,
            "crepa_hidden_states": self._select_crepa_hidden_states(prepared_batch, hidden_states_buffer),
            "hidden_states_buffer": hidden_states_buffer,
        }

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

    def _xm_noise_loss_with_logs(
        self,
        prepared_batch: dict,
        model_output: dict,
        *,
        candidate_count: int,
        apply_conditioning_mask: bool,
    ):
        loss_tensor = self._xm_loss_tensor(
            prepared_batch,
            model_output,
            apply_conditioning_mask=apply_conditioning_mask,
        )
        selected_loss, winner_indices, candidate_losses = self._select_xm_winning_loss_tensor(
            loss_tensor,
            prepared_batch,
            model_output,
            candidate_count=candidate_count,
            family_name="ACE-Step",
        )
        return selected_loss, self._xm_candidate_logs(
            selected_loss,
            candidate_losses,
            winner_indices,
            candidate_count,
        )

    def _xm_loss_tensor(self, prepared_batch: dict, model_output: dict, apply_conditioning_mask: bool) -> torch.Tensor:
        model_pred = model_output.get("model_prediction")
        if model_pred is None:
            model_pred = model_output.get("sample")
        if model_pred is None:
            raise ValueError("ACE-Step XM loss requires model_prediction.")
        target = prepared_batch.get("flow_target") if self._is_v15_layout_active() else prepared_batch.get("latents")
        if target is None:
            raise ValueError("ACE-Step XM loss requires a flow target for v1.5 or latents for v1.")
        if model_pred.shape != target.shape:
            raise ValueError(
                f"ACE-Step XM loss expected prediction and target shapes to match, got {tuple(model_pred.shape)} and {tuple(target.shape)}."
            )

        loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
        attention_mask = prepared_batch.get("attention_mask")
        if attention_mask is None:
            return loss
        if not torch.is_tensor(attention_mask):
            raise ValueError("ACE-Step XM masked loss requires attention_mask to be a tensor.")
        if model_pred.ndim == 3:
            mask = attention_mask.to(device=loss.device, dtype=loss.dtype).unsqueeze(-1).expand_as(loss)
        elif model_pred.ndim == 4:
            mask = (
                attention_mask.to(device=loss.device, dtype=loss.dtype)
                .unsqueeze(1)
                .unsqueeze(1)
                .expand(-1, loss.shape[1], loss.shape[2], -1)
            )
        else:
            raise ValueError(f"ACE-Step XM masked loss does not support model_prediction rank {model_pred.ndim}.")
        return loss * mask

    def _init_internal_guidance_regularizer(self):
        if getattr(self.config, "internal_guidance_enabled", False) and self._is_v15_layout_active():
            raise ValueError("Internal Guidance is not implemented for the ACE-Step v1.5 decoder layout.")
        return super()._init_internal_guidance_regularizer()

    def loss(self, prepared_batch: dict, model_output, apply_conditioning_mask: bool = True):
        """
        Override base loss to mask out padding regions in audio latents.
        Upstream ACE-Step masks predictions/targets before computing loss to avoid
        learning from padding tokens, which causes gradient explosion.
        """
        import torch.nn.functional as F

        if self._is_v15_layout_active():
            diffusion_loss = model_output.get("diffusion_loss") if isinstance(model_output, dict) else None
            if diffusion_loss is not None:
                return diffusion_loss

        model_pred = model_output.get("model_prediction")
        if model_pred is None:
            model_pred = model_output.get("sample")
        target = prepared_batch.get("flow_target") if self._is_v15_layout_active() else prepared_batch.get("latents")
        if target is None:
            target = prepared_batch.get("latents")
        attention_mask = prepared_batch.get("attention_mask")

        if attention_mask is None:
            if not self._is_v15_layout_active():
                return super().loss(prepared_batch, model_output, apply_conditioning_mask)
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
            return apply_reflexflow(self, prepared_batch, model_pred, loss).mean()

        bsz = model_pred.shape[0]
        if model_pred.ndim == 3:
            mask = attention_mask.unsqueeze(-1).expand_as(model_pred)
        else:
            mask = attention_mask.unsqueeze(1).unsqueeze(1).expand_as(model_pred)

        loss = F.mse_loss((model_pred * mask).float(), (target * mask).float(), reduction="none")
        loss = apply_reflexflow(self, prepared_batch, model_pred, loss, mask=mask)
        loss = loss.masked_fill(~mask.bool(), 0).reshape(bsz, -1).mean(1)
        # Weight by the proportion of valid (non-padded) tokens
        loss = loss * mask.reshape(bsz, -1).mean(1)
        loss = loss.mean()

        return loss

    def auxiliary_loss(self, model_output, prepared_batch: dict, loss: torch.Tensor, **kwargs):
        if (
            self._is_v15_layout_active()
            and isinstance(model_output, dict)
            and model_output.get("diffusion_loss") is not None
        ):
            return loss, None
        loss, base_logs = super().auxiliary_loss(model_output=model_output, prepared_batch=prepared_batch, loss=loss)
        proj_losses = model_output.get("proj_losses")
        if not proj_losses:
            return loss, base_logs

        logs = base_logs or {}
        collected = []
        for entry in proj_losses:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                continue
            name, value = entry
            if value is None:
                continue
            logs[f"ssl/{name}"] = value.detach().float().item()
            collected.append(value)

        if not collected:
            return loss, logs or None

        weight = float(getattr(self.config, "ace_step_ssl_loss_weight", 0.1) or 0.0)
        if weight == 0.0:
            return loss, logs

        stacked = torch.stack(collected).to(device=loss.device, dtype=loss.dtype)
        mean_proj = stacked.mean()
        logs["ssl/mean"] = mean_proj.detach().float().item()
        updated_loss = loss + mean_proj * weight
        return updated_loss, logs

    def custom_model_card_schedule_info(self) -> str:
        """
        Provide scheduler details for the model card, matching ACE-Step's flow-matching setup.
        """
        if self._is_v15_layout_active():
            return (
                "\n"
                "    - Scheduler: native ACE-Step v1.5 continuous flow matching\n"
                "    - Timestep sampling: maximum of two independent sigmoid-normal draws using model config (`timestep_mu`, `timestep_sigma`)\n"
                "    - Objective: decoder predicts flow target `noise - x0` on 1D Oobleck latents\n"
            )
        return (
            "\n"
            "    - Scheduler: FlowMatchEulerDiscreteScheduler (shift=3.0 by default)\n"
            "    - Timestep sampling: logit-normal (mean=0, std=1) -> sigmas from scheduler.sigmas\n"
            "    - Objective: flow-matching velocity preconditioned to data prediction (x0_hat = noisy - sigma * v)\n"
        )


ACEStep.register_config_requirements()
ModelRegistry.register("ace_step", ACEStep)
