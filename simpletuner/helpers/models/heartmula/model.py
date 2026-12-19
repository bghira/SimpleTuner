# Copyright 2025 SimpleTuner contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from simpletuner.helpers.configuration.registry import ConfigRegistry, ConfigRule, RuleType, ValidationResult
from simpletuner.helpers.models.common import AudioModelFoundation, ModelTypes, PipelineTypes, PredictionTypes
from simpletuner.helpers.models.heartmula.gen_config import HeartMuLaGenConfig
from simpletuner.helpers.models.heartmula.modeling_heartmula import HeartMuLaModel
from simpletuner.helpers.models.heartmula.pipeline import HeartMuLaGenPipeline
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training.adapter import load_lora_weights
from simpletuner.helpers.training.explorative_modeling import (
    blockwise_cross_entropy,
    reshape_candidate_batch,
    route_usage_histogram,
    select_min_candidate_loss,
    select_winning_candidates,
)
from simpletuner.helpers.training.nextlat import NextLatRegularizer, nextlat_enabled_from_config

logger = logging.getLogger(__name__)


class HeartMuLa(AudioModelFoundation):
    NAME = "HeartMuLa"
    MODEL_DESCRIPTION = "Autoregressive audio foundation model (HeartMuLa oss 3B)"
    ENABLED_IN_WIZARD = True
    MODEL_TYPE = ModelTypes.TRANSFORMER
    PREDICTION_TYPE = PredictionTypes.AUTOREGRESSIVE_NEXT_TOKEN
    MODEL_CLASS = HeartMuLaModel
    MODEL_SUBFOLDER = "transformer"
    DEFAULT_MODEL_FLAVOUR = "3b"
    HUGGINGFACE_PATHS = {
        "3b": "HeartMuLa/HeartMuLa-oss-3B",
    }
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2AUDIO: HeartMuLaGenPipeline,
    }
    DEFAULT_PIPELINE_TYPE = PipelineTypes.TEXT2AUDIO
    TEXT_ENCODER_CONFIGURATION = {}
    AUTOENCODER_CLASS = None
    SUPPORTS_LORA = True
    DEFAULT_LORA_TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    VALIDATION_USES_NEGATIVE_PROMPT = False

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self.model = None
        self.vae = None
        self.tokenizer: Optional[Tokenizer] = None
        self.gen_config: Optional[HeartMuLaGenConfig] = None
        self._gen_asset_path: Optional[str] = None

    @classmethod
    def max_swappable_blocks(cls, config=None) -> Optional[int]:
        return 27

    @classmethod
    def caption_field_preferences(cls, dataset_type: Optional[str] = None) -> list[str]:
        if dataset_type == "audio":
            return ["tags", "lyrics"]
        return []

    @classmethod
    def register_config_requirements(cls):
        rules = [
            ConfigRule(
                field_name="dataset_type",
                rule_type=RuleType.CUSTOM,
                value=None,
                message="HeartMuLa expects audio datasets. Configure `dataset_type: audio` for training backends.",
                error_level="warning",
            ),
        ]
        ConfigRegistry.register_rules("heartmula", rules)
        ConfigRegistry.register_validator(
            "heartmula",
            cls._validate_audio_dataset_usage,
            "Validates HeartMuLa audio dataset requirements.",
        )

    @staticmethod
    def _validate_audio_dataset_usage(config: dict) -> list[ValidationResult]:
        dataset_type = (config or {}).get("dataset_type")
        if dataset_type and str(dataset_type).lower() != "audio":
            return [
                ValidationResult(
                    passed=False,
                    field="dataset_type",
                    message="HeartMuLa requires audio datasets. Update your data backend configuration.",
                    level="warning",
                    suggestion="Set dataset_type: audio for every training backend when using HeartMuLa.",
                )
            ]
        return []

    def check_user_config(self):
        super().check_user_config()
        self.DEFAULT_PIPELINE_TYPE = PipelineTypes.TEXT2AUDIO
        if self.xm_config.enabled:
            if self.xm_config.training_target != "route":
                raise ValueError("HeartMuLa XM supports xm_training_target='route' only.")
            if self.xm_config.selection_scope == "block" and self.xm_config.block_size <= 1:
                raise ValueError("HeartMuLa XM block selection requires xm_block_size greater than 1.")

    def uses_audio_latents(self) -> bool:
        return False

    def uses_audio_tokens(self) -> bool:
        return True

    def _encode_prompts(self, prompts: list, is_negative_prompt: bool = False):
        raise NotImplementedError("HeartMuLa does not use encode_prompts during training.")

    def convert_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        return {}

    def convert_negative_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        return {}

    def validation_audio_sample_rate(self) -> Optional[int]:
        return 48000

    def update_pipeline_call_kwargs(self, pipeline_kwargs):
        if "prompt" in pipeline_kwargs and "tags" not in pipeline_kwargs:
            pipeline_kwargs["tags"] = pipeline_kwargs.pop("prompt")
        return pipeline_kwargs

    def _resolve_pretrained_path(self) -> str:
        model_path = self.config.pretrained_model_name_or_path
        if not model_path:
            raise ValueError("pretrained_model_name_or_path is required for HeartMuLa.")
        if os.path.exists(model_path):
            return model_path
        logger.info("Downloading HeartMuLa weights from %s", model_path)
        return snapshot_download(model_path)

    def _resolve_gen_assets_path(self, model_path: str) -> str:
        if self._gen_asset_path is not None:
            return self._gen_asset_path
        candidates = []
        if model_path:
            path = Path(model_path)
            candidates.extend([path, path.parent, path / "HeartMuLaGen", path.parent / "HeartMuLaGen"])
        for candidate in candidates:
            if candidate is None:
                continue
            tokenizer_path = candidate / "tokenizer.json"
            gen_path = candidate / "gen_config.json"
            if tokenizer_path.is_file() and gen_path.is_file():
                self._gen_asset_path = str(candidate)
                return self._gen_asset_path
        logger.info("Downloading HeartMuLaGen assets from HeartMuLa/HeartMuLaGen")
        self._gen_asset_path = snapshot_download("HeartMuLa/HeartMuLaGen")
        return self._gen_asset_path

    def _load_tokenizer(self):
        if self.tokenizer is not None and self.gen_config is not None:
            return
        model_path = self._resolve_pretrained_path()
        assets_path = self._resolve_gen_assets_path(model_path)
        tokenizer_path = os.path.join(assets_path, "tokenizer.json")
        gen_config_path = os.path.join(assets_path, "gen_config.json")
        if not os.path.isfile(tokenizer_path):
            raise FileNotFoundError(f"HeartMuLa tokenizer.json not found at {tokenizer_path}.")
        if not os.path.isfile(gen_config_path):
            raise FileNotFoundError(f"HeartMuLa gen_config.json not found at {gen_config_path}.")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.gen_config = HeartMuLaGenConfig.from_file(gen_config_path)

    def load_model(self, move_to_device: bool = True):
        model_path = self._resolve_pretrained_path()
        self.model = self.MODEL_CLASS.from_pretrained(
            model_path,
            torch_dtype=self.config.weight_dtype,
            revision=self.config.revision,
        )
        self._configure_xm_route_embeddings()
        self.post_model_load_setup()
        if move_to_device:
            self.model.to(self.accelerator.device)
        return self.model

    def _xm_route_active(self) -> bool:
        return self.xm_config.enabled and self.xm_config.training_target == "route"

    def _configure_xm_route_embeddings(self) -> None:
        if not self._xm_route_active():
            return
        if self.model is None:
            raise ValueError("HeartMuLa must load the transformer before configuring XM routes.")
        transformer = self.unwrap_model(model=self.model)
        configure = getattr(transformer, "configure_xm_route_embeddings", None)
        if not callable(configure):
            raise ValueError("HeartMuLa transformer does not expose XM route embedding configuration.")
        configure(self.xm_config.candidate_count)

    def _init_nextlat_regularizer(self):
        if not nextlat_enabled_from_config(self.config):
            self.nextlat_regularizer = None
            return
        if str(getattr(self.config, "lora_type", "standard") or "standard").lower() == "lycoris":
            raise ValueError(
                "NextLat requires standard PEFT LoRA or full-model training so its predictor is optimized and saved."
            )
        model_component = self.get_trained_component(unwrap_model=False)
        if model_component is None:
            raise ValueError("NextLat requires an attached HeartMuLa transformer.")
        unwrapped = self.unwrap_model(model=model_component)
        backbone = getattr(unwrapped, "backbone", None)
        layers = getattr(backbone, "layers", None)
        if backbone is None or layers is None:
            raise ValueError("HeartMuLa NextLat requires a backbone with layer hidden states.")
        hidden_size = getattr(getattr(backbone, "config", None), "hidden_size", None)
        if hidden_size is None:
            raise ValueError("HeartMuLa NextLat could not infer the backbone hidden size.")
        block_count = len(layers)
        if block_count <= 0:
            raise ValueError("HeartMuLa NextLat requires at least one backbone layer.")
        self.nextlat_regularizer = NextLatRegularizer(
            self.config,
            self.accelerator,
            hidden_size=int(hidden_size),
            block_count=block_count,
        )
        self.nextlat_regularizer.attach_to_model(unwrapped, dtype=self.config.weight_dtype)

    def get_lora_save_layers(self):
        save_layers = list(super().get_lora_save_layers() or [])
        if self._xm_route_active():
            transformer = self.unwrap_model(self.model) if self.model is not None else None
            if transformer is not None and getattr(transformer, "xm_route_embeddings", None) is not None:
                save_layers.append("xm_route_embeddings")
        return list(dict.fromkeys(save_layers)) or None

    def get_pipeline(self, pipeline_type: str = PipelineTypes.TEXT2AUDIO, load_base_model: bool = True):
        if isinstance(pipeline_type, str):
            pipeline_type = PipelineTypes(pipeline_type)
        if pipeline_type != PipelineTypes.TEXT2AUDIO:
            raise NotImplementedError(f"Pipeline type {pipeline_type} not defined in {self.__class__.__name__}.")
        cached_pipeline = self.pipelines.get(pipeline_type)
        transformer = self.unwrap_model(model=self.model) if self.model is not None else None
        if cached_pipeline is not None:
            if transformer is not None:
                cached_pipeline.transformer = transformer
            return cached_pipeline

        pipeline = self.PIPELINE_CLASSES[pipeline_type].from_pretrained(
            self._resolve_pretrained_path(),
            transformer=transformer,
            torch_dtype=self.config.weight_dtype,
        )
        self.pipelines[pipeline_type] = pipeline
        return pipeline

    def add_lora_adapter(self):
        from peft import LoraConfig, get_peft_model

        if self.model is None:
            raise ValueError("HeartMuLa must load the base model before applying LoRA adapters.")

        target_modules = self.get_lora_target_layers()
        save_modules = self.get_lora_save_layers()
        addkeys, misskeys = [], []

        lora_config_cls = LoraConfig
        lora_config_kwargs = {}
        if getattr(self.config, "peft_lora_mode", None) is not None:
            if self.config.peft_lora_mode.lower() == "singlora":
                from peft_singlora import SingLoRAConfig, setup_singlora

                lora_config_cls = SingLoRAConfig
                lora_config_kwargs = {"ramp_up_steps": self.config.singlora_ramp_up_steps or 100}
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
            from simpletuner.helpers.utils import ramtorch as ramtorch_utils

            ramtorch_utils.register_lora_custom_module(self.lora_config)

        self.model = get_peft_model(self.model, self.lora_config)

        if getattr(self.config, "init_lora", None):
            use_dora = getattr(self.config, "use_dora", False) if isinstance(self.lora_config, LoraConfig) else False
            addkeys, misskeys = load_lora_weights(
                {self.MODEL_TYPE.value: self.model},
                self.config.init_lora,
                use_dora=use_dora,
            )

        return addkeys, misskeys

    def save_lora_weights(self, *args, **kwargs):
        if args:
            save_directory = args[0]
        else:
            save_directory = kwargs.get("save_directory")
        if save_directory is None:
            raise ValueError("save_directory is required to save LoRA weights.")

        os.makedirs(save_directory, exist_ok=True)
        trained_component = self.get_trained_component()
        if trained_component is None:
            raise ValueError("No HeartMuLa component is available to save LoRA weights.")
        trained_component = self.unwrap_model(model=trained_component)
        if not hasattr(trained_component, "save_pretrained"):
            raise NotImplementedError("HeartMuLa LoRA saving requires a PEFT-wrapped component.")
        trained_component.save_pretrained(save_directory, safe_serialization=True)

    def prepare_batch(self, batch: dict, state: dict) -> dict:
        if not batch:
            return batch
        tokens = batch.get("tokens")
        tokens_mask = batch.get("tokens_mask")
        audio_frame_mask = batch.get("audio_frame_mask")
        if tokens is None or tokens_mask is None or audio_frame_mask is None:
            raise ValueError("HeartMuLa batch is missing tokens, tokens_mask, or audio_frame_mask.")
        batch["tokens"] = tokens.to(device=self.accelerator.device, dtype=torch.long)
        batch["tokens_mask"] = tokens_mask.to(device=self.accelerator.device)
        batch["audio_frame_mask"] = audio_frame_mask.to(device=self.accelerator.device)
        return batch

    def model_predict(self, prepared_batch, custom_timesteps: list = None):
        del custom_timesteps
        tokens = prepared_batch["tokens"]
        tokens_mask = prepared_batch["tokens_mask"]
        audio_frame_mask = prepared_batch.get("audio_frame_mask")
        candidate_count = self.xm_config.candidate_count if self._xm_route_active() else 1

        route_candidate_ids = None
        route_mask = None
        if self._xm_route_active():
            if audio_frame_mask is None:
                raise ValueError("HeartMuLa XM route training requires audio_frame_mask.")
            transformer = self.unwrap_model(model=self.model)
            if getattr(transformer, "xm_route_embeddings", None) is None:
                raise ValueError("HeartMuLa XM route embeddings were not configured before model_predict.")
            original_batch = tokens.shape[0]
            tokens = tokens.repeat(candidate_count, 1, 1)
            tokens_mask = tokens_mask.repeat(candidate_count, 1, 1)
            expanded_frame_mask = audio_frame_mask.repeat(candidate_count, 1)
            route_candidate_ids = torch.arange(candidate_count, device=tokens.device).repeat_interleave(original_batch)
            route_mask = torch.zeros_like(expanded_frame_mask, dtype=torch.bool)
            route_mask[:, :-1] = expanded_frame_mask[:, 1:]

        attention_mask = tokens_mask.any(dim=-1).to(dtype=torch.long)
        hidden_states_buffer = self._new_hidden_state_buffer()
        model_output = self.model(
            tokens=tokens,
            tokens_mask=tokens_mask,
            attention_mask=attention_mask,
            route_candidate_ids=route_candidate_ids,
            route_mask=route_mask,
            hidden_states_buffer=hidden_states_buffer,
            **self._get_flowmap_r_timestep_forward_kwargs(prepared_batch),
        )
        model_output["hidden_states_buffer"] = hidden_states_buffer
        if self._xm_route_active():
            model_output["xm_candidate_count"] = candidate_count
        return model_output

    def loss(self, prepared_batch: dict, model_output, apply_conditioning_mask: bool = True):
        del apply_conditioning_mask
        if self.xm_config.enabled and self.xm_config.training_target != "route":
            raise ValueError("HeartMuLa XM supports xm_training_target='route' only.")
        if self._xm_route_active():
            return self._xm_route_loss(prepared_batch, model_output)
        return self._autoregressive_token_loss(prepared_batch, model_output)

    def loss_with_logs(self, prepared_batch: dict, model_output, apply_conditioning_mask: bool = True):
        loss = self.loss(prepared_batch, model_output, apply_conditioning_mask=apply_conditioning_mask)
        logs = None
        usage = model_output.get("xm_route_usage") if isinstance(model_output, dict) else None
        if usage is not None:
            logs = {f"xm_route_usage/{idx}": value.item() for idx, value in enumerate(usage)}
            logs["xm_route_loss"] = loss.detach().item()
        return loss, logs

    def evaluate_tokens(self, batch, evaluator):
        # Both codebook losses are normalized over the shifted audio frames.
        count = batch["audio_frame_mask"][:, 1:].sum().item()
        return self.loss(batch, self.model_predict(batch)).item() * count, count, None

    def _autoregressive_token_loss(self, prepared_batch: dict, model_output):
        tokens = prepared_batch["tokens"]
        audio_frame_mask = prepared_batch["audio_frame_mask"]
        if tokens.dim() != 3:
            raise ValueError(f"HeartMuLa tokens must have shape [batch, seq_len, num_codebooks+1], got {tokens.shape}.")
        if audio_frame_mask is None:
            raise ValueError("HeartMuLa loss requires audio_frame_mask.")

        target_audio = tokens[:, 1:, :-1]
        frame_mask = audio_frame_mask[:, 1:]
        if frame_mask.numel() == 0:
            raise ValueError("HeartMuLa batch does not contain audio frames.")

        codebook0_logits = model_output["codebook0_logits"]
        codebook_logits = model_output["codebook_logits"]
        vocab_size = codebook0_logits.shape[-1]

        loss0 = torch.nn.functional.cross_entropy(
            codebook0_logits.reshape(-1, vocab_size),
            target_audio[:, :, 0].reshape(-1),
            reduction="none",
        )
        loss0 = loss0.view(frame_mask.shape) * frame_mask.to(loss0.dtype)
        denom_frames = frame_mask.sum().clamp_min(1)
        loss0 = loss0.sum() / denom_frames

        rest_logits = codebook_logits.reshape(-1, vocab_size)
        rest_targets = target_audio[:, :, 1:].reshape(-1)
        loss_rest = torch.nn.functional.cross_entropy(rest_logits, rest_targets, reduction="none")
        loss_rest = loss_rest.view(*frame_mask.shape, -1) * frame_mask.unsqueeze(-1).to(loss_rest.dtype)
        denom_rest = denom_frames * (target_audio.shape[-1] - 1)
        loss_rest = loss_rest.sum() / denom_rest

        return loss0 + loss_rest

    def _xm_block_size(self) -> int:
        if self.xm_config.selection_scope == "block":
            return self.xm_config.block_size
        return 0

    def _xm_route_loss(self, prepared_batch: dict, model_output) -> torch.Tensor:
        tokens = prepared_batch["tokens"]
        audio_frame_mask = prepared_batch.get("audio_frame_mask")
        if tokens.dim() != 3:
            raise ValueError(f"HeartMuLa tokens must have shape [batch, seq_len, num_codebooks+1], got {tokens.shape}.")
        if audio_frame_mask is None:
            raise ValueError("HeartMuLa XM route loss requires audio_frame_mask.")

        candidate_count = int(model_output.get("xm_candidate_count", 0) or 0)
        if candidate_count != self.xm_config.candidate_count:
            raise ValueError("HeartMuLa XM route loss received output without the configured candidate expansion.")

        target_audio = tokens[:, 1:, :-1]
        frame_mask = audio_frame_mask[:, 1:]
        if frame_mask.numel() == 0:
            raise ValueError("HeartMuLa batch does not contain audio frames.")

        codebook0_logits = model_output["codebook0_logits"]
        codebook_logits = model_output["codebook_logits"]
        batch_size = tokens.shape[0]
        expanded_batch = batch_size * candidate_count
        if codebook0_logits.shape[0] != expanded_batch or codebook_logits.shape[0] != expanded_batch:
            raise ValueError("HeartMuLa XM route logits do not match the expected candidate-expanded batch size.")

        ignore_index = -100
        expanded_targets = target_audio.repeat(candidate_count, 1, 1)
        expanded_mask = frame_mask.repeat(candidate_count, 1).to(dtype=torch.bool)
        block_size = self._xm_block_size()

        targets0 = expanded_targets[:, :, 0].masked_fill(~expanded_mask, ignore_index)
        loss0 = blockwise_cross_entropy(
            codebook0_logits,
            targets0,
            ignore_index=ignore_index,
            block_size=block_size,
        )

        rest_codebooks = expanded_targets.shape[-1] - 1
        if rest_codebooks <= 0:
            raise ValueError("HeartMuLa XM route loss requires at least two audio codebooks.")
        rest_logits = codebook_logits.permute(0, 2, 1, 3).reshape(
            expanded_batch * rest_codebooks,
            expanded_targets.shape[1],
            codebook_logits.shape[-1],
        )
        rest_targets = (
            expanded_targets[:, :, 1:]
            .permute(0, 2, 1)
            .reshape(
                expanded_batch * rest_codebooks,
                expanded_targets.shape[1],
            )
        )
        rest_mask = (
            expanded_mask[:, None, :]
            .expand(-1, rest_codebooks, -1)
            .reshape(
                expanded_batch * rest_codebooks,
                expanded_targets.shape[1],
            )
        )
        rest_targets = rest_targets.masked_fill(~rest_mask, ignore_index)
        loss_rest = blockwise_cross_entropy(
            rest_logits,
            rest_targets,
            ignore_index=ignore_index,
            block_size=block_size,
        ).view(expanded_batch, rest_codebooks)
        candidate_sample_losses = loss0 + loss_rest.mean(dim=1)

        candidate_losses = reshape_candidate_batch(candidate_sample_losses, candidate_count)
        selected_loss, winner_indices = select_min_candidate_loss(candidate_losses)
        model_output["xm_winner_indices"] = winner_indices.detach()
        usage = route_usage_histogram(winner_indices.detach(), candidate_count)
        if usage is not None:
            model_output["xm_route_usage"] = usage
        self._select_xm_winning_outputs(model_output, winner_indices, candidate_count)
        return selected_loss

    def _select_xm_winning_outputs(self, model_output: dict, winner_indices: torch.Tensor, candidate_count: int) -> None:
        for key in ("codebook0_logits", "codebook_logits", "hidden_states"):
            value = model_output.get(key)
            if torch.is_tensor(value) and value.shape[0] == winner_indices.shape[0] * candidate_count:
                model_output[key] = select_winning_candidates(value, winner_indices, candidate_count)
        hidden_states_buffer = model_output.get("hidden_states_buffer")
        if hidden_states_buffer is None:
            return
        for key, value in list(hidden_states_buffer.items()):
            if torch.is_tensor(value) and value.shape[0] == winner_indices.shape[0] * candidate_count:
                hidden_states_buffer[key] = select_winning_candidates(value, winner_indices, candidate_count)

    def _normalize_tags(self, tags: str) -> str:
        tags = tags.strip().lower()
        if not tags.startswith("<tag>"):
            tags = f"<tag>{tags}"
        if not tags.endswith("</tag>"):
            tags = f"{tags}</tag>"
        return tags

    def _encode_text(self, text: str) -> list[int]:
        if self.tokenizer is None or self.gen_config is None:
            raise ValueError("HeartMuLa tokenizer was not loaded.")
        token_ids = self.tokenizer.encode(text).ids
        if not token_ids:
            return [self.gen_config.text_bos_id, self.gen_config.text_eos_id]
        if token_ids[0] != self.gen_config.text_bos_id:
            token_ids = [self.gen_config.text_bos_id] + token_ids
        if token_ids[-1] != self.gen_config.text_eos_id:
            token_ids = token_ids + [self.gen_config.text_eos_id]
        return token_ids

    def _resolve_tokens_path(self, token_path: str, example: dict) -> str:
        if os.path.isabs(token_path):
            return token_path
        backend_id = example.get("data_backend_id")
        dataset = self._training_datasets.get(backend_id)
        dataset_root = dataset.instance_data_dir if dataset is not None else None
        if dataset_root:
            return os.path.join(dataset_root, token_path)
        return token_path

    def _load_audio_tokens(self, example: dict) -> torch.Tensor:
        tokens = example.get("audio_tokens")
        if tokens is None:
            token_path = example.get("audio_tokens_path")
            if not token_path:
                raise ValueError("HeartMuLa requires audio_tokens or audio_tokens_path in metadata.")
            resolved = self._resolve_tokens_path(str(token_path), example)
            if not os.path.exists(resolved):
                raise FileNotFoundError(f"HeartMuLa audio token file not found: {resolved}")
            suffix = os.path.splitext(resolved)[1].lower()
            if suffix in {".npy", ".npz"}:
                payload = np.load(resolved, allow_pickle=False)
                if hasattr(payload, "files"):
                    if "tokens" in payload:
                        tokens = payload["tokens"]
                    elif payload.files:
                        tokens = payload[payload.files[0]]
                    else:
                        raise ValueError(f"Audio token archive {resolved} is empty.")
                else:
                    tokens = payload
            else:
                tokens = torch.load(resolved, map_location="cpu")
        if isinstance(tokens, torch.Tensor):
            tensor = tokens.detach().cpu()
        else:
            tensor = torch.as_tensor(tokens)
        if tensor.ndim != 2:
            raise ValueError(
                f"HeartMuLa audio tokens must have shape [codebooks, frames] or [frames, codebooks], got {tensor.shape}."
            )
        num_codebooks = self.model.config.audio_num_codebooks
        if tensor.shape[0] == num_codebooks and tensor.shape[1] != num_codebooks:
            tensor = tensor.transpose(0, 1)
        elif tensor.shape[0] == num_codebooks and tensor.shape[1] == num_codebooks:
            raise ValueError(
                f"Audio token matrix shape {tensor.shape} is ambiguous because both dimensions equal "
                f"num_codebooks ({num_codebooks}). Provide tokens with distinct frame and codebook dimensions."
            )
        elif tensor.shape[1] != num_codebooks:
            raise ValueError(f"Audio token matrix does not match expected codebooks ({num_codebooks}): got {tensor.shape}.")
        return tensor.to(dtype=torch.long)

    def collate_audio_tokens(self, examples: list[dict]) -> dict:
        self._load_tokenizer()
        if self.gen_config is None:
            raise ValueError("HeartMuLa gen_config was not loaded.")
        num_codebooks = self.model.config.audio_num_codebooks if self.model is not None else None
        if num_codebooks is None:
            raise ValueError("HeartMuLa model must be loaded before collation.")

        tokens_list = []
        tokens_mask_list = []
        audio_frame_masks = []
        prompt_lengths = []
        audio_lengths = []
        prompt_texts = []

        for example in examples:
            tags = example.get("tags") or example.get("prompt")
            lyrics = example.get("lyrics")
            if tags is None:
                raise ValueError("HeartMuLa requires 'tags' (or 'prompt') in metadata.")
            if lyrics is None:
                raise ValueError("HeartMuLa requires 'lyrics' in metadata.")
            if not isinstance(tags, str) or not isinstance(lyrics, str):
                raise ValueError("HeartMuLa tags and lyrics must be strings.")

            tags_text = self._normalize_tags(tags)
            lyrics_text = lyrics.strip().lower()
            tag_ids = self._encode_text(tags_text)
            lyric_ids = self._encode_text(lyrics_text)

            prompt_len = len(tag_ids) + 1 + len(lyric_ids)
            audio_tokens = self._load_audio_tokens(example)
            audio_len = audio_tokens.shape[0]
            seq_len = prompt_len + audio_len

            token_matrix = torch.full(
                (seq_len, num_codebooks + 1),
                fill_value=self.gen_config.empty_id,
                dtype=torch.long,
            )
            token_matrix[: len(tag_ids), -1] = torch.tensor(tag_ids, dtype=torch.long)
            token_matrix[len(tag_ids) + 1 : prompt_len, -1] = torch.tensor(lyric_ids, dtype=torch.long)
            token_matrix[prompt_len:, :num_codebooks] = audio_tokens

            token_mask = torch.zeros_like(token_matrix, dtype=torch.bool)
            token_mask[:prompt_len, -1] = True
            token_mask[prompt_len:, :num_codebooks] = True

            frame_mask = torch.zeros(seq_len, dtype=torch.bool)
            frame_mask[prompt_len:] = True

            tokens_list.append(token_matrix)
            tokens_mask_list.append(token_mask)
            audio_frame_masks.append(frame_mask)
            prompt_lengths.append(prompt_len)
            audio_lengths.append(audio_len)
            prompt_texts.append(tags_text)

        max_len = max(tokens.shape[0] for tokens in tokens_list)
        batch_size = len(tokens_list)
        batch_tokens = torch.full(
            (batch_size, max_len, num_codebooks + 1),
            fill_value=self.gen_config.empty_id,
            dtype=torch.long,
        )
        batch_masks = torch.zeros((batch_size, max_len, num_codebooks + 1), dtype=torch.bool)
        batch_frame_masks = torch.zeros((batch_size, max_len), dtype=torch.bool)
        for idx, (tokens, mask, frame_mask) in enumerate(zip(tokens_list, tokens_mask_list, audio_frame_masks)):
            length = tokens.shape[0]
            batch_tokens[idx, :length] = tokens
            batch_masks[idx, :length] = mask
            batch_frame_masks[idx, :length] = frame_mask

        return {
            "tokens": batch_tokens,
            "tokens_mask": batch_masks,
            "audio_frame_mask": batch_frame_masks,
            "prompt_lengths": prompt_lengths,
            "audio_lengths": audio_lengths,
            "prompts": prompt_texts,
        }


HeartMuLa.register_config_requirements()
ModelRegistry.register("heartmula", HeartMuLa)
