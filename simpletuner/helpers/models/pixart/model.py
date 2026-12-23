import copy
import logging
import os
from typing import Any, Dict

import torch
from diffusers import AutoencoderKL
from peft.utils import get_peft_model_state_dict
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, T5EncoderModel

from simpletuner.helpers.acceleration import (
    AccelerationBackend,
    AccelerationPreset,
    get_bitsandbytes_presets,
    get_deepspeed_presets,
    get_quanto_presets,
    get_sdnq_presets,
    get_torchao_presets,
)
from simpletuner.helpers.models.common import (
    ImageModelFoundation,
    ModelTypes,
    PipelineTypes,
    PredictionTypes,
    ValidationPipelineCall,
)
from simpletuner.helpers.models.pixart.pipeline import (
    PixArtSigmaControlNetLoraLoaderMixin,
    PixArtSigmaControlNetPipeline,
    PixArtSigmaControlPipeline,
    PixArtSigmaPipeline,
)
from simpletuner.helpers.models.pixart.transformer import PixArtTransformer2DModel
from simpletuner.helpers.models.tae.types import ImageTAESpec

logger = logging.getLogger(__name__)
from simpletuner.helpers.training.multi_process import should_log

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


class PixartSigma(ImageModelFoundation):
    FITS_JSON_CAPTIONS = True
    NAME = "PixArt Sigma"
    MODEL_DESCRIPTION = "Efficient high-resolution image synthesis"
    ENABLED_IN_WIZARD = True
    PREDICTION_TYPE = PredictionTypes.EPSILON
    MODEL_TYPE = ModelTypes.TRANSFORMER
    COMFYUI_LORA_PRESERVE_COMPONENT_PREFIXES = {"transformer"}
    ATTENTION_KWARG_NAME = "cross_attention_kwargs"
    AUTOENCODER_CLASS = AutoencoderKL
    LATENT_CHANNEL_COUNT = 4
    VALIDATION_PREVIEW_SPEC = ImageTAESpec(repo_id="madebyollin/taesdxl")
    CONTROLNET_LORA_STATE_DICT_PREFIX = "controlnet_blocks"
    DEFAULT_NOISE_SCHEDULER = "ddim"
    # The safe diffusers default value for LoRA training targets.
    DEFAULT_LORA_TARGET = ["to_k", "to_q", "to_v", "to_out.0"]
    # Only training the Attention blocks by default seems to help more with SD3.
    DEFAULT_LYCORIS_TARGET = ["Attention"]

    MODEL_CLASS = PixArtTransformer2DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: PixArtSigmaPipeline,
        PipelineTypes.IMG2IMG: PixArtSigmaPipeline,
        PipelineTypes.CONTROLNET: PixArtSigmaControlNetPipeline,
        PipelineTypes.CONTROL: PixArtSigmaControlPipeline,
    }

    # The default model flavor to use when none is specified.
    DEFAULT_MODEL_FLAVOUR = "900M-1024-v0.6"
    HUGGINGFACE_PATHS = {
        "900M-1024-v0.6": "terminusresearch/pixart-900m-1024-ft-v0.6",
        "900M-1024-v0.7-stage1": "terminusresearch/pixart-900m-1024-ft-v0.7-stage1",
        "900M-1024-v0.7-stage2": "terminusresearch/pixart-900m-1024-ft-v0.7-stage2",
        "600M-512": "PixArt-alpha/PixArt-Sigma-XL-2-512-MS",
        "600M-1024": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "600M-2048": "PixArt-alpha/PixArt-Sigma-XL-2-2K-MS",
    }
    MODEL_LICENSE = "openrail++"
    SUPPORTS_MULTISTAGE_VALIDATION = True
    PIXART_VALIDATION_PIPELINE_MODES = {"trained-stage", "full-pipeline"}
    PIXART_VALIDATION_PIPELINE_KEYS = {
        "stage1": "pixart_validation_stage1",
        "stage2": "pixart_validation_stage2",
    }

    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "T5 XXL v1.1",
            "tokenizer": AutoTokenizer,
            "subfolder": "text_encoder",
            "tokenizer_subfolder": "tokenizer",
            "model": T5EncoderModel,
        },
    }

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self._validate_xm_support()

    def setup_model_flavour(self):
        transformer_repo = self.HUGGINGFACE_PATHS["600M-512"]
        explicit_path = self.config.pretrained_model_name_or_path
        if explicit_path == transformer_repo or (explicit_path is None and self.config.model_flavour == "600M-512"):
            # The 512 px release contains only a transformer. The full Sigma pipeline supplies the shared components.
            self.config.pretrained_model_name_or_path = self.HUGGINGFACE_PATHS["600M-1024"]
            if self.config.pretrained_transformer_model_name_or_path is None:
                self.config.pretrained_transformer_model_name_or_path = transformer_repo
        super().setup_model_flavour()

    def controlnet_init(self):
        logger.info("Creating the PixArt Sigma controlnet..")
        from simpletuner.helpers.models.pixart.controlnet import (
            PixArtSigmaControlNetAdapterModel,
            PixArtSigmaControlNetTransformerModel,
        )

        base_model = self.unwrap_model(self.model)

        if self.config.controlnet_model_name_or_path:
            logger.info("Loading existing controlnet weights")
            controlnet = PixArtSigmaControlNetAdapterModel.from_pretrained(self.config.controlnet_model_name_or_path)
        else:
            logger.info("Initializing controlnet weights from base model")
            num_layers = getattr(self.config, "controlnet_num_layers", 13)
            num_layers = min(num_layers, len(base_model.transformer_blocks))

            controlnet = PixArtSigmaControlNetAdapterModel.from_transformer(base_model, num_layers=num_layers)

        # Create the combined model wrapper
        self.controlnet = PixArtSigmaControlNetTransformerModel(
            transformer=base_model,
            controlnet=controlnet,
            blocks_num=controlnet.num_layers,
            training=True,  # Enable training mode
        )

        # Ensure controlnet is in training mode
        self.controlnet.controlnet.train()

    def tread_init(self):
        """
        Initialize the TREAD model training method for PixArt.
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

        logger.info("TREAD training is enabled for PixArt")

    def requires_conditioning_latents(self) -> bool:
        """
        PixArt Sigma ControlNet requires latent inputs instead of pixels.
        """
        if self.config.controlnet or self.config.control:
            return True
        return False

    def requires_conditioning_validation_inputs(self) -> bool:
        """
        Whether this model / flavour requires conditioning inputs during validation.
        """
        if self.config.controlnet or self.config.control:
            return True
        return False

    def _format_text_embedding(self, text_embedding: torch.Tensor):
        """
        Models can optionally format the stored text embedding, eg. in a dict, or
        filter certain outputs from appearing in the file cache.

        self.config:
            text_embedding (torch.Tensor): The embed to adjust.

        Returns:
            torch.Tensor: The adjusted embed. By default, this method does nothing.
        """
        prompt_embeds, prompt_attention_mask = text_embedding

        return {
            "prompt_embeds": prompt_embeds,
            "attention_mask": prompt_attention_mask.squeeze(0),
        }

    def collate_prompt_embeds(self, text_encoder_output: list[dict[str, torch.Tensor]]) -> dict:
        if not text_encoder_output:
            return {}
        embeddings = []
        masks = []
        for entry in text_encoder_output:
            embedding = entry["prompt_embeds"]
            embeddings.append(embedding.squeeze(0) if embedding.ndim == 3 else embedding)
            mask = entry.get("attention_masks", entry.get("prompt_attention_mask", entry.get("attention_mask")))
            masks.append(mask.reshape(-1))
        return {
            "prompt_embeds": pad_sequence(embeddings, batch_first=True),
            "attention_masks": pad_sequence(masks, batch_first=True),
        }

    def convert_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        # Only unsqueeze if it's missing the batch dimension
        prompt_embeds = text_embedding["prompt_embeds"]
        attention_mask = text_embedding["attention_mask"]

        # Add batch dimension if missing
        if prompt_embeds.dim() == 2:  # Shape: [seq, dim]
            prompt_embeds = prompt_embeds.unsqueeze(0)  # Shape: [1, seq, dim]
        if attention_mask.dim() == 1:  # Shape: [seq]
            attention_mask = attention_mask.unsqueeze(0)  # Shape: [1, seq]

        return {
            "prompt_embeds": prompt_embeds,
            "prompt_attention_mask": attention_mask,
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding: torch.Tensor) -> dict:
        # Only unsqueeze if it's missing the batch dimension
        prompt_embeds = text_embedding["prompt_embeds"]
        attention_mask = text_embedding["attention_mask"]

        # Add batch dimension if missing
        if prompt_embeds.dim() == 2:  # Shape: [seq, dim]
            prompt_embeds = prompt_embeds.unsqueeze(0)  # Shape: [1, seq, dim]
        if attention_mask.dim() == 1:  # Shape: [seq]
            attention_mask = attention_mask.unsqueeze(0)  # Shape: [1, seq]

        return {
            "negative_prompt_embeds": prompt_embeds,
            "negative_prompt_attention_mask": attention_mask,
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
        prompt_embeds, prompt_attention_mask, _, _ = pipeline.encode_prompt(
            prompt=prompts,
            prompt_2=prompts,
            device=self.accelerator.device,
            max_sequence_length=min(self.config.tokenizer_max_length, 300),
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
            clean_caption=True,
        )
        if self.config.t5_padding == "zero":
            # we can zero the padding tokens if we're just going to mask them later anyway.
            prompt_embeds = prompt_embeds * prompt_attention_mask.to(device=prompt_embeds.device).unsqueeze(-1).expand(
                prompt_embeds.shape
            )

        return prompt_embeds, prompt_attention_mask

    def supports_crepa_self_flow(self) -> bool:
        return True

    def _prepare_crepa_self_flow_batch(self, batch: dict, state: dict) -> dict:
        transformer = self.unwrap_model(self.model) if getattr(self, "model", None) is not None else None
        if transformer is None or not hasattr(transformer, "config"):
            raise ValueError("PixArt Self-Flow requires a loaded transformer config to determine patch size.")
        patch_size = int(max(getattr(transformer.config, "patch_size", 1), 1))
        return self._prepare_image_crepa_self_flow_batch(batch, state, patch_size=patch_size)

    def model_predict(self, prepared_batch):
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch, family_name="PixArt")
            model_output = self._model_predict_single(prepared_batch)
            model_output["xm_candidate_count"] = self.xm_config.candidate_count
            return model_output
        return self._model_predict_single(prepared_batch)

    def _model_predict_single(self, prepared_batch):
        logger.debug(
            "Input shapes:"
            f"\n{prepared_batch['noisy_latents'].shape}"
            f"\n{prepared_batch['timesteps'].shape}"
            f"\n{prepared_batch['encoder_hidden_states'].shape}"
            f"\n{prepared_batch['encoder_attention_mask'].shape}"
        )
        if prepared_batch["noisy_latents"].shape[1] != self.LATENT_CHANNEL_COUNT:
            raise ValueError(
                f"{self.NAME} requires a latent size of {self.LATENT_CHANNEL_COUNT} channels. Ensure you are using the correct VAE cache path."
            )

        hidden_states_buffer = self._new_hidden_state_buffer()
        timesteps = self._prepare_model_predict_timesteps(
            prepared_batch["timesteps"],
            batch_size=prepared_batch["noisy_latents"].shape[0],
            sequence_length=self._latent_sequence_length(prepared_batch["noisy_latents"]),
        )
        added_cond_kwargs = self._build_added_cond_kwargs(prepared_batch)
        cross_attention_kwargs = self._build_gligen_cross_attention_kwargs(prepared_batch.get("grounding_batch"))
        model_pred = self.model(
            prepared_batch["noisy_latents"].to(
                device=self.accelerator.device,
                dtype=self.config.base_weight_dtype,
            ),
            encoder_hidden_states=prepared_batch["encoder_hidden_states"].to(
                device=self.accelerator.device, dtype=self.config.base_weight_dtype
            ),
            timestep=timesteps,
            encoder_attention_mask=prepared_batch["encoder_attention_mask"].to(
                device=self.accelerator.device,
                dtype=self.config.base_weight_dtype,
            ),
            added_cond_kwargs=added_cond_kwargs,
            cross_attention_kwargs=cross_attention_kwargs,
            return_dict=False,
            hidden_states_buffer=hidden_states_buffer,
            **self._get_flowmap_r_timestep_forward_kwargs(prepared_batch),
        )[0].chunk(2, dim=1)[0]

        return {
            "model_prediction": model_pred,
            "crepa_hidden_states": self._select_crepa_hidden_states(prepared_batch, hidden_states_buffer),
            "hidden_states_buffer": hidden_states_buffer,
        }

    def _prepare_model_predict_timesteps(self, raw_timesteps, batch_size: int, sequence_length: int) -> torch.Tensor:
        if not torch.is_tensor(raw_timesteps):
            raw_timesteps = torch.tensor(raw_timesteps, device=self.accelerator.device)
        else:
            raw_timesteps = raw_timesteps.to(device=self.accelerator.device)

        if raw_timesteps.ndim == 0:
            return raw_timesteps.expand(batch_size)
        if raw_timesteps.ndim == 1:
            if raw_timesteps.shape[0] == 1:
                return raw_timesteps.expand(batch_size)
            if raw_timesteps.shape[0] == batch_size:
                return raw_timesteps
            raise ValueError(
                f"PixArt expected 1 timestep or {batch_size} per-batch timesteps, got {raw_timesteps.shape[0]}."
            )

        if raw_timesteps.ndim == 2:
            if raw_timesteps.shape[1] != sequence_length:
                raise ValueError(
                    f"PixArt expected tokenwise timesteps with sequence length {sequence_length}, got {raw_timesteps.shape[1]}."
                )
            if raw_timesteps.shape[0] == 1:
                return raw_timesteps.expand(batch_size, -1)
            if raw_timesteps.shape[0] == batch_size:
                return raw_timesteps
            raise ValueError(
                f"PixArt expected tokenwise timesteps for batch size {batch_size}, got {raw_timesteps.shape[0]}."
            )

        raise ValueError(
            f"PixArt expected a scalar, 1D batch tensor, or 2D tokenwise tensor, got shape {tuple(raw_timesteps.shape)}."
        )

    def _latent_sequence_length(self, latent_tensor: torch.Tensor) -> int:
        transformer = self.unwrap_model(self.model) if getattr(self, "model", None) is not None else None
        patch_size = int(max(getattr(getattr(transformer, "config", None), "patch_size", 1), 1))
        return max((latent_tensor.shape[-2] // patch_size) * (latent_tensor.shape[-1] // patch_size), 1)

    def _build_added_cond_kwargs(self, prepared_batch: dict) -> dict:
        resolution = prepared_batch.get("resolution")
        aspect_ratio = prepared_batch.get("aspect_ratio")
        if resolution is None:
            batch_size = prepared_batch["noisy_latents"].shape[0]
            height = prepared_batch["noisy_latents"].shape[-2]
            width = prepared_batch["noisy_latents"].shape[-1]
            resolution = torch.tensor([[height, width]], device=self.accelerator.device).expand(batch_size, -1)
        else:
            resolution = resolution.to(device=self.accelerator.device, dtype=self.config.base_weight_dtype)

        if aspect_ratio is None:
            batch_size = prepared_batch["noisy_latents"].shape[0]
            height = prepared_batch["noisy_latents"].shape[-2]
            width = prepared_batch["noisy_latents"].shape[-1]
            aspect_ratio = torch.tensor([[float(height / width)]], device=self.accelerator.device).expand(batch_size, -1)
        else:
            aspect_ratio = aspect_ratio.to(device=self.accelerator.device, dtype=self.config.base_weight_dtype)

        return {"resolution": resolution, "aspect_ratio": aspect_ratio}

    def _select_crepa_hidden_states(self, prepared_batch: dict, hidden_states_buffer):
        crepa = getattr(self, "crepa_regularizer", None)
        capture_layer = prepared_batch.get(
            "crepa_capture_block_index",
            getattr(crepa, "block_index", None),
        )
        if hidden_states_buffer is None or capture_layer is None:
            return None
        return hidden_states_buffer.get(f"layer_{int(capture_layer)}")

    def controlnet_predict(self, prepared_batch: dict) -> dict:
        if self._xm_noise_candidates_enabled():
            self._prepare_xm_noise_candidates(prepared_batch, family_name="PixArt")
            model_output = self._controlnet_predict_single(prepared_batch)
            model_output["xm_candidate_count"] = self.xm_config.candidate_count
            return model_output
        return self._controlnet_predict_single(prepared_batch)

    def _controlnet_predict_single(self, prepared_batch: dict) -> dict:
        """
        Perform a forward pass with ControlNet for PixArt Sigma model.
        """
        # ControlNet conditioning - PixArt uses latents instead of pixel values
        controlnet_cond = prepared_batch.get("conditioning_latents")

        if controlnet_cond is None:
            raise ValueError("conditioning_latents must be provided for ControlNet training")

        controlnet_cond = controlnet_cond.to(device=self.accelerator.device, dtype=self.config.weight_dtype)

        # Check shapes
        if controlnet_cond.shape[1] != self.LATENT_CHANNEL_COUNT:
            raise ValueError(
                f"ControlNet conditioning latents must have {self.LATENT_CHANNEL_COUNT} channels. "
                f"Got {controlnet_cond.shape[1]} channels."
            )

        # Get conditioning scale (default to 1.0 if not specified)
        conditioning_scale = getattr(self.config, "controlnet_conditioning_scale", 1.0)

        # Apply conditioning scale
        if conditioning_scale != 1.0:
            controlnet_cond = controlnet_cond * conditioning_scale

        added_cond_kwargs = self._build_added_cond_kwargs(prepared_batch)
        timesteps = self._prepare_model_predict_timesteps(
            prepared_batch["timesteps"],
            batch_size=prepared_batch["noisy_latents"].shape[0],
            sequence_length=self._latent_sequence_length(prepared_batch["noisy_latents"]),
        )

        # Forward pass through the controlnet transformer wrapper
        model_output = self.controlnet(
            prepared_batch["noisy_latents"].to(
                device=self.accelerator.device,
                dtype=self.config.base_weight_dtype,
            ),
            encoder_hidden_states=prepared_batch["encoder_hidden_states"].to(
                device=self.accelerator.device, dtype=self.config.base_weight_dtype
            ),
            timestep=timesteps,
            encoder_attention_mask=prepared_batch["encoder_attention_mask"].to(
                device=self.accelerator.device,
                dtype=self.config.base_weight_dtype,
            ),
            controlnet_cond=controlnet_cond,
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False,
        )

        # Extract prediction
        model_pred = model_output[0]

        # Handle learned variance if present
        if model_pred.shape[1] == self.LATENT_CHANNEL_COUNT * 2:
            model_pred = model_pred.chunk(2, dim=1)[0]

        return {"model_prediction": model_pred}

    def post_model_load_setup(self):
        """
        We'll check the current model config to ensure we're loading a base or refiner model.
        """
        if self.config.model_flavour is None:
            return
        if "stage1" in self.config.model_flavour or "stage1" in self.config.pretrained_model_name_or_path:
            logger.info(f"{self.NAME} stage1 eDiffi model is detected, enabling special training configuration settings.")
            self.config.refiner_training = True
            self.config.refiner_training_invert_schedule = True
        elif "stage2" in self.config.model_flavour or "stage2" in self.config.pretrained_model_name_or_path:
            logger.info(f"{self.NAME} stage2 eDiffi model is detected, enabling special training configuration settings.")
            self.config.refiner_training = True

    def _pixart_validation_mode(self) -> str:
        mode = getattr(self.config, "pixart_validation_pipeline_mode", "trained-stage") or "trained-stage"
        mode = str(mode).strip().lower()
        if mode not in self.PIXART_VALIDATION_PIPELINE_MODES:
            raise ValueError(
                "pixart_validation_pipeline_mode must be one of: "
                f"{', '.join(sorted(self.PIXART_VALIDATION_PIPELINE_MODES))}"
            )
        return mode

    def supports_multistage_validation(self) -> bool:
        if self._pixart_validation_mode() != "full-pipeline":
            return False
        if getattr(self.config, "validation_using_datasets", False):
            return False
        if getattr(self.config, "controlnet", False) or getattr(self.config, "control", False):
            return False
        return True

    def validation_adapter_stage_aliases(self) -> Dict[str, set[str]]:
        return {
            "stage1": {"stage1", "stage_1", "1", "one"},
            "stage2": {"stage2", "stage_2", "2", "two"},
        }

    def _pixart_current_stage(self) -> int:
        model_flavour = str(getattr(self.config, "model_flavour", "") or "").lower()
        model_path = str(getattr(self.config, "pretrained_model_name_or_path", "") or "").lower()
        if "stage2" in model_flavour or "stage2" in model_path:
            return 2
        if "stage1" in model_flavour or "stage1" in model_path:
            return 1
        if getattr(self.config, "refiner_training", False) and not getattr(
            self.config, "refiner_training_invert_schedule", False
        ):
            return 2
        return 1

    def _pixart_validation_stage_model(self, stage: int) -> str:
        if stage == 1:
            configured = getattr(self.config, "pixart_validation_stage1_model", None)
            default = self.HUGGINGFACE_PATHS["900M-1024-v0.7-stage1"]
        elif stage == 2:
            configured = getattr(self.config, "pixart_validation_stage2_model", None)
            default = self.HUGGINGFACE_PATHS["900M-1024-v0.7-stage2"]
        else:
            raise ValueError(f"Unsupported PixArt validation stage: {stage}")
        return str(configured or default)

    def _pixart_from_pretrained_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "torch_dtype": self.config.weight_dtype,
        }
        vae = self.get_vae()
        if vae is not None:
            kwargs["vae"] = vae
        text_encoders = getattr(self, "text_encoders", None)
        if text_encoders and text_encoders[0] is not None:
            kwargs["text_encoder"] = self.unwrap_model(text_encoders[0])
        tokenizers = getattr(self, "tokenizers", None)
        if tokenizers and tokenizers[0] is not None:
            kwargs["tokenizer"] = tokenizers[0]
        for attr in ("revision", "cache_dir", "local_files_only", "variant"):
            value = getattr(self.config, attr, None)
            if value is not None:
                kwargs[attr] = value
        return kwargs

    def _pixart_clone_validation_scheduler(self):
        scheduler = getattr(getattr(self, "pipeline", None), "scheduler", None)
        if scheduler is None:
            scheduler = getattr(self, "noise_schedule", None)
        if scheduler is None:
            return None
        try:
            return scheduler.__class__.from_config(scheduler.config)
        except Exception:
            return copy.deepcopy(scheduler)

    def _get_pixart_validation_pipeline(self, cache_key: str, repo_id: str):
        if cache_key in self.pipelines:
            return self.pipelines[cache_key]

        logger.info("Loading PixArt validation pipeline '%s' from %s.", cache_key, repo_id)
        pipeline = PixArtSigmaPipeline.from_pretrained(repo_id, **self._pixart_from_pretrained_kwargs())
        scheduler = self._pixart_clone_validation_scheduler()
        if scheduler is not None:
            pipeline.scheduler = scheduler
        pipeline.to(self.accelerator.device)
        pipeline.set_progress_bar_config(disable=True)
        self.pipelines[cache_key] = pipeline
        return pipeline

    def _pixart_stage1_pipeline(self):
        if self._pixart_current_stage() == 1:
            return self.pipeline
        return self._get_pixart_validation_pipeline(
            self.PIXART_VALIDATION_PIPELINE_KEYS["stage1"],
            self._pixart_validation_stage_model(1),
        )

    def _pixart_stage2_pipeline(self):
        if self._pixart_current_stage() == 2:
            return self.pipeline
        return self._get_pixart_validation_pipeline(
            self.PIXART_VALIDATION_PIPELINE_KEYS["stage2"],
            self._pixart_validation_stage_model(2),
        )

    def unload_validation_models(self) -> None:
        super().unload_validation_models()
        for key in self.PIXART_VALIDATION_PIPELINE_KEYS.values():
            if key in self.pipelines:
                del self.pipelines[key]

    def _pixart_split_schedule_boundary(self) -> float:
        strength = float(getattr(self.config, "refiner_training_strength", 0.2) or 0.0)
        if strength <= 0.0 or strength >= 1.0:
            raise ValueError(
                "refiner_training_strength must be greater than 0 and less than 1 for PixArt full-pipeline validation."
            )
        return 1.0 - strength

    def _pixart_prompt_kwargs(self, pipeline_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        if "prompt_embeds" in pipeline_kwargs:
            keys = (
                "prompt_embeds",
                "prompt_attention_mask",
                "negative_prompt_embeds",
                "negative_prompt_attention_mask",
            )
            return {key: pipeline_kwargs[key] for key in keys if key in pipeline_kwargs}
        return {
            "prompt": pipeline_kwargs.get("_validation_prompt_text") or pipeline_kwargs.get("prompt") or "",
            "negative_prompt": (
                pipeline_kwargs.get("_validation_negative_prompt_text") or pipeline_kwargs.get("negative_prompt") or ""
            ),
        }

    def _pixart_copy_optional_kwargs(self, pipeline_kwargs: Dict[str, Any], keys: tuple[str, ...]) -> Dict[str, Any]:
        return {key: pipeline_kwargs[key] for key in keys if key in pipeline_kwargs}

    def run_multistage_validation(
        self,
        pipeline_kwargs: Dict[str, Any],
        pipeline_call: ValidationPipelineCall,
    ) -> Any:
        stage1 = self._pixart_stage1_pipeline()
        stage2 = self._pixart_stage2_pipeline()
        split_boundary = self._pixart_split_schedule_boundary()
        common_optional = (
            "generator",
            "eta",
            "callback",
            "callback_steps",
            "clean_caption",
            "use_resolution_binning",
            "max_sequence_length",
        )

        stage1_kwargs = {
            **self._pixart_prompt_kwargs(pipeline_kwargs),
            **self._pixart_copy_optional_kwargs(pipeline_kwargs, common_optional),
            "num_images_per_prompt": pipeline_kwargs.get("num_images_per_prompt", 1),
            "num_inference_steps": int(pipeline_kwargs["num_inference_steps"]),
            "guidance_scale": float(pipeline_kwargs.get("guidance_scale", 4.5)),
            "denoising_end": split_boundary,
            "output_type": "latent",
            "width": pipeline_kwargs.get("width"),
            "height": pipeline_kwargs.get("height"),
        }
        logger.info("Running PixArt validation stage 1 to %.2f of the schedule.", split_boundary)
        stage1_result = pipeline_call(stage1, stage1_kwargs, target_stage="stage1")

        stage2_kwargs = {
            **self._pixart_prompt_kwargs(pipeline_kwargs),
            **self._pixart_copy_optional_kwargs(pipeline_kwargs, common_optional),
            "image": stage1_result.images,
            "num_images_per_prompt": pipeline_kwargs.get("num_images_per_prompt", 1),
            "num_inference_steps": int(pipeline_kwargs["num_inference_steps"]),
            "guidance_scale": float(pipeline_kwargs.get("guidance_scale", 4.5)),
            "denoising_start": split_boundary,
            "output_type": "pil",
            "width": pipeline_kwargs.get("width"),
            "height": pipeline_kwargs.get("height"),
        }
        logger.info("Running PixArt validation stage 2 from %.2f of the schedule.", split_boundary)
        return pipeline_call(stage2, stage2_kwargs, target_stage="stage2")

    def check_user_config(self):
        """
        Checks self.config values against important issues. Optionally implemented in child class.
        """
        if self.config.unet_attention_slice:
            if torch.backends.mps.is_available():
                logger.warning(
                    "Using attention slicing when training {self.NAME} on MPS can result in NaN errors on the first backward pass. If you run into issues, disable this option and reduce your batch size instead to reduce memory consumption."
                )
            if self.model.get_trained_component() is not None:
                self.model.get_trained_component().set_attention_slice("auto")

        if self.config.base_model_precision == "fp8-quanto":
            raise ValueError(
                f"{self.NAME} does not support fp8-quanto. Please use fp8-torchao or int8 precision level instead."
            )
        self.config.tokenizer_max_length = 300
        if self.config.tokenizer_max_length is not None:
            logger.warning(f"-!- {self.NAME} supports a max length of 300 tokens, --tokenizer_max_length is ignored -!-")
        if self.config.aspect_bucket_alignment != 64:
            logger.warning(
                f"{self.NAME} requires an alignment value of 64px. Overriding the value of --aspect_bucket_alignment."
            )
            self.config.aspect_bucket_alignment = 64

        if (
            self.config.max_grad_norm is None
            or float(self.config.max_grad_norm) > 0.01
            and not self.config.i_know_what_i_am_doing
        ):
            logger.warning(
                f"PixArt Sigma requires --max_grad_norm=0.01. Overriding value. Set this value manually to disable this warning, or pass --i_know_what_i_am_doing to ignore it."
            )
            self.config.max_grad_norm = 0.01

        if self.config.prediction_type is not None:
            logger.info(f"Setting {self.NAME} prediction type: {self.config.prediction_type}")
            self.PREDICTION_TYPE = PredictionTypes.from_str(self.config.prediction_type)
            if self.config.validation_noise_scheduler is None:
                self.config.validation_noise_scheduler = self.DEFAULT_NOISE_SCHEDULER

    def get_lora_target_layers(self):
        """
        Get LoRA target layers, with special handling for ControlNet.
        """
        manual_targets = self._get_peft_lora_target_modules()
        if manual_targets:
            return manual_targets
        if getattr(self.config, "slider_lora_target", False) and self.config.lora_type.lower() == "standard":
            return getattr(self, "SLIDER_LORA_TARGET", None) or self.DEFAULT_SLIDER_LORA_TARGET
        if self.config.model_type == "lora" and (self.config.controlnet or self.config.control):
            # ONLY target the controlnet adapter blocks, NOT the transformer
            num_layers = getattr(self.config, "controlnet_num_layers", 13)
            controlnet_targets = []

            # Target the controlnet adapter blocks
            for i in range(num_layers):
                # Only block 0 has before_proj
                if i == 0:
                    controlnet_targets.append(f"controlnet.controlnet_blocks.{i}.before_proj")

                # All blocks have after_proj
                controlnet_targets.append(f"controlnet.controlnet_blocks.{i}.after_proj")

                # Target the attention layers in the transformer block
                controlnet_targets.extend(
                    [
                        f"controlnet.controlnet_blocks.{i}.transformer_block.attn1.to_k",
                        f"controlnet.controlnet_blocks.{i}.transformer_block.attn1.to_q",
                        f"controlnet.controlnet_blocks.{i}.transformer_block.attn1.to_v",
                        f"controlnet.controlnet_blocks.{i}.transformer_block.attn1.to_out.0",
                        f"controlnet.controlnet_blocks.{i}.transformer_block.attn2.to_k",
                        f"controlnet.controlnet_blocks.{i}.transformer_block.attn2.to_q",
                        f"controlnet.controlnet_blocks.{i}.transformer_block.attn2.to_v",
                        f"controlnet.controlnet_blocks.{i}.transformer_block.attn2.to_out.0",
                    ]
                )

            return controlnet_targets

        return self.DEFAULT_LORA_TARGET

    def save_lora_weights(self, output_dir: str, **kwargs):
        """Save LoRA weights for ControlNet model."""
        if not (self.config.controlnet or self.config.control):
            return super().save_lora_weights(output_dir)

        # Only save the controlnet LoRA layers
        controlnet_lora_layers = kwargs.get("controlnet_lora_layers", None)
        assert (
            controlnet_lora_layers is not None
        ), "controlnet_lora_layers must be provided when saving LoRA weights for ControlNet models."

        # Save using the pipeline's mixin method
        PixArtSigmaControlNetLoraLoaderMixin.save_lora_weights(
            save_directory=output_dir,
            transformer_lora_layers=None,  # No transformer LoRA
            controlnet_lora_layers=controlnet_lora_layers,
            transformer_lora_adapter_metadata=kwargs.get("transformer_lora_adapter_metadata"),
            controlnet_lora_adapter_metadata=kwargs.get("controlnet_lora_adapter_metadata"),
        )

    def custom_model_card_schedule_info(self):
        output_args = []
        if self.config.snr_gamma:
            output_args.append(f"snr_gamma={self.config.snr_gamma}")
        if self.config.use_soft_min_snr:
            output_args.append(f"use_soft_min_snr")
            if self.config.soft_min_snr_sigma_data:
                output_args.append(f"soft_min_snr_sigma_data={self.config.soft_min_snr_sigma_data}")
        if self.config.rescale_betas_zero_snr:
            output_args.append(f"rescale_betas_zero_snr")
        if self.config.offset_noise:
            output_args.append(f"offset_noise")
            output_args.append(f"noise_offset={self.config.noise_offset}")
            output_args.append(f"noise_offset_probability={self.config.noise_offset_probability}")
        output_args.append(f"training_scheduler_timestep_spacing={self.config.training_scheduler_timestep_spacing}")
        output_args.append(f"inference_scheduler_timestep_spacing={self.config.inference_scheduler_timestep_spacing}")

        if self.config.controlnet:
            output_args.append("controlnet_enabled")
            if hasattr(self.config, "controlnet_conditioning_scale"):
                output_args.append(f"controlnet_scale={self.config.controlnet_conditioning_scale}")

        output_str = f" (extra parameters={output_args})" if output_args else " (no special parameters set)"

        return output_str

    def custom_model_card_code_example(self, repo_id: str = None) -> str:
        """Provide custom code example for ControlNet models"""
        if self.config.controlnet or self.config.control:
            from simpletuner.helpers.models.pixart.model_card_templates import pixart_sigma_controlnet_code_example

            return pixart_sigma_controlnet_code_example(self.config, repo_id, self)
        return None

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

ModelRegistry.register("pixart_sigma", PixartSigma)
