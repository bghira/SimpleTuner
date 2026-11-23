"""HDiT+ full-model training and validation integration."""

import math
from functools import cached_property

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from mup import set_base_shapes
from transformers import GemmaTokenizer, SiglipTextModel, T5Tokenizer, UMT5EncoderModel

from simpletuner.helpers.configuration.registry import ConfigRegistry, make_default_rule, make_override_rule
from simpletuner.helpers.models.common import ImageModelFoundation, ModelTypes, PipelineTypes, PredictionTypes
from simpletuner.helpers.models.hdit_plus.pipeline import HDiTPlusPipeline
from simpletuner.helpers.models.hdit_plus.text import SIGLIP_LENGTH, SIGLIP_REPO, UMT5_LENGTH, UMT5_REPO, encode_stream
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training.crepa import SpatialConvProjector

TEXT_FIELDS = ("prompt_embeds", "attention_masks", "prompt_embeds_2", "attention_masks_2")
PIPELINE_FIELDS = ("prompt_embeds", "prompt_attention_mask", "prompt_embeds_2", "prompt_attention_mask_2")


class HDiTPlus(ImageModelFoundation):
    NAME = "HDiT+"
    MODEL_DESCRIPTION = "Pixel-space hourglass flow transformer"
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    MODEL_CLASS = HDiTPlusTransformer2DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: HDiTPlusPipeline}
    AUTOENCODER_CLASS = None
    PIXEL_PREVIEW_INPUTS = {HDiTPlusPipeline: "pred_original_sample"}
    LATENT_CHANNEL_COUNT = 3
    VAE_SCALE_FACTOR = 1
    SUPPORTS_LORA = False
    SUPPORTS_CONTROLNET = False
    USES_DYNAMIC_SHIFT = False
    REGIONAL_COMPILE_REPEATED_BLOCKS = True
    DEFAULT_MODEL_FLAVOUR = "64px-all-blocks"
    HUGGINGFACE_PATHS = {"128px-419m": None, "256px": None, "64px-all-blocks": None, "64px": None, "64px-proxy": None}
    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "SigLIP 2 So400m Long",
            "model": SiglipTextModel,
            "tokenizer": GemmaTokenizer,
            "path": SIGLIP_REPO,
            "tokenizer_subfolder": "",
            "subfolder": "",
        },
        "text_encoder_2": {
            "name": "UMT5 Base",
            "model": UMT5EncoderModel,
            "tokenizer": T5Tokenizer,
            "path": UMT5_REPO,
            "tokenizer_subfolder": "",
            "subfolder": "",
        },
    }

    def __init__(self, config, accelerator):
        config.aspect_bucket_alignment = 8
        if config.model_flavour != "256px":
            config.caption_dropout_probability = 0.0
        super().__init__(config, accelerator)
        self.has_vae = False
        self.vae_scale_factor = self.VAE_SCALE_FACTOR

    @classmethod
    def register_config_requirements(cls):
        ConfigRegistry.register_rules(
            "hdit_plus",
            [
                make_override_rule("aspect_bucket_alignment", 8, "HDiT+ uses 4px patches and one 2×2 merge."),
                make_default_rule("dynamo_use_regional_compilation", True, "Compile repeated HDiT+ blocks."),
            ],
        )

    def check_user_config(self):
        super().check_user_config()
        if self.config.model_type != "full" or getattr(self.config, "train_text_encoder", False):
            raise ValueError("HDiT+ uses full-denoiser training with frozen text encoders.")
        if getattr(self.config, "twinflow_enabled", False):
            raise ValueError("The HDiT+ prototype uses the standard RGB flow objective.")
        if getattr(self.config, "crepa_enabled", False) and not getattr(self.config, "irepa_enabled", False):
            raise ValueError("Select iREPA for HDiT+ external representation alignment.")

    def setup_training_noise_schedule(self):
        self.noise_schedule = FlowMatchEulerDiscreteScheduler(shift=self.config.flow_schedule_shift)
        return self.config, self.noise_schedule

    def load_model(self, move_to_device=True):
        if self.config.pretrained_model_name_or_path or self.config.pretrained_transformer_model_name_or_path:
            return super().load_model(move_to_device=move_to_device)
        width_multiplier = 1 if self.config.model_flavour == "64px-proxy" else 2
        layout = {"width_multiplier": width_multiplier}
        if self.config.model_flavour == "256px":
            layout = dict(width_multiplier=3, local_depth=3, coarse_depth=12, window_size=7)
        elif self.config.model_flavour == "128px-419m":
            layout = dict(width_multiplier=6, coarse_depth=9)
        self.model = self.MODEL_CLASS(**layout, text_attention_interval=None if self._penultimate_text else 4)
        if move_to_device:
            self.model.to(device=self.accelerator.device, dtype=self.config.weight_dtype)
        self.apply_gradient_checkpointing_settings()
        self.post_model_load_setup()

    def _infer_crepa_hidden_size(self):
        return self.get_trained_component().width

    def _init_crepa_regularizer(self):
        super()._init_crepa_regularizer()
        if self.crepa_regularizer is not None:
            crepa = self.crepa_regularizer
            depth = len(self.get_trained_component().coarse)
            if not 0 <= int(crepa.block_index) < depth:
                raise ValueError(f"HDiT+ crepa_block_index must select one of the {depth} coarse blocks.")
            self._set_crepa_mup_shapes()

    def post_quantization_setup(self):
        super().post_quantization_setup()
        if self.crepa_regularizer is not None:
            self._set_crepa_mup_shapes()

    def _set_crepa_mup_shapes(self):
        crepa = self.crepa_regularizer
        with torch.device("meta"):
            base, delta = (
                SpatialConvProjector(width, crepa.encoder_dim, kernel_size=crepa.irepa_projector_kernel_size)
                for width in (256, 512)
            )
        set_base_shapes(crepa.projector, base, delta=delta, rescale_params=False)

    def crepa_encoder_frame_size(self, frame_shape, resolution, patch_size):
        height, width = frame_shape
        scale = resolution / math.sqrt(height * width)
        return tuple(max(1, round(edge * scale / patch_size)) * patch_size for edge in (height, width))

    def decode_latents_to_pixels(self, latents, *, use_tae=False):
        if use_tae:
            raise ValueError("HDiT+ representation alignment takes clean RGB directly.")
        return latents.detach().float().clamp(-1, 1).add(1).mul(0.5).unsqueeze(1)

    @cached_property
    def _penultimate_text(self):
        # Embedding preparation can run before the denoiser is loaded.
        transformer_path = getattr(self.config, "pretrained_transformer_model_name_or_path", None)
        path = transformer_path or self.config.pretrained_model_name_or_path
        if path:
            subfolder = self.config.pretrained_transformer_subfolder if transformer_path else self.MODEL_SUBFOLDER
            config = self.MODEL_CLASS.load_config(
                path, subfolder=None if str(subfolder).lower() == "none" else subfolder, revision=self.config.revision
            )
            return config["text_attention_interval"] is None
        return self.config.model_flavour in ("64px-all-blocks", "128px-419m", "256px")

    def text_embed_cache_namespace(self):
        return "hdit-plus-penultimate" if self._penultimate_text else super().text_embed_cache_namespace()

    def _encode_prompts(self, prompts, is_negative_prompt=False):
        if not self.text_encoders:
            self.load_text_encoder()
        siglip, siglip_mask = encode_stream(
            self.tokenizers[0], self.text_encoders[0], prompts, SIGLIP_LENGTH, penultimate=self._penultimate_text
        )
        umt5, umt5_mask = encode_stream(
            self.tokenizers[1], self.text_encoders[1], prompts, UMT5_LENGTH, penultimate=self._penultimate_text
        )
        return dict(zip(TEXT_FIELDS, (siglip, siglip_mask, umt5, umt5_mask), strict=True))

    def collate_prompt_embeds(self, text_encoder_output):
        if not text_encoder_output:
            return {}
        collated = {}
        for key in TEXT_FIELDS:
            values = [entry[key] for entry in text_encoder_output]
            sample_ndim = 2 if "embeds" in key else 1
            values = [value.unsqueeze(0) if value.ndim == sample_ndim else value for value in values]
            collated[key] = torch.cat(values, dim=0)
        return collated

    def convert_text_embed_for_pipeline(self, text_embedding):
        return {
            key: text_embedding[source].unsqueeze(0) if text_embedding[source].ndim == ndim else text_embedding[source]
            for key, source, ndim in zip(PIPELINE_FIELDS, TEXT_FIELDS, (2, 1, 2, 1), strict=True)
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding):
        return {"negative_" + key: value for key, value in self.convert_text_embed_for_pipeline(text_embedding).items()}

    def prepare_batch_conditions(self, batch, state):
        batch = super().prepare_batch_conditions(batch, state)
        text = batch["text_encoder_output"]
        siglip, siglip_mask, umt5, umt5_mask = (text[key] for key in TEXT_FIELDS)
        if self.get_trained_component(unwrap_model=False).training and not state.get("is_eval", False):
            draw = torch.rand(siglip.shape[0], 1, device=self.accelerator.device)
            if self.config.model_flavour == "256px":
                # Whole-caption dropout already supplied empty masks during collation.
                keep_siglip, keep_umt5 = draw < 0.9, (draw < 0.8) | (draw >= 0.9)
            else:
                keep_siglip, keep_umt5 = draw < 0.8, (draw < 0.7) | ((draw >= 0.8) & (draw < 0.9))
            siglip_mask = siglip_mask.to(draw.device) & keep_siglip
            umt5_mask = umt5_mask.to(draw.device) & keep_umt5
        batch["hdit_conditioning"] = siglip, siglip_mask, umt5, umt5_mask
        return batch

    def get_prediction_target(self, prepared_batch):
        if prepared_batch.get("target") is not None:
            return super().get_prediction_target(prepared_batch)
        return self.MODEL_CLASS.velocity(
            prepared_batch["noisy_latents"], prepared_batch["latents"], prepared_batch["sigmas"]
        )

    def model_predict(self, prepared_batch):
        image = prepared_batch["noisy_latents"]
        sigma = prepared_batch["sigmas"].reshape(image.shape[0], -1)[:, 0]
        states = self._new_hidden_state_buffer()
        clean = self.model(image, sigma, *prepared_batch["hdit_conditioning"], hidden_states_buffer=states)
        capture = getattr(self.crepa_regularizer, "block_index", None)
        return {
            "model_prediction": self.MODEL_CLASS.velocity(image, clean, sigma),
            "hidden_states_buffer": states,
            "crepa_hidden_states": states.get(f"layer_{capture}") if states is not None and capture is not None else None,
        }

    def auxiliary_loss(self, model_output, prepared_batch, loss, **kwargs):
        loss, logs = super().auxiliary_loss(model_output, prepared_batch, loss, **kwargs)
        if self.crepa_regularizer is not None and (logs or {}).get("crepa_cutoff"):
            # Keep projector parameters in DDP's backward graph after the loss cutoff.
            for parameter in self.crepa_regularizer.projector.parameters():
                loss = loss + parameter.flatten()[0] * 0
        return loss, logs

    def _load_pipeline(self, pipeline_type=PipelineTypes.TEXT2IMG, load_base_model=True):
        if pipeline_type not in self.PIPELINE_CLASSES:
            raise ValueError("HDiT+ supports text-to-image validation.")
        transformer = self.get_trained_component() if load_base_model else None
        text_encoders = self.text_encoders or (None, None)
        tokenizers = self.tokenizers or (None, None)
        pipeline = HDiTPlusPipeline(
            transformer=transformer,
            scheduler=FlowMatchEulerDiscreteScheduler.from_config(self.noise_schedule.config),
            text_encoder=text_encoders[0],
            tokenizer=tokenizers[0],
            text_encoder_2=text_encoders[1],
            tokenizer_2=tokenizers[1],
        )
        self.pipelines[pipeline_type] = pipeline
        return pipeline


ModelRegistry.register("hdit_plus", HDiTPlus)
